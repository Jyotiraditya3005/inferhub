import os
import shutil
import tempfile
from typing import List

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy.orm import Session

from app import models, schemas, registry, deployment, inference, metrics, autoscaler
from app.database import Base, engine, get_db
from app.auth import (
    hash_password, verify_password, create_access_token, get_current_user,
    get_current_user_flexible, api_key_or_ip,
)
from app.gpu_scheduler import scheduler, ALGORITHMS
from app.logging_config import log_event

Base.metadata.create_all(bind=engine)

limiter = Limiter(key_func=api_key_or_ip)
app = FastAPI(title="InferHub", version="0.1.0", description="Model deployment & inference platform")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(_static_dir):
    app.mount("/dashboard", StaticFiles(directory=_static_dir, html=True), name="dashboard")


# ---------------------------------------------------------------- Auth ----
@app.post("/auth/register", response_model=schemas.UserOut)
def register(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    if db.query(models.User).filter(models.User.email == payload.email).first():
        raise HTTPException(400, "Email already registered")
    user = models.User(email=payload.email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.post("/auth/login", response_model=schemas.Token)
def login(email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == email).first()
    if not user or not verify_password(password, user.hashed_password):
        raise HTTPException(401, "Invalid credentials")
    token = create_access_token({"sub": user.id})
    return {"access_token": token, "token_type": "bearer"}


@app.get("/auth/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(get_current_user)):
    return user


# ------------------------------------------------------------- Models -----
@app.post("/models/upload", response_model=schemas.ModelVersionOut)
@limiter.limit("30/minute")
def upload_model(
    request: Request,
    name: str = Form(...),
    framework: str = Form(...),
    accuracy: float = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    existing = db.query(models.MLModel).filter(
        models.MLModel.name == name, models.MLModel.owner_id == user.id
    ).first()
    version_count = len(existing.versions) if existing else 0
    total_models = db.query(models.MLModel).filter(models.MLModel.owner_id == user.id).count()
    if not existing and total_models >= user.max_models:
        raise HTTPException(403, f"Model quota exceeded ({user.max_models})")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".joblib") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    version = registry.register_model_version(
        db, owner_id=user.id, model_name=name, framework=framework,
        uploaded_file_path=tmp_path, accuracy=accuracy,
    )
    return version


@app.get("/models", response_model=List[schemas.ModelOut])
def list_models(db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    return db.query(models.MLModel).filter(models.MLModel.owner_id == user.id).all()


@app.get("/models/{model_id}/versions/compare")
def compare_versions(model_id: str, db: Session = Depends(get_db),
                      user: models.User = Depends(get_current_user)):
    ml_model = db.query(models.MLModel).filter(
        models.MLModel.id == model_id, models.MLModel.owner_id == user.id
    ).first()
    if not ml_model:
        raise HTTPException(404, "Model not found")
    return [
        {
            "version": v.version,
            "accuracy": v.accuracy,
            "avg_latency_ms": v.avg_latency_ms,
            "size_bytes": v.size_bytes,
        }
        for v in sorted(ml_model.versions, key=lambda v: v.version)
    ]


# --------------------------------------------------------- Deployments ----
@app.post("/deployments", response_model=schemas.DeploymentOut)
def deploy(payload: schemas.DeployRequest, db: Session = Depends(get_db),
           user: models.User = Depends(get_current_user)):
    version = db.query(models.ModelVersion).filter(
        models.ModelVersion.id == payload.model_version_id
    ).first()
    if not version:
        raise HTTPException(404, "Model version not found")

    if payload.scheduling_algorithm not in ALGORITHMS:
        raise HTTPException(400, f"Unknown scheduling_algorithm. Choose from {ALGORITHMS}")
    try:
        strategy = models.DeploymentStrategy(payload.strategy)
    except ValueError:
        raise HTTPException(400, "strategy must be one of: rolling, canary, blue_green, shadow")

    active_count = db.query(models.Deployment).join(models.ModelVersion).join(models.MLModel).filter(
        models.MLModel.owner_id == user.id,
        models.Deployment.status == models.DeploymentStatus.RUNNING,
    ).count()
    if active_count >= user.max_deployments:
        raise HTTPException(403, f"Deployment quota exceeded ({user.max_deployments})")

    # shadow deployments mirror traffic but never serve it directly
    initial_weight = 0 if strategy in (models.DeploymentStrategy.SHADOW, models.DeploymentStrategy.BLUE_GREEN) \
        else payload.traffic_weight

    dep = models.Deployment(
        model_version_id=version.id,
        name=payload.name or f"{version.model_id}-v{version.version}",
        min_replicas=payload.min_replicas,
        max_replicas=payload.max_replicas,
        is_canary=payload.is_canary or strategy == models.DeploymentStrategy.CANARY,
        strategy=strategy,
        scheduling_algorithm=payload.scheduling_algorithm,
        parent_deployment_id=payload.parent_deployment_id,
        traffic_weight=initial_weight,
        status=models.DeploymentStatus.STARTING,
    )
    db.add(dep)
    db.commit()
    db.refresh(dep)

    ok = deployment.start_deployment(db, dep, replicas=payload.min_replicas)
    if not ok and dep.parent_deployment_id:
        # rollback: keep parent as sole traffic recipient
        dep.traffic_weight = 0
        dep.status = models.DeploymentStatus.FAILED
        db.commit()
    metrics.ACTIVE_DEPLOYMENTS.set(
        db.query(models.Deployment).filter(models.Deployment.status == models.DeploymentStatus.RUNNING).count()
    )
    log_event("deployment created", user_id=user.id, deployment_id=dep.id,
              model_version=version.id, status=dep.status.value)
    return dep


@app.post("/deployments/{deployment_id}/promote")
def promote(deployment_id: str, db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    """
    Blue-green promotion: instantly flip 100% of traffic to this deployment
    and stop its parent. Unlike canary (gradual traffic_weight ramp), this is
    an all-at-once cutover.
    """
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep:
        raise HTTPException(404, "Deployment not found")
    if dep.status != models.DeploymentStatus.RUNNING:
        raise HTTPException(409, "Cannot promote a deployment that isn't running")

    dep.traffic_weight = 100
    db.commit()

    if dep.parent_deployment_id:
        parent = db.query(models.Deployment).filter(models.Deployment.id == dep.parent_deployment_id).first()
        if parent and parent.status == models.DeploymentStatus.RUNNING:
            deployment.stop_deployment(db, parent)
            log_event("blue-green promotion: parent stopped", deployment_id=dep.id,
                      user_id=user.id, status="promoted")

    log_event("deployment promoted to full traffic", deployment_id=dep.id, user_id=user.id)
    return {"status": "promoted", "deployment_id": dep.id, "traffic_weight": 100}


@app.get("/deployments", response_model=List[schemas.DeploymentOut])
def list_deployments(db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    return db.query(models.Deployment).join(models.ModelVersion).join(models.MLModel).filter(
        models.MLModel.owner_id == user.id
    ).all()


@app.post("/deployments/{deployment_id}/stop")
def stop(deployment_id: str, db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep:
        raise HTTPException(404, "Deployment not found")
    deployment.stop_deployment(db, dep)
    log_event("deployment stopped", deployment_id=deployment_id, user_id=user.id)
    return {"status": "stopped"}


@app.post("/deployments/{deployment_id}/scale")
def scale_deployment(deployment_id: str, target_replicas: int,
                      db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep:
        raise HTTPException(404, "Deployment not found")
    ok = deployment.scale(db, dep, target_replicas)
    log_event("deployment scaled", deployment_id=deployment_id, user_id=user.id, status=dep.replicas)
    return {"status": "ok" if ok else "degraded", "replicas": dep.replicas}


@app.get("/deployments/{deployment_id}/autoscale")
def autoscale_evaluate(deployment_id: str, db: Session = Depends(get_db),
                        user: models.User = Depends(get_current_user)):
    """Evaluate (but don't apply) a replica recommendation from real p50-p99 latency + GPU queue depth."""
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep:
        raise HTTPException(404, "Deployment not found")
    queue_length = scheduler.status()["queue_length"]
    return autoscaler.recommend_replicas(
        deployment_id, dep.replicas, dep.min_replicas, dep.max_replicas, queue_length
    )


@app.post("/deployments/{deployment_id}/autoscale/apply")
def autoscale_apply(deployment_id: str, db: Session = Depends(get_db),
                     user: models.User = Depends(get_current_user)):
    """Evaluate and immediately act on the recommendation."""
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep:
        raise HTTPException(404, "Deployment not found")
    queue_length = scheduler.status()["queue_length"]
    rec = autoscaler.recommend_replicas(
        deployment_id, dep.replicas, dep.min_replicas, dep.max_replicas, queue_length
    )
    if rec["recommended_replicas"] != dep.replicas:
        deployment.scale(db, dep, rec["recommended_replicas"])
        log_event("autoscaler applied", deployment_id=deployment_id, user_id=user.id,
                  status=rec["recommended_replicas"])
    return {**rec, "applied_replicas": dep.replicas}


@app.post("/deployments/{deployment_id}/rollback")
def rollback(deployment_id: str, db: Session = Depends(get_db), user: models.User = Depends(get_current_user)):
    """Stop this deployment and restore full traffic to its parent (previous version)."""
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep or not dep.parent_deployment_id:
        raise HTTPException(400, "No parent deployment to roll back to")
    parent = db.query(models.Deployment).filter(models.Deployment.id == dep.parent_deployment_id).first()
    deployment.stop_deployment(db, dep)
    parent.traffic_weight = 100
    db.commit()
    return {"status": "rolled_back", "active_deployment_id": parent.id}


# ------------------------------------------------------------ Inference ---
@app.post("/predict/{deployment_id}", response_model=schemas.PredictResponse)
@limiter.limit("120/minute")
def predict(request: Request, deployment_id: str, payload: schemas.PredictRequest,
            db: Session = Depends(get_db), user: models.User = Depends(get_current_user_flexible)):
    dep = db.query(models.Deployment).filter(models.Deployment.id == deployment_id).first()
    if not dep or dep.status != models.DeploymentStatus.RUNNING:
        raise HTTPException(409, "Deployment is not running")

    status_code = 200
    try:
        result = inference.run_inference(dep, payload.features)
    except Exception as e:
        status_code = 500
        metrics.INFERENCE_REQUESTS.labels(deployment_id=deployment_id, status="error").inc()
        inference.log_inference(db, deployment_id, user.id, 0, status_code)
        log_event("inference failed", level=40, deployment_id=deployment_id, user_id=user.id, status=500)
        raise HTTPException(500, f"Inference failed: {e}")

    metrics.INFERENCE_REQUESTS.labels(deployment_id=deployment_id, status="ok").inc()
    metrics.INFERENCE_LATENCY.labels(deployment_id=deployment_id).observe(result["latency_ms"])
    inference.log_inference(db, deployment_id, user.id, result["latency_ms"], status_code,
                             gpu_id=result.get("gpu_id"))
    log_event("inference ok", deployment_id=deployment_id, user_id=user.id,
              latency_ms=result["latency_ms"], gpu_id=result.get("gpu_id"), status=200)

    # shadow mirroring: duplicate this request to any RUNNING shadow deployment of this
    # one, fire-and-forget — the shadow's prediction is discarded, only its latency matters
    shadows = db.query(models.Deployment).filter(
        models.Deployment.parent_deployment_id == deployment_id,
        models.Deployment.strategy == models.DeploymentStrategy.SHADOW,
        models.Deployment.status == models.DeploymentStatus.RUNNING,
    ).all()
    for shadow in shadows:
        try:
            shadow_result = inference.run_inference(shadow, payload.features)
            metrics.INFERENCE_LATENCY.labels(deployment_id=shadow.id).observe(shadow_result["latency_ms"])
            log_event("shadow inference", deployment_id=shadow.id, user_id=user.id,
                      latency_ms=shadow_result["latency_ms"], status=200)
        except Exception:
            log_event("shadow inference failed", level=30, deployment_id=shadow.id, user_id=user.id)

    return {
        "prediction": result["prediction"],
        "deployment_id": deployment_id,
        "gpu_id": result.get("gpu_id"),
        "latency_ms": result["latency_ms"],
    }


# ------------------------------------------------------------- Platform ---
@app.get("/gpu/status")
def gpu_status(user: models.User = Depends(get_current_user)):
    return scheduler.status()


@app.get("/gpu/benchmark")
def gpu_benchmark(num_requests: int = 30, memory_mb: int = 2048,
                   user: models.User = Depends(get_current_user)):
    """Compare first_fit / best_fit / worst_fit / least_loaded / round_robin against the current pool shape."""
    return scheduler.benchmark(num_requests=num_requests, memory_mb=memory_mb)


@app.get("/metrics")
def prometheus_metrics():
    output, content_type = metrics.render_metrics()
    return Response(content=output, media_type=content_type)


@app.get("/health")
def health():
    return {"status": "ok"}
