import hashlib
import os
import time
from typing import Optional

import joblib
import numpy as np
from sqlalchemy.orm import Session

from app import models

STORAGE_DIR = os.getenv("INFERHUB_MODEL_STORAGE", "./model_storage")
os.makedirs(STORAGE_DIR, exist_ok=True)


def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _benchmark(model_path: str, n_features: int = 4, n_trials: int = 20) -> dict:
    """Load the model and run a few synthetic predictions to capture latency."""
    model = joblib.load(model_path)
    x = np.random.rand(1, n_features)
    latencies = []
    for _ in range(n_trials):
        start = time.time()
        try:
            model.predict(x)
        except Exception:
            break
        latencies.append((time.time() - start) * 1000)
    avg_latency = sum(latencies) / len(latencies) if latencies else None
    return {"avg_latency_ms": avg_latency}


def register_model_version(
    db: Session,
    owner_id: str,
    model_name: str,
    framework: str,
    uploaded_file_path: str,
    accuracy: Optional[float] = None,
) -> models.ModelVersion:
    ml_model = (
        db.query(models.MLModel)
        .filter(models.MLModel.name == model_name, models.MLModel.owner_id == owner_id)
        .first()
    )
    if ml_model is None:
        ml_model = models.MLModel(name=model_name, owner_id=owner_id, framework=framework)
        db.add(ml_model)
        db.commit()
        db.refresh(ml_model)

    next_version = len(ml_model.versions) + 1
    dest_dir = os.path.join(STORAGE_DIR, ml_model.id)
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"v{next_version}.joblib")
    os.replace(uploaded_file_path, dest_path)

    file_hash = _hash_file(dest_path)
    size_bytes = os.path.getsize(dest_path)
    bench = _benchmark(dest_path)

    version = models.ModelVersion(
        model_id=ml_model.id,
        version=next_version,
        file_path=dest_path,
        file_hash=file_hash,
        accuracy=accuracy,
        avg_latency_ms=bench["avg_latency_ms"],
        size_bytes=size_bytes,
    )
    db.add(version)
    db.commit()
    db.refresh(version)
    return version
