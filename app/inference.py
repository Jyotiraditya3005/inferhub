import itertools
import random
import time
from typing import Dict, List

import httpx
from sqlalchemy.orm import Session

from app import models
from app.deployment import get_ports
from app.autoscaler import record_latency

# round-robin cursors per deployment
_rr_cursors: Dict[str, itertools.cycle] = {}


def _get_cursor(deployment_id: str, ports: List[int]):
    key = f"{deployment_id}:{len(ports)}"
    if key not in _rr_cursors:
        _rr_cursors[key] = itertools.cycle(ports)
    return _rr_cursors[key]


def pick_port(deployment_id: str, strategy: str = "round_robin") -> int:
    ports = get_ports(deployment_id)
    if not ports:
        raise RuntimeError("No healthy replicas for this deployment")
    if strategy == "random":
        return random.choice(ports)
    cursor = _get_cursor(deployment_id, ports)
    return next(cursor)


def pick_deployment_for_traffic(deployments: List[models.Deployment]) -> models.Deployment:
    """Weighted pick across deployments sharing a model (A/B / canary split)."""
    weights = [d.traffic_weight for d in deployments]
    total = sum(weights) or 1
    r = random.uniform(0, total)
    upto = 0
    for d, w in zip(deployments, weights):
        upto += w
        if upto >= r:
            return d
    return deployments[-1]


def run_inference(deployment: models.Deployment, features: List[float]) -> dict:
    port = pick_port(deployment.id)
    start = time.time()
    resp = httpx.post(f"http://127.0.0.1:{port}/predict", json={"features": features}, timeout=5.0)
    latency_ms = (time.time() - start) * 1000
    resp.raise_for_status()
    body = resp.json()
    record_latency(deployment.id, latency_ms)
    return {
        "prediction": body["prediction"],
        "latency_ms": latency_ms,
        "gpu_id": deployment.gpu_id,
    }


def log_inference(db: Session, deployment_id: str, user_id: str, latency_ms: float,
                   status_code: int, gpu_id: str = None, version_label: str = None):
    log = models.InferenceLog(
        deployment_id=deployment_id,
        user_id=user_id,
        latency_ms=latency_ms,
        status_code=status_code,
        gpu_id=gpu_id,
        model_version_label=version_label,
    )
    db.add(log)
    db.commit()
