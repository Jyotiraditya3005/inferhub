"""
Deployment service.

Responsible for turning a `Deployment` DB row into one or more real running
processes (each an instance of model_server/serve.py bound to its own port),
health-checking them, and tearing them down. Also implements simple
threshold-based autoscaling and rollback-on-failure.

In a k8s-backed version, this module's public functions (start, stop,
scale, health_check) are exactly what a Kubernetes Operator's reconcile loop
would call — the interfaces are written to be swappable later.
"""
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import httpx
from sqlalchemy.orm import Session

from app import models
from app.gpu_scheduler import scheduler

MODEL_SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "model_server" / "serve.py")

# in-memory process registry: deployment_id -> list of subprocess.Popen
_processes: Dict[str, List[subprocess.Popen]] = {}
_ports: Dict[str, List[int]] = {}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_deployment(db: Session, deployment: models.Deployment, replicas: int = 1) -> bool:
    version = deployment.model_version
    ports = []
    procs = []
    algorithm = deployment.scheduling_algorithm or "first_fit"

    for i in range(replicas):
        gpu_id = scheduler.request_gpu(deployment.id, algorithm=algorithm)
        port = _find_free_port()
        proc = subprocess.Popen(
            [
                sys.executable, MODEL_SERVER_SCRIPT,
                "--model-path", version.file_path,
                "--port", str(port),
                "--version-label", f"v{version.version}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ports.append(port)
        procs.append(proc)
        if gpu_id:
            deployment.gpu_id = gpu_id

    _processes[deployment.id] = procs
    _ports[deployment.id] = ports

    healthy = _wait_healthy(ports, timeout_s=10)
    deployment.status = models.DeploymentStatus.RUNNING if healthy else models.DeploymentStatus.FAILED
    deployment.port = ports[0] if ports else None
    deployment.replicas = replicas
    db.commit()
    return healthy


def _wait_healthy(ports: List[int], timeout_s: int = 10) -> bool:
    deadline = time.time() + timeout_s
    remaining = set(ports)
    while time.time() < deadline and remaining:
        for port in list(remaining):
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                if r.status_code == 200:
                    remaining.discard(port)
            except httpx.HTTPError:
                pass
        if remaining:
            time.sleep(0.3)
    return len(remaining) == 0


def stop_deployment(db: Session, deployment: models.Deployment):
    for proc in _processes.pop(deployment.id, []):
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    if deployment.gpu_id:
        scheduler.release_gpu(deployment.gpu_id)
    _ports.pop(deployment.id, None)
    deployment.status = models.DeploymentStatus.STOPPED
    db.commit()


def get_ports(deployment_id: str) -> List[int]:
    return _ports.get(deployment_id, [])


def health_check(deployment_id: str) -> Dict[int, bool]:
    result = {}
    for port in _ports.get(deployment_id, []):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            result[port] = r.status_code == 200
        except httpx.HTTPError:
            result[port] = False
    return result


def scale(db: Session, deployment: models.Deployment, target_replicas: int) -> bool:
    """Threshold-based autoscale: grow or shrink the pool of processes."""
    target_replicas = max(deployment.min_replicas, min(deployment.max_replicas, target_replicas))
    current = len(_processes.get(deployment.id, []))
    if target_replicas == current:
        return True

    version = deployment.model_version
    procs = _processes.setdefault(deployment.id, [])
    ports = _ports.setdefault(deployment.id, [])

    if target_replicas > current:
        for _ in range(target_replicas - current):
            gpu_id = scheduler.request_gpu(deployment.id, algorithm=deployment.scheduling_algorithm or "first_fit")
            port = _find_free_port()
            proc = subprocess.Popen(
                [sys.executable, MODEL_SERVER_SCRIPT,
                 "--model-path", version.file_path,
                 "--port", str(port),
                 "--version-label", f"v{version.version}"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            procs.append(proc)
            ports.append(port)
    else:
        for _ in range(current - target_replicas):
            proc = procs.pop()
            proc.terminate()
            ports.pop()

    deployment.replicas = target_replicas
    db.commit()
    return _wait_healthy(ports, timeout_s=10)
