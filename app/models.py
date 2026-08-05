import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Column, String, Integer, Float, DateTime, ForeignKey, Enum, Boolean, JSON
)
from sqlalchemy.orm import relationship

from app.database import Base


def gen_id() -> str:
    return uuid.uuid4().hex[:12]


class DeploymentStatus(str, enum.Enum):
    QUEUED = "queued"
    STARTING = "starting"
    RUNNING = "running"
    UNHEALTHY = "unhealthy"
    STOPPED = "stopped"
    FAILED = "failed"


class DeploymentStrategy(str, enum.Enum):
    ROLLING = "rolling"
    CANARY = "canary"
    BLUE_GREEN = "blue_green"
    SHADOW = "shadow"


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=gen_id)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    api_key = Column(String, unique=True, index=True, default=lambda: uuid.uuid4().hex)
    daily_request_quota = Column(Integer, default=1000)
    max_models = Column(Integer, default=10)
    max_deployments = Column(Integer, default=5)
    created_at = Column(DateTime, default=datetime.utcnow)

    models = relationship("MLModel", back_populates="owner")


class MLModel(Base):
    """A logical model (e.g. 'FraudDetector'). Holds many versions."""
    __tablename__ = "models"

    id = Column(String, primary_key=True, default=gen_id)
    name = Column(String, index=True, nullable=False)
    owner_id = Column(String, ForeignKey("users.id"))
    framework = Column(String)  # sklearn, onnx, pytorch, etc.
    created_at = Column(DateTime, default=datetime.utcnow)

    owner = relationship("User", back_populates="models")
    versions = relationship("ModelVersion", back_populates="model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(String, primary_key=True, default=gen_id)
    model_id = Column(String, ForeignKey("models.id"))
    version = Column(Integer, nullable=False)
    file_path = Column(String, nullable=False)
    file_hash = Column(String, nullable=False)
    input_schema = Column(JSON, nullable=True)
    # benchmark metrics captured at registration/validation time
    accuracy = Column(Float, nullable=True)
    avg_latency_ms = Column(Float, nullable=True)
    size_bytes = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    model = relationship("MLModel", back_populates="versions")
    deployments = relationship("Deployment", back_populates="model_version")


class Deployment(Base):
    __tablename__ = "deployments"

    id = Column(String, primary_key=True, default=gen_id)
    model_version_id = Column(String, ForeignKey("model_versions.id"))
    name = Column(String)
    status = Column(Enum(DeploymentStatus), default=DeploymentStatus.QUEUED)
    port = Column(Integer, nullable=True)
    pid = Column(Integer, nullable=True)
    gpu_id = Column(String, nullable=True)  # simulated GPU pool slot
    replicas = Column(Integer, default=1)
    min_replicas = Column(Integer, default=1)
    max_replicas = Column(Integer, default=3)
    traffic_weight = Column(Integer, default=100)  # for A/B / canary splits
    is_canary = Column(Boolean, default=False)
    strategy = Column(Enum(DeploymentStrategy), default=DeploymentStrategy.ROLLING)
    scheduling_algorithm = Column(String, default="first_fit")
    parent_deployment_id = Column(String, ForeignKey("deployments.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    model_version = relationship("ModelVersion", back_populates="deployments")


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id = Column(String, primary_key=True, default=gen_id)
    deployment_id = Column(String, ForeignKey("deployments.id"))
    user_id = Column(String, ForeignKey("users.id"), nullable=True)
    latency_ms = Column(Float)
    status_code = Column(Integer)
    gpu_id = Column(String, nullable=True)
    model_version_label = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
