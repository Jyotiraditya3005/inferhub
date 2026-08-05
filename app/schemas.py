from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, EmailStr


class UserCreate(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    email: str
    api_key: str
    daily_request_quota: int
    max_models: int
    max_deployments: int

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ModelVersionOut(BaseModel):
    id: str
    version: int
    file_hash: str
    accuracy: Optional[float]
    avg_latency_ms: Optional[float]
    size_bytes: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class ModelOut(BaseModel):
    id: str
    name: str
    framework: str
    created_at: datetime
    versions: List[ModelVersionOut] = []

    class Config:
        from_attributes = True


class DeployRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_version_id: str
    name: Optional[str] = None
    min_replicas: int = 1
    max_replicas: int = 3
    is_canary: bool = False
    strategy: str = "rolling"  # rolling | canary | blue_green | shadow
    scheduling_algorithm: str = "first_fit"
    parent_deployment_id: Optional[str] = None
    traffic_weight: int = 100


class DeploymentOut(BaseModel):
    id: str
    name: str
    status: str
    port: Optional[int]
    gpu_id: Optional[str]
    replicas: int
    min_replicas: int
    max_replicas: int
    traffic_weight: int
    is_canary: bool
    strategy: str
    scheduling_algorithm: str
    parent_deployment_id: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class PredictRequest(BaseModel):
    features: List[float]


class PredictResponse(BaseModel):
    prediction: float
    deployment_id: str
    gpu_id: Optional[str]
    latency_ms: float
