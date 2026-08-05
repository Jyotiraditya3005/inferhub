"""
Minimal model-serving process.

Each "deployment" in InferHub is a real OS process running this script,
loading one specific model version and exposing /health and /predict on its
own port. The deployment service (app/deployment.py) launches one of these
per replica and the inference gateway load-balances across them.

This stands in for a Triton/vLLM pod in a production setup — same contract
(load a model, serve /health + /predict on a port), simpler implementation.

Usage:
    python serve.py --model-path <path.joblib> --port <port> --version-label v3
"""
import argparse
import time

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="InferHub Model Server")
_model = None
_version_label = "unknown"
_loaded_at = None


class PredictIn(BaseModel):
    features: list[float]


@app.on_event("startup")
def load_model():
    global _model, _loaded_at
    _model = joblib.load(app.state.model_path)
    _loaded_at = time.time()


@app.get("/health")
def health():
    return {"status": "ok" if _model is not None else "loading", "version": _version_label}


@app.post("/predict")
def predict(payload: PredictIn):
    start = time.time()
    x = np.array(payload.features).reshape(1, -1)
    pred = _model.predict(x)[0]
    latency_ms = (time.time() - start) * 1000
    return {"prediction": float(pred), "version": _version_label, "latency_ms": latency_ms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--version-label", default="v1")
    args = parser.parse_args()

    app.state.model_path = args.model_path
    _version_label = args.version_label

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
