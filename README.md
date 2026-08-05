# InferHub

A model deployment and inference platform: upload a model, register versions,
deploy it, and InferHub load-balances real inference traffic across
health-checked replicas, with a simulated GPU scheduler, live Prometheus
metrics, autoscaling, canary/rollback, and a control-room dashboard.

## What's real vs. simulated

This is a portfolio project, so scope is deliberately honest rather than
inflated:

| Component | Status |
|---|---|
| Auth (JWT + API key), model registry, versioning, quotas | **Real** |
| Deployments — each replica is an actual OS process serving `/predict` over HTTP | **Real** |
| Load balancing (round robin / random) across replicas | **Real** |
| Health checks, percentile-based autoscaling (p50/p90/p95/p99 + GPU queue depth), rollback | **Real** |
| GPU scheduling algorithms — first-fit, best-fit, worst-fit, least-loaded, round-robin, benchmarkable against each other | **Real algorithm, simulated hardware** — see below |
| Deployment strategies — rolling, canary, blue-green (instant cutover + parent teardown), shadow (mirrored traffic, discarded result) | **Real** |
| Structured JSON logging, per-API-key rate limiting | **Real** |
| Kubernetes manifests (`k8s/`) + Helm chart (`helm/`) | **Real YAML, not deployed against a live cluster** — no k8s cluster available in the dev environment this was built in |
| Prometheus metrics, Grafana dashboards | **Real** |
| GPU scheduler | **Simulated** — models a fixed pool of GPU memory slots and assigns/queues deployments against it using real scheduling algorithms. No physical GPU is involved. The scheduler's interface (`request_gpu` / `release_gpu`) is written so a real backend (NVIDIA device plugin, Slurm, Ray) could be swapped in without touching calling code. |
| Kubernetes *execution*, Triton/vLLM, Kafka, ArgoCD, MLflow, ONNX/TensorRT, ObjectStorage, OpenTelemetry | **Not implemented.** See [Roadmap](#roadmap) — building fake versions of these would demo nothing real, so they're listed as future work instead of stubbed out. |

## Architecture

```
                     ┌─────────────┐
   Dashboard  ──────▶│   FastAPI   │──────▶  PostgreSQL (users, models,
  (static SPA)       │   Gateway   │         versions, deployments, logs)
                     └──────┬──────┘
                            │
              ┌─────────────┼──────────────┐
              ▼             ▼              ▼
      Model Registry   Deployment      GPU Scheduler
      (upload, hash,     Service        (simulated
       benchmark)     (spawn/health-      pool)
                        check/scale)
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
      model_server replica 1     model_server replica N
       (real process, own port, health-checked, round-robin balanced)

                     Prometheus  ──▶  Grafana
                  (scrapes /metrics)
```

## Quick start

### Local (no Docker)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000/dashboard` for the control room UI, or
`http://localhost:8000/docs` for interactive API docs.

### Kubernetes / Helm

Manifests in `k8s/` and a Helm chart in `helm/inferhub/` are provided and
YAML-validated, but **not exercised against a live cluster** in this dev
environment (no cluster was available to test against). Against a real
cluster:

```bash
kubectl apply -f k8s/
# or
helm install inferhub helm/inferhub -f helm/inferhub/values.yaml
```

### Full stack (Docker Compose)

```bash
docker compose up --build
```

This brings up the API (Postgres-backed), Prometheus (scraping `/metrics`
every 5s), and Grafana at `http://localhost:3000` (admin/admin) — point a
Grafana data source at `http://prometheus:9090` and build dashboards on
`inferhub_inference_requests_total`, `inferhub_inference_latency_ms`, and
`inferhub_gpu_used_memory_mb`.

### Tests

```bash
pytest tests/ -v
```

## Using the API

```bash
# Register + log in
curl -X POST localhost:8000/auth/register -H "Content-Type: application/json" \
  -d '{"email":"you@example.com","password":"..."}'
TOKEN=$(curl -X POST localhost:8000/auth/login -F email=you@example.com -F password=... \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# Upload a model (any joblib-serialized scikit-learn estimator with .predict)
curl -X POST localhost:8000/models/upload -H "Authorization: Bearer $TOKEN" \
  -F name=FraudDetector -F framework=sklearn -F accuracy=0.94 \
  -F file=@model.joblib

# Deploy the latest version
curl -X POST localhost:8000/deployments -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model_version_id":"<version_id>","min_replicas":2,"max_replicas":4}'

# Run inference
curl -X POST localhost:8000/predict/<deployment_id> -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"features":[0.8,0.7,0.1,0.2]}'
```

Canary rollout: deploy a new version with `is_canary: true`,
`parent_deployment_id: <old_id>`, and a low `traffic_weight`, then use
`pick_deployment_for_traffic` semantics (see `app/inference.py`) to split
traffic, or call `/deployments/{id}/rollback` to instantly restore full
traffic to the parent if the canary looks unhealthy.

Blue-green: deploy with `"strategy":"blue_green"` (starts at 0% traffic),
then `POST /deployments/{id}/promote` for an instant cutover that also
stops the parent.

Shadow: deploy with `"strategy":"shadow"` and a `parent_deployment_id`.
Every real request to the parent is silently mirrored to the shadow
(fire-and-forget) — its latency shows up in `/metrics` and its prediction
is discarded, so you can validate a new model against live traffic with
zero user-facing risk.

GPU scheduling algorithm: pass `"scheduling_algorithm"` on deploy —
`first_fit` / `best_fit` / `worst_fit` / `least_loaded` / `round_robin`.
Compare them head-to-head against the current pool shape:
`GET /gpu/benchmark?num_requests=30&memory_mb=2048`.

Autoscaling: `GET /deployments/{id}/autoscale` evaluates a replica
recommendation from real p50-p99 latency + GPU queue depth without acting
on it; `POST /deployments/{id}/autoscale/apply` evaluates and scales.

Programmatic access: pass `X-API-Key: <api_key from /auth/me>` instead of
a Bearer token on `/predict/*` — rate limits are enforced per key, not
just per IP.

## Tech stack

FastAPI · SQLAlchemy · PostgreSQL/SQLite · Prometheus · Grafana · Docker ·
Kubernetes manifests / Helm · scikit-learn/joblib for the reference model
format · vanilla JS dashboard (no build step) · GitHub Actions CI.

## Roadmap

Deliberately not built yet, in priority order:

1. **Real Kubernetes execution** — swap `app/deployment.py`'s process-spawn
   logic for a k8s client that creates real Deployments/Services from the
   manifests in `k8s/`, so the same API surface works against a real
   cluster instead of local subprocesses.
2. **Real GPU scheduling** — swap `app/gpu_scheduler.py`'s simulated pool
   for the NVIDIA device plugin + a k8s scheduler extender, keeping the
   same algorithm interfaces (`first_fit`/`best_fit`/etc.).
3. **ONNX Runtime support** in `model_server/serve.py`, alongside the
   current joblib/scikit-learn path, so PyTorch/TF models can be served
   after conversion.
4. **MLflow-compatible registry** — currently a lightweight in-house
   registry; MLflow integration would add experiment tracking.
5. **Kafka-based inference event streaming** instead of direct DB writes,
   for durability under real concurrent load.
6. **Triton/vLLM as the actual serving runtime** for LLM workloads,
   alongside the current scikit-learn reference server.
7. **OpenTelemetry tracing** across gateway → deployment → inference →
   database, visualized in Jaeger.
8. **Batch inference** (CSV upload → job queue → downloadable results) and
   basic **drift detection** (statistical test against a registered
   baseline distribution).
