from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

INFERENCE_REQUESTS = Counter(
    "inferhub_inference_requests_total", "Total inference requests", ["deployment_id", "status"]
)
INFERENCE_LATENCY = Histogram(
    "inferhub_inference_latency_ms", "Inference latency in ms", ["deployment_id"]
)
ACTIVE_DEPLOYMENTS = Gauge(
    "inferhub_active_deployments", "Number of currently running deployments"
)
GPU_UTILIZATION = Gauge(
    "inferhub_gpu_used_memory_mb", "Simulated GPU memory used (MB)", ["gpu_id"]
)


def render_metrics():
    return generate_latest(), CONTENT_TYPE_LATEST
