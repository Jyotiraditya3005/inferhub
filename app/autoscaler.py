"""
Percentile-based autoscaler.

Unlike a naive "if cpu > 80% scale up" rule, this looks at the actual
inference latency distribution (p50/p90/p95/p99) plus GPU queue depth to
decide whether a deployment needs more or fewer replicas — closer to what a
real KEDA/HPA custom-metrics setup does, without requiring a metrics
pipeline we don't have here.

Latency samples are kept in a bounded in-memory deque per deployment,
populated by the inference gateway on every real request.
"""
import statistics
from collections import deque, defaultdict
from typing import Dict, List

_WINDOW = 200  # rolling sample size per deployment
_latency_samples: Dict[str, deque] = defaultdict(lambda: deque(maxlen=_WINDOW))

# thresholds — tune per workload; kept simple and named so they're easy to justify in an interview
P95_SCALE_UP_MS = 200.0
P95_SCALE_DOWN_MS = 40.0
QUEUE_SCALE_UP_THRESHOLD = 1


def record_latency(deployment_id: str, latency_ms: float):
    _latency_samples[deployment_id].append(latency_ms)


def percentiles(deployment_id: str) -> Dict[str, float]:
    samples: List[float] = list(_latency_samples.get(deployment_id, []))
    if not samples:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "samples": 0}
    sorted_samples = sorted(samples)

    def pct(p: float) -> float:
        idx = min(len(sorted_samples) - 1, int(round(p / 100 * (len(sorted_samples) - 1))))
        return sorted_samples[idx]

    return {
        "p50": round(pct(50), 2),
        "p90": round(pct(90), 2),
        "p95": round(pct(95), 2),
        "p99": round(pct(99), 2),
        "mean": round(statistics.fmean(sorted_samples), 2),
        "samples": len(sorted_samples),
    }


def recommend_replicas(deployment_id: str, current_replicas: int, min_replicas: int,
                        max_replicas: int, queue_length: int = 0) -> Dict:
    """
    Decide a target replica count from p95 latency + GPU queue depth.
    Pure function over the recorded samples — safe to call as often as you like;
    the caller (deployment.scale) decides whether/when to actually act on it.
    """
    stats = percentiles(deployment_id)
    p95 = stats["p95"]
    target = current_replicas
    reason = "steady state"

    if stats["samples"] < 5:
        reason = "insufficient samples, holding steady"
    elif p95 > P95_SCALE_UP_MS or queue_length >= QUEUE_SCALE_UP_THRESHOLD:
        target = min(max_replicas, current_replicas + 1)
        reason = f"p95={p95}ms > {P95_SCALE_UP_MS}ms or queue={queue_length} — scaling up"
    elif p95 < P95_SCALE_DOWN_MS and current_replicas > min_replicas:
        target = max(min_replicas, current_replicas - 1)
        reason = f"p95={p95}ms < {P95_SCALE_DOWN_MS}ms — scaling down"

    return {
        "current_replicas": current_replicas,
        "recommended_replicas": target,
        "reason": reason,
        "latency": stats,
        "queue_length": queue_length,
    }
