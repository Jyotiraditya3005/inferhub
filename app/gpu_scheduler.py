"""
Simulated GPU scheduler.

This is deliberately a *simulation*: there is no physical GPU hardware behind
it. It models a fixed pool of GPU slots and assigns/reclaims them so the rest
of the platform (deployment service, dashboards, metrics) can be built and
demoed against real scheduling logic. Swapping this for a real scheduler
(NVIDIA device plugin + k8s scheduler extender, or a Slurm/Ray backend) would
not require changing any calling code — only this module.

Supports several real scheduling algorithms, selectable per request:
  - first_fit:    first slot with enough free memory
  - best_fit:     slot with the LEAST free memory that still fits (minimizes waste)
  - worst_fit:    slot with the MOST free memory (spreads load, leaves room for growth)
  - least_loaded: slot with the lowest current utilization percentage
  - round_robin:  cycles through slots regardless of fit, queues if the chosen one can't fit
"""
import itertools
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUSlot:
    gpu_id: str
    total_memory_mb: int = 16384
    used_memory_mb: int = 0
    assigned_deployment_id: Optional[str] = None

    @property
    def free_memory_mb(self) -> int:
        return self.total_memory_mb - self.used_memory_mb

    @property
    def utilization_pct(self) -> float:
        return (self.used_memory_mb / self.total_memory_mb) * 100 if self.total_memory_mb else 0.0


ALGORITHMS = ("first_fit", "best_fit", "worst_fit", "least_loaded", "round_robin")


class GPUScheduler:
    def __init__(self, num_gpus: int = 3, memory_per_gpu_mb: int = 16384):
        self._lock = threading.Lock()
        self.pool = {
            f"gpu{i}": GPUSlot(gpu_id=f"gpu{i}", total_memory_mb=memory_per_gpu_mb)
            for i in range(num_gpus)
        }
        self.waiting_queue: deque = deque()
        self._rr_cursor = itertools.cycle(list(self.pool.keys()))

    def _candidates(self, memory_mb: int):
        return [s for s in self.pool.values()
                if s.assigned_deployment_id is None and s.free_memory_mb >= memory_mb]

    def _pick_slot(self, memory_mb: int, algorithm: str) -> Optional[GPUSlot]:
        if algorithm == "round_robin":
            for _ in range(len(self.pool)):
                slot = self.pool[next(self._rr_cursor)]
                if slot.assigned_deployment_id is None and slot.free_memory_mb >= memory_mb:
                    return slot
            return None

        candidates = self._candidates(memory_mb)
        if not candidates:
            return None
        if algorithm == "first_fit":
            return candidates[0]
        if algorithm == "best_fit":
            return min(candidates, key=lambda s: s.free_memory_mb)
        if algorithm == "worst_fit":
            return max(candidates, key=lambda s: s.free_memory_mb)
        if algorithm == "least_loaded":
            return min(candidates, key=lambda s: s.utilization_pct)
        raise ValueError(f"Unknown scheduling algorithm: {algorithm}")

    def request_gpu(self, deployment_id: str, memory_mb: int = 2048, algorithm: str = "first_fit") -> Optional[str]:
        """Try to assign a GPU slot using the given algorithm. Returns gpu_id, or None if queued."""
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown scheduling algorithm: {algorithm}. Choose from {ALGORITHMS}")
        with self._lock:
            slot = self._pick_slot(memory_mb, algorithm)
            if slot:
                slot.assigned_deployment_id = deployment_id
                slot.used_memory_mb += memory_mb
                return slot.gpu_id
            self.waiting_queue.append((deployment_id, memory_mb, algorithm))
            return None

    def release_gpu(self, gpu_id: str, memory_mb: int = 2048):
        with self._lock:
            slot = self.pool.get(gpu_id)
            if slot and slot.used_memory_mb > 0:
                slot.used_memory_mb = max(0, slot.used_memory_mb - memory_mb)
                if slot.used_memory_mb == 0:
                    slot.assigned_deployment_id = None
            if self.waiting_queue:
                next_dep, next_mem, next_algo = self.waiting_queue[0]
                slot = self._pick_slot(next_mem, next_algo)
                if slot:
                    self.waiting_queue.popleft()
                    slot.assigned_deployment_id = next_dep
                    slot.used_memory_mb += next_mem

    def status(self):
        with self._lock:
            return {
                "gpus": [
                    {
                        "gpu_id": s.gpu_id,
                        "total_memory_mb": s.total_memory_mb,
                        "used_memory_mb": s.used_memory_mb,
                        "free_memory_mb": s.free_memory_mb,
                        "utilization_pct": round(s.utilization_pct, 1),
                        "assigned_deployment_id": s.assigned_deployment_id,
                    }
                    for s in self.pool.values()
                ],
                "queue_length": len(self.waiting_queue),
            }

    def benchmark(self, num_requests: int = 30, memory_mb: int = 2048):
        """
        Compare all algorithms against a fresh copy of the current pool shape.
        Returns fragmentation (unused MB left stranded) and queue depth per algorithm.
        This mutates a scratch pool, not the live one.
        """
        results = {}
        template = [(s.gpu_id, s.total_memory_mb) for s in self.pool.values()]
        for algo in ALGORITHMS:
            scratch = GPUScheduler(num_gpus=0)
            scratch.pool = {gid: GPUSlot(gpu_id=gid, total_memory_mb=mem) for gid, mem in template}
            scratch._rr_cursor = itertools.cycle(list(scratch.pool.keys()))
            queued = 0
            for i in range(num_requests):
                gpu_id = scratch.request_gpu(f"bench-{i}", memory_mb=memory_mb, algorithm=algo)
                if gpu_id is None:
                    queued += 1
            free_total = sum(s.free_memory_mb for s in scratch.pool.values())
            results[algo] = {
                "assigned": num_requests - queued,
                "queued": queued,
                "free_memory_mb_remaining": free_total,
            }
        return results


# module-level singleton used by the app
scheduler = GPUScheduler(num_gpus=3)
