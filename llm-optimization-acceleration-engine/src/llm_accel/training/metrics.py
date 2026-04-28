from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass
class StepMetrics:
    step: int
    loss: float
    tokens_per_sec: float
    peak_allocated_mb: float | None
    peak_reserved_mb: float | None
    lr: float


class ThroughputMeter:
    def __init__(self) -> None:
        self._t0 = perf_counter()
        self._tokens = 0

    def add_tokens(self, n: int) -> None:
        self._tokens += n

    def reset(self) -> None:
        self._t0 = perf_counter()
        self._tokens = 0

    def tokens_per_sec(self) -> float:
        dt = max(perf_counter() - self._t0, 1e-9)
        return float(self._tokens) / dt


def cuda_peak_memory_mb() -> tuple[float | None, float | None]:
    if not torch.cuda.is_available():
        return None, None
    alloc = torch.cuda.max_memory_allocated() / (1024**2)
    rsv = torch.cuda.max_memory_reserved() / (1024**2)
    return float(alloc), float(rsv)

