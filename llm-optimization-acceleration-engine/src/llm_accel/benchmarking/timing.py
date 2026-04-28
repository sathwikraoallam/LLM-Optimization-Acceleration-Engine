from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class TimingResult:
    latencies_ms: list[float]

    def p50_ms(self) -> float:
        return float(np.percentile(np.asarray(self.latencies_ms, dtype=np.float64), 50))

    def p95_ms(self) -> float:
        return float(np.percentile(np.asarray(self.latencies_ms, dtype=np.float64), 95))


def time_cuda(fn, *, iters: int) -> TimingResult:
    lat: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        lat.append(float(start.elapsed_time(end)))
    return TimingResult(latencies_ms=lat)


def time_cpu(fn, *, iters: int) -> TimingResult:
    lat: list[float] = []
    for _ in range(iters):
        t0 = perf_counter()
        fn()
        t1 = perf_counter()
        lat.append((t1 - t0) * 1e3)
    return TimingResult(latencies_ms=lat)

