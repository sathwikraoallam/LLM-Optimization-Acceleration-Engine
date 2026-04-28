from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchRow:
    backend: str
    batch: int
    seq_len: int
    p50_ms: float
    p95_ms: float
    tokens_per_sec: float
    peak_allocated_mb: float | None
    peak_reserved_mb: float | None

