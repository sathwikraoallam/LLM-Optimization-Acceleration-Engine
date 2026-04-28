from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparsityReport:
    global_sparsity: float
    per_tensor: dict[str, float]


def tensor_sparsity(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    zeros = (x == 0).sum().item()
    return float(zeros) / float(x.numel())


def model_sparsity(model: torch.nn.Module) -> SparsityReport:
    per: dict[str, float] = {}
    total = 0
    zeros = 0
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        s = tensor_sparsity(p.detach())
        per[name] = s
        total += p.numel()
        zeros += int((p.detach() == 0).sum().item())
    g = float(zeros) / float(total) if total else 0.0
    return SparsityReport(global_sparsity=g, per_tensor=per)

