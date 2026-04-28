from __future__ import annotations

import math

import torch


def global_magnitude_prune_(model: torch.nn.Module, *, amount: float) -> int:
    """
    In-place unstructured pruning by global magnitude thresholding.
    Sets the smallest-|w| weights to exactly 0.0.

    Returns number of pruned elements.
    """
    if not (0.0 <= amount < 1.0):
        raise ValueError("amount must be in [0,1)")

    params: list[torch.Tensor] = []
    for p in model.parameters():
        if p.is_floating_point() and p.requires_grad:
            params.append(p.data)

    if not params:
        return 0

    flat = torch.cat([p.detach().abs().flatten() for p in params])
    k = int(math.floor(amount * flat.numel()))
    if k <= 0:
        return 0

    thresh = torch.kthvalue(flat, k).values.item()
    pruned = 0
    for p in params:
        mask = p.detach().abs() <= thresh
        pruned += int(mask.sum().item())
        p[mask] = 0.0
    return pruned

