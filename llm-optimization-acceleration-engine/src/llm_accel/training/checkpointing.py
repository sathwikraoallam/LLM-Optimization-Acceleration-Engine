from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from llm_accel.configs.train import CheckpointMeta


def save_checkpoint(
    *,
    out_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    meta: CheckpointMeta,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"step_{meta.step:08d}.pt"
    latest = ckpt_dir / "latest.pt"

    payload: dict[str, Any] = {
        "meta": meta.model_dump(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, path)
    torch.save(payload, latest)
    (ckpt_dir / "latest.json").write_text(json.dumps(meta.model_dump(), indent=2))
    return path


def load_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    map_location: str | torch.device,
) -> CheckpointMeta:
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload and payload["optimizer"] is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    return CheckpointMeta.model_validate(payload["meta"])

