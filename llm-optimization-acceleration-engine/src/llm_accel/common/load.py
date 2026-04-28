from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from llm_accel.configs.train import ModelConfig
from llm_accel.models.gpt import GPTConfig, GPTModel

log = logging.getLogger("llm_accel.load")


def build_model_from_cfg(model_cfg: ModelConfig) -> GPTModel:
    cfg = GPTConfig(
        vocab_size=model_cfg.vocab_size,
        max_seq_len=model_cfg.max_seq_len,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        d_model=model_cfg.d_model,
        d_ff=model_cfg.d_ff,
        dropout=model_cfg.dropout,
    )
    return GPTModel(cfg)


def load_checkpoint_weights(
    *,
    checkpoint_path: Path,
    model: torch.nn.Module,
    map_location: str | torch.device,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(payload["model"])
    return payload

