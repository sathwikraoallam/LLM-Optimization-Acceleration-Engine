from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from llm_accel.configs.base import YAMLModel


class ModelConfig(YAMLModel):
    vocab_size: int = 8192
    max_seq_len: int = 256
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    d_ff: int = 1536
    dropout: float = 0.0


class OptimConfig(YAMLModel):
    lr: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8


class DataConfig(YAMLModel):
    seed: int = 1337
    steps: int = 200
    batch_size: int = 16
    seq_len: int = 128


class AMPConfig(YAMLModel):
    enabled: bool = True
    dtype: Literal["fp16", "bf16"] = "bf16"


class TrainConfig(YAMLModel):
    run_name: str = "train_small"
    out_dir: Path = Path("artifacts/train/train_small")
    device: str = "cuda"

    model: ModelConfig = Field(default_factory=ModelConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    amp: AMPConfig = Field(default_factory=AMPConfig)

    grad_accum_steps: int = 1
    clip_grad_norm: float | None = 1.0
    log_every: int = 10
    save_every: int = 100


class CheckpointMeta(BaseModel):
    step: int
    tokens_seen: int

