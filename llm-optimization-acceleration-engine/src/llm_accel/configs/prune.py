from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from llm_accel.configs.base import YAMLModel


class PruneConfig(YAMLModel):
    run_name: str = "prune_mag"
    in_checkpoint: Path = Path("artifacts/train/train_small/checkpoints/latest.pt")
    out_checkpoint: Path = Path("artifacts/pruned/pruned_latest.pt")
    device: str = "cuda"

    method: Literal["magnitude_unstructured", "structured_heads"] = "magnitude_unstructured"
    amount: float = Field(default=0.5, ge=0.0, le=0.99)  # fraction to prune

    # Structured pruning (heads): remove lowest-L2 heads per layer.
    heads_to_prune_per_layer: int = 1

