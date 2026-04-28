from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from llm_accel.configs.base import YAMLModel


class BenchConfig(YAMLModel):
    run_name: str = "bench"
    checkpoint: Path = Path("artifacts/train/train_small/checkpoints/latest.pt")
    pruned_checkpoint: Path | None = None
    onnx_path: Path = Path("artifacts/export/model.onnx")
    trt_engine_path: Path = Path("artifacts/export/model.engine")
    device: str = "cuda"

    # Backward-compatible single-backend selection.
    backend: Literal["torch_eager", "torch_compile", "onnxruntime", "tensorrt"] = "torch_eager"
    # Preferred: benchmark all listed backends.
    backends: list[Literal["torch_eager", "torch_compile", "onnxruntime", "tensorrt"]] = Field(
        default_factory=lambda: ["torch_eager", "torch_compile", "onnxruntime", "tensorrt"]
    )

    warmup_iters: int = 10
    iters: int = 50

    batches: list[int] = Field(default_factory=lambda: [1, 4, 8])
    seq_lens: list[int] = Field(default_factory=lambda: [32, 64, 128])

    out_dir: Path = Path("artifacts/bench/latest")

