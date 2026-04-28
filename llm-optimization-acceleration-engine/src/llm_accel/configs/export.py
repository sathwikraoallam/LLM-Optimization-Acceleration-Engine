from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from llm_accel.configs.base import YAMLModel


class ExportOnnxConfig(YAMLModel):
    run_name: str = "export_onnx"
    checkpoint: Path = Path("artifacts/train/train_small/checkpoints/latest.pt")
    device: str = "cuda"
    onnx_path: Path = Path("artifacts/export/model.onnx")

    batch: int = 1
    seq_len: int = 128
    opset: int = Field(default=17, ge=13, le=20)

    atol: float = 1e-3
    rtol: float = 1e-3


class ExportTensorRTConfig(YAMLModel):
    run_name: str = "export_trt"
    onnx_path: Path = Path("artifacts/export/model.onnx")
    engine_path: Path = Path("artifacts/export/model.engine")

    fp16: bool = True
    max_workspace_gb: float = 2.0
    # Static shapes for simplicity; benchmark harness handles sweeps by exporting multiple engines if desired.
    batch: int = 1
    seq_len: int = 128

    timing_cache_path: Path | None = None
    tactic_sources: Literal["default"] = "default"

