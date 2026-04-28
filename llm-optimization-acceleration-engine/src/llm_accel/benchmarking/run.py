from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import torch

from llm_accel.configs.bench import BenchConfig
from llm_accel.configs.train import TrainConfig
from llm_accel.common.device import resolve_device
from llm_accel.common.io import write_json
from llm_accel.common.load import build_model_from_cfg, load_checkpoint_weights
from llm_accel.common.checks import module_available
from llm_accel.inference.runners import (
    OnnxRuntimeRunner,
    TensorRTRunner,
    TorchCompileRunner,
    TorchEagerRunner,
)
from llm_accel.export.tensorrt_build import build_tensorrt_engine
from llm_accel.training.metrics import cuda_peak_memory_mb
from llm_accel.benchmarking.timing import time_cpu, time_cuda

log = logging.getLogger("llm_accel.benchmarking")

def _export_onnx_for_checkpoint(
    *,
    checkpoint: Path,
    onnx_path: Path,
    device: torch.device,
    train_cfg: TrainConfig,
    batch: int,
    seq_len: int,
) -> None:
    model = build_model_from_cfg(train_cfg.model).to(device).eval()
    _ = load_checkpoint_weights(checkpoint_path=checkpoint, model=model, map_location=device)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randint(
        0,
        train_cfg.model.vocab_size,
        (batch, seq_len),
        device=device,
        dtype=torch.int32,
    )
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}}
    torch.onnx.export(
        model,
        (x,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )


def run_benchmark(cfg: BenchConfig, *, single_point: bool) -> None:
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(cfg.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    train_dir = ckpt_path.parent.parent
    train_cfg_path = train_dir / "config.json"
    if not train_cfg_path.exists():
        raise FileNotFoundError(f"Missing training config next to checkpoint: {train_cfg_path}")
    train_cfg = TrainConfig.model_validate_json(train_cfg_path.read_text())

    backends = [cfg.backend] if single_point else cfg.backends

    variants: list[tuple[str, Path]] = [("dense", ckpt_path)]
    if cfg.pruned_checkpoint is not None:
        p = Path(cfg.pruned_checkpoint)
        if not p.exists():
            raise FileNotFoundError(f"Pruned checkpoint not found: {p}")
        variants.append(("pruned", p))

    batches = cfg.batches[:1] if single_point else cfg.batches
    seq_lens = cfg.seq_lens[:1] if single_point else cfg.seq_lens

    rows: list[dict] = []
    for variant_name, variant_ckpt in variants:
        # Lazily build runners per backend for this variant.
        # Torch backends use model weights directly; ORT/TRT use exported artifacts per variant.
        model = build_model_from_cfg(train_cfg.model).to(device).eval()
        _ = load_checkpoint_weights(checkpoint_path=variant_ckpt, model=model, map_location=device)

        # Prepare per-variant onnx/engine paths inside out_dir to avoid collisions.
        variant_onnx = out_dir / f"{variant_name}.onnx"
        variant_engine = out_dir / f"{variant_name}.engine"

        for backend in backends:
            runner = None
            if backend == "torch_eager":
                runner = TorchEagerRunner(model)
            elif backend == "torch_compile":
                runner = TorchCompileRunner(model)
            elif backend == "onnxruntime":
                if not module_available("onnxruntime"):
                    log.warning("Skipping onnxruntime backend (onnxruntime not installed).")
                    continue
                _export_onnx_for_checkpoint(
                    checkpoint=variant_ckpt,
                    onnx_path=variant_onnx,
                    device=device,
                    train_cfg=train_cfg,
                    batch=max(batches),
                    seq_len=max(seq_lens),
                )
                runner = OnnxRuntimeRunner(onnx_path=variant_onnx, device=device)
            elif backend == "tensorrt":
                if device.type != "cuda":
                    log.warning("Skipping tensorrt backend (requires CUDA).")
                    continue
                if not module_available("tensorrt"):
                    log.warning("Skipping tensorrt backend (tensorrt not installed).")
                    continue
                _export_onnx_for_checkpoint(
                    checkpoint=variant_ckpt,
                    onnx_path=variant_onnx,
                    device=device,
                    train_cfg=train_cfg,
                    batch=max(batches),
                    seq_len=max(seq_lens),
                )
            else:
                raise ValueError(f"Unknown backend: {backend}")

            # TensorRT runner needs a real engine. Build it with a real config object.
            if backend == "tensorrt":
                from llm_accel.configs.export import ExportTensorRTConfig

                trt_cfg = ExportTensorRTConfig(
                    onnx_path=variant_onnx,
                    engine_path=variant_engine,
                    fp16=True,
                    max_workspace_gb=2.0,
                    batch=max(batches),
                    seq_len=max(seq_lens),
                )
                build_tensorrt_engine(trt_cfg)
                runner = TensorRTRunner(engine_path=variant_engine, device=device)

            assert runner is not None

            for b in batches:
                for t in seq_lens:
                    x = torch.randint(
                        0, train_cfg.model.vocab_size, (b, t), device=device, dtype=torch.int32
                    )

                    def fn() -> None:
                        _ = runner.run(x)

                    for _ in range(cfg.warmup_iters):
                        fn()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                    timing = (
                        time_cuda(fn, iters=cfg.iters)
                        if device.type == "cuda"
                        else time_cpu(fn, iters=cfg.iters)
                    )
                    p50 = timing.p50_ms()
                    p95 = timing.p95_ms()

                    tokens = b * t
                    tok_s = (tokens / (p50 / 1e3)) if p50 > 0 else 0.0
                    peak_alloc, peak_rsv = cuda_peak_memory_mb()

                    row = {
                        "variant": variant_name,
                        "checkpoint": str(variant_ckpt),
                        "backend": backend,
                        "batch": b,
                        "seq_len": t,
                        "p50_ms": p50,
                        "p95_ms": p95,
                        "tokens_per_sec": tok_s,
                        "peak_allocated_mb": peak_alloc,
                        "peak_reserved_mb": peak_rsv,
                    }
                    rows.append(row)
                    log.info(
                        "bench variant=%s backend=%s b=%d t=%d p50=%.3fms p95=%.3fms tok/s=%.1f",
                        variant_name,
                        backend,
                        b,
                        t,
                        p50,
                        p95,
                        tok_s,
                    )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "results.csv"
    json_path = out_dir / "results.json"
    df.to_csv(csv_path, index=False)
    write_json(json_path, {"config": cfg.to_yaml_dict(), "rows": rows})
    log.info("Wrote benchmark results: %s and %s", str(csv_path), str(json_path))

