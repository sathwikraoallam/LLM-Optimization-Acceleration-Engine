from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from llm_accel.configs.export import ExportOnnxConfig
from llm_accel.configs.train import TrainConfig
from llm_accel.common.device import resolve_device
from llm_accel.common.io import write_json
from llm_accel.common.load import build_model_from_cfg, load_checkpoint_weights

log = logging.getLogger("llm_accel.export.onnx")


def export_onnx_and_validate(cfg: ExportOnnxConfig) -> None:
    device = resolve_device(cfg.device)
    ckpt_path = Path(cfg.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    train_dir = ckpt_path.parent.parent
    train_cfg_path = train_dir / "config.json"
    if not train_cfg_path.exists():
        raise FileNotFoundError(f"Missing training config next to checkpoint: {train_cfg_path}")
    train_cfg = TrainConfig.model_validate_json(train_cfg_path.read_text())

    model = build_model_from_cfg(train_cfg.model).to(device).eval()
    _ = load_checkpoint_weights(checkpoint_path=ckpt_path, model=model, map_location=device)

    onnx_path = Path(cfg.onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Use int32 input for TensorRT friendliness; model casts to int64 internally.
    input_ids = torch.randint(
        0,
        train_cfg.model.vocab_size,
        (cfg.batch, cfg.seq_len),
        device=device,
        dtype=torch.int32,
    )

    # Export: dynamic batch/seq to support sweeps without re-export.
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}}

    torch.onnx.export(
        model,
        (input_ids,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=cfg.opset,
        do_constant_folding=True,
    )
    log.info("Wrote ONNX: %s", str(onnx_path))

    # Validate vs PyTorch
    with torch.no_grad():
        ref = model(input_ids).detach().float().cpu().numpy()

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.type == "cuda"
        else ["CPUExecutionProvider"]
    )
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)
    out = sess.run(None, {"input_ids": input_ids.detach().cpu().numpy().astype(np.int32)})[0]

    max_abs = float(np.max(np.abs(ref - out)))
    ok = bool(np.allclose(ref, out, rtol=cfg.rtol, atol=cfg.atol))

    report = {
        "checkpoint": str(ckpt_path),
        "onnx_path": str(onnx_path),
        "device": str(device),
        "input_shape": [cfg.batch, cfg.seq_len],
        "opset": cfg.opset,
        "rtol": cfg.rtol,
        "atol": cfg.atol,
        "max_abs_err": max_abs,
        "allclose": ok,
        "providers": providers,
    }
    write_json(onnx_path.with_suffix(".validation.json"), report)
    if not ok:
        raise RuntimeError(
            "ONNX validation failed vs PyTorch. "
            f"max_abs_err={max_abs:.4e} report={onnx_path.with_suffix('.validation.json')}"
        )
    log.info("ONNX validation OK. max_abs_err=%.4e", max_abs)

