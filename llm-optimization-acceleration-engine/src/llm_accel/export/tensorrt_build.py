from __future__ import annotations

import logging
from pathlib import Path

from llm_accel.common.checks import module_available
from llm_accel.configs.export import ExportTensorRTConfig

log = logging.getLogger("llm_accel.export.tensorrt")


def build_tensorrt_engine(cfg: ExportTensorRTConfig) -> None:
    if not module_available("tensorrt"):
        raise RuntimeError(
            "TensorRT Python bindings not available. "
            "Install TensorRT for your platform, then re-run `llm-accel export tensorrt`."
        )
    import tensorrt as trt  # type: ignore

    onnx_path = Path(cfg.onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    engine_path = Path(cfg.engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    ok = parser.parse(onnx_path.read_bytes())
    if not ok:
        msgs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT failed to parse ONNX:\n{msgs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(cfg.max_workspace_gb * (1024**3)))
    if cfg.fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    # Static shapes for now.
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    profile.set_shape(inp.name, (cfg.batch, cfg.seq_len), (cfg.batch, cfg.seq_len), (cfg.batch, cfg.seq_len))
    config.add_optimization_profile(profile)

    log.info("Building TensorRT engine (fp16=%s, workspace=%.2fGB)...", cfg.fp16, cfg.max_workspace_gb)
    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("TensorRT build_engine returned None.")

    engine_path.write_bytes(engine.serialize())
    log.info("Wrote TensorRT engine: %s", str(engine_path))

