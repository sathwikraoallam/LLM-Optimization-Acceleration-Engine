from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from llm_accel.common.checks import module_available

log = logging.getLogger("llm_accel.inference")


@dataclass(frozen=True)
class InferenceOutput:
    logits: torch.Tensor  # [B,T,V] on same device as runner


class BaseRunner(Protocol):
    def run(self, input_ids: torch.Tensor) -> InferenceOutput: ...


class TorchEagerRunner:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model.eval()

    @torch.no_grad()
    def run(self, input_ids: torch.Tensor) -> InferenceOutput:
        logits = self.model(input_ids)
        return InferenceOutput(logits=logits)


class TorchCompileRunner:
    def __init__(self, model: torch.nn.Module) -> None:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch build.")
        self.model = torch.compile(model.eval())  # type: ignore[attr-defined]

    @torch.no_grad()
    def run(self, input_ids: torch.Tensor) -> InferenceOutput:
        logits = self.model(input_ids)
        return InferenceOutput(logits=logits)


class OnnxRuntimeRunner:
    def __init__(self, *, onnx_path: Path, device: torch.device) -> None:
        if not module_available("onnxruntime"):
            raise RuntimeError("onnxruntime is not installed.")
        import onnxruntime as ort

        providers: list[str]
        if device.type == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)
        self.device = device

        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def run(self, input_ids: torch.Tensor) -> InferenceOutput:
        # ORT expects numpy on host.
        x = input_ids.detach().to("cpu").numpy().astype(np.int64)
        (logits_np,) = self.sess.run([self.output_name], {self.input_name: x})
        logits = torch.from_numpy(logits_np).to(self.device)
        return InferenceOutput(logits=logits)


class TensorRTRunner:
    def __init__(self, *, engine_path: Path, device: torch.device) -> None:
        if device.type != "cuda":
            raise RuntimeError("TensorRT runner requires CUDA device.")
        if not module_available("tensorrt"):
            raise RuntimeError("TensorRT Python bindings not available.")

        import tensorrt as trt  # type: ignore

        self.trt = trt
        self.device = device

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine_bytes = Path(engine_path).read_bytes()
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine.")
        self.engine = engine
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context.")

        # For this repo we use a simple static-shape engine with one input/one output.
        self.input_idx = 0
        self.output_idx = 1

        if self.engine.num_bindings < 2:
            raise RuntimeError("Expected at least 2 bindings (input, output).")

        self.input_name = self.engine.get_binding_name(self.input_idx)
        self.output_name = self.engine.get_binding_name(self.output_idx)

    def run(self, input_ids: torch.Tensor) -> InferenceOutput:
        x = input_ids.contiguous()
        if x.device.type != "cuda":
            x = x.to(self.device)

        # TensorRT generally expects INT32 for token ids.
        if x.dtype != torch.int32:
            x = x.to(torch.int32)

        b, t = x.shape

        # If engine has dynamic shapes, set them.
        if any(d < 0 for d in self.engine.get_binding_shape(self.input_idx)):
            ok = self.context.set_binding_shape(self.input_idx, (b, t))
            if not ok:
                raise RuntimeError("Failed to set TensorRT binding shape.")

        out_shape = tuple(int(d) for d in self.context.get_binding_shape(self.output_idx))
        if len(out_shape) != 3:
            raise RuntimeError(f"Unexpected TensorRT output rank: {out_shape}")

        out_dtype_trt = self.engine.get_binding_dtype(self.output_idx)
        # Map TensorRT dtype to torch dtype.
        trt = self.trt
        if out_dtype_trt == trt.float16:
            out_dtype = torch.float16
        elif out_dtype_trt == trt.float32:
            out_dtype = torch.float32
        else:
            raise RuntimeError(f"Unsupported TensorRT output dtype: {out_dtype_trt}")

        y = torch.empty(out_shape, device=self.device, dtype=out_dtype)

        bindings = [0] * self.engine.num_bindings
        bindings[self.input_idx] = int(x.data_ptr())
        bindings[self.output_idx] = int(y.data_ptr())

        # Use the current PyTorch CUDA stream for correct synchronization semantics.
        stream_handle = torch.cuda.current_stream(device=self.device).cuda_stream
        ok = self.context.execute_async_v2(bindings=bindings, stream_handle=stream_handle)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v2 failed.")

        return InferenceOutput(logits=y)

