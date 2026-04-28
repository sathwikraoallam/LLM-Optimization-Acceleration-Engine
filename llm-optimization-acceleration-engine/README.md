## llm-optimization-acceleration-engine

An ML-systems / GPU-optimization reference repository for taking a **decoder-only Transformer**
from:

- **training** (PyTorch + CUDA, mixed precision, grad accumulation, checkpointing)
to:
- **compression** (unstructured magnitude pruning + structured head pruning + sparsity accounting)
to:
- **deployment targets** (ONNX export + ONNX Runtime, TensorRT engine build + inference)
and finally:
- **rigorous benchmarking + reporting** (p50/p95 latency, throughput, GPU memory; JSON/CSV + plots + markdown reports)

This is designed to look like a real “LLM infra / acceleration” project: modular architecture,
typed configs, CLI-driven workflows, CI lint/type/test checks, and careful measurement discipline.

### What this project does (high level)

- **Implements a small GPT-style decoder** (`models/`) with:
  - Multi-head causal self-attention (SDPA when available)
  - Feed-forward network (GELU)
  - RMSNorm + residual connections
  - Weight tying (token embedding ↔ LM head)
- **Trains the model** (`training/`) on a deterministic synthetic next-token task to make runs reproducible.
- **Prunes weights / heads** (`pruning/`) and produces **sparsity reports** before/after.
- **Exports to ONNX** (`export/`) and validates outputs against PyTorch via ONNX Runtime.
- **Builds TensorRT engines** (`export/`) and runs TensorRT inference when bindings are available.
- **Benchmarks backends** (`benchmarking/`) across batch/sequence sweeps and generates reports.

### Practical use-cases

This repo is useful if you’re building or validating:

- **Backend parity & correctness gates**: “Does ORT/TensorRT match PyTorch within tolerance?”
- **Performance regression tracking**: “Did a model change hurt latency/throughput/memory?”
- **Compression experiments**: “What happens to quality proxy + performance when I prune?”
- **Deployment pipelines**: “How do I go from checkpoint → ONNX → TRT engine in a repeatable way?”
- **GPU measurement harnesses**: “How do I time kernels correctly (CUDA events + synchronize)?”

### Repository layout (clean architecture)

The Python package lives under `src/llm_accel/`:

- `models/`: small GPT-style decoder-only Transformer
- `training/`: training loop, AMP, gradient accumulation, checkpointing, metrics
- `pruning/`: unstructured magnitude pruning, structured head pruning, sparsity + eval deltas
- `export/`: ONNX export + ORT validation; TensorRT engine builder
- `inference/`: PyTorch eager, `torch.compile`, ONNX Runtime, TensorRT runners
- `benchmarking/`: warmup/measured harness + sweeps + JSON/CSV outputs + plots + markdown reports
- `configs/`: typed YAML configs (Pydantic)
- `cli.py`: Typer CLI (`llm-accel`)

### Diagrams

End-to-end pipeline:

```mermaid
flowchart LR
  A[Train: PyTorch + CUDA\nmixed precision + grad accum] --> B[Checkpoint\nartifacts/train/.../latest.pt]
  B --> C[Prune\nunstructured magnitude\nstructured heads]
  C --> D[Pruned checkpoint\nartifacts/pruned/*.pt\n+ sparsity report]
  B --> E[Export ONNX\n+ validate vs PyTorch]
  D --> E
  E --> F[ONNX Runtime inference]
  E --> G[TensorRT build\n(optional)]
  G --> H[TensorRT inference\n(optional)]
  B --> I[Benchmark\nmulti-backend sweeps]
  D --> I
  I --> J[CSV/JSON results\n+ plots + REPORT.md]
```

Architecture at a glance:

```mermaid
flowchart TB
  CLI[Typer CLI\nllm-accel] --> CFG[YAML configs\n(Pydantic)]
  CLI --> TRAIN[training/]
  CLI --> PRUNE[pruning/]
  CLI --> EXPORT[export/]
  CLI --> BENCH[benchmarking/]
  TRAIN --> MODEL[models/ GPT decoder]
  PRUNE --> MODEL
  EXPORT --> MODEL
  BENCH --> INF[inference/ runners]
  INF --> TORCH[PyTorch eager / torch.compile]
  INF --> ORT[ONNX Runtime]
  INF --> TRT[TensorRT]
```

### Setup

```bash
cd llm-optimization-acceleration-engine
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
pre-commit install
```

### Dependencies and optional accelerators

- **Required**: `torch`, `typer`, `pydantic`, `onnx`, `onnxruntime`, `numpy`, `pandas`, `matplotlib`
- **Optional**: TensorRT bindings (platform-specific)
  - If TensorRT is installed, `llm-accel export tensorrt` and the TensorRT backend in benchmarks will run.
  - If it’s not installed, TensorRT steps are **skipped or fail fast with a clear error**.

### CLI overview

Commands are designed to be composable and scriptable:

- `llm-accel train`
- `llm-accel prune`
- `llm-accel export onnx`
- `llm-accel export tensorrt`
- `llm-accel infer [backend]`
- `llm-accel benchmark`
- `llm-accel report`

### Quickstart (recommended workflow)

#### 1) Train (synthetic next-token task)

```bash
llm-accel train --config configs/train_small.yaml
```

Outputs:
- `artifacts/train/train_small/checkpoints/latest.pt`
- `artifacts/train/train_small/metrics.jsonl`
- `artifacts/train/train_small/config.json`

#### 2) Prune (unstructured magnitude)

```bash
llm-accel prune --config configs/prune_mag.yaml
```

Outputs:
- `artifacts/pruned/pruned_latest.pt`
- `artifacts/pruned/pruned_latest.sparsity.json` (global + per-tensor sparsity, eval before/after)

#### 3) Prune (structured heads)

This zeros out the least-important heads (by L2 score) per layer without changing tensor shapes.

```bash
llm-accel prune --config configs/prune_heads.yaml
```

Outputs:
- `artifacts/pruned/pruned_heads_latest.pt`
- `artifacts/pruned/pruned_heads_latest.sparsity.json`

#### 4) Export ONNX + validate outputs

```bash
llm-accel export onnx --config configs/export_onnx.yaml
```

Outputs:
- `artifacts/export/model.onnx`
- `artifacts/export/model.validation.json`

Validation checks:
- Runs PyTorch on a reference input
- Runs ONNX Runtime on the same input
- Asserts `allclose(rtol, atol)` and reports `max_abs_err`

#### 5) Build a TensorRT engine (optional)

```bash
llm-accel export tensorrt --config configs/export_trt.yaml
```

Outputs:
- `artifacts/export/model.engine`

Notes:
- TensorRT engines are generally **hardware/driver/TensorRT-version sensitive**.
- This repo intentionally keeps the build step explicit so you can plug it into a deployment pipeline.

#### 6) Benchmark and generate a report

```bash
llm-accel benchmark --config configs/bench.yaml
llm-accel report --input artifacts/bench/latest --output reports/latest
```

Outputs:
- `artifacts/bench/latest/results.csv`
- `artifacts/bench/latest/results.json`
- `reports/latest/latency_p50.png`
- `reports/latest/REPORT.md`

Benchmark behavior:
- Runs **warmup** iterations (not measured)
- Uses **CUDA event timing** on GPU, wall-clock timing on CPU
- Records **p50/p95 latency**, derived throughput, and CUDA peak memory
- Can compare **dense vs pruned** if `pruned_checkpoint` is set
- Skips unavailable backends (e.g., missing ORT/TensorRT) with a log warning

### Benchmarking methodology (why these choices)

Latency measurements are commonly wrong if you don’t synchronize correctly.
This repo uses:

- **CUDA events** for GPU timing (per-iteration) and `torch.cuda.synchronize()` to ensure correctness.
- **Warmup iterations** to stabilize caching, autotuning, compilation, and allocator behavior.
- **p50/p95** to capture tail latency (important for serving).
- **Peak allocated/reserved memory** to separate “active use” from allocator caching.

### Notes on sparsity (important)

Sparsity **does not automatically guarantee speedup**.

- **Unstructured sparsity** (random zeros) often needs sparse kernels (e.g., 2:4 / block-sparse) or backend support.
- **Structured pruning** (heads/channels) is more likely to yield speedups **only if** the model shapes are actually reduced
  (or the runtime recognizes and optimizes away the pruned structure).

This repo:
- Reports sparsity precisely (global + per-tensor)
- Provides before/after proxy evaluation on a deterministic synthetic task
- Benchmarks across backends so you can see what actually improves

### Configuration philosophy

All major workflows are driven by YAML configs in `configs/` and validated via Pydantic models in `src/llm_accel/configs/`.
This keeps runs reproducible and makes it easy to wire into CI or experiment runners.

### Development + quality gates

- **ruff**: formatting + linting
- **mypy**: strict type checking
- **pytest**: unit tests (dependency-aware; torch-dependent tests skip if torch isn’t installed)
- **GitHub Actions**: lint + type + test

```bash
make lint
make type
make test
```

### Troubleshooting

- **CUDA not available**: training/benchmarking will fall back to CPU (slower); TensorRT is skipped/disabled.
- **TensorRT missing**: TensorRT export/benchmark steps will explain how to install bindings and will not break non-TRT workflows.
- **ONNX Runtime CUDA EP not present**: ORT will use CPU EP; expect slower performance.

