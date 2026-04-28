from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer

from llm_accel.benchmarking.run import run_benchmark
from llm_accel.benchmarking.report import generate_report
from llm_accel.configs.bench import BenchConfig
from llm_accel.configs.export import ExportOnnxConfig, ExportTensorRTConfig
from llm_accel.configs.prune import PruneConfig
from llm_accel.configs.train import TrainConfig
from llm_accel.export.onnx_export import export_onnx_and_validate
from llm_accel.export.tensorrt_build import build_tensorrt_engine
from llm_accel.logging_utils import LoggingConfig, setup_logging
from llm_accel.pruning.run import run_pruning
from llm_accel.training.run import run_training

app = typer.Typer(add_completion=False, help="LLM Acceleration Engine CLI")
export_app = typer.Typer(add_completion=False, help="Export utilities (ONNX, TensorRT)")
app.add_typer(export_app, name="export")

log = logging.getLogger("llm_accel.cli")


def _init_logging(verbose: bool) -> None:
    setup_logging(LoggingConfig(level="DEBUG" if verbose else "INFO"))


@app.command("train")
def train(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    cfg = TrainConfig.from_yaml(config)
    log.info("Starting training: %s", cfg.run_name)
    run_training(cfg)


@app.command("prune")
def prune(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    cfg = PruneConfig.from_yaml(config)
    log.info("Starting pruning: %s", cfg.run_name)
    run_pruning(cfg)


@export_app.command("onnx")
def export_onnx(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    cfg = ExportOnnxConfig.from_yaml(config)
    log.info("Exporting ONNX: %s", cfg.run_name)
    export_onnx_and_validate(cfg)


@export_app.command("tensorrt")
def export_tensorrt(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    cfg = ExportTensorRTConfig.from_yaml(config)
    log.info("Building TensorRT engine: %s", cfg.run_name)
    build_tensorrt_engine(cfg)


@app.command("infer")
def infer(
    backend: str = typer.Argument(..., help="torch_eager|torch_compile|onnxruntime|tensorrt"),
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    # For now, inference uses the benchmark harness in single-point mode.
    _init_logging(verbose)
    cfg = BenchConfig.from_yaml(config)
    cfg = cfg.model_copy(update={"backend": backend})
    run_benchmark(cfg, single_point=True)


@app.command("benchmark")
def benchmark(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    cfg = BenchConfig.from_yaml(config)
    run_benchmark(cfg, single_point=False)


@app.command("report")
def report(
    input: Path = typer.Option(..., "--input", exists=True, file_okay=False),
    output: Path = typer.Option(..., "--output"),
    title: Optional[str] = typer.Option(None, "--title"),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    _init_logging(verbose)
    generate_report(input_dir=input, output_dir=output, title=title)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

