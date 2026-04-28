from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

log = logging.getLogger("llm_accel.benchmarking.report")


def generate_report(*, input_dir: Path, output_dir: Path, title: str | None) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = input_dir / "results.csv"
    json_path = input_dir / "results.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing benchmark CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise RuntimeError("Benchmark CSV is empty.")

    backends = sorted(df["backend"].unique().tolist())
    variants = sorted(df["variant"].unique().tolist()) if "variant" in df.columns else ["run"]
    ttl = title or f"Benchmark report ({', '.join(backends)})"

    # Plot latency vs seq_len for each (variant, backend) at smallest batch.
    fig_path = output_dir / "latency_p50.png"
    plt.figure(figsize=(8, 5))
    for variant in variants:
        for backend in backends:
            if "variant" in df.columns:
                sub = df[(df["variant"] == variant) & (df["backend"] == backend)]
            else:
                sub = df[df["backend"] == backend]
            if sub.empty:
                continue
            bmin = int(sub["batch"].min())
            sub = sub[sub["batch"] == bmin].sort_values("seq_len")
            plt.plot(
                sub["seq_len"],
                sub["p50_ms"],
                marker="o",
                label=f"{variant}/{backend} (b={bmin})",
            )
    plt.xlabel("sequence length")
    plt.ylabel("p50 latency (ms)")
    plt.title(ttl)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    md_path = output_dir / "REPORT.md"
    md = [
        f"## {ttl}",
        "",
        "### Artifacts",
        f"- Input: `{str(input_dir)}`",
        f"- CSV: `{str(csv_path)}`",
        f"- JSON: `{str(json_path)}`" if json_path.exists() else "- JSON: (missing)",
        f"- Plot: `{str(fig_path)}`",
        "",
        "### Summary (p50)",
        "",
    ]
    for variant in variants:
        for backend in backends:
            if "variant" in df.columns:
                sub = df[(df["variant"] == variant) & (df["backend"] == backend)]
            else:
                sub = df[df["backend"] == backend]
            if sub.empty:
                continue
            bmax = int(sub["batch"].max())
            tmax = int(sub["seq_len"].max())
            row = sub[(sub["batch"] == bmax) & (sub["seq_len"] == tmax)].iloc[0]
            md.append(
                f"- **{variant}/{backend}** @ b={bmax}, t={tmax}: "
                f"p50={row['p50_ms']:.3f}ms, p95={row['p95_ms']:.3f}ms, "
                f"tok/s={row['tokens_per_sec']:.1f}"
            )

    md.append("")
    md.append("### Notes")
    md.append("- Latency timing uses CUDA events (CUDA) or wall-clock (CPU).")
    md.append("- Unstructured sparsity does not guarantee speedup without backend kernel support.")
    md_path.write_text("\n".join(md))

    log.info("Wrote report: %s", str(md_path))

