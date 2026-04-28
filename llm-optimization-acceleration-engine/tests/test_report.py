from pathlib import Path

import pandas as pd

from llm_accel.benchmarking.report import generate_report


def test_generate_report_from_csv(tmp_path: Path) -> None:
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()
    df = pd.DataFrame(
        [
            {
                "variant": "dense",
                "backend": "torch_eager",
                "batch": 1,
                "seq_len": 8,
                "p50_ms": 1.0,
                "p95_ms": 1.2,
                "tokens_per_sec": 8000.0,
                "peak_allocated_mb": None,
                "peak_reserved_mb": None,
            }
        ]
    )
    df.to_csv(inp / "results.csv", index=False)
    generate_report(input_dir=inp, output_dir=out, title="t")
    assert (out / "REPORT.md").exists()
    assert (out / "latency_p50.png").exists()

