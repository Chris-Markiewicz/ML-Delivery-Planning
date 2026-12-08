"""End-to-end tests for CLI, Markdown benchmark report, and Folium HTML route map."""

from __future__ import annotations

from pathlib import Path

from planner.cli import main


def test_cli_end_to_end_train_evaluate_demo(synthetic_dataset_dir: Path, tmp_path: Path):
    model_path = tmp_path / "model.pkl"
    bench_path = tmp_path / "benchmark.md"
    html_path = tmp_path / "route_demo.html"

    rc_train = main(
        [
            "train",
            "--data-dir",
            str(synthetic_dataset_dir),
            "--station",
            "ST1",
            "--solver-ms",
            "30",
            "--out",
            str(model_path),
        ]
    )
    assert rc_train == 0
    assert model_path.exists()

    # Omit --station on evaluate and demo to verify metadata reuse from model.pkl
    rc_eval = main(
        [
            "evaluate",
            "--data-dir",
            str(synthetic_dataset_dir),
            "--model",
            str(model_path),
            "--solver-ms",
            "30",
            "--out",
            str(bench_path),
        ]
    )
    assert rc_eval == 0
    md = bench_path.read_text(encoding="utf-8")
    assert "Raw OR-Tools" in md
    assert "Zone-Markov OR-Tools" in md
    assert "ML-Guided OR-Tools" in md
    assert "Low-Churn ML Reroute" in md

    rc_demo = main(
        [
            "demo",
            "--data-dir",
            str(synthetic_dataset_dir),
            "--model",
            str(model_path),
            "--scenario",
            "dwell_delay",
            "--solver-ms",
            "30",
            "--out",
            str(html_path),
        ]
    )
    assert rc_demo == 0
    html = html_path.read_text(encoding="utf-8")
    for layer_name in ("Actual Driver", "Raw OR-Tools", "ML-Guided", "Disrupted Low-Churn Reroute"):
        assert layer_name in html
