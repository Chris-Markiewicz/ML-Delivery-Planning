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


def test_cli_raises_clean_error_on_empty_station_and_escapes_tooltip_html(synthetic_dataset_dir: Path, tmp_path: Path, make_synthetic_route):
    import dataclasses
    import pytest
    from planner.report import render_route_map
    from planner.rerouter import compute_etas

    model_path = tmp_path / "model.pkl"
    main(["train", "--data-dir", str(synthetic_dataset_dir), "--station", "ST1", "--solver-ms", "30", "--out", str(model_path)])

    with pytest.raises(RuntimeError, match="No valid routes"):
        main(["evaluate", "--data-dir", str(synthetic_dataset_dir), "--station", "NOPE", "--model", str(model_path), "--out", str(tmp_path / "b.md")])

    with pytest.raises(RuntimeError, match="No valid routes"):
        main(["demo", "--data-dir", str(synthetic_dataset_dir), "--station", "NOPE", "--model", str(model_path), "--out", str(tmp_path / "d.html")])

    route = make_synthetic_route("XSS1", "2018-07-01", n_stops=4, seed=1)
    bad_id = "<script>alert(1)</script>"
    old_id = route.actual_sequence[1]
    new_stops = {(bad_id if k == old_id else k): dataclasses.replace(v, stop_id=(bad_id if k == old_id else k)) for k, v in route.stops.items()}
    new_tt = {
        (bad_id if u == old_id else u): {(bad_id if v == old_id else v): val for v, val in row.items()}
        for u, row in route.travel_times.items()
    }
    new_seq = [bad_id if s == old_id else s for s in route.actual_sequence]
    xss_route = dataclasses.replace(route, stops=new_stops, travel_times=new_tt, actual_sequence=new_seq)
    out_html = render_route_map(
        tmp_path / "xss.html",
        xss_route,
        {"<img src=x>": (new_seq, compute_etas(xss_route, new_seq))},
        {"Scenario": "test"},
    )
    content = out_html.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in content
    assert "<img src=x>" not in content


def test_cli_multi_station_parallel_evaluate_writes_station_and_pareto_tables(
    synthetic_dataset_dir: Path, tmp_path: Path
):
    model_path = tmp_path / "multi_model.pkl"
    bench_path = tmp_path / "multi_benchmark.md"

    assert (
        main(
            [
                "train",
                "--data-dir",
                str(synthetic_dataset_dir),
                "--station",
                "ST1,ST2",
                "--solver-ms",
                "30",
                "--out",
                str(model_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "evaluate",
                "--data-dir",
                str(synthetic_dataset_dir),
                "--model",
                str(model_path),
                "--workers",
                "2",
                "--solver-ms",
                "30",
                "--out",
                str(bench_path),
            ]
        )
        == 0
    )
    md = bench_path.read_text(encoding="utf-8")
    assert "Per-Station Generalization" in md
    assert "ST1" in md
    assert "ST2" in md
    assert "Gamma Pareto Tradeoff" in md
