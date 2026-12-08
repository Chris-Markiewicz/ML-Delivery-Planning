"""Tests for ZoneMarkov priors, 12-feature edge extractor, and LightGBM edge scorer."""

from __future__ import annotations

import math
from pathlib import Path

from planner.features import FEATURE_NAMES, ZoneMarkov
from planner.model import EdgePreferenceModel
from planner.solver import raw_cost_matrix


def test_zone_markov_fallback_no_high_routes_and_unseen_zone(make_synthetic_route):
    routes = [
        make_synthetic_route(f"R{i}", f"2018-07-0{i + 1}", route_score="Medium", seed=i)
        for i in range(4)
    ]
    zm = ZoneMarkov().fit(routes)
    lp = zm.log_prob("UNSEEN_A", "UNSEEN_B")
    slp = zm.superzone_log_prob("UNSEEN_A", "UNSEEN_B")
    assert math.isfinite(lp) and lp < 0.0
    assert math.isfinite(slp) and slp < 0.0


def test_feature_count_and_alpha_zero_matches_raw_travel_times(make_synthetic_route):
    train = [make_synthetic_route(f"T{i}", f"2018-07-{i + 1:02d}", seed=i) for i in range(12)]
    val = [make_synthetic_route(f"V{i}", f"2018-08-{i + 1:02d}", seed=100 + i) for i in range(4)]
    model = EdgePreferenceModel()
    summary = model.fit(train, val, alpha_grid=(0.0, 0.5, 1.0), solver_time_limit_ms=30)
    assert "val_auc" in summary and "best_alpha" in summary and "val_top1_acc" in summary
    assert len(FEATURE_NAMES) == 12
    assert len(model.feature_importances()) == 12

    stop_ids = list(val[0].stops.keys())
    c0 = model.build_cost_matrix(val[0], stop_ids, alpha=0.0)
    assert c0 == raw_cost_matrix(val[0], stop_ids)

    c_ml = model.build_cost_matrix(val[0], stop_ids, alpha=1.0)
    assert all(
        c_ml[i][j] >= c0[i][j]
        for i in range(len(stop_ids))
        for j in range(len(stop_ids))
    )

    c_zone = model.build_cost_matrix(val[0], stop_ids, alpha=1.0, zone_only=True)
    assert all(
        c_zone[i][j] >= c0[i][j]
        for i in range(len(stop_ids))
        for j in range(len(stop_ids))
    )


def test_model_save_and_load_roundtrip(tmp_path: Path, make_synthetic_route):
    train = [make_synthetic_route(f"T{i}", f"2018-07-{i + 1:02d}", seed=i) for i in range(10)]
    val = [make_synthetic_route(f"V{i}", f"2018-08-{i + 1:02d}", seed=50 + i) for i in range(3)]
    model = EdgePreferenceModel()
    model.fit(train, val, alpha_grid=(0.0, 0.5), solver_time_limit_ms=30)
    out = tmp_path / "model.pkl"
    model.save(out, metadata={"station": "ST1", "full": False})
    loaded = EdgePreferenceModel.load(out)
    assert loaded.best_alpha == model.best_alpha
    assert loaded.metadata["station"] == "ST1"


def test_stratified_tuning_sample_covers_multiple_stations(make_synthetic_route):
    from planner.model import _stratified_sample

    routes = [
        *[make_synthetic_route(f"A{i}", f"2018-07-{i + 1:02d}", station="AAA", seed=i) for i in range(10)],
        *[make_synthetic_route(f"Z{i}", f"2018-07-{i + 1:02d}", station="ZZZ", seed=50 + i) for i in range(10)],
    ]
    sampled = _stratified_sample(routes, limit=6)
    stations = {r.station_code for r in sampled}
    assert stations == {"AAA", "ZZZ"}
    assert len(sampled) == 6
