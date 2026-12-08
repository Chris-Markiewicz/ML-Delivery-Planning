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


def test_model_assigns_low_probability_to_far_rank_stops(make_synthetic_route):
    import dataclasses

    routes = []
    for i in range(12):
        r = make_synthetic_route(f"FAR{i}", f"2018-07-{i + 1:02d}", n_stops=25, seed=i)
        # Swap one transition so a real positive jumps past top-15 nearest neighbors
        seq = list(r.actual_sequence)
        seq[2], seq[-1] = seq[-1], seq[2]
        routes.append(dataclasses.replace(r, actual_sequence=seq))

    model = EdgePreferenceModel(k_negatives=15)
    model.fit(routes[:9], routes[9:], alpha_grid=(0.0, 0.5), solver_time_limit_ms=30)

    probe_route = routes[-1]
    ids = list(probe_route.stops.keys())
    probs = model.predict_edge_probs(probe_route, ids, zone_only=False)
    # Compare average predicted prob for nearest neighbor (rank 0) vs farthest stop (rank N-2)
    near_probs, far_probs = [], []
    for i, u in enumerate(ids):
        ranked = sorted((j for j in range(len(ids)) if j != i), key=lambda j: probe_route.travel_times[u][ids[j]])
        near_probs.append(probs[i, ranked[0]])
        far_probs.append(probs[i, ranked[-1]])
    assert float(sum(far_probs) / len(far_probs)) < float(sum(near_probs) / len(near_probs))
    assert float(sum(far_probs) / len(far_probs)) < 0.25


def test_parse_zone_coords_extracts_grid_components():
    from planner.features import ZONE_FEATURE_NAMES, parse_zone_coords

    assert len(ZONE_FEATURE_NAMES) == 10
    assert parse_zone_coords("B-36.2G") == ("B", 36, 2, 7)
    assert parse_zone_coords("UNKNOWN") == ("", -999, -999, -999)


def test_hierarchical_zone_order_guides_serpentine_route():
    import math
    from planner.data import Route, Stop

    def make_serpentine_route(route_id: str, date_str: str) -> Route:
        zones = ["A-1.1A", "A-1.2A", "A-1.2B", "A-1.1B"]
        coords = {
            "D0": (34.00, -118.00),
            "A-1.1A": (34.01, -118.01),
            "A-1.2A": (34.02, -118.01),
            "A-1.2B": (34.02, -118.02),
            "A-1.1B": (34.01, -118.02),
        }
        stops = {
            "D0": Stop("D0", 34.00, -118.00, "Station", "UNKNOWN", "UNKNOWN", 0, 0.0, 0.0, None, None)
        }
        seq = ["D0"]
        idx = 1
        for z in zones:
            lat, lng = coords[z]
            for k in range(3):
                sid = f"S{idx:02d}"
                stops[sid] = Stop(
                    sid,
                    lat + 0.0002 * k,
                    lng + 0.0002 * k,
                    "Dropoff",
                    z,
                    "A-1",
                    1,
                    1000.0,
                    60.0,
                    None,
                    None,
                )
                seq.append(sid)
                idx += 1
        all_ids = list(stops.keys())
        tt = {}
        for u in all_ids:
            tt[u] = {}
            for v in all_ids:
                if u == v:
                    tt[u][v] = 0.0
                else:
                    d = math.hypot(stops[u].lat - stops[v].lat, stops[u].lng - stops[v].lng) * 111000.0
                    tt[u][v] = max(15.0, round(d / 10.0, 1))
        return Route(route_id, "ST1", date_str, "08:00:00", "High", "D0", stops, tt, seq)

    train = [make_serpentine_route(f"ST{i}", f"2018-07-{i + 1:02d}") for i in range(8)]
    val = [make_serpentine_route(f"SV{i}", f"2018-08-{i + 1:02d}") for i in range(3)]
    model = EdgePreferenceModel()
    summary = model.fit(train, val, alpha_grid=(0.0, 0.25), solver_time_limit_ms=40)
    assert model.zone_clf is not None
    assert "val_zone_auc" in summary
    assert "best_gamma" in summary

    ranks, start_z = model.solve_zone_order(val[0], list(val[0].stops.keys()), start_stop_id=val[0].depot_id)
    assert ranks[start_z] == 0
    assert set(ranks.keys()) == {start_z, "A-1.1A", "A-1.2A", "A-1.2B", "A-1.1B"}
