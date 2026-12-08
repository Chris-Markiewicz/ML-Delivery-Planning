"""Tests for ETA propagation, mid-day disruption simulator, and low-churn rerouter."""

from __future__ import annotations

import pytest

from planner.model import EdgePreferenceModel
from planner.rerouter import (
    SCENARIOS,
    benchmark_disruption,
    compute_etas,
    simulate_disruption,
)


def test_compute_etas_monotonic_and_p90_above_p50(make_synthetic_route):
    route = make_synthetic_route("ETA1", "2018-07-01", n_stops=8, seed=1)
    etas = compute_etas(route, route.actual_sequence)
    assert len(etas) == len(route.actual_sequence)
    assert etas[0]["eta_p50"] == 0.0
    for i in range(1, len(etas)):
        assert etas[i]["eta_p50"] >= etas[i - 1]["eta_p50"]
        assert etas[i]["eta_p90"] >= etas[i]["eta_p50"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_disruption_preserves_prefix_and_covers_all_stops(scenario, make_synthetic_route):
    routes = [make_synthetic_route(f"R{i}", f"2018-07-{i + 1:02d}", n_stops=12, seed=i) for i in range(10)]
    model = EdgePreferenceModel()
    model.fit(routes[:7], routes[7:], alpha_grid=(0.0, 0.5), solver_time_limit_ms=30)
    route = routes[0]
    res = benchmark_disruption(route, route.actual_sequence, model, scenario=scenario, beta=0.35, time_limit_ms=50)
    k = max(1, int(0.4 * len(route.actual_sequence)))
    for key in ("keep_plan", "naive_reroute", "low_churn_reroute"):
        seq = res[key]["sequence"]
        assert seq[: k + 1] == route.actual_sequence[: k + 1]
        assert len(seq) == len(route.actual_sequence) + (1 if scenario == "rush_stop" else 0)
    assert res["low_churn_reroute"]["runtime_ms"] < 500.0
    assert res["low_churn_reroute"]["churn_rate"] <= res["naive_reroute"]["churn_rate"] + 1e-9


def test_short_three_stop_route_disruption_does_not_crash(make_synthetic_route):
    route = make_synthetic_route("SHORT", "2018-07-01", n_stops=3, seed=9)
    disrupted, k, clock_k, keep_seq = simulate_disruption(route, route.actual_sequence, "rush_stop")
    assert len(keep_seq) == 4
    assert k == 1
    assert clock_k >= 0.0
    assert "RUSH_0" in disrupted.stops


def test_zone_slowdown_does_not_mutate_completed_prefix_etas(make_synthetic_route):
    routes = [make_synthetic_route(f"R{i}", f"2018-07-{i + 1:02d}", n_stops=12, seed=i) for i in range(10)]
    model = EdgePreferenceModel()
    model.fit(routes[:7], routes[7:], alpha_grid=(0.0, 0.5), solver_time_limit_ms=30)
    # Force all stops to share one zone so prefix and suffix share target_zone
    import dataclasses

    base = routes[0]
    same_zone_stops = {
        sid: dataclasses.replace(st, zone_id="Z-SHARED", superzone_id="Z-SHARED")
        for sid, st in base.stops.items()
    }
    route = dataclasses.replace(base, stops=same_zone_stops)
    before = compute_etas(route, route.actual_sequence)
    cmp = benchmark_disruption(route, route.actual_sequence, model, scenario="zone_slowdown", time_limit_ms=50)
    k = cmp["keep_plan"]["split_idx_k"]
    # Prefix arrival ETAs 0..k must remain identical to pre-disruption ETAs
    for idx in range(k + 1):
        assert cmp["keep_plan"]["etas"][idx]["eta_p50"] == pytest.approx(before[idx]["eta_p50"])
        assert cmp["low_churn_reroute"]["etas"][idx]["eta_p50"] == pytest.approx(before[idx]["eta_p50"])
