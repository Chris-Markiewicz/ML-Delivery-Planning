"""Tests for the constrained open-path OR-Tools solver."""

from __future__ import annotations

import dataclasses

from planner.solver import raw_cost_matrix, solve_route


def test_solver_visits_all_stops_once_starting_at_depot(make_synthetic_route):
    route = make_synthetic_route("R1", "2018-07-01", n_stops=12, seed=1)
    res = solve_route(route, time_limit_ms=250)
    assert res.sequence[0] == route.depot_id
    assert len(res.sequence) == len(route.stops)
    assert sorted(res.sequence) == sorted(route.stops.keys())
    assert res.runtime_ms >= 0.0


def test_solver_handles_infeasible_window_without_failing(make_synthetic_route):
    route = make_synthetic_route("R2", "2018-07-01", n_stops=8, seed=2)
    target = next(sid for sid in route.stops if sid != route.depot_id)
    bad_stop = dataclasses.replace(route.stops[target], window_start_sec=0.0, window_end_sec=1.0)
    route = dataclasses.replace(route, stops={**route.stops, target: bad_stop})
    res = solve_route(route, time_limit_ms=250)
    assert res.sequence[0] == route.depot_id
    assert sorted(res.sequence) == sorted(route.stops.keys())


def test_solver_handles_two_stop_and_constant_matrix(make_synthetic_route):
    route = make_synthetic_route("R3", "2018-07-01", n_stops=3, seed=3)
    sub = [route.depot_id, route.actual_sequence[1]]
    res = solve_route(route, stop_ids=sub, start_stop_id=route.depot_id, cost_matrix=[[0, 10], [10, 0]])
    assert res.sequence == sub
    raw = raw_cost_matrix(route, list(route.stops.keys()))
    assert len(raw) == len(route.stops)
    assert all(raw[i][i] == 0 for i in range(len(raw)))


def test_solver_supports_initial_sequence_warm_start_and_ignores_expired_negative_window(make_synthetic_route):
    route = make_synthetic_route("R4", "2018-07-01", n_stops=8, seed=4)
    ids = list(route.stops.keys())
    res = solve_route(route, stop_ids=ids, initial_sequence=route.actual_sequence, time_limit_ms=50)
    assert res.sequence[0] == route.depot_id
    assert sorted(res.sequence) == sorted(ids)

    # Expired negative window (-600s) must not crash or distort valid sequence
    target = route.actual_sequence[-1]
    expired = dataclasses.replace(route.stops[target], window_start_sec=-1200.0, window_end_sec=-600.0)
    route_exp = dataclasses.replace(route, stops={**route.stops, target: expired})
    res_exp = solve_route(route_exp, time_limit_ms=50)
    assert sorted(res_exp.sequence) == sorted(ids)
