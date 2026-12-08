"""ETA uncertainty propagation, mid-day disruption simulator, and low-churn suffix rerouter."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter

import numpy as np

from planner.data import Route, Stop
from planner.features import haversine_m
from planner.metrics import edge_churn_rate, evaluate_eta_kpis, route_travel_time
from planner.model import EdgePreferenceModel
from planner.solver import solve_route

SCENARIOS: tuple[str, ...] = ("dwell_delay", "zone_slowdown", "rush_stop")
Z_90: float = 1.2816


def compute_etas(
    route: Route,
    sequence: list[str],
    start_time_sec: float = 0.0,
    sigma: float = 0.20,
) -> list[dict]:
    """Propagate P50 and P90 arrival ETAs and time-window risk flags along sequence."""
    # ponytail: analytical variance propagation stands in for a quantile regressor because
    # almrrc2021 lacks real arrival timestamps; swap in LightGBM quantile once GPS logs exist.
    rows: list[dict] = []
    if not sequence:
        return rows

    eta = float(start_time_sec)
    cum_var = 0.0

    for idx, sid in enumerate(sequence):
        if idx > 0:
            prev_id = sequence[idx - 1]
            dt = float(route.travel_times[prev_id][sid])
            svc = float(route.stops[prev_id].service_time_sec)
            eta += dt + svc
            cum_var += dt * dt + svc * svc

        p90 = eta + Z_90 * sigma * math.sqrt(cum_var)
        win_end = route.stops[sid].window_end_sec
        late_p50 = bool(win_end is not None and eta > win_end)
        at_risk_p90 = bool(win_end is not None and p90 > win_end)
        rows.append(
            {
                "stop_id": sid,
                "eta_p50": eta,
                "eta_p90": p90,
                "window_end_sec": win_end,
                "late_p50": late_p50,
                "at_risk_p90": at_risk_p90,
            }
        )
    return rows


def _estimate_route_speed_mps(route: Route) -> float:
    speeds: list[float] = []
    for u, v in zip(route.actual_sequence[:-1], route.actual_sequence[1:]):
        t = route.travel_times[u][v]
        if t > 1.0:
            su, sv = route.stops[u], route.stops[v]
            d = haversine_m(su.lat, su.lng, sv.lat, sv.lng)
            if d > 1.0:
                speeds.append(d / t)
    return float(np.median(speeds)) if speeds else 10.0


def simulate_disruption(
    route: Route,
    planned_seq: list[str],
    scenario: str,
    split_frac: float = 0.4,
    seed: int = 42,
) -> tuple[Route, int, float, list[str]]:
    """Inject a reproducible mid-day disruption at stop k and return (route, k, arrival_k, keep_plan_seq)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    if len(planned_seq) < 3:
        raise ValueError("Route must have at least 3 stops to simulate mid-day disruption")

    _ = seed  # reserved for stochastic extensions; all 3 v1 shocks are deterministic
    k = max(1, min(len(planned_seq) - 2, int(split_frac * len(planned_seq))))
    etas_before = compute_etas(route, planned_seq)
    clock_at_k = float(etas_before[k]["eta_p50"])
    anchor_id = planned_seq[k]

    if scenario == "dwell_delay":
        anchor = route.stops[anchor_id]
        delayed = dataclasses.replace(anchor, service_time_sec=anchor.service_time_sec + 1800.0)
        new_stops = {**route.stops, anchor_id: delayed}
        return dataclasses.replace(route, stops=new_stops), k, clock_at_k, list(planned_seq)

    if scenario == "zone_slowdown":
        prefix_set = set(planned_seq[: k + 1])
        rem_zones = [route.stops[sid].zone_id for sid in planned_seq[k + 1 :]]
        target_zone = Counter(rem_zones).most_common(1)[0][0]
        new_tt = {
            u: {
                v: (
                    val * 1.6
                    if (
                        u != v
                        and not (u in prefix_set and v in prefix_set)
                        and (route.stops[u].zone_id == target_zone or route.stops[v].zone_id == target_zone)
                    )
                    else val
                )
                for v, val in row.items()
            }
            for u, row in route.travel_times.items()
        }
        return dataclasses.replace(route, travel_times=new_tt), k, clock_at_k, list(planned_seq)

    # scenario == "rush_stop"
    rem_stops = [route.stops[sid] for sid in planned_seq[k + 1 :]]
    c_lat = float(np.mean([s.lat for s in rem_stops]))
    c_lng = float(np.mean([s.lng for s in rem_stops]))
    rush_id = "RUSH_0"
    depart_k = clock_at_k + route.stops[anchor_id].service_time_sec
    rush_stop = Stop(
        stop_id=rush_id,
        lat=c_lat,
        lng=c_lng,
        stop_type="Dropoff",
        zone_id="UNKNOWN",
        superzone_id="UNKNOWN",
        package_count=1,
        total_volume_cm3=1000.0,
        service_time_sec=180.0,
        window_start_sec=depart_k,
        window_end_sec=depart_k + 3600.0,
    )
    speed = max(2.0, _estimate_route_speed_mps(route))
    new_stops = {**route.stops, rush_id: rush_stop}
    new_tt = {u: dict(row) for u, row in route.travel_times.items()}
    new_tt[rush_id] = {rush_id: 0.0}
    for sid, st in route.stops.items():
        t_est = max(30.0, round(haversine_m(st.lat, st.lng, c_lat, c_lng) / speed, 1))
        new_tt[sid][rush_id] = t_est
        new_tt[rush_id][sid] = t_est

    keep_seq = [*planned_seq, rush_id]
    return dataclasses.replace(route, stops=new_stops, travel_times=new_tt), k, clock_at_k, keep_seq


def reroute_suffix(
    disrupted_route: Route,
    planned_seq: list[str],
    split_idx_k: int,
    clock_at_k: float,
    model: EdgePreferenceModel,
    beta: float = 0.35,
    time_limit_ms: int = 250,
) -> tuple[list[str], float]:
    """Re-optimize remaining suffix after split_idx_k with optional churn penalty beta."""
    prefix = planned_seq[: split_idx_k + 1]
    prefix_set = set(prefix)
    anchor_id = planned_seq[split_idx_k]
    remaining = [sid for sid in disrupted_route.stops if sid not in prefix_set]
    suffix_ids = [anchor_id, *remaining]

    cost_matrix = model.build_cost_matrix(disrupted_route, suffix_ids, zone_only=False)

    if beta > 0.0 and len(suffix_ids) > 2:
        pos_costs = [
            cost_matrix[i][j]
            for i in range(len(suffix_ids))
            for j in range(len(suffix_ids))
            if i != j and cost_matrix[i][j] > 0
        ]
        median_edge = float(np.median(pos_costs)) if pos_costs else 100.0
        churn_penalty = int(round(beta * median_edge))
        orig_suffix = planned_seq[split_idx_k:]
        orig_edges = set(zip(orig_suffix[:-1], orig_suffix[1:]))
        for i, u in enumerate(suffix_ids):
            for j, v in enumerate(suffix_ids):
                if i != j and (u, v) not in orig_edges:
                    cost_matrix[i][j] += churn_penalty

    orig_suffix = planned_seq[split_idx_k:]
    added = [sid for sid in remaining if sid not in set(orig_suffix)]
    seed_seq = [*orig_suffix, *added]

    res = solve_route(
        disrupted_route,
        cost_matrix=cost_matrix,
        stop_ids=suffix_ids,
        start_stop_id=anchor_id,
        start_time_sec=clock_at_k,
        time_limit_ms=time_limit_ms,
        initial_sequence=seed_seq,
    )
    full_seq = [*prefix[:-1], *res.sequence]
    return full_seq, res.runtime_ms


def benchmark_disruption(
    route: Route,
    planned_seq: list[str],
    model: EdgePreferenceModel,
    scenario: str,
    beta: float = 0.35,
    time_limit_ms: int = 250,
) -> dict[str, dict]:
    """Compare Keep Plan vs Naive Reroute (beta=0) vs Low-Churn ML Reroute."""
    disrupted, k, clock_k, keep_seq = simulate_disruption(route, planned_seq, scenario=scenario)
    orig_suffix = keep_seq[k:]

    naive_seq, naive_ms = reroute_suffix(
        disrupted, planned_seq, k, clock_k, model, beta=0.0, time_limit_ms=time_limit_ms
    )
    low_seq, low_ms = reroute_suffix(
        disrupted, planned_seq, k, clock_k, model, beta=beta, time_limit_ms=time_limit_ms
    )

    def summarize(seq: list[str], runtime_ms: float) -> dict:
        etas = compute_etas(disrupted, seq)
        return {
            "sequence": seq,
            "etas": etas,
            "kpis": evaluate_eta_kpis(etas),
            "churn_rate": edge_churn_rate(orig_suffix, seq[k:]),
            "travel_sec": route_travel_time(seq, disrupted.travel_times),
            "runtime_ms": runtime_ms,
            "disrupted_route": disrupted,
            "split_idx_k": k,
        }

    return {
        "keep_plan": summarize(keep_seq, 0.0),
        "naive_reroute": summarize(naive_seq, naive_ms),
        "low_churn_reroute": summarize(low_seq, low_ms),
    }
