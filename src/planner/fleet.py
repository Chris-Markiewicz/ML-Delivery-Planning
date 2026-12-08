"""2-truck fleet VRPTW stop handoff during mid-day disruptions."""

from __future__ import annotations

import dataclasses
import time
from collections import defaultdict

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from planner.data import Route, Stop
from planner.features import haversine_m
from planner.metrics import edge_churn_rate, evaluate_eta_kpis, route_travel_time
from planner.model import EdgePreferenceModel
from planner.rerouter import _estimate_route_speed_mps, compute_etas
from planner.solver import raw_cost_matrix, solve_route


def _route_centroid(route: Route) -> tuple[float, float]:
    lats = [s.lat for s in route.stops.values()]
    lngs = [s.lng for s in route.stops.values()]
    return float(np.mean(lats)), float(np.mean(lngs))


def pair_nearby_routes(
    routes: list[Route],
    max_centroid_km: float = 8.0,
) -> list[tuple[Route, Route, float]]:
    """Greedily pair disjoint same-station same-date routes within max_centroid_km."""
    by_day: dict[tuple[str, str], list[Route]] = defaultdict(list)
    for r in routes:
        by_day[(r.station_code, r.date_str)].append(r)

    pairs: list[tuple[Route, Route, float]] = []
    max_dist_m = max_centroid_km * 1000.0

    for key in sorted(by_day):
        day_routes = sorted(by_day[key], key=lambda r: r.route_id)
        if len(day_routes) < 2:
            continue
        centroids = {r.route_id: _route_centroid(r) for r in day_routes}
        candidates: list[tuple[float, str, str, Route, Route]] = []
        for i in range(len(day_routes)):
            for j in range(i + 1, len(day_routes)):
                ra, rb = day_routes[i], day_routes[j]
                ca, cb = centroids[ra.route_id], centroids[rb.route_id]
                dist_m = haversine_m(ca[0], ca[1], cb[0], cb[1])
                if dist_m <= max_dist_m:
                    candidates.append((dist_m, ra.route_id, rb.route_id, ra, rb))
        candidates.sort()

        used: set[str] = set()
        for dist_m, _, _, r1, r2 in candidates:
            if r1.route_id in used or r2.route_id in used:
                continue
            used.add(r1.route_id)
            used.add(r2.route_id)
            # Pick the route with more windowed stops in its suffix as disrupted Truck A.
            w1 = sum(1 for sid in r1.actual_sequence[int(0.4 * len(r1.actual_sequence)) :] if r1.stops[sid].window_end_sec is not None)
            w2 = sum(1 for sid in r2.actual_sequence[int(0.4 * len(r2.actual_sequence)) :] if r2.stops[sid].window_end_sec is not None)
            if (w1, r1.route_id) >= (w2, r2.route_id):
                pairs.append((r1, r2, dist_m))
            else:
                pairs.append((r2, r1, dist_m))
    return pairs


def _build_combined_travel_times(
    route_a: Route,
    route_b: Route,
    suffix_a: list[str],
    suffix_b: list[str],
) -> tuple[list[str], dict[str, Stop], list[list[int]]]:
    """Combine A and B suffix nodes with namespaced IDs and haversine cross-route legs."""
    # ponytail: production TMS queries a shared road-network matrix; cross-route legs
    # here fall back to haversine distance divided by median observed route speed.
    speed = max(3.0, 0.5 * (_estimate_route_speed_mps(route_a) + _estimate_route_speed_mps(route_b)))
    node_ids: list[str] = []
    stops_map: dict[str, Stop] = {}

    for sid in suffix_a:
        nid = f"A:{sid}"
        node_ids.append(nid)
        stops_map[nid] = route_a.stops[sid]
    for sid in suffix_b:
        nid = f"B:{sid}"
        node_ids.append(nid)
        stops_map[nid] = route_b.stops[sid]

    n = len(node_ids)
    tt_mat = [[0] * n for _ in range(n)]
    for i, u in enumerate(node_ids):
        u_grp, u_raw = u.split(":", 1)
        su = stops_map[u]
        for j, v in enumerate(node_ids):
            if i == j:
                continue
            v_grp, v_raw = v.split(":", 1)
            if u_grp == "A" and v_grp == "A":
                t_sec = route_a.travel_times[u_raw][v_raw]
            elif u_grp == "B" and v_grp == "B":
                t_sec = route_b.travel_times[u_raw][v_raw]
            else:
                sv = stops_map[v]
                t_sec = max(30.0, haversine_m(su.lat, su.lng, sv.lat, sv.lng) / speed)
            tt_mat[i][j] = max(0, int(round(t_sec)))
    return node_ids, stops_map, tt_mat


def _select_handoff_candidates(
    route_a: Route,
    route_b: Route,
    rem_a: list[str],
    rem_b: list[str],
    max_candidates: int,
) -> set[str]:
    if len(rem_a) <= max_candidates:
        return {f"A:{sid}" for sid in rem_a}

    b_lat = float(np.mean([route_b.stops[sid].lat for sid in rem_b]))
    b_lng = float(np.mean([route_b.stops[sid].lng for sid in rem_b]))

    def rank_key(sid: str) -> tuple[int, float, float]:
        st = route_a.stops[sid]
        has_win = 0 if st.window_end_sec is not None else 1
        win_end = st.window_end_sec if st.window_end_sec is not None else 1e9
        dist_b = haversine_m(st.lat, st.lng, b_lat, b_lng)
        return (has_win, win_end, dist_b)

    chosen = sorted(rem_a, key=rank_key)[:max_candidates]
    return {f"A:{sid}" for sid in chosen}


def _evaluate_fleet_state(
    route_a: Route,
    route_b: Route,
    seq_a: list[str],
    seq_b: list[str],
    orig_rem_a: list[str],
    orig_rem_b: list[str],
    k_a: int,
    k_b: int,
    runtime_ms: float,
    handed_off: list[dict] | None = None,
) -> dict:
    etas_a = compute_etas(route_a, seq_a)
    etas_b = compute_etas(route_b, seq_b)
    kpi_a = evaluate_eta_kpis(etas_a)
    kpi_b = evaluate_eta_kpis(etas_b)
    churn_a = edge_churn_rate(orig_rem_a, seq_a[k_a:])
    churn_b = edge_churn_rate(orig_rem_b, seq_b[k_b:])
    travel_min = (route_travel_time(seq_a, route_a.travel_times) + route_travel_time(seq_b, route_b.travel_times)) / 60.0
    return {
        "seq_a": seq_a,
        "seq_b": seq_b,
        "etas_a": etas_a,
        "etas_b": etas_b,
        "late_stops": kpi_a["late_stops"] + kpi_b["late_stops"],
        "late_sec": kpi_a["total_late_sec"] + kpi_b["total_late_sec"],
        "churn_rate": 0.5 * (churn_a + churn_b),
        "travel_min": travel_min,
        "runtime_ms": runtime_ms,
        "handed_off": handed_off or [],
    }


def rebalance_two_trucks(
    route_a: Route,
    route_b: Route,
    seq_a: list[str],
    seq_b: list[str],
    model: EdgePreferenceModel | None = None,
    delay_sec: float = 3600.0,
    split_frac: float = 0.4,
    capacity_slack: float = 0.25,
    handoff_penalty_sec: int = 300,
    beta: float = 0.35,
    max_handoff_candidates: int = 20,
    time_limit_ms: int = 400,
) -> dict:
    """Compare Keep Plans vs Single-Truck Reroute vs 2-Truck Fleet VRPTW Handoff."""
    k_a = max(1, min(len(seq_a) - 2, int(split_frac * len(seq_a))))
    k_b = max(1, min(len(seq_b) - 2, int(split_frac * len(seq_b))))

    before_etas_a = compute_etas(route_a, seq_a)
    before_etas_b = compute_etas(route_b, seq_b)
    clock_a = float(before_etas_a[k_a]["eta_p50"])
    clock_b = float(before_etas_b[k_b]["eta_p50"])

    anchor_a = seq_a[k_a]
    anchor_b = seq_b[k_b]
    rem_a = seq_a[k_a + 1 :]
    rem_b = seq_b[k_b + 1 :]

    # Inject delay on Truck A at anchor_a
    st_anchor_a = route_a.stops[anchor_a]
    delayed_anchor = dataclasses.replace(st_anchor_a, service_time_sec=st_anchor_a.service_time_sec + delay_sec)
    disrupted_a = dataclasses.replace(route_a, stops={**route_a.stops, anchor_a: delayed_anchor})

    keep_res = _evaluate_fleet_state(
        disrupted_a, route_b, seq_a, seq_b, seq_a[k_a:], seq_b[k_b:], k_a, k_b, 0.0
    )

    # Single-truck v1 baseline on Truck A only
    suffix_a_ids = [anchor_a, *rem_a]
    if model is not None:
        a_cost = model.build_cost_matrix(disrupted_a, suffix_a_ids, zone_only=False)
    else:
        a_cost = raw_cost_matrix(disrupted_a, suffix_a_ids)
    pos_a = [a_cost[i][j] for i in range(len(suffix_a_ids)) for j in range(len(suffix_a_ids)) if i != j and a_cost[i][j] > 0]
    med_a = float(np.median(pos_a)) if pos_a else 100.0
    pen_a = int(round(beta * med_a))
    orig_edges_a = set(zip(seq_a[k_a:-1], seq_a[k_a + 1 :]))
    for i, u in enumerate(suffix_a_ids):
        for j, v in enumerate(suffix_a_ids):
            if i != j and (u, v) not in orig_edges_a:
                a_cost[i][j] += pen_a
    single_solve = solve_route(
        disrupted_a,
        cost_matrix=a_cost,
        stop_ids=suffix_a_ids,
        start_stop_id=anchor_a,
        start_time_sec=clock_a,
        time_limit_ms=min(250, time_limit_ms),
        soft_window_penalty=200,
        initial_sequence=seq_a[k_a:],
    )
    single_seq_a = [*seq_a[:k_a], *single_solve.sequence]
    single_res = _evaluate_fleet_state(
        disrupted_a, route_b, single_seq_a, seq_b, seq_a[k_a:], seq_b[k_b:], k_a, k_b, single_solve.runtime_ms
    )

    # 2-Truck Fleet VRPTW Handoff
    t0 = time.perf_counter()
    node_ids, stops_map, tt_mat = _build_combined_travel_times(
        disrupted_a, route_b, [anchor_a, *rem_a], [anchor_b, *rem_b]
    )
    n_rem_a = len(rem_a)
    n_nodes = len(node_ids)
    idx_anchor_a = 0
    idx_anchor_b = 1 + n_rem_a
    # Reorder node_ids cleanly so [anchor_a, anchor_b] are at [0, 1] followed by rem_a, rem_b
    ordered_nodes = [f"A:{anchor_a}", f"B:{anchor_b}", *(f"A:{s}" for s in rem_a), *(f"B:{s}" for s in rem_b)]
    old_pos = {nid: idx for idx, nid in enumerate(node_ids)}
    tt_ord = [[tt_mat[old_pos[u]][old_pos[v]] for v in ordered_nodes] for u in ordered_nodes]

    candidates = _select_handoff_candidates(disrupted_a, route_b, rem_a, rem_b, max_handoff_candidates)
    sink_a = n_nodes
    sink_b = n_nodes + 1

    manager = pywrapcp.RoutingIndexManager(n_nodes + 2, 2, [0, 1], [sink_a, sink_b])
    routing = pywrapcp.RoutingModel(manager)

    pos_tt = [tt_ord[i][j] for i in range(n_nodes) for j in range(n_nodes) if i != j and tt_ord[i][j] > 0]
    med_tt = float(np.median(pos_tt)) if pos_tt else 100.0
    churn_pen = int(round(beta * med_tt))
    ns_orig_a = set(zip((f"A:{s}" for s in seq_a[k_a:-1]), (f"A:{s}" for s in seq_a[k_a + 1 :])))
    ns_orig_b = set(zip((f"B:{s}" for s in seq_b[k_b:-1]), (f"B:{s}" for s in seq_b[k_b + 1 :])))

    def make_cost_cb(vehicle_id: int):
        orig_set = ns_orig_a if vehicle_id == 0 else ns_orig_b

        def cost_cb(fi: int, ti: int) -> int:
            u = manager.IndexToNode(fi)
            v = manager.IndexToNode(ti)
            if u >= n_nodes or v >= n_nodes:
                return 0
            nu, nv = ordered_nodes[u], ordered_nodes[v]
            c = tt_ord[u][v]
            if (nu, nv) not in orig_set:
                c += churn_pen
            if vehicle_id == 1 and nv.startswith("A:"):
                c += int(handoff_penalty_sec)
            return int(c)

        return cost_cb

    cb0 = routing.RegisterTransitCallback(make_cost_cb(0))
    cb1 = routing.RegisterTransitCallback(make_cost_cb(1))
    routing.SetArcCostEvaluatorOfVehicle(cb0, 0)
    routing.SetArcCostEvaluatorOfVehicle(cb1, 1)

    svc_int = [int(round(stops_map[nid].service_time_sec)) for nid in ordered_nodes]
    horizon = max(86400 * 3, int(round(max(clock_a, clock_b))) + sum(max(r) for r in tt_ord) + sum(svc_int) + 7200)

    def time_cb(fi: int, ti: int) -> int:
        u = manager.IndexToNode(fi)
        v = manager.IndexToNode(ti)
        if u >= n_nodes or v >= n_nodes:
            return 0
        return tt_ord[u][v] + svc_int[u]

    time_cb_idx = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(time_cb_idx, horizon, horizon, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    time_dim.CumulVar(routing.Start(0)).SetValue(max(0, int(round(clock_a))))
    time_dim.CumulVar(routing.Start(1)).SetValue(max(0, int(round(clock_b))))

    # Capacity in liters (1L = 1000 cm3)
    demands = [0 if idx < 2 else max(1, int(round(stops_map[nid].total_volume_cm3 / 1000.0))) for idx, nid in enumerate(ordered_nodes)]
    rem_a_vol = sum(demands[2 : 2 + n_rem_a])
    rem_b_vol = sum(demands[2 + n_rem_a :])
    cap_a = int(round(rem_a_vol * 1.25)) + 1
    cap_b = int(round(rem_b_vol * (1.0 + capacity_slack))) + 1

    def cap_cb(fi: int) -> int:
        u = manager.IndexToNode(fi)
        return 0 if u >= n_nodes else demands[u]

    cap_cb_idx = routing.RegisterUnaryTransitCallback(cap_cb)
    routing.AddDimensionWithVehicleCapacity(cap_cb_idx, 0, [cap_a, cap_b], True, "Capacity")

    # Lock vehicle assignments & add soft time windows
    for node_idx in range(2, n_nodes):
        nid = ordered_nodes[node_idx]
        r_idx = manager.NodeToIndex(node_idx)
        if nid.startswith("B:"):
            routing.VehicleVar(r_idx).SetValues([1])
        elif nid not in candidates:
            routing.VehicleVar(r_idx).SetValues([0])

        win_end = stops_map[nid].window_end_sec
        if win_end is not None and win_end > 0.0:
            time_dim.SetCumulVarSoftUpperBound(r_idx, int(round(win_end)), 200)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(20, int(time_limit_ms)))

    node_pos = {nid: idx for idx, nid in enumerate(ordered_nodes)}
    seed_a = [manager.NodeToIndex(node_pos[f"A:{s}"]) for s in rem_a]
    seed_b = [manager.NodeToIndex(node_pos[f"B:{s}"]) for s in rem_b]
    init_assignment = routing.ReadAssignmentFromRoutes([seed_a, seed_b], True)
    solution = (
        routing.SolveFromAssignmentWithParameters(init_assignment, params)
        if init_assignment is not None
        else routing.SolveWithParameters(params)
    )
    if solution is None and init_assignment is not None:
        solution = routing.SolveWithParameters(params)
    fleet_ms = (time.perf_counter() - t0) * 1000.0

    if solution is None:
        # Clean fallback to single-truck result
        nodes_a = [f"A:{s}" for s in single_seq_a]
        nodes_b = [f"B:{s}" for s in seq_b]
        fleet_res = {**single_res, "runtime_ms": fleet_ms, "nodes_a": nodes_a, "nodes_b": nodes_b, "b_suffix_vol_l": rem_b_vol, "b_cap_l": cap_b}
        return {
            "route_a": route_a,
            "route_b": route_b,
            "route_a_after": disrupted_a,
            "route_b_after": route_b,
            "k_a": k_a,
            "k_b": k_b,
            "before_etas_a": before_etas_a,
            "before_etas_b": before_etas_b,
            "keep_plan": keep_res,
            "single_truck_reroute": single_res,
            "fleet_handoff": fleet_res,
        }

    def extract_vehicle_nodes(v_id: int) -> list[str]:
        out: list[str] = []
        idx = routing.Start(v_id)
        while not routing.IsEnd(idx):
            nd = manager.IndexToNode(idx)
            if nd < n_nodes:
                out.append(ordered_nodes[nd])
            idx = solution.Value(routing.NextVar(idx))
        return out

    suf_nodes_a = extract_vehicle_nodes(0)
    suf_nodes_b = extract_vehicle_nodes(1)
    nodes_a = [*(f"A:{s}" for s in seq_a[:k_a]), *suf_nodes_a]
    nodes_b = [*(f"B:{s}" for s in seq_b[:k_b]), *suf_nodes_b]

    # Build un-colliding Route copies for ETA evaluation and map rendering
    new_seq_a = [nid.split(":", 1)[1] for nid in suf_nodes_a]
    full_seq_a = [*seq_a[:k_a], *new_seq_a]

    # Keep B's home stops un-namespaced and keep transferred A:* stops namespaced inside B's Route copy.
    b_stops = dict(route_b.stops)
    b_tt = {u: dict(row) for u, row in route_b.travel_times.items()}
    suf_ids_b: list[str] = []
    transferred_nids: list[str] = []
    for nid in suf_nodes_b:
        if nid.startswith("B:"):
            suf_ids_b.append(nid.split(":", 1)[1])
        else:
            suf_ids_b.append(nid)
            transferred_nids.append(nid)
            b_stops[nid] = stops_map[nid]

    if transferred_nids:
        all_b_ids = list(b_stops.keys())
        pos_in_ord = {nid: i for i, nid in enumerate(ordered_nodes)}
        speed = max(3.0, 0.5 * (_estimate_route_speed_mps(route_a) + _estimate_route_speed_mps(route_b)))
        for u in all_b_ids:
            b_tt.setdefault(u, {})
            for v in all_b_ids:
                if v in b_tt[u]:
                    continue
                if u == v:
                    b_tt[u][v] = 0.0
                else:
                    nu = u if u.startswith("A:") else f"B:{u}"
                    nv = v if v.startswith("A:") else f"B:{v}"
                    if nu in pos_in_ord and nv in pos_in_ord:
                        b_tt[u][v] = float(tt_ord[pos_in_ord[nu]][pos_in_ord[nv]])
                    else:
                        su, sv = b_stops[u], b_stops[v]
                        b_tt[u][v] = max(30.0, haversine_m(su.lat, su.lng, sv.lat, sv.lng) / speed)

    disrupted_b = dataclasses.replace(route_b, stops=b_stops, travel_times=b_tt)
    full_seq_b = [*seq_b[:k_b], *suf_ids_b]

    keep_eta_a_map = {row["stop_id"]: row for row in keep_res["etas_a"]}
    etas_b_after = compute_etas(disrupted_b, full_seq_b)
    after_eta_b_map = {row["stop_id"]: row for row in etas_b_after}

    handed_off = []
    for nid in transferred_nids:
        raw_sid = nid.split(":", 1)[1]
        st = stops_map[nid]
        before_row = keep_eta_a_map.get(raw_sid, {"eta_p50": 0.0})
        after_row = after_eta_b_map.get(nid, {"eta_p50": 0.0, "late_p50": False})
        handed_off.append(
            {
                "stop_id": raw_sid,
                "node_id": nid,
                "lat": st.lat,
                "lng": st.lng,
                "zone_id": st.zone_id,
                "window_end_sec": st.window_end_sec,
                "eta_before_min": float(before_row["eta_p50"]) / 60.0,
                "eta_after_min": float(after_row["eta_p50"]) / 60.0,
                "late_after": bool(after_row.get("late_p50", False)),
            }
        )

    fleet_res = _evaluate_fleet_state(
        disrupted_a,
        disrupted_b,
        full_seq_a,
        full_seq_b,
        seq_a[k_a:],
        seq_b[k_b:],
        k_a,
        k_b,
        fleet_ms,
        handed_off=handed_off,
    )
    b_suffix_vol = sum(demands[node_pos[nid]] for nid in suf_nodes_b[1:])
    fleet_res["nodes_a"] = nodes_a
    fleet_res["nodes_b"] = nodes_b
    fleet_res["b_suffix_vol_l"] = b_suffix_vol
    fleet_res["b_cap_l"] = cap_b

    return {
        "route_a": route_a,
        "route_b": route_b,
        "route_a_after": disrupted_a,
        "route_b_after": disrupted_b,
        "k_a": k_a,
        "k_b": k_b,
        "before_etas_a": before_etas_a,
        "before_etas_b": before_etas_b,
        "keep_plan": keep_res,
        "single_truck_reroute": single_res,
        "fleet_handoff": fleet_res,
    }
