"""Constrained open-path OR-Tools routing solver with soft time-window bounds."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from planner.data import Route


@dataclass(frozen=True)
class SolveResult:
    sequence: list[str]
    runtime_ms: float
    objective_cost: int


def raw_cost_matrix(route: Route, stop_ids: list[str]) -> list[list[int]]:
    """Build rounded integer point-to-point travel-time cost matrix for stop_ids."""
    return [
        [0 if u == v else int(round(route.travel_times[u][v])) for v in stop_ids]
        for u in stop_ids
    ]


def _greedy_fallback(stop_ids: list[str], start_idx: int, matrix: list[list[int]]) -> list[str]:
    visited = [False] * len(stop_ids)
    order = [start_idx]
    visited[start_idx] = True
    curr = start_idx
    for _ in range(len(stop_ids) - 1):
        nxt = min(
            (i for i in range(len(stop_ids)) if not visited[i]),
            key=lambda i: matrix[curr][i],
        )
        visited[nxt] = True
        order.append(nxt)
        curr = nxt
    return [stop_ids[i] for i in order]


def solve_route(
    route: Route,
    cost_matrix: list[list[int]] | None = None,
    stop_ids: list[str] | None = None,
    start_stop_id: str | None = None,
    start_time_sec: float = 0.0,
    time_limit_ms: int = 250,
    soft_window_penalty: int = 100,
    initial_sequence: list[str] | None = None,
) -> SolveResult:
    """Solve single-vehicle open-path routing starting at start_stop_id with soft time windows."""
    t0 = time.perf_counter()
    ids = list(stop_ids) if stop_ids is not None else list(route.stops.keys())
    start_id = start_stop_id or route.depot_id
    if start_id not in ids:
        raise ValueError(f"start_stop_id {start_id!r} not in stop_ids")

    matrix = cost_matrix if cost_matrix is not None else raw_cost_matrix(route, ids)
    n = len(ids)
    start_idx = ids.index(start_id)

    if n <= 2:
        seq = [start_id, *[sid for sid in ids if sid != start_id]]
        obj = matrix[start_idx][1 - start_idx] if n == 2 else 0
        return SolveResult(sequence=seq, runtime_ms=(time.perf_counter() - t0) * 1000.0, objective_cost=int(obj))

    # Open path via zero-cost dummy sink node at index n (no return-to-depot leg).
    sink = n
    manager = pywrapcp.RoutingIndexManager(n + 1, 1, [start_idx], [sink])
    routing = pywrapcp.RoutingModel(manager)

    def cost_cb(from_index: int, to_index: int) -> int:
        u = manager.IndexToNode(from_index)
        v = manager.IndexToNode(to_index)
        if u == sink or v == sink:
            return 0
        return int(matrix[u][v])

    cost_cb_idx = routing.RegisterTransitCallback(cost_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(cost_cb_idx)

    # Precompute integer travel + service durations for the Time dimension.
    svc_int = [int(round(route.stops[sid].service_time_sec)) for sid in ids]
    tt_int = [
        [0 if u == v else int(round(route.travel_times[u][v])) for v in ids]
        for u in ids
    ]
    max_tt_sum = sum(max(row) for row in tt_int) + sum(svc_int)
    horizon = max(86400 * 3, int(round(start_time_sec)) + max_tt_sum + 3600)

    def time_cb(from_index: int, to_index: int) -> int:
        u = manager.IndexToNode(from_index)
        v = manager.IndexToNode(to_index)
        if u == sink or v == sink:
            return 0
        return tt_int[u][v] + svc_int[u]

    time_cb_idx = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(time_cb_idx, horizon, horizon, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    time_dim.CumulVar(routing.Start(0)).SetValue(max(0, int(round(start_time_sec))))

    for node_idx, sid in enumerate(ids):
        if node_idx == start_idx:
            continue
        win_end = route.stops[sid].window_end_sec
        # Skip already-expired deadlines (win_end <= 0) so they do not preempt achievable windows.
        if win_end is not None and win_end > 0.0:
            idx = manager.NodeToIndex(node_idx)
            time_dim.SetCumulVarSoftUpperBound(idx, int(round(win_end)), soft_window_penalty)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(10, int(time_limit_ms)))

    solution = None
    if initial_sequence is not None and len(initial_sequence) == n and set(initial_sequence) == set(ids) and initial_sequence[0] == start_id:
        id_to_node = {sid: idx for idx, sid in enumerate(ids)}
        seed_indices = [manager.NodeToIndex(id_to_node[sid]) for sid in initial_sequence[1:]]
        init_assignment = routing.ReadAssignmentFromRoutes([seed_indices], True)
        if init_assignment is not None:
            solution = routing.SolveFromAssignmentWithParameters(init_assignment, params)

    if solution is None:
        solution = routing.SolveWithParameters(params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if solution is None:
        seq = _greedy_fallback(ids, start_idx, matrix)
        obj = sum(matrix[ids.index(u)][ids.index(v)] for u, v in zip(seq[:-1], seq[1:]))
        return SolveResult(sequence=seq, runtime_ms=elapsed_ms, objective_cost=int(obj))

    seq: list[str] = []
    idx = routing.Start(0)
    while not routing.IsEnd(idx):
        node = manager.IndexToNode(idx)
        if node != sink:
            seq.append(ids[node])
        idx = solution.Value(routing.NextVar(idx))

    return SolveResult(
        sequence=seq,
        runtime_ms=elapsed_ms,
        objective_cost=int(solution.ObjectiveValue()),
    )
