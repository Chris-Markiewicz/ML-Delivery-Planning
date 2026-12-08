"""Official ALMRRC disparity score, edge churn, and operational ETA KPIs."""

from __future__ import annotations

import numpy as np


def sequence_deviation(actual: list[str], predicted: list[str]) -> float:
    """Compute ALMRRC Sequence Deviation SD(actual, predicted); 0.0 on exact match."""
    n = len(actual)
    if n <= 2 or actual == predicted:
        return 0.0
    pos = {sid: idx for idx, sid in enumerate(actual)}
    total = sum(abs(pos[predicted[i]] - pos[predicted[i - 1]]) - 1 for i in range(1, n))
    return (2.0 / (n * (n - 1))) * total


def _erp_norm_and_edits(
    actual: list[str],
    predicted: list[str],
    travel_times: dict[str, dict[str, float]],
) -> tuple[float, int]:
    """Compute normalized Edit Distance with Real Penalty (cost, edit_count)."""
    n = len(actual)
    m = len(predicted)
    if actual == predicted:
        return 0.0, 0

    off_diag = [
        travel_times[u][v]
        for u in actual
        for v in actual
        if u != v and u in travel_times and v in travel_times[u]
    ]
    t_max = max(off_diag) if off_diag else 0.0
    inv_max = (1.0 / t_max) if t_max > 0.0 else 0.0

    # Pre-index normalized substitution costs as plain Python lists for fast O(n^2) DP.
    cost_rows = [
        [0.0 if a == b else travel_times[a][b] * inv_max for b in predicted]
        for a in actual
    ]

    gap = 1.0
    prev_cost = [j * gap for j in range(m + 1)]
    prev_edits = list(range(m + 1))

    for i in range(1, n + 1):
        curr_cost = [0.0] * (m + 1)
        curr_edits = [0] * (m + 1)
        curr_cost[0] = i * gap
        curr_edits[0] = i
        a_i = actual[i - 1]
        c_row = cost_rows[i - 1]
        for j in range(1, m + 1):
            sub_c = prev_cost[j - 1] + c_row[j - 1]
            sub_e = prev_edits[j - 1] + (0 if a_i == predicted[j - 1] else 1)

            del_c = prev_cost[j] + gap
            del_e = prev_edits[j] + 1

            ins_c = curr_cost[j - 1] + gap
            ins_e = curr_edits[j - 1] + 1

            if sub_c <= del_c and sub_c <= ins_c:
                curr_cost[j] = sub_c
                curr_edits[j] = sub_e
            elif del_c <= ins_c:
                curr_cost[j] = del_c
                curr_edits[j] = del_e
            else:
                curr_cost[j] = ins_c
                curr_edits[j] = ins_e
        prev_cost, prev_edits = curr_cost, curr_edits

    return float(prev_cost[m]), int(prev_edits[m])


def almrrc_score(
    actual: list[str],
    predicted: list[str],
    travel_times: dict[str, dict[str, float]],
) -> float:
    """Compute ALMRRC disparity score SD * (ERP_norm / ERP_e); 0.0 is exact driver match."""
    if actual == predicted or len(actual) <= 1:
        return 0.0
    sd = sequence_deviation(actual, predicted)
    erp_cost, edits = _erp_norm_and_edits(actual, predicted, travel_times)
    if edits == 0:
        return 0.0
    return float(sd * (erp_cost / edits))


def edge_churn_rate(orig_seq: list[str], new_seq: list[str]) -> float:
    """Fraction of directed edges from orig_seq not preserved in new_seq; in [0, 1]."""
    if len(orig_seq) <= 1:
        return 0.0
    orig_edges = set(zip(orig_seq[:-1], orig_seq[1:]))
    new_edges = set(zip(new_seq[:-1], new_seq[1:]))
    preserved = len(orig_edges & new_edges)
    return float(1.0 - preserved / len(orig_edges))


def route_travel_time(seq: list[str], travel_times: dict[str, dict[str, float]]) -> float:
    """Total point-to-point travel time in seconds along a stop sequence."""
    if len(seq) <= 1:
        return 0.0
    return float(sum(travel_times[u][v] for u, v in zip(seq[:-1], seq[1:])))


def evaluate_eta_kpis(etas: list[dict]) -> dict[str, float]:
    """Summarize on-time rate, late stops, P90 at-risk stops, and total late seconds."""
    windowed = [row for row in etas if row.get("window_end_sec") is not None]
    if not windowed:
        return {
            "on_time_rate": 1.0,
            "late_stops": 0.0,
            "at_risk_stops": 0.0,
            "total_late_sec": 0.0,
        }
    late_stops = sum(1 for row in windowed if row["late_p50"])
    at_risk_stops = sum(1 for row in windowed if row["at_risk_p90"])
    total_late_sec = sum(max(0.0, float(row["eta_p50"]) - float(row["window_end_sec"])) for row in windowed)
    return {
        "on_time_rate": float((len(windowed) - late_stops) / len(windowed)),
        "late_stops": float(late_stops),
        "at_risk_stops": float(at_risk_stops),
        "total_late_sec": float(total_late_sec),
    }
