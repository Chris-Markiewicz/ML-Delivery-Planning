"""Tests for ALMRRC disparity score, edge churn, and ETA KPIs."""

from __future__ import annotations

from planner.metrics import (
    almrrc_score,
    edge_churn_rate,
    evaluate_eta_kpis,
    route_travel_time,
    sequence_deviation,
)


def test_almrrc_score_zero_for_exact_and_positive_for_swap():
    seq = ["D", "A", "B", "C", "E"]
    tt = {
        u: {v: (0.0 if u == v else abs(i - j) * 60.0) for j, v in enumerate(seq)}
        for i, u in enumerate(seq)
    }
    assert sequence_deviation(seq, seq) == 0.0
    assert almrrc_score(seq, seq, tt) == 0.0
    swapped = ["D", "A", "C", "B", "E"]
    assert sequence_deviation(seq, swapped) > 0.0
    assert almrrc_score(seq, swapped, tt) > 0.0


def test_almrrc_score_handles_constant_travel_times_and_two_stops():
    seq = ["D", "A", "B"]
    tt = {u: {v: (0.0 if u == v else 100.0) for v in seq} for u in seq}
    assert almrrc_score(seq, ["D", "B", "A"], tt) >= 0.0
    assert almrrc_score(["D", "A"], ["D", "A"], tt) == 0.0
    assert route_travel_time(seq, tt) == 200.0


def test_edge_churn_rate_and_zero_window_kpis():
    assert edge_churn_rate(["A", "B", "C", "D"], ["A", "B", "C", "D"]) == 0.0
    assert edge_churn_rate(["A", "B", "C", "D"], ["A", "D", "C", "B"]) == 1.0
    assert edge_churn_rate(["A"], ["A"]) == 0.0

    kpis_no_win = evaluate_eta_kpis(
        [{"window_end_sec": None, "eta_p50": 100.0, "eta_p90": 120.0, "late_p50": False, "at_risk_p90": False}]
    )
    assert kpis_no_win["on_time_rate"] == 1.0
    assert kpis_no_win["total_late_sec"] == 0.0

    kpis_mixed = evaluate_eta_kpis(
        [
            {"window_end_sec": 500.0, "eta_p50": 400.0, "eta_p90": 520.0, "late_p50": False, "at_risk_p90": True},
            {"window_end_sec": 600.0, "eta_p50": 750.0, "eta_p90": 820.0, "late_p50": True, "at_risk_p90": True},
        ]
    )
    assert kpis_mixed["on_time_rate"] == 0.5
    assert kpis_mixed["late_stops"] == 1.0
    assert kpis_mixed["at_risk_stops"] == 2.0
    assert kpis_mixed["total_late_sec"] == 150.0


def test_almrrc_score_all_zero_travel_times():
    seq = ["D", "A", "B", "C"]
    tt = {u: {v: 0.0 for v in seq} for u in seq}
    assert almrrc_score(seq, ["D", "C", "B", "A"], tt) == 0.0
