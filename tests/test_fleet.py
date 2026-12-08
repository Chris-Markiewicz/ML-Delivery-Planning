"""Tests for v2 multi-truck fleet VRPTW stop handoff and CLI/report output."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timedelta
from pathlib import Path

from planner.cli import main
from planner.fleet import pair_nearby_routes, rebalance_two_trucks


def test_pair_nearby_routes_matches_same_day_same_station_disjoint_pairs(make_synthetic_route):
    r1 = make_synthetic_route("R1", "2018-07-01", station="ST1", n_stops=10, seed=1)
    r2 = make_synthetic_route("R2", "2018-07-01", station="ST1", n_stops=10, seed=2)
    r3 = make_synthetic_route("R3", "2018-07-01", station="ST1", n_stops=10, seed=3)
    r4 = make_synthetic_route("R4", "2018-07-02", station="ST1", n_stops=10, seed=4)

    pairs = pair_nearby_routes([r1, r2, r3, r4], max_centroid_km=8.0)
    assert len(pairs) == 1
    ra, rb, dist_m = pairs[0]
    assert ra.date_str == "2018-07-01" and rb.date_str == "2018-07-01"
    assert ra.route_id != rb.route_id
    assert dist_m >= 0.0


def test_rebalance_two_trucks_hands_off_endangered_stop_and_respects_capacity(make_synthetic_route):
    ra = make_synthetic_route("RA", "2018-07-01", station="ST1", n_stops=10, seed=10)
    rb = make_synthetic_route("RB", "2018-07-01", station="ST1", n_stops=10, seed=11)

    # Give Truck A a tight windowed stop in its suffix that turns late under +3600s delay,
    # while Truck B has no windows and ample slack.
    target = ra.actual_sequence[-2]
    tight_stop = dataclasses.replace(ra.stops[target], window_start_sec=0.0, window_end_sec=2500.0)
    ra = dataclasses.replace(ra, stops={**ra.stops, target: tight_stop})
    rb_stops = {
        sid: dataclasses.replace(st, window_start_sec=None, window_end_sec=None)
        for sid, st in rb.stops.items()
    }
    rb = dataclasses.replace(rb, stops=rb_stops)

    res = rebalance_two_trucks(
        ra,
        rb,
        ra.actual_sequence,
        rb.actual_sequence,
        delay_sec=3600.0,
        capacity_slack=0.35,
        time_limit_ms=150,
    )

    k_a = res["k_a"]
    k_b = res["k_b"]
    hf = res["fleet_handoff"]
    seq_a, seq_b = hf["seq_a"], hf["seq_b"]

    # Frozen prefixes unchanged
    assert seq_a[: k_a + 1] == ra.actual_sequence[: k_a + 1]
    assert seq_b[: k_b + 1] == rb.actual_sequence[: k_b + 1]

    # Disjoint full stop coverage across both trucks (namespaced for comparison)
    expected_nodes = {f"A:{sid}" for sid in ra.stops} | {f"B:{sid}" for sid in rb.stops}
    actual_nodes = set(hf["nodes_a"]) | set(hf["nodes_b"])
    assert len(hf["nodes_a"]) + len(hf["nodes_b"]) == len(expected_nodes)
    assert actual_nodes == expected_nodes
    assert not (set(hf["nodes_a"]) & set(hf["nodes_b"]))

    # Truck B suffix volume <= capacity cap
    assert hf["b_suffix_vol_l"] <= hf["b_cap_l"]
    assert hf["late_sec"] <= res["keep_plan"]["late_sec"] + 1e-6
    assert hf["runtime_ms"] < 1000.0
    assert len(hf["handed_off"]) >= 1


def test_cli_fleet_writes_markdown_and_html_map(tmp_path: Path, make_synthetic_route):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    route_data, package_data, travel_times, actual_sequences = {}, {}, {}, {}
    for idx in range(6):
        date_str = "2018-07-01" if idx < 2 else f"2018-07-0{idx}"
        r = make_synthetic_route(f"FR_{idx}", date_str, station="ST1", n_stops=8, seed=idx)
        dep_dt = datetime.strptime(f"{r.date_str} {r.departure_utc}", "%Y-%m-%d %H:%M:%S")
        route_data[r.route_id] = {
            "station_code": r.station_code,
            "date_YYYY_MM_DD": r.date_str,
            "departure_time_utc": r.departure_utc,
            "executor_capacity_cm3": 3313071.0,
            "route_score": r.route_score,
            "stops": {
                sid: {"lat": st.lat, "lng": st.lng, "type": st.stop_type, "zone_id": st.zone_id}
                for sid, st in r.stops.items()
            },
        }
        pkg_json = {}
        for sid, st in r.stops.items():
            if st.stop_type == "Station":
                pkg_json[sid] = {}
            else:
                tw = {"start_time_utc": float("nan"), "end_time_utc": float("nan")}
                if st.window_end_sec is not None:
                    tw = {
                        "start_time_utc": dep_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "end_time_utc": (dep_dt + timedelta(seconds=st.window_end_sec)).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                pkg_json[sid] = {
                    f"P_{sid}": {
                        "time_window": tw,
                        "planned_service_time_seconds": st.service_time_sec,
                        "dimensions": {"depth_cm": 10.0, "height_cm": 10.0, "width_cm": st.total_volume_cm3 / 100.0},
                    }
                }
        package_data[r.route_id] = pkg_json
        travel_times[r.route_id] = r.travel_times
        actual_sequences[r.route_id] = {"actual": {sid: pos for pos, sid in enumerate(r.actual_sequence)}}

    (data_dir / "route_data.json").write_text(json.dumps(route_data), encoding="utf-8")
    (data_dir / "package_data.json").write_text(json.dumps(package_data), encoding="utf-8")
    (data_dir / "travel_times.json").write_text(json.dumps(travel_times), encoding="utf-8")
    (data_dir / "actual_sequences.json").write_text(json.dumps(actual_sequences), encoding="utf-8")

    out_md = tmp_path / "fleet_benchmark.md"
    out_html = tmp_path / "fleet_demo.html"
    rc = main(
        [
            "fleet",
            "--data-dir",
            str(data_dir),
            "--station",
            "ST1",
            "--solver-ms",
            "60",
            "--out-md",
            str(out_md),
            "--out-html",
            str(out_html),
        ]
    )
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    assert "2-Truck Fleet Handoff" in md
    html = out_html.read_text(encoding="utf-8")
    assert "Truck A (After Handoff)" in html
    assert "Truck B (After Handoff)" in html
    assert "Handed-Off Stops" in html
