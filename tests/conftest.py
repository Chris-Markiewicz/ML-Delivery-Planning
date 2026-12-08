"""Offline synthetic route fixtures for delivery-planner tests."""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from planner.data import Route, Stop


def _haversine_sec(lat1: float, lng1: float, lat2: float, lng2: float, speed_mps: float = 10.0) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist = 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return max(15.0, round(dist / speed_mps, 1))


def build_synthetic_route(
    route_id: str,
    date_str: str,
    station: str = "ST1",
    n_stops: int = 10,
    route_score: str = "High",
    seed: int = 0,
) -> Route:
    """Create a spatially clustered synthetic route with deterministic driver order."""
    rng = random.Random(seed)
    base_lat, base_lng = 34.05, -118.25
    zones = ["A-1.1A", "A-1.2B", "B-2.1A", "B-2.2B"]

    stops: dict[str, Stop] = {}
    depot_id = "D0"
    stops[depot_id] = Stop(
        stop_id=depot_id,
        lat=base_lat,
        lng=base_lng,
        stop_type="Station",
        zone_id="UNKNOWN",
        superzone_id="UNKNOWN",
        package_count=0,
        total_volume_cm3=0.0,
        service_time_sec=0.0,
        window_start_sec=None,
        window_end_sec=None,
    )

    drop_ids: list[str] = []
    # Lay stops out cleanly along zone clusters so actual_sequence follows zone order.
    for idx in range(1, n_stops):
        sid = f"S{idx:02d}"
        drop_ids.append(sid)
        z_idx = min(len(zones) - 1, (idx - 1) * len(zones) // max(1, n_stops - 1))
        zone_id = zones[z_idx]
        superzone_id = zone_id.split(".")[0]
        lat = base_lat + 0.004 * (z_idx + 1) + rng.uniform(-0.001, 0.001)
        lng = base_lng + 0.004 * ((idx - 1) % 3) + rng.uniform(-0.001, 0.001)
        has_window = idx % 3 == 0
        win_start = 0.0 if has_window else None
        win_end = float(idx * 420 + 1200) if has_window else None
        stops[sid] = Stop(
            stop_id=sid,
            lat=lat,
            lng=lng,
            stop_type="Dropoff",
            zone_id=zone_id,
            superzone_id=superzone_id,
            package_count=rng.randint(1, 5),
            total_volume_cm3=float(rng.randint(2000, 15000)),
            service_time_sec=float(rng.randint(60, 180)),
            window_start_sec=win_start,
            window_end_sec=win_end,
        )

    all_ids = [depot_id, *drop_ids]
    travel_times: dict[str, dict[str, float]] = {}
    for u in all_ids:
        travel_times[u] = {}
        for v in all_ids:
            if u == v:
                travel_times[u][v] = 0.0
            else:
                su, sv = stops[u], stops[v]
                travel_times[u][v] = _haversine_sec(su.lat, su.lng, sv.lat, sv.lng)

    return Route(
        route_id=route_id,
        station_code=station,
        date_str=date_str,
        departure_utc="08:00:00",
        route_score=route_score,
        depot_id=depot_id,
        stops=stops,
        travel_times=travel_times,
        actual_sequence=all_ids,
    )


@pytest.fixture
def make_synthetic_route():
    return build_synthetic_route


@pytest.fixture
def synthetic_dataset_dir(tmp_path: Path) -> Path:
    """Write 20 valid routes (2 stations) + 1 malformed route in almrrc2021 JSON format."""
    route_data: dict = {}
    package_data: dict = {}
    travel_times: dict = {}
    actual_sequences: dict = {}

    start_date = datetime(2018, 7, 1)
    for i in range(20):
        station = "ST1" if i < 14 else "ST2"
        date_str = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        score = "High" if i % 4 != 3 else "Medium"
        r = build_synthetic_route(f"RouteID_{i:02d}", date_str, station=station, n_stops=10, route_score=score, seed=i)

        stops_json = {}
        pkg_json = {}
        dep_dt = datetime.strptime(f"{r.date_str} {r.departure_utc}", "%Y-%m-%d %H:%M:%S")
        for s_idx, (sid, st) in enumerate(r.stops.items()):
            # Inject null zone_id on one dropoff stop to test UNKNOWN normalization
            zone_val = None if (i == 0 and s_idx == 2) else (None if st.stop_type == "Station" else st.zone_id)
            stops_json[sid] = {
                "lat": st.lat,
                "lng": st.lng,
                "type": st.stop_type,
                "zone_id": zone_val,
            }
            if st.stop_type == "Station":
                pkg_json[sid] = {}
                continue
            tw: dict = {"start_time_utc": float("nan"), "end_time_utc": float("nan")}
            if i == 1 and s_idx == 3:
                # Inject invalid time window (end <= start) to test filtering
                tw = {
                    "start_time_utc": (dep_dt + timedelta(seconds=3600)).strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time_utc": (dep_dt + timedelta(seconds=1800)).strftime("%Y-%m-%d %H:%M:%S"),
                }
            elif st.window_start_sec is not None and st.window_end_sec is not None:
                tw = {
                    "start_time_utc": (dep_dt + timedelta(seconds=st.window_start_sec)).strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time_utc": (dep_dt + timedelta(seconds=st.window_end_sec)).strftime("%Y-%m-%d %H:%M:%S"),
                }
            pkg_json[sid] = {
                f"Pkg_{sid}_0": {
                    "scan_status": "DELIVERED",
                    "time_window": tw,
                    "planned_service_time_seconds": st.service_time_sec,
                    "dimensions": {"depth_cm": 10.0, "height_cm": 10.0, "width_cm": st.total_volume_cm3 / 100.0},
                }
            }

        route_data[r.route_id] = {
            "station_code": r.station_code,
            "date_YYYY_MM_DD": r.date_str,
            "departure_time_utc": r.departure_utc,
            "executor_capacity_cm3": 3313071.0,
            "route_score": r.route_score,
            "stops": stops_json,
        }
        package_data[r.route_id] = pkg_json
        travel_times[r.route_id] = r.travel_times
        actual_sequences[r.route_id] = {"actual": {sid: pos for pos, sid in enumerate(r.actual_sequence)}}

    # Add 1 malformed route (only 2 stops / missing station) to verify graceful skip
    route_data["RouteID_BAD"] = {
        "station_code": "ST1",
        "date_YYYY_MM_DD": "2018-07-05",
        "departure_time_utc": "08:00:00",
        "executor_capacity_cm3": 3313071.0,
        "route_score": "Low",
        "stops": {"X": {"lat": 34.0, "lng": -118.2, "type": "Dropoff", "zone_id": "A-1.1A"}},
    }
    package_data["RouteID_BAD"] = {"X": {}}
    travel_times["RouteID_BAD"] = {"X": {"X": 0.0}}
    actual_sequences["RouteID_BAD"] = {"actual": {"X": 0}}

    (tmp_path / "route_data.json").write_text(json.dumps(route_data), encoding="utf-8")
    (tmp_path / "package_data.json").write_text(json.dumps(package_data), encoding="utf-8")
    (tmp_path / "travel_times.json").write_text(json.dumps(travel_times), encoding="utf-8")
    (tmp_path / "actual_sequences.json").write_text(json.dumps(actual_sequences), encoding="utf-8")
    return tmp_path
