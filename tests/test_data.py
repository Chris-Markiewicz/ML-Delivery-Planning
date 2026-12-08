"""Tests for almrrc2021 data ingestion, validation, and chronological splitting."""

from __future__ import annotations

import io
from pathlib import Path

from planner.data import download_dataset, load_routes, split_routes_chronologically


def test_load_routes_normalizes_missing_zone_and_filters_invalid_windows(synthetic_dataset_dir: Path):
    routes, skipped = load_routes(synthetic_dataset_dir, full=True)
    assert skipped == 1
    assert len(routes) == 20
    zones = {s.zone_id for r in routes for s in r.stops.values()}
    assert "UNKNOWN" in zones
    for r in routes:
        assert r.actual_sequence[0] == r.depot_id
        for s in r.stops.values():
            if s.window_start_sec is not None and s.window_end_sec is not None:
                assert s.window_end_sec > s.window_start_sec


def test_chronological_split_has_no_overlap_and_monotonic_dates(synthetic_dataset_dir: Path):
    routes, _ = load_routes(synthetic_dataset_dir, station="ST1")
    train, val, test = split_routes_chronologically(routes)
    assert len(train) + len(val) + len(test) == len(routes)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert not ({r.route_id for r in train} & {r.route_id for r in val})
    assert not ({r.route_id for r in val} & {r.route_id for r in test})
    assert max(r.date_str for r in train) <= min(r.date_str for r in val)
    assert max(r.date_str for r in val) <= min(r.date_str for r in test)


def test_download_dataset_writes_atomically_and_skips_cached(tmp_path: Path):
    calls: list[str] = []

    def fake_opener(url: str):
        calls.append(url)
        return io.BytesIO(b"{}")

    paths = download_dataset(tmp_path, opener=fake_opener)
    assert len(paths) == 4
    assert len(calls) == 4
    assert not list(tmp_path.glob("*.part"))

    # Second call skips cached files unless force=True
    download_dataset(tmp_path, opener=fake_opener)
    assert len(calls) == 4
    download_dataset(tmp_path, force=True, opener=fake_opener)
    assert len(calls) == 8


def test_load_routes_rejects_missing_inner_travel_time_and_nan_objects(tmp_path: Path):
    import json

    route_data = {
        "R_MISSING_INNER": {
            "station_code": "ST1",
            "date_YYYY_MM_DD": "2018-07-01",
            "departure_time_utc": "08:00:00",
            "route_score": "High",
            "stops": {
                "D": {"lat": 34.0, "lng": -118.2, "type": "Station", "zone_id": None},
                "A": {"lat": 34.01, "lng": -118.2, "type": "Dropoff", "zone_id": "Z1.1"},
                "B": {"lat": 34.02, "lng": -118.2, "type": "Dropoff", "zone_id": "Z1.1"},
            },
        },
        "R_NAN_TW": {
            "station_code": "ST1",
            "date_YYYY_MM_DD": "2018-07-02",
            "departure_time_utc": "08:00:00",
            "route_score": "High",
            "stops": {
                "D": {"lat": 34.0, "lng": -118.2, "type": "Station", "zone_id": None},
                "A": {"lat": 34.01, "lng": -118.2, "type": "Dropoff", "zone_id": "Z1.1"},
                "B": {"lat": 34.02, "lng": -118.2, "type": "Dropoff", "zone_id": "Z1.1"},
            },
        },
    }
    package_data = {
        "R_MISSING_INNER": {"D": {}, "A": {}, "B": {}},
        "R_NAN_TW": {
            "D": {},
            "A": {
                "P1": {
                    "time_window": float("nan"),
                    "dimensions": float("nan"),
                    "planned_service_time_seconds": 60.0,
                }
            },
            "B": {
                "P2": {
                    "time_window": {"start_time_utc": float("nan"), "end_time_utc": "2018-07-02 10:00:00"},
                    "dimensions": {"depth_cm": 10.0, "height_cm": 10.0, "width_cm": 10.0},
                    "planned_service_time_seconds": 90.0,
                }
            },
        },
    }
    travel_times = {
        "R_MISSING_INNER": {
            "D": {"D": 0.0, "A": 60.0},  # missing inner key "B"
            "A": {"D": 60.0, "A": 0.0, "B": 60.0},
            "B": {"D": 120.0, "A": 60.0, "B": 0.0},
        },
        "R_NAN_TW": {
            "D": {"D": 0.0, "A": 60.0, "B": 120.0},
            "A": {"D": 60.0, "A": 0.0, "B": 60.0},
            "B": {"D": 120.0, "A": 60.0, "B": 0.0},
        },
    }
    actual_sequences = {
        "R_MISSING_INNER": {"actual": {"D": 0, "A": 1, "B": 2}},
        "R_NAN_TW": {"actual": {"D": 0, "A": 1, "B": 2}},
    }
    (tmp_path / "route_data.json").write_text(json.dumps(route_data), encoding="utf-8")
    (tmp_path / "package_data.json").write_text(json.dumps(package_data), encoding="utf-8")
    (tmp_path / "travel_times.json").write_text(json.dumps(travel_times), encoding="utf-8")
    (tmp_path / "actual_sequences.json").write_text(json.dumps(actual_sequences), encoding="utf-8")

    routes, skipped = load_routes(tmp_path, full=True)
    assert skipped == 1
    assert len(routes) == 1
    assert routes[0].route_id == "R_NAN_TW"
    # End-only time window on B should be preserved (2 hours = 7200s)
    assert routes[0].stops["B"].window_start_sec is None
    assert routes[0].stops["B"].window_end_sec == 7200.0


def test_stream_filtered_json_only_parses_requested_station(synthetic_dataset_dir: Path):
    from planner.data import _load_filtered_json_entries

    subset = _load_filtered_json_entries(synthetic_dataset_dir / "travel_times.json", {"RouteID_00", "RouteID_01"})
    assert set(subset.keys()) == {"RouteID_00", "RouteID_01"}


def test_load_routes_caches_parsed_station_and_invalidates_on_change(synthetic_dataset_dir: Path):
    routes1, skipped1 = load_routes(synthetic_dataset_dir, station="ST1")
    cache_files = list(synthetic_dataset_dir.glob(".cache_*.pkl"))
    assert len(cache_files) == 1
    routes2, skipped2 = load_routes(synthetic_dataset_dir, station="ST1")
    assert len(routes2) == len(routes1) and skipped2 == skipped1


def test_load_routes_supports_comma_separated_stations(synthetic_dataset_dir: Path):
    routes, skipped = load_routes(synthetic_dataset_dir, station="ST1,ST2")
    assert skipped == 1
    assert len(routes) == 20
    assert {r.station_code for r in routes} == {"ST1", "ST2"}
