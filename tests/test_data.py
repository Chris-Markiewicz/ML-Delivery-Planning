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
