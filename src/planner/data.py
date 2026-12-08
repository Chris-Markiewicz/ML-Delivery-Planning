"""Download, parse, validate, and chronologically split Amazon almrrc2021 routes."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

BASE_S3_URL = (
    "https://amazon-last-mile-challenges.s3.us-west-2.amazonaws.com/"
    "almrrc2021/almrrc2021-data-training/model_build_inputs/"
)
DATASET_FILES = (
    "route_data.json",
    "package_data.json",
    "travel_times.json",
    "actual_sequences.json",
)


@dataclass(frozen=True)
class Stop:
    stop_id: str
    lat: float
    lng: float
    stop_type: str
    zone_id: str
    superzone_id: str
    package_count: int
    total_volume_cm3: float
    service_time_sec: float
    window_start_sec: float | None
    window_end_sec: float | None


@dataclass(frozen=True)
class Route:
    route_id: str
    station_code: str
    date_str: str
    departure_utc: str
    route_score: str
    depot_id: str
    stops: dict[str, Stop]
    travel_times: dict[str, dict[str, float]]
    actual_sequence: list[str]


def download_dataset(
    data_dir: Path,
    force: bool = False,
    opener: Callable[[str], object] | None = None,
) -> list[Path]:
    """Download the four almrrc2021 training JSON files via HTTPS with atomic rename."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    open_fn = opener or urllib.request.urlopen
    out_paths: list[Path] = []

    for filename in DATASET_FILES:
        dest = data_dir / filename
        out_paths.append(dest)
        if dest.exists() and not force:
            continue
        part = data_dir / f"{filename}.part"
        url = f"{BASE_S3_URL}{filename}"
        try:
            with open_fn(url) as resp, part.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 1024)
            os.replace(part, dest)
        except Exception:
            if part.exists():
                part.unlink()
            raise
    return out_paths


def _normalize_zone(raw_zone: object) -> tuple[str, str]:
    if not isinstance(raw_zone, str) or not raw_zone.strip():
        return "UNKNOWN", "UNKNOWN"
    z = raw_zone.strip()
    return z, z.split(".")[0]


def _parse_ts(raw_ts: object) -> datetime | None:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    try:
        return datetime.strptime(raw_ts.strip()[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _safe_float(val: object, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _select_default_station(station_counts: Counter[str]) -> str | None:
    if not station_counts:
        return None
    eligible = [(abs(cnt - 300), -cnt, st) for st, cnt in station_counts.items() if cnt >= 200]
    if eligible:
        eligible.sort()
        return eligible[0][2]
    return station_counts.most_common(1)[0][0]


def load_routes(
    data_dir: Path,
    station: str | None = None,
    full: bool = False,
) -> tuple[list[Route], int]:
    """Load, validate, and optionally filter almrrc2021 routes from JSON files."""
    data_dir = Path(data_dir)
    for fname in DATASET_FILES:
        if not (data_dir / fname).exists():
            raise FileNotFoundError(f"Missing dataset file: {data_dir / fname}")

    with (data_dir / "route_data.json").open("r", encoding="utf-8") as fh:
        raw_routes: dict = json.load(fh)
    with (data_dir / "package_data.json").open("r", encoding="utf-8") as fh:
        raw_packages: dict = json.load(fh)
    with (data_dir / "travel_times.json").open("r", encoding="utf-8") as fh:
        raw_times: dict = json.load(fh)
    with (data_dir / "actual_sequences.json").open("r", encoding="utf-8") as fh:
        raw_seqs: dict = json.load(fh)

    target_station = station
    if target_station is None and not full:
        counts = Counter(
            str(meta.get("station_code", ""))
            for meta in raw_routes.values()
            if isinstance(meta, dict) and meta.get("station_code")
        )
        target_station = _select_default_station(counts)

    routes: list[Route] = []
    skipped = 0
    invalid_windows = 0

    for route_id, meta in raw_routes.items():
        station_code = str(meta.get("station_code", ""))
        if not full and target_station is not None and station_code != target_station:
            continue

        raw_stops = meta.get("stops") or {}
        seq_block = (raw_seqs.get(route_id) or {}).get("actual")
        tt_block = raw_times.get(route_id)
        pkg_block = raw_packages.get(route_id) or {}

        if not isinstance(raw_stops, dict) or len(raw_stops) < 3 or not seq_block or not tt_block:
            skipped += 1
            continue

        depot_candidates = [sid for sid, info in raw_stops.items() if info.get("type") == "Station"]
        if len(depot_candidates) != 1:
            skipped += 1
            continue
        depot_id = depot_candidates[0]

        if set(seq_block.keys()) != set(raw_stops.keys()) or not set(raw_stops.keys()).issubset(tt_block.keys()):
            skipped += 1
            continue

        actual_seq = [sid for sid, _ in sorted(seq_block.items(), key=lambda kv: kv[1])]
        if actual_seq[0] != depot_id:
            skipped += 1
            continue

        date_str = str(meta.get("date_YYYY_MM_DD", ""))
        dep_utc = str(meta.get("departure_time_utc", "00:00:00"))
        dep_dt = _parse_ts(f"{date_str} {dep_utc}")

        stops: dict[str, Stop] = {}
        for sid, sinfo in raw_stops.items():
            zone_id, superzone_id = _normalize_zone(sinfo.get("zone_id"))
            pkgs = pkg_block.get(sid) or {}
            pkg_count = len(pkgs)
            total_vol = 0.0
            total_svc = 0.0
            starts: list[float] = []
            ends: list[float] = []

            for pinfo in pkgs.values():
                dims = pinfo.get("dimensions") or {}
                total_vol += (
                    _safe_float(dims.get("depth_cm"))
                    * _safe_float(dims.get("height_cm"))
                    * _safe_float(dims.get("width_cm"))
                )
                total_svc += max(0.0, _safe_float(pinfo.get("planned_service_time_seconds")))
                tw = pinfo.get("time_window") or {}
                if dep_dt is not None:
                    ts_s = _parse_ts(tw.get("start_time_utc"))
                    ts_e = _parse_ts(tw.get("end_time_utc"))
                    if ts_s is not None and ts_e is not None:
                        s_sec = (ts_s - dep_dt).total_seconds()
                        e_sec = (ts_e - dep_dt).total_seconds()
                        if e_sec > s_sec:
                            starts.append(s_sec)
                            ends.append(e_sec)
                        else:
                            invalid_windows += 1

            win_start: float | None = None
            win_end: float | None = None
            if starts and ends:
                tight_s = max(starts)
                tight_e = min(ends)
                if tight_e > tight_s:
                    win_start, win_end = tight_s, tight_e
                else:
                    invalid_windows += 1

            stops[sid] = Stop(
                stop_id=sid,
                lat=_safe_float(sinfo.get("lat")),
                lng=_safe_float(sinfo.get("lng")),
                stop_type=str(sinfo.get("type", "Dropoff")),
                zone_id=zone_id,
                superzone_id=superzone_id,
                package_count=pkg_count,
                total_volume_cm3=total_vol,
                service_time_sec=total_svc,
                window_start_sec=win_start,
                window_end_sec=win_end,
            )

        clean_tt: dict[str, dict[str, float]] = {
            u: {v: max(0.0, _safe_float(tt_block[u].get(v))) for v in stops}
            for u in stops
        }

        routes.append(
            Route(
                route_id=route_id,
                station_code=station_code,
                date_str=date_str,
                departure_utc=dep_utc,
                route_score=str(meta.get("route_score", "Medium")),
                depot_id=depot_id,
                stops=stops,
                travel_times=clean_tt,
                actual_sequence=actual_seq,
            )
        )

    if skipped:
        log.warning("Skipped %d malformed routes", skipped)
    if invalid_windows:
        log.warning("Ignored %d invalid time windows (end <= start)", invalid_windows)
    return routes, skipped


def split_routes_chronologically(
    routes: list[Route],
) -> tuple[list[Route], list[Route], list[Route]]:
    """Split routes 70/15/15 chronologically within each station to prevent temporal leakage."""
    by_station: dict[str, list[Route]] = defaultdict(list)
    for r in routes:
        by_station[r.station_code].append(r)

    train: list[Route] = []
    val: list[Route] = []
    test: list[Route] = []

    for station in sorted(by_station):
        ordered = sorted(by_station[station], key=lambda r: (r.date_str, r.departure_utc, r.route_id))
        n = len(ordered)
        if n < 3:
            train.extend(ordered)
            continue
        n_train = max(1, min(n - 2, int(round(0.70 * n))))
        n_val = max(1, min(n - n_train - 1, int(round(0.15 * n))))
        train.extend(ordered[:n_train])
        val.extend(ordered[n_train : n_train + n_val])
        test.extend(ordered[n_train + n_val :])

    return train, val, test
