"""Download, stream-filter, parse, validate, and chronologically split Amazon almrrc2021 routes."""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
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


def _skip_json_value(fh, buf: str, pos: int, chunk_size: int) -> tuple[str, int]:
    """Advance past one top-level JSON value in stream without allocating Python objects."""
    while True:
        while pos < len(buf) and buf[pos] in " \t\r\n":
            pos += 1
        if pos < len(buf):
            break
        more = fh.read(chunk_size)
        if not more:
            return "", 0
        buf, pos = more, 0

    first = buf[pos]
    if first in "{[":
        depth = 0
        in_str = False
        esc = False
        while True:
            n = len(buf)
            while pos < n:
                ch = buf[pos]
                pos += 1
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch in "{[":
                        depth += 1
                    elif ch in "}]":
                        depth -= 1
                        if depth == 0:
                            return buf, pos
            more = fh.read(chunk_size)
            if not more:
                return "", 0
            buf, pos = more, 0

    if first == '"':
        pos += 1
        esc = False
        while True:
            n = len(buf)
            while pos < n:
                ch = buf[pos]
                pos += 1
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    return buf, pos
            more = fh.read(chunk_size)
            if not more:
                return "", 0
            buf, pos = more, 0

    # Primitive literal (number, true, false, null, NaN)
    while True:
        n = len(buf)
        while pos < n and buf[pos] not in ",} \t\r\n":
            pos += 1
        if pos < n:
            return buf, pos
        more = fh.read(chunk_size)
        if not more:
            return "", 0
        buf, pos = more, 0


def _load_filtered_json_entries(
    path: Path,
    keep_ids: set[str] | None,
    chunk_size: int = 4 * 1024 * 1024,
) -> dict:
    """Stream a top-level JSON object and decode only keys in keep_ids to bound RAM."""
    if keep_ids is None:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}

    if not keep_ids:
        return {}

    decoder = json.JSONDecoder()
    result: dict = {}

    with path.open("r", encoding="utf-8") as fh:
        buf = fh.read(chunk_size)
        pos = 0

        def ensure(min_chars: int = 1) -> bool:
            nonlocal buf, pos
            if len(buf) - pos >= min_chars:
                return True
            more = fh.read(chunk_size)
            if not more:
                return len(buf) - pos >= min_chars
            buf = buf[pos:] + more
            pos = 0
            return True

        def skip_ws() -> None:
            nonlocal buf, pos
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buf):
                    return
                more = fh.read(chunk_size)
                if not more:
                    buf, pos = "", 0
                    return
                buf, pos = more, 0

        skip_ws()
        if not buf or buf[pos] != "{":
            return {}
        pos += 1

        while len(result) < len(keep_ids):
            skip_ws()
            if not buf or buf[pos] == "}":
                break
            if buf[pos] == ",":
                pos += 1
                skip_ws()
                if not buf or buf[pos] == "}":
                    break

            # Decode top-level key string
            while True:
                try:
                    key, pos = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    more = fh.read(chunk_size)
                    if not more:
                        raise
                    buf = buf[pos:] + more
                    pos = 0

            skip_ws()
            if not ensure(1) or buf[pos] != ":":
                break
            pos += 1
            skip_ws()

            if key in keep_ids:
                while True:
                    try:
                        val, pos = decoder.raw_decode(buf, pos)
                        break
                    except json.JSONDecodeError:
                        more = fh.read(chunk_size)
                        if not more:
                            raise
                        buf = buf[pos:] + more
                        pos = 0
                result[key] = val
            else:
                buf, pos = _skip_json_value(fh, buf, pos, chunk_size)
                if not buf:
                    break

            if pos > chunk_size:
                buf = buf[pos:]
                pos = 0

    return result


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


def _dataset_fingerprint(data_dir: Path) -> tuple[tuple[str, int, int], ...]:
    fp = []
    for fname in DATASET_FILES:
        st = (data_dir / fname).stat()
        fp.append((fname, int(st.st_size), int(st.st_mtime_ns)))
    return tuple(fp)


def load_routes(
    data_dir: Path,
    station: str | None = None,
    full: bool = False,
) -> tuple[list[Route], int]:
    """Load, validate, and optionally filter almrrc2021 routes with bounded memory and disk cache."""
    data_dir = Path(data_dir)
    for fname in DATASET_FILES:
        if not (data_dir / fname).exists():
            raise FileNotFoundError(f"Missing dataset file: {data_dir / fname}")

    target_stations: list[str] | None = None
    if station is not None and not full:
        target_stations = sorted({s.strip() for s in station.split(",") if s.strip()})
        if not target_stations:
            return [], 0

    fingerprint = _dataset_fingerprint(data_dir)
    scope_tag = "full" if full else (f"station_{'_'.join(target_stations)}" if target_stations else "default")
    cache_path = data_dir / f".cache_{scope_tag}.pkl"
    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
                return cached["routes"], int(cached["skipped"])
        except Exception:
            pass

    with (data_dir / "route_data.json").open("r", encoding="utf-8") as fh:
        raw_routes = json.load(fh)
    if not isinstance(raw_routes, dict):
        return [], 0

    if target_stations is None and not full:
        counts = Counter(
            str(meta.get("station_code", ""))
            for meta in raw_routes.values()
            if isinstance(meta, dict) and meta.get("station_code")
        )
        default_st = _select_default_station(counts)
        target_stations = [default_st] if default_st is not None else None

    keep_ids: set[str] | None = None
    if not full and target_stations is not None:
        allowed = set(target_stations)
        keep_ids = {
            rid
            for rid, meta in raw_routes.items()
            if isinstance(meta, dict) and str(meta.get("station_code", "")) in allowed
        }

    raw_packages = _load_filtered_json_entries(data_dir / "package_data.json", keep_ids)
    raw_times = _load_filtered_json_entries(data_dir / "travel_times.json", keep_ids)
    raw_seqs = _load_filtered_json_entries(data_dir / "actual_sequences.json", keep_ids)

    routes: list[Route] = []
    skipped = 0
    invalid_windows = 0

    route_items = (
        ((rid, raw_routes[rid]) for rid in keep_ids)
        if keep_ids is not None
        else list(raw_routes.items())
    )

    for route_id, meta in route_items:
        pkg_block = raw_packages.pop(route_id, None)
        tt_block = raw_times.pop(route_id, None)
        seq_entry = raw_seqs.pop(route_id, None)

        if not isinstance(meta, dict):
            skipped += 1
            continue
        station_code = str(meta.get("station_code", ""))

        raw_stops = meta.get("stops")
        seq_block = seq_entry.get("actual") if isinstance(seq_entry, dict) else None
        if (
            not isinstance(raw_stops, dict)
            or len(raw_stops) < 3
            or not isinstance(seq_block, dict)
            or not isinstance(tt_block, dict)
        ):
            skipped += 1
            continue

        if not all(isinstance(info, dict) for info in raw_stops.values()):
            skipped += 1
            continue

        depot_candidates = [sid for sid, info in raw_stops.items() if info.get("type") == "Station"]
        if len(depot_candidates) != 1:
            skipped += 1
            continue
        depot_id = depot_candidates[0]

        stop_keys = set(raw_stops.keys())
        if set(seq_block.keys()) != stop_keys or not stop_keys.issubset(tt_block.keys()):
            skipped += 1
            continue

        if not all(
            isinstance(tt_block[u], dict) and stop_keys.issubset(tt_block[u].keys())
            for u in stop_keys
        ):
            skipped += 1
            continue

        actual_seq = [sid for sid, _ in sorted(seq_block.items(), key=lambda kv: kv[1])]
        if actual_seq[0] != depot_id:
            skipped += 1
            continue

        date_str = str(meta.get("date_YYYY_MM_DD", ""))
        dep_utc = str(meta.get("departure_time_utc", "00:00:00"))
        dep_dt = _parse_ts(f"{date_str} {dep_utc}")
        pkg_map = pkg_block if isinstance(pkg_block, dict) else {}

        stops: dict[str, Stop] = {}
        for sid, sinfo in raw_stops.items():
            zone_id, superzone_id = _normalize_zone(sinfo.get("zone_id"))
            raw_pkgs = pkg_map.get(sid)
            pkgs = raw_pkgs if isinstance(raw_pkgs, dict) else {}
            pkg_count = len(pkgs)
            total_vol = 0.0
            total_svc = 0.0
            starts: list[float] = []
            ends: list[float] = []

            for pinfo in pkgs.values():
                if not isinstance(pinfo, dict):
                    continue
                raw_dims = pinfo.get("dimensions")
                dims = raw_dims if isinstance(raw_dims, dict) else {}
                total_vol += (
                    _safe_float(dims.get("depth_cm"))
                    * _safe_float(dims.get("height_cm"))
                    * _safe_float(dims.get("width_cm"))
                )
                total_svc += max(0.0, _safe_float(pinfo.get("planned_service_time_seconds")))
                raw_tw = pinfo.get("time_window")
                tw = raw_tw if isinstance(raw_tw, dict) else {}
                if dep_dt is not None and tw:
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
                    elif ts_s is None and ts_e is not None:
                        e_sec = (ts_e - dep_dt).total_seconds()
                        ends.append(e_sec)

            win_start: float | None = None
            win_end: float | None = None
            if ends:
                tight_e = min(ends)
                if starts:
                    tight_s = max(starts)
                    if tight_e > tight_s:
                        win_start, win_end = tight_s, tight_e
                    else:
                        invalid_windows += 1
                else:
                    win_end = tight_e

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
            u: {v: max(0.0, _safe_float(tt_block[u][v])) for v in stops}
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
    try:
        tmp_cache = cache_path.with_suffix(".pkl.part")
        with tmp_cache.open("wb") as fh:
            pickle.dump({"fingerprint": fingerprint, "routes": routes, "skipped": skipped}, fh)
        os.replace(tmp_cache, cache_path)
    except OSError:
        pass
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
