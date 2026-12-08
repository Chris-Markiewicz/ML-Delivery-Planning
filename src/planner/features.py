"""Zone-level Markov transition priors and 12-feature directed edge extraction."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

from planner.data import Route

ZONE_COORD_RE = re.compile(r"^([A-Za-z]+)-(\d+)\.(\d+)([A-Za-z]+)$")

ZONE_FEATURE_NAMES: tuple[str, ...] = (
    "min_travel_time_sec",
    "centroid_haversine_m",
    "zone_time_rank",
    "same_region",
    "abs_major_diff",
    "abs_minor_diff",
    "abs_letter_diff",
    "same_superzone",
    "zone_markov_logprob",
    "superzone_markov_logprob",
)

FEATURE_NAMES: tuple[str, ...] = (
    "travel_time_sec",
    "haversine_m",
    "time_rank_from_u",
    "same_zone",
    "same_superzone",
    "zone_markov_logprob",
    "superzone_markov_logprob",
    "v_pkg_count",
    "v_total_volume_cm3",
    "v_service_time_sec",
    "v_has_window",
    "v_window_slack_sec",
)


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two WGS-84 coordinates in meters."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


class ZoneMarkov:
    """Laplace-smoothed empirical transition log-probabilities over zone_id and superzone_id."""

    def __init__(self, smoothing: float = 1.0) -> None:
        self.smoothing = smoothing
        self._z_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._z_totals: Counter[str] = Counter()
        self._z_vocab: set[str] = set()
        self._sz_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._sz_totals: Counter[str] = Counter()
        self._sz_vocab: set[str] = set()

    def fit(self, routes: list[Route]) -> ZoneMarkov:
        high = [r for r in routes if r.route_score == "High"]
        source = high if high else routes
        for route in source:
            seq = route.actual_sequence
            for u_id, v_id in zip(seq[:-1], seq[1:]):
                su = route.stops[u_id]
                sv = route.stops[v_id]
                self._z_counts[su.zone_id][sv.zone_id] += 1
                self._z_totals[su.zone_id] += 1
                self._z_vocab.add(su.zone_id)
                self._z_vocab.add(sv.zone_id)

                self._sz_counts[su.superzone_id][sv.superzone_id] += 1
                self._sz_totals[su.superzone_id] += 1
                self._sz_vocab.add(su.superzone_id)
                self._sz_vocab.add(sv.superzone_id)
        return self

    def log_prob(self, u_zone: str, v_zone: str) -> float:
        vocab_size = max(2, len(self._z_vocab) + 1)
        count = self._z_counts.get(u_zone, {}).get(v_zone, 0)
        total = self._z_totals.get(u_zone, 0)
        prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
        return math.log(prob)

    def superzone_log_prob(self, u_sz: str, v_sz: str) -> float:
        vocab_size = max(2, len(self._sz_vocab) + 1)
        count = self._sz_counts.get(u_sz, {}).get(v_sz, 0)
        total = self._sz_totals.get(u_sz, 0)
        prob = (count + self.smoothing) / (total + self.smoothing * vocab_size)
        return math.log(prob)


def _pair_feature_row(
    route: Route,
    u_id: str,
    v_id: str,
    rank: float,
    zone_markov: ZoneMarkov,
) -> list[float]:
    su = route.stops[u_id]
    sv = route.stops[v_id]
    same_zone = 1.0 if (su.zone_id == sv.zone_id and su.zone_id != "UNKNOWN") else 0.0
    same_sz = 1.0 if (su.superzone_id == sv.superzone_id and su.superzone_id != "UNKNOWN") else 0.0
    has_win = 1.0 if sv.window_end_sec is not None else 0.0
    win_slack = float(sv.window_end_sec) if sv.window_end_sec is not None else 86400.0
    return [
        float(route.travel_times[u_id][v_id]),
        haversine_m(su.lat, su.lng, sv.lat, sv.lng),
        float(rank),
        same_zone,
        same_sz,
        zone_markov.log_prob(su.zone_id, sv.zone_id),
        zone_markov.superzone_log_prob(su.superzone_id, sv.superzone_id),
        float(sv.package_count),
        float(sv.total_volume_cm3),
        float(sv.service_time_sec),
        has_win,
        win_slack,
    ]


def _outgoing_ranks(route: Route, stop_ids: list[str]) -> dict[str, dict[str, int]]:
    ranks: dict[str, dict[str, int]] = {}
    for u in stop_ids:
        others = [v for v in stop_ids if v != u]
        others.sort(key=lambda v: route.travel_times[u][v])
        ranks[u] = {v: idx for idx, v in enumerate(others)}
    return ranks


def extract_route_edge_features(
    route: Route,
    zone_markov: ZoneMarkov,
    stop_ids: list[str] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract all off-diagonal directed edge features for stop_ids in one batch."""
    ids = list(stop_ids) if stop_ids is not None else list(route.stops.keys())
    ranks = _outgoing_ranks(route, ids)
    rows: list[list[float]] = []
    pairs: list[tuple[int, int]] = []
    for i, u in enumerate(ids):
        u_ranks = ranks[u]
        for j, v in enumerate(ids):
            if i == j:
                continue
            rows.append(_pair_feature_row(route, u, v, float(u_ranks[v]), zone_markov))
            pairs.append((i, j))
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), []
    return np.asarray(rows, dtype=np.float32), pairs


def build_training_dataset(
    routes: list[Route],
    zone_markov: ZoneMarkov,
    k_negatives: int = 15,
    k_far_negatives: int = 15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build binary next-stop training matrix with top-K hard negatives plus random far negatives."""
    rng = random.Random(seed)
    rows: list[list[float]] = []
    labels: list[int] = []

    for route in routes:
        seq = route.actual_sequence
        ids = list(route.stops.keys())
        ranks = _outgoing_ranks(route, ids)
        for u, v_true in zip(seq[:-1], seq[1:]):
            u_ranks = ranks[u]
            rows.append(_pair_feature_row(route, u, v_true, float(u_ranks[v_true]), zone_markov))
            labels.append(1)

            ordered_neg = [v for v in u_ranks if v != v_true]
            near_neg = ordered_neg[:k_negatives]
            far_pool = ordered_neg[k_negatives:]
            far_neg = (
                rng.sample(far_pool, k_far_negatives)
                if len(far_pool) > k_far_negatives
                else far_pool
            )
            for v_neg in (*near_neg, *far_neg):
                rows.append(_pair_feature_row(route, u, v_neg, float(u_ranks[v_neg]), zone_markov))
                labels.append(0)

    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def parse_zone_coords(zone_id: str) -> tuple[str, int, int, int]:
    """Parse structured zone_id '<Region>-<Major>.<Minor><Letter>' into grid coordinates."""
    match = ZONE_COORD_RE.match(zone_id or "")
    if not match:
        return ("", -999, -999, -999)
    region, major, minor, letters = match.groups()
    letter_val = sum((ord(ch.upper()) - 64) * (26**i) for i, ch in enumerate(reversed(letters)))
    return (region.upper(), int(major), int(minor), letter_val)


def build_route_zone_graph(
    route: Route,
    stop_ids: list[str],
    start_stop_id: str,
) -> tuple[list[str], dict[str, tuple[float, float]], dict[str, dict[str, float]], dict[str, dict[str, int]], str]:
    """Group stop_ids by zone_id and compute zone centroids, min travel times, and ranks."""
    start_stop = route.stops[start_stop_id]
    start_zone = "__START__" if (start_stop_id == route.depot_id or start_stop.zone_id == "UNKNOWN") else start_stop.zone_id

    z_stops: dict[str, list[str]] = {start_zone: [start_stop_id]} if start_zone == "__START__" else {start_zone: []}
    for sid in stop_ids:
        if sid == start_stop_id and start_zone == "__START__":
            continue
        z = route.stops[sid].zone_id
        if z == "UNKNOWN":
            continue
        z_stops.setdefault(z, []).append(sid)

    zones = [start_zone, *[z for z in z_stops if z != start_zone]]
    centroids: dict[str, tuple[float, float]] = {
        z: (
            float(np.mean([route.stops[s].lat for s in z_stops[z]])),
            float(np.mean([route.stops[s].lng for s in z_stops[z]])),
        )
        for z in zones
    }
    min_tt: dict[str, dict[str, float]] = {
        z1: {
            z2: (0.0 if z1 == z2 else min(route.travel_times[u][v] for u in z_stops[z1] for v in z_stops[z2]))
            for z2 in zones
        }
        for z1 in zones
    }
    ranks: dict[str, dict[str, int]] = {
        z1: {
            z2: idx
            for idx, z2 in enumerate(sorted((z for z in zones if z != z1), key=lambda z: min_tt[z1][z]))
        }
        for z1 in zones
    }
    return zones, centroids, min_tt, ranks, start_zone


def _zone_feature_row(
    z1: str,
    z2: str,
    min_tt_val: float,
    centroid_dist_m: float,
    rank: int,
    zone_markov: ZoneMarkov,
) -> list[float]:
    reg1, maj1, min1, let1 = parse_zone_coords(z1)
    reg2, maj2, min2, let2 = parse_zone_coords(z2)
    same_reg = 1.0 if (reg1 and reg2 and reg1 == reg2) else 0.0
    d_maj = float(abs(maj1 - maj2)) if same_reg else 50.0
    d_min = float(abs(min1 - min2)) if same_reg else 20.0
    d_let = float(abs(let1 - let2)) if same_reg else 26.0
    sz1 = z1.split(".")[0] if "." in z1 else "UNKNOWN"
    sz2 = z2.split(".")[0] if "." in z2 else "UNKNOWN"
    same_sz = 1.0 if (sz1 == sz2 and sz1 != "UNKNOWN") else 0.0
    return [
        float(min_tt_val),
        float(centroid_dist_m),
        float(rank),
        same_reg,
        d_maj,
        d_min,
        d_let,
        same_sz,
        zone_markov.log_prob(z1, z2),
        zone_markov.superzone_log_prob(sz1, sz2),
    ]


def extract_zone_edge_features(
    zones: list[str],
    centroids: dict[str, tuple[float, float]],
    min_tt: dict[str, dict[str, float]],
    ranks: dict[str, dict[str, int]],
    zone_markov: ZoneMarkov,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract directed zone-pair features for all (i != j, j != 0) transitions."""
    rows: list[list[float]] = []
    pairs: list[tuple[int, int]] = []
    for i, u in enumerate(zones):
        for j, v in enumerate(zones):
            if i == j or j == 0:
                continue
            cd = haversine_m(centroids[u][0], centroids[u][1], centroids[v][0], centroids[v][1])
            rows.append(_zone_feature_row(u, v, min_tt[u][v], cd, ranks[u][v], zone_markov))
            pairs.append((i, j))
    if not rows:
        return np.zeros((0, len(ZONE_FEATURE_NAMES)), dtype=np.float32), []
    return np.asarray(rows, dtype=np.float32), pairs


def build_zone_training_dataset(
    routes: list[Route],
    zone_markov: ZoneMarkov,
) -> tuple[np.ndarray, np.ndarray]:
    """Build binary zone-transition training dataset from deduplicated first-visit zone order."""
    rows: list[list[float]] = []
    labels: list[int] = []
    for route in routes:
        ids = list(route.stops.keys())
        zones, centroids, min_tt, ranks, start_zone = build_route_zone_graph(route, ids, route.depot_id)
        dedup = [start_zone]
        seen = {start_zone}
        for sid in route.actual_sequence[1:]:
            z = route.stops[sid].zone_id
            if z != "UNKNOWN" and z not in seen:
                seen.add(z)
                dedup.append(z)
        for u, v_true in zip(dedup[:-1], dedup[1:]):
            for v in zones:
                if v == u or v == start_zone:
                    continue
                cd = haversine_m(centroids[u][0], centroids[u][1], centroids[v][0], centroids[v][1])
                rows.append(_zone_feature_row(u, v, min_tt[u][v], cd, ranks[u][v], zone_markov))
                labels.append(1 if v == v_true else 0)
    if not rows:
        return np.zeros((0, len(ZONE_FEATURE_NAMES)), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int32)
