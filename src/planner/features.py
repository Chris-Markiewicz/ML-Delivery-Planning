"""Zone-level Markov transition priors and 12-feature directed edge extraction."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np

from planner.data import Route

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
