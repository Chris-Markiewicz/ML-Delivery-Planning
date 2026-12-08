"""LightGBM edge preference model, cost-matrix shaping, alpha tuning, and persistence."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from planner.data import Route
from planner.features import (
    FEATURE_NAMES,
    ZoneMarkov,
    build_training_dataset,
    extract_route_edge_features,
)
from planner.metrics import almrrc_score
from planner.solver import solve_route


def _stratified_sample(routes: list[Route], limit: int) -> list[Route]:
    """Deterministically sample up to limit routes spread evenly across stations/order."""
    if len(routes) <= limit:
        return list(routes)
    indices = np.linspace(0, len(routes) - 1, limit, dtype=int)
    return [routes[int(i)] for i in indices]


class EdgePreferenceModel:
    """Combines ZoneMarkov priors with LightGBM next-stop probability estimation."""

    def __init__(self, k_negatives: int = 15) -> None:
        self.k_negatives = k_negatives
        self.zone_markov = ZoneMarkov()
        self.clf: lgb.LGBMClassifier | None = None
        self.best_alpha: float = 0.0
        self.best_zone_alpha: float = 0.0
        self.train_summary: dict[str, float] = {}
        self.metadata: dict = {}

    def fit(
        self,
        train_routes: list[Route],
        val_routes: list[Route],
        alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0),
        tune_limit_routes: int = 40,
        solver_time_limit_ms: int = 250,
    ) -> dict[str, float]:
        """Fit ZoneMarkov and LightGBM, evaluate val metrics, and tune alpha on val split."""
        self.zone_markov = ZoneMarkov().fit(train_routes)
        X_train, y_train = build_training_dataset(train_routes, self.zone_markov, k_negatives=self.k_negatives)
        if len(y_train) == 0:
            raise ValueError("Cannot train EdgePreferenceModel on empty training dataset")

        self.clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.clf.fit(X_train, y_train)

        eval_routes = val_routes if val_routes else train_routes[: min(10, len(train_routes))]
        X_val, y_val = build_training_dataset(eval_routes, self.zone_markov, k_negatives=self.k_negatives)
        val_auc = 0.5
        if len(y_val) > 0 and len(set(y_val.tolist())) == 2:
            val_probs = self.clf.predict_proba(X_val)[:, 1]
            val_auc = float(roc_auc_score(y_val, val_probs))

        top1_hits = 0
        top1_total = 0
        tune_slice = _stratified_sample(eval_routes, tune_limit_routes)
        for r in tune_slice:
            ids = list(r.stops.keys())
            id_to_idx = {sid: idx for idx, sid in enumerate(ids)}
            probs = self.predict_edge_probs(r, ids, zone_only=False)
            for u, v_true in zip(r.actual_sequence[:-1], r.actual_sequence[1:]):
                u_i = id_to_idx[u]
                row = probs[u_i].copy()
                row[u_i] = -1.0
                if int(np.argmax(row)) == id_to_idx[v_true]:
                    top1_hits += 1
                top1_total += 1
        val_top1 = float(top1_hits / max(1, top1_total))

        self.best_alpha, best_val_score = self._tune_alpha(
            tune_slice, alpha_grid, zone_only=False, time_limit_ms=solver_time_limit_ms
        )
        self.best_zone_alpha, best_zone_score = self._tune_alpha(
            tune_slice, alpha_grid, zone_only=True, time_limit_ms=solver_time_limit_ms
        )

        self.train_summary = {
            "train_edges": float(len(y_train)),
            "val_auc": val_auc,
            "val_top1_acc": val_top1,
            "best_alpha": self.best_alpha,
            "val_almrrc_ml": best_val_score,
            "best_zone_alpha": self.best_zone_alpha,
            "val_almrrc_zone": best_zone_score,
        }
        return dict(self.train_summary)

    def _tune_alpha(
        self,
        routes: list[Route],
        alpha_grid: tuple[float, ...],
        zone_only: bool,
        time_limit_ms: int,
    ) -> tuple[float, float]:
        # Precompute stop IDs and edge probabilities once per route (independent of alpha).
        cached = []
        for r in routes:
            ids = list(r.stops.keys())
            probs = self.predict_edge_probs(r, ids, zone_only=zone_only)
            cached.append((r, ids, probs))

        best_a = float(alpha_grid[0])
        best_score = float("inf")
        for alpha in alpha_grid:
            scores: list[float] = []
            for r, ids, probs in cached:
                cost = self._cost_matrix_from_probs(r, ids, probs, alpha=float(alpha))
                res = solve_route(r, cost_matrix=cost, stop_ids=ids, time_limit_ms=time_limit_ms)
                scores.append(almrrc_score(r.actual_sequence, res.sequence, r.travel_times))
            mean_score = float(np.mean(scores)) if scores else 0.0
            if mean_score < best_score:
                best_score = mean_score
                best_a = float(alpha)
        return best_a, best_score

    def predict_edge_probs(
        self,
        route: Route,
        stop_ids: list[str],
        zone_only: bool = False,
    ) -> np.ndarray:
        """Return an (N, N) probability matrix in [0, 1] for directed stop transitions."""
        n = len(stop_ids)
        probs = np.zeros((n, n), dtype=np.float64)
        if n <= 1:
            return probs

        if zone_only:
            for i, u in enumerate(stop_ids):
                su = route.stops[u]
                for j, v in enumerate(stop_ids):
                    if i == j:
                        continue
                    sv = route.stops[v]
                    same_z = 1.0 if (su.zone_id == sv.zone_id and su.zone_id != "UNKNOWN") else 0.0
                    lp = self.zone_markov.log_prob(su.zone_id, sv.zone_id)
                    # Blend empirical zone transition probability with same-zone bonus in [0, 1].
                    probs[i, j] = min(1.0, max(0.0, 0.5 * same_z + 0.5 * math.exp(lp)))
            return probs

        if self.clf is None:
            raise RuntimeError("EdgePreferenceModel must be fit before predicting")

        X, pairs = extract_route_edge_features(route, self.zone_markov, stop_ids=stop_ids)
        if len(pairs) == 0:
            return probs
        p_hat = self.clf.predict_proba(X)[:, 1]
        for (i, j), p in zip(pairs, p_hat):
            probs[i, j] = float(np.clip(p, 0.0, 1.0))
        return probs

    @staticmethod
    def _cost_matrix_from_probs(
        route: Route,
        stop_ids: list[str],
        probs: np.ndarray | None,
        alpha: float,
    ) -> list[list[int]]:
        n = len(stop_ids)
        if alpha == 0.0 or probs is None:
            return [
                [0 if i == j else int(round(route.travel_times[stop_ids[i]][stop_ids[j]])) for j in range(n)]
                for i in range(n)
            ]
        matrix: list[list[int]] = []
        for i, u in enumerate(stop_ids):
            row: list[int] = []
            for j, v in enumerate(stop_ids):
                if i == j:
                    row.append(0)
                else:
                    tt = route.travel_times[u][v]
                    mult = 1.0 + alpha * (1.0 - float(probs[i, j]))
                    row.append(max(0, int(round(tt * mult))))
            matrix.append(row)
        return matrix

    def build_cost_matrix(
        self,
        route: Route,
        stop_ids: list[str],
        alpha: float | None = None,
        zone_only: bool = False,
    ) -> list[list[int]]:
        """Build integer OR-Tools cost matrix: round(travel_time * (1 + alpha * (1 - p_hat)))."""
        eff_alpha = (
            float(alpha)
            if alpha is not None
            else (self.best_zone_alpha if zone_only else self.best_alpha)
        )
        probs = None if eff_alpha == 0.0 else self.predict_edge_probs(route, stop_ids, zone_only=zone_only)
        return self._cost_matrix_from_probs(route, stop_ids, probs, alpha=eff_alpha)

    def feature_importances(self) -> list[tuple[str, float]]:
        """Return LightGBM feature importances sorted descending."""
        if self.clf is None:
            return []
        raw = self.clf.feature_importances_.astype(float)
        total = float(raw.sum()) or 1.0
        pairs = [(name, float(val / total)) for name, val in zip(FEATURE_NAMES, raw)]
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        return pairs

    def save(self, path: Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if metadata is not None:
            self.metadata = dict(metadata)
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> EdgePreferenceModel:
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected EdgePreferenceModel, got {type(obj).__name__}")
        return obj
