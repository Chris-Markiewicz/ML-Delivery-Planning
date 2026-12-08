"""LightGBM edge preference model, cost-matrix shaping, alpha tuning, and persistence."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from sklearn.metrics import roc_auc_score

from planner.data import Route
from planner.features import (
    FEATURE_NAMES,
    ZoneMarkov,
    build_route_zone_graph,
    build_training_dataset,
    build_zone_training_dataset,
    extract_route_edge_features,
    extract_zone_edge_features,
)
from planner.metrics import almrrc_score, route_travel_time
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
        self.zone_clf: lgb.LGBMClassifier | None = None
        self.best_alpha: float = 0.0
        self.best_gamma: float = 0.0
        self.best_zone_alpha: float = 0.0
        self.gamma_pareto: list[dict] = []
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
        """Fit ZoneMarkov, stop LightGBM, and Stage-1 zone LightGBM, then tune alpha/gamma on val."""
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

        Xz_train, yz_train = build_zone_training_dataset(train_routes, self.zone_markov)
        if len(yz_train) > 0 and len(set(yz_train.tolist())) == 2:
            self.zone_clf = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=10,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            self.zone_clf.fit(Xz_train, yz_train)
        else:
            self.zone_clf = None

        eval_routes = val_routes if val_routes else train_routes[: min(10, len(train_routes))]
        X_val, y_val = build_training_dataset(eval_routes, self.zone_markov, k_negatives=self.k_negatives)
        val_auc = 0.5
        if len(y_val) > 0 and len(set(y_val.tolist())) == 2:
            val_probs = self.clf.predict_proba(X_val)[:, 1]
            val_auc = float(roc_auc_score(y_val, val_probs))

        val_zone_auc = 0.5
        if self.zone_clf is not None:
            Xz_val, yz_val = build_zone_training_dataset(eval_routes, self.zone_markov)
            if len(yz_val) > 0 and len(set(yz_val.tolist())) == 2:
                val_zone_probs = self.zone_clf.predict_proba(Xz_val)[:, 1]
                val_zone_auc = float(roc_auc_score(yz_val, val_zone_probs))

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

        ml_alphas = tuple(a for a in alpha_grid if a <= 1.0) or alpha_grid
        gamma_grid = (0.0, 50.0, 150.0, 300.0, 600.0) if self.zone_clf is not None else (0.0,)
        self.best_alpha, self.best_gamma, best_val_score = self._tune_alpha_gamma(
            tune_slice, ml_alphas, gamma_grid, time_limit_ms=solver_time_limit_ms
        )
        self.best_zone_alpha, best_zone_score = self._tune_alpha(
            tune_slice, alpha_grid, zone_only=True, time_limit_ms=solver_time_limit_ms
        )

        self.train_summary = {
            "train_edges": float(len(y_train)),
            "val_auc": val_auc,
            "val_zone_auc": val_zone_auc,
            "val_top1_acc": val_top1,
            "best_alpha": self.best_alpha,
            "best_gamma": self.best_gamma,
            "val_almrrc_ml": best_val_score,
            "best_zone_alpha": self.best_zone_alpha,
            "val_almrrc_zone": best_zone_score,
        }
        return dict(self.train_summary)

    def solve_zone_order(
        self,
        route: Route,
        stop_ids: list[str],
        start_stop_id: str | None = None,
        time_limit_ms: int = 40,
    ) -> tuple[dict[str, int], str]:
        """Stage-1 open-path OR-Tools zone sequence solver using zone_clf probabilities."""
        start_id = (
            start_stop_id
            if start_stop_id is not None
            else (route.depot_id if route.depot_id in stop_ids else stop_ids[0])
        )
        zones, centroids, min_tt, ranks, start_zone = build_route_zone_graph(route, stop_ids, start_id)
        zone_clf = getattr(self, "zone_clf", None)
        nz = len(zones)
        if nz <= 2 or zone_clf is None:
            return {z: idx for idx, z in enumerate(zones)}, start_zone

        Xz, pairs = extract_zone_edge_features(zones, centroids, min_tt, ranks, self.zone_markov)
        zp = np.zeros((nz, nz), dtype=np.float64)
        if len(pairs) > 0:
            p_hat = zone_clf.predict_proba(Xz)[:, 1]
            for (i, j), p in zip(pairs, p_hat):
                zp[i, j] = float(np.clip(p, 0.0, 1.0))

        sink = nz
        manager = pywrapcp.RoutingIndexManager(nz + 1, 1, [0], [sink])
        routing = pywrapcp.RoutingModel(manager)
        mat = [
            [
                0
                if (i == j or i == sink or j == sink)
                else max(
                    0,
                    int(
                        round(
                            min_tt[zones[i]][zones[j]] * (1.0 + 4.0 * (1.0 - zp[i, j]))
                            + 600.0 * (1.0 - zp[i, j])
                        )
                    ),
                )
                for j in range(nz + 1)
            ]
            for i in range(nz + 1)
        ]
        cb_idx = routing.RegisterTransitCallback(
            lambda fi, ti: mat[manager.IndexToNode(fi)][manager.IndexToNode(ti)]
        )
        routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)

        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        params.time_limit.FromMilliseconds(max(10, int(time_limit_ms)))
        sol = routing.SolveWithParameters(params)

        order: list[str] = []
        if sol is not None:
            idx = routing.Start(0)
            while not routing.IsEnd(idx):
                node = manager.IndexToNode(idx)
                if node != sink:
                    order.append(zones[node])
                idx = sol.Value(routing.NextVar(idx))
        else:
            visited = [False] * nz
            curr = 0
            visited[0] = True
            order.append(zones[0])
            for _ in range(nz - 1):
                nxt = min((j for j in range(nz) if not visited[j]), key=lambda j: mat[curr][j])
                visited[nxt] = True
                order.append(zones[nxt])
                curr = nxt

        return {z: rank for rank, z in enumerate(order)}, start_zone

    def _tune_alpha_gamma(
        self,
        routes: list[Route],
        alpha_grid: tuple[float, ...],
        gamma_grid: tuple[float, ...],
        time_limit_ms: int,
    ) -> tuple[float, float, float]:
        cached = []
        for r in routes:
            ids = list(r.stops.keys())
            probs = self.predict_edge_probs(r, ids, zone_only=False)
            z_ranks, start_z = self.solve_zone_order(r, ids, start_stop_id=r.depot_id)
            cached.append((r, ids, probs, z_ranks, start_z))

        best_a = float(alpha_grid[0])
        best_g = float(gamma_grid[0])
        best_score = float("inf")
        grid_results: dict[tuple[float, float], tuple[float, float]] = {}
        stop_ms = max(10, time_limit_ms - 40) if time_limit_ms >= 100 else time_limit_ms
        for alpha in alpha_grid:
            for gamma in gamma_grid:
                scores: list[float] = []
                travels: list[float] = []
                for r, ids, probs, z_ranks, start_z in cached:
                    cost = self._cost_matrix_from_probs(
                        r,
                        ids,
                        probs,
                        alpha=float(alpha),
                        gamma=float(gamma),
                        zone_ranks=z_ranks,
                        start_zone=start_z,
                    )
                    res = solve_route(r, cost_matrix=cost, stop_ids=ids, time_limit_ms=stop_ms)
                    scores.append(almrrc_score(r.actual_sequence, res.sequence, r.travel_times))
                    travels.append(route_travel_time(res.sequence, r.travel_times) / 60.0)
                mean_score = float(np.mean(scores)) if scores else 0.0
                mean_travel = float(np.mean(travels)) if travels else 0.0
                grid_results[(float(alpha), float(gamma))] = (mean_score, mean_travel)
                if mean_score < best_score:
                    best_score = mean_score
                    best_a = float(alpha)
                    best_g = float(gamma)

        self.gamma_pareto = [
            {
                "gamma": float(g),
                "almrrc_score": grid_results[(best_a, float(g))][0],
                "travel_min": grid_results[(best_a, float(g))][1],
            }
            for g in gamma_grid
        ]
        return best_a, best_g, best_score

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
        gamma: float = 0.0,
        zone_ranks: dict[str, int] | None = None,
        start_zone: str = "__START__",
    ) -> list[list[int]]:
        n = len(stop_ids)
        if alpha == 0.0 and gamma == 0.0:
            return [
                [0 if i == j else int(round(route.travel_times[stop_ids[i]][stop_ids[j]])) for j in range(n)]
                for i in range(n)
            ]

        ranks = zone_ranks or {}
        start_id = route.depot_id if route.depot_id in stop_ids else stop_ids[0]
        stop_zones = [
            start_zone if (sid == start_id and start_zone == "__START__") else route.stops[sid].zone_id
            for sid in stop_ids
        ]
        matrix: list[list[int]] = []
        for i, u in enumerate(stop_ids):
            ru = ranks.get(stop_zones[i])
            row: list[int] = []
            for j, v in enumerate(stop_ids):
                if i == j:
                    row.append(0)
                else:
                    tt = route.travel_times[u][v]
                    mult = 1.0 if (alpha == 0.0 or probs is None) else (1.0 + alpha * (1.0 - float(probs[i, j])))
                    pen = 0.0
                    if gamma > 0.0 and ru is not None:
                        rv = ranks.get(stop_zones[j])
                        if rv is not None:
                            diff = rv - ru
                            if diff == 1:
                                pen = 0.2 * gamma
                            elif diff > 1:
                                pen = gamma * diff
                            elif diff < 0:
                                pen = 1.5 * gamma * abs(diff)
                    row.append(max(0, int(round(tt * mult + pen))))
            matrix.append(row)
        return matrix

    def build_cost_matrix(
        self,
        route: Route,
        stop_ids: list[str],
        alpha: float | None = None,
        zone_only: bool = False,
        gamma: float | None = None,
    ) -> list[list[int]]:
        """Build integer OR-Tools cost matrix combining stop-ML probabilities and Stage-1 zone order."""
        eff_alpha = (
            float(alpha)
            if alpha is not None
            else (self.best_zone_alpha if zone_only else self.best_alpha)
        )
        if zone_only or (alpha == 0.0 and gamma is None):
            eff_gamma = 0.0
        elif gamma is not None:
            eff_gamma = float(gamma)
        else:
            eff_gamma = float(getattr(self, "best_gamma", 0.0))

        probs = None if eff_alpha == 0.0 else self.predict_edge_probs(route, stop_ids, zone_only=zone_only)
        zone_ranks: dict[str, int] | None = None
        start_zone = "__START__"
        if eff_gamma > 0.0:
            start_id = route.depot_id if route.depot_id in stop_ids else stop_ids[0]
            zone_ranks, start_zone = self.solve_zone_order(route, stop_ids, start_stop_id=start_id)

        return self._cost_matrix_from_probs(
            route,
            stop_ids,
            probs,
            alpha=eff_alpha,
            gamma=eff_gamma,
            zone_ranks=zone_ranks,
            start_zone=start_zone,
        )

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
