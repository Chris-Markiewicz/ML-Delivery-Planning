"""CLI entrypoint for downloading data, training, benchmarking, and generating route demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from planner.data import download_dataset, load_routes, split_routes_chronologically
from planner.metrics import almrrc_score, evaluate_eta_kpis, route_travel_time
from planner.model import EdgePreferenceModel
from planner.report import render_route_map, write_benchmark_markdown
from planner.rerouter import SCENARIOS, benchmark_disruption, compute_etas
from planner.solver import solve_route


def _resolve_scope(args: argparse.Namespace, model: EdgePreferenceModel | None = None) -> tuple[str | None, bool]:
    station = getattr(args, "station", None)
    full = bool(getattr(args, "full", False))
    if station is None and not full and model is not None:
        station = model.metadata.get("station")
        full = bool(model.metadata.get("full", False))
    return station, full


def _cmd_download(args: argparse.Namespace) -> int:
    paths = download_dataset(Path(args.data_dir), force=args.force)
    print(f"Downloaded {len(paths)} files to {args.data_dir}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    routes, skipped = load_routes(Path(args.data_dir), station=args.station, full=args.full)
    if not routes:
        raise RuntimeError("No valid routes loaded for training")
    train, val, test = split_routes_chronologically(routes)
    effective_station = None if args.full else (args.station or routes[0].station_code)

    model = EdgePreferenceModel()
    summary = model.fit(train, val, solver_time_limit_ms=args.solver_ms)
    model.save(
        Path(args.out),
        metadata={
            "station": effective_station,
            "full": bool(args.full),
            "skipped": skipped,
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
        },
    )
    print(
        f"Trained on {len(train)} routes (val={len(val)}, test={len(test)}). "
        f"val_auc={summary['val_auc']:.4f}, best_alpha={summary['best_alpha']:.2f}. Saved to {args.out}"
    )
    return 0


def _eval_method(routes, model: EdgePreferenceModel, mode: str, solver_ms: int) -> tuple[dict, dict[str, list[str]]]:
    scores, travels, on_times, runtimes = [], [], [], []
    seqs: dict[str, list[str]] = {}
    for r in routes:
        ids = list(r.stops.keys())
        if mode == "raw":
            cost = None
        elif mode == "zone":
            cost = model.build_cost_matrix(r, ids, zone_only=True)
            stop_ms = solver_ms
        else:
            cost = model.build_cost_matrix(r, ids, zone_only=False)
            stop_ms = max(10, solver_ms - 40) if solver_ms >= 100 else solver_ms
        if mode == "raw":
            stop_ms = solver_ms
        res = solve_route(r, cost_matrix=cost, stop_ids=ids, time_limit_ms=stop_ms)
        seqs[r.route_id] = res.sequence
        scores.append(almrrc_score(r.actual_sequence, res.sequence, r.travel_times))
        travels.append(route_travel_time(res.sequence, r.travel_times) / 60.0)
        on_times.append(evaluate_eta_kpis(compute_etas(r, res.sequence))["on_time_rate"] * 100.0)
        runtimes.append(res.runtime_ms)

    label_map = {
        "raw": "Raw OR-Tools",
        "zone": "Zone-Markov OR-Tools",
        "ml": "ML-Guided OR-Tools",
    }
    row = {
        "method": label_map[mode],
        "almrrc_score": float(np.mean(scores)),
        "travel_min": float(np.mean(travels)),
        "on_time_pct": float(np.mean(on_times)),
        "median_ms": float(np.median(runtimes)),
        "p95_ms": float(np.percentile(runtimes, 95)),
    }
    return row, seqs


def _cmd_evaluate(args: argparse.Namespace) -> int:
    model = EdgePreferenceModel.load(Path(args.model))
    station, full = _resolve_scope(args, model)
    routes, skipped = load_routes(Path(args.data_dir), station=station, full=full)
    if not routes:
        raise RuntimeError(f"No valid routes loaded for evaluate (station={station!r}, full={full})")
    train, val, test = split_routes_chronologically(routes)
    if not test:
        print("WARNING: test split empty (< 3 routes in station); falling back to all loaded routes", file=sys.stderr)
    eval_set = test if test else routes

    raw_row, _ = _eval_method(eval_set, model, "raw", args.solver_ms)
    zone_row, _ = _eval_method(eval_set, model, "zone", args.solver_ms)
    ml_row, ml_plans = _eval_method(eval_set, model, "ml", args.solver_ms)
    routing_rows = [raw_row, zone_row, ml_row]

    disruption_rows: list[dict] = []
    strategy_labels = {
        "keep_plan": "Keep Original Plan",
        "naive_reroute": "Naive Reroute (beta=0.00)",
        "low_churn_reroute": "Low-Churn ML Reroute (beta=0.35)",
    }
    for scenario in SCENARIOS:
        agg = {k: {"late_stops": [], "late_min": [], "churn_pct": [], "ms": []} for k in strategy_labels}
        for r in eval_set:
            cmp = benchmark_disruption(
                r, ml_plans[r.route_id], model, scenario=scenario, beta=0.35, time_limit_ms=args.solver_ms
            )
            for key in strategy_labels:
                agg[key]["late_stops"].append(cmp[key]["kpis"]["late_stops"])
                agg[key]["late_min"].append(cmp[key]["kpis"]["total_late_sec"] / 60.0)
                agg[key]["churn_pct"].append(cmp[key]["churn_rate"] * 100.0)
                agg[key]["ms"].append(cmp[key]["runtime_ms"])
        for key, label in strategy_labels.items():
            disruption_rows.append(
                {
                    "scenario": scenario,
                    "strategy": label,
                    "late_stops": float(np.mean(agg[key]["late_stops"])),
                    "late_min": float(np.mean(agg[key]["late_min"])),
                    "churn_pct": float(np.mean(agg[key]["churn_pct"])),
                    "median_ms": float(np.median(agg[key]["ms"])),
                }
            )

    split_info = {
        "scope": "full" if full else f"station={station or routes[0].station_code}",
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "skipped": skipped,
    }
    out = write_benchmark_markdown(
        Path(args.out),
        split_info=split_info,
        routing_rows=routing_rows,
        disruption_rows=disruption_rows,
        model_summary=model.train_summary,
        top_features=model.feature_importances(),
    )
    print(f"Benchmark written to {out}")
    return 0


def _pick_demo_route(routes, route_id: str | None):
    if route_id is not None:
        for r in routes:
            if r.route_id == route_id:
                return r
        raise ValueError(f"Route {route_id!r} not found in loaded routes")
    # Default to the route with the most windowed stops (tie-break by route_id).
    return max(
        routes,
        key=lambda r: (sum(1 for s in r.stops.values() if s.window_end_sec is not None), r.route_id),
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    model = EdgePreferenceModel.load(Path(args.model))
    station, full = _resolve_scope(args, model)
    routes, _ = load_routes(Path(args.data_dir), station=station, full=full)
    if not routes:
        raise RuntimeError(f"No valid routes loaded for demo (station={station!r}, full={full})")
    _, _, test = split_routes_chronologically(routes)
    candidates = test if test else routes
    route = _pick_demo_route(candidates, args.route_id)

    ids = list(route.stops.keys())
    raw_res = solve_route(route, stop_ids=ids, time_limit_ms=args.solver_ms)
    ml_cost = model.build_cost_matrix(route, ids, zone_only=False)
    ml_res = solve_route(route, cost_matrix=ml_cost, stop_ids=ids, time_limit_ms=args.solver_ms)

    cmp = benchmark_disruption(
        route, ml_res.sequence, model, scenario=args.scenario, beta=0.35, time_limit_ms=args.solver_ms
    )
    low = cmp["low_churn_reroute"]
    disrupted = low["disrupted_route"]

    layers = {
        "Actual Driver": (route.actual_sequence, compute_etas(route, route.actual_sequence)),
        "Raw OR-Tools": (raw_res.sequence, compute_etas(route, raw_res.sequence)),
        "ML-Guided": (ml_res.sequence, compute_etas(route, ml_res.sequence)),
        "Disrupted Low-Churn Reroute": (low["sequence"], low["etas"]),
    }
    summary_kpis = {
        "Scenario": args.scenario,
        "ALMRRC (Raw -> ML)": f"{almrrc_score(route.actual_sequence, raw_res.sequence, route.travel_times):.4f} -> "
        f"{almrrc_score(route.actual_sequence, ml_res.sequence, route.travel_times):.4f}",
        "Late Stops (Keep -> Reroute)": f"{int(cmp['keep_plan']['kpis']['late_stops'])} -> {int(low['kpis']['late_stops'])}",
        "Edge Churn (Naive -> Low-Churn)": f"{cmp['naive_reroute']['churn_rate'] * 100:.1f}% -> {low['churn_rate'] * 100:.1f}%",
        "Reroute Latency": f"{low['runtime_ms']:.1f} ms",
    }
    out = render_route_map(Path(args.out), route, layers, summary_kpis, disrupted_route=disrupted)
    print(f"Interactive route map written to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="delivery-planner", description="ML + OR delivery route planner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download almrrc2021 training JSONs via HTTPS")
    p_dl.add_argument("--data-dir", default="data/raw")
    p_dl.add_argument("--force", action="store_true")
    p_dl.set_defaults(func=_cmd_download)

    p_tr = sub.add_parser("train", help="Train ZoneMarkov + LightGBM edge scorer and tune alpha")
    p_tr.add_argument("--data-dir", default="data/raw")
    p_tr.add_argument("--station", default=None)
    p_tr.add_argument("--full", action="store_true")
    p_tr.add_argument("--solver-ms", type=int, default=250)
    p_tr.add_argument("--out", default="artifacts/model.pkl")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("evaluate", help="Benchmark routing and mid-day rerouting on held-out test split")
    p_ev.add_argument("--data-dir", default="data/raw")
    p_ev.add_argument("--station", default=None)
    p_ev.add_argument("--full", action="store_true")
    p_ev.add_argument("--model", default="artifacts/model.pkl")
    p_ev.add_argument("--solver-ms", type=int, default=250)
    p_ev.add_argument("--out", default="artifacts/benchmark.md")
    p_ev.set_defaults(func=_cmd_evaluate)

    p_dm = sub.add_parser("demo", help="Generate standalone interactive Folium route-diff HTML map")
    p_dm.add_argument("--data-dir", default="data/raw")
    p_dm.add_argument("--station", default=None)
    p_dm.add_argument("--full", action="store_true")
    p_dm.add_argument("--model", default="artifacts/model.pkl")
    p_dm.add_argument("--route-id", default=None)
    p_dm.add_argument("--scenario", choices=SCENARIOS, default="dwell_delay")
    p_dm.add_argument("--solver-ms", type=int, default=250)
    p_dm.add_argument("--out", default="artifacts/route_demo.html")
    p_dm.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
