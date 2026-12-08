"""CLI entrypoint for downloading data, training, benchmarking, and generating route demos."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from planner.data import download_dataset, load_routes, split_routes_chronologically
from planner.fleet import pair_nearby_routes, rebalance_two_trucks
from planner.metrics import almrrc_score, evaluate_eta_kpis, route_travel_time
from planner.model import EdgePreferenceModel
from planner.report import (
    render_fleet_map,
    render_route_map,
    write_benchmark_markdown,
    write_fleet_benchmark_markdown,
)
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


_WORKER_MODEL: EdgePreferenceModel | None = None


def _init_eval_worker(model_path: str) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = EdgePreferenceModel.load(Path(model_path))


def _evaluate_route_with_model(r, model: EdgePreferenceModel, solver_ms: int) -> dict:
    ids = list(r.stops.keys())
    ml_stop_ms = max(10, solver_ms - 40) if solver_ms >= 100 else solver_ms

    modes_out: dict[str, dict] = {}
    ml_seq: list[str] = []
    for mode, cost, limit_ms in (
        ("raw", None, solver_ms),
        ("zone", model.build_cost_matrix(r, ids, zone_only=True), solver_ms),
        ("ml", model.build_cost_matrix(r, ids, zone_only=False), ml_stop_ms),
    ):
        res = solve_route(r, cost_matrix=cost, stop_ids=ids, time_limit_ms=limit_ms)
        if mode == "ml":
            ml_seq = res.sequence
        modes_out[mode] = {
            "almrrc": almrrc_score(r.actual_sequence, res.sequence, r.travel_times),
            "travel_min": route_travel_time(res.sequence, r.travel_times) / 60.0,
            "on_time_pct": evaluate_eta_kpis(compute_etas(r, res.sequence))["on_time_rate"] * 100.0,
            "runtime_ms": res.runtime_ms,
        }

    disruptions: dict[str, dict] = {}
    for scenario in SCENARIOS:
        cmp = benchmark_disruption(r, ml_seq, model, scenario=scenario, beta=0.35, time_limit_ms=solver_ms)
        disruptions[scenario] = {
            key: {
                "late_stops": cmp[key]["kpis"]["late_stops"],
                "late_min": cmp[key]["kpis"]["total_late_sec"] / 60.0,
                "churn_pct": cmp[key]["churn_rate"] * 100.0,
                "ms": cmp[key]["runtime_ms"],
            }
            for key in ("keep_plan", "naive_reroute", "low_churn_reroute")
        }

    return {"station": r.station_code, "modes": modes_out, "disruptions": disruptions}


def _eval_single_route(args: tuple) -> dict:
    route, solver_ms = args
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model not initialized")
    return _evaluate_route_with_model(route, _WORKER_MODEL, solver_ms)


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

    if args.workers > 1 and len(eval_set) > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_eval_worker,
            initargs=(str(args.model),),
        ) as pool:
            per_route = list(pool.map(_eval_single_route, [(r, args.solver_ms) for r in eval_set]))
    else:
        per_route = [_evaluate_route_with_model(r, model, args.solver_ms) for r in eval_set]

    label_map = (
        ("raw", "Raw OR-Tools"),
        ("zone", "Zone-Markov OR-Tools"),
        ("ml", "ML-Guided OR-Tools"),
    )
    routing_rows = []
    for mode, label in label_map:
        runtimes = [item["modes"][mode]["runtime_ms"] for item in per_route]
        routing_rows.append(
            {
                "method": label,
                "almrrc_score": float(np.mean([item["modes"][mode]["almrrc"] for item in per_route])),
                "travel_min": float(np.mean([item["modes"][mode]["travel_min"] for item in per_route])),
                "on_time_pct": float(np.mean([item["modes"][mode]["on_time_pct"] for item in per_route])),
                "median_ms": float(np.median(runtimes)),
                "p95_ms": float(np.percentile(runtimes, 95)),
            }
        )

    by_station: dict[str, list[dict]] = defaultdict(list)
    for item in per_route:
        by_station[item["station"]].append(item)
    station_rows: list[dict] | None = None
    if len(by_station) > 1:
        station_rows = []
        for st in sorted(by_station):
            items = by_station[st]
            raw_a = float(np.mean([it["modes"]["raw"]["almrrc"] for it in items]))
            zone_a = float(np.mean([it["modes"]["zone"]["almrrc"] for it in items]))
            ml_a = float(np.mean([it["modes"]["ml"]["almrrc"] for it in items]))
            gain = ((ml_a - raw_a) / raw_a * 100.0) if raw_a > 0.0 else 0.0
            station_rows.append(
                {
                    "station": st,
                    "n_routes": len(items),
                    "raw_almrrc": raw_a,
                    "zone_almrrc": zone_a,
                    "ml_almrrc": ml_a,
                    "gain_vs_raw_pct": gain,
                    "ml_travel_min": float(np.mean([it["modes"]["ml"]["travel_min"] for it in items])),
                }
            )

    disruption_rows: list[dict] = []
    strategy_labels = {
        "keep_plan": "Keep Original Plan",
        "naive_reroute": "Naive Reroute (beta=0.00)",
        "low_churn_reroute": "Low-Churn ML Reroute (beta=0.35)",
    }
    for scenario in SCENARIOS:
        for key, label in strategy_labels.items():
            disruption_rows.append(
                {
                    "scenario": scenario,
                    "strategy": label,
                    "late_stops": float(np.mean([it["disruptions"][scenario][key]["late_stops"] for it in per_route])),
                    "late_min": float(np.mean([it["disruptions"][scenario][key]["late_min"] for it in per_route])),
                    "churn_pct": float(np.mean([it["disruptions"][scenario][key]["churn_pct"] for it in per_route])),
                    "median_ms": float(np.median([it["disruptions"][scenario][key]["ms"] for it in per_route])),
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
        station_rows=station_rows,
        gamma_pareto=getattr(model, "gamma_pareto", None),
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


def _cmd_fleet(args: argparse.Namespace) -> int:
    model_path = Path(args.model) if args.model else None
    model = EdgePreferenceModel.load(model_path) if (model_path is not None and model_path.exists()) else None
    station, full = _resolve_scope(args, model)
    routes, _ = load_routes(Path(args.data_dir), station=station, full=full)
    if not routes:
        raise RuntimeError(f"No valid routes loaded for fleet (station={station!r}, full={full})")
    _, _, test = split_routes_chronologically(routes)
    candidates = test if test else routes
    pairs = pair_nearby_routes(candidates)
    if not pairs and test:
        pairs = pair_nearby_routes(routes)
    if not pairs:
        raise RuntimeError("No same-day route pairs found within centroid threshold")

    results = []
    highlights = []
    for ra, rb, dist_m in pairs:
        if model is not None:
            ids_a, ids_b = list(ra.stops.keys()), list(rb.stops.keys())
            stop_ms = max(10, min(250, args.solver_ms) - 40) if args.solver_ms >= 100 else args.solver_ms
            seq_a = solve_route(ra, cost_matrix=model.build_cost_matrix(ra, ids_a), stop_ids=ids_a, time_limit_ms=stop_ms).sequence
            seq_b = solve_route(rb, cost_matrix=model.build_cost_matrix(rb, ids_b), stop_ids=ids_b, time_limit_ms=stop_ms).sequence
        else:
            seq_a, seq_b = ra.actual_sequence, rb.actual_sequence

        res = rebalance_two_trucks(
            ra,
            rb,
            seq_a,
            seq_b,
            model=model,
            delay_sec=args.delay_sec,
            capacity_slack=args.capacity_slack,
            time_limit_ms=args.solver_ms,
        )
        res["dist_km"] = dist_m / 1000.0
        results.append(res)
        highlights.append(
            {
                "station": ra.station_code,
                "date": ra.date_str,
                "dist_km": dist_m / 1000.0,
                "handoffs": len(res["fleet_handoff"]["handed_off"]),
                "keep_late_min": res["keep_plan"]["late_sec"] / 60.0,
                "single_late_min": res["single_truck_reroute"]["late_sec"] / 60.0,
                "fleet_late_min": res["fleet_handoff"]["late_sec"] / 60.0,
            }
        )

    highlights.sort(key=lambda h: (h["keep_late_min"] - h["fleet_late_min"], h["handoffs"]), reverse=True)

    rows = []
    for key, label in (
        ("keep_plan", "Keep Original Plans"),
        ("single_truck_reroute", "Single-Truck Reroute (v1)"),
        ("fleet_handoff", "2-Truck Fleet Handoff (v2)"),
    ):
        rows.append(
            {
                "strategy": label,
                "late_stops": float(np.mean([r[key]["late_stops"] for r in results])),
                "late_min": float(np.mean([r[key]["late_sec"] / 60.0 for r in results])),
                "handoffs": float(np.mean([len(r[key]["handed_off"]) for r in results])),
                "travel_min": float(np.mean([r[key]["travel_min"] for r in results])),
                "churn_pct": float(np.mean([r[key]["churn_rate"] * 100.0 for r in results])),
                "median_ms": float(np.median([r[key]["runtime_ms"] for r in results])),
            }
        )

    scope_str = "full" if full else f"station={station or routes[0].station_code}"
    write_fleet_benchmark_markdown(Path(args.out_md), scope_str, len(results), rows, highlights)

    best_pair = max(
        results,
        key=lambda r: (
            r["single_truck_reroute"]["late_sec"] - r["fleet_handoff"]["late_sec"],
            len(r["fleet_handoff"]["handed_off"]),
        ),
    )
    render_fleet_map(Path(args.out_html), best_pair)
    print(f"Fleet benchmark written to {args.out_md}; interactive map written to {args.out_html}")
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
    p_ev.add_argument("--workers", type=int, default=1)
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

    p_fl = sub.add_parser("fleet", help="Benchmark 2-truck fleet VRPTW stop handoff on nearby same-day routes")
    p_fl.add_argument("--data-dir", default="data/raw")
    p_fl.add_argument("--station", default=None)
    p_fl.add_argument("--full", action="store_true")
    p_fl.add_argument("--model", default="artifacts/model.pkl")
    p_fl.add_argument("--delay-sec", type=float, default=3600.0)
    p_fl.add_argument("--capacity-slack", type=float, default=0.25)
    p_fl.add_argument("--solver-ms", type=int, default=400)
    p_fl.add_argument("--out-md", default="artifacts/fleet_benchmark.md")
    p_fl.add_argument("--out-html", default="artifacts/fleet_demo.html")
    p_fl.set_defaults(func=_cmd_fleet)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
