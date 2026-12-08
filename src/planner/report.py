"""Markdown benchmark tables and standalone interactive Folium HTML route maps."""

from __future__ import annotations

import html
from pathlib import Path

import folium

from planner.data import Route

LAYER_STYLES: dict[str, dict] = {
    "Actual Driver": {"color": "#4b5563", "weight": 3, "dash_array": None, "show": True},
    "Raw OR-Tools": {"color": "#2563eb", "weight": 3, "dash_array": None, "show": False},
    "ML-Guided": {"color": "#16a34a", "weight": 4, "dash_array": None, "show": True},
    "Disrupted Low-Churn Reroute": {"color": "#dc2626", "weight": 4, "dash_array": "8, 6", "show": True},
}


def write_benchmark_markdown(
    out_path: Path,
    split_info: dict,
    routing_rows: list[dict],
    disruption_rows: list[dict],
    model_summary: dict,
    top_features: list[tuple[str, float]],
    station_rows: list[dict] | None = None,
    gamma_pareto: list[dict] | None = None,
) -> Path:
    """Write benchmark results and model diagnostics to a GitHub-flavored Markdown report."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Delivery Planner Benchmark Report",
        "",
        "## Dataset Split",
        f"- **Scope:** `{split_info.get('scope', 'default')}`",
        f"- **Routes (train / val / test):** {split_info['n_train']} / {split_info['n_val']} / {split_info['n_test']} (skipped malformed: {split_info['skipped']})",
        f"- **Validation LightGBM ROC-AUC:** {model_summary.get('val_auc', 0.0):.4f}",
        f"- **Validation Zone-ML ROC-AUC:** {model_summary.get('val_zone_auc', 0.0):.4f}",
        f"- **Validation Top-1 Next-Stop Accuracy:** {model_summary.get('val_top1_acc', 0.0) * 100:.1f}%",
        f"- **Tuned Alpha (ML / Zone-Only):** {model_summary.get('best_alpha', 0.0):.2f} / {model_summary.get('best_zone_alpha', 0.0):.2f}",
        f"- **Tuned Gamma (Zone Progression):** {model_summary.get('best_gamma', 0.0):.1f}",
        "",
        "## Route Sequencing Benchmark (Held-Out Test Split)",
        "",
        "| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) | P95 Solve (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in routing_rows:
        lines.append(
            f"| {row['method']} | {row['almrrc_score']:.4f} | {row['travel_min']:.1f} | "
            f"{row['on_time_pct']:.1f}% | {row['median_ms']:.1f} | {row['p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Top 5 LightGBM Feature Importances",
            "",
            "| Feature | Share |",
            "| :--- | ---: |",
        ]
    )
    for feat, share in top_features[:5]:
        lines.append(f"| `{feat}` | {share * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## Mid-Day Disruption & Low-Churn Rerouting Benchmark",
            "",
            "| Scenario | Strategy | Late Stops / Route | Total Late (min) | Edge Churn % | Reroute Median (ms) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in disruption_rows:
        lines.append(
            f"| `{row['scenario']}` | {row['strategy']} | {row['late_stops']:.2f} | "
            f"{row['late_min']:.1f} | {row['churn_pct']:.1f}% | {row['median_ms']:.1f} |"
        )

    if station_rows:
        lines.extend(
            [
                "",
                "## Per-Station Generalization (Held-Out Test Split)",
                "",
                "| Station | Test Routes | Raw ALMRRC | Zone-Markov ALMRRC | ML-Guided ALMRRC | Gain vs Raw | ML Travel (min) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in station_rows:
            lines.append(
                f"| `{row['station']}` | {row['n_routes']} | {row['raw_almrrc']:.4f} | "
                f"{row['zone_almrrc']:.4f} | {row['ml_almrrc']:.4f} | "
                f"{row['gain_vs_raw_pct']:+.1f}% | {row['ml_travel_min']:.1f} |"
            )

    if gamma_pareto:
        lines.extend(
            [
                "",
                "## Gamma Pareto Tradeoff (Validation Split)",
                "",
                "| Gamma (Zone Penalty) | Mean ALMRRC Score | Mean Travel (min) |",
                "| ---: | ---: | ---: |",
            ]
        )
        for row in gamma_pareto:
            lines.append(
                f"| {row['gamma']:.0f} | {row['almrrc_score']:.4f} | {row['travel_min']:.1f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _status_badge(eta_row: dict) -> tuple[str, str]:
    if eta_row["window_end_sec"] is None:
        return "NO-WINDOW", "#6b7280"
    if eta_row["late_p50"]:
        return "LATE", "#dc2626"
    if eta_row["at_risk_p90"]:
        return "AT-RISK", "#d97706"
    return "ON-TIME", "#16a34a"


def render_route_map(
    out_path: Path,
    route: Route,
    layers: dict[str, tuple[list[str], list[dict]]],
    summary_kpis: dict,
    disrupted_route: Route | None = None,
) -> Path:
    """Render a standalone Folium HTML route-diff map with toggleable layers and KPI legend."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stop_lookup = disrupted_route.stops if disrupted_route is not None else route.stops
    lats = [s.lat for s in stop_lookup.values()]
    lngs = [s.lng for s in stop_lookup.values()]
    center = [sum(lats) / len(lats), sum(lngs) / len(lngs)]

    fmap = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")

    for layer_name, (seq, etas) in layers.items():
        style = LAYER_STYLES.get(layer_name, {"color": "#111827", "weight": 3, "dash_array": None, "show": True})
        group = folium.FeatureGroup(name=layer_name, show=style["show"])
        coords = [(stop_lookup[sid].lat, stop_lookup[sid].lng) for sid in seq if sid in stop_lookup]
        if len(coords) >= 2:
            folium.PolyLine(
                locations=coords,
                color=style["color"],
                weight=style["weight"],
                opacity=0.85,
                dash_array=style["dash_array"],
                tooltip=html.escape(layer_name),
            ).add_to(group)

        eta_by_id = {row["stop_id"]: row for row in etas}
        for order_idx, sid in enumerate(seq):
            if sid not in stop_lookup:
                continue
            st = stop_lookup[sid]
            erow = eta_by_id.get(
                sid,
                {"eta_p50": 0.0, "eta_p90": 0.0, "window_end_sec": None, "late_p50": False, "at_risk_p90": False},
            )
            badge, badge_color = _status_badge(erow)
            win_txt = f"{erow['window_end_sec'] / 60.0:.1f} min" if erow["window_end_sec"] is not None else "None"
            popup_html = (
                f"<b>#{order_idx} {html.escape(sid)}</b> ({html.escape(st.stop_type)})<br>"
                f"Layer: {html.escape(layer_name)}<br>"
                f"Zone: {html.escape(st.zone_id)}<br>"
                f"ETA P50 / P90: {erow['eta_p50'] / 60.0:.1f} / {erow['eta_p90'] / 60.0:.1f} min<br>"
                f"Window End: {win_txt}<br>"
                f"Status: <span style='color:{badge_color};font-weight:bold'>{badge}</span>"
            )
            radius = 7 if sid == route.depot_id else 5
            folium.CircleMarker(
                location=(st.lat, st.lng),
                radius=radius,
                color=style["color"],
                fill=True,
                fill_color=badge_color if badge != "NO-WINDOW" else style["color"],
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"#{order_idx} {html.escape(sid)} ({badge})",
            ).add_to(group)
        group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)

    kpi_rows = "".join(
        f"<div><b>{html.escape(str(k))}:</b> {html.escape(str(v))}</div>"
        for k, v in summary_kpis.items()
    )
    legend_html = (
        "<div style='position:fixed;bottom:20px;left:20px;z-index:9999;background:white;"
        "padding:10px 14px;border:1px solid #d1d5db;border-radius:6px;font-family:sans-serif;"
        "font-size:12px;box-shadow:0 2px 6px rgba(0,0,0,0.15);'>"
        f"<div style='font-weight:bold;margin-bottom:4px;'>Route {html.escape(route.route_id)}</div>"
        f"{kpi_rows}</div>"
    )
    fmap.get_root().html.add_child(folium.Element(legend_html))
    fmap.save(str(out_path))
    return out_path


def write_fleet_benchmark_markdown(
    out_path: Path,
    scope: str,
    n_pairs: int,
    rows: list[dict],
    pair_highlights: list[dict],
) -> Path:
    """Write 2-truck fleet VRPTW handoff benchmark results to Markdown."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Multi-Truck Fleet Handoff Benchmark (v2)",
        "",
        f"- **Scope:** `{scope}`",
        f"- **Same-Day Route Pairs Evaluated:** {n_pairs}",
        "",
        "## Strategy Comparison (+60 min Delay on Truck A)",
        "",
        "| Strategy | Mean Late Stops / Pair | Mean Late (min) | Stops Handed Off | Mean Travel (min) | Edge Churn % | Median Solve (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['strategy']} | {row['late_stops']:.2f} | {row['late_min']:.1f} | "
            f"{row['handoffs']:.2f} | {row['travel_min']:.1f} | {row['churn_pct']:.1f}% | {row['median_ms']:.1f} |"
        )

    if pair_highlights:
        lines.extend(
            [
                "",
                "## Top Rebalanced Pairs",
                "",
                "| Station | Date | Pair Distance (km) | Handed-Off Stops | Keep Late (min) | Single-Truck Late (min) | 2-Truck Handoff Late (min) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ph in pair_highlights[:8]:
            lines.append(
                f"| `{ph['station']}` | {ph['date']} | {ph['dist_km']:.2f} | {ph['handoffs']} | "
                f"{ph['keep_late_min']:.1f} | {ph['single_late_min']:.1f} | {ph['fleet_late_min']:.1f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_fleet_map(out_path: Path, pair_result: dict) -> Path:
    """Render standalone Folium HTML map showing Truck A/B routes before/after stop handoff."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ra = pair_result["route_a"]
    rb = pair_result["route_b"]
    ra_after = pair_result["route_a_after"]
    rb_after = pair_result["route_b_after"]
    keep = pair_result["keep_plan"]
    single = pair_result["single_truck_reroute"]
    hf = pair_result["fleet_handoff"]

    all_stops = [*ra.stops.values(), *rb.stops.values()]
    center = [
        sum(s.lat for s in all_stops) / len(all_stops),
        sum(s.lng for s in all_stops) / len(all_stops),
    ]
    fmap = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")

    layer_defs = [
        ("Truck A (Original)", keep["seq_a"], ra.stops, "#9ca3af", 2, "6, 6", False),
        ("Truck B (Original)", keep["seq_b"], rb.stops, "#60a5fa", 2, "6, 6", False),
        ("Truck A (After Handoff)", hf["seq_a"], ra_after.stops, "#dc2626", 4, None, True),
        ("Truck B (After Handoff)", hf["seq_b"], rb_after.stops, "#16a34a", 4, None, True),
    ]
    for name, seq, stop_map, color, weight, dash, show in layer_defs:
        grp = folium.FeatureGroup(name=name, show=show)
        coords = [(stop_map[sid].lat, stop_map[sid].lng) for sid in seq if sid in stop_map]
        if len(coords) >= 2:
            folium.PolyLine(
                locations=coords,
                color=color,
                weight=weight,
                opacity=0.85,
                dash_array=dash,
                tooltip=html.escape(name),
            ).add_to(grp)
        for idx, sid in enumerate(seq):
            if sid not in stop_map:
                continue
            st = stop_map[sid]
            folium.CircleMarker(
                location=(st.lat, st.lng),
                radius=4 if idx > 0 else 7,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                tooltip=f"{html.escape(name)} #{idx} {html.escape(sid)}",
            ).add_to(grp)
        grp.add_to(fmap)

    handoff_grp = folium.FeatureGroup(name="Handed-Off Stops", show=True)
    for item in hf["handed_off"]:
        win_txt = f"{item['window_end_sec'] / 60.0:.1f} min" if item["window_end_sec"] is not None else "None"
        status_txt = "LATE" if item["late_after"] else "RESCUED"
        popup_html = (
            f"<b>Handed Off: {html.escape(item['stop_id'])}</b><br>"
            f"Zone: {html.escape(item['zone_id'])}<br>"
            f"Truck A Late ETA: {item['eta_before_min']:.1f} min<br>"
            f"Truck B New ETA: {item['eta_after_min']:.1f} min<br>"
            f"Window End: {win_txt} ({status_txt})"
        )
        folium.CircleMarker(
            location=(item["lat"], item["lng"]),
            radius=8,
            color="#ea580c",
            fill=True,
            fill_color="#f97316",
            fill_opacity=0.95,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"Handoff {html.escape(item['stop_id'])} ({item['eta_before_min']:.0f}->{item['eta_after_min']:.0f}m)",
        ).add_to(handoff_grp)
    handoff_grp.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)

    legend_html = (
        "<div style='position:fixed;bottom:20px;left:20px;z-index:9999;background:white;"
        "padding:10px 14px;border:1px solid #d1d5db;border-radius:6px;font-family:sans-serif;"
        "font-size:12px;box-shadow:0 2px 6px rgba(0,0,0,0.15);'>"
        f"<div style='font-weight:bold;margin-bottom:4px;'>2-Truck Fleet Handoff ({html.escape(ra.station_code)} {html.escape(ra.date_str)})</div>"
        f"<div><b>Keep Plans Late:</b> {keep['late_sec'] / 60.0:.1f} min ({int(keep['late_stops'])} stops)</div>"
        f"<div><b>Single-Truck Reroute Late:</b> {single['late_sec'] / 60.0:.1f} min ({int(single['late_stops'])} stops)</div>"
        f"<div><b>2-Truck Handoff Late:</b> {hf['late_sec'] / 60.0:.1f} min ({int(hf['late_stops'])} stops)</div>"
        f"<div><b>Stops Handed Off (A -> B):</b> {len(hf['handed_off'])}</div>"
        f"<div><b>Solve Time:</b> {hf['runtime_ms']:.1f} ms</div>"
        "</div>"
    )
    fmap.get_root().html.add_child(folium.Element(legend_html))
    fmap.save(str(out_path))
    return out_path
