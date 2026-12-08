# Delivery Planner — ML-Guided Routing & Low-Churn Mid-Day Rerouting

An applied Machine Learning + Operations Research (ML + OR) delivery planning engine built on the **Amazon Last Mile Routing Research Challenge (`almrrc2021`)** dataset.

## Why ML + Operations Research?

Production Transportation Management Systems (TMS) rarely replace combinatorial solvers with pure end-to-end neural networks because delivery operations carry hard constraints (time windows, stop coverage, driver continuity). Conversely, pure shortest-path solvers ignore tacit driver knowledge—zone clustering, parking friction, high-bulk stop sequencing, and practical traversal patterns.

This project pairs both layers:
1. **ML Preference Layer (`ZoneMarkov` + `LightGBM`):** Learns driver zone transitions from historical `High`-score routes plus 12 stop-pair features (travel time, haversine distance, neighbor rank, zone/superzone match, Markov log-priors, package count/volume, service duration, and time-window slack).
2. **Constrained Solver (`Google OR-Tools`):** Converts learned transition probabilities into adjusted edge costs $\text{cost}(u, v) = \text{round}\!\left(t(u, v) \cdot (1 + \alpha (1 - \hat{p}(u, v)))\right)$ with soft time-window upper bounds. Setting $\alpha = 0$ recovers the exact travel-time baseline.
3. **Low-Churn Mid-Day Rerouter:** Propagates stop-level P50/P90 ETAs, simulates three mid-day disruptions (`dwell_delay`, `zone_slowdown`, `rush_stop`), freezes the completed prefix, and re-optimizes the remaining suffix with a churn penalty $\beta$ against breaking original planned edges.

## Architecture

```text
src/planner/
├── data.py       # Atomic HTTPS download from AWS Open Data S3, validation, 70/15/15 chronological split
├── features.py   # Laplace-smoothed ZoneMarkov priors + 12-feature edge extractor (top-15 hard negatives)
├── model.py      # LightGBM edge scorer, zone-only ablation, validation alpha tuning
├── solver.py     # Single-vehicle open-path OR-Tools VRPTW (dummy sink, soft time windows)
├── rerouter.py   # Analytical P50/P90 ETA propagation, 3 disruption shocks, low-churn suffix rerouter
├── metrics.py    # Official ALMRRC disparity score (SD * ERP_norm / ERP_e), churn, ETA KPIs
├── report.py     # GitHub Markdown benchmark generator + standalone Folium HTML route-diff map
└── cli.py        # CLI: download | train | evaluate | demo
```

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"

# Run offline unit & integration tests (zero network needed)
.venv\Scripts\pytest -v

# Download almrrc2021 (~2.5 GB), train on default station (~300 routes), benchmark, and render map
.venv\Scripts\python -m planner.cli download
.venv\Scripts\python -m planner.cli train
.venv\Scripts\python -m planner.cli evaluate
.venv\Scripts\python -m planner.cli demo --scenario dwell_delay
```

Pass `--full` to `train` to fit across all 6,112 training routes (all 5 U.S. metro areas).

## Benchmark Snapshot (`almrrc2021`, Station `DBO2`, Chronological 207 / 44 / 45 Split)

Full report in [`artifacts/benchmark.md`](artifacts/benchmark.md) and interactive map in [`artifacts/route_demo.html`](artifacts/route_demo.html).

| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Raw OR-Tools | 0.0205 | 157.1 | 99.8% | 255.9 |
| Zone-Markov OR-Tools | **0.0171** (-16.6%) | 158.1 | 99.5% | 253.3 |
| ML-Guided OR-Tools (`val_auc=0.9305`, `top1=36.2%`) | 0.0205 | 158.2 | **99.9%** | 254.7 |

| Mid-Day Disruption | Keep Plan Late (min) | Naive Reroute Churn | Low-Churn ML Reroute Late (min) | Low-Churn Edge Churn | Reroute Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dwell_delay` (+30 min) | 7.2 | 27.5% | **0.0** | **1.9%** (14.5x less) | 253.2 |
| `zone_slowdown` (1.6x zone) | 0.5 | 25.5% | **0.0** | **0.8%** (31.9x less) | 253.3 |
| `rush_stop` (+1 urgent stop) | 178.5 | 28.3% | **0.0** | **8.1%** (3.5x less) | 253.7 |

**Key modeling takeaway:** On single-station data, the structured `Zone-Markov` transition prior drives the biggest ALMRRC sequence gain (-16.6% vs. raw shortest-path TSP for only +1.0 min of travel) because Amazon drivers sequence macro zone clusters first. Sampling random far negatives alongside top-15 hard negatives was critical for LightGBM: top-15-only negatives created a rank >= 16 selection bias (`val_top1_acc` 0.7% -> 36.2% after fixing).

## Outputs

- **`artifacts/benchmark.md`**: Held-out chronological test comparison across *Raw OR-Tools*, *Zone-Markov OR-Tools*, and *ML-Guided OR-Tools*, plus mid-day disruption recovery across *Keep Plan*, *Naive Reroute (`beta=0`)*, and *Low-Churn ML Reroute (`beta=0.35`)*.
- **`artifacts/route_demo.html`**: Standalone interactive Folium map (open in any browser or host on GitHub Pages) with toggleable layers for *Actual Driver*, *Raw OR-Tools*, *ML-Guided*, and *Disrupted Low-Churn Reroute*, complete with per-stop P50/P90 ETA and late-risk popups.

## Adopting This for Store Deliveries (e.g. Tovvar / TMS)

Because `almrrc2021` omits raw GPS arrival timestamps, v1 propagates P50/P90 ETAs analytically from travel-time matrices and planned service durations. To upgrade from simulated ETAs to production predictive ETAs on a private fleet, log four fields per delivery stop:
1. Actual arrival and departure timestamps (separating transit delay from dock/store dwell time).
2. Scheduled appointment window and store dock/liftgate attributes.
3. Order weight/pallet count (analogous to stop package volume).
4. Mid-day dispatch exception codes (weather, traffic, customer hold, rush add-on).

With those logs, `compute_etas` swaps directly to a LightGBM quantile regressor (`alpha=0.5`, `alpha=0.9`) without touching the solver or low-churn rerouting interface.
