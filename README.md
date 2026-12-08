# Delivery Planner — ML-Guided Routing & Low-Churn Mid-Day Rerouting

An applied Machine Learning + Operations Research (ML + OR) delivery planning engine built on the **Amazon Last Mile Routing Research Challenge (`almrrc2021`)** dataset.

## Why ML + Operations Research?

Production Transportation Management Systems (TMS) rarely replace combinatorial solvers with pure end-to-end neural networks because delivery operations carry hard constraints (time windows, stop coverage, driver continuity). Conversely, pure shortest-path solvers ignore tacit driver knowledge—zone clustering, parking friction, high-bulk stop sequencing, and practical traversal patterns.

This project pairs both layers in a **two-stage hierarchical ML + OR formulation**:
1. **Stage-1 Macro Zone Sequencer (`ZoneMarkov` + `LightGBM` + Zone TSP):** Parses structured Amazon grid coordinates (`<Region>-<Major>.<Minor><Letter>`), extracts 10 zone-pair features (centroid distance, min inter-zone travel time, parsed coordinate deltas, and Markov log-priors from `High`-score routes), and solves an open-path OR-Tools Zone TSP (`val_zone_auc = 0.9578`).
2. **Stage-2 Constrained Stop Solver (`Google OR-Tools`):** Combines 12-feature stop-level LightGBM edge scoring ($\alpha$) with a soft zone-order progression penalty ($\gamma$) inside OR-Tools VRPTW with soft time-window upper bounds. Setting $\alpha = 0, \gamma = 0$ recovers the exact travel-time baseline.
3. **Low-Churn Mid-Day Rerouter:** Propagates stop-level P50/P90 ETAs, simulates three mid-day disruptions (`dwell_delay`, `zone_slowdown`, `rush_stop`), freezes the completed prefix, and re-optimizes the remaining suffix with a churn penalty $\beta$ against breaking original planned edges.

## Architecture

```text
src/planner/
├── data.py       # Atomic HTTPS download from AWS Open Data S3, stream filter, 70/15/15 chronological split
├── features.py   # Laplace-smoothed ZoneMarkov priors, 10 zone-pair & 12 stop-pair features
├── model.py      # Two-stage LightGBM (Stage-1 zone TSP + Stage-2 stop scorer), alpha/gamma validation tuning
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

Full report in [`artifacts/benchmark.md`](artifacts/benchmark.md) and interactive map in [`artifacts/route_demo.html`](artifacts/route_demo.html) (**[Live Demo](https://chris-markiewicz.github.io/ML-Delivery-Planning/)**).

| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Raw OR-Tools | 0.0205 | 157.3 | 99.8% | 255.9 |
| Zone-Markov OR-Tools | 0.0170 (-17.1%) | 158.6 | 99.1% | 253.3 |
| Hierarchical ML-Guided OR-Tools (`zone_auc=0.9578`) | **0.0130** (-36.6%) | 173.3 | 98.8% | 214.9 |

| Mid-Day Disruption | Keep Plan Late (min) | Naive Reroute Churn | Low-Churn ML Reroute Late (min) | Low-Churn Edge Churn | Reroute Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dwell_delay` (+30 min) | 16.1 | 33.8% | **0.2** | **3.3%** (10.2x less) | 253.2 |
| `zone_slowdown` (1.6x zone) | 6.4 | 33.5% | **0.0** | **2.9%** (11.6x less) | 253.3 |
| `rush_stop` (+1 urgent stop) | 196.5 | 35.0% | **0.0** | **5.5%** (6.4x less) | 253.3 |

**Key modeling takeaway:** Flat stop-level ML (`0.0205`) plateaued because drivers sequence macro zone clusters first in serpentine grid order, then stops inside each zone. Splitting into a Stage-1 Zone-ML TSP (`val_zone_auc = 0.9578`) plus Stage-2 soft zone progression (`gamma = 600.0`) cut ALMRRC disparity to **0.0130** (-36.6% vs. Raw OR-Tools, -23.5% vs. Zone-Markov).

## Outputs

- **`artifacts/benchmark.md`**: Held-out chronological test comparison across *Raw OR-Tools*, *Zone-Markov OR-Tools*, and *ML-Guided OR-Tools*, plus mid-day disruption recovery across *Keep Plan*, *Naive Reroute (`beta=0`)*, and *Low-Churn ML Reroute (`beta=0.35`)*.
- **`artifacts/route_demo.html`** / **`docs/index.html`**: Standalone interactive Folium map ([live on GitHub Pages](https://chris-markiewicz.github.io/ML-Delivery-Planning/)) with toggleable layers for *Actual Driver*, *Raw OR-Tools*, *ML-Guided*, and *Disrupted Low-Churn Reroute*, complete with per-stop P50/P90 ETA and late-risk popups.

## Adopting This for Store Deliveries (e.g. Tovvar / TMS)

Because `almrrc2021` omits raw GPS arrival timestamps, v1 propagates P50/P90 ETAs analytically from travel-time matrices and planned service durations. To upgrade from simulated ETAs to production predictive ETAs on a private fleet, log four fields per delivery stop:
1. Actual arrival and departure timestamps (separating transit delay from dock/store dwell time).
2. Scheduled appointment window and store dock/liftgate attributes.
3. Order weight/pallet count (analogous to stop package volume).
4. Mid-day dispatch exception codes (weather, traffic, customer hold, rush add-on).

With those logs, `compute_etas` swaps directly to a LightGBM quantile regressor (`alpha=0.5`, `alpha=0.9`) without touching the solver or low-churn rerouting interface.
