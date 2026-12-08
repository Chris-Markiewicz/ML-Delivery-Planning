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
├── fleet.py      # v2: 2-truck fleet VRPTW stop handoff with capacity and time-window constraints
├── metrics.py    # Official ALMRRC disparity score (SD * ERP_norm / ERP_e), churn, ETA KPIs
├── report.py     # GitHub Markdown benchmark generator + standalone Folium HTML maps
└── cli.py        # CLI: download | train | evaluate | demo | fleet
```

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"

# Run offline unit & integration tests (zero network needed)
.venv\Scripts\pytest -v

# Download almrrc2021 (~2.5 GB), train across 5 U.S. metros (or default station), benchmark in parallel, and render map
.venv\Scripts\python -m planner.cli download
.venv\Scripts\python -m planner.cli train --station DLA3,DSE4,DCH3,DAU1,DBO2
.venv\Scripts\python -m planner.cli evaluate --workers 8
.venv\Scripts\python -m planner.cli demo --scenario dwell_delay
.venv\Scripts\python -m planner.cli fleet
```

Pass `--full` to `train` to fit across all 6,112 training routes (all 17 stations).

## Benchmark Snapshot (`almrrc2021`, 5 U.S. Metros: `DLA3,DSE4,DCH3,DAU1,DBO2`, 1,037 / 222 / 222 Split)

Full report in [`artifacts/benchmark.md`](artifacts/benchmark.md) and interactive map in [`artifacts/route_demo.html`](artifacts/route_demo.html) (**[Live Demo](https://chris-markiewicz.github.io/ML-Delivery-Planning/)**).

| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Raw OR-Tools | 0.0143 | 169.8 | 99.0% | 261.5 |
| Zone-Markov OR-Tools | 0.0121 (-15.4%) | 168.6 | **99.1%** | 255.9 |
| Hierarchical ML-Guided OR-Tools (`zone_auc=0.9444`) | **0.0093** (-35.0%) | 178.8 | 98.7% | 216.0 |

### Per-City Generalization (Held-Out Test Split, 222 Routes)

| Station | City | Test Routes | Raw ALMRRC | Zone-Markov ALMRRC | ML-Guided ALMRRC | Gain vs Raw |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `DAU1` | Austin | 32 | 0.0168 | 0.0151 | **0.0138** | -17.6% |
| `DBO2` | Boston | 45 | 0.0211 | 0.0172 | **0.0128** | -39.1% |
| `DCH3` | Chicago | 40 | 0.0150 | 0.0119 | **0.0096** | -36.0% |
| `DLA3` | Los Angeles | 38 | 0.0108 | 0.0091 | **0.0071** | -34.0% |
| `DSE4` | Seattle | 67 | 0.0100 | 0.0089 | **0.0058** | -42.0% |

### Mid-Day Disruption & Low-Churn Rerouting

| Mid-Day Disruption | Keep Plan Late (min) | Naive Reroute Churn | Low-Churn ML Reroute Late (min) | Low-Churn Edge Churn | Reroute Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dwell_delay` (+30 min) | 22.0 | 34.0% | **0.9** | **4.7%** (7.2x less) | 254.0 |
| `zone_slowdown` (1.6x zone) | 12.8 | 34.4% | **0.2** | **3.3%** (10.4x less) | 254.2 |
| `rush_stop` (+1 urgent stop) | 209.1 | 37.2% | **0.6** | **9.2%** (4.0x less) | 254.2 |

**Key modeling takeaways:**
- **Hierarchical zone + stop routing wins in every city:** Flat stop-level ML plateaued because drivers sequence macro zone clusters in serpentine grid order before ordering stops within each zone. Stage-1 Zone-ML TSP (`val_zone_auc = 0.9444`) + Stage-2 progression penalty (`gamma = 600.0`) cuts ALMRRC disparity to **0.0093** (-35.0% vs. Raw OR-Tools, -23.1% vs. Zone-Markov) across all 5 metros for +9.0 min travel.
- **Gamma Pareto tradeoff (validation):** Raising `gamma` from `0 -> 50 -> 300 -> 600` moves validation ALMRRC from `0.0122 -> 0.0095 -> 0.0087 -> 0.0078` while travel moves from `171.0 -> 180.9 -> 180.9 -> 178.7 min`.

### v2: Multi-Truck Fleet Rebalancing (`fleet.py`)

Pairs nearby same-day routes from the same station, injects a `+60 min` delay on Truck A, and solves a capacity- and time-window-constrained 2-vehicle OR-Tools VRPTW (`artifacts/fleet_benchmark.md`, **[Live Fleet Handoff Map](https://chris-markiewicz.github.io/ML-Delivery-Planning/fleet.html)**) across **80 same-day route pairs**:

| Strategy | Mean Late Stops / Pair | Mean Late (min) | Stops Handed Off | Edge Churn % | Median Solve (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Keep Original Plans | 1.25 | 49.4 | 0.00 | 0.0% | 0.0 |
| Single-Truck Reroute (v1) | 0.30 | 10.7 | 0.00 | 3.0% | 253.4 |
| **2-Truck Fleet Handoff (v2)** | **0.06** | **0.7** (-93.5% vs v1) | 0.12 | **1.9%** | 427.4 |

## Outputs

- **`artifacts/benchmark.md`**: Held-out chronological test comparison across *Raw OR-Tools*, *Zone-Markov OR-Tools*, and *ML-Guided OR-Tools*, plus mid-day disruption recovery across *Keep Plan*, *Naive Reroute (`beta=0`)*, and *Low-Churn ML Reroute (`beta=0.35`)*.
- **`artifacts/route_demo.html`** / **`docs/index.html`**: Standalone interactive Folium map ([live on GitHub Pages](https://chris-markiewicz.github.io/ML-Delivery-Planning/)) with toggleable layers for *Actual Driver*, *Raw OR-Tools*, *ML-Guided*, and *Disrupted Low-Churn Reroute*, complete with per-stop P50/P90 ETA and late-risk popups.
- **`artifacts/fleet_benchmark.md`** & **`docs/fleet.html`**: 2-truck VRPTW stop-handoff benchmark and interactive handoff map ([live on GitHub Pages](https://chris-markiewicz.github.io/ML-Delivery-Planning/fleet.html)).

## Adopting This for Store Deliveries (e.g. Tovvar / TMS)

Because `almrrc2021` omits raw GPS arrival timestamps, v1 propagates P50/P90 ETAs analytically from travel-time matrices and planned service durations. To upgrade from simulated ETAs to production predictive ETAs on a private fleet, log four fields per delivery stop:
1. Actual arrival and departure timestamps (separating transit delay from dock/store dwell time).
2. Scheduled appointment window and store dock/liftgate attributes.
3. Order weight/pallet count (analogous to stop package volume).
4. Mid-day dispatch exception codes (weather, traffic, customer hold, rush add-on).

With those logs, `compute_etas` swaps directly to a LightGBM quantile regressor (`alpha=0.5`, `alpha=0.9`) without touching the solver or low-churn rerouting interface.
