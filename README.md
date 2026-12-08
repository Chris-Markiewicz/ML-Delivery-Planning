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
