# Delivery Planner — Design Specification

**Date:** 2026-12-07  
**Target Repo:** `c:\Users\chris\Desktop\tracks\delivery-planner`  
**Stack:** Python 3.12 (`venv` + `pip`), `numpy`, `pandas`, `lightgbm`, `ortools`, `folium`, `scikit-learn`, `pytest`

---

## 1. Purpose & Success Criteria

Build a minimal, reproducible Machine Learning + Operations Research (ML + OR) delivery planning project on the public **Amazon Last Mile Routing Research Challenge (`almrrc2021`)** dataset. The repo serves as an applied logistics-tech portfolio piece (aligned with TMS platforms such as Mastery Logistics' MasterMind) demonstrating two core capabilities:

1. **ML-Guided Stop Sequencing:** Learn tacit human driver routing patterns (zone ordering, local friction, time-window urgency, package bulk) from historical `High`-score routes and combine them with a constrained OR-Tools solver so hard constraints are never violated.
2. **Dynamic Mid-Day Rerouting & ETA Risk:** Propagate stop-level ETAs with P50/P90 uncertainty bounds, inject realistic mid-day operational disruptions, and re-optimize the remaining suffix with a churn penalty so dispatchers get late-window rescues without chaotic route reshuffling.

### Quantitative Success Criteria
- **Routing quality:** ML-guided OR-Tools achieves a strictly lower (better) mean ALMRRC disparity score than raw travel-time OR-Tools on the held-out chronological test split.
- **Disruption resilience:** Low-churn ML rerouting reduces simulated late-window violations compared to keeping the original plan while keeping edge churn materially lower than unpenalized (`beta = 0`) rerouting.
- **Latency:** Median per-route rerouting runtime stays under `500 ms` on CPU.
- **Deliverables:** Runnable CLI, generated Markdown benchmark report (`artifacts/benchmark.md`), standalone interactive Folium HTML route-diff map (`artifacts/route_demo.html`), and offline unit tests passing via `pytest`.

---

## 2. Architecture & Module Map

Eight focused source modules under `src/planner/` plus offline synthetic tests under `tests/`. No web server, no database, no container layer, no `awscli` dependency.

```mermaid
flowchart LR
    S3["AWS Open Data S3\n(almrrc2021 JSONs)"] --> Data["data.py\nDownload + Parse + Split"]
    Data --> Features["features.py\nZoneMarkov + Pair Features"]
    Features --> Model["model.py\nLightGBM + Edge Cost"]
    Model --> Solver["solver.py\nOR-Tools VRPTW"]
    Solver --> Rerouter["rerouter.py\nETA + Shocks + Low-Churn"]
    Solver --> Metrics["metrics.py\nALMRRC + Operational KPIs"]
    Rerouter --> Metrics
    Metrics --> Report["report.py\nMarkdown + Folium HTML"]
    Report --> CLI["cli.py\ndownload | train | evaluate | demo"]
```

### Repository Layout
```text
delivery-planner/
├── pyproject.toml
├── README.md
├── docs/superpowers/specs/
├── src/planner/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── solver.py
│   ├── rerouter.py
│   ├── metrics.py
│   ├── report.py
│   └── cli.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── test_solver.py
│   ├── test_rerouter.py
│   └── test_report.py
├── data/                # gitignored raw JSON downloads
└── artifacts/           # gitignored model.pkl; committed benchmark.md & route_demo.html
```

---

## 3. Component Design

### 3.1 Data Ingestion & Splitting (`src/planner/data.py`)
- **Download:** Fetch the four `almrrc2021` training input files (`route_data.json`, `package_data.json`, `travel_times.json`, `actual_sequences.json`) directly via Python stdlib `urllib.request` from `https://amazon-last-mile-challenges.s3.us-west-2.amazonaws.com/almrrc2021/almrrc2021-data-training/model_build_inputs/`. Write to `<file>.part` and atomically rename on completion; skip already-downloaded files unless `--force` is passed.
- **Data structures:**
  - `Stop`: `stop_id: str`, `lat: float`, `lng: float`, `stop_type: str` (`"Station"` or `"Dropoff"`), `zone_id: str` (missing/null normalized to `"UNKNOWN"`), `superzone_id: str` (prefix before `.` in `zone_id`, e.g. `"A-1.2B"` -> `"A-1"`, or `"UNKNOWN"`), `package_count: int`, `total_volume_cm3: float`, `service_time_sec: float`, `window_start_sec: float | None`, `window_end_sec: float | None` (seconds relative to route `departure_time_utc`).
  - `Route`: `route_id: str`, `station_code: str`, `date_str: str`, `departure_utc: str`, `route_score: str` (`"High"`, `"Medium"`, `"Low"`), `depot_id: str`, `stops: dict[str, Stop]`, `travel_times: dict[str, dict[str, float]]`, `actual_sequence: list[str]` (ordered stop IDs starting at `depot_id`).
- **Validation & error handling:**
  - Aggregate package fields per stop: sum `planned_service_time_seconds`, sum package volumes (`depth * height * width`), take tightest valid time window (`max(start)`, `min(end)` across packages that define windows).
  - Discard invalid time windows where `end <= start` (log count, do not crash).
  - Skip malformed routes (missing depot, fewer than 3 stops, or mismatched sequence/travel-time keys) and log total skipped count.
- **Subsetting & splitting:**
  - Default station selection: pick `--station` if provided, otherwise pick the station with the closest route count to `300` (at least `200` routes) for fast CPU iteration; `--full` loads all stations (6,112 routes).
  - Chronological split per station sorted by `(date_str, departure_utc, route_id)`: first `70%` train, next `15%` validation, final `15%` test. Prevents future-to-past zone leakage.

### 3.2 Zone Priors & Pairwise Features (`src/planner/features.py`)
- **`ZoneMarkov`:**
  - Fit on `High`-score routes in the training split only (if a small fixture has no `High` routes, fall back to all train routes).
  - Track smoothed empirical transition counts for both `zone_id -> zone_id` and `superzone_id -> superzone_id` using Laplace smoothing (`k = 1.0`).
  - Expose `log_prob(u_zone, v_zone)` and `superzone_log_prob(u_sz, v_sz)` with unseen-zone fallback to uniform smoothed probability.
- **Pairwise feature extraction (`extract_pair_features`):**
  - For training: for each consecutive pair `(u, v_true)` in `route.actual_sequence`, emit label `1` for `(u, v_true)` and label `0` for the top `K = 15` nearest unvisited/other stops by `travel_time(u, v)` (`v != u`, `v != v_true`). Keeps training matrices compact (~600k rows even at `--full`, ~30k rows on single station).
  - Exact 12 numeric features per directed edge `(u, v)`:
    1. `travel_time_sec`: `travel_times[u][v]`
    2. `haversine_m`: great-circle distance between `u` and `v` in meters
    3. `time_rank_from_u`: 0-based rank of `v` among outgoing travel times from `u`
    4. `same_zone`: `1.0` if `u.zone_id == v.zone_id != "UNKNOWN"` else `0.0`
    5. `same_superzone`: `1.0` if `u.superzone_id == v.superzone_id != "UNKNOWN"` else `0.0`
    6. `zone_markov_logprob`: `ZoneMarkov.log_prob(u.zone_id, v.zone_id)`
    7. `superzone_markov_logprob`: `ZoneMarkov.superzone_log_prob(u.superzone_id, v.superzone_id)`
    8. `v_pkg_count`: `v.package_count`
    9. `v_total_volume_cm3`: `v.total_volume_cm3`
    10. `v_service_time_sec`: `v.service_time_sec`
    11. `v_has_window`: `1.0` if `v.window_end_sec is not None` else `0.0`
    12. `v_window_slack_sec`: `v.window_end_sec` if present else `86400.0`

### 3.3 Edge Preference Model & Cost Matrix (`src/planner/model.py`)
- **`EdgePreferenceModel`:**
  - Wraps `ZoneMarkov` + `lightgbm.LGBMClassifier` (`n_estimators=200`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=20`, `random_state=42`, `n_jobs=-1`).
  - Also supports a `zone_only=True` scoring mode (ablation baseline using normalized `ZoneMarkov` probabilities without LightGBM) so the benchmark compares *Raw OR-Tools* vs. *Zone-Markov OR-Tools* vs. *Full ML-Guided OR-Tools*.
- **Adjusted edge cost matrix (`build_cost_matrix`):**
  - Score candidate directed edges `(u, v)` (all stops in route; compute in one vectorized batch per route for speed).
  - Integer cost for OR-Tools:
    $$\text{cost}(u, v) = \text{round}\!\left(\text{travel\_time}(u, v) \cdot \left(1 + \alpha \cdot (1 - \hat{p}(u, v))\right)\right)$$
  - When `alpha == 0.0`, costs equal rounded raw travel times (exact OR-Tools baseline).
  - Tune `alpha` on the validation split over grid `[0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]` by minimizing mean ALMRRC disparity score.
  - Serialize model, `ZoneMarkov`, tuned `alpha`, and training summary metrics to `artifacts/model.pkl` via stdlib `pickle`.

### 3.4 Constrained Solver (`src/planner/solver.py`)
- Single-vehicle open-path routing problem (starts at `depot_id`, visits every dropoff stop exactly once, ends at any final stop via zero-cost dummy sink node — matching `almrrc2021` where actual sequences do not include return-to-depot).
- Uses OR-Tools `RoutingIndexManager` + `RoutingModel`:
  - First solution strategy: `PATH_CHEAPEST_ARC`.
  - Metaheuristic: `GUIDED_LOCAL_SEARCH` with wall-clock cap `time_limit_ms: int = 250`.
  - **Time dimension:** Tracks cumulative `travel_time + service_time` from `t = 0` (departure). Stops with a valid `window_end_sec` get a **soft upper bound** (`SetCumulVarSoftUpperBound(idx, int(window_end_sec), 100)`) so the solver prioritizes on-time delivery while never returning infeasible on tight/noisy windows.
  - Supports an optional `initial_sequence` warm start or locked prefix for fast mid-day re-solving.
- Returns `SolveResult(sequence: list[str], runtime_ms: float, objective_cost: int)`.

### 3.5 ETA Propagation, Disruption Simulator & Low-Churn Rerouter (`src/planner/rerouter.py`)
- **ETA & Uncertainty (`compute_etas`):**
  - Given sequence `S`, start time `t0` (default `0.0`), travel-time matrix, and stop service times, accumulate deterministic arrival time `eta_p50[i]` at each stop.
  - Compute upper-bound arrival `eta_p90[i]` via cumulative variance propagation: assume independent leg + service relative standard deviation `sigma = 0.20` (`z_90 = 1.2816`), yielding:
    $$\text{eta\_p90}[i] = \text{eta\_p50}[i] + 1.2816 \cdot 0.20 \cdot \sqrt{\sum_{j=1}^{i} (\Delta t_j^2 + s_j^2)}$$
  - Flag `late_p50` (`eta_p50 > window_end_sec`) and `at_risk_p90` (`eta_p90 > window_end_sec`) for every windowed stop.
  - `# ponytail:` Analytical propagation replaces a real-timestamp quantile regressor because `almrrc2021` omits actual stop arrival timestamps; swap in a trained LightGBM quantile model once real GPS arrival logs (e.g., Tovvar or `LaDe`) exist.
- **Disruption Scenarios (`simulate_disruption`):**
  - Deterministic seeded generator (`seed = 42`) applied at split index `k = max(1, int(0.4 * len(seq)))`:
    1. `dwell_delay`: adds `+1800 s` (+30 min) to stop `seq[k]`.
    2. `zone_slowdown`: selects the most frequent remaining `zone_id` after `k` and multiplies all travel times into/within that zone by `1.6`.
    3. `rush_stop`: injects a synthetic urgent stop located at the centroid of the remaining stops (`service_time = 180 s`, haversine-based travel times scaled to route average speed, tight `window_end_sec = current_clock + 3600 s`).
- **Low-Churn Re-Optimization (`reroute_suffix`):**
  - Prefix `seq[:k+1]` is immutable. Remaining stops start from `seq[k]` at the updated disrupted clock time `t_k`.
  - For every directed edge `(u, v)` in the remaining suffix, add churn penalty `beta * median_edge_cost` if `(u, v)` was **not** an adjacent edge in the original remaining plan (`beta = 0.0` = naive reroute; default `beta = 0.35` = low-churn ML reroute).
  - Solve suffix with OR-Tools (`time_limit_ms = 250`) and return combined sequence + comparison metrics against *Keep Original Plan* (for `rush_stop`, appends the rush stop at the end of the original sequence so all comparators serve the exact same stop set) and *Naive Reroute (`beta = 0`)*.

### 3.6 Evaluation Metrics (`src/planner/metrics.py`)
- **ALMRRC Disparity Score (`almrrc_score(actual, predicted, travel_times)`):**
  - Both sequences share the same stop set and start at `depot_id`.
  - Sequence Deviation:
    $$\text{SD}(A, B) = \frac{2}{n(n-1)} \sum_{i=1}^{n-1} \left(|pos_A(B_i) - pos_A(B_{i-1})| - 1\right)$$
  - Normalized travel-time cost matrix `T_norm` scaled to `[0, 1]` over off-diagonal entries (`0.0` if max == min), gap penalty `g = 1.0`.
  - Dynamic programming computes minimum-cost ERP alignment `(erp_cost, edit_count)` between `A` and `B` (insert/delete cost `g`, substitute cost `0` if identical else `T_norm[a][b]`).
  - Return `0.0` if `edit_count == 0`, else `SD(A, B) * (erp_cost / edit_count)`.
- **Operational & Churn KPIs:**
  - `on_time_rate`: fraction of windowed stops with `eta_p50 <= window_end_sec`.
  - `total_late_sec`: sum of `max(0, eta_p50 - window_end_sec)` over windowed stops.
  - `edge_churn_rate(orig_suffix, new_suffix)`: `1 - |edges(orig) ∩ edges(new)| / max(1, len(orig_edges))`.
  - `total_travel_sec`, `median_ms`, `p95_ms`.

### 3.7 Reporting & CLI (`src/planner/report.py`, `src/planner/cli.py`)
- **Markdown Benchmark (`write_benchmark_markdown`):** Writes `artifacts/benchmark.md` with:
  - Dataset split summary (station, train/val/test route counts, skipped routes).
  - Routing comparison table: *Raw OR-Tools* vs. *Zone-Markov OR-Tools* vs. *ML-Guided OR-Tools* (mean ALMRRC score, travel time, on-time %, median/P95 solver ms).
  - Top 5 LightGBM feature importances + validation ROC-AUC.
  - Mid-day disruption table across all 3 scenarios: *Keep Plan* vs. *Naive Reroute (`beta=0`)* vs. *Low-Churn ML Reroute (`beta=0.35`)* (late stops, total late min, edge churn %, reroute ms).
- **Standalone HTML Route Map (`render_route_map`):** Writes `artifacts/route_demo.html` using Folium with:
  - Toggleable `FeatureGroup` layers: Actual Driver (gray), Raw OR-Tools (blue), ML-Guided (green), Disrupted Low-Churn Reroute (red dashed).
  - Numbered circle markers with popups: stop ID, `zone_id`, ETA P50/P90, time window, and ON-TIME / AT-RISK / LATE badge.
  - Embedded floating summary legend card with route KPIs.
- **CLI (`python -m planner.cli` via stdlib `argparse`):**
  - `download [--data-dir data/raw] [--force]`
  - `train [--data-dir data/raw] [--station CODE | --full] [--out artifacts/model.pkl]`
  - `evaluate [--data-dir data/raw] [--model artifacts/model.pkl] [--out artifacts/benchmark.md]`
  - `demo [--data-dir data/raw] [--model artifacts/model.pkl] [--route-id ID] [--scenario dwell_delay|zone_slowdown|rush_stop] [--out artifacts/route_demo.html]` (if `--route-id` is omitted, defaults to the test-split route with the most time-windowed stops)

---

## 4. Testing Strategy

All unit tests run offline in `< 5 s` via `pytest` on compact synthetic 8–15 stop routes in `tests/conftest.py` (zero network download required):
- `test_data.py`: JSON parsing, `UNKNOWN` zone fallback, invalid window filtering, chronological per-station split with strict date monotonicity and zero route overlap.
- `test_metrics.py`: `almrrc_score` equals `0.0` on exact match, strictly `> 0` on swapped stops, handles 2-stop edge case; `edge_churn_rate` bounds `[0, 1]`.
- `test_solver.py`: visits every stop exactly once, starts at depot, `alpha = 0` matches raw travel-time baseline, prioritizes tight time windows without failing on infeasible windows.
- `test_rerouter.py`: frozen prefix unchanged for all 3 scenarios, `rush_stop` adds new stop to output, `beta > 0` yields `<=` churn than `beta = 0`, runtime `< 500 ms`.
- `test_report.py`: generates non-empty `benchmark.md` and `route_demo.html` containing expected layer names and metric sections.
