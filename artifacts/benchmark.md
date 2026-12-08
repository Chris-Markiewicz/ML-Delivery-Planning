# Delivery Planner Benchmark Report

## Dataset Split
- **Scope:** `station=DBO2`
- **Routes (train / val / test):** 207 / 44 / 45 (skipped malformed: 0)
- **Validation LightGBM ROC-AUC:** 0.9305
- **Validation Top-1 Next-Stop Accuracy:** 36.2%
- **Tuned Alpha (ML / Zone-Only):** 0.25 / 3.00

## Route Sequencing Benchmark (Held-Out Test Split)

| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) | P95 Solve (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw OR-Tools | 0.0205 | 157.1 | 99.8% | 255.9 | 260.0 |
| Zone-Markov OR-Tools | 0.0171 | 158.1 | 99.5% | 253.3 | 254.7 |
| ML-Guided OR-Tools | 0.0205 | 158.2 | 99.9% | 254.7 | 256.9 |

## Top 5 LightGBM Feature Importances

| Feature | Share |
| :--- | ---: |
| `zone_markov_logprob` | 17.5% |
| `time_rank_from_u` | 17.0% |
| `haversine_m` | 14.3% |
| `superzone_markov_logprob` | 12.2% |
| `travel_time_sec` | 11.5% |

## Mid-Day Disruption & Low-Churn Rerouting Benchmark

| Scenario | Strategy | Late Stops / Route | Total Late (min) | Edge Churn % | Reroute Median (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `dwell_delay` | Keep Original Plan | 0.44 | 7.2 | 0.0% | 0.0 |
| `dwell_delay` | Naive Reroute (beta=0.00) | 0.00 | 0.0 | 27.5% | 253.2 |
| `dwell_delay` | Low-Churn ML Reroute (beta=0.35) | 0.00 | 0.0 | 1.9% | 253.2 |
| `zone_slowdown` | Keep Original Plan | 0.11 | 0.5 | 0.0% | 0.0 |
| `zone_slowdown` | Naive Reroute (beta=0.00) | 0.00 | 0.0 | 25.5% | 253.4 |
| `zone_slowdown` | Low-Churn ML Reroute (beta=0.35) | 0.00 | 0.0 | 0.8% | 253.3 |
| `rush_stop` | Keep Original Plan | 1.02 | 178.5 | 0.0% | 0.0 |
| `rush_stop` | Naive Reroute (beta=0.00) | 0.00 | 0.0 | 28.3% | 254.1 |
| `rush_stop` | Low-Churn ML Reroute (beta=0.35) | 0.02 | 0.0 | 8.1% | 253.7 |
