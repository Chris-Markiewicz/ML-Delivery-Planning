# Delivery Planner Benchmark Report

## Dataset Split
- **Scope:** `station=DLA3,DSE4,DCH3,DAU1,DBO2`
- **Routes (train / val / test):** 1037 / 222 / 222 (skipped malformed: 0)
- **Validation LightGBM ROC-AUC:** 0.9301
- **Validation Zone-ML ROC-AUC:** 0.9444
- **Validation Top-1 Next-Stop Accuracy:** 37.6%
- **Tuned Alpha (ML / Zone-Only):** 0.00 / 3.00
- **Tuned Gamma (Zone Progression):** 600.0

## Route Sequencing Benchmark (Held-Out Test Split)

| Method | Mean ALMRRC Score (lower=better) | Mean Travel (min) | On-Time Window % | Median Solve (ms) | P95 Solve (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw OR-Tools | 0.0143 | 169.8 | 99.0% | 261.5 | 271.4 |
| Zone-Markov OR-Tools | 0.0121 | 168.6 | 99.1% | 255.9 | 261.4 |
| ML-Guided OR-Tools | 0.0093 | 178.8 | 98.7% | 216.0 | 221.3 |

## Top 5 LightGBM Feature Importances

| Feature | Share |
| :--- | ---: |
| `time_rank_from_u` | 19.0% |
| `zone_markov_logprob` | 17.9% |
| `haversine_m` | 14.9% |
| `v_service_time_sec` | 11.2% |
| `superzone_markov_logprob` | 10.4% |

## Mid-Day Disruption & Low-Churn Rerouting Benchmark

| Scenario | Strategy | Late Stops / Route | Total Late (min) | Edge Churn % | Reroute Median (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `dwell_delay` | Keep Original Plan | 0.53 | 22.0 | 0.0% | 0.0 |
| `dwell_delay` | Naive Reroute (beta=0.00) | 0.02 | 0.9 | 34.0% | 254.1 |
| `dwell_delay` | Low-Churn ML Reroute (beta=0.35) | 0.03 | 0.9 | 4.7% | 254.0 |
| `zone_slowdown` | Keep Original Plan | 0.27 | 12.8 | 0.0% | 0.0 |
| `zone_slowdown` | Naive Reroute (beta=0.00) | 0.02 | 0.2 | 34.4% | 254.0 |
| `zone_slowdown` | Low-Churn ML Reroute (beta=0.35) | 0.01 | 0.2 | 3.3% | 254.2 |
| `rush_stop` | Keep Original Plan | 1.19 | 209.1 | 0.0% | 0.0 |
| `rush_stop` | Naive Reroute (beta=0.00) | 0.02 | 0.3 | 37.2% | 254.1 |
| `rush_stop` | Low-Churn ML Reroute (beta=0.35) | 0.05 | 0.6 | 9.2% | 254.2 |

## Per-Station Generalization (Held-Out Test Split)

| Station | Test Routes | Raw ALMRRC | Zone-Markov ALMRRC | ML-Guided ALMRRC | Gain vs Raw | ML Travel (min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DAU1` | 32 | 0.0168 | 0.0151 | 0.0138 | -17.6% | 171.5 |
| `DBO2` | 45 | 0.0211 | 0.0172 | 0.0128 | -39.1% | 175.0 |
| `DCH3` | 40 | 0.0150 | 0.0119 | 0.0096 | -36.0% | 248.7 |
| `DLA3` | 38 | 0.0108 | 0.0091 | 0.0071 | -34.0% | 128.1 |
| `DSE4` | 67 | 0.0100 | 0.0089 | 0.0058 | -42.0% | 171.9 |

## Gamma Pareto Tradeoff (Validation Split)

| Gamma (Zone Penalty) | Mean ALMRRC Score | Mean Travel (min) |
| ---: | ---: | ---: |
| 0 | 0.0122 | 171.0 |
| 50 | 0.0095 | 180.9 |
| 150 | 0.0097 | 186.5 |
| 300 | 0.0087 | 180.9 |
| 600 | 0.0078 | 178.7 |
