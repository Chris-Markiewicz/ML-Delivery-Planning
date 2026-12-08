# Multi-Truck Fleet Handoff Benchmark (v2)

- **Scope:** `station=DLA3,DSE4,DCH3,DAU1,DBO2`
- **Same-Day Route Pairs Evaluated:** 80

## Strategy Comparison (+60 min Delay on Truck A)

| Strategy | Mean Late Stops / Pair | Mean Late (min) | Stops Handed Off | Mean Travel (min) | Edge Churn % | Median Solve (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep Original Plans | 1.25 | 49.4 | 0.00 | 342.1 | 0.0% | 0.0 |
| Single-Truck Reroute (v1) | 0.30 | 10.7 | 0.00 | 348.3 | 3.0% | 253.4 |
| 2-Truck Fleet Handoff (v2) | 0.06 | 0.7 | 0.12 | 350.2 | 1.9% | 427.4 |

## Top Rebalanced Pairs

| Station | Date | Pair Distance (km) | Handed-Off Stops | Keep Late (min) | Single-Truck Late (min) | 2-Truck Handoff Late (min) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `DSE4` | 2018-08-23 | 1.79 | 1 | 324.8 | 19.1 | 0.0 |
| `DCH3` | 2018-08-15 | 7.73 | 0 | 287.3 | 192.3 | 0.0 |
| `DBO2` | 2018-08-16 | 1.85 | 0 | 236.2 | 163.4 | 0.0 |
| `DCH3` | 2018-08-17 | 4.80 | 0 | 231.4 | 231.4 | 0.0 |
| `DBO2` | 2018-08-17 | 1.51 | 0 | 224.5 | 0.0 | 0.0 |
| `DCH3` | 2018-08-16 | 5.39 | 0 | 198.5 | 0.0 | 0.0 |
| `DLA3` | 2018-08-13 | 4.04 | 0 | 171.7 | 0.0 | 0.0 |
| `DLA3` | 2018-08-15 | 2.48 | 1 | 155.6 | 1.1 | 0.0 |
