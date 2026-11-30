# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 12
- **Valid runs**: 12
- **Total errors**: 0
- **Total warnings**: 0

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 20 | prefill_first | yes | 3 | 0.00 ± 0.00 | 41.02 ± 2.35 | 111.81 ± 14.73 | 2503.21 ± 0.43 | 167.76 ± 1.62 | 1636.14 ± 23.41 |
| mixed | 20 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 58.39 ± 1.10 | 164.97 ± 4.85 | 2505.02 ± 0.29 | 18.19 ± 0.50 | 1588.82 ± 14.26 |
| mixed | 20 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 48.72 ± 0.75 | 136.10 ± 3.47 | 2503.96 ± 0.75 | 25.59 ± 0.36 | 1618.57 ± 8.48 |
| mixed | 20 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 42.97 ± 0.73 | 115.14 ± 4.60 | 2503.51 ± 0.22 | 40.58 ± 0.36 | 1613.65 ± 3.31 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 20 | prefill_first | yes | 108.06 ± 18.89 | 113.28 ± 6.66 | 162.50 ± 3.34 | 167.76 ± 1.62 |
| mixed | 20 | quota_k1 | yes | 140.35 ± 4.82 | 208.98 ± 3.75 | 18.14 ± 0.50 | 18.63 ± 0.55 |
| mixed | 20 | quota_k2 | yes | 121.12 ± 3.42 | 164.05 ± 3.60 | 25.44 ± 0.52 | 25.65 ± 0.26 |
| mixed | 20 | quota_k4 | yes | 102.59 ± 7.90 | 128.09 ± 1.97 | 40.58 ± 0.36 | 40.66 ± 0.35 |
