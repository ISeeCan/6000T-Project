# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 12
- **Valid runs**: 12
- **Total errors**: 0
- **Total warnings**: 0

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 20 | prefill_first | yes | 3 | 0.00 ± 0.00 | 24.44 ± 0.36 | 42.86 ± 1.24 | 2505.45 ± 0.33 | 63.70 ± 2.07 | 1316.80 ± 14.19 |
| mixed | 20 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 24.95 ± 0.29 | 45.51 ± 0.74 | 2506.02 ± 0.18 | 39.19 ± 1.08 | 1313.63 ± 1.96 |
| mixed | 20 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 24.61 ± 0.20 | 43.44 ± 0.80 | 2505.72 ± 0.18 | 55.61 ± 2.61 | 1315.32 ± 4.81 |
| mixed | 20 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 24.71 ± 0.14 | 43.38 ± 0.64 | 2505.63 ± 0.09 | 60.00 ± 1.49 | 1317.64 ± 7.28 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 20 | prefill_first | yes | 35.65 ± 0.46 | 55.07 ± 1.19 | 60.25 ± 3.71 | 64.08 ± 2.44 |
| mixed | 20 | quota_k1 | yes | 38.75 ± 0.26 | 58.63 ± 0.89 | 38.85 ± 0.67 | 39.21 ± 1.06 |
| mixed | 20 | quota_k2 | yes | 36.50 ± 0.20 | 54.98 ± 2.57 | 55.61 ± 2.61 | 55.93 ± 2.84 |
| mixed | 20 | quota_k4 | yes | 36.93 ± 0.57 | 53.83 ± 1.41 | 58.91 ± 1.80 | 62.76 ± 2.69 |
