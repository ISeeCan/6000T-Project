# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 12
- **Valid runs**: 12
- **Total errors**: 0
- **Total warnings**: 0

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 25 | prefill_first | yes | 3 | 0.00 ± 0.00 | 106.97 ± 5.79 | 357.45 ± 9.80 | 3115.62 ± 2.40 | 121.10 ± 3.12 | 1853.54 ± 17.01 |
| mixed | 25 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 109.13 ± 5.08 | 358.61 ± 17.68 | 3116.92 ± 0.86 | 23.49 ± 1.38 | 1849.12 ± 17.70 |
| mixed | 30 | prefill_first | yes | 3 | 0.00 ± 0.00 | 4099.29 ± 112.26 | 8037.03 ± 226.16 | 3360.44 ± 12.40 | 81.73 ± 4.22 | 9135.50 ± 231.72 |
| mixed | 30 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 4029.35 ± 87.05 | 7965.01 ± 292.61 | 3366.18 ± 15.73 | 23.03 ± 0.22 | 9056.93 ± 299.48 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 25 | prefill_first | yes | 351.82 ± 8.94 | 362.36 ± 7.64 | 121.10 ± 3.12 | 111.45 ± 2.68 |
| mixed | 25 | quota_k1 | yes | 353.55 ± 17.46 | 374.57 ± 16.71 | 23.21 ± 0.89 | 25.36 ± 4.57 |
| mixed | 30 | prefill_first | yes | 8057.42 ± 237.72 | 7982.59 ± 227.99 | 90.59 ± 8.76 | 82.88 ± 5.41 |
| mixed | 30 | quota_k1 | yes | 7978.14 ± 299.87 | 7918.16 ± 282.33 | 22.88 ± 0.07 | 23.37 ± 0.50 |
