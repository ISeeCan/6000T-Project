# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 8
- **Valid runs**: 8
- **Total errors**: 0
- **Total warnings**: 8

### Audit Warnings
- Group `mixed/rps=2.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=2.0/quota_k2/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=5.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=5.0/quota_k2/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=10.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=10.0/quota_k2/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=20.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=20.0/quota_k2/inst=True`: Only 1 valid runs in group (< 3 repeats)

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | yes | 1 | 0.00 ± 0.00 | 20.52 ± 0.00 | 44.40 ± 0.00 | 238.97 ± 0.00 | 33.05 ± 0.00 | 729.24 ± 0.00 |
| mixed | 2 | quota_k2 | yes | 1 | 0.00 ± 0.00 | 21.75 ± 0.00 | 47.33 ± 0.00 | 239.06 ± 0.00 | 28.91 ± 0.00 | 736.53 ± 0.00 |
| mixed | 5 | prefill_first | yes | 1 | 0.00 ± 0.00 | 23.24 ± 0.00 | 47.24 ± 0.00 | 633.96 ± 0.00 | 57.63 ± 0.00 | 808.45 ± 0.00 |
| mixed | 5 | quota_k2 | yes | 1 | 0.00 ± 0.00 | 24.44 ± 0.00 | 51.57 ± 0.00 | 634.30 ± 0.00 | 29.78 ± 0.00 | 829.85 ± 0.00 |
| mixed | 10 | prefill_first | yes | 1 | 0.00 ± 0.00 | 24.05 ± 0.00 | 47.43 ± 0.00 | 1249.73 ± 0.00 | 66.40 ± 0.00 | 940.20 ± 0.00 |
| mixed | 10 | quota_k2 | yes | 1 | 0.00 ± 0.00 | 25.60 ± 0.00 | 52.15 ± 0.00 | 1249.17 ± 0.00 | 28.89 ± 0.00 | 947.94 ± 0.00 |
| mixed | 20 | prefill_first | yes | 1 | 0.00 ± 0.00 | 28.09 ± 0.00 | 54.22 ± 0.00 | 2505.38 ± 0.00 | 101.31 ± 0.00 | 1310.48 ± 0.00 |
| mixed | 20 | quota_k2 | yes | 1 | 0.00 ± 0.00 | 30.12 ± 0.00 | 63.20 ± 0.00 | 2505.98 ± 0.00 | 35.42 ± 0.00 | 1317.85 ± 0.00 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | yes | 17.26 ± 0.00 | 46.87 ± 0.00 | 33.08 ± 0.00 | 32.29 ± 0.00 |
| mixed | 2 | quota_k2 | yes | 17.92 ± 0.00 | 50.53 ± 0.00 | 28.14 ± 0.00 | 29.90 ± 0.00 |
| mixed | 5 | prefill_first | yes | 25.45 ± 0.00 | 55.30 ± 0.00 | 58.32 ± 0.00 | 38.95 ± 0.00 |
| mixed | 5 | quota_k2 | yes | 23.50 ± 0.00 | 60.44 ± 0.00 | 30.08 ± 0.00 | 28.54 ± 0.00 |
| mixed | 10 | prefill_first | yes | 28.67 ± 0.00 | 59.66 ± 0.00 | 66.40 ± 0.00 | 64.87 ± 0.00 |
| mixed | 10 | quota_k2 | yes | 35.09 ± 0.00 | 65.89 ± 0.00 | 28.89 ± 0.00 | 28.84 ± 0.00 |
| mixed | 20 | prefill_first | yes | 43.14 ± 0.00 | 68.76 ± 0.00 | 97.44 ± 0.00 | 109.78 ± 0.00 |
| mixed | 20 | quota_k2 | yes | 47.38 ± 0.00 | 85.23 ± 0.00 | 35.42 ± 0.00 | 35.42 ± 0.00 |
