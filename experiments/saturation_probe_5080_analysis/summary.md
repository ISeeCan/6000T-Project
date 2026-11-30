# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 8
- **Valid runs**: 8
- **Total errors**: 0
- **Total warnings**: 8

### Audit Warnings
- Group `mixed/rps=25.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=25.0/quota_k1/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=30.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=30.0/quota_k1/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=35.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=35.0/quota_k1/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=40.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=40.0/quota_k1/inst=True`: Only 1 valid runs in group (< 3 repeats)

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 25 | prefill_first | yes | 1 | 0.00 ± 0.00 | 103.10 ± 0.00 | 340.00 ± 0.00 | 3116.64 ± 0.00 | 118.26 ± 0.00 | 1851.33 ± 0.00 |
| mixed | 25 | quota_k1 | yes | 1 | 0.00 ± 0.00 | 87.00 ± 0.00 | 294.17 ± 0.00 | 3121.05 ± 0.00 | 22.70 ± 0.00 | 1770.22 ± 0.00 |
| mixed | 30 | prefill_first | yes | 1 | 0.00 ± 0.00 | 4163.50 ± 0.00 | 8425.98 ± 0.00 | 3341.64 ± 0.00 | 77.87 ± 0.00 | 9531.24 ± 0.00 |
| mixed | 30 | quota_k1 | yes | 1 | 0.00 ± 0.00 | 4101.89 ± 0.00 | 8138.62 ± 0.00 | 3354.74 ± 0.00 | 24.89 ± 0.00 | 9256.37 ± 0.00 |
| mixed | 35 | prefill_first | yes | 1 | 0.00 ± 0.00 | 8730.09 ± 0.00 | 17256.07 ± 0.00 | 3411.41 ± 0.00 | 72.65 ± 0.00 | 18349.12 ± 0.00 |
| mixed | 35 | quota_k1 | yes | 1 | 0.00 ± 0.00 | 8536.92 ± 0.00 | 17033.98 ± 0.00 | 3427.24 ± 0.00 | 22.74 ± 0.00 | 18092.63 ± 0.00 |
| mixed | 40 | prefill_first | yes | 1 | 0.00 ± 0.00 | 13811.56 ± 0.00 | 27504.89 ± 0.00 | 3375.95 ± 0.00 | 75.75 ± 0.00 | 28575.29 ± 0.00 |
| mixed | 40 | quota_k1 | yes | 1 | 0.00 ± 0.00 | 13310.75 ± 0.00 | 26468.32 ± 0.00 | 3422.36 ± 0.00 | 23.00 ± 0.00 | 27543.83 ± 0.00 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 25 | prefill_first | yes | 335.41 ± 0.00 | 363.98 ± 0.00 | 118.26 ± 0.00 | 103.79 ± 0.00 |
| mixed | 25 | quota_k1 | yes | 284.62 ± 0.00 | 315.53 ± 0.00 | 22.54 ± 0.00 | 22.70 ± 0.00 |
| mixed | 30 | prefill_first | yes | 8453.75 ± 0.00 | 8387.70 ± 0.00 | 77.09 ± 0.00 | 77.87 ± 0.00 |
| mixed | 30 | quota_k1 | yes | 8156.52 ± 0.00 | 8078.53 ± 0.00 | 23.73 ± 0.00 | 24.89 ± 0.00 |
| mixed | 35 | prefill_first | yes | 17208.72 ± 0.00 | 17352.31 ± 0.00 | 72.65 ± 0.00 | 72.54 ± 0.00 |
| mixed | 35 | quota_k1 | yes | 16980.32 ± 0.00 | 17128.38 ± 0.00 | 22.74 ± 0.00 | 22.94 ± 0.00 |
| mixed | 40 | prefill_first | yes | 27497.82 ± 0.00 | 27474.64 ± 0.00 | 75.75 ± 0.00 | 75.75 ± 0.00 |
| mixed | 40 | quota_k1 | yes | 26449.40 ± 0.00 | 26446.04 ± 0.00 | 23.00 ± 0.00 | 23.00 ± 0.00 |
