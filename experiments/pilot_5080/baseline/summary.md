# Benchmark Evaluation Summary

## 1. Audit Status
- **Runs discovered**: 4
- **Valid runs**: 4
- **Total errors**: 0
- **Total warnings**: 4

### Audit Warnings
- Group `mixed/rps=2.0/prefill_first/inst=False`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=5.0/prefill_first/inst=False`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=10.0/prefill_first/inst=False`: Only 1 valid runs in group (< 3 repeats)
- Group `mixed/rps=20.0/prefill_first/inst=False`: Only 1 valid runs in group (< 3 repeats)

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | no | 1 | 0.00 ± 0.00 | 21.32 ± 0.00 | 45.08 ± 0.00 | 239.01 ± 0.00 | N/A | 730.39 ± 0.00 |
| mixed | 5 | prefill_first | no | 1 | 0.00 ± 0.00 | 22.76 ± 0.00 | 45.59 ± 0.00 | 634.35 ± 0.00 | N/A | 800.14 ± 0.00 |
| mixed | 10 | prefill_first | no | 1 | 0.00 ± 0.00 | 24.47 ± 0.00 | 49.12 ± 0.00 | 1249.91 ± 0.00 | N/A | 943.98 ± 0.00 |
| mixed | 20 | prefill_first | no | 1 | 0.00 ± 0.00 | 27.43 ± 0.00 | 53.09 ± 0.00 | 2505.91 ± 0.00 | N/A | 1332.82 ± 0.00 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | no | 18.10 ± 0.00 | 47.48 ± 0.00 | N/A | N/A |
| mixed | 5 | prefill_first | no | 20.47 ± 0.00 | 54.40 ± 0.00 | N/A | N/A |
| mixed | 10 | prefill_first | no | 30.59 ± 0.00 | 59.83 ± 0.00 | N/A | N/A |
| mixed | 20 | prefill_first | no | 40.35 ± 0.00 | 69.01 ± 0.00 | N/A | N/A |
