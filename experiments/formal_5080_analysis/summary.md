# Benchmark Evaluation Summary

This archive combines 90 runs from the original RTX 5080 matrix with three reruns of Mixed at 20 req/s under `decode_first`. The reruns used the same frozen trace, overlap setting, and 120-second timeout, with the [overlap cancellation fix](../../patches/overlap-cancel-fix.patch) applied. See [run provenance](run_provenance.json) and the [replay instructions](../../patches/README.md#overlap-cancellation-fix).

Across the three repaired runs, 1,813 of 3,594 measured requests timed out (50.4%). All completed requests had matching server records. Latency and token-gap statistics below describe completed requests. Review the failure rate alongside those metrics. The 93-run audit passed with zero errors and warnings. Raw runs are retained on the GPU host.

## 1. Audit Status
- **Runs discovered**: 93
- **Valid runs**: 93
- **Total errors**: 0
- **Total warnings**: 0

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | yes | 3 | 0.00 ± 0.00 | 20.52 ± 0.41 | 44.12 ± 0.87 | 239.11 ± 0.04 | 34.13 ± 1.53 | 727.79 ± 33.66 |
| mixed | 2 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 21.53 ± 0.27 | 49.58 ± 0.76 | 238.99 ± 0.05 | 17.72 ± 0.32 | 715.85 ± 16.53 |
| mixed | 2 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 20.94 ± 0.37 | 46.63 ± 0.49 | 238.97 ± 0.05 | 26.90 ± 0.35 | 725.35 ± 12.59 |
| mixed | 2 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 20.56 ± 0.70 | 43.51 ± 1.31 | 238.93 ± 0.10 | 33.61 ± 1.20 | 747.73 ± 21.46 |
| mixed | 2 | decode_first | yes | 3 | 0.00 ± 0.00 | 252.18 ± 13.03 | 669.71 ± 44.15 | 238.18 ± 0.03 | 8.10 ± 0.23 | 1212.10 ± 57.17 |
| mixed | 10 | prefill_first | yes | 3 | 0.00 ± 0.00 | 23.34 ± 0.25 | 47.26 ± 0.51 | 1249.47 ± 0.47 | 65.31 ± 1.46 | 950.95 ± 1.72 |
| mixed | 10 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 27.09 ± 0.43 | 58.40 ± 0.69 | 1249.36 ± 0.15 | 20.08 ± 0.04 | 977.27 ± 10.41 |
| mixed | 10 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 25.15 ± 0.18 | 53.14 ± 0.57 | 1248.99 ± 0.28 | 29.69 ± 0.28 | 958.88 ± 2.35 |
| mixed | 10 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 23.86 ± 0.16 | 48.47 ± 0.49 | 1248.92 ± 0.29 | 47.79 ± 1.31 | 960.28 ± 11.38 |
| mixed | 10 | decode_first | yes | 3 | 0.00 ± 0.00 | 33422.20 ± 559.12 | 65536.63 ± 877.84 | 585.23 ± 4.20 | 8.55 ± 0.10 | 65938.52 ± 903.68 |
| mixed | 20 | prefill_first | yes | 3 | 0.00 ± 0.00 | 27.79 ± 0.31 | 55.06 ± 0.86 | 2504.63 ± 0.96 | 100.35 ± 2.05 | 1363.59 ± 9.61 |
| mixed | 20 | prefill_first | no | 3 | 0.00 ± 0.00 | 28.37 ± 0.25 | 55.69 ± 1.06 | 2504.85 ± 0.61 | N/A | 1402.13 ± 9.24 |
| mixed | 20 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 31.65 ± 1.44 | 73.79 ± 4.05 | 2506.62 ± 1.37 | 21.89 ± 1.07 | 1326.60 ± 39.59 |
| mixed | 20 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 29.22 ± 0.17 | 61.37 ± 0.39 | 2507.16 ± 0.17 | 31.43 ± 0.51 | 1352.28 ± 33.16 |
| mixed | 20 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 27.32 ± 1.59 | 56.07 ± 5.04 | 2506.87 ± 0.33 | 52.12 ± 0.53 | 1334.07 ± 37.18 |
| mixed | 20 | decode_first | yes | 3 | 50.45 ± 4.29 | 63597.27 ± 382.24 | 113368.95 ± 1329.37 | 484.18 ± 1.28 | 9.72 ± 0.15 | 113945.43 ± 1140.48 |
| short | 2 | prefill_first | yes | 3 | 0.00 ± 0.00 | 13.77 ± 0.14 | 18.08 ± 0.07 | 235.06 ± 0.13 | 10.07 ± 0.36 | 720.43 ± 0.57 |
| short | 2 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 13.69 ± 0.02 | 18.14 ± 0.17 | 234.94 ± 0.06 | 9.59 ± 0.18 | 703.28 ± 13.38 |
| short | 2 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 13.83 ± 0.13 | 18.45 ± 0.17 | 235.05 ± 0.09 | 9.93 ± 0.32 | 715.42 ± 8.75 |
| short | 2 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 14.11 ± 0.32 | 18.84 ± 0.77 | 235.02 ± 0.05 | 10.33 ± 0.30 | 714.54 ± 7.11 |
| short | 2 | decode_first | yes | 3 | 0.00 ± 0.00 | 203.88 ± 5.74 | 576.18 ± 24.36 | 235.08 ± 0.06 | 8.34 ± 0.07 | 1090.61 ± 12.35 |
| short | 10 | prefill_first | yes | 3 | 0.00 ± 0.00 | 14.99 ± 0.11 | 19.17 ± 0.03 | 1284.82 ± 0.20 | 14.89 ± 0.27 | 802.58 ± 2.89 |
| short | 10 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 14.67 ± 0.10 | 18.75 ± 0.05 | 1285.03 ± 0.09 | 12.51 ± 0.48 | 801.00 ± 4.11 |
| short | 10 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 14.76 ± 0.21 | 18.82 ± 0.13 | 1284.98 ± 0.16 | 14.82 ± 0.32 | 798.25 ± 1.69 |
| short | 10 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 15.02 ± 0.04 | 19.08 ± 0.03 | 1284.83 ± 0.07 | 15.03 ± 0.35 | 799.46 ± 2.31 |
| short | 10 | decode_first | yes | 3 | 0.00 ± 0.00 | 6203.37 ± 2.09 | 12200.25 ± 113.08 | 1050.57 ± 0.79 | 8.60 ± 0.17 | 12762.35 ± 65.10 |
| short | 20 | prefill_first | yes | 3 | 0.00 ± 0.00 | 15.63 ± 0.06 | 20.64 ± 0.20 | 2407.72 ± 0.34 | 21.94 ± 0.61 | 899.16 ± 2.12 |
| short | 20 | quota_k1 | yes | 3 | 0.00 ± 0.00 | 15.52 ± 0.13 | 20.31 ± 0.45 | 2407.95 ± 0.34 | 13.74 ± 0.08 | 892.30 ± 1.92 |
| short | 20 | quota_k2 | yes | 3 | 0.00 ± 0.00 | 15.68 ± 0.02 | 20.34 ± 0.06 | 2407.49 ± 0.32 | 18.17 ± 0.45 | 898.80 ± 2.80 |
| short | 20 | quota_k4 | yes | 3 | 0.00 ± 0.00 | 15.62 ± 0.12 | 20.56 ± 0.37 | 2407.19 ± 0.69 | 21.43 ± 1.23 | 897.11 ± 5.33 |
| short | 20 | decode_first | yes | 3 | 0.00 ± 0.00 | 41116.19 ± 516.21 | 77472.81 ± 918.34 | 1029.44 ± 7.24 | 8.75 ± 0.01 | 77972.01 ± 930.40 |

## 3. Mixed Short vs. Long Stratification

| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| mixed | 2 | prefill_first | yes | 17.59 ± 0.63 | 47.00 ± 1.02 | 34.66 ± 1.68 | 32.03 ± 0.49 |
| mixed | 2 | quota_k1 | yes | 17.47 ± 0.43 | 52.18 ± 1.02 | 17.67 ± 0.28 | 17.43 ± 0.67 |
| mixed | 2 | quota_k2 | yes | 17.32 ± 0.51 | 49.46 ± 0.91 | 27.13 ± 0.73 | 27.02 ± 0.52 |
| mixed | 2 | quota_k4 | yes | 17.79 ± 0.83 | 46.12 ± 1.18 | 33.66 ± 1.48 | 33.11 ± 1.32 |
| mixed | 2 | decode_first | yes | 574.46 ± 15.00 | 881.59 ± 60.48 | 8.13 ± 0.30 | 7.94 ± 0.05 |
| mixed | 10 | prefill_first | yes | 27.92 ± 1.06 | 53.29 ± 1.43 | 65.55 ± 1.58 | 62.32 ± 4.49 |
| mixed | 10 | quota_k1 | yes | 38.25 ± 2.29 | 72.64 ± 2.83 | 20.06 ± 0.04 | 20.18 ± 0.19 |
| mixed | 10 | quota_k2 | yes | 31.63 ± 0.66 | 62.83 ± 2.34 | 29.54 ± 0.23 | 30.27 ± 0.65 |
| mixed | 10 | quota_k4 | yes | 29.43 ± 0.89 | 60.21 ± 1.06 | 47.77 ± 1.33 | 48.78 ± 3.25 |
| mixed | 10 | decode_first | yes | 64232.90 ± 1006.24 | 66240.72 ± 929.48 | 8.50 ± 0.15 | 8.53 ± 0.02 |
| mixed | 20 | prefill_first | yes | 40.91 ± 0.37 | 72.31 ± 0.93 | 100.35 ± 2.05 | 108.55 ± 3.22 |
| mixed | 20 | prefill_first | no | 41.77 ± 1.20 | 73.05 ± 0.90 | N/A | N/A |
| mixed | 20 | quota_k1 | yes | 51.88 ± 3.49 | 97.62 ± 8.22 | 21.89 ± 1.07 | 21.96 ± 1.05 |
| mixed | 20 | quota_k2 | yes | 45.84 ± 0.94 | 82.56 ± 0.91 | 31.12 ± 0.78 | 31.49 ± 0.50 |
| mixed | 20 | quota_k4 | yes | 40.23 ± 4.65 | 77.02 ± 3.86 | 52.09 ± 0.49 | 52.06 ± 0.50 |
| mixed | 20 | decode_first | yes | 113221.11 ± 2228.00 | 112633.07 ± 154.93 | 9.70 ± 0.18 | 9.76 ± 0.11 |
| short | 2 | prefill_first | yes | 18.08 ± 0.07 | N/A | 10.07 ± 0.36 | N/A |
| short | 2 | quota_k1 | yes | 18.14 ± 0.17 | N/A | 9.59 ± 0.18 | N/A |
| short | 2 | quota_k2 | yes | 18.45 ± 0.17 | N/A | 9.93 ± 0.32 | N/A |
| short | 2 | quota_k4 | yes | 18.84 ± 0.77 | N/A | 10.33 ± 0.30 | N/A |
| short | 2 | decode_first | yes | 576.18 ± 24.36 | N/A | 8.34 ± 0.07 | N/A |
| short | 10 | prefill_first | yes | 19.17 ± 0.03 | N/A | 14.89 ± 0.27 | N/A |
| short | 10 | quota_k1 | yes | 18.75 ± 0.05 | N/A | 12.51 ± 0.48 | N/A |
| short | 10 | quota_k2 | yes | 18.82 ± 0.13 | N/A | 14.82 ± 0.32 | N/A |
| short | 10 | quota_k4 | yes | 19.08 ± 0.03 | N/A | 15.03 ± 0.35 | N/A |
| short | 10 | decode_first | yes | 12200.25 ± 113.08 | N/A | 8.60 ± 0.17 | N/A |
| short | 20 | prefill_first | yes | 20.64 ± 0.20 | N/A | 21.94 ± 0.61 | N/A |
| short | 20 | quota_k1 | yes | 20.31 ± 0.45 | N/A | 13.74 ± 0.08 | N/A |
| short | 20 | quota_k2 | yes | 20.34 ± 0.06 | N/A | 18.17 ± 0.45 | N/A |
| short | 20 | quota_k4 | yes | 20.56 ± 0.37 | N/A | 21.43 ± 1.23 | N/A |
| short | 20 | decode_first | yes | 77472.81 ± 918.34 | N/A | 8.75 ± 0.01 | N/A |

## 4. Instrumentation Overhead (`(inst - noinst) / noinst * 100%`)

| Workload | RPS | Policy | TTFT Mean Delta (%) | TTFT P95 Delta (%) | Throughput Delta (%) | Completion Mean Delta (%) | Completion P95 Delta (%) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| mixed | 20 | prefill_first | -2.04% | -1.12% | -0.01% | -1.99% | -2.75% |
