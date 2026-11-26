# Benchmark Evaluation Summary

All five sanity runs passed instrumentation audit. The archived 64-token check found 10/10 exact matches with prefill-first for every quota value and 7/10 for decode-first. A second run reproduced the same three differences. In a serial diagnostic with no overlapping requests, prefill-first and decode-first matched 10/10. In a concurrent diagnostic allowing 1,024 tokens for all ten prompts, nine final answers agreed in meaning. Decode-first exhausted the budget without a final answer on the remaining prompt. Decode-first was retained in the formal performance comparison.

## 1. Audit Status
- **Runs discovered**: 5
- **Valid runs**: 5
- **Total errors**: 0
- **Total warnings**: 5

### Audit Warnings
- Group `sanity/rps=10.0/prefill_first/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `sanity/rps=10.0/quota_k1/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `sanity/rps=10.0/quota_k2/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `sanity/rps=10.0/quota_k4/inst=True`: Only 1 valid runs in group (< 3 repeats)
- Group `sanity/rps=10.0/decode_first/inst=True`: Only 1 valid runs in group (< 3 repeats)

## 2. Core Aggregated Metrics (`mean ± std`)

| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sanity | 10 | prefill_first | yes | 1 | 0.00 ± 0.00 | 12.87 ± 0.00 | 16.40 ± 0.00 | 558.16 ± 0.00 | 11.31 ± 0.00 | 254.57 ± 0.00 |
| sanity | 10 | quota_k1 | yes | 1 | 0.00 ± 0.00 | 15.34 ± 0.00 | 19.70 ± 0.00 | 551.26 ± 0.00 | 10.45 ± 0.00 | 269.28 ± 0.00 |
| sanity | 10 | quota_k2 | yes | 1 | 0.00 ± 0.00 | 14.22 ± 0.00 | 16.86 ± 0.00 | 558.62 ± 0.00 | 10.23 ± 0.00 | 251.12 ± 0.00 |
| sanity | 10 | quota_k4 | yes | 1 | 0.00 ± 0.00 | 13.01 ± 0.00 | 15.56 ± 0.00 | 552.09 ± 0.00 | 9.53 ± 0.00 | 260.58 ± 0.00 |
| sanity | 10 | decode_first | yes | 1 | 0.00 ± 0.00 | 120.97 ± 0.00 | 219.56 ± 0.00 | 494.22 ± 0.00 | 7.13 ± 0.00 | 433.63 ± 0.00 |
