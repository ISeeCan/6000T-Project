# RTX 5080 Stage-4 results

These results use the Stage-4 tooling at `22ca33c`, Qwen3-0.6B, and Mini-SGLang upstream `9a91cfafe` with both [team patches](../../patches/README.md). The additional GPU runs used the original 120 s request timeout, FlashInfer, page size 1, RadixCache, and overlap scheduling. All 44 additional GPU runs passed strict audit with no request errors or timeouts. The eight single-repeat probe entries have the expected repeat-count warnings.

## A1 · Formal-run scheduling and goodput

We used the 93-run formal archive with its three repaired decode-first runs. The [step analysis](../formal_5080_steps/) covers 90 instrumented runs. The three uninstrumented overhead runs supply TTFT-only SLO results. Joint SLO attainment counts all scheduled measured requests in the denominator. A request must complete with TTFT at most 200 ms and maximum token gap at most 50 ms. Joint SLO goodput is the number of requests satisfying both conditions per second of measured run time.

In Mixed at 20 req/s, the mean per-run median decode batch size was 16.0 for prefill-first and 2.0 for decode-first. The mean prefill queue length was 0.20 and 618.34 respectively. Joint attainment was 62.2% for prefill-first, 100% for Quota K=1 and K=2, 88.1% for K=4, and 0.08% for decode-first.

- [Decode batch size over time](../formal_5080_steps/plots/decode_batch_size_mixed_rps20.png)
- [Prefill queue and running decode requests](../formal_5080_steps/plots/queue_dynamics_mixed_rps20.png)
- [Joint SLO goodput](../formal_5080_steps/plots/goodput_mixed.png)

## A2 · Saturation probe and independent confirmation

The [probe](../saturation_probe_5080_analysis/) used one run per policy and rate at 25, 30, 35, and 40 req/s. It showed a throughput plateau near 3.35–3.43k token/s from 30 onward. We used the same frozen trace at each rate for both policies and ran a separate [confirmation matrix](../configs/saturation_confirmation_5080.json) with three new runs per policy at 25 and 30 req/s. The probe runs are excluded from the confirmation means.

| Arrival rate | Policy | P95 TTFT | P95 maximum token gap | Joint attainment | Joint goodput |
| --- | --- | ---: | ---: | ---: | ---: |
| 25 req/s | Prefill-first | 357 ms | 121.1 ms | 39.6% | 9.73 req/s |
| 25 req/s | Quota K=1 | 359 ms | 23.5 ms | 80.3% | 19.70 req/s |
| 30 req/s | Prefill-first | 8.04 s | 81.7 ms | 3.7% | 0.96 req/s |
| 30 req/s | Quota K=1 | 7.97 s | 23.0 ms | 8.5% | 2.22 req/s |

These are means over three runs. The queueing and SLO boundary is between the tested 25 and 30 req/s tiers. At 30 req/s, K=1 still limits token gaps once generation starts, while admission delay dominates the joint SLO. The probe places 35 and 40 req/s on the apparent plateau. Those points have one measurement each.

[Comparison CSV](saturation_comparison.csv) · [Comparison figure](saturation_comparison.png) · [Confirmation audit](../saturation_confirmation_5080_analysis/audit_report.json) · [Confirmation step analysis](../saturation_confirmation_5080_steps/)

## A3 · Prefill chunk ablation

Both new chunk settings used the same Mixed 20 req/s and warmup traces as the formal chunk-512 experiment. Each new group ran three times. The per-run means below compare Quota K=1 with prefill-first.

| Prefill budget | Prefill-first P95 maximum token gap | K=1 P95 maximum token gap | K=1 gap reduction | Prefill-first → K=1 P95 TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 167.8 ms | 18.2 ms | 89.2% | 111.8 → 165.0 ms |
| 512 | 100.4 ms | 21.9 ms | 78.2% | 55.1 → 73.8 ms |
| 2048 | 63.7 ms | 39.2 ms | 38.5% | 42.9 → 45.5 ms |

With a smaller budget, a long prompt can take more prefill steps. Quota can let decode run between those steps. The larger budget often completes a prompt in fewer prefill steps, which reduces those opportunities. This interpretation fits the measured gap reductions. All twelve chunk–policy combinations had zero failures and output throughput near 2,505 token/s.

[All four policies and three budgets](chunk_comparison.csv) · [Comparison figure](chunk_comparison.png) · [Chunk 256 audit](../chunk256_5080_analysis/audit_report.json) · [Chunk 2048 audit](../chunk2048_5080_analysis/audit_report.json)

## Reproduction

Use the commands in [Stage 4 of TODO.md](../../TODO.md#2-stage-4-follow-up-runs--diagnostics-pre-presentation-priority). To regenerate the combined CSVs and figures from the archived aggregates, run the following from the repository root in an environment with Matplotlib.

```bash
python experiments/stage4_5080_summary/generate_comparison.py
```

Raw GPU run directories remain on the experiment host.
