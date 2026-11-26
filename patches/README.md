# Quota-based prefill/decode scheduling

This patch applies to Mini-SGLang at upstream commit `9a91cfafe754aa85daee49998176275667eb58f2`. From the team repository root, use the following commands for a fresh upstream checkout.

```bash
git clone https://github.com/sgl-project/mini-sglang.git mini-sglang
git -C mini-sglang checkout --detach 9a91cfafe754aa85daee49998176275667eb58f2
git -C mini-sglang apply --check ../patches/quota-scheduler.patch
git -C mini-sglang apply ../patches/quota-scheduler.patch
```

Append the policy flags to the team's existing Mini-SGLang launch command.

| Configuration | Flags |
| --- | --- |
| Prefill-first (default) | `--schedule-policy prefill_first` |
| Quota | `--schedule-policy quota --prefill-quota K` (K = 1, 2, or 4) |
| Decode-first | `--schedule-policy decode_first` |

Quota counts successful prefill batches while decode is runnable. At K it prefers decode. The counter resets after a decode batch or when no decode is runnable. If the preferred phase cannot produce a batch, the scheduler falls back to the other phase.

The benchmark enables schema v1 metrics with `--metrics-output <absolute-run-directory>/server_metrics.jsonl`. Its analyzer uses `run_header` to check the active configuration, `request_summary` to match streaming UIDs and compute inter-token gaps, and `scheduler_step` to inspect phase selection, quota counts, and fallback. Omit the flag for runs with instrumentation disabled. Set the matrix `output_root` to an absolute path when the runner and server use different working directories.

## Overlap cancellation fix

In the original Mixed 20 req/s decode-first runs, a client timeout could free a request while an overlapping GPU batch still held the request. Processing that batch could then unlock the same RadixCache reference again. The supplementary patch removes canceled requests from future scheduling and defers resource release until the outstanding batch completes.

Apply the supplementary patch after `quota-scheduler.patch` in the Mini-SGLang checkout used to replay the affected runs.

```bash
git -C mini-sglang apply --check ../patches/overlap-cancel-fix.patch
git -C mini-sglang apply ../patches/overlap-cancel-fix.patch
PYTHONPATH="$PWD/mini-sglang/python" python patches/tests/check_overlap_cancel.py
PYTHONPATH="$PWD/mini-sglang/python" python -m benchmark.run_matrix \
  --config experiments/configs/formal_5080_cancel_rerun.json --resume
```

The rerun configuration keeps overlap enabled and the original 120-second request timeout. The [formal archive](../experiments/formal_5080_analysis/summary.md) combines the 90 unaffected original runs with these three reruns. Its [provenance manifest](../experiments/formal_5080_analysis/run_provenance.json) records both patches and the replaced run IDs.
