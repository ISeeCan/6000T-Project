# RTX 5080 pilot

This pilot replays the same Mixed traces at 2, 5, 10, and 20 requests/s. The four uninstrumented upstream `prefill_first` runs calibrate the load. The eight instrumented runs compare `prefill_first` and `quota K=2` on the patched server. Each configuration ran once.

## Environment

- Ubuntu 24.04 on WSL2, NVIDIA GeForce RTX 5080 16 GB, driver 610.74.
- Team code at `bc0916ab459069bd92feec91deba40e198586a3e`. Mini-SGLang upstream at `9a91cfafe754aa85daee49998176275667eb58f2`. The comparison uses the checked-in [scheduler patch](../../patches/quota-scheduler.patch).
- Python 3.12.3, PyTorch 2.9.1+cu130, FlashInfer 0.7.5, Transformers 4.57.3, ModelScope 1.40.3, Ninja 1.13.2. CUDA toolkit 13.5 was on the replay-time PATH. See [the original environment snapshot](../../a-first-run/environment/) for the initial setup.
- Qwen/Qwen3-0.6B, bfloat16. The cached `model.safetensors` used in the runs had SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
- FlashInfer with page size 1, 32,768 KV cache pages, 512 prefill tokens per step, 32 running requests, sequence limit 2,048, RadixCache, overlap enabled. The automatic TRT-LLM backend forced page size 64 on this host, which caused a 224 GiB KV cache allocation attempt with 32,768 pages.

## Replay

Prepare an upstream checkout and a separate patched checkout using [the patch instructions](../../patches/README.md). Activate the GPU environment, check that `ninja` and `nvcc` are on PATH, and set `MINISGL_UPSTREAM` and `MINISGL_PATCHED` to the absolute checkout paths. Run the following from the team repository root:

```bash
PYTHONPATH="$MINISGL_UPSTREAM/python" python -m benchmark.run_matrix \
  --config experiments/configs/pilot_5080_baseline.json --resume

PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/pilot_5080.json --resume

python -m benchmark.analyze --runs-dir experiments/pilot_5080_runs \
  --output-dir experiments/pilot_5080_analysis --strict

python -m benchmark.plot_results --analysis-dir experiments/pilot_5080_analysis \
  --output-dir experiments/pilot_5080_analysis/plots
```

The archived traces were generated with seed 11 and exact token counting from the cached model tokenizer. The checked-in configurations resolve the model through ModelScope. To reuse a specific local snapshot, copy the configurations, point `model_path` at that snapshot, and remove only `--model-source` and its `modelscope` value from `extra_server_args`. Use fresh output directories when changing the model or runtime settings.

## Results

The [baseline audit](baseline/audit_report.json) accepted four runs and 2,192 measured requests. The [comparison audit](comparison/audit_report.json) accepted eight runs and 4,384 measured requests with zero request failures and 100% client/server UID coverage. Its eight warnings correspond to the single pilot repetition per configuration. The run directories referenced in the audit JSON are the original replay output locations. Raw per-request and scheduler logs are available from the GPU host.

At 20 requests/s, `quota K=2` reduced service-side P95 maximum token gap from 101.31 ms to 35.42 ms. Client P95 TTFT rose from 54.22 ms to 63.20 ms, and output throughput stayed near 2,506 tokens/s. The formal experiment will measure run-to-run variation and instrumentation overhead.

- [Baseline summary](baseline/summary.md) and [per-run metrics](baseline/per_run_metrics.csv)
- [Comparison summary](comparison/summary.md) and [per-run metrics](comparison/per_run_metrics.csv)
- [Latency curves](plots/latency_vs_rps_mixed.png), [high-load comparison](plots/high_load_comparison_mixed.png), [trade-off](plots/tradeoff_mixed.png), and [scheduler diagnostics](plots/scheduler_diagnostics_mixed.png)
