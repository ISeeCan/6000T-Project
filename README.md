# DSAA 6000T Team-11: Evaluating Quota-Based Prefill–Decode Scheduling in Mini-SGLang

## 1. Project Overview

This repository evaluates **prefill–decode phase scheduling policies** in **Mini-SGLang** (pinned upstream commit `9a91cfafe`) on a single NVIDIA RTX 5080 (16 GB VRAM, default model `Qwen/Qwen3-0.6B`).

- **Motivation**: Mini-SGLang's default `prefill_first` scheduler prioritizes newly arrived prefill work, which can preempt active decode batches and cause noticeable inter-token stalls.
- **Policies Evaluated**: `prefill_first` (baseline), `quota` (`K ∈ {1, 2, 4}`, allowing up to `K` consecutive prefill steps before scheduling one decode step), and `decode_first` (reference).
- **Workloads**: `Short` and `Mixed` (short + long inputs) replayed from identical frozen request traces under matched server settings, repeated `>= 3` times per configuration, together with an instrumentation overhead check.

> For applying the Mini-SGLang scheduler and instrumentation patch (`9a91cfafe`), see [patches/README.md](./patches/README.md). For server CLI flags, `server_metrics.jsonl` schemas, and team integration conventions, see [README-TEAM.md](./README-TEAM.md).

---

## 2. Benchmark Module (`benchmark/`) Usage

Run all commands from the repository root (`6000T-Project/`).

### Dependencies

- **GPU-host trace generation, replay, matrix execution, and analysis**: Python 3.12+ standard library only (exact prompt token counting reuses `transformers` already installed in the server environment).
- **Offline plotting**: `matplotlib`.
- **Local mock server and web console**: `fastapi`, `uvicorn`.

### Local Web Console

```bash
python -m benchmark.web_ui --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in a local browser. The four tabs follow the workflow order: **Trace Generator → Matrix Config & Runner (includes a local Mock preset) → Audit & Metrics → Plots Gallery**.

### CLI Workflow

```bash
# 1. Generate a frozen trace (default --seed 11)
python -m benchmark.generate_traces \
  --workload mixed --arrival-rate-rps 2.0 --duration-s 60 \
  --tokenizer-path Qwen/Qwen3-0.6B \
  --output experiments/traces/mixed_rps2.0.jsonl

# 2. Run an experiment matrix (supports --resume, --dry-run, --only-workload, --only-policy)
python -m benchmark.run_matrix --config experiments/configs/<matrix>.json --resume

# Or run a single benchmark against an already-running server
python -m benchmark.run_benchmark \
  --base-url http://127.0.0.1:1919 \
  --trace experiments/traces/mixed_rps2.0.jsonl \
  --warmup-trace experiments/traces/warmup.jsonl \
  --output-dir experiments/runs/<run_id> \
  --policy quota --quota-k 2 --instrumented

# 3. Audit runs and aggregate metrics
python -m benchmark.analyze --runs-dir experiments/runs --output-dir experiments/analysis --strict

# 4. Generate plots
python -m benchmark.plot_results --analysis-dir experiments/analysis --output-dir experiments/analysis/plots

# 5. Optional: extract measured-window scheduler_step time series and joint SLO Goodput
python -m benchmark.analyze_steps --runs-dir experiments/runs --output-dir experiments/steps --plots-dir experiments/steps/plots
```

Run local unit tests (no GPU required):

```bash
python -m unittest discover -s benchmark/tests -t . -v
```

---

## 3. Inputs and Outputs

| Role | Path | Description |
| :--- | :--- | :--- |
| **Input** | `experiments/traces/*.jsonl` (+ `.meta.json`) | Frozen request traces (arrival offsets, unique-prefix prompts, target input lengths, sampled `max_tokens`) and SHA-256 sidecar metadata |
| **Input** | `experiments/configs/*.json` | Matrix specification (server command, fixed server config, workloads, policies, repeat count, overhead check) |
| **Input** | `<run_dir>/server_metrics.jsonl` | Server-side instrumentation log (`run_header`, `request_summary`, `scheduler_step`) written via `--metrics-output` |
| **Output** | `experiments/runs/<run_id>/` | Per-run raw artifacts: `metadata.json`, `client_results.jsonl`, `server_metrics.jsonl`, `server.log` |
| **Output** | `experiments/analysis/` | Aggregated outputs: `audit_report.json`, `per_run_metrics.csv`, `aggregated_metrics.csv`, `overhead_summary.csv`, `summary.md`, `plots/*.png` |
| **Output** | `experiments/steps/` | Optional step-level diagnostics (`analyze_steps.py`): `step_diagnostics_{per_run,summary}.csv`, `goodput_summary.csv`, `step_timeseries_*.csv`, `plots/*.png` |

---

## 4. Evaluation Metrics

Formal configurations are aggregated across repeats as `Mean ± Std`.

| Metric | Source | Better | Definition |
| :--- | :--- | :--- | :--- |
| **Client TTFT** (Mean / P50 / P95, ms) | Client | Lower | Time from before initiating the HTTP request to receiving the first non-terminal token chunk |
| **Server P95 Max Token Gap** (ms) | Server | Lower | **Primary stall metric**: 95th percentile across completed requests of each request's maximum inter-token gap (`max_token_gap_ms`, server monotonic clock); also stratified into `short` vs. `long` on `Mixed` workloads |
| **Output Throughput** (tok/s) | Client (cross-checked with server) | Higher | Total output tokens across completed requests divided by the observed window (`max(t_finish) - min(t_send)`) |
| **Completion Latency** (Mean / P50 / P95, ms) | Client | Lower | End-to-end request duration from dispatch to completion |
| **Failure / Timeout Rate** (%) | Client | Lower | Share of requests ending in timeout, HTTP error, or stream error |
| **Instrumentation Overhead** (%) | Paired `inst` / `noinst` | Closer to 0% | `(Metric_inst - Metric_noinst) / Metric_noinst * 100%` at matched configuration |
| **Scheduler Diagnostics** | Server (P1) | Diagnostic | `prefill_step_ratio` and `max_consecutive_prefills` for verifying phase-selection behavior |

---

## 5. Notes & Conventions

- **Trace generation & prefix isolation**: Requests are replayed open-loop according to their scheduled offsets. Each generated prompt starts with a unique nonce prefix to avoid unintended RadixCache sharing across requests, and total sequence lengths are bounded by `max_seq_len_override - 32`. Passing `--tokenizer-path` produces exact model token counts (recommended for formal GPU runs); omitting it uses an offline approximation intended for local testing.
- **Client–server join & auditing**: The client records `server_uid` from streaming SSE `cmpl-{uid}` IDs to join against `server_metrics.jsonl`. `analyze.py --strict` checks metadata vs. `run_header` consistency, 100% `uid` join coverage, matching token counts, shared `trace_sha256` across policies within a group, RadixCache hit bounds (`cached_tokens <= 8`), and flags groups with fewer than 3 repeats as warnings.
- **Metric separation**: `client_max_chunk_gap_ms` is logged as a client-side diagnostic only and is kept separate from server-measured `max_token_gap_ms`.
- **Run isolation**: `run_matrix.py` restarts the server between every policy, arrival rate, instrumentation mode, and repetition so KV cache state and server `uid` counters start clean.
- **Mock server scope**: `benchmark.mock_server` and `experiments/mock_demo_runs/` (git-ignored) are for local end-to-end pipeline verification without a GPU and do not represent real GPU performance.
