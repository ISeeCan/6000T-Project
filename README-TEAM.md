# DSAA 6000T Team-11: Interface & Experiment Specification

This document specifies the shared interfaces, data schemas, and experimental conventions across the **inference server (Mini-SGLang + scheduler & instrumentation)**, **experiment execution & archival**, and **evaluation pipeline (Benchmark & Analysis)**. Parameter names and schema fields are open to adjustment if a cleaner implementation emerges during development.

---

## 1. Repository Layout

To avoid overlapping edits during parallel development, modules are organized by function:

```text
6000T-Project/
├── README.md             # Project overview and benchmark module usage
├── README-TEAM.md        # Shared interface and experiment specification (this file)
├── a-first-run/          # Initial environment snapshot and single-request smoke records
├── patches/              # Scheduler & instrumentation patch for Mini-SGLang @ 9a91cfafe
├── benchmark/            # Trace generation, async replay client, local mock, analysis & plotting
└── experiments/
    ├── configs/          # Experiment matrix JSON specifications
    ├── traces/           # Frozen input traces shared across all policies
    └── runs/             # Raw outputs archived from formal experiment runs
```

> Note: Upstream Mini-SGLang (`9a91cfafe754aa85daee49998176275667eb58f2`) is checked out locally and patched via `patches/quota-scheduler.patch` (see `patches/README.md`). Model weights, virtual environments, local mock demo outputs, and large temporary caches are excluded via `.gitignore`.

---

## 2. Experimental Baseline & Controlled Variables

- **Pinned Upstream Commit**: `sgl-project/mini-sglang` @ `9a91cfafe754aa85daee49998176275667eb58f2`
- **Hardware & Default Model**: Single NVIDIA RTX 5080 (16 GB VRAM), `Qwen/Qwen3-0.6B` (`bfloat16`). If baseline calibration shows severe small-model underutilization, scaling to `Qwen3-1.7B` or `Qwen3-4B` (same Qwen3 tokenizer family) can be evaluated based on pilot data.
- **Scheduling Policies (5 Configurations)**:
  - `prefill_first` (unmodified baseline)
  - `quota` with `K ∈ {1, 2, 4}`
  - `decode_first` (reference policy)
- **Fixed Variables Across Policies**: Model weights and dtype, chunk size (`--max-prefill-length`), `--max-running-requests`, `--max-seq-len-override`, `--num-pages`, `--cache-type`, and overlap scheduling setting (`MINISGL_DISABLE_OVERLAP_SCHEDULING`, default enabled).
- **Run Isolation**: Restart the server process between every policy, arrival rate, instrumentation mode, and repetition (`rep 1/2/3`) to reset RadixCache state and server `uid` counters. Execute the same warm-up trace prior to each measured trace replay.

---

## 3. Expected Server & Scheduler Interfaces

The benchmark client communicates via Mini-SGLang's existing streaming endpoint `POST /v1/chat/completions` (`stream=true`) and requires **no modifications to the frontend HTTP API**. To support policy switching and server-side token-gap evaluation, the evaluation pipeline expects the following CLI flags and JSONL instrumentation output.

### 3.1 Server CLI Flags

Configured in `python/minisgl/server/args.py` and `SchedulerConfig`:

| Flag | Type / Allowed Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `--schedule-policy` | `prefill_first` \| `quota` \| `decode_first` | `prefill_first` | Phase-selection policy (string enum for extensibility) |
| `--prefill-quota` | `int` (`>= 1`) | `None` | Required and active only when `--schedule-policy quota` (`K ∈ {1, 2, 4}`); missing or invalid values (`< 1`) fail fast at startup |
| `--metrics-output` | `str` (file path) | `None` | Path for server-side JSONL metrics; when omitted, instrumentation is disabled (used for overhead check) |

Quota policy semantics (aligned with the Proposal):
- When both prefill and decode work are runnable, allow at most `K` consecutive prefill batches before selecting one decode batch.
- Reset the consecutive-prefill counter after a decode batch executes or whenever no decode work is runnable.
- If the preferred phase cannot actually schedule a batch (e.g., `prefill_manager.schedule_next_batch(...)` returns `None`), fall back to the other phase without incrementing the consecutive-prefill counter.

### 3.2 Request ID Correlation

In Mini-SGLang (`9a91cfa`, `api_server.py`), streaming responses from `/v1/chat/completions` already emit `"id": "cmpl-{uid}"` in every SSE chunk, where integer `uid` matches `Req.uid` inside `Scheduler`.
- The client extracts and stores `server_uid` (`int`) from the first SSE chunk.
- Server instrumentation records the same integer `uid`.
- Offline analysis joins records on `client.server_uid == server.uid`, which also automatically excludes warm-up requests from measured server metrics.

### 3.3 Server Metrics Schema (`--metrics-output <path>`, JSONL)

Fields are prioritized into **P0** (required for primary metrics and config verification) and **P1** (scheduler phase/queue diagnostics aligned with the Proposal).

#### (1) `run_header` (P0 — line 1, emitted once at startup)
Captures the actual active server configuration so offline validation can catch any mismatch between client metadata and server arguments:

```json
{
  "event": "run_header",
  "schema_version": 1,
  "model_path": "Qwen/Qwen3-0.6B",
  "schedule_policy": "quota",
  "prefill_quota": 2,
  "policy_params": {"prefill_quota": 2},
  "max_extend_tokens": 512,
  "max_running_req": 32,
  "max_seq_len_override": 2048,
  "num_page_override": 16384,
  "cache_type": "radix",
  "overlap_scheduling": true
}
```

> For non-quota policies, set `"prefill_quota": null` and `"policy_params": {}`.

#### (2) `request_summary` (emitted once per finished or aborted request)
- **P0 fields**: `event`, `uid`, `status` (`"finished"` | `"aborted"`), `input_tokens`, `output_tokens`, `max_token_gap_ms`, `mean_token_gap_ms`, `num_token_gaps`
- **P1 fields**: `enqueue_ts_ns`, `first_prefill_ts_ns`, `first_token_ts_ns`, `finish_ts_ns`, `queue_wait_ms`, `cached_tokens`

```json
{
  "event": "request_summary",
  "uid": 12,
  "status": "finished",
  "input_tokens": 512,
  "cached_tokens": 0,
  "output_tokens": 128,
  "enqueue_ts_ns": 12345678900000,
  "first_prefill_ts_ns": 12345688900000,
  "first_token_ts_ns": 12345708900000,
  "finish_ts_ns": 12346908900000,
  "queue_wait_ms": 10.0,
  "max_token_gap_ms": 42.315,
  "mean_token_gap_ms": 9.449,
  "num_token_gaps": 127
}
```

Definition of `max_token_gap_ms`:
- Measured with the server's monotonic clock (`time.perf_counter_ns()`).
- Updated online for each emitted token of a request from token #1 (final prefill chunk) through the last generated token, storing the maximum consecutive inter-token interval in milliseconds.
- If `output_tokens < 2`, set `max_token_gap_ms` and `mean_token_gap_ms` to `null`, and `num_token_gaps` to `0`.

#### (3) `scheduler_step` (P1 — one record per scheduled batch)

```json
{
  "event": "scheduler_step",
  "step_idx": 105,
  "ts_ns": 12345708900000,
  "phase": "prefill",
  "batch_size": 2,
  "batch_tokens": 1024,
  "prefill_queue_len": 5,
  "decode_running_len": 8,
  "consec_prefill_count": 2,
  "fallback": false
}
```

### 3.4 Codebase Reference Notes (`mini-sglang @ 9a91cfa`)

1. **Token timing point**: In `scheduler.py`, `_process_last_data()` synchronizes `copy_done` before emitting tokens and skips intermediate `ChunkedReq` objects; sampling `time.perf_counter_ns()` there captures actual host token readiness without counting intermediate prefill chunks.
2. **Fallback condition**: `prefill_manager.runnable` only checks `len(self.pending_list) > 0`; `prefill_manager.schedule_next_batch()` can still return `None` when table slots or KV-cache pages are full.
3. **Overlap execution**: The scheduler runs `overlap_loop` by default (`MINISGL_DISABLE_OVERLAP_SCHEDULING=0`); request completion, counter reset, and resource release tests should cover overlap-enabled mode.
4. **`cached_tokens` capture (P1)**: Under chunked prefill, later chunks carry a cumulative `req.cached_len` reflecting prior chunks rather than prefix-cache hits. True RadixCache prefix reuse corresponds to `handle.cached_len` at initial admission (`prefill.py`, `PrefillAdder._try_allocate_one`).
5. **Low-overhead flushing**: Buffering metric records in memory and flushing to `--metrics-output` inside `Scheduler.run_when_idle()` and `shutdown()` avoids synchronous disk I/O during active benchmarking.

---

## 4. Experiment Execution & Archival Conventions

- **Runtime Dependencies**: Benchmark runner scripts executed on the GPU host use only the Python standard library and packages already present in `a-first-run/environment/requirements-frozen.txt` (no new packages required). Offline analysis and plotting scripts run independently on non-GPU machines.
- **Execution Order**:
  1. **Baseline Pilot Calibration**: Run unmodified `prefill_first` on RTX 5080 to calibrate `--max-prefill-length` (chunk size) and three arrival-rate tiers (low / medium / high), then freeze the official traces.
  2. **Core Matrix (Prioritized)**:
     - **P0**: `Mixed` workload (`5 policies × 3 arrival rates × 3 repeats`) + instrumentation overhead check (`instrumented` vs. `uninstrumented`, `3 repeats` at matched config).
     - **P1**: `Short` workload (`5 policies × 3 arrival rates × 3 repeats`).
- **Per-Run Output Directory Layout**:

```text
experiments/runs/<workload>__rps<rate>__<policy>[_k<K>]__<inst|noinst>__rep<1|2|3>/
├── metadata.json
├── client_results.jsonl
├── server_metrics.jsonl   # present when instrumentation is enabled
└── server.log             # optional server stdout/stderr log
```

---

## 5. Evaluation Inputs, Outputs & Metric Definitions

### 5.1 Frozen Request Traces (`experiments/traces/*.jsonl`)

Each line defines one request:
`req_id`, `arrival_offset_s`, `prompt`, `target_input_tokens`, `max_tokens`, `request_class` (`short` | `long` | `warmup` | `sanity`), `arrival_pattern` (`poisson`; extensible to `bursty`), `extra`.

- Each prompt uses a unique non-overlapping prefix to avoid unintended RadixCache hits.
- Per-request `max_tokens` is sampled from a fixed-seed distribution (preserving realistic decode-lifetime variation while remaining identical across policies) and validated against `target_input_tokens + max_tokens <= max_seq_len_override - 32` to prevent silent drops in `scheduler.py`.
- A separate 10-prompt `sanity_correctness.jsonl` with meaningful short questions is included to verify output consistency across policies under greedy decoding (`temperature=0`).

### 5.2 Client Raw Results (`client_results.jsonl`) & Run Metadata (`metadata.json`)

- Replay uses **open-loop** asynchronous dispatch at `t0 + arrival_offset_s` with fixed sampling parameters: `temperature=0.0`, `top_k=1`, `ignore_eos=True`, `stream=True`.
- `client_results.jsonl` records per request: `req_id`, `server_uid` (`null` if failed before first chunk), `request_class`, `scheduled_arrival_s`, `actual_send_s`, `dispatch_jitter_ms`, `ttft_ms`, `completion_latency_ms`, `target_input_tokens`, `max_tokens`, `received_token_chunks` (excluding the terminal `finish_reason="stop"` chunk; does not rely on Mini-SGLang's all-zero `usage` field), `client_max_chunk_gap_ms` (client-side diagnostic only; never substituted for server token gap), `status` (`ok` | `timeout` | `http_error` | `stream_error`), `http_status`, `finish_reason`, `error_msg`.
- `metadata.json` records: `schema_version`, `run_id`, `git_commit`, `minisgl_commit`, hardware & Python versions, experiment labels (`workload`, `arrival_pattern`, `arrival_rate_rps`, `policy`, `quota_k`, `policy_params`, `instrumented`, `repeat_id`), sampling settings, server configuration, `trace_sha256`, and UTC/monotonic run timing.

### 5.3 Metric Definitions

Let `R` denote all measured requests in a run and `R_ok` denote completed requests (`status == "ok"`):

- **Failure / Timeout Rate**: `(len(R) - len(R_ok)) / len(R)` (also broken down by timeout vs. error).
- **TTFT (Client-Observed)**: `t_first_token_chunk - t_send`, where `t_send` is recorded **before** initiating the HTTP POST. Reported as Mean / P50 / P95.
- **Output Throughput (tokens/s)**: `sum(output_tokens over R_ok) / (max(t_finish over R_ok) - min(t_send over R))` on client monotonic clock, cross-checked against server `output_tokens` when instrumented.
- **Server P95 of Per-Request Maximum Token Gap**: Join `R_ok` with `server_metrics.jsonl` (`request_summary`) on `server_uid == uid`, filter `status == "finished"` and `output_tokens >= 2`, and compute the 95th percentile of `max_token_gap_ms` (linear interpolation). Reported as `N/A` for uninstrumented runs. For the `Mixed` workload, also stratified by `request_class` (`short` vs. `long`).
- **Completion Latency**: `t_finish - t_send` over `R_ok`, reported as Mean / P50 / P95.
- **Instrumentation Overhead**: Percentage delta `(Metric_inst - Metric_noinst) / Metric_noinst * 100%` on TTFT, Output Throughput, and Completion Latency at matched configuration.
- **Aggregation**: All formal configurations are summarized as `Mean ± Std` across at least 3 repetitions.

---

## 6. Integration Milestones

1. **Specification Alignment**: Confirm Mini-SGLang source placement and CLI/JSONL interface fields in this document.
2. **Pilot Calibration & Integration Smoke Test**: Calibrate chunk size and arrival rates on RTX 5080 baseline, freeze official traces, then verify 5-policy output consistency and 100% `uid` join rate.
3. **Formal Runs & Evaluation**: Archive P0 → P1 experiment runs, pass automated metadata/join/cache validation, and generate summary tables and trade-off plots.
