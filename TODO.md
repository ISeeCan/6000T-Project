# Team-11 Experiment & Deliverable TODO

## Completed Milestones

- [x] Benchmark & evaluation pipeline (`benchmark/`, 30 unit/E2E tests, local web console, `README.md`, `README-TEAM.md`)
- [x] Mini-SGLang `@ 9a91cfafe` quota scheduler & schema v1 server instrumentation patch (`patches/quota-scheduler.patch`) plus overlap-cancellation resource-release fix (`patches/overlap-cancel-fix.patch`)
- [x] RTX 5080 pilot & integration verification (`experiments/pilot_5080/`: 12 runs, 0 audit errors, 100% UID join, `--attention-backend fi --page-size 1` verified, `Qwen/Qwen3-0.6B` confirmed with ~65% P95 max-gap reduction at 20 RPS)
- [x] Formal 93-run RTX 5080 matrix & 5-policy sanity check completed and strict-audited (`93/93 valid`, `0 errors`, `0 warnings`; `experiments/formal_5080_analysis/`, `experiments/sanity_5080_analysis/`)
- [x] Stage-4 diagnostics tooling & configs added (`benchmark/analyze_steps.py`, updated `benchmark/plot_results.py` with regenerated plots, `saturation_probe_5080.json`, `chunk256_5080.json`, `chunk2048_5080.json`)

---

## 1. Formal RTX 5080 Execution Checklist

### Prerequisites (GPU Host)

- Run all commands from the repository root (`6000T-Project/`).
- Activate the RTX 5080 Python environment (same as `experiments/pilot_5080/README.md`) and verify `ninja` and `nvcc` are on `PATH`.
- Set `MINISGL_PATCHED` to the absolute path of the patched `mini-sglang @ 9a91cfafe` checkout (`patches/quota-scheduler.patch` applied; see `patches/README.md`).

### Step 1: Generate Frozen Official Traces (~4 s)

Generates all 8 frozen traces (`seed=11`, exact Qwen3 tokenizer): `warmup`, `sanity_correctness`, `mixed` (`2 / 10 / 20 RPS`, 60 s), and `short` (`2 / 10 / 20 RPS`, 60 s).

```bash
TOK="$HOME/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master"
[ -d "$TOK" ] || TOK="Qwen/Qwen3-0.6B"

python -m benchmark.generate_traces --workload warmup --seed 11 \
  --tokenizer-path "$TOK" --output experiments/traces/warmup.jsonl

python -m benchmark.generate_traces --workload sanity --seed 11 \
  --tokenizer-path "$TOK" --output experiments/traces/sanity_correctness.jsonl

for r in 2 10 20; do
  python -m benchmark.generate_traces --workload mixed --arrival-rate-rps "$r" --duration-s 60 --seed 11 \
    --tokenizer-path "$TOK" --output "experiments/traces/mixed_rps${r}.jsonl"
  python -m benchmark.generate_traces --workload short --arrival-rate-rps "$r" --duration-s 60 --seed 11 \
    --tokenizer-path "$TOK" --output "experiments/traces/short_rps${r}.jsonl"
done
```

- [x] Confirm all 8 `.jsonl` + `.meta.json` files exist under `experiments/traces/` with `"tokenizer_mode": "hf_exact"`.

### Step 2: 5-Policy Sanity Correctness Check (5 runs, ~2–3 min)

Verifies all 5 scheduling policies (`prefill_first`, `quota K=1/2/4`, `decode_first`) start cleanly, pass strict instrumentation audit, and produce consistent greedy outputs (`outputs.jsonl`).

```bash
PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/sanity_5080.json --resume

python -m benchmark.analyze --runs-dir experiments/sanity_5080_runs \
  --output-dir experiments/sanity_5080_analysis --strict
```

Check cross-policy output agreement:

```bash
python -c '
import json, pathlib
runs = sorted(pathlib.Path("experiments/sanity_5080_runs").glob("*/outputs.jsonl"))
by_policy = {
    p.parent.name: {
        json.loads(line)["req_id"]: json.loads(line)["output_text"]
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for p in runs
}
base_name, base = next(iter(by_policy.items()))
for name, outs in by_policy.items():
    diffs = [k for k in base if outs.get(k) != base[k]]
    print(f"{name}: {len(base) - len(diffs)}/{len(base)} exact matches vs {base_name}")
'
```

- [x] `sanity_5080_analysis/audit_report.json` has `total_errors == 0` (warnings for `N=1 < 3` are expected for sanity).
- [ ] All 5 policies produce consistent greedy outputs across the 10 sanity prompts. Quota K=1/2/4 matched prefill-first on 10/10 prompts. Decode-first matched 7/10 verbatim in the concurrent check and remains in the performance matrix. See the [sanity summary](experiments/sanity_5080_analysis/summary.md).

### Step 3: Formal 93-Run RTX 5080 Matrix (~2.5–3 h, Per-Run Checkpointing)

Runs in priority order: `Mixed` (`5 policies × 3 RPS × 3 repeats = 45 runs`) → `Short` (`45 runs`) → `Mixed @ 20 RPS` uninstrumented overhead check (`3 runs`).

```bash
PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/formal_5080.json --resume
```

Notes:
- Checkpointing is automatic per completed run (`--resume`). Safe to stop with `Ctrl+C` and resume later with the exact same command.
- To run a subset first, pass `--only-workload mixed` (first 48 runs including overhead) or `--only-workload short`.

- [x] All 93 runs executed. The formal archive uses 90 original runs and three repaired decode-first reruns.

### Step 4: Strict Audit & Plot Generation

```bash
python -m benchmark.analyze --runs-dir experiments/runs \
  --output-dir experiments/formal_5080_analysis --strict

python -m benchmark.plot_results \
  --analysis-dir experiments/formal_5080_analysis \
  --output-dir experiments/formal_5080_analysis/plots
```

- [x] `experiments/formal_5080_analysis/audit_report.json` reports `93/93 valid`, `total_errors == 0`, `total_warnings == 0`.
- [x] Preserved the original logs and reran only the three affected decode-first configurations with the [overlap cancellation fix](patches/README.md#overlap-cancellation-fix). See [run provenance](experiments/formal_5080_analysis/run_provenance.json).

### Step 5: Archive Results to Git

Commit and push lightweight artifacts (keep large raw `experiments/runs/` backed up locally on the GPU host):

- [x] `experiments/traces/warmup.*`, `experiments/traces/sanity_correctness.*`, `experiments/traces/mixed_rps{2,10,20}.*`, `experiments/traces/short_rps{2,10,20}.*`
- [x] `experiments/formal_5080_analysis/` (CSVs, `audit_report.json`, `summary.md`, `plots/*.png`)
- [x] `experiments/sanity_5080_analysis/` and `experiments/sanity_5080_runs/*/outputs.jsonl`

---

## 2. Stage-4 Follow-Up Runs & Diagnostics (Pre-Presentation Priority)

> **GPU host prerequisite**: Confirm `$MINISGL_PATCHED` has **both** `patches/quota-scheduler.patch` and `patches/overlap-cancel-fix.patch` applied before running Steps A2–A3 (high-RPS saturation runs may trigger request timeouts and cancellations).

### Step A1: Server-Side Step Diagnostics & SLO Goodput (~10 s, No GPU Execution)

Extract measured-window `scheduler_step` statistics, joint TTFT + token-gap SLO Goodput (`--ttft-slo-ms 200.0 --gap-slo-ms 50.0`), and downsampled 1 s queue/batch time series from the 93-run formal archive (`experiments/runs/` overridden with the three repaired `Mixed @ 20 RPS` `decode_first` runs recorded in `experiments/formal_5080_analysis/run_provenance.json`):

```bash
# Unified run across all 93 formal runs (automatically plots time series at highest RPS per workload: rps=20)
python -m benchmark.analyze_steps \
  --runs-dir experiments/runs \
  --override-runs-dir experiments/formal_5080_control/decode_first_cancel_fix/runs \
  --output-dir experiments/formal_5080_steps \
  --bucket-s 1.0 \
  --ttft-slo-ms 200.0 \
  --gap-slo-ms 50.0 \
  --plots-dir experiments/formal_5080_steps/plots
```

> If the three repaired runs were already copied directly into `experiments/runs/`, omit `--override-runs-dir`.

- [x] Generate `experiments/formal_5080_steps/` (`step_diagnostics_per_run.csv`, `step_diagnostics_summary.csv`, `goodput_summary.csv`, `step_timeseries_*.csv`, and `plots/*.png`).

### Step A2: Mixed High-Load Saturation Probe (~12 min GPU Execution)

Generate higher-rate Mixed traces (`25, 30, 35, 40 req/s`) and run the 8-run probe (`prefill_first` vs. `quota K=1`, `max_extend_tokens=512`, `repeats=1`) to locate the throughput saturation knee:

```bash
TOK="$HOME/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master"
[ -d "$TOK" ] || TOK="Qwen/Qwen3-0.6B"

for r in 25 30 35 40; do
  python -m benchmark.generate_traces \
    --workload mixed \
    --arrival-rate-rps "$r" \
    --duration-s 60 \
    --seed 11 \
    --tokenizer-path "$TOK" \
    --output "experiments/traces/mixed_rps${r}.jsonl"
done

PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/saturation_probe_5080.json \
  --resume

python -m benchmark.analyze \
  --runs-dir experiments/saturation_probe_5080_runs \
  --output-dir experiments/saturation_probe_5080_analysis \
  --strict

python -m benchmark.plot_results \
  --analysis-dir experiments/saturation_probe_5080_analysis \
  --output-dir experiments/saturation_probe_5080_analysis/plots

python -m benchmark.analyze_steps \
  --runs-dir experiments/saturation_probe_5080_runs \
  --output-dir experiments/saturation_probe_5080_steps \
  --bucket-s 1.0 \
  --ttft-slo-ms 200.0 \
  --gap-slo-ms 50.0 \
  --plots-dir experiments/saturation_probe_5080_steps/plots
```

> **Follow-up note**: `N=1 < 3` warnings from `analyze --strict` are expected for this single-repeat probe (`total_errors == 0`). Once the saturation knee is identified from `experiments/saturation_probe_5080_analysis/summary.md` and `experiments/saturation_probe_5080_steps/`, select 2–3 key RPS tiers around the knee for a 3-repeat saturation confirmation matrix.

- [x] Generate `experiments/traces/mixed_rps{25,30,35,40}.jsonl` + `.meta.json`.
- [x] Run `saturation_probe_5080.json` (8/8 valid, `total_errors == 0`), strict-audit into `experiments/saturation_probe_5080_analysis/`, and extract queue/Goodput curves into `experiments/saturation_probe_5080_steps/`.
- [x] Confirm the knee with three independent repeats per policy at 25 and 30 req/s (12/12 valid). See the [confirmation matrix](experiments/configs/saturation_confirmation_5080.json) and [Stage-4 summary](experiments/stage4_5080_summary/README.md).

### Step A3: Chunk Size × Quota Ablation (~40 min Total GPU Execution)

Sweep `max_extend_tokens` across `{256, 2048}` at `Mixed @ 20 RPS` across `{prefill_first, quota K=1, K=2, K=4}` (`12 runs` each). Both configs reuse the already-frozen `experiments/traces/warmup.jsonl` and `experiments/traces/mixed_rps20.jsonl`, pairing directly with the `max_extend_tokens=512` baseline in `experiments/runs/`:

```bash
# Chunk = 256 (12 runs, ~20 min)
PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/chunk256_5080.json \
  --resume

python -m benchmark.analyze \
  --runs-dir experiments/chunk256_5080_runs \
  --output-dir experiments/chunk256_5080_analysis \
  --strict

python -m benchmark.plot_results \
  --analysis-dir experiments/chunk256_5080_analysis \
  --output-dir experiments/chunk256_5080_analysis/plots

# Chunk = 2048 (12 runs, unchunked prefill, ~20 min)
PYTHONPATH="$MINISGL_PATCHED/python" python -m benchmark.run_matrix \
  --config experiments/configs/chunk2048_5080.json \
  --resume

python -m benchmark.analyze \
  --runs-dir experiments/chunk2048_5080_runs \
  --output-dir experiments/chunk2048_5080_analysis \
  --strict

python -m benchmark.plot_results \
  --analysis-dir experiments/chunk2048_5080_analysis \
  --output-dir experiments/chunk2048_5080_analysis/plots
```

- [x] Complete `chunk256_5080.json` (12/12 valid) → `experiments/chunk256_5080_analysis/`.
- [x] Complete `chunk2048_5080.json` (12/12 valid) → `experiments/chunk2048_5080_analysis/`.

### Step A4: Archive Lightweight Stage-4 Results

Commit and push lightweight analysis/trace outputs (keep large raw `*_runs/` directories archived on the GPU host):

- [x] `experiments/formal_5080_steps/`
- [x] `experiments/saturation_probe_5080_analysis/`
- [x] `experiments/saturation_probe_5080_steps/`
- [x] `experiments/chunk256_5080_analysis/`
- [x] `experiments/chunk2048_5080_analysis/`
- [x] `experiments/traces/mixed_rps{25,30,35,40}.*`

### Upstream Reference Verification Note

- [ ] Verify exact upstream `sgl-project/mini-sglang` issue and PR numbers/titles (e.g., PR `#111`, Issue `#170` / `#171`) on GitHub and record verified citations in [patches/README.md](patches/README.md).

---

## 3. Post-Run Analysis & Presentation / Report Plan (Target: 2026-12-03 Presentation)

- [ ] **Final audit & data review**: Verify all 5 policies across `Mixed` and `Short`, `short` vs. `long` stratification, instrumentation overhead (`overhead_summary.csv`), and scheduler diagnostics (`prefill_step_ratio`, `max_consecutive_prefills`, `fallback_steps`).
- [x] **Plot polish**: Updated `benchmark/plot_results.py` (log-scale outlier handling, collision-avoiding tradeoff labels, zoomed non-starving linear views, signed overhead labels centered at zero) and regenerated `experiments/formal_5080_analysis/plots/`.
- [ ] **Optional stretch experiment (only if core runs finish early with time to spare)**:
  - Overlap scheduling ablation (`overlap_scheduling: false` vs. `true` at `Mixed @ 20 RPS`, no scheduler code changes needed).
- [ ] **12/03 Presentation slides**:
  - Motivation & Mini-SGLang scheduling mechanics (`prefill_first` starvation)
  - Quota scheduling design (`PhasePolicy`) & low-overhead server instrumentation (`SchedulerMetrics`)
  - Evaluation methodology & audit pipeline (`benchmark/`)
  - Formal RTX 5080 results (`Mixed` vs. `Short`, `K ∈ {1, 2, 4}` trade-off knee, overhead validation)
- [ ] **Final Technical Report**: Full methodology, implementation notes (including Mini-SGLang `overlap_loop` behavior and FlashInfer `page_size=1` finding), quantitative tables/figures, and discussion of limitations and related work.
