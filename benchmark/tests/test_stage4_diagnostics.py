"""Unit tests for Stage-4 plot polish, step diagnostics, SLO goodput, and matrix configs."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from benchmark.analyze_steps import analyze_steps
from benchmark.plot_results import _needs_log_scale, generate_plots
from benchmark.run_matrix import run_matrix
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    ServerRequestSummary,
    ServerRunHeader,
    ServerSchedulerStep,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(col, "") for col in columns])


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _assert_valid_png(test_case: unittest.TestCase, path: Path) -> None:
    test_case.assertTrue(path.is_file(), f"Missing PNG file: {path}")
    data = path.read_bytes()
    test_case.assertGreater(len(data), 1024, f"Unexpectedly tiny PNG file: {path}")
    test_case.assertTrue(data.startswith(PNG_MAGIC), f"Invalid PNG signature in {path}")


def _make_metadata(
    *,
    run_id: str,
    workload: str,
    rps: float,
    policy: str,
    quota_k: int | None,
    instrumented: bool,
    repeat_id: int,
    makespan_s: float,
) -> RunMetadata:
    return RunMetadata(
        run_id=run_id,
        git_commit="abc123",
        minisgl_commit="def456",
        hardware={"gpu_name": "RTX 5080 16GB"},
        experiment={
            "workload": workload,
            "arrival_pattern": "poisson",
            "arrival_rate_rps": rps,
            "policy": policy,
            "quota_k": quota_k,
            "instrumented": instrumented,
            "repeat_id": repeat_id,
        },
        sampling={"temperature": 0.0, "ignore_eos": True},
        server_config={
            "model": "Qwen/Qwen3-0.6B",
            "max_extend_tokens": 512,
            "max_running_req": 32,
            "max_seq_len_override": 2048,
            "num_page_override": 32768,
            "cache_type": "radix",
            "overlap_scheduling": True,
        },
        trace={"path": f"experiments/traces/{workload}_rps{rps:g}.jsonl", "sha256": "deadbeef"},
        timing={"makespan_s": makespan_s},
    )


class Stage4DiagnosticsTests(unittest.TestCase):
    def test_plot_results_outlier_zoomed_and_overhead(self) -> None:
        self.assertFalse(_needs_log_scale([50.0, 60.0, 75.0]))
        self.assertFalse(_needs_log_scale([10.0]))
        self.assertTrue(_needs_log_scale([50.0, 60.0, 75.0, 110000.0]))

        agg_cols = [
            "workload",
            "arrival_pattern",
            "arrival_rate_rps",
            "policy",
            "quota_k",
            "policy_label",
            "instrumented",
            "num_repeats",
            "failure_rate_mean",
            "failure_rate_std",
            "ttft_p95_ms_mean",
            "ttft_p95_ms_std",
            "server_p95_max_token_gap_ms_mean",
            "server_p95_max_token_gap_ms_std",
            "output_throughput_tok_s_mean",
            "output_throughput_tok_s_std",
            "completion_latency_p95_ms_mean",
            "completion_latency_p95_ms_std",
            "prefill_step_ratio_mean",
            "prefill_step_ratio_std",
            "max_consec_prefill_mean",
            "max_consec_prefill_std",
        ]

        policies = [
            ("prefill_first", "", "prefill_first", 75.0, 32.0, 2500.0, 0.0, 0.30, 3.0),
            ("quota", "1", "quota_k1", 55.0, 31.4, 2507.0, 0.0, 0.25, 1.0),
            ("quota", "2", "quota_k2", 58.0, 31.8, 2495.0, 0.0, 0.27, 2.0),
            ("quota", "4", "quota_k4", 63.0, 32.1, 2480.0, 0.0, 0.28, 3.0),
            ("decode_first", "", "decode_first", 110000.0, 29.0, 1100.0, 0.50, 0.05, 1.0),
        ]
        agg_rows: list[dict[str, object]] = []
        for rps in (2.0, 10.0, 20.0):
            scale = rps / 20.0
            for pol, qk, label, ttft20, gap20, tput20, fail20, ratio, consec in policies:
                if rps < 20.0 and pol == "decode_first":
                    ttft = 40.0 if rps == 2.0 else 650.0
                    fail = 0.0
                    comp = 1200.0 if rps == 2.0 else 4500.0
                else:
                    ttft = ttft20 * (0.6 + 0.4 * scale) if rps < 20.0 else ttft20
                    fail = fail20 if rps == 20.0 else 0.0
                    comp = ttft + 2200.0
                agg_rows.append(
                    {
                        "workload": "mixed",
                        "arrival_pattern": "poisson",
                        "arrival_rate_rps": rps,
                        "policy": pol,
                        "quota_k": qk,
                        "policy_label": label,
                        "instrumented": "true",
                        "num_repeats": 3,
                        "failure_rate_mean": fail,
                        "failure_rate_std": 0.0,
                        "ttft_p95_ms_mean": ttft,
                        "ttft_p95_ms_std": ttft * 0.05,
                        "server_p95_max_token_gap_ms_mean": gap20,
                        "server_p95_max_token_gap_ms_std": 1.0,
                        "output_throughput_tok_s_mean": tput20 * scale,
                        "output_throughput_tok_s_std": 20.0,
                        "completion_latency_p95_ms_mean": comp,
                        "completion_latency_p95_ms_std": comp * 0.05,
                        "prefill_step_ratio_mean": ratio,
                        "prefill_step_ratio_std": 0.01,
                        "max_consec_prefill_mean": consec,
                        "max_consec_prefill_std": 0.0,
                    }
                )

        oh_cols = [
            "workload",
            "arrival_pattern",
            "arrival_rate_rps",
            "policy",
            "quota_k",
            "policy_label",
            "ttft_mean_ms_delta_pct",
            "ttft_p95_ms_delta_pct",
            "output_throughput_tok_s_delta_pct",
            "completion_latency_p95_ms_delta_pct",
        ]
        oh_rows = [
            {
                "workload": "mixed",
                "arrival_pattern": "poisson",
                "arrival_rate_rps": 20.0,
                "policy": "prefill_first",
                "quota_k": "",
                "policy_label": "prefill_first",
                "ttft_mean_ms_delta_pct": -2.0438,
                "ttft_p95_ms_delta_pct": -1.1199,
                "output_throughput_tok_s_delta_pct": -0.008795,
                "completion_latency_p95_ms_delta_pct": -2.7486,
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            analysis_dir = Path(tmp) / "analysis"
            plots_dir = Path(tmp) / "plots"
            _write_csv(analysis_dir / "aggregated_metrics.csv", agg_cols, agg_rows)
            _write_csv(analysis_dir / "overhead_summary.csv", oh_cols, oh_rows)

            generated, skipped = generate_plots(analysis_dir=analysis_dir, output_dir=plots_dir)
            self.assertEqual(skipped, [])
            expected_files = [
                "latency_vs_rps_mixed.png",
                "latency_vs_rps_zoomed_mixed.png",
                "tradeoff_mixed.png",
                "high_load_comparison_mixed.png",
                "high_load_zoomed_mixed.png",
                "scheduler_diagnostics_mixed.png",
                "overhead_comparison.png",
            ]
            for name in expected_files:
                self.assertIn(name, generated)
                _assert_valid_png(self, plots_dir / name)

    def test_analyze_steps_measured_slice_goodput_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            out_dir = Path(tmp) / "steps_out"
            plots_dir = out_dir / "plots"

            # Run 1: prefill_first (instrumented, repeat 1)
            run_pf = runs_dir / "mixed_rps20_prefill_first_inst_r1"
            run_pf.mkdir(parents=True)
            (run_pf / "metadata.json").write_text(
                json.dumps(
                    _make_metadata(
                        run_id="mixed_rps20_prefill_first_inst_r1",
                        workload="mixed",
                        rps=20.0,
                        policy="prefill_first",
                        quota_k=None,
                        instrumented=True,
                        repeat_id=1,
                        makespan_s=10.0,
                    ).to_dict(),
                    indent=2,
                ),
                encoding="utf-8",
            )
            pf_clients = [
                ClientRequestResult(
                    req_id="r0", server_uid=10, request_class="short", scheduled_arrival_s=0.0,
                    actual_send_s=0.0, dispatch_jitter_ms=0.1, ttft_ms=50.0,
                    completion_latency_ms=500.0, target_input_tokens=100, max_tokens=100,
                    received_token_chunks=100, client_max_chunk_gap_ms=20.0,
                    status="ok", http_status=200, finish_reason="length", error_msg=None,
                ),
                ClientRequestResult(
                    req_id="r1", server_uid=11, request_class="short", scheduled_arrival_s=0.5,
                    actual_send_s=0.5, dispatch_jitter_ms=0.1, ttft_ms=150.0,
                    completion_latency_ms=700.0, target_input_tokens=100, max_tokens=80,
                    received_token_chunks=80, client_max_chunk_gap_ms=40.0,
                    status="ok", http_status=200, finish_reason="length", error_msg=None,
                ),
                ClientRequestResult(
                    req_id="r2", server_uid=12, request_class="long", scheduled_arrival_s=1.0,
                    actual_send_s=1.0, dispatch_jitter_ms=0.2, ttft_ms=250.0,
                    completion_latency_ms=1200.0, target_input_tokens=800, max_tokens=50,
                    received_token_chunks=50, client_max_chunk_gap_ms=10.0,
                    status="ok", http_status=200, finish_reason="length", error_msg=None,
                ),
                ClientRequestResult(
                    req_id="r3", server_uid=13, request_class="long", scheduled_arrival_s=1.5,
                    actual_send_s=1.5, dispatch_jitter_ms=0.2, ttft_ms=None,
                    completion_latency_ms=None, target_input_tokens=800, max_tokens=50,
                    received_token_chunks=0, client_max_chunk_gap_ms=None,
                    status="timeout", http_status=None, finish_reason=None, error_msg="ReadTimeout",
                ),
            ]
            write_jsonl(run_pf / "client_results.jsonl", pf_clients)

            pf_header = ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="prefill_first",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=32768,
                cache_type="radix",
                overlap_scheduling=True,
            )
            pf_summaries = [
                # Warmup request uid=0 outside measured UIDs
                ServerRequestSummary(
                    uid=0, status="finished", input_tokens=32, output_tokens=8,
                    max_token_gap_ms=5.0, mean_token_gap_ms=2.0, num_token_gaps=7,
                    enqueue_ts_ns=100_000_000, first_prefill_ts_ns=105_000_000,
                    first_token_ts_ns=110_000_000, finish_ts_ns=200_000_000, queue_wait_ms=5.0,
                ),
                ServerRequestSummary(
                    uid=10, status="finished", input_tokens=100, output_tokens=100,
                    max_token_gap_ms=20.0, mean_token_gap_ms=10.0, num_token_gaps=99,
                    enqueue_ts_ns=1_000_000_000, finish_ts_ns=2_500_000_000,
                ),
                ServerRequestSummary(
                    uid=11, status="finished", input_tokens=100, output_tokens=80,
                    max_token_gap_ms=40.0, mean_token_gap_ms=12.0, num_token_gaps=79,
                    enqueue_ts_ns=1_500_000_000, finish_ts_ns=3_000_000_000,
                ),
                ServerRequestSummary(
                    uid=12, status="finished", input_tokens=800, output_tokens=50,
                    max_token_gap_ms=10.0, mean_token_gap_ms=5.0, num_token_gaps=49,
                    enqueue_ts_ns=2_000_000_000, finish_ts_ns=4_000_000_000,
                ),
                ServerRequestSummary(
                    uid=13, status="aborted", input_tokens=800, output_tokens=0,
                    max_token_gap_ms=None, mean_token_gap_ms=None, num_token_gaps=0,
                    enqueue_ts_ns=2_500_000_000, finish_ts_ns=None,
                ),
            ]
            # Measured window is [1_000_000_000, 4_000_000_000].
            # Steps outside window (warm-up ts=150_000_000 and post-window ts=5_000_000_000) MUST be excluded!
            pf_steps = [
                ServerSchedulerStep(
                    step_idx=1, ts_ns=150_000_000, phase="decode", batch_size=99,
                    batch_tokens=99, prefill_queue_len=999, decode_running_len=99,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=2, ts_ns=1_000_000_000, phase="prefill", batch_size=2,
                    batch_tokens=400, prefill_queue_len=10, decode_running_len=2,
                    consec_prefill_count=1, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=3, ts_ns=1_400_000_000, phase="decode", batch_size=4,
                    batch_tokens=4, prefill_queue_len=8, decode_running_len=4,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=4, ts_ns=2_100_000_000, phase="decode", batch_size=8,
                    batch_tokens=8, prefill_queue_len=4, decode_running_len=8,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=5, ts_ns=2_800_000_000, phase="prefill", batch_size=1,
                    batch_tokens=200, prefill_queue_len=2, decode_running_len=8,
                    consec_prefill_count=1, fallback=True,
                ),
                ServerSchedulerStep(
                    step_idx=6, ts_ns=3_200_000_000, phase="decode", batch_size=12,
                    batch_tokens=12, prefill_queue_len=1, decode_running_len=12,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=7, ts_ns=4_000_000_000, phase="decode", batch_size=16,
                    batch_tokens=16, prefill_queue_len=0, decode_running_len=16,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=8, ts_ns=5_000_000_000, phase="decode", batch_size=77,
                    batch_tokens=77, prefill_queue_len=888, decode_running_len=77,
                    consec_prefill_count=0, fallback=False,
                ),
            ]
            write_jsonl(run_pf / "server_metrics.jsonl", [pf_header, *pf_summaries, *pf_steps])

            # Run 2: decode_first (instrumented, repeat 1)
            run_df = runs_dir / "mixed_rps20_decode_first_inst_r1"
            run_df.mkdir(parents=True)
            (run_df / "metadata.json").write_text(
                json.dumps(
                    _make_metadata(
                        run_id="mixed_rps20_decode_first_inst_r1",
                        workload="mixed",
                        rps=20.0,
                        policy="decode_first",
                        quota_k=None,
                        instrumented=True,
                        repeat_id=1,
                        makespan_s=10.0,
                    ).to_dict(),
                    indent=2,
                ),
                encoding="utf-8",
            )
            df_clients = [
                ClientRequestResult(
                    req_id="d0", server_uid=20, request_class="short", scheduled_arrival_s=0.0,
                    actual_send_s=0.0, dispatch_jitter_ms=0.1, ttft_ms=5000.0,
                    completion_latency_ms=6000.0, target_input_tokens=100, max_tokens=50,
                    received_token_chunks=50, client_max_chunk_gap_ms=15.0,
                    status="ok", http_status=200, finish_reason="length", error_msg=None,
                ),
                ClientRequestResult(
                    req_id="d1", server_uid=21, request_class="long", scheduled_arrival_s=0.5,
                    actual_send_s=0.5, dispatch_jitter_ms=0.1, ttft_ms=100.0,
                    completion_latency_ms=400.0, target_input_tokens=100, max_tokens=40,
                    received_token_chunks=40, client_max_chunk_gap_ms=25.0,
                    status="ok", http_status=200, finish_reason="length", error_msg=None,
                ),
            ]
            write_jsonl(run_df / "client_results.jsonl", df_clients)
            df_header = ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="decode_first",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=32768,
                cache_type="radix",
                overlap_scheduling=True,
            )
            df_summaries = [
                ServerRequestSummary(
                    uid=20, status="finished", input_tokens=100, output_tokens=50,
                    max_token_gap_ms=15.0, mean_token_gap_ms=8.0, num_token_gaps=49,
                    enqueue_ts_ns=1_000_000_000, finish_ts_ns=3_000_000_000,
                ),
                ServerRequestSummary(
                    uid=21, status="finished", input_tokens=100, output_tokens=40,
                    max_token_gap_ms=25.0, mean_token_gap_ms=10.0, num_token_gaps=39,
                    enqueue_ts_ns=1_200_000_000, finish_ts_ns=2_200_000_000,
                ),
            ]
            df_steps = [
                ServerSchedulerStep(
                    step_idx=1, ts_ns=1_100_000_000, phase="decode", batch_size=1,
                    batch_tokens=1, prefill_queue_len=12, decode_running_len=1,
                    consec_prefill_count=0, fallback=False,
                ),
                ServerSchedulerStep(
                    step_idx=2, ts_ns=2_100_000_000, phase="decode", batch_size=2,
                    batch_tokens=2, prefill_queue_len=15, decode_running_len=2,
                    consec_prefill_count=0, fallback=False,
                ),
            ]
            write_jsonl(run_df / "server_metrics.jsonl", [df_header, *df_summaries, *df_steps])

            # Run 3: uninstrumented prefill_first run (evaluates TTFT-only SLO, joint SLO=None)
            run_noinst = runs_dir / "mixed_rps20_prefill_first_noinst_r1"
            run_noinst.mkdir(parents=True)
            (run_noinst / "metadata.json").write_text(
                json.dumps(
                    _make_metadata(
                        run_id="mixed_rps20_prefill_first_noinst_r1",
                        workload="mixed",
                        rps=20.0,
                        policy="prefill_first",
                        quota_k=None,
                        instrumented=False,
                        repeat_id=1,
                        makespan_s=10.0,
                    ).to_dict(),
                    indent=2,
                ),
                encoding="utf-8",
            )
            write_jsonl(run_noinst / "client_results.jsonl", pf_clients[:2])

            result = analyze_steps(
                runs_dir=runs_dir,
                output_dir=out_dir,
                workload="mixed",
                rps=20.0,
                bucket_s=1.0,
                ttft_slo_ms=200.0,
                gap_slo_ms=50.0,
                plots_dir=plots_dir,
            )

            # Verify CSV outputs and hand-calculated exact metrics for prefill_first
            per_run_csv = _read_csv(out_dir / "step_diagnostics_per_run.csv")
            pf_row = next(r for r in per_run_csv if r["policy_label"] == "prefill_first")
            self.assertEqual(int(pf_row["total_steps"]), 6)
            self.assertEqual(int(pf_row["prefill_steps"]), 2)
            self.assertEqual(int(pf_row["decode_steps"]), 4)
            self.assertEqual(int(pf_row["fallback_steps"]), 1)
            # Decode batch sizes: [4, 8, 12, 16] -> mean=10.0, p10=5.2, p50=10.0, max=16
            self.assertAlmostEqual(float(pf_row["decode_batch_size_mean"]), 10.0, places=6)
            self.assertAlmostEqual(float(pf_row["decode_batch_size_p10"]), 5.2, places=6)
            self.assertAlmostEqual(float(pf_row["decode_batch_size_p50"]), 10.0, places=6)
            self.assertEqual(int(pf_row["decode_batch_size_max"]), 16)
            # Queue lens: [0, 1, 2, 4, 8, 10] -> p95 at idx 4.75 = 9.5
            self.assertAlmostEqual(float(pf_row["prefill_queue_len_p95"]), 9.5, places=6)

            step_summary_csv = _read_csv(out_dir / "step_diagnostics_summary.csv")
            self.assertEqual(len(step_summary_csv), 2)

            goodput_csv = _read_csv(out_dir / "goodput_summary.csv")
            pf_gp = next(
                r for r in goodput_csv
                if r["policy_label"] == "prefill_first" and r["instrumented"] == "true"
            )
            # 2 of 4 requests (including timeout in denominator!) pass TTFT <= 200 & gap <= 50; tokens = 180 over 10s
            self.assertAlmostEqual(float(pf_gp["slo_attainment_rate_mean"]), 0.5, places=6)
            self.assertAlmostEqual(float(pf_gp["goodput_req_s_mean"]), 0.2, places=6)
            self.assertAlmostEqual(float(pf_gp["goodput_tok_s_mean"]), 18.0, places=6)

            noinst_gp = next(
                r for r in goodput_csv
                if r["policy_label"] == "prefill_first" and r["instrumented"] == "false"
            )
            self.assertEqual(noinst_gp["slo_attainment_rate_mean"], "")
            self.assertAlmostEqual(float(noinst_gp["ttft_slo_attainment_rate_mean"]), 1.0, places=6)

            ts_csv = _read_csv(out_dir / "step_timeseries_mixed_rps20.csv")
            self.assertGreater(len(ts_csv), 0)

            for png_name in (
                "decode_batch_size_mixed_rps20.png",
                "queue_dynamics_mixed_rps20.png",
                "goodput_mixed.png",
            ):
                self.assertIn(png_name, result["generated_plots"])
                _assert_valid_png(self, plots_dir / png_name)

    def test_analyze_steps_override_runs_dir_replaces_crashed_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            override_dir = Path(tmp) / "override_runs"
            out_dir = Path(tmp) / "out"

            run_name = "mixed__rps20__decode_first__inst__rep1"
            crashed = runs_dir / run_name
            crashed.mkdir(parents=True)
            (crashed / "metadata.json").write_text(
                json.dumps(
                    _make_metadata(
                        run_id=run_name,
                        workload="mixed",
                        rps=20.0,
                        policy="decode_first",
                        quota_k=None,
                        instrumented=True,
                        repeat_id=1,
                        makespan_s=10.0,
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            # Corrupted server metrics in original runs_dir would fail if not overridden.
            (crashed / "client_results.jsonl").write_text("{corrupt\n", encoding="utf-8")
            (crashed / "server_metrics.jsonl").write_text("{corrupt\n", encoding="utf-8")

            repaired = override_dir / run_name
            repaired.mkdir(parents=True)
            (repaired / "metadata.json").write_text((crashed / "metadata.json").read_text(encoding="utf-8"), encoding="utf-8")
            write_jsonl(
                repaired / "client_results.jsonl",
                [
                    ClientRequestResult(
                        req_id="r0", server_uid=5, request_class="short", scheduled_arrival_s=0.0,
                        actual_send_s=0.0, dispatch_jitter_ms=0.1, ttft_ms=100.0,
                        completion_latency_ms=400.0, target_input_tokens=64, max_tokens=32,
                        received_token_chunks=32, client_max_chunk_gap_ms=10.0,
                        status="ok", http_status=200, finish_reason="length", error_msg=None,
                    )
                ],
            )
            write_jsonl(
                repaired / "server_metrics.jsonl",
                [
                    ServerRunHeader(
                        model_path="Qwen/Qwen3-0.6B",
                        schedule_policy="decode_first",
                        prefill_quota=None,
                        policy_params={},
                        max_extend_tokens=512,
                        max_running_req=32,
                        max_seq_len_override=2048,
                        num_page_override=32768,
                        cache_type="radix",
                        overlap_scheduling=True,
                    ),
                    ServerRequestSummary(
                        uid=5, status="finished", input_tokens=64, output_tokens=32,
                        max_token_gap_ms=9.0, mean_token_gap_ms=4.0, num_token_gaps=31,
                        enqueue_ts_ns=1_000_000_000, finish_ts_ns=2_000_000_000,
                    ),
                    ServerSchedulerStep(
                        step_idx=1, ts_ns=1_500_000_000, phase="decode", batch_size=3,
                        batch_tokens=3, prefill_queue_len=5, decode_running_len=3,
                        consec_prefill_count=0, fallback=False,
                    ),
                ],
            )

            result = analyze_steps(
                runs_dir=runs_dir,
                override_runs_dirs=[override_dir],
                output_dir=out_dir,
                workload="mixed",
                rps=20.0,
            )
            self.assertEqual(len(result["step_per_run"]), 1)
            self.assertAlmostEqual(result["step_per_run"][0]["decode_batch_size_mean"], 3.0, places=6)

    def test_stage4_matrix_configs_dry_run(self) -> None:
        configs_expected = [
            ("experiments/configs/saturation_probe_5080.json", 8, "512"),
            ("experiments/configs/chunk256_5080.json", 12, "256"),
            ("experiments/configs/chunk2048_5080.json", 12, "2048"),
        ]
        for rel_path, expected_count, expected_prefill_len in configs_expected:
            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = run_matrix(config_path=REPO_ROOT / rel_path, dry_run=True)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["total_planned"], expected_count, rel_path)
            self.assertEqual(len(summary["runs"]), expected_count, rel_path)
            for run_entry in summary["runs"]:
                cmd = run_entry["command"]
                self.assertIn("--max-prefill-length", cmd, rel_path)
                idx = cmd.index("--max-prefill-length")
                self.assertEqual(cmd[idx + 1], expected_prefill_len, rel_path)


if __name__ == "__main__":
    unittest.main()
