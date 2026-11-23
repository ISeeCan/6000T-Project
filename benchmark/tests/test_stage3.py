"""Unit and end-to-end integration tests for Step 3 (analyze, plot_results, run_matrix)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import tempfile
import unittest
from unittest import mock

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _repo_root)

from benchmark.analyze import main as analyze_main, mean_std, percentile_linear
from benchmark.generate_traces import generate_trace_requests, write_trace_bundle
from benchmark.plot_results import main as plot_main
from benchmark.run_matrix import (
    PlannedRun,
    _build_server_launch,
    format_run_id,
    main as matrix_main,
)
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    ServerRequestSummary,
    ServerRunHeader,
    ServerSchedulerStep,
    write_jsonl,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_csv_map(path: Path, key_col: str) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {row[key_col]: row for row in csv.DictReader(fh)}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_synthetic_run(
    runs_dir: Path,
    *,
    workload: str = "mixed",
    rps: float = 2.0,
    policy: str = "prefill_first",
    quota_k: int | None = None,
    instrumented: bool = True,
    repeat_id: int = 1,
    trace_sha256: str = "deadbeef1234",
    makespan_s: float = 10.0,
    client_rows: list[ClientRequestResult],
    server_header: ServerRunHeader | None = None,
    server_summaries: list[ServerRequestSummary] | None = None,
    server_steps: list[ServerSchedulerStep] | None = None,
    p0_only: bool = False,
) -> Path:
    run_id = format_run_id(
        workload=workload,
        arrival_rate_rps=rps,
        policy=policy,
        quota_k=quota_k,
        instrumented=instrumented,
        repeat_id=repeat_id,
    )
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = RunMetadata(
        run_id=run_id,
        git_commit="abc1234",
        minisgl_commit="9a91cfafe754aa85daee49998176275667eb58f2",
        hardware={"os": "Linux", "gpu": "RTX 5080"},
        experiment={
            "workload": workload,
            "arrival_pattern": "poisson",
            "arrival_rate_rps": rps,
            "policy": policy,
            "quota_k": quota_k if policy == "quota" else None,
            "policy_params": {"prefill_quota": quota_k} if policy == "quota" else {},
            "instrumented": instrumented,
            "repeat_id": repeat_id,
        },
        sampling={"temperature": 0.0, "top_k": 1, "ignore_eos": True, "stream": True},
        server_config={
            "base_url": "http://127.0.0.1:1919",
            "model": "Qwen/Qwen3-0.6B",
            "max_extend_tokens": 512,
            "max_running_req": 32,
            "max_seq_len_override": 2048,
            "num_page_override": 16384,
            "cache_type": "radix",
            "overlap_scheduling": True,
        },
        trace={
            "path": "experiments/traces/mixed.jsonl",
            "sha256": trace_sha256,
            "num_requests": len(client_rows),
            "warmup_path": "experiments/traces/warmup.jsonl",
            "warmup_requests": 12,
            "tokenizer_mode": "hf_exact",
        },
        timing={
            "start_utc": "2026-11-23T00:00:00+00:00",
            "end_utc": "2026-11-23T00:00:10+00:00",
            "makespan_s": makespan_s,
        },
    )
    (run_dir / "metadata.json").write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
    write_jsonl(run_dir / "client_results.jsonl", client_rows)

    if instrumented:
        records: list[dict[str, object]] = []
        if server_header is not None:
            records.append(server_header.to_dict())
        for srv in server_summaries or []:
            d = srv.to_dict()
            if p0_only:
                d = {
                    k: d[k]
                    for k in (
                        "event",
                        "uid",
                        "status",
                        "input_tokens",
                        "output_tokens",
                        "max_token_gap_ms",
                        "mean_token_gap_ms",
                        "num_token_gaps",
                    )
                }
            records.append(d)
        if not p0_only:
            for step in server_steps or []:
                records.append(step.to_dict())
        write_jsonl(run_dir / "server_metrics.jsonl", records)

    return run_dir


def _build_mixed_synthetic_records(
    *,
    ttft_offset: float,
    gap_offset: float,
    comp_offset: float,
    include_failures: bool,
    cached_tokens: int = 2,
) -> tuple[list[ClientRequestResult], list[ServerRequestSummary], list[ServerSchedulerStep]]:
    # 4 ok requests (2 short with one having output_tokens=1, 2 long) + optional 1 timeout + 1 http 500
    clients: list[ClientRequestResult] = [
        ClientRequestResult(
            req_id="mixed-00000",
            server_uid=10,
            request_class="short",
            scheduled_arrival_s=0.0,
            actual_send_s=0.001,
            dispatch_jitter_ms=1.0,
            ttft_ms=10.0 + ttft_offset,
            completion_latency_ms=100.0 + comp_offset,
            target_input_tokens=64,
            max_tokens=10,
            received_token_chunks=10,
            client_max_chunk_gap_ms=15.0 + gap_offset,
            status="ok",
            http_status=200,
            finish_reason="stop",
            error_msg=None,
        ),
        ClientRequestResult(
            req_id="mixed-00001",
            server_uid=11,
            request_class="short",
            scheduled_arrival_s=0.5,
            actual_send_s=0.502,
            dispatch_jitter_ms=2.0,
            ttft_ms=20.0 + ttft_offset,
            completion_latency_ms=120.0 + comp_offset,
            target_input_tokens=72,
            max_tokens=1,
            received_token_chunks=1,
            client_max_chunk_gap_ms=None,
            status="ok",
            http_status=200,
            finish_reason="stop",
            error_msg=None,
        ),
        ClientRequestResult(
            req_id="mixed-00002",
            server_uid=12,
            request_class="long",
            scheduled_arrival_s=1.0,
            actual_send_s=1.003,
            dispatch_jitter_ms=3.0,
            ttft_ms=40.0 + ttft_offset,
            completion_latency_ms=220.0 + comp_offset,
            target_input_tokens=1024,
            max_tokens=20,
            received_token_chunks=20,
            client_max_chunk_gap_ms=35.0 + gap_offset,
            status="ok",
            http_status=200,
            finish_reason="stop",
            error_msg=None,
        ),
        ClientRequestResult(
            req_id="mixed-00003",
            server_uid=13,
            request_class="long",
            scheduled_arrival_s=1.5,
            actual_send_s=1.504,
            dispatch_jitter_ms=4.0,
            ttft_ms=60.0 + ttft_offset,
            completion_latency_ms=300.0 + comp_offset,
            target_input_tokens=1100,
            max_tokens=25,
            received_token_chunks=25,
            client_max_chunk_gap_ms=55.0 + gap_offset,
            status="ok",
            http_status=200,
            finish_reason="stop",
            error_msg=None,
        ),
    ]
    summaries: list[ServerRequestSummary] = [
        ServerRequestSummary(
            uid=10,
            status="finished",
            input_tokens=64,
            output_tokens=10,
            max_token_gap_ms=12.0 + gap_offset,
            mean_token_gap_ms=5.0,
            num_token_gaps=9,
            enqueue_ts_ns=1000,
            first_prefill_ts_ns=3000,
            first_token_ts_ns=5000,
            finish_ts_ns=9000,
            queue_wait_ms=2.0,
            cached_tokens=cached_tokens,
        ),
        ServerRequestSummary(
            uid=11,
            status="finished",
            input_tokens=72,
            output_tokens=1,
            max_token_gap_ms=None,
            mean_token_gap_ms=None,
            num_token_gaps=0,
            enqueue_ts_ns=2000,
            first_prefill_ts_ns=6000,
            first_token_ts_ns=8000,
            finish_ts_ns=10000,
            queue_wait_ms=4.0,
            cached_tokens=cached_tokens,
        ),
        ServerRequestSummary(
            uid=12,
            status="finished",
            input_tokens=1024,
            output_tokens=20,
            max_token_gap_ms=30.0 + gap_offset,
            mean_token_gap_ms=8.0,
            num_token_gaps=19,
            enqueue_ts_ns=3000,
            first_prefill_ts_ns=9000,
            first_token_ts_ns=15000,
            finish_ts_ns=25000,
            queue_wait_ms=6.0,
            cached_tokens=cached_tokens,
        ),
        ServerRequestSummary(
            uid=13,
            status="finished",
            input_tokens=1100,
            output_tokens=25,
            max_token_gap_ms=50.0 + gap_offset,
            mean_token_gap_ms=11.0,
            num_token_gaps=24,
            enqueue_ts_ns=4000,
            first_prefill_ts_ns=12000,
            first_token_ts_ns=20000,
            finish_ts_ns=35000,
            queue_wait_ms=8.0,
            cached_tokens=cached_tokens,
        ),
    ]
    if include_failures:
        clients.extend(
            [
                ClientRequestResult(
                    req_id="mixed-00004",
                    server_uid=14,
                    request_class="short",
                    scheduled_arrival_s=2.0,
                    actual_send_s=2.005,
                    dispatch_jitter_ms=5.0,
                    ttft_ms=None,
                    completion_latency_ms=None,
                    target_input_tokens=68,
                    max_tokens=12,
                    received_token_chunks=0,
                    client_max_chunk_gap_ms=None,
                    status="timeout",
                    http_status=200,
                    finish_reason=None,
                    error_msg="Timed out",
                ),
                ClientRequestResult(
                    req_id="mixed-00005",
                    server_uid=None,
                    request_class="long",
                    scheduled_arrival_s=2.5,
                    actual_send_s=2.506,
                    dispatch_jitter_ms=6.0,
                    ttft_ms=None,
                    completion_latency_ms=None,
                    target_input_tokens=1200,
                    max_tokens=15,
                    received_token_chunks=0,
                    client_max_chunk_gap_ms=None,
                    status="http_error",
                    http_status=500,
                    finish_reason=None,
                    error_msg="HTTP 500",
                ),
            ]
        )
        summaries.append(
            ServerRequestSummary(
                uid=14,
                status="aborted",
                input_tokens=68,
                output_tokens=0,
                max_token_gap_ms=None,
                mean_token_gap_ms=None,
                num_token_gaps=0,
                cached_tokens=0,
            )
        )

    steps = [
        ServerSchedulerStep(
            step_idx=0,
            ts_ns=1000,
            phase="prefill",
            batch_size=1,
            batch_tokens=64,
            prefill_queue_len=1,
            decode_running_len=1,
            consec_prefill_count=1,
            fallback=False,
        ),
        ServerSchedulerStep(
            step_idx=1,
            ts_ns=2000,
            phase="prefill",
            batch_size=1,
            batch_tokens=1024,
            prefill_queue_len=0,
            decode_running_len=2,
            consec_prefill_count=2,
            fallback=False,
        ),
        ServerSchedulerStep(
            step_idx=2,
            ts_ns=3000,
            phase="decode",
            batch_size=2,
            batch_tokens=2,
            prefill_queue_len=0,
            decode_running_len=2,
            consec_prefill_count=0,
            fallback=True,
        ),
    ]
    return clients, summaries, steps


class TestStage3AnalyzePlotMatrix(unittest.TestCase):
    """Exact metric verification, audit defect coverage, and full local E2E pipeline."""

    def test_math_helpers(self) -> None:
        self.assertAlmostEqual(percentile_linear([10.0, 20.0, 30.0, 40.0], 50.0), 25.0, places=9)
        self.assertAlmostEqual(percentile_linear([12.0, 30.0, 50.0], 95.0), 48.0, places=9)
        self.assertEqual(percentile_linear([42.0], 95.0), 42.0)
        avg, sd = mean_std([10.0, 20.0, 30.0])
        self.assertAlmostEqual(avg, 20.0, places=9)
        self.assertAlmostEqual(sd, 10.0, places=9)
        self.assertEqual(mean_std([5.0]), (5.0, 0.0))

    def test_hand_calculated_metrics_and_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            runs_dir = tmp / "runs"
            out_dir = tmp / "analysis"

            pf_header = ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="prefill_first",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=16384,
                cache_type="radix",
                overlap_scheduling=True,
            )
            q1_header = ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="quota",
                prefill_quota=1,
                policy_params={"prefill_quota": 1},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=16384,
                cache_type="radix",
                overlap_scheduling=True,
            )

            # 3 repeats of instrumented prefill_first (with 1 timeout + 1 HTTP 500 + 1 output_tokens=1)
            pf_offsets = (0.0, 2.0, 4.0)
            for rep, delta in enumerate(pf_offsets, start=1):
                c_rows, s_rows, steps = _build_mixed_synthetic_records(
                    ttft_offset=delta,
                    gap_offset=delta * 2.0,
                    comp_offset=delta * 5.0,
                    include_failures=True,
                )
                _write_synthetic_run(
                    runs_dir,
                    policy="prefill_first",
                    quota_k=None,
                    instrumented=True,
                    repeat_id=rep,
                    makespan_s=10.0,
                    client_rows=c_rows,
                    server_header=pf_header,
                    server_summaries=s_rows,
                    server_steps=steps,
                )

            # 3 repeats of instrumented quota K=1
            q1_offsets = (1.0, 3.0, 5.0)
            for rep, delta in enumerate(q1_offsets, start=1):
                c_rows, s_rows, steps = _build_mixed_synthetic_records(
                    ttft_offset=delta,
                    gap_offset=delta,
                    comp_offset=delta * 3.0,
                    include_failures=False,
                )
                _write_synthetic_run(
                    runs_dir,
                    policy="quota",
                    quota_k=1,
                    instrumented=True,
                    repeat_id=rep,
                    makespan_s=8.0,
                    client_rows=c_rows,
                    server_header=q1_header,
                    server_summaries=s_rows,
                    server_steps=steps,
                )

            # 3 repeats of uninstrumented prefill_first (note client_max_chunk_gap_ms is populated!)
            noinst_offsets = (0.0, 1.0, 2.0)
            for rep, delta in enumerate(noinst_offsets, start=1):
                c_rows, _, _ = _build_mixed_synthetic_records(
                    ttft_offset=delta,
                    gap_offset=delta,
                    comp_offset=delta * 2.0,
                    include_failures=True,
                )
                _write_synthetic_run(
                    runs_dir,
                    policy="prefill_first",
                    quota_k=None,
                    instrumented=False,
                    repeat_id=rep,
                    makespan_s=9.0,
                    client_rows=c_rows,
                )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(runs_dir), "--output-dir", str(out_dir), "--strict"])
            self.assertEqual(rc, 0)

            audit = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["total_errors"], 0)
            self.assertEqual(audit["total_warnings"], 0)
            self.assertEqual(audit["valid_runs"], 9)

            per_run = _read_csv_map(out_dir / "per_run_metrics.csv", "run_id")
            r1 = per_run["mixed__rps2.0__prefill_first__inst__rep1"]
            # 6 requests total: 4 ok (tokens 10+1+20+25=56), 1 timeout, 1 http_error
            self.assertAlmostEqual(float(r1["failure_rate"]), 2.0 / 6.0, places=9)
            self.assertAlmostEqual(float(r1["timeout_rate"]), 1.0 / 6.0, places=9)
            self.assertAlmostEqual(float(r1["error_rate"]), 1.0 / 6.0, places=9)
            self.assertAlmostEqual(float(r1["ttft_mean_ms"]), (10.0 + 20.0 + 40.0 + 60.0) / 4.0, places=9)
            self.assertAlmostEqual(float(r1["ttft_p50_ms"]), 30.0, places=9)
            self.assertAlmostEqual(float(r1["ttft_p95_ms"]), 40.0 + 0.85 * 20.0, places=9)
            self.assertAlmostEqual(float(r1["completion_latency_p95_ms"]), 220.0 + 0.85 * 80.0, places=9)
            self.assertAlmostEqual(float(r1["output_throughput_tok_s"]), 56.0 / 10.0, places=9)
            # Server gap values exclude uid=11 (output_tokens=1, None): [12.0, 30.0, 50.0]
            # pos = 0.95 * 2 = 1.9 => 30.0 + 0.9 * (50.0 - 30.0) = 48.0
            self.assertAlmostEqual(float(r1["server_p95_max_token_gap_ms"]), 48.0, places=9)
            # Short server gap has only uid=10 (12.0) because uid=11 has output_tokens=1
            self.assertAlmostEqual(float(r1["short_server_p95_max_token_gap_ms"]), 12.0, places=9)
            # Long server gap has [30.0, 50.0] -> pos = 0.95 -> 49.0
            self.assertAlmostEqual(float(r1["long_server_p95_max_token_gap_ms"]), 49.0, places=9)
            self.assertAlmostEqual(float(r1["mean_queue_wait_ms"]), (2.0 + 4.0 + 6.0 + 8.0) / 4.0, places=9)
            self.assertAlmostEqual(float(r1["prefill_step_ratio"]), 2.0 / 3.0, places=9)
            self.assertEqual(int(r1["max_consec_prefill"]), 2)
            self.assertEqual(int(r1["fallback_steps"]), 1)

            # Uninstrumented run MUST have empty server gap (never client_max_chunk_gap_ms!)
            noinst1 = per_run["mixed__rps2.0__prefill_first__noinst__rep1"]
            self.assertEqual(noinst1["server_p95_max_token_gap_ms"], "")
            self.assertEqual(noinst1["short_server_p95_max_token_gap_ms"], "")
            self.assertEqual(noinst1["long_server_p95_max_token_gap_ms"], "")
            self.assertNotEqual(noinst1["client_p95_max_chunk_gap_ms"], "")

            # Verify aggregated Mean ± Std across 3 repeats of instrumented prefill_first
            agg_rows = _read_csv_rows(out_dir / "aggregated_metrics.csv")
            pf_inst_agg = next(
                row for row in agg_rows if row["policy_label"] == "prefill_first" and row["instrumented"] == "true"
            )
            pf_ttft_p95_repeats = [57.0 + d for d in pf_offsets]
            self.assertAlmostEqual(
                float(pf_inst_agg["ttft_p95_ms_mean"]), statistics.fmean(pf_ttft_p95_repeats), places=9
            )
            self.assertAlmostEqual(
                float(pf_inst_agg["ttft_p95_ms_std"]), statistics.stdev(pf_ttft_p95_repeats), places=9
            )
            pf_gap_repeats = [48.0 + 2.0 * d for d in pf_offsets]
            self.assertAlmostEqual(
                float(pf_inst_agg["server_p95_max_token_gap_ms_mean"]),
                statistics.fmean(pf_gap_repeats),
                places=9,
            )
            self.assertAlmostEqual(
                float(pf_inst_agg["server_p95_max_token_gap_ms_std"]),
                statistics.stdev(pf_gap_repeats),
                places=9,
            )

            # Verify overhead_summary.csv exact percentage delta
            oh_rows = _read_csv_rows(out_dir / "overhead_summary.csv")
            self.assertEqual(len(oh_rows), 1)
            oh = oh_rows[0]
            # inst ttft_mean across offsets (0,2,4) -> [32.5, 34.5, 36.5] => mean=34.5
            # noinst ttft_mean across offsets (0,1,2) -> [32.5, 33.5, 34.5] => mean=33.5
            expected_ttft_delta = (34.5 - 33.5) / 33.5 * 100.0
            self.assertAlmostEqual(float(oh["ttft_mean_ms_delta_pct"]), expected_ttft_delta, places=9)
            # inst tput=56/10=5.6, noinst tput=56/9=6.2222... => (5.6 - 56/9)/(56/9)*100 = -10.0%
            self.assertAlmostEqual(float(oh["output_throughput_tok_s_delta_pct"]), -10.0, places=9)

            summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("N/A", summary_md)
            self.assertIn("Instrumentation Overhead", summary_md)

    def test_audit_defects_and_p0_only_compatibility(self) -> None:
        base_header = ServerRunHeader(
            model_path="Qwen/Qwen3-0.6B",
            schedule_policy="prefill_first",
            prefill_quota=None,
            policy_params={},
            max_extend_tokens=512,
            max_running_req=32,
            max_seq_len_override=2048,
            num_page_override=16384,
            cache_type="radix",
            overlap_scheduling=True,
        )

        # (a) metadata vs ServerRunHeader mismatch
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            c_rows, s_rows, steps = _build_mixed_synthetic_records(
                ttft_offset=0.0, gap_offset=0.0, comp_offset=0.0, include_failures=False
            )
            bad_header = ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="prefill_first",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=256,  # mismatch vs metadata 512!
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=16384,
                cache_type="radix",
                overlap_scheduling=True,
            )
            _write_synthetic_run(
                tmp / "runs",
                client_rows=c_rows,
                server_header=bad_header,
                server_summaries=s_rows,
                server_steps=steps,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(tmp / "runs"), "--output-dir", str(tmp / "out"), "--strict"])
            self.assertEqual(rc, 1)
            report = json.loads((tmp / "out" / "audit_report.json").read_text(encoding="utf-8"))
            self.assertGreater(report["total_errors"], 0)
            self.assertIn("max_extend_tokens", report["runs"][0]["errors"][0])

        # (b) missing server_uid join for an ok client request
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            c_rows, s_rows, steps = _build_mixed_synthetic_records(
                ttft_offset=0.0, gap_offset=0.0, comp_offset=0.0, include_failures=False
            )
            _write_synthetic_run(
                tmp / "runs",
                client_rows=c_rows,
                server_header=base_header,
                server_summaries=s_rows[:-1],  # drop uid=13
                server_steps=steps,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(tmp / "runs"), "--output-dir", str(tmp / "out"), "--strict"])
            self.assertEqual(rc, 1)
            report = json.loads((tmp / "out" / "audit_report.json").read_text(encoding="utf-8"))
            self.assertTrue(any("missing from server_metrics.jsonl" in e for e in report["runs"][0]["errors"]))

        # (c) RadixCache pollution (cached_tokens=64 > 8)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            c_rows, s_rows, steps = _build_mixed_synthetic_records(
                ttft_offset=0.0, gap_offset=0.0, comp_offset=0.0, include_failures=False, cached_tokens=64
            )
            _write_synthetic_run(
                tmp / "runs",
                client_rows=c_rows,
                server_header=base_header,
                server_summaries=s_rows,
                server_steps=steps,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(tmp / "runs"), "--output-dir", str(tmp / "out"), "--strict"])
            self.assertEqual(rc, 1)
            report = json.loads((tmp / "out" / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["runs"][0]["max_cached_tokens"], 64)
            self.assertEqual(report["runs"][0]["num_cache_polluted"], 4)

        # (d) mismatched trace.sha256 across policies in same (workload, rps) group
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            c_rows, s_rows, steps = _build_mixed_synthetic_records(
                ttft_offset=0.0, gap_offset=0.0, comp_offset=0.0, include_failures=False
            )
            _write_synthetic_run(
                tmp / "runs",
                policy="prefill_first",
                trace_sha256="sha_aaa",
                client_rows=c_rows,
                server_header=base_header,
                server_summaries=s_rows,
                server_steps=steps,
            )
            _write_synthetic_run(
                tmp / "runs",
                policy="decode_first",
                trace_sha256="sha_bbb",
                client_rows=c_rows,
                server_header=ServerRunHeader(
                    model_path="Qwen/Qwen3-0.6B",
                    schedule_policy="decode_first",
                    prefill_quota=None,
                    policy_params={},
                    max_extend_tokens=512,
                    max_running_req=32,
                    max_seq_len_override=2048,
                    num_page_override=16384,
                    cache_type="radix",
                    overlap_scheduling=True,
                ),
                server_summaries=s_rows,
                server_steps=steps,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(tmp / "runs"), "--output-dir", str(tmp / "out"), "--strict"])
            self.assertEqual(rc, 1)
            report = json.loads((tmp / "out" / "audit_report.json").read_text(encoding="utf-8"))
            self.assertGreater(len(report["group_errors"]), 0)

        # (e) P0-only compatibility + advisory warnings (< 3 repeats & high jitter)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            c_rows, s_rows, steps = _build_mixed_synthetic_records(
                ttft_offset=0.0, gap_offset=0.0, comp_offset=0.0, include_failures=False
            )
            # Set jitter high on one request to trigger jitter warning
            c_rows[0].dispatch_jitter_ms = 75.0
            _write_synthetic_run(
                tmp / "runs",
                client_rows=c_rows,
                server_header=base_header,
                server_summaries=s_rows,
                server_steps=steps,
                p0_only=True,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_main(["--runs-dir", str(tmp / "runs"), "--output-dir", str(tmp / "out"), "--strict"])
            self.assertEqual(rc, 0)
            report = json.loads((tmp / "out" / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["total_errors"], 0)
            self.assertGreaterEqual(report["total_warnings"], 2)  # jitter + <3 repeats

    def test_full_pipeline_matrix_analyze_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            traces_dir = tmp / "traces"
            runs_dir = tmp / "runs"
            analysis_dir = tmp / "analysis"
            plots_dir = tmp / "plots"

            warmup_reqs, warmup_mode = generate_trace_requests(
                workload="warmup",
                seed=42,
                num_requests=2,
                warmup_spacing_s=0.02,
                warmup_max_tokens=4,
                short_input_range=(64, 72),
                long_input_range=(128, 160),
            )
            warmup_path, _, _ = write_trace_bundle(
                traces_dir / "warmup.jsonl",
                warmup_reqs,
                workload="warmup",
                seed=42,
                tokenizer_mode=warmup_mode,
                tokenizer_path=None,
                arrival_rate_rps=None,
                requested_num_requests=2,
                requested_duration_s=None,
                max_seq_len_override=2048,
            )

            mixed_reqs, mixed_mode = generate_trace_requests(
                workload="mixed",
                seed=77,
                num_requests=4,
                arrival_rate_rps=40.0,
                short_input_range=(64, 72),
                long_input_range=(128, 160),
                output_range=(4, 8),
            )
            mixed_path, _, _ = write_trace_bundle(
                traces_dir / "mixed.jsonl",
                mixed_reqs,
                workload="mixed",
                seed=77,
                tokenizer_mode=mixed_mode,
                tokenizer_path=None,
                arrival_rate_rps=40.0,
                requested_num_requests=4,
                requested_duration_s=None,
                max_seq_len_override=2048,
            )

            port = _find_free_port()
            matrix_cfg = {
                "output_root": str(runs_dir),
                "host": "127.0.0.1",
                "port": port,
                "server_command": ["python", "-m", "benchmark.mock_server"],
                "server_flavor": "mock",
                "extra_server_args": ["--base-prefill-ms", "4.0", "--base-decode-ms", "1.5", "--stall-ms", "2.0"],
                "model_path": "Qwen/Qwen3-0.6B",
                "minisgl_commit": "9a91cfafe754aa85daee49998176275667eb58f2",
                "gpu_name": "MockGPU",
                "startup_timeout_s": 15.0,
                "request_timeout_s": 15.0,
                "idle_flush_wait_s": 0.1,
                "fixed_server_config": {
                    "max_extend_tokens": 512,
                    "max_running_req": 32,
                    "max_seq_len_override": 2048,
                    "num_page_override": 16384,
                    "cache_type": "radix",
                    "overlap_scheduling": True,
                },
                "warmup_trace": str(warmup_path),
                "workloads": [
                    {"workload": "mixed", "arrival_rate_rps": 40.0, "trace": str(mixed_path)}
                ],
                "policies": [
                    {"policy": "prefill_first", "quota_k": None},
                    {"policy": "quota", "quota_k": 1},
                ],
                "repeats": 2,
                "overhead_runs": [
                    {
                        "workload": "mixed",
                        "arrival_rate_rps": 40.0,
                        "trace": str(mixed_path),
                        "policy": "prefill_first",
                        "quota_k": None,
                        "repeats": 2,
                    }
                ],
            }
            config_path = tmp / "matrix.json"
            config_path.write_text(json.dumps(matrix_cfg, indent=2), encoding="utf-8")

            # 1) --dry-run creates nothing
            dry_buf = io.StringIO()
            with contextlib.redirect_stdout(dry_buf):
                rc_dry = matrix_main(["--config", str(config_path), "--dry-run"])
            self.assertEqual(rc_dry, 0)
            self.assertFalse(runs_dir.exists())
            self.assertIn("Dry-run planned 6 runs", dry_buf.getvalue())

            # 2) Full matrix execution
            run_buf = io.StringIO()
            with contextlib.redirect_stdout(run_buf):
                rc_run = matrix_main(["--config", str(config_path)])
            self.assertEqual(rc_run, 0)

            summary = json.loads((runs_dir / "matrix_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total_planned"], 6)
            self.assertEqual(summary["succeeded"], 6)
            self.assertEqual(summary["skipped"], 0)
            self.assertEqual(summary["failed"], 0)

            expected_run_ids = [
                "mixed__rps40.0__prefill_first__inst__rep1",
                "mixed__rps40.0__prefill_first__inst__rep2",
                "mixed__rps40.0__quota_k1__inst__rep1",
                "mixed__rps40.0__quota_k1__inst__rep2",
                "mixed__rps40.0__prefill_first__noinst__rep1",
                "mixed__rps40.0__prefill_first__noinst__rep2",
            ]
            mtimes_before: dict[str, int] = {}
            for rid in expected_run_ids:
                rdir = runs_dir / rid
                self.assertTrue((rdir / "metadata.json").is_file())
                self.assertTrue((rdir / "client_results.jsonl").is_file())
                self.assertTrue((rdir / "server.log").is_file())
                mtimes_before[rid] = (rdir / "server.log").stat().st_mtime_ns
                if "__inst__" in rid:
                    self.assertTrue((rdir / "server_metrics.jsonl").is_file())
                else:
                    self.assertFalse((rdir / "server_metrics.jsonl").exists())

            # 3) --resume skips all 6 runs without restarting servers
            resume_buf = io.StringIO()
            with contextlib.redirect_stdout(resume_buf):
                rc_resume = matrix_main(["--config", str(config_path), "--resume"])
            self.assertEqual(rc_resume, 0)
            resume_summary = json.loads((runs_dir / "matrix_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(resume_summary["skipped"], 6)
            self.assertEqual(resume_summary["succeeded"], 0)
            self.assertEqual(resume_summary["failed"], 0)
            for rid in expected_run_ids:
                self.assertEqual((runs_dir / rid / "server.log").stat().st_mtime_ns, mtimes_before[rid])

            # 4) analyze.py --strict passes with 0 errors
            analyze_buf = io.StringIO()
            with contextlib.redirect_stdout(analyze_buf):
                rc_an = analyze_main(
                    ["--runs-dir", str(runs_dir), "--output-dir", str(analysis_dir), "--strict"]
                )
            self.assertEqual(rc_an, 0)
            for fname in (
                "per_run_metrics.csv",
                "aggregated_metrics.csv",
                "overhead_summary.csv",
                "audit_report.json",
                "summary.md",
            ):
                fpath = analysis_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing {fname}")
                self.assertGreater(fpath.stat().st_size, 0)

            audit = json.loads((analysis_dir / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["total_errors"], 0)
            self.assertEqual(audit["valid_runs"], 6)

            # 5) plot_results.py generates all 5 non-empty PNG figures
            plot_buf = io.StringIO()
            with contextlib.redirect_stdout(plot_buf):
                rc_plot = plot_main(["--analysis-dir", str(analysis_dir), "--output-dir", str(plots_dir)])
            self.assertEqual(rc_plot, 0)

            expected_pngs = (
                "latency_vs_rps_mixed.png",
                "tradeoff_mixed.png",
                "high_load_comparison_mixed.png",
                "overhead_comparison.png",
                "scheduler_diagnostics_mixed.png",
            )
            for png_name in expected_pngs:
                png_path = plots_dir / png_name
                self.assertTrue(png_path.is_file(), f"Missing plot {png_name}")
                self.assertGreater(png_path.stat().st_size, 1000, f"Empty plot {png_name}")

    def test_server_launch_env_and_pass_policy_flags(self) -> None:
        run = PlannedRun(
            run_id="mixed__rps2.0__quota_k2__inst__rep1",
            run_dir=Path("experiments/runs/mixed__rps2.0__quota_k2__inst__rep1"),
            workload="mixed",
            arrival_pattern="poisson",
            arrival_rate_rps=2.0,
            trace_path=Path("experiments/traces/mixed.jsonl"),
            warmup_trace_path=None,
            policy="quota",
            quota_k=2,
            policy_label="quota_k2",
            instrumented=True,
            repeat_id=1,
        )

        # (a) Explicit MINISGL_DISABLE_OVERLAP_SCHEDULING="0" even if parent env has "1"
        cfg_overlap_true = {
            "host": "127.0.0.1",
            "port": 1919,
            "server_command": ["python", "-m", "minisgl"],
            "server_flavor": "minisgl",
            "model_path": "Qwen/Qwen3-0.6B",
            "fixed_server_config": {"overlap_scheduling": True},
        }
        with mock.patch.dict(os.environ, {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "1"}):
            cmd, env = _build_server_launch(cfg_overlap_true, run)
        self.assertEqual(env["MINISGL_DISABLE_OVERLAP_SCHEDULING"], "0")
        self.assertTrue(env["PYTHONPATH"].split(os.pathsep)[0] == _REPO_ROOT)
        self.assertIn("--schedule-policy", cmd)
        self.assertIn("--prefill-quota", cmd)

        # Also check overlap_scheduling=False sets "1"
        cfg_overlap_false = {
            **cfg_overlap_true,
            "fixed_server_config": {"overlap_scheduling": False},
        }
        with mock.patch.dict(os.environ, {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "0"}):
            _, env_off = _build_server_launch(cfg_overlap_false, run)
        self.assertEqual(env_off["MINISGL_DISABLE_OVERLAP_SCHEDULING"], "1")

        # (b) pass_policy_flags=False omits --schedule-policy and --prefill-quota
        cfg_unmodified = {
            **cfg_overlap_true,
            "pass_policy_flags": False,
        }
        cmd_pilot, _ = _build_server_launch(cfg_unmodified, run)
        self.assertNotIn("--schedule-policy", cmd_pilot)
        self.assertNotIn("--prefill-quota", cmd_pilot)
        self.assertIn("--metrics-output", cmd_pilot)


if __name__ == "__main__":
    unittest.main()
