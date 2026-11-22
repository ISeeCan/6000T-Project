"""End-to-end integration and HTTP/SSE framing tests for mock_server and run_benchmark."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.generate_traces import generate_trace_requests, write_trace_bundle
from benchmark.mock_server import main as mock_server_main
from benchmark.run_benchmark import (
    _StreamState,
    _parse_base_url,
    consume_http_sse_response,
    fetch_model_id,
    main as run_benchmark_main,
    run_benchmark,
)
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    TraceRequest,
    parse_server_metrics_jsonl,
    read_jsonl,
    sha256_file,
    write_jsonl,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server_ready(base_url: str, proc: subprocess.Popen[bytes], log_path: Path) -> None:
    deadline = time.monotonic() + 12.0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            logs = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(
                f"mock_server exited early with code {proc.returncode}. Logs:\n{logs}"
            )
        try:
            asyncio.run(fetch_model_id(base_url, timeout_s=1.0))
            return
        except Exception as exc:
            last_err = exc
            time.sleep(0.1)
    logs = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    raise RuntimeError(f"Timed out waiting for mock_server at {base_url}: {last_err}\nLogs:\n{logs}")


@contextlib.contextmanager
def _running_mock_server(extra_args: list[str], tmp_dir: Path):
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = tmp_dir / f"mock_server_{port}.log"
    cmd = [
        sys.executable,
        "-m",
        "benchmark.mock_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
        *extra_args,
    ]
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=_REPO_ROOT,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_server_ready(base_url, proc, log_path)
            yield base_url, proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _encode_http_chunk(payload: bytes) -> bytes:
    return f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n"


def _wait_for_metrics_summaries(metrics_path: Path, expected_count: int, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if metrics_path.is_file():
            try:
                _, summaries, _ = parse_server_metrics_jsonl(metrics_path)
                if len(summaries) >= expected_count:
                    return
            except Exception:
                pass
        time.sleep(0.05)


class TestRunnerEndToEnd(unittest.TestCase):
    """End-to-end integration tests with mock_server and pure-stdlib run_benchmark."""

    def test_happy_path_warmup_mixed_and_server_metrics_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            warmup_reqs, warmup_mode = generate_trace_requests(
                workload="warmup",
                seed=42,
                num_requests=4,
                warmup_spacing_s=0.02,
                warmup_max_tokens=4,
                short_input_range=(64, 80),
                long_input_range=(128, 160),
            )
            warmup_path, _, _ = write_trace_bundle(
                tmp / "warmup.jsonl",
                warmup_reqs,
                workload="warmup",
                seed=42,
                tokenizer_mode=warmup_mode,
                tokenizer_path=None,
                arrival_rate_rps=None,
                requested_num_requests=4,
                requested_duration_s=None,
                max_seq_len_override=2048,
            )

            measured_reqs, measured_mode = generate_trace_requests(
                workload="mixed",
                seed=101,
                num_requests=8,
                arrival_rate_rps=40.0,
                short_input_range=(64, 80),
                long_input_range=(128, 160),
                output_range=(4, 12),
            )
            trace_path, _, _ = write_trace_bundle(
                tmp / "mixed.jsonl",
                measured_reqs,
                workload="mixed",
                seed=101,
                tokenizer_mode=measured_mode,
                tokenizer_path=None,
                arrival_rate_rps=40.0,
                requested_num_requests=8,
                requested_duration_s=None,
                max_seq_len_override=2048,
            )

            metrics_path = tmp / "server_metrics.jsonl"
            run_dir = tmp / "runs" / "mixed__rps40.0__quota_k2__inst__rep1"
            server_args = [
                "--schedule-policy",
                "quota",
                "--prefill-quota",
                "2",
                "--metrics-output",
                str(metrics_path),
                "--empty-chunk-every",
                "3",
                "--base-prefill-ms",
                "4.0",
                "--base-decode-ms",
                "1.5",
                "--stall-ms",
                "2.0",
            ]

            with _running_mock_server(server_args, tmp) as (base_url, _proc):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_benchmark_main(
                        [
                            "--base-url",
                            base_url,
                            "--trace",
                            str(trace_path),
                            "--warmup-trace",
                            str(warmup_path),
                            "--output-dir",
                            str(run_dir),
                            "--policy",
                            "quota",
                            "--quota-k",
                            "2",
                            "--instrumented",
                            "--save-outputs",
                        ]
                    )
                self.assertEqual(rc, 0)
                _wait_for_metrics_summaries(metrics_path, 12)

            results = read_jsonl(run_dir / "client_results.jsonl", ClientRequestResult)
            self.assertEqual(len(results), 8)
            self.assertEqual([r.req_id for r in results], [r.req_id for r in measured_reqs])

            meta = RunMetadata.from_dict(json.loads((run_dir / "metadata.json").read_text(encoding="utf-8")))
            self.assertEqual(meta.trace["sha256"], sha256_file(trace_path))
            self.assertEqual(meta.trace["warmup_requests"], 4)
            self.assertEqual(meta.trace["warmup_ok"], 4)
            self.assertTrue(meta.sampling["ignore_eos"])
            self.assertTrue(meta.experiment["instrumented"])
            self.assertEqual(meta.experiment["policy"], "quota")
            self.assertEqual(meta.experiment["quota_k"], 2)
            self.assertIsNotNone(meta.timing["makespan_s"])

            header, summaries, steps = parse_server_metrics_jsonl(metrics_path)
            self.assertIsNotNone(header)
            assert header is not None
            self.assertEqual(header.schedule_policy, "quota")
            self.assertEqual(header.prefill_quota, 2)
            self.assertEqual(len(summaries), 12)
            self.assertGreater(len(steps), 0)

            summary_by_uid = {s.uid: s for s in summaries}
            self.assertEqual(len(summary_by_uid), 12)

            measured_uids = {r.server_uid for r in results}
            self.assertNotIn(None, measured_uids)
            self.assertEqual(len(measured_uids), 8)
            self.assertTrue(measured_uids.isdisjoint({0, 1, 2, 3}))

            for req, res in zip(measured_reqs, results):
                self.assertEqual(res.status, "ok")
                self.assertEqual(res.http_status, 200)
                self.assertEqual(res.finish_reason, "stop")
                assert res.server_uid is not None
                srv = summary_by_uid[res.server_uid]
                self.assertEqual(srv.status, "finished")
                self.assertEqual(res.received_token_chunks, req.max_tokens)
                self.assertEqual(srv.output_tokens, req.max_tokens)
                self.assertIsNotNone(res.ttft_ms)
                self.assertIsNotNone(res.completion_latency_ms)
                assert res.ttft_ms is not None and res.completion_latency_ms is not None
                self.assertGreater(res.ttft_ms, 0.0)
                self.assertGreaterEqual(res.completion_latency_ms, res.ttft_ms)
                self.assertIsNotNone(res.client_max_chunk_gap_ms)

            outputs = read_jsonl(run_dir / "outputs.jsonl")
            self.assertEqual(len(outputs), 8)
            for row in outputs:
                self.assertTrue(row["output_text"].strip())

    def test_error_and_timeout_resilience_plus_quota_validation(self) -> None:
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            self.assertNotEqual(mock_server_main(["--schedule-policy", "quota"]), 0)
            self.assertNotEqual(
                mock_server_main(["--schedule-policy", "quota", "--prefill-quota", "0"]),
                0,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Stagger arrivals slightly (35ms apart) so HTTP requests hit server in deterministic 1..6 order.
            reqs = [
                TraceRequest(
                    req_id=f"resilience-{idx:05d}",
                    arrival_offset_s=round(idx * 0.035, 6),
                    prompt=f"nonce{idx}-resilience: alpha beta gamma delta",
                    target_input_tokens=64,
                    max_tokens=5,
                    request_class="short",
                )
                for idx in range(6)
            ]
            trace_path = write_jsonl(tmp / "resilience.jsonl", reqs)
            run_dir = tmp / "runs" / "resilience"

            server_args = [
                "--fail-every",
                "3",
                "--hang-every",
                "4",
                "--base-prefill-ms",
                "4.0",
                "--base-decode-ms",
                "1.0",
                "--stall-ms",
                "0.0",
            ]
            with _running_mock_server(server_args, tmp) as (base_url, _proc):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_benchmark_main(
                        [
                            "--base-url",
                            base_url,
                            "--trace",
                            str(trace_path),
                            "--output-dir",
                            str(run_dir),
                            "--timeout-s",
                            "0.35",
                        ]
                    )
                self.assertEqual(rc, 0)

            results = read_jsonl(run_dir / "client_results.jsonl", ClientRequestResult)
            self.assertEqual(len(results), 6)

            http_errors = [r for r in results if r.status == "http_error"]
            timeouts = [r for r in results if r.status == "timeout"]
            ok_reqs = [r for r in results if r.status == "ok"]

            # Across 1-based requests 1..6 with --fail-every 3 --hang-every 4:
            # #3 and #6 -> HTTP 500 (2 errors), #4 -> hang (1 timeout), #1/#2/#5 -> ok (3 ok).
            self.assertEqual(len(http_errors), 2)
            for err in http_errors:
                self.assertEqual(err.http_status, 500)
                self.assertIsNone(err.server_uid)
                self.assertIsNone(err.completion_latency_ms)

            self.assertEqual(len(timeouts), 1)
            self.assertIsNone(timeouts[0].completion_latency_ms)
            self.assertIsNotNone(timeouts[0].error_msg)

            self.assertEqual(len(ok_reqs), 3)
            for r in ok_reqs:
                self.assertEqual(r.received_token_chunks, 5)
                self.assertIsNotNone(r.server_uid)

    def test_uninstrumented_and_p0_only_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            reqs, mode = generate_trace_requests(
                workload="short",
                seed=19,
                num_requests=4,
                arrival_rate_rps=40.0,
                short_input_range=(64, 72),
                output_range=(3, 5),
            )
            trace_path, _, _ = write_trace_bundle(
                tmp / "short.jsonl",
                reqs,
                workload="short",
                seed=19,
                tokenizer_mode=mode,
                tokenizer_path=None,
                arrival_rate_rps=40.0,
                requested_num_requests=4,
                requested_duration_s=None,
                max_seq_len_override=2048,
            )

            # 1) Uninstrumented server (no --metrics-output)
            noinst_dir = tmp / "runs" / "noinst"
            with _running_mock_server(
                ["--base-prefill-ms", "3.0", "--base-decode-ms", "1.0", "--stall-ms", "0.0"],
                tmp,
            ) as (base_url, _proc):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_benchmark_main(
                        [
                            "--base-url",
                            base_url,
                            "--trace",
                            str(trace_path),
                            "--output-dir",
                            str(noinst_dir),
                        ]
                    )
                self.assertEqual(rc, 0)

            self.assertFalse((tmp / "server_metrics.jsonl").exists())
            noinst_meta = RunMetadata.from_dict(
                json.loads((noinst_dir / "metadata.json").read_text(encoding="utf-8"))
            )
            self.assertFalse(noinst_meta.experiment["instrumented"])
            noinst_results = read_jsonl(noinst_dir / "client_results.jsonl", ClientRequestResult)
            self.assertEqual(len(noinst_results), 4)
            self.assertTrue(all(r.status == "ok" for r in noinst_results))

            # 2) P0-only instrumented server (--metrics-output + --p0-only)
            p0_metrics = tmp / "p0_metrics.jsonl"
            p0_dir = tmp / "runs" / "p0"
            with _running_mock_server(
                [
                    "--metrics-output",
                    str(p0_metrics),
                    "--p0-only",
                    "--base-prefill-ms",
                    "3.0",
                    "--base-decode-ms",
                    "1.0",
                    "--stall-ms",
                    "0.0",
                ],
                tmp,
            ) as (base_url, _proc):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_benchmark_main(
                        [
                            "--base-url",
                            f"{base_url}/v1",
                            "--trace",
                            str(trace_path),
                            "--output-dir",
                            str(p0_dir),
                            "--instrumented",
                            "--allow-eos",
                        ]
                    )
                self.assertEqual(rc, 0)
                _wait_for_metrics_summaries(p0_metrics, 4)

            p0_meta = RunMetadata.from_dict(
                json.loads((p0_dir / "metadata.json").read_text(encoding="utf-8"))
            )
            self.assertFalse(p0_meta.sampling["ignore_eos"])
            self.assertEqual(p0_meta.trace["warmup_ok"], 0)

            header, summaries, steps = parse_server_metrics_jsonl(p0_metrics)
            self.assertIsNotNone(header)
            self.assertEqual(steps, [])
            self.assertEqual(len(summaries), 4)
            for s in summaries:
                self.assertIsNone(s.enqueue_ts_ns)
                self.assertIsNone(s.first_prefill_ts_ns)
                self.assertIsNone(s.first_token_ts_ns)
                self.assertIsNone(s.finish_ts_ns)
                self.assertIsNone(s.queue_wait_ms)
                self.assertIsNone(s.cached_tokens)

    def test_fragmented_chunked_sse_stream_framing(self) -> None:
        sse_payload = (
            ": keepalive comment\n\n"
            + "data: "
            + json.dumps(
                {
                    "id": "cmpl-7",
                    "object": "text_completion.chunk",
                    "choices": [{"delta": {"role": "assistant", "content": "你好"}, "index": 0, "finish_reason": None}],
                },
                ensure_ascii=False,
            )
            + "\n\n"
            + "data: "
            + json.dumps(
                {
                    "id": "cmpl-7",
                    "object": "text_completion.chunk",
                    "choices": [{"delta": {}, "index": 0, "finish_reason": None}],
                }
            )
            + "\n\n"
            + "data: "
            + json.dumps(
                {
                    "id": "cmpl-7",
                    "object": "text_completion.chunk",
                    "choices": [{"delta": {"content": " world"}, "index": 0, "finish_reason": None}],
                }
            )
            + "\n\n"
            + "data: "
            + json.dumps(
                {
                    "id": "cmpl-7",
                    "object": "text_completion.chunk",
                    "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                }
            )
            + "\n\n"
            + "data: [DONE]\n\n"
        ).encode("utf-8")

        # Slice the SSE bytes into tiny 5-byte HTTP chunks (splitting JSON lines and UTF-8 bytes!)
        chunked_body = bytearray()
        for offset in range(0, len(sse_payload), 5):
            chunked_body.extend(_encode_http_chunk(sse_payload[offset : offset + 5]))
        chunked_body.extend(b"0\r\n\r\n")

        raw_response = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream; charset=utf-8\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            + bytes(chunked_body)
        )

        async def _run_parse(raw: bytes) -> _StreamState:
            reader = asyncio.StreamReader()
            reader.feed_data(raw)
            reader.feed_eof()
            state = _StreamState()
            await consume_http_sse_response(reader, state, save_outputs=True)
            return state

        state = asyncio.run(_run_parse(raw_response))
        self.assertEqual(state.status, "ok")
        self.assertEqual(state.http_status, 200)
        self.assertEqual(state.server_uid, 7)
        self.assertEqual(state.received_token_chunks, 3)
        self.assertEqual(state.finish_reason, "stop")
        self.assertEqual("".join(state.output_parts), "你好 world")
        self.assertIsNotNone(state.first_token_ts_ns)
        self.assertIsNotNone(state.client_max_chunk_gap_ns)

        # Verify truncated stream without [DONE] or finish_reason becomes stream_error
        truncated_body = _encode_http_chunk(
            b'data: {"id": "cmpl-9", "choices": [{"delta": {"content": "hi"}, "finish_reason": null}]}\n\n'
        ) + b"0\r\n\r\n"
        truncated_http = (
            b"HTTP/1.1 200 OK\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            + truncated_body
        )
        truncated_state = asyncio.run(_run_parse(truncated_http))
        self.assertEqual(truncated_state.status, "stream_error")
        self.assertEqual(truncated_state.server_uid, 9)
        self.assertEqual(truncated_state.received_token_chunks, 1)

        # Verify non-numeric SSE id suffix leaves server_uid=None without breaking status="ok"
        non_numeric_body = (
            _encode_http_chunk(
                b'data: {"id": "chatcmpl-abc", "choices": [{"delta": {"content": "ok"}, "finish_reason": null}]}\n\n'
            )
            + _encode_http_chunk(
                b'data: {"id": "chatcmpl-abc", "choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
            )
            + _encode_http_chunk(b"data: [DONE]\n\n")
            + b"0\r\n\r\n"
        )
        non_numeric_http = (
            b"HTTP/1.1 200 OK\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            + non_numeric_body
        )
        non_numeric_state = asyncio.run(_run_parse(non_numeric_http))
        self.assertEqual(non_numeric_state.status, "ok")
        self.assertIsNone(non_numeric_state.server_uid)
        self.assertEqual(non_numeric_state.received_token_chunks, 1)
        self.assertEqual(non_numeric_state.finish_reason, "stop")

    def test_base_url_normalization_repeat_id_and_warmup_fail_fast(self) -> None:
        self.assertEqual(_parse_base_url("http://127.0.0.1:1919"), ("http", "127.0.0.1", 1919, ""))
        self.assertEqual(_parse_base_url("http://127.0.0.1:1919/v1"), ("http", "127.0.0.1", 1919, ""))
        self.assertEqual(_parse_base_url("http://127.0.0.1:1919/v1/"), ("http", "127.0.0.1", 1919, ""))
        self.assertEqual(_parse_base_url("http://127.0.0.1:1919/proxy/v1/"), ("http", "127.0.0.1", 1919, "/proxy"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            warmup_reqs, _ = generate_trace_requests(
                workload="warmup",
                seed=7,
                num_requests=2,
                warmup_spacing_s=0.01,
                warmup_max_tokens=3,
                short_input_range=(64, 72),
                long_input_range=(128, 144),
            )
            warmup_path = write_jsonl(tmp / "warmup.jsonl", warmup_reqs)
            measured_reqs, _ = generate_trace_requests(
                workload="short",
                seed=7,
                num_requests=2,
                arrival_rate_rps=40.0,
                short_input_range=(64, 72),
                output_range=(3, 4),
            )
            trace_path = write_jsonl(tmp / "short.jsonl", measured_reqs)
            run_dir = tmp / "runs" / "warmup_fail"

            with self.assertRaises(ValueError):
                asyncio.run(
                    run_benchmark(
                        base_url="http://127.0.0.1:1919",
                        trace_path=trace_path,
                        output_dir=run_dir,
                        repeat_id=0,
                    )
                )

            with _running_mock_server(
                ["--fail-every", "1", "--base-prefill-ms", "2.0", "--base-decode-ms", "1.0", "--stall-ms", "0.0"],
                tmp,
            ) as (base_url, _proc):
                with self.assertRaises(RuntimeError) as ctx:
                    run_benchmark_main(
                        [
                            "--base-url",
                            f"{base_url}/v1",
                            "--trace",
                            str(trace_path),
                            "--warmup-trace",
                            str(warmup_path),
                            "--output-dir",
                            str(run_dir),
                        ]
                    )
                self.assertIn("Warm-up failed", str(ctx.exception))
            self.assertFalse((run_dir / "client_results.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
