"""Integration tests for the optional local Web Console (stdlib urllib + real uvicorn)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _http_request(
    url: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib_request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib_error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), resp_headers, exc.read()


def _wait_for_web_ui(base_url: str, proc: subprocess.Popen[bytes], log_path: Path) -> None:
    deadline = time.monotonic() + 12.0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            logs = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            raise RuntimeError(f"web_ui exited early with code {proc.returncode}:\n{logs}")
        try:
            code, _, _ = _http_request(f"{base_url}/api/workspace", timeout_s=1.0)
            if code == 200:
                return
        except Exception as exc:
            last_err = exc
        time.sleep(0.1)
    logs = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise RuntimeError(f"Timed out waiting for web_ui at {base_url}: {last_err}\n{logs}")


@contextlib.contextmanager
def _running_web_ui(repo_root: Path, log_dir: Path):
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = log_dir / f"web_ui_{port}.log"
    cmd = [
        sys.executable,
        "-m",
        "benchmark.web_ui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--repo-root",
        str(repo_root),
        "--log-level",
        "warning",
    ]
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=_REPO_ROOT,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_web_ui(base_url, proc, log_path)
            yield base_url
        finally:
            with contextlib.suppress(Exception):
                _http_request(f"{base_url}/api/jobs/stop", method="POST", timeout_s=3.0)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _poll_job_until_done(base_url: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        code, _, raw = _http_request(f"{base_url}/api/jobs/current", timeout_s=5.0)
        if code != 200:
            raise AssertionError(f"GET /api/jobs/current returned {code}: {raw!r}")
        snapshot = json.loads(raw.decode("utf-8"))
        if snapshot["status"] != "running":
            return snapshot
        time.sleep(0.2)
    raise AssertionError(f"Job did not finish within {timeout_s}s")


class TestWebUIConsole(unittest.TestCase):
    """End-to-end integration tests for benchmark.web_ui using stdlib urllib."""

    def test_static_page_workspace_trace_gen_and_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir(parents=True, exist_ok=True)

            with _running_web_ui(repo_root, tmp) as base_url:
                code, headers, body = _http_request(f"{base_url}/")
                self.assertEqual(code, 200)
                self.assertIn("text/html", headers.get("content-type", ""))
                self.assertIn("DSAA 6000T Team-11", body.decode("utf-8"))

                code, _, raw_ws = _http_request(f"{base_url}/api/workspace")
                self.assertEqual(code, 200)
                ws = json.loads(raw_ws.decode("utf-8"))
                self.assertEqual(ws["defaults"]["traces_dir"], "experiments/traces")
                self.assertEqual(ws["traces"], [])
                self.assertEqual(ws["configs"], [])
                self.assertEqual(ws["run_dirs"]["count"], 0)

                # Generate warmup + mixed traces via API
                code, _, raw_warm = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "warmup",
                        "output_name": "warmup.jsonl",
                        "seed": 42,
                        "num_requests": 2,
                        "short_min_input": 64,
                        "short_max_input": 72,
                        "long_min_input": 128,
                        "long_max_input": 160,
                    },
                )
                self.assertEqual(code, 200, raw_warm.decode("utf-8", errors="replace"))
                warm_res = json.loads(raw_warm.decode("utf-8"))
                self.assertTrue(warm_res["ok"])
                self.assertEqual(warm_res["trace_path"], "experiments/traces/warmup.jsonl")

                code, _, raw_mix = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "mixed",
                        "output_name": "mixed.jsonl",
                        "seed": 7,
                        "arrival_rate_rps": 40.0,
                        "num_requests": 4,
                        "short_min_input": 64,
                        "short_max_input": 72,
                        "long_min_input": 128,
                        "long_max_input": 160,
                        "min_output": 4,
                        "max_output": 6,
                    },
                )
                self.assertEqual(code, 200, raw_mix.decode("utf-8", errors="replace"))

                # Validation error (impossible sequence bounds -> HTTP 400)
                bad_code, _, _ = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "short",
                        "output_name": "bad.jsonl",
                        "short_max_input": 2000,
                        "max_output": 200,
                        "max_seq_len_override": 2048,
                    },
                )
                self.assertEqual(bad_code, 400)

                # Path traversal rejections
                esc_code, _, _ = _http_request(
                    f"{base_url}/api/configs/save",
                    method="POST",
                    json_body={
                        "name": "../escape.json",
                        "config": {
                            "workloads": [{"workload": "mixed", "arrival_rate_rps": 40.0, "trace": "experiments/traces/mixed.jsonl"}],
                            "policies": [{"policy": "prefill_first", "quota_k": None}],
                            "repeats": 1,
                        },
                    },
                )
                self.assertEqual(esc_code, 400)
                self.assertFalse((repo_root / "experiments" / "escape.json").exists())

                esc_trace_code, _, _ = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={"workload": "sanity", "output_path": "../escape.jsonl"},
                )
                self.assertEqual(esc_trace_code, 400)

                plot_esc_code, _, _ = _http_request(f"{base_url}/api/plots/..%2Fsecret.png")
                self.assertIn(plot_esc_code, (400, 404))

                plot_dir_esc_code, _, _ = _http_request(
                    f"{base_url}/api/plots/secret.png?analysis_dir={urllib_parse.quote('../../outside')}"
                )
                self.assertEqual(plot_dir_esc_code, 400)

    def test_full_web_ui_workflow_dry_run_matrix_analyze_plots_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir(parents=True, exist_ok=True)
            mock_port = _find_free_port()

            with _running_web_ui(repo_root, tmp) as base_url:
                # 1) Generate warmup + mixed traces
                c1, _, _ = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "warmup",
                        "output_name": "warmup.jsonl",
                        "seed": 42,
                        "num_requests": 2,
                        "short_min_input": 64,
                        "short_max_input": 72,
                        "long_min_input": 128,
                        "long_max_input": 160,
                    },
                )
                self.assertEqual(c1, 200)

                c2, _, _ = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "mixed",
                        "output_name": "mixed.jsonl",
                        "seed": 11,
                        "arrival_rate_rps": 40.0,
                        "num_requests": 4,
                        "short_min_input": 64,
                        "short_max_input": 72,
                        "long_min_input": 128,
                        "long_max_input": 160,
                        "min_output": 4,
                        "max_output": 6,
                    },
                )
                self.assertEqual(c2, 200)

                # 2) Save mock matrix config
                matrix_cfg = {
                    "output_root": "experiments/runs",
                    "host": "127.0.0.1",
                    "port": mock_port,
                    "server_command": ["python", "-m", "benchmark.mock_server"],
                    "server_flavor": "mock",
                    "extra_server_args": [
                        "--base-prefill-ms",
                        "4.0",
                        "--base-decode-ms",
                        "1.5",
                        "--stall-ms",
                        "2.0",
                    ],
                    "model_path": "Qwen/Qwen3-0.6B",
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
                    "warmup_trace": "experiments/traces/warmup.jsonl",
                    "workloads": [
                        {
                            "workload": "mixed",
                            "arrival_rate_rps": 40.0,
                            "trace": "experiments/traces/mixed.jsonl",
                        }
                    ],
                    "policies": [
                        {"policy": "prefill_first", "quota_k": None},
                        {"policy": "quota", "quota_k": 1},
                    ],
                    "repeats": 1,
                    "overhead_runs": [
                        {
                            "workload": "mixed",
                            "arrival_rate_rps": 40.0,
                            "trace": "experiments/traces/mixed.jsonl",
                            "policy": "prefill_first",
                            "quota_k": None,
                            "repeats": 1,
                        }
                    ],
                }
                save_code, _, raw_save = _http_request(
                    f"{base_url}/api/configs/save",
                    method="POST",
                    json_body={"name": "e2e_mock.json", "config": matrix_cfg},
                )
                self.assertEqual(save_code, 200, raw_save.decode("utf-8", errors="replace"))
                save_res = json.loads(raw_save.decode("utf-8"))
                self.assertEqual(save_res["path"], "experiments/configs/e2e_mock.json")

                get_cfg_code, _, raw_cfg = _http_request(f"{base_url}/api/configs/e2e_mock.json")
                self.assertEqual(get_cfg_code, 200)
                self.assertEqual(json.loads(raw_cfg.decode("utf-8"))["config"]["port"], mock_port)

                # 3) Dry run
                dry_code, _, _ = _http_request(
                    f"{base_url}/api/jobs/start",
                    method="POST",
                    json_body={"action": "dry_run", "config_path": "experiments/configs/e2e_mock.json"},
                )
                self.assertEqual(dry_code, 202)
                dry_done = _poll_job_until_done(base_url, timeout_s=20.0)
                self.assertEqual(dry_done["status"], "succeeded", dry_done["logs"])
                self.assertEqual(dry_done["exit_code"], 0)

                # 4) Run Matrix + Auto Analyze & Plot + verify concurrent 409 Conflict
                run_code, _, _ = _http_request(
                    f"{base_url}/api/jobs/start",
                    method="POST",
                    json_body={
                        "action": "run_matrix",
                        "config_path": "experiments/configs/e2e_mock.json",
                        "auto_analyze": True,
                        "strict": True,
                    },
                )
                self.assertEqual(run_code, 202)

                conflict_code, _, _ = _http_request(
                    f"{base_url}/api/jobs/start",
                    method="POST",
                    json_body={"action": "dry_run", "config_path": "experiments/configs/e2e_mock.json"},
                )
                self.assertEqual(conflict_code, 409)

                run_done = _poll_job_until_done(base_url, timeout_s=60.0)
                self.assertEqual(run_done["status"], "succeeded", "\n".join(run_done["logs"]))
                self.assertEqual(run_done["exit_code"], 0)
                self.assertEqual(len(run_done["commands"]), 3)

                # 5) Fetch results & PNG plots
                res_code, _, raw_results = _http_request(f"{base_url}/api/results")
                self.assertEqual(res_code, 200)
                results = json.loads(raw_results.decode("utf-8"))
                self.assertIsNotNone(results["audit_report"])
                self.assertEqual(results["audit_report"]["total_errors"], 0)
                self.assertGreater(len(results["aggregated_rows"]), 0)
                self.assertGreater(len(results["overhead_rows"]), 0)
                self.assertEqual(len(results["per_run_rows"]), 3)
                self.assertGreater(len(results["plots"]), 0)

                first_plot = results["plots"][0]
                png_code, png_headers, png_bytes = _http_request(
                    f"{base_url}/api/plots/{urllib_parse.quote(first_plot)}"
                )
                self.assertEqual(png_code, 200)
                self.assertIn("image/png", png_headers.get("content-type", ""))
                self.assertTrue(png_bytes.startswith(b"\x89PNG"))

    def test_job_cancellation_frees_child_server_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            repo_root.mkdir(parents=True, exist_ok=True)
            mock_port = _find_free_port()

            with _running_web_ui(repo_root, tmp) as base_url:
                c1, _, _ = _http_request(
                    f"{base_url}/api/traces/generate",
                    method="POST",
                    json_body={
                        "workload": "mixed",
                        "output_name": "slow_mixed.jsonl",
                        "seed": 3,
                        "arrival_rate_rps": 10.0,
                        "num_requests": 4,
                        "short_min_input": 64,
                        "short_max_input": 72,
                        "long_min_input": 128,
                        "long_max_input": 160,
                        "min_output": 4,
                        "max_output": 6,
                    },
                )
                self.assertEqual(c1, 200)

                slow_cfg = {
                    "output_root": "experiments/runs",
                    "host": "127.0.0.1",
                    "port": mock_port,
                    "server_command": ["python", "-m", "benchmark.mock_server"],
                    "server_flavor": "mock",
                    "extra_server_args": [
                        "--base-prefill-ms",
                        "3000.0",
                        "--base-decode-ms",
                        "500.0",
                        "--stall-ms",
                        "0.0",
                    ],
                    "model_path": "Qwen/Qwen3-0.6B",
                    "startup_timeout_s": 15.0,
                    "request_timeout_s": 30.0,
                    "idle_flush_wait_s": 0.1,
                    "workloads": [
                        {
                            "workload": "mixed",
                            "arrival_rate_rps": 10.0,
                            "trace": "experiments/traces/slow_mixed.jsonl",
                        }
                    ],
                    "policies": [{"policy": "prefill_first", "quota_k": None}],
                    "repeats": 2,
                }
                s_code, _, _ = _http_request(
                    f"{base_url}/api/configs/save",
                    method="POST",
                    json_body={"name": "slow_mock.json", "config": slow_cfg},
                )
                self.assertEqual(s_code, 200)

                start_code, _, _ = _http_request(
                    f"{base_url}/api/jobs/start",
                    method="POST",
                    json_body={
                        "action": "run_matrix",
                        "config_path": "experiments/configs/slow_mock.json",
                        "auto_analyze": False,
                    },
                )
                self.assertEqual(start_code, 202)

                # Wait until the child mock_server actually binds mock_port
                port_deadline = time.monotonic() + 12.0
                while time.monotonic() < port_deadline:
                    if _is_port_open("127.0.0.1", mock_port):
                        break
                    time.sleep(0.1)
                self.assertTrue(
                    _is_port_open("127.0.0.1", mock_port),
                    "Child mock_server never opened port before stop test",
                )

                stop_code, _, raw_stop = _http_request(
                    f"{base_url}/api/jobs/stop", method="POST", timeout_s=10.0
                )
                self.assertEqual(stop_code, 200)
                stopped_snap = json.loads(raw_stop.decode("utf-8"))
                self.assertEqual(stopped_snap["status"], "stopped")

                # Verify child mock_server port was freed cleanly
                free_deadline = time.monotonic() + 3.0
                while time.monotonic() < free_deadline and _is_port_open("127.0.0.1", mock_port):
                    time.sleep(0.1)
                self.assertFalse(
                    _is_port_open("127.0.0.1", mock_port),
                    "Orphaned child mock_server kept port open after POST /api/jobs/stop",
                )

                # Confirm job lock was released by immediately starting a dry_run
                next_code, _, _ = _http_request(
                    f"{base_url}/api/jobs/start",
                    method="POST",
                    json_body={"action": "dry_run", "config_path": "experiments/configs/slow_mock.json"},
                )
                self.assertEqual(next_code, 202)
                next_done = _poll_job_until_done(base_url, timeout_s=15.0)
                self.assertEqual(next_done["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
