"""Optional FastAPI/Uvicorn local web console delegating to benchmark CLI modules."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.generate_traces import meta_path_for
from benchmark.run_matrix import _build_plan

DEFAULT_TRACES_REL = "experiments/traces"
DEFAULT_CONFIGS_REL = "experiments/configs"
DEFAULT_RUNS_REL = "experiments/runs"
DEFAULT_ANALYSIS_REL = "experiments/analysis"
DEFAULT_PLOTS_REL = "experiments/analysis/plots"

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VALID_TRACE_WORKLOADS = frozenset({"short", "mixed", "warmup", "sanity"})
_CODE_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(raw: str, repo_root: Path) -> Path:
    """Resolve a path relative to repo_root and reject any path escaping repo_root."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Invalid empty path")
    root_resolved = repo_root.resolve()
    candidate = Path(raw.strip())
    resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise HTTPException(status_code=400, detail=f"Path escapes repository root: {raw!r}")
    return resolved


def validate_safe_filename(name: str, *, suffix: str) -> str:
    """Allow only safe single-segment filenames ending with the expected suffix."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise HTTPException(status_code=400, detail="Filename must be non-empty")
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail=f"Unsafe filename: {name!r}")
    if Path(name).name != name or not _SAFE_SEGMENT_RE.fullmatch(name):
        raise HTTPException(status_code=400, detail=f"Unsafe filename: {name!r}")
    if not name.endswith(suffix) or len(name) <= len(suffix):
        raise HTTPException(status_code=400, detail=f"Filename {name!r} must end with {suffix!r}")
    return name


def _repo_rel_posix(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def _python_subprocess_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    paths = [str(_CODE_ROOT.resolve())]
    root_str = str(repo_root.resolve())
    if root_str not in paths:
        paths.append(root_str)
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    else:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=2.0)


class _SingleJobManager:
    """Thread-safe single active background job runner with bounded live log buffer."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self._lock = threading.Lock()
        self._job_counter = 0
        self._job_id: str | None = None
        self._job_type: str = "idle"
        self._status: str = "idle"
        self._commands: list[str] = []
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._start_mono: float | None = None
        self._end_mono: float | None = None
        self._exit_code: int | None = None
        self._logs: deque[str] = deque(maxlen=2000)
        self._total_log_lines: int = 0
        self._stop_requested: bool = False
        self._active_proc: subprocess.Popen[str] | None = None
        self._worker: threading.Thread | None = None

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed_s: float | None = None
            if self._start_mono is not None:
                end_ref = time.monotonic() if self._status == "running" else (self._end_mono or self._start_mono)
                elapsed_s = round(max(0.0, end_ref - self._start_mono), 3)
            return {
                "job_id": self._job_id,
                "job_type": self._job_type,
                "status": self._status,
                "commands": list(self._commands),
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "elapsed_s": elapsed_s,
                "exit_code": self._exit_code,
                "logs": list(self._logs),
                "total_log_lines": self._total_log_lines,
            }

    def _append_log(self, line: str) -> None:
        with self._lock:
            self._logs.append(line.rstrip("\r\n"))
            self._total_log_lines += 1

    def start_job(self, job_type: str, cmd_list: list[list[str]]) -> dict[str, Any]:
        with self._lock:
            if self._status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=f"Job {self._job_id!r} ({self._job_type}) is already running",
                )
            self._job_counter += 1
            now_utc = datetime.now(timezone.utc).isoformat()
            self._job_id = f"job-{self._job_counter:04d}-{int(time.time())}"
            self._job_type = job_type
            self._status = "running"
            self._commands = [shlex.join(cmd) for cmd in cmd_list]
            self._started_at = now_utc
            self._finished_at = None
            self._start_mono = time.monotonic()
            self._end_mono = None
            self._exit_code = None
            self._logs.clear()
            self._total_log_lines = 0
            self._stop_requested = False
            self._active_proc = None

            worker = threading.Thread(
                target=self._run_worker,
                args=(self._job_id, cmd_list),
                daemon=True,
            )
            self._worker = worker
            worker.start()
            return {
                "job_id": self._job_id,
                "job_type": self._job_type,
                "status": self._status,
                "commands": list(self._commands),
                "started_at": self._started_at,
                "finished_at": None,
                "elapsed_s": 0.0,
                "exit_code": None,
                "logs": [],
                "total_log_lines": 0,
            }

    def _run_worker(self, job_id: str, cmd_list: list[list[str]]) -> None:
        env = _python_subprocess_env(self.repo_root)
        final_status = "succeeded"
        final_code: int | None = 0

        try:
            for stage_idx, cmd in enumerate(cmd_list, start=1):
                with self._lock:
                    if self._stop_requested:
                        final_status = "stopped"
                        final_code = None
                        break

                self._append_log(f"[web_ui] Stage {stage_idx}/{len(cmd_list)}: {shlex.join(cmd)}")
                popen_kwargs: dict[str, Any] = {
                    "cwd": str(self.repo_root),
                    "env": env,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "bufsize": 1,
                }
                if os.name != "nt":
                    popen_kwargs["start_new_session"] = True

                proc = subprocess.Popen(cmd, **popen_kwargs)
                should_abort = False
                with self._lock:
                    self._active_proc = proc
                    should_abort = self._stop_requested

                if should_abort:
                    _terminate_process_tree(proc)
                    with self._lock:
                        self._active_proc = None
                    final_status = "stopped"
                    final_code = None
                    break

                if proc.stdout is not None:
                    try:
                        for raw_line in proc.stdout:
                            self._append_log(raw_line)
                    finally:
                        proc.stdout.close()

                rc = proc.wait()
                with self._lock:
                    self._active_proc = None
                    stopped = self._stop_requested

                if stopped:
                    final_status = "stopped"
                    final_code = rc
                    break
                if rc != 0:
                    final_status = "failed"
                    final_code = rc
                    self._append_log(f"[web_ui] Stage {stage_idx} exited with code {rc}")
                    break
                final_code = rc
        except Exception as exc:
            self._append_log(f"[web_ui] Job runner error: {type(exc).__name__}: {exc}")
            with self._lock:
                final_status = "stopped" if self._stop_requested else "failed"
            final_code = -1
        finally:
            with self._lock:
                if self._job_id == job_id:
                    self._status = final_status
                    self._exit_code = final_code
                    self._finished_at = datetime.now(timezone.utc).isoformat()
                    self._end_mono = time.monotonic()
                    self._active_proc = None

    def stop_job(self) -> dict[str, Any]:
        with self._lock:
            if self._status != "running":
                return self.get_snapshot_unlocked()
            self._stop_requested = True
            proc = self._active_proc
            worker = self._worker
            self._logs.append("[web_ui] Stop requested by user.")
            self._total_log_lines += 1

        if proc is not None:
            _terminate_process_tree(proc)
        if worker is not None and worker.is_alive():
            worker.join(timeout=6.0)

        with self._lock:
            if self._status == "running":
                self._status = "stopped"
                self._finished_at = datetime.now(timezone.utc).isoformat()
                self._end_mono = time.monotonic()
                self._active_proc = None
            return self.get_snapshot_unlocked()

    def get_snapshot_unlocked(self) -> dict[str, Any]:
        elapsed_s: float | None = None
        if self._start_mono is not None:
            end_ref = time.monotonic() if self._status == "running" else (self._end_mono or self._start_mono)
            elapsed_s = round(max(0.0, end_ref - self._start_mono), 3)
        return {
            "job_id": self._job_id,
            "job_type": self._job_type,
            "status": self._status,
            "commands": list(self._commands),
            "started_at": self._started_at,
            "finished_at": self._finished_at,
            "elapsed_s": elapsed_s,
            "exit_code": self._exit_code,
            "logs": list(self._logs),
            "total_log_lines": self._total_log_lines,
        }


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_trace_summary(trace_path: Path) -> dict[str, Any] | None:
    sidecar = meta_path_for(trace_path)
    if not sidecar.is_file():
        return None
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    return {
        "workload": raw.get("workload"),
        "num_requests": raw.get("num_requests"),
        "duration_s": raw.get("duration_s"),
        "arrival_rate_rps": raw.get("arrival_rate_rps"),
        "tokenizer_mode": raw.get("tokenizer_mode"),
        "sha256": raw.get("sha256"),
    }


def create_app(*, repo_root: Path | None = None) -> FastAPI:
    """Build the FastAPI application serving the local benchmark console."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    static_index = Path(__file__).resolve().parent / "static" / "index.html"
    jobs = _SingleJobManager(root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            jobs.stop_job()

    app = FastAPI(title="DSAA 6000T Team-11 Benchmark Console", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not static_index.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return HTMLResponse(content=static_index.read_text(encoding="utf-8"), media_type="text/html")

    @app.get("/api/workspace")
    async def get_workspace() -> dict[str, Any]:
        traces_dir = root / DEFAULT_TRACES_REL
        configs_dir = root / DEFAULT_CONFIGS_REL
        runs_dir = root / DEFAULT_RUNS_REL

        traces: list[dict[str, Any]] = []
        if traces_dir.is_dir():
            for p in sorted(traces_dir.glob("*.jsonl"), key=lambda item: item.name):
                traces.append(
                    {
                        "name": p.name,
                        "path": _repo_rel_posix(p, root),
                        "meta": _read_trace_summary(p),
                    }
                )

        configs: list[dict[str, str]] = []
        if configs_dir.is_dir():
            for p in sorted(configs_dir.glob("*.json"), key=lambda item: item.name):
                configs.append(
                    {
                        "name": p.name,
                        "path": _repo_rel_posix(p, root),
                    }
                )

        run_names: list[str] = []
        if runs_dir.is_dir():
            run_names = sorted(
                p.name for p in runs_dir.iterdir() if p.is_dir() and (p / "metadata.json").is_file()
            )

        return {
            "defaults": {
                "traces_dir": DEFAULT_TRACES_REL,
                "configs_dir": DEFAULT_CONFIGS_REL,
                "runs_dir": DEFAULT_RUNS_REL,
                "analysis_dir": DEFAULT_ANALYSIS_REL,
                "plots_dir": DEFAULT_PLOTS_REL,
            },
            "traces": traces,
            "configs": configs,
            "run_dirs": {"count": len(run_names), "names": run_names},
        }

    @app.post("/api/traces/generate")
    async def generate_trace(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        workload = str(body.get("workload") or "").strip()
        if workload not in _VALID_TRACE_WORKLOADS:
            raise HTTPException(status_code=400, detail=f"Unsupported workload {workload!r}")

        raw_output_path = body.get("output_path")
        raw_output_name = body.get("output_name")
        if raw_output_path:
            target_path = resolve_repo_path(str(raw_output_path), root)
        elif raw_output_name:
            safe_name = validate_safe_filename(str(raw_output_name).strip(), suffix=".jsonl")
            target_path = resolve_repo_path(f"{DEFAULT_TRACES_REL}/{safe_name}", root)
        else:
            raise HTTPException(status_code=400, detail="Provide either 'output_name' or 'output_path'")

        cmd: list[str] = [
            sys.executable,
            "-m",
            "benchmark.generate_traces",
            "--workload",
            workload,
            "--output",
            str(target_path),
        ]

        if body.get("seed") is not None:
            cmd.extend(["--seed", str(body["seed"])])
        if body.get("max_seq_len_override") is not None:
            cmd.extend(["--max-seq-len-override", str(body["max_seq_len_override"])])
        if body.get("tokenizer_path"):
            cmd.extend(["--tokenizer-path", str(body["tokenizer_path"])])

        num_requests = body.get("num_requests")
        duration_s = body.get("duration_s")
        if num_requests is not None and duration_s is not None:
            raise HTTPException(
                status_code=400, detail="'num_requests' and 'duration_s' are mutually exclusive"
            )

        if workload in {"short", "mixed"}:
            if body.get("arrival_rate_rps") is not None:
                cmd.extend(["--arrival-rate-rps", str(body["arrival_rate_rps"])])
            if num_requests is not None:
                cmd.extend(["--num-requests", str(num_requests)])
            elif duration_s is not None:
                cmd.extend(["--duration-s", str(duration_s)])
        elif workload == "warmup":
            if duration_s is not None:
                raise HTTPException(status_code=400, detail="'duration_s' is not valid for warmup")
            if num_requests is not None:
                cmd.extend(["--num-requests", str(num_requests)])
        elif workload == "sanity":
            if duration_s is not None:
                raise HTTPException(status_code=400, detail="'duration_s' is not valid for sanity")
            if num_requests is not None:
                cmd.extend(["--num-requests", str(num_requests)])

        optional_flags: tuple[tuple[str, str], ...] = (
            ("long_ratio", "--long-ratio"),
            ("short_min_input", "--short-min-input"),
            ("short_max_input", "--short-max-input"),
            ("long_min_input", "--long-min-input"),
            ("long_max_input", "--long-max-input"),
            ("min_output", "--min-output"),
            ("max_output", "--max-output"),
        )
        for key, flag in optional_flags:
            if body.get(key) is not None:
                cmd.extend([flag, str(body[key])])

        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=_python_subprocess_env(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120.0,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"Trace generation exited with {proc.returncode}").strip()
            raise HTTPException(status_code=400, detail=detail)

        sidecar_path = meta_path_for(target_path)
        meta_payload: dict[str, Any] = {}
        if sidecar_path.is_file():
            meta_payload = json.loads(sidecar_path.read_text(encoding="utf-8"))

        return {
            "ok": True,
            "trace_path": _repo_rel_posix(target_path, root),
            "meta": meta_payload,
            "stdout": proc.stdout.strip(),
        }

    @app.get("/api/configs/{name}")
    async def get_config(name: str) -> dict[str, Any]:
        safe_name = validate_safe_filename(name, suffix=".json")
        cfg_path = resolve_repo_path(f"{DEFAULT_CONFIGS_REL}/{safe_name}", root)
        if not cfg_path.is_file():
            raise HTTPException(status_code=404, detail=f"Config not found: {safe_name}")
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Corrupt JSON config {safe_name}: {exc}") from exc
        return {
            "name": safe_name,
            "path": _repo_rel_posix(cfg_path, root),
            "config": parsed,
        }

    @app.post("/api/configs/save")
    async def save_config(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        safe_name = validate_safe_filename(str(body.get("name") or ""), suffix=".json")
        config = body.get("config")
        if not isinstance(config, dict):
            raise HTTPException(status_code=400, detail="'config' must be a JSON object")

        config_to_save = dict(config)
        if root != _CODE_ROOT.resolve() and "server_cwd" not in config_to_save:
            config_to_save["server_cwd"] = str(root)

        try:
            planned = _build_plan(config_to_save, root)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid matrix config: {exc}") from exc
        if not planned:
            raise HTTPException(
                status_code=400,
                detail="Matrix config must plan at least one run (check workloads/policies/overhead_runs)",
            )

        cfg_path = resolve_repo_path(f"{DEFAULT_CONFIGS_REL}/{safe_name}", root)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(config_to_save, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        rel_path = _repo_rel_posix(cfg_path, root)
        return {
            "ok": True,
            "name": safe_name,
            "path": rel_path,
            "cli_command": f"python -m benchmark.run_matrix --config {rel_path}",
        }

    @app.post("/api/jobs/start", status_code=202)
    async def start_job(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        action = str(body.get("action") or "").strip()
        if action not in {"dry_run", "run_matrix", "analyze_and_plot"}:
            raise HTTPException(status_code=400, detail=f"Unsupported job action: {action!r}")

        cmds: list[list[str]] = []

        if action in {"dry_run", "run_matrix"}:
            raw_cfg_path = str(body.get("config_path") or "").strip()
            if not raw_cfg_path:
                raise HTTPException(status_code=400, detail="'config_path' is required")
            cfg_path = resolve_repo_path(raw_cfg_path, root)
            if not cfg_path.is_file():
                raise HTTPException(status_code=400, detail=f"Matrix config not found: {raw_cfg_path}")

            try:
                cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON config: {exc}") from exc
            if not isinstance(cfg_obj, dict):
                raise HTTPException(status_code=400, detail="Matrix config must be a JSON object")

            matrix_cmd: list[str] = [
                sys.executable,
                "-u",
                "-m",
                "benchmark.run_matrix",
                "--config",
                _repo_rel_posix(cfg_path, root),
            ]
            if action == "dry_run":
                matrix_cmd.append("--dry-run")
            if bool(body.get("resume", False)):
                matrix_cmd.append("--resume")
            if body.get("only_workload"):
                matrix_cmd.extend(["--only-workload", str(body["only_workload"])])
            if body.get("only_policy"):
                matrix_cmd.extend(["--only-policy", str(body["only_policy"])])
            cmds.append(matrix_cmd)

            if action == "run_matrix" and bool(body.get("auto_analyze", True)):
                runs_raw = str(body.get("runs_dir") or cfg_obj.get("output_root") or DEFAULT_RUNS_REL)
                analysis_raw = str(body.get("analysis_dir") or DEFAULT_ANALYSIS_REL)
                runs_path = resolve_repo_path(runs_raw, root)
                analysis_path = resolve_repo_path(analysis_raw, root)
                plots_path = analysis_path / "plots"

                analyze_cmd: list[str] = [
                    sys.executable,
                    "-u",
                    "-m",
                    "benchmark.analyze",
                    "--runs-dir",
                    _repo_rel_posix(runs_path, root),
                    "--output-dir",
                    _repo_rel_posix(analysis_path, root),
                ]
                if bool(body.get("strict", False)):
                    analyze_cmd.append("--strict")
                cmds.append(analyze_cmd)
                cmds.append(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "benchmark.plot_results",
                        "--analysis-dir",
                        _repo_rel_posix(analysis_path, root),
                        "--output-dir",
                        _repo_rel_posix(plots_path, root),
                    ]
                )
        else:
            runs_raw = str(body.get("runs_dir") or DEFAULT_RUNS_REL)
            analysis_raw = str(body.get("analysis_dir") or DEFAULT_ANALYSIS_REL)
            runs_path = resolve_repo_path(runs_raw, root)
            analysis_path = resolve_repo_path(analysis_raw, root)
            if not runs_path.is_dir():
                raise HTTPException(status_code=400, detail=f"Runs directory does not exist: {runs_raw}")
            plots_path = analysis_path / "plots"

            max_cached = int(body.get("max_allowed_cached_tokens", 8))
            jitter_warn = float(body.get("jitter_warn_ms", 50.0))

            analyze_cmd = [
                sys.executable,
                "-u",
                "-m",
                "benchmark.analyze",
                "--runs-dir",
                _repo_rel_posix(runs_path, root),
                "--output-dir",
                _repo_rel_posix(analysis_path, root),
                "--max-allowed-cached-tokens",
                str(max_cached),
                "--jitter-warn-ms",
                str(jitter_warn),
            ]
            if bool(body.get("strict", False)):
                analyze_cmd.append("--strict")
            cmds.append(analyze_cmd)
            cmds.append(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "benchmark.plot_results",
                    "--analysis-dir",
                    _repo_rel_posix(analysis_path, root),
                    "--output-dir",
                    _repo_rel_posix(plots_path, root),
                ]
            )

        snapshot = jobs.start_job(action, cmds)
        return JSONResponse(status_code=202, content=snapshot)

    @app.get("/api/jobs/current")
    async def get_current_job() -> dict[str, Any]:
        return jobs.get_snapshot()

    @app.post("/api/jobs/stop")
    async def stop_current_job() -> dict[str, Any]:
        return jobs.stop_job()

    @app.get("/api/results")
    async def get_results(
        analysis_dir: str = Query(default=DEFAULT_ANALYSIS_REL),
    ) -> dict[str, Any]:
        analysis_path = resolve_repo_path(analysis_dir, root)
        audit_path = analysis_path / "audit_report.json"
        audit_report: dict[str, Any] | None = None
        if audit_path.is_file():
            try:
                parsed = json.loads(audit_path.read_text(encoding="utf-8"))
                audit_report = parsed if isinstance(parsed, dict) else None
            except Exception:
                audit_report = None

        summary_path = analysis_path / "summary.md"
        summary_md = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else ""

        plots_dir = analysis_path / "plots"
        plots: list[str] = []
        if plots_dir.is_dir():
            plots = sorted(p.name for p in plots_dir.glob("*.png") if p.is_file())

        return {
            "analysis_dir": _repo_rel_posix(analysis_path, root),
            "audit_report": audit_report,
            "aggregated_rows": _read_csv_dicts(analysis_path / "aggregated_metrics.csv"),
            "overhead_rows": _read_csv_dicts(analysis_path / "overhead_summary.csv"),
            "per_run_rows": _read_csv_dicts(analysis_path / "per_run_metrics.csv"),
            "summary_md": summary_md,
            "plots": plots,
        }

    @app.get("/api/plots/{filename}")
    async def get_plot(
        filename: str,
        analysis_dir: str = Query(default=DEFAULT_ANALYSIS_REL),
    ) -> FileResponse:
        safe_name = validate_safe_filename(filename, suffix=".png")
        analysis_path = resolve_repo_path(analysis_dir, root)
        plot_path = (analysis_path / "plots" / safe_name).resolve()
        if not plot_path.is_relative_to((analysis_path / "plots").resolve()):
            raise HTTPException(status_code=400, detail="Invalid plot path")
        if not plot_path.is_file():
            raise HTTPException(status_code=404, detail=f"Plot not found: {safe_name}")
        return FileResponse(path=plot_path, media_type="image/png", filename=safe_name)

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the local benchmark web console."""
    parser = argparse.ArgumentParser(description="DSAA 6000T Team-11 local benchmark web console.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Listen port (default: 8080).")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory containing benchmark/ and experiments/.",
    )
    parser.add_argument("--log-level", default="warning", help="Uvicorn log level (default: warning).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching the local benchmark web console."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    app = create_app(repo_root=args.repo_root)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
