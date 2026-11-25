"""Cross-platform stdlib-only batch experiment matrix runner."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.run_benchmark import DEFAULT_MINISGL_COMMIT, fetch_model_id, run_benchmark
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    parse_server_metrics_jsonl,
    read_jsonl,
)


@dataclass(frozen=True)
class PlannedRun:
    """Single resolved experiment run entry derived from a matrix JSON file."""

    run_id: str
    run_dir: Path
    workload: str
    arrival_pattern: str
    arrival_rate_rps: float
    trace_path: Path
    warmup_trace_path: Path | None
    policy: str
    quota_k: int | None
    policy_label: str
    instrumented: bool
    repeat_id: int


def _resolve_path(raw: str, config_dir: Path, *, is_input: bool) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    if is_input:
        if path.exists():
            return path
        rel_to_cfg = config_dir / path
        if rel_to_cfg.exists():
            return rel_to_cfg
    return path


def _policy_label(policy: str, quota_k: int | None) -> str:
    if policy == "quota" and quota_k is not None:
        return f"quota_k{quota_k}"
    return policy


def format_run_id(
    *,
    workload: str,
    arrival_rate_rps: float | int,
    policy: str,
    quota_k: int | None,
    instrumented: bool,
    repeat_id: int,
) -> str:
    """Build canonical run directory name matching README-TEAM.md §4."""
    policy_tag = f"{policy}_k{quota_k}" if policy == "quota" else policy
    inst_tag = "inst" if instrumented else "noinst"
    return f"{workload}__rps{arrival_rate_rps}__{policy_tag}__{inst_tag}__rep{repeat_id}"


def _build_plan(config: dict[str, Any], config_dir: Path) -> list[PlannedRun]:
    output_root = _resolve_path(str(config.get("output_root", "experiments/runs")), config_dir, is_input=False)
    default_warmup_raw = config.get("warmup_trace")
    default_warmup = (
        _resolve_path(str(default_warmup_raw), config_dir, is_input=True)
        if default_warmup_raw
        else None
    )
    default_repeats = int(config.get("repeats", 3))
    if default_repeats < 1:
        raise ValueError(f"Matrix 'repeats' must be >= 1, got {default_repeats}")

    workloads = config.get("workloads") or []
    policies = config.get("policies") or []
    overhead_runs = config.get("overhead_runs") or []

    planned: list[PlannedRun] = []
    seen_ids: set[str] = set()

    def _add_entry(
        *,
        workload: str,
        arrival_pattern: str,
        arrival_rate_rps: float | int,
        trace_raw: str,
        warmup_raw: str | None,
        policy: str,
        quota_k: int | None,
        instrumented: bool,
        repeats: int,
    ) -> None:
        if policy == "quota" and (quota_k is None or quota_k < 1):
            raise ValueError(f"Policy 'quota' requires quota_k >= 1, got {quota_k!r}")
        if policy != "quota" and quota_k is not None:
            raise ValueError(f"Non-quota policy {policy!r} must have quota_k=null, got {quota_k!r}")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")

        trace_path = _resolve_path(trace_raw, config_dir, is_input=True)
        warmup_path = (
            _resolve_path(warmup_raw, config_dir, is_input=True)
            if warmup_raw is not None
            else default_warmup
        )
        p_label = _policy_label(policy, quota_k)

        for rep in range(1, repeats + 1):
            run_id = format_run_id(
                workload=workload,
                arrival_rate_rps=arrival_rate_rps,
                policy=policy,
                quota_k=quota_k,
                instrumented=instrumented,
                repeat_id=rep,
            )
            if run_id in seen_ids:
                raise ValueError(f"Duplicate planned run_id in matrix configuration: {run_id!r}")
            seen_ids.add(run_id)
            planned.append(
                PlannedRun(
                    run_id=run_id,
                    run_dir=output_root / run_id,
                    workload=workload,
                    arrival_pattern=arrival_pattern,
                    arrival_rate_rps=float(arrival_rate_rps),
                    trace_path=trace_path,
                    warmup_trace_path=warmup_path,
                    policy=policy,
                    quota_k=quota_k,
                    policy_label=p_label,
                    instrumented=instrumented,
                    repeat_id=rep,
                )
            )

    for w in workloads:
        for p in policies:
            inst = bool(p["instrumented"]) if "instrumented" in p else bool(w.get("instrumented", True))
            reps = int(p.get("repeats", w.get("repeats", default_repeats)))
            _add_entry(
                workload=str(w["workload"]),
                arrival_pattern=str(w.get("arrival_pattern", "poisson")),
                arrival_rate_rps=w["arrival_rate_rps"],
                trace_raw=str(w["trace"]),
                warmup_raw=w.get("warmup_trace"),
                policy=str(p["policy"]),
                quota_k=p.get("quota_k"),
                instrumented=inst,
                repeats=reps,
            )

    for ov in overhead_runs:
        _add_entry(
            workload=str(ov["workload"]),
            arrival_pattern=str(ov.get("arrival_pattern", "poisson")),
            arrival_rate_rps=ov["arrival_rate_rps"],
            trace_raw=str(ov["trace"]),
            warmup_raw=ov.get("warmup_trace"),
            policy=str(ov["policy"]),
            quota_k=ov.get("quota_k"),
            instrumented=bool(ov.get("instrumented", False)),
            repeats=int(ov.get("repeats", default_repeats)),
        )

    return planned


def _resolve_server_cwd(config: dict[str, Any], config_dir: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    raw_cwd = config.get("server_cwd")
    if not raw_cwd:
        return repo_root
    cwd_path = Path(str(raw_cwd))
    if cwd_path.is_absolute():
        return cwd_path
    rel_to_cfg = config_dir / cwd_path
    if rel_to_cfg.exists():
        return rel_to_cfg.resolve()
    return cwd_path.resolve()


def _build_server_launch(
    config: dict[str, Any],
    run: PlannedRun,
) -> tuple[list[str], dict[str, str]]:
    raw_cmd = list(config.get("server_command") or ["python", "-m", "minisgl"])
    if not raw_cmd:
        raise ValueError("Matrix 'server_command' must be a non-empty list")
    cmd: list[str] = [
        sys.executable if (idx == 0 and tok == "python") else str(tok)
        for idx, tok in enumerate(raw_cmd)
    ]

    host = str(config.get("host", "127.0.0.1"))
    port = int(config.get("port", 1919))
    model_path = str(config.get("model_path", "Qwen/Qwen3-0.6B"))
    flavor = str(config.get("server_flavor", "minisgl")).lower()
    if flavor not in {"minisgl", "mock"}:
        raise ValueError(f"Unsupported server_flavor {flavor!r}: expected 'minisgl' or 'mock'")
    pass_policy_flags = bool(config.get("pass_policy_flags", True))

    cmd.extend(
        [
            "--host",
            host,
            "--port",
            str(port),
            "--model-path",
            model_path,
        ]
    )
    if pass_policy_flags:
        cmd.extend(["--schedule-policy", run.policy])
        if run.policy == "quota":
            assert run.quota_k is not None
            cmd.extend(["--prefill-quota", str(run.quota_k)])
    if run.instrumented:
        cmd.extend(["--metrics-output", str((run.run_dir / "server_metrics.jsonl").resolve())])

    fixed = dict(config.get("fixed_server_config") or {})
    env = os.environ.copy()
    repo_root_str = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root_str}{os.pathsep}{existing_pp}" if existing_pp else repo_root_str
    )

    extend_flag = "--max-prefill-length" if flavor == "minisgl" else "--max-extend-tokens"
    flag_map: tuple[tuple[str, str], ...] = (
        ("max_extend_tokens", extend_flag),
        ("max_running_req", "--max-running-requests"),
        ("max_seq_len_override", "--max-seq-len-override"),
        ("num_page_override", "--num-pages"),
        ("cache_type", "--cache-type"),
    )
    for key, flag in flag_map:
        val = fixed.get(key)
        if val is not None:
            cmd.extend([flag, str(val)])

    overlap = bool(fixed.get("overlap_scheduling", True))
    if flavor == "minisgl":
        env["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = "0" if overlap else "1"
    elif not overlap:
        cmd.append("--disable-overlap")

    extra_args = [str(arg) for arg in (config.get("extra_server_args") or [])]
    cmd.extend(extra_args)
    return cmd, env


def _is_run_complete(run: PlannedRun, *, require_outputs: bool = False) -> bool:
    meta_path = run.run_dir / "metadata.json"
    client_path = run.run_dir / "client_results.jsonl"
    if not meta_path.is_file() or not client_path.is_file():
        return False
    if require_outputs and not (run.run_dir / "outputs.jsonl").is_file():
        return False
    try:
        RunMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
        client_rows = read_jsonl(client_path, ClientRequestResult)
        if not client_rows:
            return False
        if run.instrumented:
            metrics_path = run.run_dir / "server_metrics.jsonl"
            if not metrics_path.is_file():
                return False
            header, summaries, _ = parse_server_metrics_jsonl(metrics_path)
            if header is None or not summaries:
                return False
    except Exception:
        return False
    return True


def _is_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def _wait_until_port_free(host: str, port: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _is_port_open(host, port):
            return
        time.sleep(0.1)
    raise RuntimeError(f"Port {host}:{port} remained open after waiting {timeout_s}s")


def _wait_for_server_healthy(
    base_url: str,
    proc: subprocess.Popen[bytes],
    log_path: Path,
    startup_timeout_s: float,
) -> str:
    deadline = time.monotonic() + startup_timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = (
                log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                if log_path.is_file()
                else ""
            )
            raise RuntimeError(
                f"Server exited early with code {proc.returncode}. Log tail:\n{tail}"
            )
        try:
            return asyncio.run(fetch_model_id(base_url, timeout_s=1.5))
        except Exception as exc:
            last_err = exc
            time.sleep(0.2)
    raise RuntimeError(f"Server at {base_url} failed health check within {startup_timeout_s}s: {last_err}")


def _stop_server(proc: subprocess.Popen[bytes], host: str, port: int) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        else:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
    _wait_until_port_free(host, port, timeout_s=5.0)


def _wait_for_metrics_file(metrics_path: Path, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if metrics_path.is_file():
            try:
                header, summaries, _ = parse_server_metrics_jsonl(metrics_path)
                if header is not None and summaries:
                    return
            except Exception:
                pass
        time.sleep(0.05)


def run_matrix(
    *,
    config_path: Path,
    resume: bool = False,
    dry_run: bool = False,
    only_workload: str | None = None,
    only_policy: str | None = None,
) -> dict[str, Any]:
    """Execute or dry-run a declarative experiment matrix JSON configuration."""
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Matrix config must be a JSON object: {config_path}")

    config_dir = config_path.resolve().parent
    server_cwd = _resolve_server_cwd(raw_cfg, config_dir)
    output_root = _resolve_path(str(raw_cfg.get("output_root", "experiments/runs")), config_dir, is_input=False)
    host = str(raw_cfg.get("host", "127.0.0.1"))
    port = int(raw_cfg.get("port", 1919))
    base_url = f"http://{host}:{port}"
    minisgl_commit = str(raw_cfg.get("minisgl_commit", DEFAULT_MINISGL_COMMIT))
    gpu_name = raw_cfg.get("gpu_name")
    startup_timeout_s = float(raw_cfg.get("startup_timeout_s", 120.0))
    request_timeout_s = float(raw_cfg.get("request_timeout_s", 120.0))
    idle_flush_wait_s = float(raw_cfg.get("idle_flush_wait_s", 1.0))
    save_outputs = bool(raw_cfg.get("save_outputs", False))
    ignore_eos = bool(raw_cfg.get("ignore_eos", True))
    fixed = dict(raw_cfg.get("fixed_server_config") or {})

    all_runs = _build_plan(raw_cfg, config_dir)
    selected_runs = [
        run
        for run in all_runs
        if (only_workload is None or run.workload == only_workload)
        and (only_policy is None or run.policy == only_policy or run.policy_label == only_policy)
    ]

    if dry_run:
        dry_records: list[dict[str, Any]] = []
        for idx, run in enumerate(selected_runs, start=1):
            cmd, _ = _build_server_launch(raw_cfg, run)
            would_skip = resume and _is_run_complete(run, require_outputs=save_outputs)
            status = "would_skip" if would_skip else "planned"
            cmd_display = " ".join(shlex.quote(part) for part in cmd)
            print(f"[DRY-RUN {idx}/{len(selected_runs)}] {run.run_id} ({status}): {cmd_display}")
            dry_records.append({"run_id": run.run_id, "status": status, "command": cmd})
        return {
            "dry_run": True,
            "total_planned": len(selected_runs),
            "succeeded": 0,
            "skipped": 0,
            "failed": 0,
            "runs": dry_records,
        }

    output_root.mkdir(parents=True, exist_ok=True)
    run_records: list[dict[str, Any]] = []
    succeeded = 0
    skipped = 0
    failed = 0

    for idx, run in enumerate(selected_runs, start=1):
        if resume and _is_run_complete(run, require_outputs=save_outputs):
            skipped += 1
            print(f"[{idx}/{len(selected_runs)}] Skipping completed run {run.run_id}")
            run_records.append(
                {
                    "run_id": run.run_id,
                    "run_dir": str(run.run_dir),
                    "status": "skipped",
                    "error": None,
                }
            )
            continue

        print(f"[{idx}/{len(selected_runs)}] Starting {run.run_id}...")
        try:
            _wait_until_port_free(host, port, timeout_s=2.0)
            run.run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run.run_dir / "server.log"
            cmd, env = _build_server_launch(raw_cfg, run)

            with log_path.open("wb") as log_fh:
                popen_kwargs: dict[str, Any] = {
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                    "cwd": str(server_cwd),
                    "env": env,
                }
                if os.name != "nt":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
                try:
                    served_model = _wait_for_server_healthy(
                        base_url, proc, log_path, startup_timeout_s
                    )
                    asyncio.run(
                        run_benchmark(
                            base_url=base_url,
                            trace_path=run.trace_path,
                            warmup_trace_path=run.warmup_trace_path,
                            output_dir=run.run_dir,
                            model=served_model,
                            timeout_s=request_timeout_s,
                            save_outputs=save_outputs,
                            ignore_eos=ignore_eos,
                            run_id=run.run_id,
                            workload=run.workload,
                            arrival_pattern=run.arrival_pattern,
                            arrival_rate_rps=run.arrival_rate_rps,
                            policy=run.policy,
                            quota_k=run.quota_k,
                            instrumented=run.instrumented,
                            repeat_id=run.repeat_id,
                            minisgl_commit=minisgl_commit,
                            gpu_name=gpu_name,
                            max_extend_tokens=fixed.get("max_extend_tokens"),
                            max_running_req=fixed.get("max_running_req"),
                            max_seq_len_override=fixed.get("max_seq_len_override"),
                            num_page_override=fixed.get("num_page_override"),
                            cache_type=fixed.get("cache_type"),
                            overlap_scheduling=bool(fixed.get("overlap_scheduling", True)),
                        )
                    )
                    if idle_flush_wait_s > 0.0:
                        time.sleep(idle_flush_wait_s)
                    if run.instrumented:
                        _wait_for_metrics_file(run.run_dir / "server_metrics.jsonl", timeout_s=2.0)
                finally:
                    _stop_server(proc, host, port)

            succeeded += 1
            run_records.append(
                {
                    "run_id": run.run_id,
                    "run_dir": str(run.run_dir),
                    "status": "succeeded",
                    "error": None,
                }
            )
            print(f"[{idx}/{len(selected_runs)}] Completed {run.run_id}")
        except Exception as exc:
            failed += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            run_records.append(
                {
                    "run_id": run.run_id,
                    "run_dir": str(run.run_dir),
                    "status": "failed",
                    "error": err_msg,
                }
            )
            print(f"[{idx}/{len(selected_runs)}] FAILED {run.run_id}: {err_msg}", file=sys.stderr)

    summary = {
        "schema_version": 1,
        "config_path": str(config_path),
        "output_root": str(output_root),
        "total_planned": len(selected_runs),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "runs": run_records,
    }
    summary_path = output_root / "matrix_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for batch matrix execution."""
    parser = argparse.ArgumentParser(description="Execute declarative Mini-SGLang/mock benchmark matrix.")
    parser.add_argument("--config", required=True, type=Path, help="Path to matrix JSON config.")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed valid runs.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing.")
    parser.add_argument("--only-workload", default=None, help="Filter runs to matching workload name.")
    parser.add_argument(
        "--only-policy",
        default=None,
        help="Filter runs to matching policy or policy_label (e.g. 'quota' or 'quota_k1').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for batch matrix runner."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_matrix(
        config_path=args.config,
        resume=args.resume,
        dry_run=args.dry_run,
        only_workload=args.only_workload,
        only_policy=args.only_policy,
    )
    if args.dry_run:
        print(f"Dry-run planned {summary['total_planned']} runs.")
        return 0
    print(
        f"Matrix complete: succeeded={summary['succeeded']}, "
        f"skipped={summary['skipped']}, failed={summary['failed']}"
    )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
