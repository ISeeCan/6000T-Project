"""Data integrity auditor and metrics aggregator for DSAA 6000T Team-11 benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    ServerRequestSummary,
    ServerRunHeader,
    ServerSchedulerStep,
    parse_server_metrics_jsonl,
    read_jsonl,
)

CANONICAL_POLICY_ORDER: dict[str, int] = {
    "prefill_first": 0,
    "quota_k1": 1,
    "quota_k2": 2,
    "quota_k4": 3,
    "decode_first": 4,
}

AGGREGATED_METRIC_NAMES: tuple[str, ...] = (
    "num_requests",
    "num_ok",
    "num_timeout",
    "num_error",
    "failure_rate",
    "timeout_rate",
    "error_rate",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "completion_latency_mean_ms",
    "completion_latency_p50_ms",
    "completion_latency_p95_ms",
    "total_output_tokens",
    "makespan_s",
    "output_throughput_tok_s",
    "client_p95_max_chunk_gap_ms",
    "dispatch_jitter_p95_ms",
    "server_p95_max_token_gap_ms",
    "short_ttft_p95_ms",
    "long_ttft_p95_ms",
    "short_server_p95_max_token_gap_ms",
    "long_server_p95_max_token_gap_ms",
    "mean_queue_wait_ms",
    "prefill_step_ratio",
    "max_consec_prefill",
    "fallback_steps",
)

OVERHEAD_METRIC_NAMES: tuple[str, ...] = (
    "ttft_mean_ms",
    "ttft_p95_ms",
    "output_throughput_tok_s",
    "completion_latency_mean_ms",
    "completion_latency_p95_ms",
)

PER_RUN_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "workload",
    "arrival_pattern",
    "arrival_rate_rps",
    "policy",
    "quota_k",
    "policy_label",
    "instrumented",
    "repeat_id",
    "trace_sha256",
    "audit_passed",
    "num_audit_errors",
    "num_audit_warnings",
    "max_cached_tokens",
    "num_cache_polluted",
    *AGGREGATED_METRIC_NAMES,
)


def percentile_linear(values: Sequence[float], q: float) -> float:
    """Compute q-th percentile (0..100) using linear interpolation (matching numpy method='linear')."""
    if not values:
        raise ValueError("percentile_linear requires at least one value")
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}")
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute arithmetic mean and sample standard deviation (stdev for n>=2, else 0.0)."""
    if not values:
        raise ValueError("mean_std requires at least one value")
    floats = [float(v) for v in values]
    avg = statistics.fmean(floats)
    sd = statistics.stdev(floats) if len(floats) >= 2 else 0.0
    return avg, sd


def _policy_label(policy: str, quota_k: int | None) -> str:
    if policy == "quota" and quota_k is not None:
        return f"quota_k{quota_k}"
    return policy


def _policy_sort_key(label: str) -> tuple[int, str]:
    return CANONICAL_POLICY_ORDER.get(label, 99), label


@dataclass
class _RunAudit:
    run_id: str
    run_dir: str
    valid: bool
    instrumented: bool
    policy_label: str
    workload: str
    arrival_rate_rps: float | None
    trace_sha256: str | None
    max_cached_tokens: int | None
    num_cache_polluted: int
    errors: list[str]
    warnings: list[str]


def _check_header_config(
    meta: RunMetadata,
    header: ServerRunHeader,
    errors: list[str],
) -> None:
    exp = meta.experiment
    if exp.get("policy") != header.schedule_policy:
        errors.append(
            f"Policy mismatch: metadata.experiment['policy']={exp.get('policy')!r} "
            f"vs server run_header.schedule_policy={header.schedule_policy!r}"
        )
    if exp.get("quota_k") != header.prefill_quota:
        errors.append(
            f"Quota mismatch: metadata.experiment['quota_k']={exp.get('quota_k')!r} "
            f"vs server run_header.prefill_quota={header.prefill_quota!r}"
        )

    srv_cfg = meta.server_config
    field_pairs: tuple[tuple[str, str, Any], ...] = (
        ("model", "model_path", header.model_path),
        ("max_extend_tokens", "max_extend_tokens", header.max_extend_tokens),
        ("max_running_req", "max_running_req", header.max_running_req),
        ("max_seq_len_override", "max_seq_len_override", header.max_seq_len_override),
        ("num_page_override", "num_page_override", header.num_page_override),
        ("cache_type", "cache_type", header.cache_type),
        ("overlap_scheduling", "overlap_scheduling", header.overlap_scheduling),
    )
    for meta_key, header_key, header_val in field_pairs:
        meta_val = srv_cfg.get(meta_key)
        if meta_val is not None and meta_val != header_val:
            errors.append(
                f"Server config mismatch for {meta_key}: metadata={meta_val!r} "
                f"vs run_header.{header_key}={header_val!r}"
            )


def _analyze_single_run(
    run_dir: Path,
    *,
    max_allowed_cached_tokens: int,
    jitter_warn_ms: float,
) -> tuple[dict[str, Any] | None, _RunAudit]:
    errors: list[str] = []
    warnings: list[str] = []

    meta_path = run_dir / "metadata.json"
    try:
        meta = RunMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    except Exception as exc:
        msg = f"Failed to load metadata.json: {exc}"
        errors.append(msg)
        return None, _RunAudit(
            run_id=run_dir.name,
            run_dir=str(run_dir),
            valid=False,
            instrumented=False,
            policy_label="",
            workload="",
            arrival_rate_rps=None,
            trace_sha256=None,
            max_cached_tokens=None,
            num_cache_polluted=0,
            errors=errors,
            warnings=warnings,
        )

    exp = meta.experiment
    workload = str(exp.get("workload") or "")
    arrival_pattern = str(exp.get("arrival_pattern") or "")
    raw_rps = exp.get("arrival_rate_rps")
    arrival_rate_rps = float(raw_rps) if isinstance(raw_rps, (int, float)) and not isinstance(raw_rps, bool) else None
    policy = str(exp.get("policy") or "")
    raw_quota = exp.get("quota_k")
    quota_k = raw_quota if isinstance(raw_quota, int) and not isinstance(raw_quota, bool) else None
    instrumented = bool(exp.get("instrumented", False))
    raw_repeat = exp.get("repeat_id")
    repeat_id = raw_repeat if isinstance(raw_repeat, int) and not isinstance(raw_repeat, bool) else None
    policy_label = _policy_label(policy, quota_k)
    trace_sha256 = str(meta.trace.get("sha256") or "") or None

    if not workload:
        errors.append("Missing experiment['workload'] in metadata.json")
    if not policy:
        errors.append("Missing experiment['policy'] in metadata.json")
    if trace_sha256 is None:
        errors.append("Missing trace['sha256'] in metadata.json")

    client_path = run_dir / "client_results.jsonl"
    if not client_path.is_file():
        errors.append("Missing client_results.jsonl")
        return None, _RunAudit(
            run_id=meta.run_id,
            run_dir=str(run_dir),
            valid=False,
            instrumented=instrumented,
            policy_label=policy_label,
            workload=workload,
            arrival_rate_rps=arrival_rate_rps,
            trace_sha256=trace_sha256,
            max_cached_tokens=None,
            num_cache_polluted=0,
            errors=errors,
            warnings=warnings,
        )

    try:
        client_results = read_jsonl(client_path, ClientRequestResult)
    except Exception as exc:
        errors.append(f"Failed to parse client_results.jsonl: {exc}")
        return None, _RunAudit(
            run_id=meta.run_id,
            run_dir=str(run_dir),
            valid=False,
            instrumented=instrumented,
            policy_label=policy_label,
            workload=workload,
            arrival_rate_rps=arrival_rate_rps,
            trace_sha256=trace_sha256,
            max_cached_tokens=None,
            num_cache_polluted=0,
            errors=errors,
            warnings=warnings,
        )

    if not client_results:
        errors.append("client_results.jsonl contains zero records")
        return None, _RunAudit(
            run_id=meta.run_id,
            run_dir=str(run_dir),
            valid=False,
            instrumented=instrumented,
            policy_label=policy_label,
            workload=workload,
            arrival_rate_rps=arrival_rate_rps,
            trace_sha256=trace_sha256,
            max_cached_tokens=None,
            num_cache_polluted=0,
            errors=errors,
            warnings=warnings,
        )

    header: ServerRunHeader | None = None
    summaries: list[ServerRequestSummary] = []
    steps: list[ServerSchedulerStep] = []
    joined: list[tuple[ClientRequestResult, ServerRequestSummary]] = []
    max_cached_tokens: int | None = None
    num_cache_polluted = 0

    if instrumented:
        server_path = run_dir / "server_metrics.jsonl"
        if not server_path.is_file():
            errors.append("Instrumented run missing server_metrics.jsonl")
        else:
            try:
                header, summaries, steps = parse_server_metrics_jsonl(server_path)
            except Exception as exc:
                errors.append(f"Failed to parse server_metrics.jsonl: {exc}")
            else:
                if header is None:
                    errors.append("Missing run_header event in server_metrics.jsonl")
                else:
                    _check_header_config(meta, header, errors)

                summary_by_uid: dict[int, ServerRequestSummary] = {}
                for srv in summaries:
                    if srv.uid in summary_by_uid:
                        errors.append(f"Duplicate server request_summary uid={srv.uid}")
                    summary_by_uid[srv.uid] = srv

                for client in client_results:
                    if client.status != "ok":
                        continue
                    if client.server_uid is None:
                        errors.append(f"Completed request {client.req_id!r} has server_uid=None")
                        continue
                    srv = summary_by_uid.get(client.server_uid)
                    if srv is None:
                        errors.append(
                            f"Completed request {client.req_id!r} server_uid={client.server_uid} "
                            "missing from server_metrics.jsonl"
                        )
                        continue
                    if srv.status != "finished":
                        errors.append(
                            f"Joined uid={client.server_uid} ({client.req_id}) has server status="
                            f"{srv.status!r}, expected 'finished'"
                        )
                        continue
                    if client.received_token_chunks != srv.output_tokens:
                        errors.append(
                            f"Output token mismatch for uid={client.server_uid} ({client.req_id}): "
                            f"client={client.received_token_chunks}, server={srv.output_tokens}"
                        )
                        continue
                    joined.append((client, srv))

                cached_vals = [srv.cached_tokens for _, srv in joined if srv.cached_tokens is not None]
                if cached_vals:
                    max_cached_tokens = max(cached_vals)
                    num_cache_polluted = sum(1 for v in cached_vals if v > max_allowed_cached_tokens)
                    if num_cache_polluted > 0:
                        errors.append(
                            f"RadixCache pollution detected: {num_cache_polluted} requests had "
                            f"cached_tokens > {max_allowed_cached_tokens} (max={max_cached_tokens})"
                        )

    num_requests = len(client_results)
    ok_results = [r for r in client_results if r.status == "ok"]
    num_ok = len(ok_results)
    num_timeout = sum(1 for r in client_results if r.status == "timeout")
    num_error = sum(1 for r in client_results if r.status in {"http_error", "stream_error"})
    failure_rate = (num_requests - num_ok) / num_requests
    timeout_rate = num_timeout / num_requests
    error_rate = num_error / num_requests

    ttft_vals = [r.ttft_ms for r in ok_results if r.ttft_ms is not None]
    comp_vals = [r.completion_latency_ms for r in ok_results if r.completion_latency_ms is not None]
    total_output_tokens = sum(r.received_token_chunks for r in ok_results)

    raw_makespan = meta.timing.get("makespan_s")
    makespan_s = (
        float(raw_makespan)
        if isinstance(raw_makespan, (int, float)) and not isinstance(raw_makespan, bool)
        else None
    )
    output_throughput_tok_s = (
        (total_output_tokens / makespan_s)
        if (makespan_s is not None and makespan_s > 0.0)
        else None
    )
    client_gap_vals = [r.client_max_chunk_gap_ms for r in ok_results if r.client_max_chunk_gap_ms is not None]
    jitter_vals = [r.dispatch_jitter_ms for r in client_results]
    dispatch_jitter_p95_ms = percentile_linear(jitter_vals, 95.0) if jitter_vals else None
    if dispatch_jitter_p95_ms is not None and dispatch_jitter_p95_ms > jitter_warn_ms:
        warnings.append(
            f"High dispatch jitter: dispatch_jitter_p95_ms={dispatch_jitter_p95_ms:.3f} > {jitter_warn_ms:.3f}"
        )

    short_ttft_vals = [r.ttft_ms for r in ok_results if r.request_class == "short" and r.ttft_ms is not None]
    long_ttft_vals = [r.ttft_ms for r in ok_results if r.request_class == "long" and r.ttft_ms is not None]

    server_p95_max_token_gap_ms: float | None = None
    short_server_p95_max_token_gap_ms: float | None = None
    long_server_p95_max_token_gap_ms: float | None = None
    mean_queue_wait_ms: float | None = None
    prefill_step_ratio: float | None = None
    max_consec_prefill: int | None = None
    fallback_steps: int | None = None

    if instrumented:
        gap_vals = [
            srv.max_token_gap_ms
            for _, srv in joined
            if srv.status == "finished" and srv.output_tokens >= 2 and srv.max_token_gap_ms is not None
        ]
        if gap_vals:
            server_p95_max_token_gap_ms = percentile_linear(gap_vals, 95.0)

        short_gap_vals = [
            srv.max_token_gap_ms
            for c, srv in joined
            if c.request_class == "short"
            and srv.status == "finished"
            and srv.output_tokens >= 2
            and srv.max_token_gap_ms is not None
        ]
        if short_gap_vals:
            short_server_p95_max_token_gap_ms = percentile_linear(short_gap_vals, 95.0)

        long_gap_vals = [
            srv.max_token_gap_ms
            for c, srv in joined
            if c.request_class == "long"
            and srv.status == "finished"
            and srv.output_tokens >= 2
            and srv.max_token_gap_ms is not None
        ]
        if long_gap_vals:
            long_server_p95_max_token_gap_ms = percentile_linear(long_gap_vals, 95.0)

        qw_vals = [srv.queue_wait_ms for _, srv in joined if srv.queue_wait_ms is not None]
        if qw_vals:
            mean_queue_wait_ms = statistics.fmean(qw_vals)

        if steps:
            prefill_steps = sum(1 for s in steps if s.phase == "prefill")
            prefill_step_ratio = prefill_steps / len(steps)
            max_consec_prefill = max(s.consec_prefill_count for s in steps)
            fallback_steps = sum(1 for s in steps if s.fallback)

    valid = len(errors) == 0
    row: dict[str, Any] = {
        "run_id": meta.run_id,
        "workload": workload,
        "arrival_pattern": arrival_pattern,
        "arrival_rate_rps": arrival_rate_rps,
        "policy": policy,
        "quota_k": quota_k,
        "policy_label": policy_label,
        "instrumented": instrumented,
        "repeat_id": repeat_id,
        "trace_sha256": trace_sha256,
        "audit_passed": valid,
        "num_audit_errors": len(errors),
        "num_audit_warnings": len(warnings),
        "max_cached_tokens": max_cached_tokens,
        "num_cache_polluted": num_cache_polluted,
        "num_requests": num_requests,
        "num_ok": num_ok,
        "num_timeout": num_timeout,
        "num_error": num_error,
        "failure_rate": failure_rate,
        "timeout_rate": timeout_rate,
        "error_rate": error_rate,
        "ttft_mean_ms": statistics.fmean(ttft_vals) if ttft_vals else None,
        "ttft_p50_ms": percentile_linear(ttft_vals, 50.0) if ttft_vals else None,
        "ttft_p95_ms": percentile_linear(ttft_vals, 95.0) if ttft_vals else None,
        "completion_latency_mean_ms": statistics.fmean(comp_vals) if comp_vals else None,
        "completion_latency_p50_ms": percentile_linear(comp_vals, 50.0) if comp_vals else None,
        "completion_latency_p95_ms": percentile_linear(comp_vals, 95.0) if comp_vals else None,
        "total_output_tokens": total_output_tokens,
        "makespan_s": makespan_s,
        "output_throughput_tok_s": output_throughput_tok_s,
        "client_p95_max_chunk_gap_ms": percentile_linear(client_gap_vals, 95.0) if client_gap_vals else None,
        "dispatch_jitter_p95_ms": dispatch_jitter_p95_ms,
        "server_p95_max_token_gap_ms": server_p95_max_token_gap_ms,
        "short_ttft_p95_ms": percentile_linear(short_ttft_vals, 95.0) if short_ttft_vals else None,
        "long_ttft_p95_ms": percentile_linear(long_ttft_vals, 95.0) if long_ttft_vals else None,
        "short_server_p95_max_token_gap_ms": short_server_p95_max_token_gap_ms,
        "long_server_p95_max_token_gap_ms": long_server_p95_max_token_gap_ms,
        "mean_queue_wait_ms": mean_queue_wait_ms,
        "prefill_step_ratio": prefill_step_ratio,
        "max_consec_prefill": max_consec_prefill,
        "fallback_steps": fallback_steps,
    }
    audit = _RunAudit(
        run_id=meta.run_id,
        run_dir=str(run_dir),
        valid=valid,
        instrumented=instrumented,
        policy_label=policy_label,
        workload=workload,
        arrival_rate_rps=arrival_rate_rps,
        trace_sha256=trace_sha256,
        max_cached_tokens=max_cached_tokens,
        num_cache_polluted=num_cache_polluted,
        errors=errors,
        warnings=warnings,
    )
    return row, audit


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_format_csv_cell(row.get(col)) for col in columns])


def _format_mean_std(row: dict[str, Any], metric: str, decimals: int = 2) -> str:
    mean_v = row.get(f"{metric}_mean")
    std_v = row.get(f"{metric}_std")
    if mean_v is None:
        return "N/A"
    if std_v is None:
        return f"{mean_v:.{decimals}f}"
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"


def _build_summary_markdown(
    *,
    audit_report: dict[str, Any],
    aggregated_rows: list[dict[str, Any]],
    overhead_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# Benchmark Evaluation Summary",
        "",
        "## 1. Audit Status",
        f"- **Runs discovered**: {audit_report['total_runs_discovered']}",
        f"- **Valid runs**: {audit_report['valid_runs']}",
        f"- **Total errors**: {audit_report['total_errors']}",
        f"- **Total warnings**: {audit_report['total_warnings']}",
        "",
    ]

    if audit_report["group_errors"] or any(r["errors"] for r in audit_report["runs"]):
        lines.append("### Audit Errors")
        for g_err in audit_report["group_errors"]:
            lines.append(f"- Group `{g_err['group']}`: {g_err['message']}")
        for run in audit_report["runs"]:
            for msg in run["errors"]:
                lines.append(f"- Run `{run['run_id']}`: {msg}")
        lines.append("")

    if audit_report["group_warnings"] or any(r["warnings"] for r in audit_report["runs"]):
        lines.append("### Audit Warnings")
        for g_warn in audit_report["group_warnings"]:
            lines.append(f"- Group `{g_warn['group']}`: {g_warn['message']}")
        for run in audit_report["runs"]:
            for msg in run["warnings"]:
                lines.append(f"- Run `{run['run_id']}`: {msg}")
        lines.append("")

    lines.extend(
        [
            "## 2. Core Aggregated Metrics (`mean ± std`)",
            "",
            "| Workload | RPS | Policy | Inst | N | Fail Rate (%) | TTFT Mean (ms) | TTFT P95 (ms) | Throughput (tok/s) | Server P95 Max Gap (ms) | Completion P95 (ms) |",
            "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in aggregated_rows:
        fail_mean = row.get("failure_rate_mean")
        fail_std = row.get("failure_rate_std")
        fail_str = (
            f"{fail_mean * 100:.2f} ± {fail_std * 100:.2f}"
            if (fail_mean is not None and fail_std is not None)
            else "N/A"
        )
        rps_val = row.get("arrival_rate_rps")
        rps_str = f"{rps_val:g}" if isinstance(rps_val, (int, float)) else "N/A"
        lines.append(
            f"| {row['workload']} | {rps_str} | {row['policy_label']} | "
            f"{'yes' if row['instrumented'] else 'no'} | {row['num_repeats']} | "
            f"{fail_str} | {_format_mean_std(row, 'ttft_mean_ms')} | "
            f"{_format_mean_std(row, 'ttft_p95_ms')} | "
            f"{_format_mean_std(row, 'output_throughput_tok_s')} | "
            f"{_format_mean_std(row, 'server_p95_max_token_gap_ms')} | "
            f"{_format_mean_std(row, 'completion_latency_p95_ms')} |"
        )
    lines.append("")

    strat_rows = [
        r
        for r in aggregated_rows
        if r.get("short_ttft_p95_ms_mean") is not None or r.get("long_ttft_p95_ms_mean") is not None
    ]
    if strat_rows:
        lines.extend(
            [
                "## 3. Mixed Short vs. Long Stratification",
                "",
                "| Workload | RPS | Policy | Inst | Short TTFT P95 (ms) | Long TTFT P95 (ms) | Short Server P95 Gap (ms) | Long Server P95 Gap (ms) |",
                "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in strat_rows:
            rps_val = row.get("arrival_rate_rps")
            rps_str = f"{rps_val:g}" if isinstance(rps_val, (int, float)) else "N/A"
            lines.append(
                f"| {row['workload']} | {rps_str} | {row['policy_label']} | "
                f"{'yes' if row['instrumented'] else 'no'} | "
                f"{_format_mean_std(row, 'short_ttft_p95_ms')} | "
                f"{_format_mean_std(row, 'long_ttft_p95_ms')} | "
                f"{_format_mean_std(row, 'short_server_p95_max_token_gap_ms')} | "
                f"{_format_mean_std(row, 'long_server_p95_max_token_gap_ms')} |"
            )
        lines.append("")

    if overhead_rows:
        lines.extend(
            [
                "## 4. Instrumentation Overhead (`(inst - noinst) / noinst * 100%`)",
                "",
                "| Workload | RPS | Policy | TTFT Mean Delta (%) | TTFT P95 Delta (%) | Throughput Delta (%) | Completion Mean Delta (%) | Completion P95 Delta (%) |",
                "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in overhead_rows:
            rps_val = row.get("arrival_rate_rps")
            rps_str = f"{rps_val:g}" if isinstance(rps_val, (int, float)) else "N/A"
            deltas = []
            for metric in OVERHEAD_METRIC_NAMES:
                dv = row.get(f"{metric}_delta_pct")
                deltas.append(f"{dv:+.2f}%" if dv is not None else "N/A")
            lines.append(
                f"| {row['workload']} | {rps_str} | {row['policy_label']} | "
                + " | ".join(deltas)
                + " |"
            )
        lines.append("")

    return "\n".join(lines)


def analyze_runs(
    *,
    runs_dir: Path,
    output_dir: Path,
    max_allowed_cached_tokens: int = 8,
    jitter_warn_ms: float = 50.0,
) -> dict[str, Any]:
    """Audit run directories under runs_dir and emit CSV, JSON, and Markdown summaries."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")

    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir() and (p / "metadata.json").is_file()),
        key=lambda p: p.name,
    )

    per_run_rows: list[dict[str, Any]] = []
    run_audits: list[_RunAudit] = []
    for rdir in run_dirs:
        row, audit = _analyze_single_run(
            rdir,
            max_allowed_cached_tokens=max_allowed_cached_tokens,
            jitter_warn_ms=jitter_warn_ms,
        )
        run_audits.append(audit)
        if row is not None:
            per_run_rows.append(row)

    group_errors: list[dict[str, str]] = []
    group_warnings: list[dict[str, str]] = []

    # Cross-policy trace_sha256 consistency grouped by (workload, arrival_pattern, arrival_rate_rps)
    trace_groups: dict[tuple[str, str, float | None], set[str]] = {}
    for row in per_run_rows:
        if row["trace_sha256"]:
            tkey = (row["workload"], row["arrival_pattern"], row["arrival_rate_rps"])
            trace_groups.setdefault(tkey, set()).add(row["trace_sha256"])
    for (wk, pat, rps), shas in sorted(trace_groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or 0.0)):
        if len(shas) > 1:
            group_errors.append(
                {
                    "group": f"{wk}/{pat}/rps={rps}",
                    "message": f"Inconsistent trace_sha256 values across runs in group: {sorted(shas)}",
                }
            )

    # Group all runs by config key to check minimum 3 valid repeats, and aggregate valid ones
    ConfigKey = tuple[str, str, float | None, str, int | None, str, bool]
    all_grouped: dict[ConfigKey, list[dict[str, Any]]] = {}
    valid_grouped: dict[ConfigKey, list[dict[str, Any]]] = {}
    for row in per_run_rows:
        ckey: ConfigKey = (
            row["workload"],
            row["arrival_pattern"],
            row["arrival_rate_rps"],
            row["policy"],
            row["quota_k"],
            row["policy_label"],
            row["instrumented"],
        )
        all_grouped.setdefault(ckey, []).append(row)
        if row["audit_passed"]:
            valid_grouped.setdefault(ckey, []).append(row)

    sorted_keys = sorted(
        all_grouped.keys(),
        key=lambda k: (k[0], k[1], k[2] or 0.0, _policy_sort_key(k[5]), not k[6]),
    )

    aggregated_rows: list[dict[str, Any]] = []
    for ckey in sorted_keys:
        wk, pat, rps, policy, quota_k, policy_label, instrumented = ckey
        valid_runs = valid_grouped.get(ckey, [])
        if len(valid_runs) < 3:
            group_warnings.append(
                {
                    "group": f"{wk}/rps={rps}/{policy_label}/inst={instrumented}",
                    "message": f"Only {len(valid_runs)} valid runs in group (< 3 repeats)",
                }
            )
        if not valid_runs:
            continue

        agg_row: dict[str, Any] = {
            "workload": wk,
            "arrival_pattern": pat,
            "arrival_rate_rps": rps,
            "policy": policy,
            "quota_k": quota_k,
            "policy_label": policy_label,
            "instrumented": instrumented,
            "num_repeats": len(valid_runs),
        }
        for metric in AGGREGATED_METRIC_NAMES:
            vals = [float(r[metric]) for r in valid_runs if r.get(metric) is not None]
            if vals:
                m_avg, m_std = mean_std(vals)
                agg_row[f"{metric}_mean"] = m_avg
                agg_row[f"{metric}_std"] = m_std
            else:
                agg_row[f"{metric}_mean"] = None
                agg_row[f"{metric}_std"] = None
        aggregated_rows.append(agg_row)

    # Overhead pairing: match (workload, arrival_pattern, arrival_rate_rps, policy, quota_k, policy_label)
    OverheadKey = tuple[str, str, float | None, str, int | None, str]
    agg_by_overhead: dict[OverheadKey, dict[bool, dict[str, Any]]] = {}
    for row in aggregated_rows:
        okey: OverheadKey = (
            row["workload"],
            row["arrival_pattern"],
            row["arrival_rate_rps"],
            row["policy"],
            row["quota_k"],
            row["policy_label"],
        )
        agg_by_overhead.setdefault(okey, {})[bool(row["instrumented"])] = row

    overhead_rows: list[dict[str, Any]] = []
    for okey in sorted(
        agg_by_overhead.keys(),
        key=lambda k: (k[0], k[1], k[2] or 0.0, _policy_sort_key(k[5])),
    ):
        pair = agg_by_overhead[okey]
        if True not in pair or False not in pair:
            continue
        inst_row = pair[True]
        noinst_row = pair[False]
        wk, pat, rps, policy, quota_k, policy_label = okey
        oh_row: dict[str, Any] = {
            "workload": wk,
            "arrival_pattern": pat,
            "arrival_rate_rps": rps,
            "policy": policy,
            "quota_k": quota_k,
            "policy_label": policy_label,
            "inst_repeats": inst_row["num_repeats"],
            "noinst_repeats": noinst_row["num_repeats"],
        }
        for metric in OVERHEAD_METRIC_NAMES:
            iv = inst_row.get(f"{metric}_mean")
            nv = noinst_row.get(f"{metric}_mean")
            oh_row[f"{metric}_inst_mean"] = iv
            oh_row[f"{metric}_noinst_mean"] = nv
            oh_row[f"{metric}_delta_pct"] = (
                ((iv - nv) / nv * 100.0) if (iv is not None and nv is not None and nv > 0.0) else None
            )
        overhead_rows.append(oh_row)

    total_errors = sum(len(a.errors) for a in run_audits) + len(group_errors)
    total_warnings = sum(len(a.warnings) for a in run_audits) + len(group_warnings)
    valid_runs_count = sum(1 for a in run_audits if a.valid)

    audit_report: dict[str, Any] = {
        "schema_version": 1,
        "runs_dir": str(runs_dir),
        "total_runs_discovered": len(run_audits),
        "valid_runs": valid_runs_count,
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "strict_passed": total_errors == 0,
        "runs": [asdict(a) for a in run_audits],
        "group_errors": group_errors,
        "group_warnings": group_warnings,
    }

    agg_columns: list[str] = [
        "workload",
        "arrival_pattern",
        "arrival_rate_rps",
        "policy",
        "quota_k",
        "policy_label",
        "instrumented",
        "num_repeats",
    ]
    for metric in AGGREGATED_METRIC_NAMES:
        agg_columns.extend((f"{metric}_mean", f"{metric}_std"))

    overhead_columns: list[str] = [
        "workload",
        "arrival_pattern",
        "arrival_rate_rps",
        "policy",
        "quota_k",
        "policy_label",
        "inst_repeats",
        "noinst_repeats",
    ]
    for metric in OVERHEAD_METRIC_NAMES:
        overhead_columns.extend((f"{metric}_inst_mean", f"{metric}_noinst_mean", f"{metric}_delta_pct"))

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_run_metrics.csv", PER_RUN_CSV_COLUMNS, per_run_rows)
    _write_csv(output_dir / "aggregated_metrics.csv", agg_columns, aggregated_rows)
    _write_csv(output_dir / "overhead_summary.csv", overhead_columns, overhead_rows)

    with (output_dir / "audit_report.json").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n")

    summary_md = _build_summary_markdown(
        audit_report=audit_report,
        aggregated_rows=aggregated_rows,
        overhead_rows=overhead_rows,
    )
    with (output_dir / "summary.md").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(summary_md)

    return audit_report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for benchmark analysis and auditing."""
    parser = argparse.ArgumentParser(
        description="Audit benchmark runs and aggregate per-run/group/overhead metrics."
    )
    parser.add_argument("--runs-dir", required=True, type=Path, help="Directory containing run subdirectories.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for CSV/JSON/MD outputs.")
    parser.add_argument(
        "--max-allowed-cached-tokens",
        type=int,
        default=8,
        help="Maximum allowed RadixCache cached_tokens per joined request (default: 8).",
    )
    parser.add_argument(
        "--jitter-warn-ms",
        type=float,
        default=50.0,
        help="Advisory warning threshold for dispatch_jitter_p95_ms (default: 50.0).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any audit errors are detected.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for benchmark analysis."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = analyze_runs(
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
        max_allowed_cached_tokens=args.max_allowed_cached_tokens,
        jitter_warn_ms=args.jitter_warn_ms,
    )
    print(
        f"Analyzed {report['total_runs_discovered']} runs "
        f"(valid={report['valid_runs']}, errors={report['total_errors']}, warnings={report['total_warnings']}) "
        f"-> {args.output_dir}"
    )
    if args.strict and report["total_errors"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
