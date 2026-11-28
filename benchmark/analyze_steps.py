"""Server-side scheduler_step diagnostics and SLO Goodput analyzer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import statistics
import sys
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.analyze import (
    _policy_label,
    _policy_sort_key,
    _write_csv,
    mean_std,
    percentile_linear,
)
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    ServerRequestSummary,
    ServerSchedulerStep,
    parse_server_metrics_jsonl,
    read_jsonl,
)

STEP_METRIC_NAMES: tuple[str, ...] = (
    "total_steps",
    "prefill_steps",
    "decode_steps",
    "prefill_step_ratio",
    "fallback_steps",
    "decode_batch_size_mean",
    "decode_batch_size_p10",
    "decode_batch_size_p50",
    "decode_batch_size_max",
    "prefill_batch_size_mean",
    "prefill_batch_tokens_mean",
    "prefill_queue_len_mean",
    "prefill_queue_len_p95",
    "prefill_queue_len_max",
    "decode_running_len_mean",
    "decode_running_len_p50",
    "decode_running_len_max",
)

STEP_PER_RUN_COLUMNS: tuple[str, ...] = (
    "run_id",
    "workload",
    "arrival_pattern",
    "arrival_rate_rps",
    "policy",
    "quota_k",
    "policy_label",
    "repeat_id",
    "win_start_ns",
    "win_end_ns",
    *STEP_METRIC_NAMES,
)

STEP_SUMMARY_COLUMNS: tuple[str, ...] = (
    "workload",
    "arrival_pattern",
    "arrival_rate_rps",
    "policy",
    "quota_k",
    "policy_label",
    "num_repeats",
    *(col for metric in STEP_METRIC_NAMES for col in (f"{metric}_mean", f"{metric}_std")),
)

GOODPUT_METRIC_NAMES: tuple[str, ...] = (
    "slo_attainment_rate",
    "goodput_req_s",
    "goodput_tok_s",
    "ttft_slo_attainment_rate",
    "ttft_goodput_req_s",
    "ttft_goodput_tok_s",
)

GOODPUT_SUMMARY_COLUMNS: tuple[str, ...] = (
    "workload",
    "arrival_pattern",
    "arrival_rate_rps",
    "policy",
    "quota_k",
    "policy_label",
    "instrumented",
    "num_repeats",
    "ttft_slo_ms",
    "gap_slo_ms",
    *(col for metric in GOODPUT_METRIC_NAMES for col in (f"{metric}_mean", f"{metric}_std")),
)

TIMESERIES_COLUMNS: tuple[str, ...] = (
    "workload",
    "arrival_rate_rps",
    "policy_label",
    "repeat_id",
    "bucket_idx",
    "t_s",
    "decode_batch_size_mean",
    "prefill_queue_len_mean",
    "decode_running_len_mean",
    "prefill_step_frac",
    "num_steps",
)


def _format_rps_slug(rps: float | None) -> str:
    if rps is None:
        return "na"
    return f"{rps:g}"


def _as_optional_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _as_optional_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return None


def _slice_measured_steps(
    client_results: Sequence[ClientRequestResult],
    summaries: Sequence[ServerRequestSummary],
    steps: Sequence[ServerSchedulerStep],
) -> tuple[list[ServerSchedulerStep], int, int]:
    """Slice scheduler_step records strictly to [min(enqueue_ts_ns), max(finish_ts_ns)]."""
    if not steps:
        return [], 0, 0

    measured_uids = {c.server_uid for c in client_results if c.server_uid is not None}
    srv_by_uid = {s.uid: s for s in summaries}
    matched = [srv_by_uid[uid] for uid in measured_uids if uid in srv_by_uid]

    enqueue_vals = [s.enqueue_ts_ns for s in matched if s.enqueue_ts_ns is not None]
    finish_vals = [s.finish_ts_ns for s in matched if s.finish_ts_ns is not None]
    if enqueue_vals and finish_vals:
        win_start_ns = min(enqueue_vals)
        win_end_ns = max(finish_vals)
        sliced = [step for step in steps if win_start_ns <= step.ts_ns <= win_end_ns]
        sliced.sort(key=lambda s: (s.ts_ns, s.step_idx))
        return sliced, win_start_ns, win_end_ns

    all_steps = sorted(steps, key=lambda s: (s.ts_ns, s.step_idx))
    return all_steps, all_steps[0].ts_ns, all_steps[-1].ts_ns


def _compute_step_metrics(sliced_steps: Sequence[ServerSchedulerStep]) -> dict[str, Any]:
    total_steps = len(sliced_steps)
    prefill_list = [s for s in sliced_steps if s.phase == "prefill"]
    decode_list = [s for s in sliced_steps if s.phase == "decode"]
    prefill_steps = len(prefill_list)
    decode_steps = len(decode_list)

    decode_sizes = [float(s.batch_size) for s in decode_list]
    prefill_sizes = [float(s.batch_size) for s in prefill_list]
    prefill_tokens = [float(s.batch_tokens) for s in prefill_list]
    pq_lens = [float(s.prefill_queue_len) for s in sliced_steps]
    dr_lens = [float(s.decode_running_len) for s in sliced_steps]

    return {
        "total_steps": total_steps,
        "prefill_steps": prefill_steps,
        "decode_steps": decode_steps,
        "prefill_step_ratio": (prefill_steps / total_steps) if total_steps > 0 else None,
        "fallback_steps": sum(1 for s in sliced_steps if s.fallback),
        "decode_batch_size_mean": statistics.fmean(decode_sizes) if decode_sizes else None,
        "decode_batch_size_p10": percentile_linear(decode_sizes, 10.0) if decode_sizes else None,
        "decode_batch_size_p50": percentile_linear(decode_sizes, 50.0) if decode_sizes else None,
        "decode_batch_size_max": max(s.batch_size for s in decode_list) if decode_list else None,
        "prefill_batch_size_mean": statistics.fmean(prefill_sizes) if prefill_sizes else None,
        "prefill_batch_tokens_mean": statistics.fmean(prefill_tokens) if prefill_tokens else None,
        "prefill_queue_len_mean": statistics.fmean(pq_lens) if pq_lens else None,
        "prefill_queue_len_p95": percentile_linear(pq_lens, 95.0) if pq_lens else None,
        "prefill_queue_len_max": max(s.prefill_queue_len for s in sliced_steps) if sliced_steps else None,
        "decode_running_len_mean": statistics.fmean(dr_lens) if dr_lens else None,
        "decode_running_len_p50": percentile_linear(dr_lens, 50.0) if dr_lens else None,
        "decode_running_len_max": max(s.decode_running_len for s in sliced_steps) if sliced_steps else None,
    }


def _compute_run_goodput(
    *,
    meta: RunMetadata,
    client_results: Sequence[ClientRequestResult],
    summaries: Sequence[ServerRequestSummary],
    instrumented: bool,
    ttft_slo_ms: float,
    gap_slo_ms: float,
) -> dict[str, Any]:
    total_measured = len(client_results)
    makespan_s = _as_optional_float(meta.timing.get("makespan_s"))
    if (makespan_s is None or makespan_s <= 0.0) and client_results:
        send_times = [c.actual_send_s for c in client_results]
        finish_times = [
            c.actual_send_s + (c.completion_latency_ms / 1000.0)
            for c in client_results
            if c.completion_latency_ms is not None
        ]
        if send_times and finish_times:
            span = max(finish_times) - min(send_times)
            if span > 0.0:
                makespan_s = span

    srv_by_uid = {s.uid: s for s in summaries}
    ttft_ok_clients = [
        c
        for c in client_results
        if c.status == "ok" and c.ttft_ms is not None and c.ttft_ms <= ttft_slo_ms
    ]
    ttft_ok_count = len(ttft_ok_clients)
    ttft_ok_tokens = sum(c.received_token_chunks for c in ttft_ok_clients)

    valid_rate = total_measured > 0
    valid_makespan = makespan_s is not None and makespan_s > 0.0

    ttft_slo_rate = (ttft_ok_count / total_measured) if valid_rate else None
    ttft_goodput_req_s = (ttft_ok_count / makespan_s) if valid_makespan else None
    ttft_goodput_tok_s = (ttft_ok_tokens / makespan_s) if valid_makespan else None

    slo_attainment_rate: float | None = None
    goodput_req_s: float | None = None
    goodput_tok_s: float | None = None
    if instrumented:
        joint_ok_clients: list[ClientRequestResult] = []
        for c in ttft_ok_clients:
            srv = srv_by_uid.get(c.server_uid) if c.server_uid is not None else None
            if (
                srv is not None
                and srv.status == "finished"
                and (srv.max_token_gap_ms is None or srv.max_token_gap_ms <= gap_slo_ms)
            ):
                joint_ok_clients.append(c)
        joint_count = len(joint_ok_clients)
        joint_tokens = sum(c.received_token_chunks for c in joint_ok_clients)
        slo_attainment_rate = (joint_count / total_measured) if valid_rate else None
        goodput_req_s = (joint_count / makespan_s) if valid_makespan else None
        goodput_tok_s = (joint_tokens / makespan_s) if valid_makespan else None

    return {
        "slo_attainment_rate": slo_attainment_rate,
        "goodput_req_s": goodput_req_s,
        "goodput_tok_s": goodput_tok_s,
        "ttft_slo_attainment_rate": ttft_slo_rate,
        "ttft_goodput_req_s": ttft_goodput_req_s,
        "ttft_goodput_tok_s": ttft_goodput_tok_s,
    }


def _aggregate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    group_keys: Sequence[str],
    metric_names: Sequence[str],
    extra_fields: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        grouped.setdefault(key, []).append(row)

    def _sort_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
        key_map = dict(zip(group_keys, key))
        return (
            str(key_map.get("workload") or ""),
            str(key_map.get("arrival_pattern") or ""),
            float(key_map.get("arrival_rate_rps") or 0.0),
            bool(key_map.get("instrumented", True)),
            _policy_sort_key(str(key_map.get("policy_label") or "")),
        )

    out_rows: list[dict[str, Any]] = []
    for gkey in sorted(grouped.keys(), key=_sort_key):
        g_rows = grouped[gkey]
        out: dict[str, Any] = dict(zip(group_keys, gkey))
        out["num_repeats"] = len(g_rows)
        if extra_fields:
            out.update(extra_fields)
        for metric in metric_names:
            vals = [float(r[metric]) for r in g_rows if r.get(metric) is not None]
            if vals:
                avg, sd = mean_std(vals)
                out[f"{metric}_mean"] = avg
                out[f"{metric}_std"] = sd
            else:
                out[f"{metric}_mean"] = None
                out[f"{metric}_std"] = None
        out_rows.append(out)
    return out_rows


def _downsample_steps(
    *,
    workload: str,
    arrival_rate_rps: float | None,
    policy_label: str,
    repeat_id: int | None,
    sliced_steps: Sequence[ServerSchedulerStep],
    win_start_ns: int,
    bucket_s: float,
) -> list[dict[str, Any]]:
    if not sliced_steps:
        return []
    bucket_ns = bucket_s * 1e9
    buckets: dict[int, list[ServerSchedulerStep]] = {}
    for step in sliced_steps:
        bucket_idx = int((step.ts_ns - win_start_ns) / bucket_ns)
        if bucket_idx < 0:
            bucket_idx = 0
        buckets.setdefault(bucket_idx, []).append(step)

    rows: list[dict[str, Any]] = []
    for bucket_idx in sorted(buckets.keys()):
        b_steps = buckets[bucket_idx]
        num_steps = len(b_steps)
        decode_sizes = [float(s.batch_size) for s in b_steps if s.phase == "decode"]
        prefill_steps = sum(1 for s in b_steps if s.phase == "prefill")
        rows.append(
            {
                "workload": workload,
                "arrival_rate_rps": arrival_rate_rps,
                "policy_label": policy_label,
                "repeat_id": repeat_id,
                "bucket_idx": bucket_idx,
                "t_s": round(bucket_idx * bucket_s, 6),
                "decode_batch_size_mean": statistics.fmean(decode_sizes) if decode_sizes else None,
                "prefill_queue_len_mean": statistics.fmean(float(s.prefill_queue_len) for s in b_steps),
                "decode_running_len_mean": statistics.fmean(float(s.decode_running_len) for s in b_steps),
                "prefill_step_frac": prefill_steps / num_steps,
                "num_steps": num_steps,
            }
        )
    return rows


def _generate_diagnostic_plots(
    *,
    plots_dir: Path,
    step_summary_rows: Sequence[dict[str, Any]],
    goodput_summary_rows: Sequence[dict[str, Any]],
    timeseries_by_slice: dict[tuple[str, float | None], list[dict[str, Any]]],
    explicit_rps: float | None,
    ttft_slo_ms: float,
    gap_slo_ms: float,
) -> list[str]:
    """Lazily import matplotlib and emit 300-DPI scheduler-step and goodput figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from benchmark.plot_results import _get_style, _needs_log_scale

    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    extra_index: dict[str, int] = {}

    slices_by_workload: dict[str, list[float | None]] = {}
    for workload, rps_val in sorted(
        timeseries_by_slice.keys(),
        key=lambda k: (k[0], float(k[1] or 0.0)),
    ):
        slices_by_workload.setdefault(workload, []).append(rps_val)

    selected_ts_slices: list[tuple[str, float | None]] = []
    for workload, rps_list in sorted(slices_by_workload.items()):
        if explicit_rps is not None:
            for rps_val in rps_list:
                selected_ts_slices.append((workload, rps_val))
        else:
            non_null = [r for r in rps_list if r is not None]
            target_rps = max(non_null) if non_null else rps_list[-1]
            selected_ts_slices.append((workload, target_rps))

    # 1. Decode batch size comparison + time series, and queue dynamics per selected slice.
    for workload, target_rps in selected_ts_slices:
        ts_rows = timeseries_by_slice.get((workload, target_rps), [])
        summary_rows = [
            r
            for r in step_summary_rows
            if r["workload"] == workload and r["arrival_rate_rps"] == target_rps
        ]
        summary_rows.sort(key=lambda r: _policy_sort_key(str(r["policy_label"])))
        rps_slug = _format_rps_slug(target_rps)
        rps_title = f"{target_rps:g} req/s" if target_rps is not None else "N/A"

        ts_by_policy: dict[str, list[dict[str, Any]]] = {}
        for tr in ts_rows:
            ts_by_policy.setdefault(str(tr["policy_label"]), []).append(tr)
        for p_rows in ts_by_policy.values():
            p_rows.sort(key=lambda r: float(r["t_s"]))

        # Plot A: decode_batch_size_<w>_rps<r>.png
        if summary_rows or ts_by_policy:
            fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
            fig.suptitle(f"{workload}: Decode Batch Size Diagnostics ({rps_title})", fontsize=12)

            bar_rows = [r for r in summary_rows if r.get("decode_batch_size_mean_mean") is not None]
            if bar_rows:
                labels = [_get_style(str(r["policy_label"]), extra_index)["label"] for r in bar_rows]
                colors = [_get_style(str(r["policy_label"]), extra_index)["color"] for r in bar_rows]
                means = [float(r["decode_batch_size_mean_mean"]) for r in bar_rows]
                stds = [float(r.get("decode_batch_size_mean_std") or 0.0) for r in bar_rows]
                x_pos = list(range(len(bar_rows)))
                bars = ax_left.bar(
                    x_pos,
                    means,
                    yerr=stds,
                    color=colors,
                    capsize=4,
                    edgecolor="black",
                    linewidth=0.6,
                )
                max_h = max((m + s for m, s in zip(means, stds)), default=1.0)
                pad = max(max_h * 0.03, 0.2)
                for bar, m_val, s_val in zip(bars, means, stds):
                    ax_left.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        m_val + s_val + pad,
                        f"{m_val:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax_left.set_ylim(top=max(max_h * 1.18, 1.0))
                ax_left.set_xticks(x_pos, labels, rotation=15, ha="right")
            else:
                ax_left.text(0.5, 0.5, "No decode steps", ha="center", va="center", transform=ax_left.transAxes)
            ax_left.set_title("Mean Decode Batch Size Across Repeats")
            ax_left.set_ylabel("Decode Batch Size (requests/step)")
            ax_left.grid(True, axis="y", linestyle="--", alpha=0.4)

            has_ts_decode = False
            for label in sorted(ts_by_policy.keys(), key=_policy_sort_key):
                style = _get_style(label, extra_index)
                pts = [
                    (float(r["t_s"]), float(r["decode_batch_size_mean"]))
                    for r in ts_by_policy[label]
                    if r.get("decode_batch_size_mean") is not None
                ]
                if pts:
                    has_ts_decode = True
                    ax_right.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color=style["color"],
                        label=style["label"],
                        linewidth=1.5,
                    )
            ax_right.set_title("Decode Batch Size Over Time (Representative Repeat)")
            ax_right.set_xlabel("Elapsed Time t (s)")
            ax_right.set_ylabel("Mean Decode Batch Size (requests/step)")
            ax_right.grid(True, linestyle="--", alpha=0.4)
            if has_ts_decode:
                ax_right.legend(frameon=True, fontsize=8.5)
            else:
                ax_right.text(0.5, 0.5, "No decode time series", ha="center", va="center", transform=ax_right.transAxes)

            fname_decode = f"decode_batch_size_{workload}_rps{rps_slug}.png"
            fig.savefig(plots_dir / fname_decode, dpi=300)
            plt.close(fig)
            generated.append(fname_decode)

        # Plot B: queue_dynamics_<w>_rps<r>.png
        if ts_by_policy:
            fig, (ax_top, ax_bot) = plt.subplots(
                2,
                1,
                figsize=(11, 6.4),
                sharex=True,
                constrained_layout=True,
            )
            fig.suptitle(f"{workload}: Queue & Running Batch Dynamics ({rps_title})", fontsize=12)

            all_pq = [
                float(r["prefill_queue_len_mean"])
                for rows_p in ts_by_policy.values()
                for r in rows_p
                if r.get("prefill_queue_len_mean") is not None
            ]
            use_symlog_pq = _needs_log_scale(all_pq)

            for label in sorted(ts_by_policy.keys(), key=_policy_sort_key):
                style = _get_style(label, extra_index)
                p_rows = ts_by_policy[label]
                xs = [float(r["t_s"]) for r in p_rows]
                pq_ys = [float(r["prefill_queue_len_mean"]) for r in p_rows]
                dr_ys = [float(r["decode_running_len_mean"]) for r in p_rows]
                ax_top.plot(xs, pq_ys, color=style["color"], label=style["label"], linewidth=1.6)
                ax_bot.plot(xs, dr_ys, color=style["color"], label=style["label"], linewidth=1.6)

            if use_symlog_pq:
                ax_top.set_yscale("symlog", linthresh=1.0)
                ax_top.set_ylabel("Prefill Queue Length (symlog scale)")
            else:
                ax_top.set_ylabel("Prefill Queue Length (requests)")
            ax_top.set_title("Waiting Prefill Queue Length Over Time")
            ax_top.grid(True, linestyle="--", alpha=0.4)
            ax_top.legend(frameon=True, fontsize=8.5)

            ax_bot.set_title("Active Decode Running Pool Over Time")
            ax_bot.set_xlabel("Elapsed Time t (s)")
            ax_bot.set_ylabel("Decode Running Pool (requests)")
            ax_bot.grid(True, linestyle="--", alpha=0.4)

            fname_queue = f"queue_dynamics_{workload}_rps{rps_slug}.png"
            fig.savefig(plots_dir / fname_queue, dpi=300)
            plt.close(fig)
            generated.append(fname_queue)

    # 2. Goodput summary per workload (only when instrumented joint SLO rows exist).
    goodput_by_workload: dict[str, list[dict[str, Any]]] = {}
    for row in goodput_summary_rows:
        if row.get("instrumented") and row.get("goodput_tok_s_mean") is not None:
            goodput_by_workload.setdefault(str(row["workload"]), []).append(row)

    for workload, w_rows in sorted(goodput_by_workload.items()):
        rps_vals = sorted({float(r["arrival_rate_rps"]) for r in w_rows if r.get("arrival_rate_rps") is not None})
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        slo_title = f"TTFT <= {ttft_slo_ms:g} ms, Token Gap <= {gap_slo_ms:g} ms"

        if len(rps_vals) > 1:
            fig.suptitle(f"{workload}: SLO Goodput vs Arrival Rate ({slo_title})", fontsize=12)
            by_policy: dict[str, list[dict[str, Any]]] = {}
            for row in w_rows:
                by_policy.setdefault(str(row["policy_label"]), []).append(row)

            for label in sorted(by_policy.keys(), key=_policy_sort_key):
                style = _get_style(label, extra_index)
                pts = sorted(by_policy[label], key=lambda r: float(r.get("arrival_rate_rps") or 0.0))
                gp_pts = [
                    (
                        float(r["arrival_rate_rps"]),
                        float(r["goodput_tok_s_mean"]),
                        float(r.get("goodput_tok_s_std") or 0.0),
                    )
                    for r in pts
                    if r.get("arrival_rate_rps") is not None and r.get("goodput_tok_s_mean") is not None
                ]
                att_pts = [
                    (
                        float(r["arrival_rate_rps"]),
                        float(r["slo_attainment_rate_mean"]) * 100.0,
                        float(r.get("slo_attainment_rate_std") or 0.0) * 100.0,
                    )
                    for r in pts
                    if r.get("arrival_rate_rps") is not None and r.get("slo_attainment_rate_mean") is not None
                ]
                if gp_pts:
                    ax_left.errorbar(
                        [p[0] for p in gp_pts],
                        [p[1] for p in gp_pts],
                        yerr=[p[2] for p in gp_pts],
                        color=style["color"],
                        marker=style["marker"],
                        label=style["label"],
                        capsize=3,
                        linewidth=1.8,
                        markersize=6,
                    )
                if att_pts:
                    ax_right.errorbar(
                        [p[0] for p in att_pts],
                        [p[1] for p in att_pts],
                        yerr=[p[2] for p in att_pts],
                        color=style["color"],
                        marker=style["marker"],
                        label=style["label"],
                        capsize=3,
                        linewidth=1.8,
                        markersize=6,
                    )
            ax_left.set_xlabel("Arrival Rate (req/s)")
            ax_right.set_xlabel("Arrival Rate (req/s)")
            ax_left.legend(frameon=True, fontsize=9)
            ax_right.legend(frameon=True, fontsize=9)
        else:
            target_rps = rps_vals[0] if rps_vals else None
            rps_label = f"{target_rps:g} req/s" if target_rps is not None else "N/A"
            fig.suptitle(f"{workload}: SLO Goodput at {rps_label} ({slo_title})", fontsize=12)
            ordered = sorted(w_rows, key=lambda r: _policy_sort_key(str(r["policy_label"])))
            labels = [_get_style(str(r["policy_label"]), extra_index)["label"] for r in ordered]
            colors = [_get_style(str(r["policy_label"]), extra_index)["color"] for r in ordered]
            x_pos = list(range(len(ordered)))

            gp_vals = [float(r["goodput_tok_s_mean"]) for r in ordered]
            gp_errs = [float(r.get("goodput_tok_s_std") or 0.0) for r in ordered]
            bars_gp = ax_left.bar(
                x_pos, gp_vals, yerr=gp_errs, color=colors, capsize=4, edgecolor="black", linewidth=0.6
            )
            max_gp = max((v + e for v, e in zip(gp_vals, gp_errs)), default=1.0)
            for bar, val, err in zip(bars_gp, gp_vals, gp_errs):
                ax_left.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + err + max(max_gp * 0.03, 1.0),
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax_left.set_ylim(top=max(max_gp * 1.18, 1.0))
            ax_left.set_xticks(x_pos, labels, rotation=15, ha="right")

            att_vals = [float(r.get("slo_attainment_rate_mean") or 0.0) * 100.0 for r in ordered]
            att_errs = [float(r.get("slo_attainment_rate_std") or 0.0) * 100.0 for r in ordered]
            bars_att = ax_right.bar(
                x_pos, att_vals, yerr=att_errs, color=colors, capsize=4, edgecolor="black", linewidth=0.6
            )
            max_att = max((v + e for v, e in zip(att_vals, att_errs)), default=10.0)
            for bar, val, err in zip(bars_att, att_vals, att_errs):
                ax_right.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + err + 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax_right.set_ylim(0.0, max(108.0, max_att * 1.12))
            ax_right.set_xticks(x_pos, labels, rotation=15, ha="right")

        ax_left.set_title("Effective Output Goodput")
        ax_left.set_ylabel("Goodput (tok/s)")
        ax_left.grid(True, linestyle="--", alpha=0.4)

        ax_right.set_title("Joint SLO Attainment Rate")
        ax_right.set_ylabel("SLO Attainment (%)")
        ax_right.grid(True, linestyle="--", alpha=0.4)

        fname_gp = f"goodput_{workload}.png"
        fig.savefig(plots_dir / fname_gp, dpi=300)
        plt.close(fig)
        generated.append(fname_gp)

    return generated


def analyze_steps(
    *,
    runs_dir: Path,
    output_dir: Path,
    override_runs_dirs: Sequence[Path] | None = None,
    workload: str | None = None,
    rps: float | None = None,
    bucket_s: float = 1.0,
    ttft_slo_ms: float = 200.0,
    gap_slo_ms: float = 50.0,
    plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract measured-window scheduler_step diagnostics, SLO Goodput, and optional plots."""
    if bucket_s <= 0.0:
        raise ValueError(f"--bucket-s must be > 0, got {bucket_s}")
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    dirs_by_name: dict[str, Path] = {
        p.name: p for p in runs_dir.iterdir() if p.is_dir() and (p / "metadata.json").is_file()
    }
    for override_dir in override_runs_dirs or ():
        if not override_dir.is_dir():
            raise FileNotFoundError(f"Override runs directory not found: {override_dir}")
        for p in override_dir.iterdir():
            if p.is_dir() and (p / "metadata.json").is_file():
                dirs_by_name[p.name] = p
    candidate_dirs = [dirs_by_name[name] for name in sorted(dirs_by_name.keys())]

    step_per_run_rows: list[dict[str, Any]] = []
    goodput_per_run_rows: list[dict[str, Any]] = []
    # Representative run per (workload, rps, policy_label): stores (sort_tuple, ts_rows)
    rep_timeseries: dict[tuple[str, float | None, str], tuple[tuple[int, str], list[dict[str, Any]]]] = {}

    for run_dir in candidate_dirs:
        meta = RunMetadata.from_dict(json.loads((run_dir / "metadata.json").read_text(encoding="utf-8")))
        exp = meta.experiment
        exp_workload = str(exp.get("workload") or "")
        exp_pattern = str(exp.get("arrival_pattern") or "")
        exp_rps = _as_optional_float(exp.get("arrival_rate_rps"))
        exp_policy = str(exp.get("policy") or "")
        exp_quota = _as_optional_int(exp.get("quota_k"))
        exp_repeat = _as_optional_int(exp.get("repeat_id"))
        instrumented = bool(exp.get("instrumented", False))
        policy_label = _policy_label(exp_policy, exp_quota)

        if workload is not None and exp_workload != workload:
            continue
        if rps is not None and (exp_rps is None or abs(exp_rps - rps) > 1e-9):
            continue

        client_path = run_dir / "client_results.jsonl"
        if not client_path.is_file():
            continue
        client_results = read_jsonl(client_path, ClientRequestResult)

        summaries: list[ServerRequestSummary] = []
        steps: list[ServerSchedulerStep] = []
        server_path = run_dir / "server_metrics.jsonl"
        has_server_metrics = instrumented and server_path.is_file()
        if has_server_metrics:
            _, summaries, steps = parse_server_metrics_jsonl(server_path)

        goodput_metrics = _compute_run_goodput(
            meta=meta,
            client_results=client_results,
            summaries=summaries,
            instrumented=has_server_metrics,
            ttft_slo_ms=ttft_slo_ms,
            gap_slo_ms=gap_slo_ms,
        )
        goodput_per_run_rows.append(
            {
                "run_id": meta.run_id,
                "workload": exp_workload,
                "arrival_pattern": exp_pattern,
                "arrival_rate_rps": exp_rps,
                "policy": exp_policy,
                "quota_k": exp_quota,
                "policy_label": policy_label,
                "instrumented": instrumented,
                "repeat_id": exp_repeat,
                **goodput_metrics,
            }
        )

        if not has_server_metrics:
            continue

        sliced_steps, win_start_ns, win_end_ns = _slice_measured_steps(client_results, summaries, steps)
        step_metrics = _compute_step_metrics(sliced_steps)
        step_per_run_rows.append(
            {
                "run_id": meta.run_id,
                "workload": exp_workload,
                "arrival_pattern": exp_pattern,
                "arrival_rate_rps": exp_rps,
                "policy": exp_policy,
                "quota_k": exp_quota,
                "policy_label": policy_label,
                "repeat_id": exp_repeat,
                "win_start_ns": win_start_ns,
                "win_end_ns": win_end_ns,
                **step_metrics,
            }
        )

        rep_key = (exp_workload, exp_rps, policy_label)
        rank = (exp_repeat if exp_repeat is not None else 999999, meta.run_id)
        if rep_key not in rep_timeseries or rank < rep_timeseries[rep_key][0]:
            ts_rows = _downsample_steps(
                workload=exp_workload,
                arrival_rate_rps=exp_rps,
                policy_label=policy_label,
                repeat_id=exp_repeat,
                sliced_steps=sliced_steps,
                win_start_ns=win_start_ns,
                bucket_s=bucket_s,
            )
            rep_timeseries[rep_key] = (rank, ts_rows)

    step_per_run_rows.sort(
        key=lambda r: (
            str(r["workload"]),
            float(r["arrival_rate_rps"] or 0.0),
            _policy_sort_key(str(r["policy_label"])),
            int(r["repeat_id"] or 0),
            str(r["run_id"]),
        )
    )

    step_summary_rows = _aggregate_rows(
        step_per_run_rows,
        group_keys=("workload", "arrival_pattern", "arrival_rate_rps", "policy", "quota_k", "policy_label"),
        metric_names=STEP_METRIC_NAMES,
    )
    goodput_summary_rows = _aggregate_rows(
        goodput_per_run_rows,
        group_keys=(
            "workload",
            "arrival_pattern",
            "arrival_rate_rps",
            "policy",
            "quota_k",
            "policy_label",
            "instrumented",
        ),
        metric_names=GOODPUT_METRIC_NAMES,
        extra_fields={"ttft_slo_ms": ttft_slo_ms, "gap_slo_ms": gap_slo_ms},
    )

    timeseries_by_slice: dict[tuple[str, float | None], list[dict[str, Any]]] = {}
    for (wk, rps_val, policy_label), (_, ts_rows) in sorted(
        rep_timeseries.items(),
        key=lambda item: (item[0][0], float(item[0][1] or 0.0), _policy_sort_key(item[0][2])),
    ):
        timeseries_by_slice.setdefault((wk, rps_val), []).extend(ts_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "step_diagnostics_per_run.csv", STEP_PER_RUN_COLUMNS, step_per_run_rows)
    _write_csv(output_dir / "step_diagnostics_summary.csv", STEP_SUMMARY_COLUMNS, step_summary_rows)
    _write_csv(output_dir / "goodput_summary.csv", GOODPUT_SUMMARY_COLUMNS, goodput_summary_rows)

    timeseries_files: list[str] = []
    for (wk, rps_val), slice_rows in sorted(
        timeseries_by_slice.items(),
        key=lambda item: (item[0][0], float(item[0][1] or 0.0)),
    ):
        slice_rows.sort(key=lambda r: (_policy_sort_key(str(r["policy_label"])), int(r["bucket_idx"])))
        fname = f"step_timeseries_{wk}_rps{_format_rps_slug(rps_val)}.csv"
        _write_csv(output_dir / fname, TIMESERIES_COLUMNS, slice_rows)
        timeseries_files.append(fname)

    generated_plots: list[str] = []
    if plots_dir is not None:
        generated_plots = _generate_diagnostic_plots(
            plots_dir=plots_dir,
            step_summary_rows=step_summary_rows,
            goodput_summary_rows=goodput_summary_rows,
            timeseries_by_slice=timeseries_by_slice,
            explicit_rps=rps,
            ttft_slo_ms=ttft_slo_ms,
            gap_slo_ms=gap_slo_ms,
        )

    return {
        "step_per_run": step_per_run_rows,
        "step_summary": step_summary_rows,
        "goodput_per_run": goodput_per_run_rows,
        "goodput_summary": goodput_summary_rows,
        "timeseries_files": timeseries_files,
        "generated_plots": generated_plots,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze server-side scheduler_step diagnostics and joint SLO Goodput."
    )
    parser.add_argument("--runs-dir", type=Path, required=True, help="Directory containing run subdirectories.")
    parser.add_argument(
        "--override-runs-dir",
        dest="override_runs_dirs",
        action="append",
        type=Path,
        default=None,
        help="Optional directory whose matching run_id subdirectories override those in --runs-dir (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for CSV files.")
    parser.add_argument("--workload", type=str, default=None, help="Optional workload filter (e.g. mixed, short).")
    parser.add_argument("--rps", type=float, default=None, help="Optional arrival rate filter (req/s).")
    parser.add_argument("--bucket-s", type=float, default=1.0, help="Downsampled bucket width in seconds.")
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0, help="TTFT SLO threshold in ms.")
    parser.add_argument("--gap-slo-ms", type=float, default=50.0, help="Max token gap SLO threshold in ms.")
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory to write 300-DPI diagnostic figures (requires matplotlib).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = analyze_steps(
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
        override_runs_dirs=args.override_runs_dirs,
        workload=args.workload,
        rps=args.rps,
        bucket_s=args.bucket_s,
        ttft_slo_ms=args.ttft_slo_ms,
        gap_slo_ms=args.gap_slo_ms,
        plots_dir=args.plots_dir,
    )
    print(
        f"Analyzed {len(result['step_per_run'])} instrumented runs and "
        f"{len(result['goodput_per_run'])} goodput runs -> {args.output_dir}"
    )
    if result["timeseries_files"]:
        print("Time-series CSVs:", ", ".join(result["timeseries_files"]))
    if result["generated_plots"]:
        print(f"Generated plots ({len(result['generated_plots'])}):", ", ".join(result["generated_plots"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
