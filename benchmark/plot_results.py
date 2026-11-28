"""Offline 300-DPI visualization generator consuming analyze.py CSV outputs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

CANONICAL_POLICIES: tuple[str, ...] = (
    "prefill_first",
    "quota_k1",
    "quota_k2",
    "quota_k4",
    "decode_first",
)

POLICY_STYLES: dict[str, dict[str, str]] = {
    "prefill_first": {"color": "#1f77b4", "marker": "o", "label": "prefill_first"},
    "quota_k1": {"color": "#ff7f0e", "marker": "s", "label": "quota (K=1)"},
    "quota_k2": {"color": "#2ca02c", "marker": "^", "label": "quota (K=2)"},
    "quota_k4": {"color": "#d62728", "marker": "D", "label": "quota (K=4)"},
    "decode_first": {"color": "#9467bd", "marker": "v", "label": "decode_first"},
}

FALLBACK_COLORS: tuple[str, ...] = ("#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
FALLBACK_MARKERS: tuple[str, ...] = ("P", "X", "*", "<", ">")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opt_float(row: dict[str, str], key: str) -> float | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    return float(raw)


def _is_true(raw: str | None) -> bool:
    return (raw or "").strip().lower() == "true"


def _policy_order_key(label: str) -> tuple[int, str]:
    try:
        idx = CANONICAL_POLICIES.index(label)
    except ValueError:
        idx = len(CANONICAL_POLICIES)
    return idx, label


def _get_style(label: str, extra_index: dict[str, int]) -> dict[str, str]:
    if label in POLICY_STYLES:
        return POLICY_STYLES[label]
    if label not in extra_index:
        extra_index[label] = len(extra_index)
    idx = extra_index[label]
    return {
        "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
        "marker": FALLBACK_MARKERS[idx % len(FALLBACK_MARKERS)],
        "label": label,
    }


def _needs_log_scale(values: list[float]) -> bool:
    """Return True when positive values span an extreme outlier range."""
    pos = [v for v in values if v > 0.0 and math.isfinite(v)]
    if len(pos) < 2:
        return False
    med = statistics.median(pos)
    return (max(pos) / med >= 20.0) or (max(pos) / min(pos) >= 50.0)


def _format_plain_number(val: float, _pos: Any = None) -> str:
    if val <= 0.0 or not math.isfinite(val):
        return ""
    if val >= 1.0 and abs(val - round(val)) < 1e-6:
        return f"{val:,.0f}"
    return f"{val:g}"


def _apply_log_axis(ax: Any, axis: str = "y") -> None:
    formatter = FuncFormatter(_format_plain_number)
    if axis == "x":
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_minor_formatter(NullFormatter())


def _clip_yerr_for_log(ys: list[float], errs: list[float], min_pos: float) -> list[list[float]]:
    """Clip lower error bars so lower bounds stay strictly positive on a log axis."""
    lows: list[float] = []
    highs: list[float] = []
    for y_val, err_val in zip(ys, errs):
        safe_floor = max(min_pos * 0.5, y_val * 0.1)
        lows.append(max(0.0, min(err_val, y_val - safe_floor)))
        highs.append(max(0.0, err_val))
    return [lows, highs]


def _find_non_starving_policies(rows: list[dict[str, str]]) -> tuple[bool, set[str]]:
    """Identify workloads with extreme starvation policies and at least 2 non-starving policies."""
    _, top_rows = _highest_rps_rows(rows)
    if len(top_rows) < 3:
        return False, set()

    ttft_vals = [v for r in top_rows if (v := _opt_float(r, "ttft_p95_ms_mean")) is not None and v > 0.0]
    median_ttft = statistics.median(ttft_vals) if ttft_vals else None

    starving: set[str] = set()
    non_starving: set[str] = set()
    for row in top_rows:
        label = row["policy_label"]
        fail_rate = _opt_float(row, "failure_rate_mean") or 0.0
        ttft_val = _opt_float(row, "ttft_p95_ms_mean")
        is_starving = (fail_rate > 0.0) or (
            ttft_val is not None and median_ttft is not None and ttft_val > 10.0 * median_ttft
        )
        if is_starving:
            starving.add(label)
        else:
            non_starving.add(label)

    if not starving or len(non_starving) < 2:
        return False, set()
    return True, non_starving


def _annotate_tradeoff_points(
    ax: Any,
    points: list[tuple[float, float, float]],
    *,
    log_x: bool = False,
) -> None:
    """Place RPS labels deterministically while avoiding overlapping clusters."""
    if not points:
        return
    mapped_x = [math.log10(x) if log_x and x > 0.0 else x for x, _, _ in points]
    x_min, x_max = min(mapped_x), max(mapped_x)
    x_span = max(x_max - x_min, 1e-9)
    ys = [y for _, y, _ in points]
    y_min, y_max = min(ys), max(ys)
    y_span = max(y_max - y_min, 1e-9)

    candidates: tuple[tuple[int, int], ...] = (
        (5, 5),
        (5, -11),
        (-34, 5),
        (-34, -11),
        (8, 13),
        (-38, 13),
    )
    placed_anchors: list[tuple[float, float]] = []
    annotated_clusters: list[tuple[float, float, float]] = []

    for (x_val, y_val, rps_val), mx in zip(points, mapped_x):
        if log_x and x_val <= 0.0:
            continue
        nx = 0.5 if x_max == x_min else (mx - x_min) / x_span
        ny = 0.5 if y_max == y_min else (y_val - y_min) / y_span

        if any(
            abs(prev_rps - rps_val) <= 1e-9 and math.hypot(nx - pnx, ny - pny) < 0.035
            for prev_rps, pnx, pny in annotated_clusters
        ):
            continue

        chosen_offset = candidates[0]
        chosen_anchor: tuple[float, float] | None = None
        best_score = -1.0
        for dx_pt, dy_pt in candidates:
            est_nx = nx + (dx_pt + 14.0) / 360.0
            est_ny = ny + dy_pt / 260.0
            collides = any(
                abs(est_nx - px) < 0.095 and abs(est_ny - py) < 0.06
                for px, py in placed_anchors
            )
            in_bounds = -0.02 <= est_nx <= 1.02 and -0.02 <= est_ny <= 1.02
            if not collides and in_bounds:
                chosen_offset = (dx_pt, dy_pt)
                chosen_anchor = (est_nx, est_ny)
                break
            min_dist = (
                min(math.hypot(est_nx - px, est_ny - py) for px, py in placed_anchors)
                if placed_anchors
                else 1.0
            )
            score = min_dist - (0.25 if not in_bounds else 0.0)
            if score > best_score:
                best_score = score
                chosen_offset = (dx_pt, dy_pt)
                chosen_anchor = (est_nx, est_ny)

        if chosen_anchor is not None:
            placed_anchors.append(chosen_anchor)
        annotated_clusters.append((rps_val, nx, ny))
        ax.annotate(
            f"{rps_val:g} rps",
            (x_val, y_val),
            textcoords="offset points",
            xytext=chosen_offset,
            fontsize=7.5,
        )


def _render_latency_vs_rps(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
    *,
    filename: str,
    zoomed: bool = False,
) -> tuple[str | None, str | None]:
    valid_rows = [r for r in rows if _opt_float(r, "arrival_rate_rps") is not None]
    if not valid_rows:
        return None, filename

    has_ttft = any(_opt_float(r, "ttft_p95_ms_mean") is not None for r in valid_rows)
    has_gap = any(_opt_float(r, "server_p95_max_token_gap_ms_mean") is not None for r in valid_rows)
    if not has_ttft and not has_gap:
        return None, filename

    ttft_all = [v for r in valid_rows if (v := _opt_float(r, "ttft_p95_ms_mean")) is not None]
    use_ttft_log = (not zoomed) and _needs_log_scale(ttft_all)
    min_ttft_pos = min((v for v in ttft_all if v > 0.0), default=1.0)

    by_policy: dict[str, list[dict[str, str]]] = {}
    for row in valid_rows:
        by_policy.setdefault(row["policy_label"], []).append(row)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    for label in sorted(by_policy.keys(), key=_policy_order_key):
        style = _get_style(label, extra_index)
        pts = sorted(by_policy[label], key=lambda r: _opt_float(r, "arrival_rate_rps") or 0.0)

        xs_ttft, ys_ttft, es_ttft = [], [], []
        xs_gap, ys_gap, es_gap = [], [], []
        for r in pts:
            rps = _opt_float(r, "arrival_rate_rps")
            if rps is None:
                continue
            ttft_m = _opt_float(r, "ttft_p95_ms_mean")
            if ttft_m is not None and (not use_ttft_log or ttft_m > 0.0):
                xs_ttft.append(rps)
                ys_ttft.append(ttft_m)
                es_ttft.append(_opt_float(r, "ttft_p95_ms_std") or 0.0)
            gap_m = _opt_float(r, "server_p95_max_token_gap_ms_mean")
            if gap_m is not None:
                xs_gap.append(rps)
                ys_gap.append(gap_m)
                es_gap.append(_opt_float(r, "server_p95_max_token_gap_ms_std") or 0.0)

        if xs_ttft:
            yerr_ttft: Any = (
                _clip_yerr_for_log(ys_ttft, es_ttft, min_ttft_pos) if use_ttft_log else es_ttft
            )
            ax_left.errorbar(
                xs_ttft,
                ys_ttft,
                yerr=yerr_ttft,
                color=style["color"],
                marker=style["marker"],
                label=style["label"],
                capsize=3,
                linewidth=1.8,
                markersize=6,
            )
        if xs_gap:
            ax_right.errorbar(
                xs_gap,
                ys_gap,
                yerr=es_gap,
                color=style["color"],
                marker=style["marker"],
                label=style["label"],
                capsize=3,
                linewidth=1.8,
                markersize=6,
            )

    if use_ttft_log:
        _apply_log_axis(ax_left, "y")

    if zoomed:
        fig.suptitle(f"{workload}: Latency vs Arrival Rate (Non-Starving Policies, Linear Scale)", fontsize=12)
        ax_left.set_title("TTFT P95 vs Arrival Rate")
        ax_right.set_title("Server P95 Max Token Gap vs Arrival Rate")
    else:
        ax_left.set_title(f"{workload}: TTFT P95 vs Arrival Rate")
        ax_right.set_title(f"{workload}: Server P95 Max Token Gap vs Arrival Rate")

    ax_left.set_xlabel("Arrival Rate (req/s)")
    ax_left.set_ylabel("TTFT P95 (ms, log scale)" if use_ttft_log else "TTFT P95 (ms)")
    ax_left.grid(True, linestyle="--", alpha=0.4)
    if has_ttft:
        ax_left.legend(frameon=True, fontsize=9)
    else:
        ax_left.text(0.5, 0.5, "No TTFT data", ha="center", va="center", transform=ax_left.transAxes)

    ax_right.set_xlabel("Arrival Rate (req/s)")
    ax_right.set_ylabel("Server P95 Max Token Gap (ms)")
    ax_right.grid(True, linestyle="--", alpha=0.4)
    if has_gap:
        ax_right.legend(frameon=True, fontsize=9)
    else:
        ax_right.text(0.5, 0.5, "No server gap data", ha="center", va="center", transform=ax_right.transAxes)

    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)
    return filename, None


def _plot_latency_vs_rps(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    return _render_latency_vs_rps(
        workload,
        rows,
        output_dir,
        extra_index,
        filename=f"latency_vs_rps_{workload}.png",
        zoomed=False,
    )


def _plot_latency_vs_rps_zoomed(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    filename = f"latency_vs_rps_zoomed_{workload}.png"
    should_zoom, non_starving = _find_non_starving_policies(rows)
    if not should_zoom:
        return None, filename
    filtered = [r for r in rows if r["policy_label"] in non_starving]
    return _render_latency_vs_rps(
        workload,
        filtered,
        output_dir,
        extra_index,
        filename=filename,
        zoomed=True,
    )


def _plot_tradeoff(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    filename = f"tradeoff_{workload}.png"
    has_left = any(
        _opt_float(r, "output_throughput_tok_s_mean") is not None
        and _opt_float(r, "server_p95_max_token_gap_ms_mean") is not None
        for r in rows
    )
    has_right = any(
        _opt_float(r, "output_throughput_tok_s_mean") is not None
        and _opt_float(r, "ttft_p95_ms_mean") is not None
        for r in rows
    )
    if not has_left and not has_right:
        return None, filename

    ttft_vals = [v for r in rows if (v := _opt_float(r, "ttft_p95_ms_mean")) is not None]
    use_ttft_log = _needs_log_scale(ttft_vals)

    by_policy: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_policy.setdefault(row["policy_label"], []).append(row)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    left_annotations: list[tuple[float, float, float]] = []
    right_annotations: list[tuple[float, float, float]] = []

    for label in sorted(by_policy.keys(), key=_policy_order_key):
        style = _get_style(label, extra_index)
        pts = sorted(by_policy[label], key=lambda r: _opt_float(r, "arrival_rate_rps") or 0.0)

        lx, ly, lrps = [], [], []
        rx, ry, rrps = [], [], []
        for r in pts:
            tput = _opt_float(r, "output_throughput_tok_s_mean")
            rps = _opt_float(r, "arrival_rate_rps")
            if tput is None:
                continue
            gap = _opt_float(r, "server_p95_max_token_gap_ms_mean")
            if gap is not None:
                lx.append(gap)
                ly.append(tput)
                lrps.append(rps)
            ttft = _opt_float(r, "ttft_p95_ms_mean")
            if ttft is not None and (not use_ttft_log or ttft > 0.0):
                rx.append(ttft)
                ry.append(tput)
                rrps.append(rps)

        if lx:
            ax_left.plot(
                lx,
                ly,
                color=style["color"],
                marker=style["marker"],
                label=style["label"],
                linewidth=1.6,
                markersize=6,
            )
            for x_val, y_val, rps_val in zip(lx, ly, lrps):
                if rps_val is not None:
                    left_annotations.append((x_val, y_val, rps_val))

        if rx:
            ax_right.plot(
                rx,
                ry,
                color=style["color"],
                marker=style["marker"],
                label=style["label"],
                linewidth=1.6,
                markersize=6,
            )
            for x_val, y_val, rps_val in zip(rx, ry, rrps):
                if rps_val is not None:
                    right_annotations.append((x_val, y_val, rps_val))

    if use_ttft_log and has_right:
        _apply_log_axis(ax_right, "x")

    ax_left.margins(x=0.10, y=0.12)
    ax_right.margins(x=0.10, y=0.12)
    _annotate_tradeoff_points(ax_left, left_annotations, log_x=False)
    _annotate_tradeoff_points(ax_right, right_annotations, log_x=use_ttft_log)

    ax_left.set_title(f"{workload}: Throughput vs Server P95 Max Token Gap")
    ax_left.set_xlabel("Server P95 Max Token Gap (ms)")
    ax_left.set_ylabel("Output Throughput (tok/s)")
    ax_left.grid(True, linestyle="--", alpha=0.4)
    if has_left:
        ax_left.legend(frameon=True, fontsize=9)
    else:
        ax_left.text(0.5, 0.5, "No server gap data", ha="center", va="center", transform=ax_left.transAxes)

    ax_right.set_title(f"{workload}: Throughput vs TTFT P95")
    ax_right.set_xlabel("TTFT P95 (ms, log scale)" if use_ttft_log else "TTFT P95 (ms)")
    ax_right.set_ylabel("Output Throughput (tok/s)")
    ax_right.grid(True, linestyle="--", alpha=0.4)
    if has_right:
        ax_right.legend(frameon=True, fontsize=9)
    else:
        ax_right.text(0.5, 0.5, "No TTFT data", ha="center", va="center", transform=ax_right.transAxes)

    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)
    return filename, None


def _highest_rps_rows(rows: list[dict[str, str]]) -> tuple[float | None, list[dict[str, str]]]:
    rps_vals = [v for r in rows if (v := _opt_float(r, "arrival_rate_rps")) is not None]
    if not rps_vals:
        return None, sorted(rows, key=lambda r: _policy_order_key(r["policy_label"]))
    max_rps = max(rps_vals)
    selected = [
        r
        for r in rows
        if (v := _opt_float(r, "arrival_rate_rps")) is not None and abs(v - max_rps) <= 1e-12
    ]
    selected.sort(key=lambda r: _policy_order_key(r["policy_label"]))
    return max_rps, selected


def _render_high_load_comparison(
    workload: str,
    top_rows: list[dict[str, str]],
    max_rps: float | None,
    output_dir: Path,
    extra_index: dict[str, int],
    *,
    filename: str,
    zoomed: bool = False,
) -> tuple[str | None, str | None]:
    if not top_rows:
        return None, filename

    panels: tuple[tuple[str, str], ...] = (
        ("ttft_p95_ms", "TTFT P95 (ms)"),
        ("server_p95_max_token_gap_ms", "Server P95 Max Token Gap (ms)"),
        ("output_throughput_tok_s", "Output Throughput (tok/s)"),
        ("completion_latency_p95_ms", "Completion Latency P95 (ms)"),
    )
    if not any(_opt_float(r, f"{m}_mean") is not None for m, _ in panels for r in top_rows):
        return None, filename

    labels = [_get_style(r["policy_label"], extra_index)["label"] for r in top_rows]
    colors = [_get_style(r["policy_label"], extra_index)["color"] for r in top_rows]
    fail_rates = [_opt_float(r, "failure_rate_mean") or 0.0 for r in top_rows]
    x_pos = list(range(len(top_rows)))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), constrained_layout=True)
    rps_label = f"{max_rps:g} req/s" if max_rps is not None else "N/A"
    if zoomed:
        fig.suptitle(
            f"{workload} High-Load Comparison — Non-Starving Policies, Linear Scale (Arrival Rate = {rps_label})",
            fontsize=12,
        )
    else:
        fig.suptitle(f"{workload} High-Load Policy Comparison (Arrival Rate = {rps_label})", fontsize=12)

    for ax, (metric, base_title) in zip(axes.flat, panels):
        means = [_opt_float(r, f"{metric}_mean") for r in top_rows]
        stds = [_opt_float(r, f"{metric}_std") or 0.0 for r in top_rows]
        if all(m is None for m in means):
            ax.set_title(base_title)
            ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks(x_pos, labels, rotation=15, ha="right")
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
            continue

        use_log = (
            not zoomed
            and metric in ("ttft_p95_ms", "completion_latency_p95_ms")
            and _needs_log_scale([m for m in means if m is not None])
        )
        panel_title = (
            f"{base_title[:-5]} (ms, log scale)" if (use_log and base_title.endswith(" (ms)")) else base_title
        )

        pos_means = [m for m in means if m is not None and m > 0.0]
        min_pos = min(pos_means, default=1.0)
        if use_log:
            ymin = min_pos * 0.5
            plot_vals = [ymin if (m is None or m <= 0.0) else m for m in means]
            raw_errs = [0.0 if (m is None or m <= 0.0) else s for m, s in zip(means, stds)]
            clipped_low, clipped_high = _clip_yerr_for_log(plot_vals, raw_errs, min_pos)
            # Zero out bars whose data is missing so only N/A text appears.
            for idx, m in enumerate(means):
                if m is None or m <= 0.0:
                    clipped_low[idx] = 0.0
                    clipped_high[idx] = 0.0
            bars = ax.bar(
                x_pos,
                plot_vals,
                yerr=[clipped_low, clipped_high],
                color=colors,
                capsize=4,
                edgecolor="black",
                linewidth=0.6,
            )
            for idx, m in enumerate(means):
                if m is None or m <= 0.0:
                    bars[idx].set_alpha(0.0)
            _apply_log_axis(ax, "y")
            max_top = max(((v + h) for v, h in zip(plot_vals, clipped_high)), default=1.0)
            ymax = max_top * 2.2
            ax.set_ylim(bottom=ymin, top=ymax)
        else:
            plot_vals = [0.0 if m is None else m for m in means]
            plot_errs = [0.0 if m is None else s for m, s in zip(means, stds)]
            bars = ax.bar(x_pos, plot_vals, yerr=plot_errs, color=colors, capsize=4, edgecolor="black", linewidth=0.6)
            max_height = max((v + e for v, e in zip(plot_vals, plot_errs)), default=0.0)

        ax.set_title(panel_title)
        ax.set_xticks(x_pos, labels, rotation=15, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

        if use_log:
            for bar, mean_v, high_e, fail_v in zip(bars, means, clipped_high, fail_rates):
                cx = bar.get_x() + bar.get_width() / 2.0
                if mean_v is None or mean_v <= 0.0:
                    ax.text(cx, min_pos * 0.65, "N/A", ha="center", va="bottom", fontsize=8)
                elif fail_v > 0.0:
                    ax.text(
                        cx,
                        (mean_v + high_e) * 1.15,
                        f"{fail_v * 100:.1f}% fail",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#b00020",
                    )
        else:
            pad = max(max_height * 0.03, 0.5)
            has_annotation = False
            for bar, mean_v, err_v, fail_v in zip(bars, means, plot_errs, fail_rates):
                cx = bar.get_x() + bar.get_width() / 2.0
                if mean_v is None:
                    has_annotation = True
                    ax.text(cx, pad, "N/A", ha="center", va="bottom", fontsize=8)
                elif fail_v > 0.0:
                    has_annotation = True
                    ax.text(
                        cx,
                        mean_v + err_v + pad,
                        f"{fail_v * 100:.1f}% fail",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#b00020",
                    )
                elif zoomed:
                    has_annotation = True
                    num_label = f"{mean_v:.0f}" if mean_v >= 1000.0 else f"{mean_v:.1f}"
                    ax.text(
                        cx,
                        mean_v + err_v + pad * 0.85,
                        num_label,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="medium",
                    )
            if has_annotation:
                ax.set_ylim(top=max(max_height * 1.20, 1.0))

    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)
    return filename, None


def _plot_high_load_comparison(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    max_rps, top_rows = _highest_rps_rows(rows)
    return _render_high_load_comparison(
        workload,
        top_rows,
        max_rps,
        output_dir,
        extra_index,
        filename=f"high_load_comparison_{workload}.png",
        zoomed=False,
    )


def _plot_high_load_zoomed(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    filename = f"high_load_zoomed_{workload}.png"
    should_zoom, non_starving = _find_non_starving_policies(rows)
    if not should_zoom:
        return None, filename
    max_rps, top_rows = _highest_rps_rows(rows)
    filtered_top = [r for r in top_rows if r["policy_label"] in non_starving]
    return _render_high_load_comparison(
        workload,
        filtered_top,
        max_rps,
        output_dir,
        extra_index,
        filename=filename,
        zoomed=True,
    )


def _plot_overhead_comparison(
    overhead_rows: list[dict[str, str]],
    output_dir: Path,
) -> tuple[str | None, str | None]:
    filename = "overhead_comparison.png"
    if not overhead_rows:
        return None, filename

    metrics: tuple[tuple[str, str], ...] = (
        ("ttft_mean_ms_delta_pct", "TTFT Mean"),
        ("ttft_p95_ms_delta_pct", "TTFT P95"),
        ("output_throughput_tok_s_delta_pct", "Throughput"),
        ("completion_latency_p95_ms_delta_pct", "Completion P95"),
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.0), constrained_layout=True)
    num_groups = len(overhead_rows)
    num_metrics = len(metrics)
    width = 0.78 / max(1, num_metrics)
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")

    group_labels: list[str] = []
    for row in overhead_rows:
        rps = _opt_float(row, "arrival_rate_rps")
        rps_str = f"{rps:g}" if rps is not None else "N/A"
        group_labels.append(f"{row['workload']}\n{row['policy_label']} @ {rps_str} rps")

    all_vals = [
        _opt_float(row, col) or 0.0
        for row in overhead_rows
        for col, _ in metrics
    ]
    max_abs_delta = max((abs(v) for v in all_vals), default=0.0)
    bound = max(5.0, max_abs_delta * 1.45)

    for m_idx, (col, label) in enumerate(metrics):
        offsets = [g_idx + (m_idx - (num_metrics - 1) / 2.0) * width for g_idx in range(num_groups)]
        vals = [_opt_float(row, col) or 0.0 for row in overhead_rows]
        bars = ax.bar(
            offsets,
            vals,
            width=width,
            color=palette[m_idx % len(palette)],
            label=label,
            edgecolor="black",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            cx = bar.get_x() + bar.get_width() / 2.0
            rounded = round(val, 2)
            signed_text = "0.00%" if abs(rounded) < 1e-9 else f"{rounded:+.2f}%"
            pad = bound * 0.025
            if val >= 0.0:
                ax.text(cx, val + pad, signed_text, ha="center", va="bottom", fontsize=8)
            else:
                ax.text(cx, val - pad, signed_text, ha="center", va="top", fontsize=8)

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_ylim(-bound, bound)
    ax.set_title("Instrumentation Overhead: (Instrumented - Uninstrumented) / Uninstrumented (%)")
    ax.set_ylabel("Percentage Delta (%)")
    ax.set_xticks(list(range(num_groups)), group_labels)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)

    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)
    return filename, None


def _plot_scheduler_diagnostics(
    workload: str,
    rows: list[dict[str, str]],
    output_dir: Path,
    extra_index: dict[str, int],
) -> tuple[str | None, str | None]:
    filename = f"scheduler_diagnostics_{workload}.png"
    max_rps, top_rows = _highest_rps_rows(rows)
    if not top_rows:
        return None, filename

    has_ratio = any(_opt_float(r, "prefill_step_ratio_mean") is not None for r in top_rows)
    has_consec = any(_opt_float(r, "max_consec_prefill_mean") is not None for r in top_rows)
    if not has_ratio and not has_consec:
        return None, filename

    labels = [_get_style(r["policy_label"], extra_index)["label"] for r in top_rows]
    colors = [_get_style(r["policy_label"], extra_index)["color"] for r in top_rows]
    x_pos = list(range(len(top_rows)))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    rps_label = f"{max_rps:g} req/s" if max_rps is not None else "N/A"
    fig.suptitle(f"{workload} Scheduler Phase Diagnostics (Arrival Rate = {rps_label})", fontsize=12)

    ratio_vals = [_opt_float(r, "prefill_step_ratio_mean") or 0.0 for r in top_rows]
    ratio_errs = [_opt_float(r, "prefill_step_ratio_std") or 0.0 for r in top_rows]
    ax_left.bar(x_pos, ratio_vals, yerr=ratio_errs, color=colors, capsize=4, edgecolor="black", linewidth=0.6)
    ax_left.set_title("Prefill Step Ratio")
    ax_left.set_ylabel("Fraction of Scheduler Steps")
    ax_left.set_xticks(x_pos, labels, rotation=15, ha="right")
    ax_left.grid(True, axis="y", linestyle="--", alpha=0.4)

    consec_vals = [_opt_float(r, "max_consec_prefill_mean") or 0.0 for r in top_rows]
    consec_errs = [_opt_float(r, "max_consec_prefill_std") or 0.0 for r in top_rows]
    ax_right.bar(x_pos, consec_vals, yerr=consec_errs, color=colors, capsize=4, edgecolor="black", linewidth=0.6)
    ax_right.set_title("Max Consecutive Prefills")
    ax_right.set_ylabel("Steps")
    ax_right.set_xticks(x_pos, labels, rotation=15, ha="right")
    ax_right.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)
    return filename, None


def generate_plots(*, analysis_dir: Path, output_dir: Path) -> tuple[list[str], list[str]]:
    """Generate all applicable 300-DPI PNG figures from analyze.py CSV outputs."""
    agg_rows = _read_csv_rows(analysis_dir / "aggregated_metrics.csv")
    overhead_rows = _read_csv_rows(analysis_dir / "overhead_summary.csv")
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    skipped: list[str] = []
    extra_index: dict[str, int] = {}

    inst_by_workload: dict[str, list[dict[str, str]]] = {}
    for row in agg_rows:
        if _is_true(row.get("instrumented")):
            inst_by_workload.setdefault(row["workload"], []).append(row)

    for workload, w_rows in sorted(inst_by_workload.items()):
        for plot_fn in (
            _plot_latency_vs_rps,
            _plot_latency_vs_rps_zoomed,
            _plot_tradeoff,
            _plot_high_load_comparison,
            _plot_high_load_zoomed,
            _plot_scheduler_diagnostics,
        ):
            gen_name, skip_name = plot_fn(workload, w_rows, output_dir, extra_index)
            if gen_name is not None:
                generated.append(gen_name)
            if skip_name is not None:
                skipped.append(skip_name)

    gen_oh, skip_oh = _plot_overhead_comparison(overhead_rows, output_dir)
    if gen_oh is not None:
        generated.append(gen_oh)
    if skip_oh is not None:
        skipped.append(skip_oh)

    return generated, skipped


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for benchmark result plotting."""
    parser = argparse.ArgumentParser(description="Generate 300-DPI PNG figures from analyze.py outputs.")
    parser.add_argument("--analysis-dir", required=True, type=Path, help="Directory with aggregated CSVs.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination directory for PNG plots.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for benchmark plotting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generated, skipped = generate_plots(analysis_dir=args.analysis_dir, output_dir=args.output_dir)
    print(f"Generated plots ({len(generated)}): {', '.join(generated) if generated else 'none'}")
    if skipped:
        print(f"Skipped plots ({len(skipped)}): {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
