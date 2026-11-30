"""Build the Stage-4 comparison tables and plots from the repository root."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exp = Path("experiments")
out = exp / "stage4_5080_summary"
out.mkdir(exist_ok=True)
primary = ("prefill_first", "quota_k1", "quota_k2", "quota_k4")
labels = ("Prefill-first", "Quota K=1", "Quota K=2", "Quota K=4")
perf = (
    ("ttft_p95_ms", "P95 TTFT (ms)"),
    ("server_p95_max_token_gap_ms", "P95 max token gap (ms)"),
    ("output_throughput_tok_s", "Output throughput (token/s)"),
)

def read_rows(directory, name="aggregated_metrics.csv"):
    with (exp / directory / name).open() as handle:
        return list(csv.DictReader(handle))

def select(rows, policies, rates):
    return {
        (float(r["arrival_rate_rps"]), r["policy_label"]): r
        for r in rows
        if r["workload"] == "mixed" and r["instrumented"] == "true"
        and r["policy_label"] in policies and float(r["arrival_rate_rps"]) in rates
    }

def save_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

def figure(title):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5))
    fig.suptitle(title, y=.98)
    fig.subplots_adjust(top=.78, bottom=.19, left=.07, right=.985, wspace=.36)
    return fig, axes

def style(fig, axes, xticks, xlabel):
    for ax in axes:
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=.25)
    handles, legends = axes[0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="upper center", bbox_to_anchor=(.5,.91), ncol=4, frameon=False)

def chunk_comparison():
    chunks = (256, 512, 2048)
    chunk_dirs = ("chunk256_5080_analysis", "formal_5080_analysis", "chunk2048_5080_analysis")
    data = {
        chunk: select(read_rows(directory), primary, {20})
        for chunk,directory in zip(chunks,chunk_dirs,strict=True)
    }
    generated = []
    for chunk in chunks:
        assert len(data[chunk]) == 4
        for policy in primary:
            row = data[chunk][20,policy]
            assert row["num_repeats"] == "3"
            generated.append({
                "max_extend_tokens": chunk, "workload": "mixed", "arrival_rate_rps": 20,
                "policy": policy, "num_repeats": row["num_repeats"],
                **{f"{m}_{stat}": row[f"{m}_{stat}"] for m,_ in (*perf, ("failure_rate","")) for stat in ("mean","std")},
            })
    save_csv(out / "chunk_comparison.csv", generated)
    fig, axes = figure("Mixed at 20 req/s · Prefill budget × policy · Mean ± SD, 3 runs")
    for ax,(metric,label) in zip(axes,perf,strict=True):
        ax.set_ylabel(label)
        if metric == "output_throughput_tok_s":
            ax.set_ylim(2450, 2550)
        for i,(policy,title) in enumerate(zip(primary,labels,strict=True)):
            rows=[data[chunk][20,policy] for chunk in chunks]
            ax.errorbar(range(3),[float(r[f"{metric}_mean"]) for r in rows],
                        yerr=[float(r[f"{metric}_std"]) for r in rows],
                        marker="o",capsize=3,color=f"C{i}",label=title)
    style(fig, axes, range(3), "Prefill token budget")
    for ax in axes:
        ax.set_xticks(range(3), [str(c) for c in chunks])
    fig.savefig(out / "chunk_comparison.png", dpi=300)
    plt.close(fig)

def saturation_comparison():
    datasets = (
        ("formal","formal_5080_analysis","formal_5080_steps",{20}),
        ("probe","saturation_probe_5080_analysis","saturation_probe_5080_steps",{25,30,35,40}),
        ("confirmation","saturation_confirmation_5080_analysis","saturation_confirmation_5080_steps",{25,30}),
    )
    portfolio = []
    metrics = ("output_throughput_tok_s","ttft_p95_ms","server_p95_max_token_gap_ms","failure_rate")
    good_metrics = ("slo_attainment_rate","goodput_req_s","goodput_tok_s")
    for source, analysis, steps, rates in datasets:
        table = select(read_rows(analysis), primary[:2], rates)
        goodput = select(read_rows(steps, "goodput_summary.csv"), primary[:2], rates)
        assert len(table) == 2 * len(rates) and table.keys() == goodput.keys()
        for (rate,policy),row in sorted(table.items()):
            good = goodput[rate,policy]
            assert row["num_repeats"] == good["num_repeats"]
            portfolio.append({
                "source": source, "arrival_rate_rps": rate, "policy": policy,
                "num_repeats": int(row["num_repeats"]),
                **{f"{m}_{stat}": row[f"{m}_{stat}"] for m in metrics for stat in ("mean","std")},
                **{f"{m}_{stat}": good[f"{m}_{stat}"] for m in good_metrics for stat in ("mean","std")},
            })
    save_csv(out / "saturation_comparison.csv", portfolio)
    fig, axes = figure("Mixed saturation · Filled markers show 3 runs · Open markers show 1 run")
    keys = (("output_throughput_tok_s","Output throughput (token/s)"),
            ("ttft_p95_ms","P95 TTFT (ms, log scale)"),("goodput_req_s","Joint SLO goodput (req/s)"))
    for ax,(metric,title) in zip(axes,keys,strict=True):
        ax.set_ylabel(title)
        if metric == "ttft_p95_ms":
            ax.set_yscale("log")
            ax.axhline(200,color=".45",linewidth=1,linestyle=":",zorder=0)
        for i,(policy,label) in enumerate(zip(primary[:2],labels[:2],strict=True)):
            points = sorted(
                (r for r in portfolio if r["policy"] == policy and (r["source"] != "probe" or r["arrival_rate_rps"] in {35,40})),
                key=lambda r:r["arrival_rate_rps"],
            )
            ax.plot([r["arrival_rate_rps"] for r in points],[float(r[f"{metric}_mean"]) for r in points],
                    color=f"C{i}",label=label)
            for row in points:
                n = row["num_repeats"]
                x = row["arrival_rate_rps"]
                y = float(row[f"{metric}_mean"])
                err = float(row[f"{metric}_std"]) if n>1 else 0
                ax.errorbar(x,y,yerr=err,fmt="o",color=f"C{i}",markerfacecolor=f"C{i}" if n>1 else "white",capsize=3)
    style(fig,axes,[20,25,30,35,40],"Arrival rate (req/s)")
    fig.savefig(out / "saturation_comparison.png",dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    chunk_comparison()
    saturation_comparison()
