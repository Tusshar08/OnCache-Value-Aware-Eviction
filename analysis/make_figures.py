"""Build every figure and the data behind it.

Reads the CSVs in results/ and writes:
    figures/fig*.png         figures (matplotlib)
    figures/figure_data.json the same numbers

    python analysis/make_figures.py
"""

import csv
import json
import os
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY_DARK, GRAY_MID, GRAY_LIGHT = "#52514e", "#9a9994", "#d3d2cc"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

WORKLOADS = ["W1", "W2", "W3", "W4", "W5"]
WL_NAMES = {"W1": "W1 steady", "W2": "W2 storm", "W3": "W3 pool turnover",
            "W4": "W4 large cluster", "W5": "W5 sparse UDP"}
TUNED = "V1-b2-a0.25-adm"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

def read(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))

def summary_index(name):
    return {(r["workload"], int(r["cpus"]), float(r["map_scale"]), r["policy"]): r
            for r in read(name)}

def pct(row, key="saving_mean"):
    return round(float(row[key]) * 100, 2)

def legend_below(ax, ncol):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=ncol,
              fontsize=8.5)

def _fmt(fmt, v):
    text = fmt.format(v)
    return text.replace("+0.0", "0.0").replace("-0.0", "0.0")

def grouped_bars(ax, groups, series, colors, labels, value_fmt="{:+.1f}",
                 label_values=True):
    """label_values: True for every series, or a set of series indexes."""
    n = len(series)
    width = 0.8 / n
    for i, (vals, color, label) in enumerate(zip(series, colors, labels)):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, vals, width * 0.92, color=color, label=label,
                      edgecolor="white", linewidth=1)
        if label_values is True or (label_values and i in label_values):
            for x, v in zip(xs, vals):
                ax.annotate(_fmt(value_fmt, v), (x, v), ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=7.5,
                            color=INK_2, xytext=(0, 2 if v >= 0 else -2),
                            textcoords="offset points")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.axhline(0, color=GRAY_MID, linewidth=0.8)

def fig_occupancy(data):
    rows = read("kernel_lru_effective_capacity.csv")
    occ = {(r["kernel"], int(r["cpus"])): float(r["occupancy"]) * 100 for r in rows}
    cpus = [1, 8, 48]
    s514 = [occ[("v5.14", c)] for c in cpus]
    s618 = [occ[("v6.18", c)] for c in cpus]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    grouped_bars(ax, [f"{c} CPU" + ("s" if c > 1 else "") for c in cpus],
                 [s514, s618], [ORANGE, BLUE],
                 ["Kernel 5.14 (paper)", "Kernel 6.18 (WSL)"], "{:.0f}%")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Average occupancy under churn (%)")
    ax.set_title("A 4096-entry LRU map holds far less than 4096 keys on many CPUs")
    legend_below(ax, 2)
    save(fig, "fig1_kernel_lru_occupancy.png")
    data["occupancy"] = {"cpus": cpus, "v5.14": s514, "v6.18": s618}

def fig_v0_failure(data):
    rows = {r["policy"]: r for r in read("elephants_mice_preview.csv")}
    picks = [("exact-LRU", "Exact LRU"), ("kernel-LRU v6.18 8cpu", "Kernel LRU"),
             ("LFU", "LFU"), ("value-aware tau=0.1s", "V0\n(proposal)"),
             ("idle-aware beta=1 k=32", "V1\nidle-aware"),
             ("Belady (offline optimal)", "Offline\noptimum")]
    labels = [p[1] for p in picks]
    overall = [float(rows[p[0]]["hit_rate"]) * 100 for p in picks]
    longf = [float(rows[p[0]]["elephant_hit_rate"]) * 100 for p in picks]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    grouped_bars(ax, labels, [overall, longf], [BLUE, ORANGE],
                 ["All packets", "Long-flow packets"], "{:.0f}")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Cache hit rate (%)")
    ax.set_title("The proposal's V = λ·ω protects long flows but collapses overall")
    legend_below(ax, 2)
    save(fig, "fig2_v0_failure_preview.png")
    data["v0_failure"] = {"labels": [l.replace("\n", " ") for l in labels],
                          "overall": overall, "long_flows": longf}

def fig_main(data):
    idx = summary_index("main_summary.csv")
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, cpus in zip(axes, (8, 48)):
        series = {p: [pct(idx[(w, cpus, 1.0, p)]) for w in WORKLOADS]
                  for p in ("unlimited", "exact-lru", TUNED, TUNED + "+fin")}
        grouped_bars(ax, WORKLOADS,
                     [series["exact-lru"], series[TUNED], series[TUNED + "+fin"]],
                     [GRAY_MID, BLUE, AQUA],
                     ["Exact LRU", "V1 tuned", "V1 tuned + FIN delete"],
                     label_values={0, 1})
        ax.scatter(range(5), series["unlimited"], marker="_", s=420, color=INK,
                   linewidths=1.6, label="Unlimited maps (ceiling)", zorder=3)
        ax.set_title(f"{cpus} CPUs")
        out[cpus] = series
    axes[0].set_ylabel("Per-packet cost saved vs kernel LRU (pp)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.03, -0.1), ncol=4,
                   fontsize=8.5)
    fig.suptitle("Value-aware eviction recovers most of what eviction costs "
                 "(5 seeds, code's map sizes)", fontweight="bold", color=INK, y=1.02)
    save(fig, "fig3_main_results.png")
    data["main"] = {"workloads": WORKLOADS, "by_cpus": out}

def fig_per_class(data):
    rows = [r for r in read("main_runs.csv")
            if r["workload"] == "W1" and r["cpus"] == "8"]
    classes = ["elephant", "web", "mice", "pooled"]
    names = {"elephant": "Bulk", "web": "Web", "mice": "Short", "pooled": "Pooled"}
    policies = [("kernel-v6.18", "Kernel LRU", GRAY_MID), (TUNED, "V1 tuned", BLUE),
                ("unlimited", "Unlimited maps", GRAY_DARK)]
    series = []
    for p, _, _ in policies:
        vals = []
        for c in classes:
            v = [float(r[f"fast_{c}"]) for r in rows if r["policy"] == p]
            vals.append(round(statistics.fmean(v) * 100, 1))
        series.append(vals)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    grouped_bars(ax, [names[c] for c in classes], series,
                 [p[2] for p in policies], [p[1] for p in policies], "{:.0f}%")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Packets on the fast path (%)")
    ax.set_title("The gain comes from long-lived sparse (pooled) connections")
    legend_below(ax, 3)
    save(fig, "fig4_fast_path_by_class.png")
    data["per_class"] = {"classes": [names[c] for c in classes],
                         "series": {p[1]: s for p, s in zip(policies, series)}}

def fig_map_size(data):
    idx = summary_index("sweep_summary.csv")
    scales = [0.25, 0.5, 1.0]
    policies = [("exact-lru", "Exact LRU", GRAY_MID, "o"),
                ("V1-b1-a0.25", "V1, β = 1", ORANGE, "s"),
                (TUNED, "V1 tuned (β = 2 + admission)", BLUE, "D"),
                ("V4-T10ms", "V4 (daemon, 10 ms)", AQUA, "^")]
    out = {}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for p, label, color, marker in policies:
        ys = [round(statistics.fmean(pct(idx[(w, 8, s, p)]) for w in WORKLOADS), 2)
              for s in scales]
        ax.plot(range(3), ys, color=color, linewidth=2, marker=marker,
                markersize=6, label=label)
        out[label] = ys
    ax.axhline(0, color=GRAY_MID, linewidth=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["¼× (1024 filter)", "½× (2048)", "1× (4096, code)"])
    ax.set_ylabel("Mean saving vs kernel LRU, W1–W5 (pp)")
    ax.set_title("The gain depends on how big the maps are (3 seeds, 8 CPUs)")
    legend_below(ax, 2)
    ax.set_xlim(-0.15, 2.15)
    save(fig, "fig5_map_size.png")
    data["map_size"] = {"scales": ["¼×", "½×", "1×"], "series": out}

def fig_sweep(data):
    idx = summary_index("sweep_summary.csv")
    settings = [("V1-b1-a0.25", "β=1"), ("V1-b2-a0.25", "β=2"),
                ("V1-b4-a0.25", "β=4"), ("V1-b8-a0.25", "β=8"),
                ("V1-adm", "β=1+adm"), ("V1-b4-a0.25-adm", "β=4+adm"),
                (TUNED, "β=2+adm")]
    scales = [0.25, 0.5, 1.0]
    table = {}
    for p, label in settings:
        table[label] = [round(statistics.fmean(pct(idx[(w, 8, s, p)])
                                               for w in WORKLOADS), 2)
                        for s in scales]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    labels = [s[1] for s in settings]
    colors = [GRAY_LIGHT, GRAY_MID, BLUE]
    grouped_bars(ax, labels, [[table[l][i] for l in labels] for i in range(3)],
                 colors, ["¼× maps", "½× maps", "1× maps"], "{:+.1f}")
    ax.set_ylabel("Mean saving vs kernel LRU (pp)")
    ax.set_title("β trades small-map safety for mid-size gain; admission fixes both")
    ax.set_ylim(top=3.6)
    legend_below(ax, 3)
    save(fig, "fig6_beta_sweep.png")
    data["sweep"] = {"settings": labels, "by_scale": table}

def fig_v4(data):
    idx = summary_index("main_summary.csv")
    policies = [(TUNED, "V1 tuned", BLUE), ("V4-T10ms", "V4, 10 ms", AQUA),
                ("V4-T100ms", "V4, 100 ms", ORANGE),
                ("V4-T10ms+fin", "V4, 10 ms + FIN", GRAY_DARK)]
    series = [[pct(idx[(w, 8, 1.0, p)]) for w in WORKLOADS] for p, _, _ in policies]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    grouped_bars(ax, WORKLOADS, series, [p[2] for p in policies],
                 [p[1] for p in policies])
    ax.set_ylabel("Per-packet cost saved vs kernel LRU (pp)")
    ax.set_title("V4 (deployable) keeps the gain if the daemon runs every ≤ 10 ms")
    legend_below(ax, 4)
    save(fig, "fig7_v4_deployable.png")
    data["v4"] = {"workloads": WORKLOADS,
                  "series": {p[1]: s for p, s in zip(policies, series)}}

def fig_bookkeeping(data):
    path = os.path.join(RESULTS, "bookkeeping_cost.csv")
    if not os.path.exists(path):
        print("bookkeeping_cost.csv missing: skipping fig8", file=sys.stderr)
        return
    rows = {r["program"]: r for r in read("bookkeeping_cost.csv")}
    progs = [("lru-lookup", "LRU lookup\n(ONCache today)", GRAY_MID),
             ("hash-lookup", "HASH lookup", GRAY_DARK),
             ("hash-bookkeeping", "HASH lookup +\nbookkeeping (V4)", AQUA),
             ("lru-bookkeeping", "LRU lookup +\nbookkeeping (V1)", BLUE)]
    vals = [float(rows[p]["median_ns_per_run"]) for p, _, _ in progs]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    bars = ax.bar(range(4), vals, 0.6, color=[p[2] for p in progs],
                  edgecolor="white")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.0f} ns", (i, v), ha="center", va="bottom", fontsize=8.5,
                    color=INK_2, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(4))
    ax.set_xticklabels([p[1] for p in progs], fontsize=8.5)
    ax.set_ylabel("Median time per program run (ns)")
    ax.set_title("Measured on Linux 6.18: one lookup, with and without bookkeeping")
    save(fig, "fig8_bookkeeping_cost.png")
    data["bookkeeping"] = {"labels": [p[1].replace("\n", " ") for p in progs],
                           "ns": vals,
                           "per_packet_v4_minus_today":
                               float(rows["v4_minus_lru_lookup_per_packet"]
                                     ["median_ns_per_run"])}

def save(fig, name):
    fig.savefig(os.path.join(FIGURES, name))
    plt.close(fig)
    print("wrote figures/" + name)

def main():
    os.makedirs(FIGURES, exist_ok=True)
    data = {}
    for fn in (fig_occupancy, fig_v0_failure, fig_main, fig_per_class,
               fig_map_size, fig_sweep, fig_v4, fig_bookkeeping):
        fn(data)
    with open(os.path.join(FIGURES, "figure_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print("wrote figures/figure_data.json")

if __name__ == "__main__":
    main()
