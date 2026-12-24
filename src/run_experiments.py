import argparse
import csv
import math
import os
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from datapath import CODE_MAP_SIZES, ONCacheHost, ValueHints
from kernel_lru import KernelLRUHash
from policies import (
    LFU,
    DaemonEvictedHash,
    ExactLRU,
    IdleAwareValueCache,
    ValueAwareCache,
)
from workload import SCENARIOS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

BASELINE = "kernel-v6.18"
REFERENCES = ["unlimited", BASELINE, "exact-lru"]

MIN_GAP = 0.005

POLICIES = {
    "unlimited": (lambda size, n: ExactLRU(10 ** 9), {}),
    "kernel-v5.14": (lambda size, n: KernelLRUHash(size, n, "v5.14"), {}),
    "kernel-v6.18": (lambda size, n: KernelLRUHash(size, n, "v6.18"), {}),
    "exact-lru": (lambda size, n: ExactLRU(size), {}),
    "lfu": (lambda size, n: LFU(size), {}),
    "V0-decay": (lambda size, n: ValueAwareCache(size, tau=0.1), {}),
    "V1-idle": (lambda size, n: IdleAwareValueCache(size, beta=1.0),
                {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "V2-idle+omega": (lambda size, n: IdleAwareValueCache(size, beta=1.0),
                      {"hints": ValueHints(use_omega=True, use_rho=False)}),
    "V3-idle+omega+rho": (lambda size, n: IdleAwareValueCache(size, beta=1.0),
                          {"hints": ValueHints(use_omega=True, use_rho=True)}),
    "V1-k64": (lambda size, n: IdleAwareValueCache(size, beta=1.0, sample=64),
               {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "V1-k128": (lambda size, n: IdleAwareValueCache(size, beta=1.0, sample=128),
                {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "V1-k256": (lambda size, n: IdleAwareValueCache(size, beta=1.0, sample=256),
                {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "V1-adm": (lambda size, n: IdleAwareValueCache(size, beta=1.0, admission=True),
               {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "V1-adm-k128": (lambda size, n: IdleAwareValueCache(size, beta=1.0, sample=128,
                                                        admission=True),
                    {"hints": ValueHints(use_omega=False, use_rho=False)}),
    "F-kernel-v6.18+fin": (lambda size, n: KernelLRUHash(size, n, "v6.18"),
                           {"delete_on_fin": True}),
    "F-V3+fin": (lambda size, n: IdleAwareValueCache(size, beta=1.0),
                 {"delete_on_fin": True}),
}

def _v1_variant(beta, alpha, sample=32, admission=False, fin=False):
    kwargs = {"hints": ValueHints(use_omega=False, use_rho=False)}
    if fin:
        kwargs["delete_on_fin"] = True
    return (lambda size, n: IdleAwareValueCache(size, beta=beta, alpha=alpha,
                                                sample=sample, admission=admission),
            kwargs)

for _beta in (1, 2, 4, 8):
    for _alpha in (0.25, 0.1):
        POLICIES[f"V1-b{_beta}-a{_alpha}"] = _v1_variant(_beta, _alpha)
POLICIES["V1-b4-a0.25-k256"] = _v1_variant(4, 0.25, sample=256)
for _beta in (2, 4):
    POLICIES[f"V1-b{_beta}-a0.25-adm"] = _v1_variant(_beta, 0.25, admission=True)
    POLICIES[f"V1-b{_beta}-a0.25-adm+fin"] = _v1_variant(_beta, 0.25, admission=True,
                                                         fin=True)

def _v4_variant(period, high=0.95, low=0.85, fin=False):
    kwargs = {"hints": ValueHints(use_omega=False, use_rho=False)}
    if fin:
        kwargs["delete_on_fin"] = True
    return (lambda size, n: DaemonEvictedHash(size, period=period, high=high,
                                              low=low),
            kwargs)

for _ms in (1, 10, 100):
    POLICIES[f"V4-T{_ms}ms"] = _v4_variant(_ms / 1000)
POLICIES["V4-T10ms-wm99-97"] = _v4_variant(0.01, high=0.99, low=0.97)
POLICIES["V4-T10ms+fin"] = _v4_variant(0.01, fin=True)

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086,
         30: 2.042}

def t975(df):
    if df in _T975:
        return _T975[df]
    for k in sorted(_T975):
        if k >= df:
            return _T975[k]
    return 1.96

def mean_ci(values):
    """Mean and 95% CI half-width (0 for a single value)."""
    m = statistics.fmean(values)
    if len(values) < 2:
        return m, 0.0
    return m, t975(len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))

def depends_on_cpus(policy):
    return "kernel" in policy

def _row_key(row):
    return (row["workload"], int(row["cpus"]), float(row["map_scale"]),
            row["policy"], int(row["seed"]))

def _load_rows(path):
    """Rows of an earlier <out>_runs.csv, with numbers parsed back."""
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                if v == "":
                    continue
                try:
                    row[k] = int(v)
                except ValueError:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            rows.append(row)
    return rows

def run_one(job):
    wname, policy, n_cpus, seed, scale, map_scale, duration = job
    wl = SCENARIOS[wname](seed=seed, scale=scale)
    wl.duration = duration
    make, kwargs = POLICIES[policy]
    sizes = None
    if map_scale != 1.0:
        sizes = {k: max(1, int(v * map_scale)) for k, v in CODE_MAP_SIZES.items()}
    host = ONCacheHost(lambda name, size: make(size, n_cpus), n_cpus=n_cpus,
                       map_sizes=sizes, ct_timeout=wl.ct_timeout, **kwargs)
    start = time.time()
    for pkt in wl.packets():
        host.process(pkt)

    st = host.stats
    row = {
        "workload": wname,
        "cpus": n_cpus,
        "map_scale": map_scale,
        "policy": policy,
        "seed": seed,
        "packets": st.total_packets,
        "fast_fraction": round(st.fast_fraction, 5),
        "ns_per_packet": round(st.cost_ns / st.total_packets, 3),
        "learn_packets": st.learn_packets,
    }
    for name, c in host.map_counters().items():
        row[f"{name}_evictions"] = c["evictions"]
    for cls, cs in sorted(st.per_class.items()):
        row[f"fast_{cls}"] = round(cs.fast / cs.packets, 4)
    row["secs"] = round(time.time() - start, 1)
    return row

def summarise(rows):
    """Paired per-seed comparisons, aggregated over seeds."""
    by_key = {(r["workload"], r["cpus"], r["map_scale"], r["seed"], r["policy"]): r
              for r in rows}
    groups = defaultdict(lambda: defaultdict(list))
    for (w, c, ms, seed, policy), r in by_key.items():
        base = by_key.get((w, c, ms, seed, BASELINE))
        ideal = by_key.get((w, c, ms, seed, "unlimited"))
        lru = by_key.get((w, c, ms, seed, "exact-lru"))
        if base is None or ideal is None:
            continue
        ns = r["ns_per_packet"]
        b, i = base["ns_per_packet"], ideal["ns_per_packet"]
        g = groups[(w, c, ms, policy)]
        g["fast"].append(r["fast_fraction"])
        g["saving"].append((b - ns) / b)
        g["headroom"].append((b - i) / b)
        if b > i:
            g["gap"].append((b - ns) / (b - i))
        if lru is not None:
            g["vs_lru"].append((lru["ns_per_packet"] - ns) / lru["ns_per_packet"])

    summary = []
    for (w, c, ms, policy), g in groups.items():
        out = {"workload": w, "cpus": c, "map_scale": ms, "policy": policy,
               "seeds": len(g["saving"])}
        for metric in ("fast", "saving", "vs_lru"):
            if g[metric]:
                m, h = mean_ci(g[metric])
                out[f"{metric}_mean"] = round(m, 5)
                out[f"{metric}_ci95"] = round(h, 5)
        headroom = statistics.fmean(g["headroom"])
        out["headroom"] = round(headroom, 5)
        if headroom >= MIN_GAP and g["gap"]:
            m, h = mean_ci(g["gap"])
            out["gap_mean"] = round(m, 4)
            out["gap_ci95"] = round(h, 4)
        summary.append(out)
    return summary

def print_summary(summary, policies):
    order = {p: i for i, p in enumerate(policies)}
    keyed = defaultdict(list)
    for s in summary:
        keyed[(s["workload"], s["cpus"], s["map_scale"])].append(s)
    for (w, c, ms), items in sorted(keyed.items()):
        headroom = items[0]["headroom"]
        print(f"\n== {w}, {c} CPUs, maps x{ms}, seeds {items[0]['seeds']}, "
              f"headroom {headroom:+.2%} ==")
        print(f"{'policy':<20}{'fast':>8}{'saving vs kernel':>20}"
              f"{'vs exact LRU':>18}{'gap closed':>16}")
        for s in sorted(items, key=lambda s: order.get(s["policy"], 99)):
            gap = (f"{s['gap_mean']:>9.0%} ±{s['gap_ci95']:.0%}"
                   if "gap_mean" in s else "n/a")
            print(f"{s['policy']:<20}{s['fast_mean']:>8.1%}"
                  f"{s['saving_mean']:>+12.2%} ±{s['saving_ci95']:.2%}"
                  f"{s['vs_lru_mean']:>+10.2%} ±{s['vs_lru_ci95']:.2%}"
                  f"{gap:>16}")

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workloads", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--cpus", nargs="+", type=int, default=[8, 48])
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiplies flow arrival rates and populations")
    ap.add_argument("--map-scale", nargs="+", type=float, default=[1.0],
                    help="multiplies the code's map sizes")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="datapath")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in <out>_runs.csv and skip them")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    policies = list(dict.fromkeys(REFERENCES + args.policies))
    runs_path = os.path.join(RESULTS_DIR, f"{args.out}_runs.csv")
    rows = _load_rows(runs_path) if args.resume and os.path.exists(runs_path) else []
    done = {_row_key(r) for r in rows}

    jobs = []
    for w in args.workloads:
        for ms in args.map_scale:
            for seed in args.seeds:
                for p in policies:
                    cpus = args.cpus if depends_on_cpus(p) else args.cpus[:1]
                    for c in cpus:
                        keys = {(w, o, ms, p, seed)
                                for o in (args.cpus if not depends_on_cpus(p) else [c])}
                        if not keys <= done:
                            jobs.append((w, p, c, seed, args.scale, ms, args.duration))
    print(f"{len(jobs)} runs on {args.workers} workers; {len(rows)} rows kept",
          flush=True)

    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run_one, jobs), 1):
            copies = [row] if depends_on_cpus(row["policy"]) else [
                {**row, "cpus": c} for c in args.cpus]
            rows.extend(r for r in copies if _row_key(r) not in done)
            _write_csv(runs_path, rows)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs, {time.time() - start:.0f} s",
                      flush=True)

    summary = summarise(rows)
    _write_csv(os.path.join(RESULTS_DIR, f"{args.out}_summary.csv"), summary)
    print_summary(summary, policies)
    print(f"\nWrote results/{args.out}_runs.csv and results/{args.out}_summary.csv")

def _write_csv(path, rows):
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
