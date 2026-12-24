import argparse
import statistics
from collections import defaultdict

from datapath import CODE_MAP_SIZES, POLICY, ONCacheHost, ValueHints
from policies import IdleAwareValueCache
from workload import SCENARIOS

class RecordingCache(IdleAwareValueCache):
    """Remembers each chosen victim's state just before it is removed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.victims = []

    def _pick_victim(self, now):
        key = super()._pick_victim(now)
        entry = self.entries[key]
        self.victims.append((key, entry.gap, now - entry.t_last))
        return key

def diagnose(workload, map_scale, beta, alpha, sample, seed=0):
    wl = SCENARIOS[workload](seed=seed)
    sizes = {k: max(1, int(v * map_scale)) for k, v in CODE_MAP_SIZES.items()}

    def make(name, size):
        cls = RecordingCache if name == POLICY else IdleAwareValueCache
        return cls(size, beta=beta, alpha=alpha, sample=sample, seed=seed)

    host = ONCacheHost(make, n_cpus=8, map_sizes=sizes, ct_timeout=wl.ct_timeout,
                       hints=ValueHints(use_omega=False, use_rho=False))
    flows = {}
    records = defaultdict(lambda: {"all": 0, "alive": 0, "no_gap": 0,
                                   "est": [], "idle": []})
    seen = 0
    victims = host.policy.victims
    for pkt in wl.packets():
        flows[pkt.flow.fid] = pkt.flow
        host.process(pkt)
        for key, gap, idle in victims[seen:]:
            flow = flows[key]
            r = records[flow.cls.name]
            r["all"] += 1
            if flow.size is not None and flow.sent >= flow.size:
                continue
            r["alive"] += 1
            if gap is None:
                r["no_gap"] += 1
            else:
                r["est"].append(gap / flow.cls.mean_gap)
            r["idle"].append(idle / flow.cls.mean_gap)
        seen = len(victims)
    return records, host

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workload", default="W1")
    ap.add_argument("--map-scale", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--sample", type=int, default=32)
    args = ap.parse_args()

    records, host = diagnose(args.workload, args.map_scale, args.beta,
                             args.alpha, args.sample)
    print(f"{args.workload} maps x{args.map_scale} beta={args.beta} "
          f"alpha={args.alpha} k={args.sample}: fast "
          f"{host.stats.fast_fraction:.1%}")
    print(f"{'class':<12}{'victims':>9}{'alive':>9}{'alive%':>8}{'no gap':>8}"
          f"{'est/true p50':>14}{'est<0.5':>9}{'idle/true p50':>15}"
          f"{'idle>3':>8}")
    for name, r in sorted(records.items()):
        est, idle = r["est"], r["idle"]
        print(f"{name:<12}{r['all']:>9}{r['alive']:>9}"
              f"{r['alive'] / r['all']:>8.0%}{r['no_gap']:>8}"
              f"{statistics.median(est) if est else 0:>14.2f}"
              f"{sum(e < 0.5 for e in est) / max(1, len(est)):>9.0%}"
              f"{statistics.median(idle) if idle else 0:>15.2f}"
              f"{sum(i > 3 for i in idle) / max(1, len(idle)):>8.0%}")

if __name__ == "__main__":
    main()
