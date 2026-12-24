import argparse
import csv
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from datapath import EGRESS_HDR, EGRESSIP, ONCacheHost, POLICY  # noqa: E402
from kernel_lru import KernelLRUHash, kernel_target_free  # noqa: E402
from map_api import BPF_ANY, BPF_NOEXIST  # noqa: E402
from policies import ExactLRU  # noqa: E402
from workload import SCENARIOS  # noqa: E402

RESULTS = os.path.join(HERE, "..", "results", "kernel_lru_validation.csv")

LOOKUP, UPDATE_ANY, UPDATE_NOEXIST, DELETE = "L", "A", "N", "D"
CHECKPOINTS = 25


class InstrumentedModel(KernelLRUHash):
    """Counts which code paths a trace exercises, to report coverage."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.refills = 0
        self.force_shrinks = 0
        self.steals = 0

    def _pop_free_to_local(self, cpu):
        self.refills += 1
        super()._pop_free_to_local(cpu)

    def _shrink_inactive(self, *args):
        n = super()._shrink_inactive(*args)
        if not n:
            self.force_shrinks += 1
        return n

    def _local_pop_pending(self, cpu):
        self.steals += 1
        return super()._local_pop_pending(cpu)


class ModelBackend:
    """Stands in for the real map: for --self-test and negative controls."""

    def __init__(self, model):
        self.model = model

    def lookup(self, key, cpu):
        return self.model.lookup(key, 0.0, cpu)

    def update(self, key, cpu, flags):
        return self.model.update(key, 0.0, cpu, flags).ret

    def delete(self, key, cpu):
        return 0 if self.model.delete(key) else -2

    def keys(self):
        if hasattr(self.model, "table"):
            return set(self.model.table)
        return set(self.model.entries)

    def close(self):
        pass


class RecordingMap:
    """Records the operations the datapath issues on a kernel LRU map."""

    def __init__(self, inner):
        self.inner = inner
        self.ops = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __len__(self):
        return len(self.inner)

    def __contains__(self, key):
        return key in self.inner

    def lookup(self, key, now=0.0, cpu=0, weight=1.0):
        self.ops.append((LOOKUP, key, cpu))
        return self.inner.lookup(key, now, cpu, weight)

    def update(self, key, now=0.0, cpu=0, flags=BPF_NOEXIST, weight=1.0,
               recovery=1.0):
        self.ops.append((UPDATE_NOEXIST if flags == BPF_NOEXIST else UPDATE_ANY,
                         key, cpu))
        return self.inner.update(key, now, cpu, flags, weight, recovery)

    def delete(self, key):
        self.ops.append((DELETE, key, 0))
        return self.inner.delete(key)


def churn_trace(max_entries, n_cpus, seed, cpus=None):
    """Only new keys, each from a random CPU: pure insert pressure."""
    rng = random.Random(seed)
    cpus = cpus or list(range(n_cpus))
    return [(UPDATE_NOEXIST, k, rng.choice(cpus))
            for k in range(max(5000, 8 * max_entries))]


def mix_trace(max_entries, n_cpus, seed, n_ops=60000):
    """Lookups, both insert flavours and deletes over a skewed key space."""
    rng = random.Random(seed)
    key_space = 4 * max_entries
    ops = []
    for _ in range(n_ops):
        key = int(key_space * rng.random() ** 3)
        r = rng.random()
        if r < 0.60:
            op = LOOKUP
        elif r < 0.85:
            op = UPDATE_NOEXIST
        elif r < 0.95:
            op = UPDATE_ANY
        else:
            op = DELETE
        ops.append((op, key, rng.randrange(n_cpus)))
    return ops


def datapath_traces(n_cpus, duration):
    """Per-map op traces from the ONCache datapath model."""
    traces = []
    for wname, fin in (("W1", False), ("W2", True), ("W4", False)):
        wl = SCENARIOS[wname](seed=0)
        wl.duration = duration
        host = ONCacheHost(
            lambda name, size: RecordingMap(KernelLRUHash(size, n_cpus, "v6.18")),
            n_cpus=n_cpus, delete_on_fin=fin, ct_timeout=wl.ct_timeout)
        for pkt in wl.packets():
            host.process(pkt)
        for name in (POLICY, EGRESSIP, EGRESS_HDR):
            m = host.maps[name]
            traces.append((f"{wname}{'+fin' if fin else ''}/{name}",
                           m.capacity, m.ops))
    return traces


def replay(trace, model, real):
    """Returns (first divergence description or None, ops replayed)."""
    every = max(1, len(trace) // CHECKPOINTS)
    for i, (op, key, cpu) in enumerate(trace):
        if op == LOOKUP:
            mine, theirs = model.lookup(key, 0.0, cpu), real.lookup(key, cpu)
        elif op == DELETE:
            mine = 0 if model.delete(key) else -2
            theirs = real.delete(key, cpu)
        else:
            flags = BPF_NOEXIST if op == UPDATE_NOEXIST else BPF_ANY
            mine = model.update(key, 0.0, cpu, flags).ret
            theirs = real.update(key, cpu, flags)
        if mine != theirs:
            return (f"op {i} ({op} key={key} cpu={cpu}): model {mine}, "
                    f"kernel {theirs}"), i + 1
        if (i + 1) % every == 0 or i + 1 == len(trace):
            diff = _resident(model) ^ real.keys()
            if diff:
                return (f"resident sets differ after op {i}: "
                        f"{len(diff)} keys, e.g. {sorted(diff)[:5]}"), i + 1
    return None, len(trace)


def _resident(model):
    return set(model.table) if hasattr(model, "table") else set(model.entries)


def _run_case(name, max_entries, trace, n_cpus, make_real, rows):
    model = InstrumentedModel(max_entries, n_cpus, "v6.18")
    real = make_real(max_entries)
    start = time.time()
    divergence, done = replay(trace, model, real)
    real.close()
    lookups = sum(1 for op, _, _ in trace[:done] if op == LOOKUP)
    rows.append({
        "trace": name, "max_entries": max_entries,
        "target_free": model.target_free, "ops": done,
        "lookups": lookups, "evictions": model.evictions,
        "refills": model.refills, "force_shrinks": model.force_shrinks,
        "steals": model.steals, "resident_end": len(model),
        "result": "DIVERGED: " + divergence if divergence else "exact match",
    })
    print(f"{name:<34}{max_entries:>6}{model.target_free:>5}{done:>9}"
          f"{model.evictions:>9}{model.refills:>8}{model.force_shrinks:>7}"
          f"{model.steals:>7}{time.time() - start:>7.1f}  "
          f"{'MATCH' if not divergence else 'DIVERGED: ' + divergence}",
          flush=True)
    return divergence


def _negative_control(name, max_entries, trace, wrong_model, make_real):
    real = make_real(max_entries)
    divergence, done = replay(trace, wrong_model, real)
    real.close()
    print(f"  {name:<44} "
          f"{'diverged at op ' + str(done) if divergence else 'NOT DETECTED'}",
          flush=True)
    return divergence is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true",
                    help="use the model as the 'kernel' (harness check, no root)")
    ap.add_argument("--duration", type=float, default=3.0,
                    help="seconds of simulated traffic per datapath trace")
    ap.add_argument("--no-datapath", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        n_cpus = os.cpu_count() or 8
        make_real = lambda n: ModelBackend(KernelLRUHash(n, n_cpus, "v6.18"))  # noqa: E731
    else:
        from real_lru import RealLRUMap
        n_cpus = len(os.sched_getaffinity(0))
        make_real = RealLRUMap

    print(f"kernel {os.uname().release}, {n_cpus} CPUs"
          f"{' (SELF TEST: not the real kernel)' if args.self_test else ''}")
    print(f"{'trace':<34}{'size':>6}{'tgt':>5}{'ops':>9}{'evict':>9}"
          f"{'refill':>8}{'force':>7}{'steal':>7}{'secs':>7}  result")

    rows = []
    failures = 0
    # Sizes below the CPU count empty the global lists, so CPUs must steal.
    for size in (2, 4, 6, 8, 16, 64, 128, 300, 1024, 4096):
        for seed in (0, 1):
            failures += bool(_run_case(
                f"churn/s{seed}", size, churn_trace(size, n_cpus, seed),
                n_cpus, make_real, rows))
            failures += bool(_run_case(
                f"mix/s{seed}", size, mix_trace(size, n_cpus, seed),
                n_cpus, make_real, rows))
        failures += bool(_run_case(
            "churn-cpu0", size, churn_trace(size, n_cpus, 0, cpus=[0]),
            n_cpus, make_real, rows))

    if not args.no_datapath:
        for name, size, ops in datapath_traces(n_cpus, args.duration):
            failures += bool(_run_case(name, size, ops, n_cpus, make_real, rows))

    print("\nNegative controls (wrong models; each must diverge):")
    size = 1024
    assert kernel_target_free(size, n_cpus, "v5.14") != kernel_target_free(
        size, n_cpus, "v6.18")
    trace = churn_trace(size, n_cpus, 0)
    detected = _negative_control("textbook LRU", size, mix_trace(size, n_cpus, 0),
                                 ExactLRU(size), make_real)
    detected &= _negative_control("target_free=128 (v5.14 rule) on v6.18", size,
                                  trace, KernelLRUHash(size, n_cpus, "v5.14"),
                                  make_real)
    no_ref = KernelLRUHash(size, n_cpus, "v6.18")
    no_ref.lookup = lambda key, now=0.0, cpu=0, weight=1.0: key in no_ref.table
    detected &= _negative_control("lookups do not set the ref bit", size,
                                  mix_trace(size, n_cpus, 0), no_ref, make_real)

    total_ops = sum(r["ops"] for r in rows)
    print(f"\n{len(rows)} traces, {total_ops} ops, {failures} diverged; "
          f"negative controls all detected: {detected}")
    if not args.self_test:
        with open(RESULTS, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {os.path.normpath(RESULTS)}")
    sys.exit(1 if failures or not detected else 0)


if __name__ == "__main__":
    main()
