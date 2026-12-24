import csv
import heapq
import os
import random
import time

from cost_model import DEFAULT_COST, EGRESS
from kernel_lru import KernelLRUHash
from policies import LFU, ExactLRU, IdleAwareValueCache, ValueAwareCache

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

def effective_capacity(max_entries, n_cpus, kernel, n_inserts=60000, seed=0):
    """Mean occupancy (fraction of max_entries) under a stream of new keys."""
    rng = random.Random(seed)
    m = KernelLRUHash(max_entries, n_cpus=n_cpus, kernel=kernel)
    samples = []
    for k in range(n_inserts):
        m.update(k, cpu=rng.randrange(n_cpus))
        if k > 3 * max_entries:
            samples.append(len(m))
    return sum(samples) / len(samples) / max_entries

def elephants_and_mice(duration=4.0, n_elephants=300, elephant_pps=50,
                       mice_per_sec=30000, mice_pkts=3, mice_gap=0.001,
                       seed=1):
    """Time-ordered (time, flow_id, is_elephant) access trace."""
    rng = random.Random(seed)
    events = []
    for e in range(n_elephants):
        t = rng.random() / elephant_pps
        while t < duration:
            events.append((t, ("E", e), True))
            t += rng.expovariate(elephant_pps)
    t, m = 0.0, 0
    while True:
        t += rng.expovariate(mice_per_sec)
        if t >= duration:
            break
        for p in range(mice_pkts):
            events.append((t + p * mice_gap, ("M", m), False))
        m += 1
    heapq.heapify(events)
    return [heapq.heappop(events) for _ in range(len(events))]

def replay(cache, trace, n_cpus):
    """Lookup on every packet; insert on miss (ONCache's init path)."""
    delta = DEFAULT_COST.miss_penalty_ns(EGRESS)
    hits = e_hits = e_total = 0
    for now, flow, is_elephant in trace:
        cpu = hash(flow) % n_cpus
        hit = cache.lookup(flow, now=now, cpu=cpu, weight=delta)
        if hit:
            hits += 1
        else:
            cache.update(flow, now=now, cpu=cpu, weight=delta)
        if is_elephant:
            e_total += 1
            e_hits += hit
    return {
        "hit_rate": hits / len(trace),
        "elephant_hit_rate": e_hits / e_total,
        "saved_ms": hits * delta / 1e6,
        "evictions": cache.evictions,
    }

def belady(trace, capacity):
    """Offline optimal (Belady MIN) hit count, always inserting on a miss.

    Upper bound on the hit rate any online policy can reach on the trace.
    """
    never = len(trace)
    next_use = [never] * len(trace)
    last_seen = {}
    for i in range(len(trace) - 1, -1, -1):
        flow = trace[i][1]
        next_use[i] = last_seen.get(flow, never)
        last_seen[flow] = i

    delta = DEFAULT_COST.miss_penalty_ns(EGRESS)
    resident = {}
    heap = []
    hits = e_hits = e_total = evictions = 0
    for i, (_, flow, is_elephant) in enumerate(trace):
        hit = flow in resident
        if hit:
            hits += 1
        elif len(resident) >= capacity:
            while True:
                nu, victim = heapq.heappop(heap)
                if resident.get(victim) == -nu:
                    del resident[victim]
                    evictions += 1
                    break
        resident[flow] = next_use[i]
        heapq.heappush(heap, (-next_use[i], flow))
        if is_elephant:
            e_total += 1
            e_hits += hit
    return {
        "hit_rate": hits / len(trace),
        "elephant_hit_rate": e_hits / e_total,
        "saved_ms": hits * delta / 1e6,
        "evictions": evictions,
    }

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("== 1. Effective capacity of a 4096-entry LRU map under churn ==")
    print(f"{'kernel':<8}{'cpus':>6}{'occupancy':>12}")
    rows = []
    for kernel in ("v5.14", "v6.18"):
        for n_cpus in (1, 8, 48):
            occ = effective_capacity(4096, n_cpus, kernel)
            rows.append({"kernel": kernel, "cpus": n_cpus,
                         "occupancy": round(occ, 4)})
            print(f"{kernel:<8}{n_cpus:>6}{occ:>11.1%}")
    _write_csv("kernel_lru_effective_capacity.csv", rows)

    print("\n== 2. Elephants vs mice, single cache of 512 entries ==")
    trace = elephants_and_mice()
    print(f"{len(trace)} packets")
    capacity = 512
    policies = [
        ("exact-LRU", lambda: ExactLRU(capacity), 1),
        ("kernel-LRU v5.14 8cpu", lambda: KernelLRUHash(capacity, 8, "v5.14"), 8),
        ("kernel-LRU v6.18 8cpu", lambda: KernelLRUHash(capacity, 8, "v6.18"), 8),
        ("kernel-LRU v5.14 48cpu", lambda: KernelLRUHash(capacity, 48, "v5.14"), 48),
        ("kernel-LRU v6.18 48cpu", lambda: KernelLRUHash(capacity, 48, "v6.18"), 48),
        ("LFU", lambda: LFU(capacity), 1),
        ("value-aware tau=0.1s", lambda: ValueAwareCache(capacity, tau=0.1), 1),
        ("value-aware tau=1s", lambda: ValueAwareCache(capacity, tau=1.0), 1),
        ("idle-aware beta=1 k=32",
         lambda: IdleAwareValueCache(capacity, beta=1.0), 1),
        ("idle-aware beta=2 k=32",
         lambda: IdleAwareValueCache(capacity, beta=2.0), 1),
        ("idle-aware beta=4 k=32",
         lambda: IdleAwareValueCache(capacity, beta=4.0), 1),
        ("Belady (offline optimal)", None, 1),
    ]
    print(f"{'policy':<26}{'hit':>8}{'eleph hit':>11}"
          f"{'saved ms':>10}{'evictions':>11}{'secs':>7}")
    rows = []
    for name, make, n_cpus in policies:
        start = time.time()
        if make is None:
            r = belady(trace, capacity)
        else:
            r = replay(make(), trace, n_cpus)
        secs = time.time() - start
        rows.append({"policy": name, **r})
        print(f"{name:<26}{r['hit_rate']:>8.1%}{r['elephant_hit_rate']:>11.1%}"
              f"{r['saved_ms']:>10.1f}{r['evictions']:>11}{secs:>7.1f}")
    _write_csv("elephants_mice_preview.csv", rows)

def _write_csv(name, rows):
    with open(os.path.join(RESULTS_DIR, name), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
