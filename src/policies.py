"""Eviction policies with the same map API as KernelLRUHash.

ExactLRU              textbook LRU (what the paper *says* ONCache uses)
ValueAwareCache       decayed-count value (first formulation; see DESIGN.md)
IdleAwareValueCache   idle-aware value (refined formulation)
DaemonEvictedHash     V4: plain hash map + periodic user-space evictor

ValueAwareCache scores entry i by

    V_i(t) = rho_i * sum_k w_k * exp(-(t - t_k) / tau)

where the sum runs over past accesses k of entry i, w_k is the processing
cost one cache hit saved at access k (Table 2 miss penalty for the
direction of that lookup), tau is the decay time constant and rho_i is a
recovery multiplier: the number of slow-path packets a flow pays before the
entry can be re-installed after eviction.

V_i / (rho_i * tau) is an exponentially decayed estimate of lambda_i * omega_i
from the proposal (access rate x cost saved per hit), so this is the
proposal's V_i = lambda_i * omega_i with lambda estimated online. Special cases:

    tau = inf, w = 1, rho = 1  -> LFU with LRU tie-break (proposal baseline)
    tau small                   -> approaches LRU

Because every entry decays at the same rate, the eviction order is fixed by
the time-invariant key  ln(rho_i) + ln(S_i) + t_i / tau  (S_i = decayed sum
at the last access t_i), so a lazy min-heap gives exact eviction in
O(log n). The ``sample`` option instead evicts the minimum of k random
residents, which is what a deployable eBPF / user-space evictor could do.
"""

import heapq
import math
import random
from collections import OrderedDict
from typing import Dict, Hashable, List, Optional

from map_api import BPF_NOEXIST, E2BIG, OK, UpdateResult, check_flags

class ExactLRU:
    """Strict LRU: lookups move the entry to the MRU end."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Cache capacity must be positive")

        self.capacity = capacity
        self.entries: "OrderedDict[Hashable, None]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.insert_failures = 0

    def lookup(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               weight: float = 1.0) -> bool:
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        return False

    def update(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               flags: int = BPF_NOEXIST, weight: float = 1.0,
               recovery: float = 1.0) -> UpdateResult:
        ret = check_flags(key in self.entries, flags)
        if ret != OK:
            return UpdateResult(ret)

        evicted: List[Hashable] = []
        if key in self.entries:
            self.entries.move_to_end(key)
            return UpdateResult(OK)

        if len(self.entries) >= self.capacity:
            victim, _ = self.entries.popitem(last=False)
            evicted.append(victim)
            self.evictions += 1

        self.entries[key] = None
        return UpdateResult(OK, evicted)

    def delete(self, key: Hashable) -> bool:
        if key not in self.entries:
            return False
        del self.entries[key]
        return True

    def peek(self, key: Hashable) -> bool:
        return key in self.entries

    def __contains__(self, key: Hashable) -> bool:
        return key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

class _Entry:
    __slots__ = ("log_sum", "t_last", "log_rho", "version", "slot")

    def __init__(self, log_sum: float, t_last: float, log_rho: float,
                 slot: int):
        self.log_sum = log_sum
        self.t_last = t_last
        self.log_rho = log_rho
        self.version = 0
        self.slot = slot

class ValueAwareCache:
    """Evict the resident entry with the lowest decayed value V_i."""

    def __init__(self, capacity: int, tau: float = 1.0,
                 sample: Optional[int] = None, seed: int = 0):
        if capacity <= 0:
            raise ValueError("Cache capacity must be positive")
        if tau <= 0:
            raise ValueError("tau must be positive (use math.inf for LFU)")

        self.capacity = capacity
        self.tau = tau
        self.sample = sample
        self.rng = random.Random(seed)

        self.entries: Dict[Hashable, _Entry] = {}
        self.slots: List[Hashable] = []
        self.heap: List[tuple] = []
        self._seq = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.insert_failures = 0

    def _order_key(self, entry: _Entry) -> float:
        """Time-invariant eviction rank: lower means evict first."""
        if math.isinf(self.tau):
            return entry.log_rho + entry.log_sum
        return entry.log_rho + entry.log_sum + entry.t_last / self.tau

    def value(self, key: Hashable, now: float) -> float:
        """V_i(now); 0 for non-resident keys."""
        entry = self.entries.get(key)
        if entry is None:
            return 0.0
        decay = 0.0 if math.isinf(self.tau) else (now - entry.t_last) / self.tau
        return math.exp(entry.log_rho + entry.log_sum - decay)

    def _touch(self, entry: _Entry, now: float, weight: float) -> None:
        """S <- S * exp(-(now - t_last) / tau) + weight, in log space."""
        if math.isinf(self.tau):
            decayed = entry.log_sum
        else:
            decayed = entry.log_sum - (now - entry.t_last) / self.tau
        entry.log_sum = _log_add(decayed, math.log(weight))
        entry.t_last = now

    def _push_heap(self, key: Hashable, entry: _Entry) -> None:
        if self.sample is not None:
            return
        entry.version += 1
        self._seq += 1
        heapq.heappush(self.heap, (self._order_key(entry), entry.t_last,
                                   self._seq, entry.version, key))
        if len(self.heap) > 4 * self.capacity + 64:
            self._rebuild_heap()

    def _rebuild_heap(self) -> None:
        self.heap = []
        for k, e in self.entries.items():
            self._seq += 1
            self.heap.append((self._order_key(e), e.t_last, self._seq,
                              e.version, k))
        heapq.heapify(self.heap)

    def _pick_victim(self) -> Hashable:
        if self.sample is not None:
            best_key, best = None, None
            n = len(self.slots)
            for _ in range(min(self.sample, n)):
                key = self.slots[self.rng.randrange(n)]
                entry = self.entries[key]
                rank = (self._order_key(entry), entry.t_last)
                if best is None or rank < best:
                    best_key, best = key, rank
            return best_key

        while True:
            _, _, _, version, key = heapq.heappop(self.heap)
            entry = self.entries.get(key)
            if entry is not None and entry.version == version:
                return key

    def lookup(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               weight: float = 1.0) -> bool:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return False
        self._touch(entry, now, weight)
        self._push_heap(key, entry)
        self.hits += 1
        return True

    def update(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               flags: int = BPF_NOEXIST, weight: float = 1.0,
               recovery: float = 1.0) -> UpdateResult:
        entry = self.entries.get(key)
        ret = check_flags(entry is not None, flags)
        if ret != OK:
            return UpdateResult(ret)

        if entry is not None:
            entry.log_rho = math.log(recovery)
            self._push_heap(key, entry)
            return UpdateResult(OK)

        evicted: List[Hashable] = []
        if len(self.entries) >= self.capacity:
            victim = self._pick_victim()
            self._remove(victim)
            evicted.append(victim)
            self.evictions += 1

        entry = _Entry(math.log(weight), now, math.log(recovery),
                       len(self.slots))
        self.entries[key] = entry
        self.slots.append(key)
        self._push_heap(key, entry)
        return UpdateResult(OK, evicted)

    def delete(self, key: Hashable) -> bool:
        if key not in self.entries:
            return False
        self._remove(key)
        return True

    def _remove(self, key: Hashable) -> None:
        entry = self.entries.pop(key)
        last = self.slots.pop()
        if last != key:
            self.slots[entry.slot] = last
            self.entries[last].slot = entry.slot

    def peek(self, key: Hashable) -> bool:
        return key in self.entries

    def __contains__(self, key: Hashable) -> bool:
        return key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

class _GapEntry:
    __slots__ = ("t_last", "gap", "weight", "rho", "slot")

    def __init__(self, t_last: float, weight: float, rho: float, slot: int):
        self.t_last = t_last
        self.gap = None
        self.weight = weight
        self.rho = rho
        self.slot = slot

class IdleAwareValueCache:

    def __init__(self, capacity: int, beta: float = 4.0, alpha: float = 0.25,
                 prior_gap: Optional[float] = None, sample: Optional[int] = 32,
                 seed: int = 0, admission: bool = False):
        if capacity <= 0:
            raise ValueError("Cache capacity must be positive")

        self.capacity = capacity
        self.admission = admission
        self.ghost: "OrderedDict[Hashable, tuple]" = OrderedDict()
        self.beta = beta
        self.alpha = alpha
        self.fixed_prior = prior_gap
        self.prior_gap = prior_gap if prior_gap is not None else 0.01
        self.sample = sample
        self.rng = random.Random(seed)

        self.entries: Dict[Hashable, _GapEntry] = {}
        self.slots: List[Hashable] = []

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.insert_failures = 0

    def value(self, key: Hashable, now: float) -> float:
        entry = self.entries.get(key)
        if entry is None:
            return 0.0
        return self._score(entry, now)

    def _score(self, entry: _GapEntry, now: float) -> float:
        gap = entry.gap if entry.gap is not None else self.prior_gap
        idle = now - entry.t_last
        return (entry.rho * entry.weight / gap
                * math.exp(-idle / (self.beta * gap)))

    def _pick_victim(self, now: float) -> Hashable:
        if self.sample is None:
            candidates = self.slots
        else:
            n = len(self.slots)
            candidates = [self.slots[self.rng.randrange(n)]
                          for _ in range(min(self.sample, n))]
        best_key, best = None, None
        for key in candidates:
            entry = self.entries[key]
            rank = (self._score(entry, now), entry.t_last)
            if best is None or rank < best:
                best_key, best = key, rank
        return best_key

    def lookup(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               weight: float = 1.0) -> bool:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return False

        gap = now - entry.t_last
        # A learning packet looks an entry up twice (E-Prog, then EI-Prog after
        # -EEXIST). That is one arrival, not a gap of zero.
        if gap <= 0:
            self.hits += 1
            return True
        if entry.gap is None:
            entry.gap = gap
            if self.fixed_prior is None:
                self.prior_gap += self.alpha * (gap - self.prior_gap)
        else:
            entry.gap += self.alpha * (gap - entry.gap)
        entry.weight += self.alpha * (weight - entry.weight)
        entry.t_last = now
        self.hits += 1
        return True

    def update(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               flags: int = BPF_NOEXIST, weight: float = 1.0,
               recovery: float = 1.0) -> UpdateResult:
        entry = self.entries.get(key)
        ret = check_flags(entry is not None, flags)
        if ret != OK:
            return UpdateResult(ret)

        if entry is not None:
            entry.rho = recovery
            return UpdateResult(OK)

        gap = self._ghost_gap(key, now) if self.admission else None

        evicted: List[Hashable] = []
        if len(self.entries) >= self.capacity:
            victim = self._pick_victim(now)
            victim_entry = self.entries[victim]
            if self.admission:
                value = (recovery * weight
                         / (gap if gap is not None else self.prior_gap))
                if value < self._score(victim_entry, now):
                    self._ghost_put(key, now, gap)
                    self.insert_failures += 1
                    return UpdateResult(E2BIG)
                self._ghost_put(victim, victim_entry.t_last, victim_entry.gap)
            self._remove(victim)
            evicted.append(victim)
            self.evictions += 1

        new_entry = _GapEntry(now, weight, recovery, len(self.slots))
        new_entry.gap = gap
        self.entries[key] = new_entry
        self.slots.append(key)
        return UpdateResult(OK, evicted)

    def _ghost_gap(self, key: Hashable, now: float) -> Optional[float]:
        """Gap estimate for a returning key, including this return's gap."""
        record = self.ghost.pop(key, None)
        if record is None:
            return None
        t_last, gap = record
        observed = max(now - t_last, 1e-9)
        return observed if gap is None else gap + self.alpha * (observed - gap)

    def _ghost_put(self, key: Hashable, t_last: float,
                   gap: Optional[float]) -> None:
        self.ghost[key] = (t_last, gap)
        self.ghost.move_to_end(key)
        if len(self.ghost) > self.capacity:
            self.ghost.popitem(last=False)

    def delete(self, key: Hashable) -> bool:
        if key not in self.entries:
            return False
        self._remove(key)
        return True

    def _remove(self, key: Hashable) -> None:
        entry = self.entries.pop(key)
        last = self.slots.pop()
        if last != key:
            self.slots[entry.slot] = last
            self.entries[last].slot = entry.slot

    def peek(self, key: Hashable) -> bool:
        return key in self.entries

    def __contains__(self, key: Hashable) -> bool:
        return key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

class DaemonEvictedHash(IdleAwareValueCache):

    def __init__(self, capacity: int, period: float = 0.01, high: float = 0.95,
                 low: float = 0.85, beta: float = 2.0, alpha: float = 0.25):
        if not 0 < low < high <= 1:
            raise ValueError("watermarks must satisfy 0 < low < high <= 1")
        super().__init__(capacity, beta=beta, alpha=alpha, sample=None)
        self.period = period
        self.high = high
        self.low = low
        self.next_run = period
        self.daemon_sweeps = 0

    def _run_daemon(self, now: float) -> List[Hashable]:
        if now < self.next_run:
            return []
        self.next_run = (math.floor(now / self.period) + 1) * self.period
        if len(self.entries) <= self.high * self.capacity:
            return []
        excess = len(self.entries) - int(self.low * self.capacity)
        victims = heapq.nsmallest(
            excess, self.entries,
            key=lambda k: (self._score(self.entries[k], now),
                           self.entries[k].t_last))
        for key in victims:
            self._remove(key)
        self.evictions += len(victims)
        self.daemon_sweeps += 1
        return victims

    def update(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               flags: int = BPF_NOEXIST, weight: float = 1.0,
               recovery: float = 1.0) -> UpdateResult:
        evicted = self._run_daemon(now)

        entry = self.entries.get(key)
        ret = check_flags(entry is not None, flags)
        if ret != OK:
            return UpdateResult(ret, evicted)
        if entry is not None:
            return UpdateResult(OK, evicted)
        if len(self.entries) >= self.capacity:
            self.insert_failures += 1
            return UpdateResult(E2BIG, evicted)

        self.entries[key] = _GapEntry(now, weight, recovery, len(self.slots))
        self.slots.append(key)
        return UpdateResult(OK, evicted)

def LFU(capacity: int) -> ValueAwareCache:
    """LFU with LRU tie-breaking: no decay, unit weights."""
    return ValueAwareCache(capacity, tau=math.inf)

def _log_add(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) without overflow."""
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))
