import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cost_model import DEFAULT_COST, EGRESS, INGRESS  # noqa: E402
from map_api import E2BIG, EEXIST, OK  # noqa: E402
from policies import (  # noqa: E402
    LFU,
    DaemonEvictedHash,
    ExactLRU,
    IdleAwareValueCache,
    ValueAwareCache,
)

def _access(cache, key, now=0.0, weight=1.0):
    """Lookup, then insert on miss (the simple cache usage pattern)."""
    if cache.lookup(key, now=now, weight=weight):
        return True, []
    return False, cache.update(key, now=now, weight=weight).evicted

class ExactLRUTest(unittest.TestCase):
    def test_evicts_least_recent(self):
        c = ExactLRU(3)
        for k in ["A", "B", "A", "C", "A", "D"]:
            _, evicted = _access(c, k)
        self.assertEqual(evicted, ["B"])
        self.assertEqual(c.hits, 2)

    def test_noexist(self):
        c = ExactLRU(2)
        c.update("A")
        self.assertEqual(c.update("A").ret, EEXIST)

class LFUTest(unittest.TestCase):
    def test_matches_original_lfu_demo(self):
        c = LFU(3)
        evictions = []
        for k in ["A", "A", "A", "B", "C", "D"]:
            evictions += _access(c, k)[1]
        self.assertEqual(evictions, ["B"])
        self.assertIn("A", c)

    def test_lru_tie_break(self):
        c = LFU(2)
        for t, k in enumerate(["A", "B", "C"]):
            _, evicted = _access(c, k, now=t)
        self.assertEqual(evicted, ["A"])

class ValueAwareTest(unittest.TestCase):
    def test_decay_forgets_stale_heavy_hitter(self):
        c = ValueAwareCache(2, tau=1.0)
        for i in range(50):
            _access(c, "old", now=i * 0.01)
        _access(c, "new", now=10.0)
        _access(c, "new", now=10.1)
        _, evicted = _access(c, "x", now=10.2)
        # LFU would evict "new"; decayed value evicts the stale entry.
        self.assertEqual(evicted, ["old"])

    def test_weight_breaks_frequency_ties(self):
        c = ValueAwareCache(2, tau=10.0)
        d_e = DEFAULT_COST.miss_penalty_ns(EGRESS)
        d_i = DEFAULT_COST.miss_penalty_ns(INGRESS)
        _access(c, "ingress_flow", now=0.0, weight=d_i)
        _access(c, "egress_flow", now=0.0, weight=d_e)
        _, evicted = _access(c, "x", now=0.0, weight=d_e)
        self.assertEqual(evicted, ["egress_flow"])

    def test_recovery_multiplier_protects_entry(self):
        c = ValueAwareCache(2, tau=10.0)
        c.update("cheap", now=0.0, recovery=1.0)
        c.update("costly", now=0.0, recovery=5.0)
        res = c.update("x", now=0.0)
        self.assertEqual(res.evicted, ["cheap"])

    def test_value_is_decayed_sum(self):
        c = ValueAwareCache(4, tau=2.0)
        c.update("k", now=0.0, weight=3.0)
        c.lookup("k", now=1.0, weight=1.0)
        expected = 3.0 * math.exp(-2.0 / 2.0) + 1.0 * math.exp(-1.0 / 2.0)
        self.assertAlmostEqual(c.value("k", now=2.0), expected)

    def test_heap_victim_matches_brute_force(self):
        rng = random.Random(3)
        c = ValueAwareCache(50, tau=0.5)
        now = 0.0
        for _ in range(20000):
            now += rng.expovariate(100.0)
            key = int(rng.paretovariate(1.2)) % 400
            if c.lookup(key, now=now, weight=rng.choice([1.0, 2.0])):
                continue
            if len(c) >= c.capacity:
                expected = min(
                    c.entries,
                    key=lambda k: (c._order_key(c.entries[k]),
                                   c.entries[k].t_last))
                res = c.update(key, now=now)
                self.assertEqual(res.evicted, [expected])
            else:
                self.assertEqual(c.update(key, now=now).ret, OK)
        self.assertEqual(len(c), 50)

    def test_sampled_variant_respects_capacity(self):
        c = ValueAwareCache(32, tau=1.0, sample=8, seed=1)
        for i in range(5000):
            _access(c, i % 97, now=i * 0.001)
            self.assertLessEqual(len(c), 32)
        self.assertEqual(sorted(c.slots), sorted(c.entries))

class IdleAwareTest(unittest.TestCase):
    def test_finished_burst_evicted_before_steady_flow(self):
        c = IdleAwareValueCache(2, beta=1.0, sample=None)
        for i in range(10):
            _access(c, "steady", now=i * 0.020)
        for i in range(3):
            _access(c, "burst", now=0.150 + i * 0.001)
        res = c.update("new", now=0.172)
        self.assertEqual(res.evicted, ["burst"])

    def test_active_burst_beats_slow_flow(self):
        c = IdleAwareValueCache(2, beta=1.0, sample=None)
        for i in range(10):
            _access(c, "slow", now=i * 0.020)
        for i in range(3):
            _access(c, "burst", now=0.175 + i * 0.001)
        res = c.update("new", now=0.1775)
        self.assertEqual(res.evicted, ["slow"])

class SamePacketLookupTest(unittest.TestCase):
    def test_second_lookup_at_same_time_is_not_a_zero_gap(self):
        c = IdleAwareValueCache(4, beta=1.0)
        c.update("k", now=0.0)
        c.lookup("k", now=0.0)
        self.assertIsNone(c.entries["k"].gap)
        c.lookup("k", now=0.01)
        c.lookup("k", now=0.01)
        self.assertAlmostEqual(c.entries["k"].gap, 0.01)

class DaemonEvictedHashTest(unittest.TestCase):
    def test_full_map_rejects_until_daemon_runs(self):
        c = DaemonEvictedHash(10, period=0.01)
        for i in range(10):
            self.assertEqual(c.update(i, now=0.001).ret, OK)
        res = c.update("x", now=0.002)
        self.assertEqual(res.ret, E2BIG)
        self.assertEqual(res.evicted, [])
        self.assertEqual(c.insert_failures, 1)
        res = c.update("x", now=0.0101)
        self.assertEqual(res.ret, OK)
        self.assertEqual(len(res.evicted), 2)
        self.assertEqual(len(c), 9)

    def test_daemon_deletes_lowest_value_entries(self):
        c = DaemonEvictedHash(10, period=0.01, beta=1.0)
        for i in range(10):
            c.update(i, now=0.0)
        for t in range(1, 10):
            for k in range(2, 10):
                c.lookup(k, now=t * 0.001)
        res = c.update("x", now=0.0105)
        self.assertEqual(sorted(res.evicted), [0, 1])

    def test_daemon_only_acts_above_high_watermark(self):
        c = DaemonEvictedHash(100, period=0.01, high=0.95, low=0.85)
        for i in range(95):
            c.update(i, now=0.0)
        self.assertEqual(c.update("x", now=0.02).evicted, [])
        self.assertEqual(c.daemon_sweeps, 0)
        self.assertEqual(len(c.update("y", now=0.03).evicted), 11)

    def test_never_exceeds_capacity(self):
        c = DaemonEvictedHash(32, period=0.005)
        for i in range(5000):
            _access(c, i % 97, now=i * 0.0005)
            self.assertLessEqual(len(c), 32)
        self.assertEqual(sorted(c.slots), sorted(c.entries))

class AdmissionTest(unittest.TestCase):
    def _busy_map(self):
        c = IdleAwareValueCache(1, beta=1.0, sample=None, admission=True)
        for i in range(10):
            _access(c, "busy", now=i * 0.001)
        return c

    def test_unknown_key_uses_prior_and_is_admitted(self):
        c = IdleAwareValueCache(1, beta=1.0, sample=None, admission=True,
                                prior_gap=0.001)
        c.update("old", now=0.0)
        self.assertEqual(c.update("new", now=1.0).ret, OK)
        self.assertEqual(c.ghost["old"], (0.0, None))

    def test_returning_sparse_flow_cannot_displace_busy_entry(self):
        c = self._busy_map()
        c.ghost["sparse"] = (0.0, 0.1)
        res = c.update("sparse", now=0.0095)
        self.assertEqual(res.ret, E2BIG)
        self.assertEqual(res.evicted, [])
        self.assertIn("busy", c)
        self.assertNotIn("sparse", c)
        self.assertEqual(c.insert_failures, 1)
        self.assertIn("sparse", c.ghost)

    def test_rejected_flow_gets_in_once_victim_goes_idle(self):
        c = self._busy_map()
        c.ghost["sparse"] = (0.0, 0.1)
        res = c.update("sparse", now=1.0)
        self.assertEqual(res.ret, OK)
        self.assertEqual(res.evicted, ["busy"])
        self.assertIsNotNone(c.entries["sparse"].gap)

    def test_ghost_table_is_bounded(self):
        c = IdleAwareValueCache(4, beta=1.0, admission=True)
        for i in range(1000):
            _access(c, i, now=i * 0.001)
        self.assertLessEqual(len(c.ghost), 4)
        self.assertEqual(sorted(c.slots), sorted(c.entries))

    def test_without_admission_no_ghost_is_kept(self):
        c = IdleAwareValueCache(2, beta=1.0)
        for i in range(10):
            _access(c, i, now=i * 0.001)
        self.assertEqual(len(c.ghost), 0)

if __name__ == "__main__":
    unittest.main()
