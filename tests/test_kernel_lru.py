import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kernel_lru import KernelLRUHash, kernel_target_free  # noqa: E402
from map_api import BPF_ANY, BPF_NOEXIST, EEXIST, OK  # noqa: E402

class TargetFreeTest(unittest.TestCase):
    def test_v514_is_fixed(self):
        self.assertEqual(kernel_target_free(4096, 48, "v5.14"), 128)

    def test_v618_scales_with_cpus(self):
        self.assertEqual(kernel_target_free(4096, 48, "v6.18"), 42)
        self.assertEqual(kernel_target_free(1024, 48, "v6.18"), 10)
        self.assertEqual(kernel_target_free(4096, 1, "v6.18"), 128)
        self.assertEqual(kernel_target_free(8, 48, "v6.18"), 1)

class SingleCpuTest(unittest.TestCase):
    def test_fills_to_capacity_without_eviction(self):
        m = KernelLRUHash(1024, n_cpus=1, kernel="v5.14")
        for k in range(1024):
            self.assertEqual(m.update(k).ret, OK)
        self.assertEqual(len(m), 1024)
        self.assertEqual(m.evictions, 0)
        m.check_invariants()

    def test_overflow_evicts_a_batch_of_oldest(self):
        m = KernelLRUHash(1024, n_cpus=1, kernel="v5.14")
        for k in range(1024):
            m.update(k)
        res = m.update(1024)
        self.assertEqual(res.ret, OK)
        self.assertEqual(sorted(res.evicted), list(range(128)))
        self.assertEqual(len(m), 1024 - 128 + 1)
        m.check_invariants()

    def test_referenced_entries_get_second_chance(self):
        m = KernelLRUHash(1024, n_cpus=1, kernel="v5.14")
        for k in range(1024):
            m.update(k)
        for k in range(10):
            self.assertTrue(m.lookup(k))
        res = m.update(1024)
        for k in range(10):
            self.assertNotIn(k, res.evicted)
            self.assertIn(k, m)

    def test_noexist_failure_can_still_evict(self):
        m = KernelLRUHash(1024, n_cpus=1, kernel="v5.14")
        for k in range(1024):
            m.update(k)
        res = m.update(1000, flags=BPF_NOEXIST)
        self.assertEqual(res.ret, EEXIST)
        self.assertEqual(len(res.evicted), 128)
        self.assertIn(1000, m)

    def test_replace_keeps_one_copy(self):
        m = KernelLRUHash(64, n_cpus=1)
        m.update("a")
        self.assertEqual(m.update("a", flags=BPF_ANY).ret, OK)
        self.assertEqual(len(m), 1)
        m.check_invariants()

class MultiCpuTest(unittest.TestCase):
    def _max_resident(self, kernel):
        m = KernelLRUHash(1024, n_cpus=16, kernel=kernel)
        peak = 0
        for k in range(20000):
            m.update(k, cpu=k % 16)
            peak = max(peak, len(m))
        m.check_invariants()
        return peak, m

    def test_v514_evicts_well_before_full(self):
        peak, m = self._max_resident("v5.14")
        self.assertLess(peak, 1024)
        self.assertGreater(m.parked_free_nodes(), 0)

    def test_v618_uses_more_of_the_map(self):
        old_peak, _ = self._max_resident("v5.14")
        new_peak, _ = self._max_resident("v6.18")
        self.assertGreater(new_peak, old_peak)

class FuzzTest(unittest.TestCase):
    def test_random_operations_keep_invariants(self):
        rng = random.Random(7)
        for kernel in ("v5.14", "v6.18"):
            m = KernelLRUHash(300, n_cpus=4, kernel=kernel)
            for _ in range(30000):
                key = rng.randrange(1000)
                cpu = rng.randrange(4)
                op = rng.random()
                if op < 0.5:
                    m.lookup(key, cpu=cpu)
                elif op < 0.95:
                    m.update(key, cpu=cpu,
                             flags=rng.choice([BPF_NOEXIST, BPF_ANY]))
                else:
                    m.delete(key)
                self.assertLessEqual(len(m), 300)
            m.check_invariants()

if __name__ == "__main__":
    unittest.main()
