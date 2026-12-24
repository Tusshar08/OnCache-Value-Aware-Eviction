import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "validation"))

from kernel_lru import KernelLRUHash  # noqa: E402
from policies import ExactLRU  # noqa: E402
from real_lru import _program  # noqa: E402
from validate_kernel_lru import (  # noqa: E402
    InstrumentedModel,
    ModelBackend,
    churn_trace,
    mix_trace,
    replay,
)

def _backend(size, cpus=8):
    return ModelBackend(KernelLRUHash(size, cpus, "v6.18"))

class ReplayTest(unittest.TestCase):
    def test_identical_models_match(self):
        for trace in (churn_trace(64, 8, 0), mix_trace(64, 8, 0, n_ops=5000)):
            model = KernelLRUHash(64, 8, "v6.18")
            divergence, done = replay(trace, model, _backend(64))
            self.assertIsNone(divergence)
            self.assertEqual(done, len(trace))

    def test_wrong_models_are_detected(self):
        trace = mix_trace(1024, 8, 0, n_ops=20000)
        self.assertIsNotNone(replay(trace, ExactLRU(1024), _backend(1024))[0])
        wrong_batch = KernelLRUHash(1024, 8, "v5.14")
        self.assertIsNotNone(
            replay(churn_trace(1024, 8, 0), wrong_batch, _backend(1024))[0])

    def test_small_maps_reach_the_steal_path(self):
        model = InstrumentedModel(4, 8, "v6.18")
        replay(churn_trace(4, 8, 0), model, _backend(4))
        self.assertGreater(model.steals, 0)
        self.assertGreater(model.force_shrinks, 0)

class ProgramTest(unittest.TestCase):
    def test_jumps_stay_inside_the_program(self):
        insns = _program(map_fd=3)
        self.assertEqual(len(insns) % 8, 0)
        count = len(insns) // 8
        for i in range(count):
            code = insns[i * 8]
            if code in (0x2d, 0x15, 0x55):
                off = int.from_bytes(insns[i * 8 + 2:i * 8 + 4], "little",
                                     signed=True)
                self.assertTrue(0 <= i + 1 + off < count, i)
        self.assertEqual(insns[-8], 0x95)

if __name__ == "__main__":
    unittest.main()
