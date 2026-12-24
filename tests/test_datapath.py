import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datapath import EGRESSIP, POLICY, ONCacheHost  # noqa: E402
from kernel_lru import KernelLRUHash  # noqa: E402
from policies import DaemonEvictedHash, ExactLRU, IdleAwareValueCache  # noqa: E402
from workload import (  # noqa: E402
    EGRESS,
    INGRESS,
    TCP,
    UDP,
    Flow,
    FlowClass,
    Packet,
    SCENARIOS,
    geometric,
)

E, I = EGRESS, INGRESS
_CLS = FlowClass("test", geometric(3, 2), mean_gap=0.001)

def _flow(fid, proto=TCP, initiator=EGRESS, remote_ip=None, host=0):
    return Flow(fid, _CLS, proto, local_ip=0,
                remote_ip=fid if remote_ip is None else remote_ip,
                remote_host=host, initiator=initiator, size=None)

def _host(sizes=None, **kw):
    return ONCacheHost(lambda name, n: ExactLRU(n), n_cpus=1,
                       map_sizes=sizes, **kw)

def _send(host, flow, dirs, t0=0.0):
    return [host.process(Packet(t0 + i * 1e-3, flow, d, False))
            for i, d in enumerate(dirs)]

class HandshakeTest(unittest.TestCase):
    def test_local_client_first_three_packets_slow(self):
        h = _host()
        fast = _send(h, _flow(1), [E, I, E, E, I, E, I])
        self.assertEqual(fast, [False, False, False, True, True, True, True])

    def test_remote_client_first_three_packets_slow(self):
        h = _host()
        fast = _send(h, _flow(1, initiator=INGRESS), [I, E, I, E, I])
        self.assertEqual(fast, [False, False, False, True, True])

    def test_one_way_udp_never_fast(self):
        h = _host()
        fast = _send(h, _flow(1, proto=UDP), [E] * 20)
        self.assertFalse(any(fast))
        self.assertEqual(h.stats.learn_packets, 0)

class EvictionTest(unittest.TestCase):
    def test_policy_eviction_needs_one_slow_packet_each_way(self):
        h = _host({POLICY: 1})
        a, b = _flow(1), _flow(2)
        _send(h, a, [E, I, E, E])
        _send(h, b, [E, I, E, E], t0=0.1)
        fast = _send(h, a, [E, E, I, E, I], t0=0.2)
        self.assertEqual(fast, [False, False, False, True, True])

    def test_reverse_check_miss_blocks_ingress_learning(self):
        h = _host({EGRESSIP: 1})
        a = _flow(1, remote_ip=10)
        b = _flow(2, remote_ip=20)
        _send(h, a, [E, I, E, E])
        _send(h, b, [E, I, E, E], t0=0.1)
        learned = h.stats.learn_packets
        fast = _send(h, a, [I, I, I], t0=0.2)
        self.assertFalse(any(fast))
        self.assertEqual(h.stats.learn_packets, learned)
        self.assertEqual(_send(h, a, [E, I], t0=0.3), [False, True])

    def test_udp_relearn_waits_for_reply_after_conntrack_expiry(self):
        h = _host({POLICY: 1}, ct_timeout={"udp": 1.0})
        a, b = _flow(1, proto=UDP), _flow(2, proto=UDP)
        _send(h, a, [E, I, E, E])
        self.assertTrue(all(_send(h, a, [E] * 5, t0=0.5)))
        _send(h, b, [E, I, E], t0=2.0)
        self.assertFalse(any(_send(h, a, [E] * 4, t0=2.1)))
        self.assertNotIn(1, h.policy)
        self.assertEqual(_send(h, a, [I, E, E], t0=2.2), [False, False, True])

    def test_rejected_insert_leaves_flow_slow_with_no_filter_bits(self):
        h = ONCacheHost(
            lambda name, n: IdleAwareValueCache(n, beta=1.0, admission=True),
            n_cpus=1, map_sizes={POLICY: 1})
        busy = _flow(1)
        _send(h, busy, [E, I, E] + [E, I] * 20)
        sparse = _flow(2)
        h.policy.ghost[2] = (0.0, 10.0)
        fast = _send(h, sparse, [E, I, E], t0=0.0431)
        self.assertFalse(any(fast))
        self.assertNotIn(2, h.policy)
        self.assertNotIn(2, h.policy_bits)
        self.assertIn(1, h.policy_bits)

    def test_delete_on_fin_frees_entry(self):
        h = _host(delete_on_fin=True)
        a = _flow(1)
        _send(h, a, [E, I, E])
        h.process(Packet(0.01, a, E, True))
        self.assertNotIn(1, h.policy)

class WorkloadTest(unittest.TestCase):
    def test_time_ordered_and_handshake_directions(self):
        wl = SCENARIOS["W1"](seed=3, scale=0.05)
        wl.duration = 0.5
        last_t, first_dirs = 0.0, {}
        for p in wl.packets():
            self.assertGreaterEqual(p.t, last_t)
            last_t = p.t
            first_dirs.setdefault(p.flow.fid, []).append(p.direction)
        for dirs in first_dirs.values():
            if len(dirs) >= 2:
                self.assertNotEqual(dirs[0], dirs[1])

    def test_deterministic(self):
        def sig(seed):
            wl = SCENARIOS["W2"](seed=seed, scale=0.02)
            wl.duration = 0.3
            return [(p.t, p.flow.fid, p.direction) for p in wl.packets()]
        self.assertEqual(sig(5), sig(5))
        self.assertNotEqual(sig(5), sig(6))

    def test_kernel_maps_run_every_scenario(self):
        for name, make in SCENARIOS.items():
            wl = make(seed=1, scale=0.05)
            wl.duration = 0.3
            h = ONCacheHost(lambda n, size: KernelLRUHash(size, 8, "v6.18"),
                            n_cpus=8)
            for p in wl.packets():
                h.process(p)
            for m in h.maps.values():
                m.check_invariants()
            self.assertGreater(h.stats.total_packets, 0, name)
            self.assertEqual(set(h.policy_bits), set(h.policy.table), name)

    def test_daemon_evictions_drop_filter_bits(self):
        wl = SCENARIOS["W2"](seed=1, scale=0.2)
        wl.duration = 0.5
        h = ONCacheHost(lambda n, size: DaemonEvictedHash(size, period=0.01),
                        n_cpus=8, map_sizes={POLICY: 256})
        for p in wl.packets():
            h.process(p)
        self.assertGreater(h.policy.daemon_sweeps, 0)
        self.assertGreater(h.policy.insert_failures, 0)
        self.assertEqual(set(h.policy_bits), set(h.policy.entries))

if __name__ == "__main__":
    unittest.main()
