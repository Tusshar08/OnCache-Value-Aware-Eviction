"""ONCache per-host datapath model, following tc_prog/tc_prog_kern.c.

Four eBPF programs (paper Table 3) and the maps they use:

    E-Prog  (tc_masq)    veth host side, egress packets  : fast-path lookup
    EI-Prog (tc_init_e)  host NIC egress, slow-path pkts : learn egress caches
    I-Prog  (tc_restore) host NIC ingress                : fast-path lookup
    II-Prog (tc_init_in) veth container side, slow path  : learn ingress side

Dynamic maps (evicting): policy_cache (filter, keyed by flow),
egressip_cache (remote pod IP -> host IP) and egress_cache (host IP ->
outer headers). ingress_cache and devmap are filled by the daemon from the
pod list and never evict, so they are plain sets here. ingress_cache's MAC
fields are only valid after II-Prog has seen one packet for that local pod
("pod ready").

Marks carried in the inner IP TOS byte:
    miss (0x4)  set by E-Prog / I-Prog when they give up on the fast path
    est  (0x8)  set by Antrea's OVS flows (set_ovs.sh) when conntrack says
                the flow is established, i.e. both directions were seen.
EI-Prog / II-Prog only learn from packets carrying both marks.

The fast path bypasses conntrack (paper Appendix D), so conntrack only
sees slow-path packets, and its entry can time out while a flow is on the
fast path.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from cost_model import DEFAULT_COST, CostModel
from map_api import EEXIST, OK
from workload import EGRESS, INGRESS, TCP

POLICY = "policy_cache"
EGRESSIP = "egressip_cache"
EGRESS_HDR = "egress_cache"

CODE_MAP_SIZES = {POLICY: 4096, EGRESSIP: 4096, EGRESS_HDR: 1024}

CT_TIMEOUT = {TCP: 432000.0, "udp": 120.0}

MapFactory = Callable[[str, int], object]

@dataclass
class ValueHints:
    """What the datapath tells value-aware maps (ignored by LRU maps)."""

    use_omega: bool = True
    use_rho: bool = True
    udp_rho: float = 2.0

@dataclass
class ClassStats:
    packets: int = 0
    fast: int = 0
    cost_ns: float = 0.0

@dataclass
class HostStats:
    packets: Dict[str, int] = field(default_factory=lambda: {EGRESS: 0, INGRESS: 0})
    fast: Dict[str, int] = field(default_factory=lambda: {EGRESS: 0, INGRESS: 0})
    cost_ns: float = 0.0
    learn_packets: int = 0
    per_class: Dict[str, ClassStats] = field(default_factory=dict)

    @property
    def total_packets(self) -> int:
        return self.packets[EGRESS] + self.packets[INGRESS]

    @property
    def fast_fraction(self) -> float:
        total = self.total_packets
        return (self.fast[EGRESS] + self.fast[INGRESS]) / total if total else 0.0

class _Conntrack:
    __slots__ = ("seen", "last")

    def __init__(self):
        self.seen = set()
        self.last = 0.0

class ONCacheHost:
    def __init__(self, make_map: MapFactory, n_cpus: int = 8,
                 map_sizes: Optional[Dict[str, int]] = None,
                 cost: CostModel = DEFAULT_COST,
                 hints: ValueHints = ValueHints(),
                 delete_on_fin: bool = False,
                 ct_timeout: Optional[Dict[str, float]] = None):
        sizes = dict(CODE_MAP_SIZES)
        sizes.update(map_sizes or {})
        self.maps = {name: make_map(name, size) for name, size in sizes.items()}
        self.policy = self.maps[POLICY]
        self.egressip = self.maps[EGRESSIP]
        self.egress_hdr = self.maps[EGRESS_HDR]

        self.n_cpus = n_cpus
        self.cost = cost
        self.hints = hints
        self.delete_on_fin = delete_on_fin
        self.ct_timeout = dict(CT_TIMEOUT)
        self.ct_timeout.update(ct_timeout or {})

        self.policy_bits: Dict[int, list] = {}
        self.pods_ready = set()
        self.conntrack: Dict[int, _Conntrack] = {}

        self.delta = {d: cost.miss_penalty_ns(d) for d in (EGRESS, INGRESS)}
        self.fast_ns = {d: cost.fast_ns(d) for d in (EGRESS, INGRESS)}
        self.slow_ns = {d: cost.slow_ns(d) for d in (EGRESS, INGRESS)}
        mean_delta = (self.delta[EGRESS] + self.delta[INGRESS]) / 2
        self.policy_rho = (self.delta[EGRESS] + self.delta[INGRESS]) / mean_delta

        self.stats = HostStats()

    def process(self, pkt) -> bool:
        """Run one packet through the datapath; returns True on fast path."""
        flow = pkt.flow
        d = pkt.direction
        if d == EGRESS:
            cpu = (flow.fid * 2654435761) % self.n_cpus
            fast = self._egress(pkt, flow, cpu)
        else:
            cpu = (flow.fid * 40503 + 7) % self.n_cpus
            fast = self._ingress(pkt, flow, cpu)

        cost = self.fast_ns[d] if fast else self.slow_ns[d]
        st = self.stats
        st.packets[d] += 1
        st.cost_ns += cost
        cs = st.per_class.get(flow.cls.name)
        if cs is None:
            cs = st.per_class[flow.cls.name] = ClassStats()
        cs.packets += 1
        cs.cost_ns += cost
        if fast:
            st.fast[d] += 1
            cs.fast += 1

        if pkt.fin:
            if self.delete_on_fin and self.policy.delete(flow.fid):
                self.policy_bits.pop(flow.fid, None)
            self.conntrack.pop(flow.fid, None)
        return fast

    def _weight(self, d: str) -> float:
        return self.delta[d] if self.hints.use_omega else 1.0

    def _rho_policy(self, flow) -> float:
        if not self.hints.use_rho:
            return 1.0
        rho = self.policy_rho
        return rho * self.hints.udp_rho if flow.proto != TCP else rho

    def _conntrack_est(self, flow, d: str, now: float) -> bool:
        """Slow-path packet through OVS conntrack; returns the est mark."""
        ct = self.conntrack.get(flow.fid)
        if ct is None or now - ct.last > self.ct_timeout[flow.proto]:
            ct = self.conntrack[flow.fid] = _Conntrack()
        ct.seen.add(d)
        ct.last = now
        return len(ct.seen) == 2

    def _drop_policy_evictions(self, res) -> None:
        for key in res.evicted:
            self.policy_bits.pop(key, None)

    def _egress(self, pkt, flow, cpu) -> bool:
        now, w = pkt.t, self._weight(EGRESS)

        marked = True
        if self.policy.lookup(flow.fid, now, cpu, w):
            bits = self.policy_bits[flow.fid]
            if bits[0] and bits[1]:
                if (self.egressip.lookup(flow.remote_ip, now, cpu, w)
                        and self.egress_hdr.lookup(flow.remote_host, now, cpu, w)):
                    if flow.local_ip in self.pods_ready:
                        return True
                    marked = False

        est = self._conntrack_est(flow, EGRESS, now)
        if not (marked and est):
            return False

        self.stats.learn_packets += 1
        res = self.policy.update(flow.fid, now, cpu, weight=w,
                                 recovery=self._rho_policy(flow))
        self._drop_policy_evictions(res)
        if res.ret == OK:
            self.policy_bits[flow.fid] = [1, 0]
        elif res.ret == EEXIST and self.policy.lookup(flow.fid, now, cpu, w):
            self.policy_bits[flow.fid][0] = 1

        self.egress_hdr.update(flow.remote_host, now, cpu, weight=w)
        self.egressip.update(flow.remote_ip, now, cpu, weight=w)
        return False

    def _ingress(self, pkt, flow, cpu) -> bool:
        now, w = pkt.t, self._weight(INGRESS)

        marked = True
        if self.policy.lookup(flow.fid, now, cpu, w):
            bits = self.policy_bits[flow.fid]
            if bits[0] and bits[1] and flow.local_ip in self.pods_ready:
                if self.egressip.lookup(flow.remote_ip, now, cpu, w):
                    return True
                marked = False

        est = self._conntrack_est(flow, INGRESS, now)
        if not (marked and est):
            return False

        self.stats.learn_packets += 1
        self.pods_ready.add(flow.local_ip)
        res = self.policy.update(flow.fid, now, cpu, weight=w,
                                 recovery=self._rho_policy(flow))
        self._drop_policy_evictions(res)
        if res.ret == OK:
            self.policy_bits[flow.fid] = [0, 1]
        elif res.ret == EEXIST and self.policy.lookup(flow.fid, now, cpu, w):
            self.policy_bits[flow.fid][1] = 1
        return False

    def map_counters(self) -> Dict[str, Dict[str, int]]:
        return {name: {"evictions": m.evictions, "resident": len(m),
                       "insert_failures": m.insert_failures}
                for name, m in self.maps.items()}

def run(workload, make_map: MapFactory, **host_kwargs) -> ONCacheHost:
    host = ONCacheHost(make_map, **host_kwargs)
    for pkt in workload.packets():
        host.process(pkt)
    return host
