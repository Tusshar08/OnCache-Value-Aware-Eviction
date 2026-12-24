import bisect
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional

EGRESS = "egress"
INGRESS = "ingress"
TCP = "tcp"
UDP = "udp"

SizeFn = Callable[[random.Random], Optional[int]]

def geometric(mean: float, minimum: int = 1) -> SizeFn:
    """Flow size >= minimum with the given mean."""
    p = 1.0 / (mean - minimum + 1)

    def draw(rng: random.Random) -> int:
        u = 1.0 - rng.random()
        return minimum + int(math.log(u) / math.log(1.0 - p)) if p < 1 else minimum
    return draw

def pareto(alpha: float, minimum: int, cap: int) -> SizeFn:
    """Heavy-tailed flow size, truncated at ``cap``."""
    def draw(rng: random.Random) -> int:
        return min(cap, int(minimum * rng.paretovariate(alpha)))
    return draw

def unbounded() -> SizeFn:
    """Long-lived flow that outlives the run."""
    return lambda rng: None

@dataclass
class FlowClass:
    name: str
    size: SizeFn
    mean_gap: float
    arrival_rate: float = 0.0
    population: int = 0
    udp_fraction: float = 0.0
    egress_fraction: float = 0.5
    local_initiated: float = 0.5
    start: float = 0.0
    end: float = math.inf

@dataclass
class Topology:
    local_pods: int = 50
    remote_hosts: int = 100
    pods_per_host: int = 40
    zipf_s: float = 1.0

    @property
    def remote_pods(self) -> int:
        return self.remote_hosts * self.pods_per_host

class Flow:
    __slots__ = ("fid", "cls", "proto", "local_ip", "remote_ip",
                 "remote_host", "initiator", "size", "sent")

    def __init__(self, fid, cls, proto, local_ip, remote_ip, remote_host,
                 initiator, size):
        self.fid = fid
        self.cls = cls
        self.proto = proto
        self.local_ip = local_ip
        self.remote_ip = remote_ip
        self.remote_host = remote_host
        self.initiator = initiator
        self.size = size
        self.sent = 0

class Packet:
    __slots__ = ("t", "flow", "direction", "fin")

    def __init__(self, t, flow, direction, fin):
        self.t = t
        self.flow = flow
        self.direction = direction
        self.fin = fin

@dataclass
class Workload:
    name: str
    classes: List[FlowClass]
    topology: Topology = field(default_factory=Topology)
    duration: float = 5.0
    seed: int = 0
    ct_timeout: Optional[Dict[str, float]] = None

    def packets(self) -> Iterator[Packet]:
        rng = random.Random(self.seed)
        topo = self.topology
        cdf = _zipf_cdf(topo.remote_pods, topo.zipf_s)

        def remote_pod() -> int:
            return bisect.bisect_left(cdf, rng.random())

        heap = []
        seq = 0
        fid = 0
        for cls in self.classes:
            starts = [rng.uniform(0, cls.mean_gap) for _ in range(cls.population)]
            if cls.arrival_rate > 0:
                t = cls.start
                end = min(cls.end, self.duration)
                while True:
                    t += rng.expovariate(cls.arrival_rate)
                    if t >= end:
                        break
                    starts.append(t)
            for t in starts:
                pod = remote_pod()
                initiator = EGRESS if rng.random() < cls.local_initiated else INGRESS
                proto = UDP if rng.random() < cls.udp_fraction else TCP
                size = cls.size(rng)
                if size is not None:
                    size = max(size, 2)
                flow = Flow(fid, cls, proto,
                            local_ip=rng.randrange(topo.local_pods),
                            remote_ip=pod,
                            remote_host=pod % topo.remote_hosts,
                            initiator=initiator, size=size)
                heap.append((t, seq, flow))
                seq += 1
                fid += 1
        heapq.heapify(heap)

        while heap:
            t, _, flow = heapq.heappop(heap)
            if t >= self.duration:
                break
            if flow.sent == 0:
                direction = flow.initiator
            elif flow.sent == 1:
                direction = INGRESS if flow.initiator == EGRESS else EGRESS
            else:
                direction = (EGRESS if rng.random() < flow.cls.egress_fraction
                             else INGRESS)
            flow.sent += 1
            last = flow.size is not None and flow.sent >= flow.size
            yield Packet(t, flow, direction, last and flow.proto == TCP)
            if not last:
                heapq.heappush(heap, (t + rng.expovariate(1.0 / flow.cls.mean_gap),
                                      seq, flow))
                seq += 1

def _zipf_cdf(n: int, s: float) -> List[float]:
    weights = [1.0 / (k + 1) ** s for k in range(n)]
    total = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf

def _mice(rate, **kw):
    return FlowClass("mice", geometric(6, 2), mean_gap=0.001,
                     arrival_rate=rate, udp_fraction=0.5, **kw)

def _web(rate):
    return FlowClass("web", pareto(1.3, 20, 5000), mean_gap=0.002,
                     arrival_rate=rate)

def _pooled(n, gap=0.1):
    return FlowClass("pooled", unbounded(), mean_gap=gap, population=n)

def _elephants(n):
    return FlowClass("elephant", unbounded(), mean_gap=0.001, population=n)

def w1_steady(seed=0, scale=1.0) -> Workload:
    """Steady mix of short flows, web flows, pooled and bulk connections."""
    return Workload("W1-steady", [
        _mice(8000 * scale), _web(400 * scale),
        _pooled(int(3000 * scale)), _elephants(int(40 * scale)),
    ], seed=seed)

def w2_storm(seed=0, scale=1.0) -> Workload:
    """W1 plus a 1 s health-check/scan storm of 2-packet flows."""
    storm = FlowClass("storm", geometric(2, 2), mean_gap=0.0005,
                      arrival_rate=40000 * scale, start=2.0, end=3.0)
    return Workload("W2-storm", [
        _mice(8000 * scale), _web(400 * scale),
        _pooled(int(3000 * scale)), _elephants(int(40 * scale)), storm,
    ], seed=seed)

def w3_phase(seed=0, scale=1.0) -> Workload:
    """The pooled connections turn over every second (pool recycling).

    Each phase opens 3000 sparse connections (about 10 pps) within 50 ms;
    they live about 1 s and close. Connections of the previous phase have
    built up counts but are dead, which is LFU's failure mode, while the
    short flows keep pushing live connections out of LRU's recency window.
    """
    classes = [_mice(8000 * scale), _web(400 * scale)]
    for phase in range(5):
        classes.append(FlowClass(
            f"pooled-phase{phase}", geometric(10, 8), mean_gap=0.1,
            arrival_rate=60000 * scale, start=float(phase),
            end=phase + 0.05))
    return Workload("W3-phase", classes, seed=seed)

def w4_many_hosts(seed=0, scale=1.0) -> Workload:
    """Large cluster: 2000 remote hosts x 10 pods, flat popularity."""
    topo = Topology(remote_hosts=2000, pods_per_host=10, zipf_s=0.6)
    return Workload("W4-many-hosts", [
        _mice(8000 * scale), _web(400 * scale),
        _pooled(int(3000 * scale)),
    ], topology=topo, seed=seed)

def w5_udp(seed=0, scale=1.0) -> Workload:
    """Sparse long-lived UDP streams with occasional replies.

    The UDP conntrack timeout is scaled from 120 s to 1 s so that, within
    a 5 s run, conntrack forgets flows that sit on the fast path (which
    bypasses conntrack), as it would after 120 s in a real cluster. A
    stream evicted after that must wait for a reply on the slow path
    before it can be re-learned (the rho hypothesis, DESIGN.md §5.2).
    """
    udp = FlowClass("udp-stream", unbounded(), mean_gap=0.1,
                    population=int(3000 * scale), udp_fraction=1.0,
                    egress_fraction=0.8)
    return Workload("W5-udp", [_mice(8000 * scale), _web(400 * scale), udp],
                    seed=seed, ct_timeout={"udp": 1.0})

SCENARIOS: Dict[str, Callable[..., Workload]] = {
    "W1": w1_steady,
    "W2": w2_storm,
    "W3": w3_phase,
    "W4": w4_many_hosts,
    "W5": w5_udp,
}
