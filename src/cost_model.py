"""Per-packet processing cost model calibrated on Table 2 of the ONCache paper.

Table 2 (NSDI'25, p. 4) gives the per-packet kernel processing time in ns,
measured on Antrea v1.9.0, kernel 5.14, CloudLab c6525-100g, with a stated
measurement error of about 200 ns.

A packet that hits every ONCache cache costs the "Ours" column. A packet
that misses any cache is passed to the fallback overlay (Antrea), so it
costs the "Antrea" column plus the eBPF work ONCache already did before
giving up (``miss_lookup_ns``; not reported in the paper, so it is a
sensitivity parameter, default 0).
"""

from dataclasses import dataclass

EGRESS = "egress"
INGRESS = "ingress"

TABLE2_SUM_NS = {
    EGRESS: {"antrea": 7479, "cilium": 7483, "bare_metal": 4900,
             "oncache": 5491},
    INGRESS: {"antrea": 7869, "cilium": 7683, "bare_metal": 5332,
              "oncache": 5315},
}

TABLE2_ANTREA_EXTRA_NS = {
    EGRESS: {"veth_ns_traversing": 562, "ovs_conntrack": 872,
             "ovs_flow_matching": 354, "ovs_action_execution": 92,
             "vxlan_conntrack": 0, "vxlan_netfilter": 667,
             "vxlan_routing": 50, "vxlan_others": 319},
    INGRESS: {"veth_ns_traversing": 400, "ovs_conntrack": 758,
              "ovs_flow_matching": 308, "ovs_action_execution": 66,
              "vxlan_conntrack": 0, "vxlan_netfilter": 466,
              "vxlan_routing": 294, "vxlan_others": 619},
}

TABLE2_ERROR_NS = 200

@dataclass(frozen=True)
class CostModel:
    """Cost of one packet on the ONCache fast path vs. the fallback path."""

    miss_lookup_ns: float = 0.0
    init_ns: float = 0.0

    def fast_ns(self, direction: str) -> float:
        return TABLE2_SUM_NS[direction]["oncache"]

    def slow_ns(self, direction: str) -> float:
        return TABLE2_SUM_NS[direction]["antrea"] + self.miss_lookup_ns

    def miss_penalty_ns(self, direction: str) -> float:
        """Delta_d: processing a single cache hit saves, in ns."""
        return self.slow_ns(direction) - self.fast_ns(direction)

DEFAULT_COST = CostModel()
