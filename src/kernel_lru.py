"""Faithful model of the Linux BPF_MAP_TYPE_LRU_HASH eviction machinery.

ONCache's caches are BPF_MAP_TYPE_LRU_HASH maps created without
BPF_F_NO_COMMON_LRU, i.e. the "common LRU" in kernel/bpf/bpf_lru_list.c.
That is NOT textbook LRU:

  * Lookups never reorder anything; they only set a per-node ``ref`` bit.
  * Nodes live on a global ACTIVE / INACTIVE / FREE list plus, per CPU, a
    local FREE list and a local PENDING list (newly inserted nodes).
  * When a CPU's local free list is empty, it flushes its pending nodes to
    the global lists, rotates the lists (second-chance on the ref bit) and
    grabs ``target_free`` free nodes at once -- evicting a whole batch from
    the inactive tail if the global free list cannot supply them.
  * ``target_free`` is 128 in v5.14 (the paper's kernel). Kernels that carry
    "bpf: Adjust free target to avoid global starvation of LRU map" (present
    in v6.18) use clamp(max_entries / ncpus / 2, 1, 128).
  * An update() always pops a free node *before* checking whether the key
    exists, so even an update that fails with -EEXIST (ONCache uses
    BPF_NOEXIST) can trigger evictions.
  * Free nodes parked on other CPUs' local lists are invisible to the
    current CPU, so the map can evict before it holds max_entries keys.

This file ports the relevant functions nearly line by line; function names
match the kernel source (v6.18) so the two can be read side by side.
Only the common-LRU flavour is modelled because that is what ONCache uses.
"""

from typing import Dict, Hashable, Iterator, List, Optional

from map_api import (
    BPF_NOEXIST,
    ENOMEM,
    OK,
    UpdateResult,
    check_flags,
)

LOCAL_FREE_TARGET = 128
LOCAL_NR_SCANS = LOCAL_FREE_TARGET

ACTIVE = "active"
INACTIVE = "inactive"
FREE = "free"
LOCAL_FREE = "local_free"
LOCAL_PENDING = "local_pending"

class _Node:
    __slots__ = ("prev", "next", "owner", "type", "ref", "key", "cpu")

    def __init__(self):
        self.prev = self
        self.next = self
        self.owner = None
        self.type = FREE
        self.ref = False
        self.key = None
        self.cpu = 0

class _List:
    """Circular doubly linked list with a sentinel, like struct list_head.

    ``head.next`` is the first entry (most recently list_add()-ed) and
    ``head.prev`` is the tail (oldest).
    """

    __slots__ = ("head", "count")

    def __init__(self):
        self.head = _Node()
        self.count = 0

    def empty(self) -> bool:
        return self.head.next is self.head

    def first(self) -> Optional[_Node]:
        return None if self.empty() else self.head.next

    def add(self, node: _Node) -> None:
        """list_add(): insert right after the sentinel."""
        first = self.head.next
        node.prev = self.head
        node.next = first
        first.prev = node
        self.head.next = node
        node.owner = self
        self.count += 1

    def reverse_safe(self) -> Iterator[_Node]:
        """list_for_each_entry_safe_reverse(): tail to head."""
        cur = self.head.prev
        while cur is not self.head:
            nxt = cur.prev
            yield cur
            cur = nxt

    def forward_safe(self) -> Iterator[_Node]:
        """list_for_each_entry_safe(): head to tail."""
        cur = self.head.next
        while cur is not self.head:
            nxt = cur.next
            yield cur
            cur = nxt

def _list_del(node: _Node) -> None:
    node.prev.next = node.next
    node.next.prev = node.prev
    node.owner.count -= 1
    node.prev = node.next = node
    node.owner = None

def _list_move(node: _Node, dst: _List) -> None:
    if node.owner is not None:
        _list_del(node)
    dst.add(node)

def kernel_target_free(max_entries: int, n_cpus: int, kernel: str) -> int:
    """Number of nodes a CPU pulls into its local free list per refill."""
    if kernel == "v5.14":
        return LOCAL_FREE_TARGET
    if kernel == "v6.18":
        return max(1, min((max_entries // n_cpus) // 2, LOCAL_FREE_TARGET))
    raise ValueError(f"Unknown kernel model {kernel!r}")

class KernelLRUHash:
    """BPF_MAP_TYPE_LRU_HASH (common LRU) as seen from BPF programs."""

    def __init__(self, max_entries: int, n_cpus: int = 1,
                 kernel: str = "v6.18"):
        if max_entries <= 0 or n_cpus <= 0:
            raise ValueError("max_entries and n_cpus must be positive")

        self.capacity = max_entries
        self.n_cpus = n_cpus
        self.kernel = kernel
        self.nr_scans = LOCAL_NR_SCANS
        self.target_free = kernel_target_free(max_entries, n_cpus, kernel)

        self.lists = {ACTIVE: _List(), INACTIVE: _List(), FREE: _List()}
        self.local_free = [_List() for _ in range(n_cpus)]
        self.local_pending = [_List() for _ in range(n_cpus)]
        self.next_steal = list(range(n_cpus))
        self.next_inactive_rotation = self.lists[INACTIVE].head

        self.table: Dict[Hashable, _Node] = {}

        for _ in range(max_entries):
            self.lists[FREE].add(_Node())

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.insert_failures = 0
        self._evicted: List[Hashable] = []

    def lookup(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               weight: float = 1.0) -> bool:
        """bpf_map_lookup_elem() from a BPF program: sets the ref bit."""
        node = self.table.get(key)
        if node is None:
            self.misses += 1
            return False
        node.ref = True
        self.hits += 1
        return True

    def update(self, key: Hashable, now: float = 0.0, cpu: int = 0,
               flags: int = BPF_NOEXIST, weight: float = 1.0,
               recovery: float = 1.0) -> UpdateResult:
        """htab_lru_map_update_elem()."""
        self._evicted = []

        node = self._pop_free(cpu)
        if node is None:
            self.insert_failures += 1
            return UpdateResult(ENOMEM, self._evicted)

        old = self.table.get(key)
        ret = check_flags(old is not None, flags)
        if ret != OK:
            self._push_free(node)
            return UpdateResult(ret, self._evicted)

        node.key = key
        self.table[key] = node
        if old is not None:
            node.ref = True
            self._push_free(old)
        return UpdateResult(OK, self._evicted)

    def delete(self, key: Hashable) -> bool:
        node = self.table.pop(key, None)
        if node is None:
            return False
        self._push_free(node)
        return True

    def peek(self, key: Hashable) -> bool:
        """Membership test with no side effects (user-space style)."""
        return key in self.table

    def __contains__(self, key: Hashable) -> bool:
        return key in self.table

    def __len__(self) -> int:
        return len(self.table)

    def _del_from_htab(self, node: _Node) -> bool:
        if self.table.get(node.key) is not node:
            return False
        del self.table[node.key]
        self._evicted.append(node.key)
        self.evictions += 1
        return True

    def _move_to_free(self, node: _Node, free_list: _List,
                      tgt_free_type: str) -> None:
        """__bpf_lru_node_move_to_free()"""
        if node is self.next_inactive_rotation:
            self.next_inactive_rotation = node.prev
        node.type = tgt_free_type
        _list_move(node, free_list)

    def _move_in(self, node: _Node, tgt_type: str) -> None:
        """__bpf_lru_node_move_in(): local list -> global list."""
        node.type = tgt_type
        node.ref = False
        _list_move(node, self.lists[tgt_type])

    def _move(self, node: _Node, tgt_type: str) -> None:
        """__bpf_lru_node_move(): within/between global lists."""
        node.type = tgt_type
        node.ref = False
        if node is self.next_inactive_rotation:
            self.next_inactive_rotation = node.prev
        _list_move(node, self.lists[tgt_type])

    def _inactive_low(self) -> bool:
        return self.lists[INACTIVE].count < self.lists[ACTIVE].count

    def _rotate_active(self) -> None:
        active = self.lists[ACTIVE]
        first_node = active.first()
        i = 0
        for node in active.reverse_safe():
            if node.ref:
                self._move(node, ACTIVE)
            else:
                self._move(node, INACTIVE)
            i += 1
            if i == self.nr_scans or node is first_node:
                break

    def _rotate_inactive(self) -> None:
        inactive = self.lists[INACTIVE]
        if inactive.empty():
            return

        last = self.next_inactive_rotation.next
        if last is inactive.head:
            last = last.next

        cur = self.next_inactive_rotation
        nxt = inactive.head
        i = 0
        while i < self.nr_scans:
            if cur is inactive.head:
                cur = cur.prev
                continue
            nxt = cur.prev
            if cur.ref:
                self._move(cur, ACTIVE)
            if cur is last:
                break
            cur = nxt
            i += 1

        self.next_inactive_rotation = nxt

    def _shrink_inactive(self, tgt_nshrink: int, free_list: _List,
                         tgt_free_type: str) -> int:
        nshrinked = 0
        i = 0
        for node in self.lists[INACTIVE].reverse_safe():
            if node.ref:
                self._move(node, ACTIVE)
            elif self._del_from_htab(node):
                self._move_to_free(node, free_list, tgt_free_type)
                nshrinked += 1
                if nshrinked == tgt_nshrink:
                    break
            i += 1
            if i == self.nr_scans:
                break
        return nshrinked

    def _rotate(self) -> None:
        if self._inactive_low():
            self._rotate_active()
        self._rotate_inactive()

    def _shrink(self, tgt_nshrink: int, free_list: _List,
                tgt_free_type: str) -> int:
        nshrinked = self._shrink_inactive(tgt_nshrink, free_list,
                                          tgt_free_type)
        if nshrinked:
            return nshrinked

        if not self.lists[INACTIVE].empty():
            force_list = self.lists[INACTIVE]
        else:
            force_list = self.lists[ACTIVE]
        for node in force_list.reverse_safe():
            if self._del_from_htab(node):
                self._move_to_free(node, free_list, tgt_free_type)
                return 1
        return 0

    def _local_list_flush(self, cpu: int) -> None:
        for node in self.local_pending[cpu].reverse_safe():
            self._move_in(node, ACTIVE if node.ref else INACTIVE)

    def _pop_free_to_local(self, cpu: int) -> None:
        """bpf_lru_list_pop_free_to_local()"""
        self._local_list_flush(cpu)
        self._rotate()

        local_free = self.local_free[cpu]
        nfree = 0
        for node in self.lists[FREE].forward_safe():
            self._move_to_free(node, local_free, LOCAL_FREE)
            nfree += 1
            if nfree == self.target_free:
                break

        if nfree < self.target_free:
            self._shrink(self.target_free - nfree, local_free, LOCAL_FREE)

    def _add_pending(self, cpu: int, node: _Node) -> None:
        node.cpu = cpu
        node.type = LOCAL_PENDING
        node.ref = False
        _list_move(node, self.local_pending[cpu])

    def _local_pop_free(self, cpu: int) -> Optional[_Node]:
        node = self.local_free[cpu].first()
        if node is not None:
            _list_del(node)
        return node

    def _local_pop_pending(self, cpu: int) -> Optional[_Node]:
        for force in (False, True):
            for node in self.local_pending[cpu].reverse_safe():
                if (not node.ref or force) and self._del_from_htab(node):
                    _list_del(node)
                    return node
        return None

    def _pop_free(self, cpu: int) -> Optional[_Node]:
        """bpf_common_lru_pop_free()"""
        node = self._local_pop_free(cpu)
        if node is None:
            self._pop_free_to_local(cpu)
            node = self._local_pop_free(cpu)

        if node is not None:
            self._add_pending(cpu, node)
            return node

        first_steal = self.next_steal[cpu]
        steal = first_steal
        while True:
            node = self._local_pop_free(steal)
            if node is None:
                node = self._local_pop_pending(steal)
            steal = (steal + 1) % self.n_cpus
            if node is not None or steal == first_steal:
                break
        self.next_steal[cpu] = steal

        if node is not None:
            self._add_pending(cpu, node)
        return node

    def _push_free(self, node: _Node) -> None:
        """bpf_common_lru_push_free()"""
        if node.type == LOCAL_PENDING:
            node.type = LOCAL_FREE
            node.ref = False
            _list_move(node, self.local_free[node.cpu])
            return
        self._move(node, FREE)

    def parked_free_nodes(self) -> int:
        """Free nodes stranded on per-CPU local free lists."""
        return sum(lst.count for lst in self.local_free)

    def check_invariants(self) -> None:
        total = (sum(self.lists[t].count for t in (ACTIVE, INACTIVE, FREE))
                 + sum(lst.count for lst in self.local_free)
                 + sum(lst.count for lst in self.local_pending))
        assert total == self.capacity, (total, self.capacity)
        for key, node in self.table.items():
            assert node.key == key
            assert node.type in (ACTIVE, INACTIVE, LOCAL_PENDING), node.type
