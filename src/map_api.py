from dataclasses import dataclass, field
from typing import Hashable, List

BPF_ANY = 0
BPF_NOEXIST = 1
BPF_EXIST = 2

OK = 0
ENOENT = -2
E2BIG = -7
ENOMEM = -12
EEXIST = -17

@dataclass
class UpdateResult:
    """Outcome of one update() call."""

    ret: int
    evicted: List[Hashable] = field(default_factory=list)

def check_flags(exists: bool, flags: int) -> int:
    """Mirror of check_flags() in kernel/bpf/hashtab.c."""
    if exists and flags == BPF_NOEXIST:
        return EEXIST
    if not exists and flags == BPF_EXIST:
        return ENOENT
    return OK
