import csv
import ctypes
import os
import statistics
import struct

from real_lru import (
    _BPF_MAP_CREATE,
    _BPF_MAP_TYPE_LRU_HASH,
    _BPF_PROG_LOAD,
    _BPF_PROG_TEST_RUN,
    _BPF_PROG_TYPE_SCHED_CLS,
    _BPF_PSEUDO_MAP_FD,
    _EXIT,
    _SYS_BPF,
    _TestRunAttr,
    _add_imm,
    _call,
    _insn,
    _mov_imm,
    _mov_reg,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results", "bookkeeping_cost.csv")

_BPF_MAP_UPDATE_ELEM = 2
_BPF_MAP_TYPE_HASH = 1
_HELPER_LOOKUP = 1
_HELPER_KTIME_GET_NS = 5
LOOKUPS_PER_PACKET = 3
REPEAT = 1_000_000
TRIALS = 7
KEY = 1

def _lookup_prefix(map_fd):
    return [
        _insn(0x62, 10, off=-4, imm=KEY),
        _insn(0x18, 1, _BPF_PSEUDO_MAP_FD, imm=map_fd),
        _insn(0),
        _mov_reg(2, 10),
        _add_imm(2, -4),
        _call(_HELPER_LOOKUP),
        _insn(0x55, 0, off=2, imm=0),
        _mov_imm(0, 0),
        _EXIT,
    ]

def lookup_only(map_fd):
    return b"".join(_lookup_prefix(map_fd) + [_mov_imm(0, 1), _EXIT])

def lookup_and_bookkeeping(map_fd):
    return b"".join(_lookup_prefix(map_fd) + [
        _mov_reg(7, 0),
        _call(_HELPER_KTIME_GET_NS),
        _insn(0x79, 1, 7, 0),
        _insn(0x79, 2, 7, 8),
        _mov_reg(3, 0),
        _insn(0x1f, 3, 1),
        _insn(0x1f, 3, 2),
        _insn(0xc7, 3, imm=2),
        _insn(0x0f, 2, 3),
        _insn(0x7b, 7, 0, 0),
        _insn(0x7b, 7, 2, 8),
        _mov_imm(0, 1),
        _EXIT,
    ])

class Bench:
    def __init__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.syscall.restype = ctypes.c_long

    def bpf(self, cmd, attr_bytes):
        buf = ctypes.create_string_buffer(attr_bytes, 128)
        ret = self.libc.syscall(_SYS_BPF, cmd, buf, 128)
        if ret < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return ret

    def make_map(self, map_type):
        fd = self.bpf(_BPF_MAP_CREATE, struct.pack("<IIII", map_type, 4, 16, 4096))
        key = ctypes.c_uint32(KEY)
        value = ctypes.create_string_buffer(16)
        self.bpf(_BPF_MAP_UPDATE_ELEM,
                 struct.pack("<IIQQQ", fd, 0, ctypes.addressof(key),
                             ctypes.addressof(value), 0))
        return fd

    def load(self, insns):
        insn_buf = ctypes.create_string_buffer(insns)
        license_buf = ctypes.create_string_buffer(b"GPL")
        log_buf = ctypes.create_string_buffer(65536)
        attr = struct.pack("<IIQQIIQ", _BPF_PROG_TYPE_SCHED_CLS, len(insns) // 8,
                           ctypes.addressof(insn_buf), ctypes.addressof(license_buf),
                           1, len(log_buf), ctypes.addressof(log_buf))
        try:
            return self.bpf(_BPF_PROG_LOAD, attr)
        except OSError as e:
            raise OSError(e.errno, f"{e.strerror}; verifier log:\n"
                          f"{log_buf.value.decode(errors='replace')}") from None

    def run(self, prog_fd):
        packet = ctypes.create_string_buffer(64)
        attr = _TestRunAttr(prog_fd=prog_fd, data_size_in=64,
                            data_in=ctypes.addressof(packet), repeat=REPEAT)
        if self.libc.syscall(_SYS_BPF, _BPF_PROG_TEST_RUN, ctypes.byref(attr),
                             ctypes.sizeof(attr)) < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        assert attr.retval == 1, "lookup missed: map not populated"
        return attr.duration

def main():
    os.sched_setaffinity(0, {1})
    bench = Bench()
    lru = bench.make_map(_BPF_MAP_TYPE_LRU_HASH)
    hsh = bench.make_map(_BPF_MAP_TYPE_HASH)
    programs = {
        "lru-lookup": bench.load(lookup_only(lru)),
        "hash-lookup": bench.load(lookup_only(hsh)),
        "hash-bookkeeping": bench.load(lookup_and_bookkeeping(hsh)),
        "lru-bookkeeping": bench.load(lookup_and_bookkeeping(lru)),
    }
    for fd in programs.values():
        bench.run(fd)
    samples = {name: [] for name in programs}
    for _ in range(TRIALS):
        for name, fd in programs.items():
            samples[name].append(bench.run(fd))

    med = {name: statistics.median(v) for name, v in samples.items()}
    print(f"kernel {os.uname().release}; {TRIALS} trials x {REPEAT} runs, CPU 1")
    print(f"{'program':<18}{'median ns/run':>14}{'min':>6}{'max':>6}")
    for name, v in samples.items():
        print(f"{name:<18}{med[name]:>14}{min(v):>6}{max(v):>6}")

    hash_cost = med["hash-bookkeeping"] - med["hash-lookup"]
    lru_cost = med["lru-bookkeeping"] - med["lru-lookup"]
    v4_vs_today = med["hash-bookkeeping"] - med["lru-lookup"]
    print(f"\nbookkeeping per lookup: {hash_cost} ns on HASH, {lru_cost} ns on LRU_HASH")
    print(f"V4 lookup vs today's LRU lookup: {v4_vs_today:+} ns per lookup, "
          f"~{LOOKUPS_PER_PACKET * v4_vs_today:+} ns per packet "
          f"({LOOKUPS_PER_PACKET} lookups); simulated budget 96 ns (worst cell)")

    with open(RESULTS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "median_ns_per_run", "min", "max", "trials", "repeat"])
        for name, v in samples.items():
            w.writerow([name, med[name], min(v), max(v), TRIALS, REPEAT])
        w.writerow(["bookkeeping_per_lookup_hash", hash_cost, "", "", "", ""])
        w.writerow(["bookkeeping_per_lookup_lru", lru_cost, "", "", "", ""])
        w.writerow(["v4_minus_lru_lookup_per_packet",
                    LOOKUPS_PER_PACKET * v4_vs_today, "", "", "", ""])
    print(f"Wrote {os.path.normpath(RESULTS)}")

if __name__ == "__main__":
    main()
