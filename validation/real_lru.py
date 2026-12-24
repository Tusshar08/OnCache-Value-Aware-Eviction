import ctypes
import os
import struct

OP_LOOKUP = 0
OP_DELETE = 9

_SYS_BPF = 321
_BPF_MAP_CREATE = 0
_BPF_MAP_GET_NEXT_KEY = 4
_BPF_PROG_LOAD = 5
_BPF_PROG_TEST_RUN = 10
_BPF_MAP_TYPE_LRU_HASH = 9
_BPF_PROG_TYPE_SCHED_CLS = 3
_BPF_PSEUDO_MAP_FD = 1

_R0, _R1, _R2, _R3, _R4 = 0, 1, 2, 3, 4
_R6, _R7, _R8, _R10 = 6, 7, 8, 10

def _insn(code, dst=0, src=0, off=0, imm=0):
    return struct.pack("<BBhi", code, (src << 4) | dst, off, imm)

def _mov_reg(dst, src):
    return _insn(0xbf, dst, src)

def _mov_imm(dst, imm):
    return _insn(0xb7, dst, imm=imm)

def _add_imm(dst, imm):
    return _insn(0x07, dst, imm=imm)

def _load_w(dst, src, off):
    return _insn(0x61, dst, src, off)

def _call(helper):
    return _insn(0x85, imm=helper)

_EXIT = _insn(0x95)
_HELPER_LOOKUP, _HELPER_UPDATE, _HELPER_DELETE = 1, 2, 3

def _program(map_fd):
    return b"".join([
        _mov_reg(_R6, _R1),
        _load_w(_R2, _R6, 76),
        _load_w(_R3, _R6, 80),
        _mov_reg(_R4, _R2),
        _add_imm(_R4, 8),
        _insn(0x2d, _R4, _R3, off=22),
        _load_w(_R7, _R2, 0),
        _load_w(_R8, _R2, 4),
        _insn(0x63, _R10, _R7, off=-4),
        _insn(0x62, _R10, off=-8, imm=0),
        _insn(0x18, _R1, _BPF_PSEUDO_MAP_FD, imm=map_fd),
        _insn(0),
        _mov_reg(_R2, _R10),
        _add_imm(_R2, -4),
        _insn(0x55, _R8, off=4, imm=OP_LOOKUP),
        _call(_HELPER_LOOKUP),
        _insn(0x15, _R0, off=1, imm=0),
        _mov_imm(_R0, 1),
        _EXIT,
        _insn(0x55, _R8, off=2, imm=OP_DELETE),
        _call(_HELPER_DELETE),
        _EXIT,
        _mov_reg(_R3, _R10),
        _add_imm(_R3, -8),
        _mov_reg(_R4, _R8),
        _add_imm(_R4, -1),
        _call(_HELPER_UPDATE),
        _EXIT,
        _mov_imm(_R0, -1),
        _EXIT,
    ])

class _TestRunAttr(ctypes.Structure):
    _fields_ = [("prog_fd", ctypes.c_uint32),
                ("retval", ctypes.c_uint32),
                ("data_size_in", ctypes.c_uint32),
                ("data_size_out", ctypes.c_uint32),
                ("data_in", ctypes.c_uint64),
                ("data_out", ctypes.c_uint64),
                ("repeat", ctypes.c_uint32),
                ("duration", ctypes.c_uint32),
                ("_pad", ctypes.c_uint8 * 88)]

class RealLRUMap:
    """One real LRU map plus the program that operates on it."""

    def __init__(self, max_entries: int):
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.syscall.restype = ctypes.c_long

        attr = struct.pack("<IIII", _BPF_MAP_TYPE_LRU_HASH, 4, 4, max_entries)
        self.map_fd = self._bpf(_BPF_MAP_CREATE, attr)

        insns = _program(self.map_fd)
        insn_buf = ctypes.create_string_buffer(insns)
        license_buf = ctypes.create_string_buffer(b"GPL")
        log_buf = ctypes.create_string_buffer(65536)
        attr = struct.pack("<IIQQIIQ", _BPF_PROG_TYPE_SCHED_CLS, len(insns) // 8,
                           ctypes.addressof(insn_buf),
                           ctypes.addressof(license_buf), 1, len(log_buf),
                           ctypes.addressof(log_buf))
        try:
            self.prog_fd = self._bpf(_BPF_PROG_LOAD, attr)
        except OSError as e:
            raise OSError(e.errno, f"{e.strerror}; verifier log:\n"
                          f"{log_buf.value.decode(errors='replace')}") from None

        self._packet = ctypes.create_string_buffer(64)
        self._run = _TestRunAttr(prog_fd=self.prog_fd, data_size_in=64,
                                 data_in=ctypes.addressof(self._packet), repeat=1)
        self._run_ptr = ctypes.byref(self._run)
        self._run_size = ctypes.sizeof(self._run)
        self._cpu = None

    def _bpf(self, cmd, attr_bytes):
        buf = ctypes.create_string_buffer(attr_bytes, 128)
        ret = self._libc.syscall(_SYS_BPF, cmd, buf, 128)
        if ret < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return ret

    def _exec(self, cpu: int, op: int, key: int) -> int:
        if cpu != self._cpu:
            os.sched_setaffinity(0, {cpu})
            self._cpu = cpu
        struct.pack_into("<II", self._packet, 0, key, op)
        ret = self._libc.syscall(_SYS_BPF, _BPF_PROG_TEST_RUN, self._run_ptr,
                                 self._run_size)
        if ret < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        retval = self._run.retval
        return retval - (1 << 32) if retval >= (1 << 31) else retval

    def lookup(self, key: int, cpu: int) -> bool:
        return self._exec(cpu, OP_LOOKUP, key) == 1

    def update(self, key: int, cpu: int, flags: int) -> int:
        return self._exec(cpu, flags + 1, key)

    def delete(self, key: int, cpu: int) -> int:
        return self._exec(cpu, OP_DELETE, key)

    def keys(self) -> set:
        found = set()
        key = ctypes.c_uint32(0)
        next_key = ctypes.c_uint32(0)
        first = True
        while True:
            attr = struct.pack("<IIQQ", self.map_fd, 0,
                               0 if first else ctypes.addressof(key),
                               ctypes.addressof(next_key))
            try:
                self._bpf(_BPF_MAP_GET_NEXT_KEY, attr)
            except OSError:
                return found
            found.add(next_key.value)
            key.value = next_key.value
            first = False

    def close(self) -> None:
        os.close(self.prog_fd)
        os.close(self.map_fd)
