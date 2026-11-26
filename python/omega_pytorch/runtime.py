# SPDX-License-Identifier: Apache-2.0
"""Low-level ctypes ABI v2 runtime loader and typed wrappers for libomega_pytorch.so.

Importing this module loads the compiled ``libomega_pytorch.so`` shared object and
verifies ``omega2_ident_torch_omega_unit()`` fail-closed against the pinned source
and compiler SHA-256 digests.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

OMEGA_OK = 0
OMEGA_BAD_ARG = 32
OMEGA_REENTRY = 33
OMEGA_BAD_RT = 34
OMEGA_NO_STACK = 35
OMEGA_CONTEXT_BUSY = 36

PT_OMEGA_MAGIC = 0x4F4D505430303032  # "OMPT0002"
PT_OMEGA_NONE = 0xFFFFFFFF

TENSOR_FLAG_PERSISTENT = 1 << 0
TENSOR_FLAG_SCRATCH = 1 << 1
TENSOR_FLAG_OUTPUT = 1 << 2

TRAP_DESCRIPTIONS: dict[int, tuple[str, str]] = {
    1: ("OMEGA_TRAP_OVERFLOW", "Checked integer overflow"),
    2: ("OMEGA_TRAP_DIV0", "Integer division or remainder by zero"),
    3: ("OMEGA_TRAP_BOUNDS", "Array/slice/layout index out of bounds"),
    4: ("OMEGA_TRAP_LOOP_BOUND", "Static loop bound exceeded"),
    5: ("OMEGA_TRAP_CAST", "Checked narrowing/sign cast out of target range"),
    6: ("OMEGA_TRAP_OOM", "Memory/stack capacity exhaustion"),
    7: ("OMEGA_TRAP_SHIFT", "Shift count >= operand bit-width"),
    8: ("OMEGA_TRAP_RUNTIME", "Runtime invariant failure"),
    9: ("OMEGA_TRAP_REQUIRES", "RM2 requires precondition violated"),
    10: ("OMEGA_TRAP_ENSURES", "RM2 ensures postcondition or loop invariant violated"),
    11: ("OMEGA_TRAP_ARENA_FULL", "Arena capacity exhausted"),
    12: ("OMEGA_TRAP_STALE", "Stale generational handle"),
    13: ("OMEGA_TRAP_POOL_FULL", "Pool allocation exhausted"),
    14: ("OMEGA_TRAP_RETIRED", "Retired resource/slot accessed"),
    32: ("OMEGA_BAD_ARG", "Argument refused (null, misaligned, wrong length, overflow, or disallowed aliasing)"),
    33: ("OMEGA_REENTRY", "Reentrant call on same thread refused"),
    34: ("OMEGA_BAD_RT", "Invalid runtime table entry or trap code"),
    35: ("OMEGA_NO_STACK", "Thread Omega stack allocation failed"),
    36: ("OMEGA_CONTEXT_BUSY", "Context has active device mappings"),
}

EGP3_ERROR_DESCRIPTIONS: dict[int, str] = {
    0: "PASS",
    1: "certificate shorter than 36-byte header",
    2: "invalid EGP3 magic",
    3: "cert_count must equal 1",
    4: "header bounds invalid (width/node_count/roots/trace_count)",
    5: "certificate byte length mismatch",
    6: "trace node index out of bounds",
    7: "invalid or unsupported rule_id (must be 1..18)",
    8: "rule structural precondition mismatch",
    9: "invalid node opcode or bit-width",
    10: "DAG cycle or out-of-bounds child reference",
    11: "root_before and root_after are disconnected in verified union-find",
}


class OmegaTrapError(RuntimeError):
    """Typed exception raised when an ABI v2 Omega call returns a non-zero status."""

    def __init__(self, status: int, fn_name: str = "") -> None:
        self.status = int(status)
        self.fn_name = fn_name
        sym, desc = TRAP_DESCRIPTIONS.get(
            self.status, (f"OMEGA_STATUS_{self.status}", "Unknown Omega ABI v2 status")
        )
        self.symbol = sym
        self.description = desc
        prefix = f"{fn_name}: " if fn_name else ""
        super().__init__(f"{prefix}{sym} (status={self.status}): {desc}")


class Egp3VerificationError(ValueError):
    """Raised when torch_egp3_verify rejects a rewrite proof certificate."""

    def __init__(self, code: int) -> None:
        self.code = int(code)
        self.reason = EGP3_ERROR_DESCRIPTIONS.get(self.code, "unknown EGP3 error")
        super().__init__(f"EGP3 verification refused (code={self.code}): {self.reason}")


@dataclass(frozen=True)
class TensorSpec:
    """Tensor allocation descriptor for static zero-OOM workspace admission."""

    numel: int
    elem_bytes: int = 4
    align_bytes: int = 256
    flags: int = TENSOR_FLAG_SCRATCH


@dataclass(frozen=True)
class WorkspacePlan:
    """Verified static workspace admission result returned by torch_workspace_plan."""

    total_bytes: int
    scratch_bytes: int
    headroom_bytes: int
    n_tensors: int


class _U64Param:
    """Strict unsigned 64-bit integer scalar validator (no silent truncation)."""

    @classmethod
    def from_param(cls, value: int) -> ctypes.c_uint64:
        if type(value) is not int or value < 0 or value > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"omega scalar requires int in 0..2**64-1, got {value!r}")
        return ctypes.c_uint64(value)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def compute_expected_ident(
    unit_source: Optional[Path] = None,
    lock_file: Optional[Path] = None,
) -> Optional[str]:
    """Derive expected omega2_ident_torch_omega_unit string from source + OMEGA_CORE.lock."""
    root = _repo_root()
    src_path = unit_source or (root / "om" / "torch_omega_unit.om")
    lock_path = lock_file or (root / "OMEGA_CORE.lock")
    if not src_path.is_file() or not lock_path.is_file():
        return None
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    omc_sha = None
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OMC_SHA256="):
            omc_sha = line.split("=", 1)[1].strip()
            break
    if not omc_sha:
        return None
    return (
        f"omega-ident 1 unit=torch_omega_unit abi=2 profile=OM-2 "
        f"src={src_sha} omc={omc_sha}"
    )


def find_library_path() -> Path:
    """Locate libomega_pytorch.so via OMEGA_PYTORCH_LIB or standard build paths."""
    env_path = os.environ.get("OMEGA_PYTORCH_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise ImportError(f"OMEGA_PYTORCH_LIB points to missing file: {p}")

    ext = "dylib" if sys.platform == "darwin" else "so"
    pkg_dir = Path(__file__).resolve().parent
    root = _repo_root()
    candidates = [
        pkg_dir / f"libomega_pytorch.{ext}",
        root / "build" / f"libomega_pytorch.{ext}",
        root / "build" / f"libomega_pytorch.{ext}.2",
        root / f"libomega_pytorch.{ext}",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise ImportError(
        f"libomega_pytorch.{ext} not found (searched: {searched}). "
        "Run `sh gate.sh` to build the ABI v2 shared library."
    )


class Egp3CertBuilder:
    """Constructs binary EGP3 single-certificate rewrite proofs for torch_egp3_verify."""

    OP_CONST = 1
    OP_SSA = 2
    OP_ADD = 3
    OP_SUB = 4
    OP_MUL = 5
    OP_FMA = 6
    OP_SHL = 7
    OP_SHR = 8
    OP_AND = 9
    OP_OR = 10
    OP_XOR = 11

    RULE_FMA_FUSE = 1
    RULE_FMA_FUSE_COMM = 2
    RULE_ADD_ZERO = 3
    RULE_ZERO_ADD = 4
    RULE_MUL_ONE = 5
    RULE_MUL_ZERO = 6
    RULE_ADD_COMM = 7
    RULE_MUL_COMM = 8
    RULE_ADD_ASSOC = 9
    RULE_MUL_ASSOC = 10
    RULE_AND_SELF = 11
    RULE_FMA_ZERO_ADD = 12
    RULE_SUB_ZERO = 13
    RULE_SUB_SELF = 14
    RULE_XOR_SELF = 15
    RULE_OR_ZERO = 16
    RULE_SHL_ZERO = 17
    RULE_MUL_POW2_SHL = 18

    def __init__(self, width_bits: int = 32, fn_idx: int = 0, blk_idx: int = 0) -> None:
        if width_bits not in (32, 64):
            raise ValueError(f"EGP3 width_bits must be 32 or 64, got {width_bits}")
        self.width_bits = width_bits
        self.fn_idx = fn_idx
        self.blk_idx = blk_idx
        self._nodes: list[tuple[int, int, int, int, int, int, int, int]] = []
        self._trace: list[tuple[int, int, int]] = []

    def add_const(self, val: int) -> int:
        idx = len(self._nodes)
        lo = val & 0xFFFFFFFF
        hi = (val >> 32) & 0xFFFFFFFF
        self._nodes.append((self.OP_CONST, 0, 0, 0, lo, hi, self.width_bits, 0))
        return idx

    def add_ssa(self, reg_id: int) -> int:
        idx = len(self._nodes)
        self._nodes.append((self.OP_SSA, 0, 0, 0, reg_id & 0xFFFFFFFF, 0, self.width_bits, 0))
        return idx

    def add_op(self, op: int, a: int, b: int, c: int = 0) -> int:
        idx = len(self._nodes)
        self._nodes.append((op, a, b, c, 0, 0, self.width_bits, 0))
        return idx

    def add_step(self, rule_id: int, lhs: int, rhs: int) -> None:
        self._trace.append((rule_id, lhs, rhs))

    def build(self, root_before: int, root_after: int) -> bytes:
        header = struct.pack(
            "<4sIIIIIIII",
            b"EGP3",
            1,
            self.fn_idx,
            self.blk_idx,
            self.width_bits,
            len(self._nodes),
            root_before,
            root_after,
            len(self._trace),
        )
        nodes_b = b"".join(struct.pack("<8I", *n) for n in self._nodes)
        trace_b = b"".join(struct.pack("<3I", *t) for t in self._trace)
        return header + nodes_b + trace_b


def build_fma_egp3_cert(width_bits: int = 32, commuted: bool = False) -> bytes:
    """Build a valid EGP3 certificate proving add(mul(a,b), c) == fma(a,b,c)."""
    b = Egp3CertBuilder(width_bits=width_bits)
    ra = b.add_ssa(0)
    rb = b.add_ssa(1)
    rc = b.add_ssa(2)
    mul_ab = b.add_op(Egp3CertBuilder.OP_MUL, ra, rb)
    if not commuted:
        add_n = b.add_op(Egp3CertBuilder.OP_ADD, mul_ab, rc)
        fma_n = b.add_op(Egp3CertBuilder.OP_FMA, ra, rb, rc)
        b.add_step(Egp3CertBuilder.RULE_FMA_FUSE, add_n, fma_n)
    else:
        add_n = b.add_op(Egp3CertBuilder.OP_ADD, rc, mul_ab)
        fma_n = b.add_op(Egp3CertBuilder.OP_FMA, ra, rb, rc)
        b.add_step(Egp3CertBuilder.RULE_FMA_FUSE_COMM, add_n, fma_n)
    return b.build(root_before=add_n, root_after=fma_n)


class OmegaRuntime:
    """Fail-closed ABI v2 ctypes wrapper around libomega_pytorch.so."""

    def __init__(
        self,
        lib_path: Optional[Path | str] = None,
        expected_ident: Optional[str] = None,
    ) -> None:
        self.lib_path = Path(lib_path) if lib_path is not None else find_library_path()
        self._lib = ctypes.CDLL(str(self.lib_path))

        # Bind identity function first and verify fail-closed before exposing any symbols.
        self._ident_fn = self._lib.omega2_ident_torch_omega_unit
        self._ident_fn.argtypes = []
        self._ident_fn.restype = ctypes.c_char_p

        raw_ident = self._ident_fn()
        if not raw_ident:
            raise ImportError(
                f"omega_pytorch: omega2_ident_torch_omega_unit() returned NULL from {self.lib_path}"
            )
        self._ident = raw_ident.decode("ascii")

        required_prefix = "omega-ident 1 unit=torch_omega_unit abi=2 profile=OM-2 src="
        if not self._ident.startswith(required_prefix):
            raise ImportError(
                f"omega_pytorch: invalid ABI v2 identity string: {self._ident!r}"
            )

        want_ident = expected_ident if expected_ident is not None else compute_expected_ident()
        if want_ident is not None and self._ident != want_ident:
            raise ImportError(
                f"omega_pytorch: ABI v2 identity mismatch (fail-closed)\n"
                f"  loaded:   {self._ident}\n"
                f"  expected: {want_ident}"
            )

        # Bind all 5 ABI v2 exports with exact C signatures.
        res_p = ctypes.POINTER(ctypes.c_uint64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)

        self.raw_egp3_verify = self._lib.omega2_torch_egp3_verify
        self.raw_egp3_verify.argtypes = [res_p, u8_p, _U64Param]
        self.raw_egp3_verify.restype = ctypes.c_uint32

        self.raw_arboris_observe = self._lib.omega2_torch_arboris_observe
        self.raw_arboris_observe.argtypes = [
            res_p, u32_p, _U64Param, u64_p, _U64Param, _U64Param, u32_p, _U64Param
        ]
        self.raw_arboris_observe.restype = ctypes.c_uint32

        self.raw_arboris_predict = self._lib.omega2_torch_arboris_predict
        self.raw_arboris_predict.argtypes = [
            res_p, u32_p, _U64Param, u64_p, _U64Param, u32_p, _U64Param, u32_p
        ]
        self.raw_arboris_predict.restype = ctypes.c_uint32

        self.raw_workspace_plan = self._lib.omega2_torch_workspace_plan
        self.raw_workspace_plan.argtypes = [
            res_p, u64_p, _U64Param, _U64Param, _U64Param, u64_p
        ]
        self.raw_workspace_plan.restype = ctypes.c_uint32

        self.raw_omega_ident = self._lib.omega2_torch_omega_ident
        self.raw_omega_ident.argtypes = [res_p, u64_p]
        self.raw_omega_ident.restype = ctypes.c_uint32

    @property
    def ident(self) -> str:
        return self._ident

    def _check(self, status: int, fn_name: str) -> None:
        if status != OMEGA_OK:
            raise OmegaTrapError(status, fn_name)

    def omega_ident_meta(self) -> dict[str, int]:
        res = ctypes.c_uint64(0)
        meta = (ctypes.c_uint64 * 6)()
        st = self.raw_omega_ident(ctypes.byref(res), meta)
        self._check(st, "omega2_torch_omega_ident")
        return {
            "magic": int(meta[0]),
            "abi_version": int(meta[1]),
            "profile": int(meta[2]),
            "caps": int(meta[3]),
            "egp3_rules": int(meta[4]),
            "export_count": int(meta[5]),
            "result": int(res.value),
        }

    def egp3_verify(self, cert: bytes | bytearray | memoryview) -> int:
        raw = bytes(cert)
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
        res = ctypes.c_uint64(0xDEADBEEFCAFEBABE)
        st = self.raw_egp3_verify(ctypes.byref(res), buf, len(raw))
        self._check(st, "omega2_torch_egp3_verify")
        return int(res.value)

    def egp3_verify_strict(self, cert: bytes | bytearray | memoryview) -> None:
        rc = self.egp3_verify(cert)
        if rc != 0:
            raise Egp3VerificationError(rc)

    def arboris_observe(
        self,
        table: ctypes.Array,
        cfg: Sequence[int] | ctypes.Array,
        prev_eid: int,
        cur_ids: Sequence[int] | ctypes.Array,
    ) -> int:
        cfg_arr = cfg if isinstance(cfg, ctypes.Array) else (ctypes.c_uint64 * len(cfg))(*cfg)
        if isinstance(cur_ids, ctypes.Array):
            cur_arr = cur_ids
            cur_len = len(cur_ids)
        else:
            cur_list = [int(x) for x in cur_ids]
            cur_len = len(cur_list)
            cur_arr = (ctypes.c_uint32 * cur_len)(*cur_list) if cur_len else None

        res = ctypes.c_uint64(0xDEADBEEFCAFEBABE)
        st = self.raw_arboris_observe(
            ctypes.byref(res),
            table,
            len(table),
            cfg_arr,
            len(cfg_arr),
            int(prev_eid),
            cur_arr,
            cur_len,
        )
        self._check(st, "omega2_torch_arboris_observe")
        return int(res.value)

    def arboris_predict(
        self,
        table: ctypes.Array,
        cfg: Sequence[int] | ctypes.Array,
        cur_ids: Sequence[int] | ctypes.Array,
    ) -> list[int]:
        cfg_arr = cfg if isinstance(cfg, ctypes.Array) else (ctypes.c_uint64 * len(cfg))(*cfg)
        if isinstance(cur_ids, ctypes.Array):
            cur_arr = cur_ids
            cur_len = len(cur_ids)
        else:
            cur_list = [int(x) for x in cur_ids]
            cur_len = len(cur_list)
            cur_arr = (ctypes.c_uint32 * cur_len)(*cur_list) if cur_len else None

        pred = (ctypes.c_uint32 * 16)()
        res = ctypes.c_uint64(0xDEADBEEFCAFEBABE)
        st = self.raw_arboris_predict(
            ctypes.byref(res),
            table,
            len(table),
            cfg_arr,
            len(cfg_arr),
            cur_arr,
            cur_len,
            pred,
        )
        self._check(st, "omega2_torch_arboris_predict")
        count = int(res.value)
        return [int(pred[i]) for i in range(count) if int(pred[i]) != PT_OMEGA_NONE]

    def workspace_plan(
        self,
        tensors: Iterable[TensorSpec],
        budget_bytes: int,
    ) -> WorkspacePlan:
        specs = list(tensors)
        n_tensors = len(specs)
        flat: list[int] = []
        for s in specs:
            flat.extend((int(s.numel), int(s.elem_bytes), int(s.align_bytes), int(s.flags)))
        shapes_arr = (ctypes.c_uint64 * len(flat))(*flat) if flat else None
        plan_out = (ctypes.c_uint64 * 4)()
        res = ctypes.c_uint64(0xDEADBEEFCAFEBABE)
        st = self.raw_workspace_plan(
            ctypes.byref(res),
            shapes_arr,
            len(flat),
            n_tensors,
            int(budget_bytes),
            plan_out,
        )
        self._check(st, "omega2_torch_workspace_plan")
        return WorkspacePlan(
            total_bytes=int(plan_out[0]),
            scratch_bytes=int(plan_out[1]),
            headroom_bytes=int(plan_out[2]),
            n_tensors=int(plan_out[3]),
        )


# Fail-closed verification on module import.
DEFAULT_RUNTIME: OmegaRuntime = OmegaRuntime()
OMEGA2_IDENT_TORCH_OMEGA_UNIT: str = DEFAULT_RUNTIME.ident
