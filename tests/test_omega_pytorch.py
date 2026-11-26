# SPDX-License-Identifier: Apache-2.0
"""Live ctypes + backend verification suite for omega-pytorch."""

from __future__ import annotations

import ctypes
import operator
import struct
import sys

import omega_pytorch as om
from omega_pytorch.runtime import (
    DEFAULT_RUNTIME,
    OMEGA_BAD_ARG,
    PT_OMEGA_MAGIC,
    TENSOR_FLAG_OUTPUT,
    TENSOR_FLAG_PERSISTENT,
    TENSOR_FLAG_SCRATCH,
    Egp3CertBuilder,
    Egp3VerificationError,
    OmegaRuntime,
    OmegaTrapError,
    TensorSpec,
    build_fma_egp3_cert,
)


def test_identity_and_fail_closed() -> None:
    ident = DEFAULT_RUNTIME.ident
    assert ident == om.OMEGA2_IDENT_TORCH_OMEGA_UNIT
    assert "unit=torch_omega_unit abi=2 profile=OM-2 src=" in ident

    meta = DEFAULT_RUNTIME.omega_ident_meta()
    assert meta["magic"] == PT_OMEGA_MAGIC
    assert meta["abi_version"] == 2
    assert meta["profile"] == 2
    assert meta["caps"] == 7
    assert meta["egp3_rules"] == 18
    assert meta["export_count"] == 5

    # Negative control: mismatched expected identity MUST raise ImportError
    raised = False
    try:
        OmegaRuntime(
            lib_path=DEFAULT_RUNTIME.lib_path,
            expected_ident=ident.replace("profile=OM-2", "profile=OM-9"),
        )
    except ImportError:
        raised = True
    assert raised, "tampered expected_ident did not raise ImportError"


def test_egp3_valid_and_tampered() -> None:
    # 1. Valid FMA fusion cert: add(mul(a,b), c) == fma(a,b,c)
    cert = build_fma_egp3_cert(width_bits=32, commuted=False)
    assert len(cert) == 240
    assert DEFAULT_RUNTIME.egp3_verify(cert) == 0
    DEFAULT_RUNTIME.egp3_verify_strict(cert)

    # 2. Valid commuted FMA fusion cert: add(c, mul(a,b)) == fma(a,b,c)
    cert_comm = build_fma_egp3_cert(width_bits=64, commuted=True)
    assert DEFAULT_RUNTIME.egp3_verify(cert_comm) == 0

    # 3. Valid algebraic simplification: mul(x, 8) == shl(x, 3) (Rule 18)
    b = Egp3CertBuilder(width_bits=64)
    rx = b.add_ssa(0)
    c8 = b.add_const(8)
    c3 = b.add_const(3)
    m = b.add_op(Egp3CertBuilder.OP_MUL, rx, c8)
    s = b.add_op(Egp3CertBuilder.OP_SHL, rx, c3)
    b.add_step(Egp3CertBuilder.RULE_MUL_POW2_SHL, m, s)
    assert DEFAULT_RUNTIME.egp3_verify(b.build(m, s)) == 0

    # 4. Negative control: corrupted operand -> code 8
    tampered = bytearray(cert)
    tampered[36 + 5 * 32 + 12] ^= 1
    assert DEFAULT_RUNTIME.egp3_verify(tampered) == 8
    caught_egp3 = False
    try:
        DEFAULT_RUNTIME.egp3_verify_strict(tampered)
    except Egp3VerificationError as exc:
        caught_egp3 = exc.code == 8
    assert caught_egp3

    # 5. Negative control: invalid rule_id=19 -> code 7
    bad_rule = bytearray(cert)
    struct.pack_into("<I", bad_rule, 228, 19)
    assert DEFAULT_RUNTIME.egp3_verify(bad_rule) == 7

    # 6. Negative control: disconnected roots (0 vs 1) -> code 11
    disconn = bytearray(cert)
    struct.pack_into("<II", disconn, 24, 0, 1)
    assert DEFAULT_RUNTIME.egp3_verify(disconn) == 11

    # 7. Negative control: bad magic -> code 2
    bad_magic = bytearray(cert)
    bad_magic[0] = ord("X")
    assert DEFAULT_RUNTIME.egp3_verify(bad_magic) == 2


def test_arboris_observe_predict_and_hook() -> None:
    pref = om.ArborisMoEPrefetcher(n_experts=128, n_slots=8, top_k=4, decay_at=60000)
    assert pref.observe(3, [17, 42]) == 2
    assert pref.observe(3, [17, 42]) == 2
    assert pref.observe(3, [17, 99]) == 2

    snap = bytes(pref.table)
    preds = pref.predict([3])
    assert preds == [17, 42, 99], f"unexpected predictions: {preds}"
    assert bytes(pref.table) == snap, "predict mutated read-only table"

    # Zero-drift forward pre-hook on duck-typed MoE module
    class DummyMoEModule:
        def __init__(self) -> None:
            self._hooks = []

        def register_forward_pre_hook(self, fn):
            self._hooks.append(fn)
            return fn

        def __call__(self, expert_ids):
            for h in self._hooks:
                ret = h(self, (expert_ids,))
                assert ret is None  # zero-drift: never alters forward inputs
            return [x * 2 for x in expert_ids]

    seen_prefetches: list[list[int]] = []
    mod = DummyMoEModule()
    hook_pref = om.ArborisMoEPrefetcher(n_experts=32, n_slots=4, top_k=2, decay_at=100)
    hook_pref.attach_module(mod, prefetch_callback=lambda p: seen_prefetches.append(p))
    assert mod([1, 2]) == [2, 4]
    assert mod([5, 7]) == [10, 14]
    assert mod([1, 2]) == [2, 4]
    assert seen_prefetches[-1] == [5, 7] or set(seen_prefetches[-1]) == {5, 7}


def test_workspace_plan_and_trap9() -> None:
    specs = [
        TensorSpec(numel=1000, elem_bytes=4, align_bytes=256, flags=TENSOR_FLAG_PERSISTENT),
        TensorSpec(numel=512, elem_bytes=2, align_bytes=256, flags=TENSOR_FLAG_SCRATCH),
        TensorSpec(numel=100, elem_bytes=4, align_bytes=64, flags=TENSOR_FLAG_OUTPUT),
    ]
    plan = DEFAULT_RUNTIME.workspace_plan(specs, budget_bytes=8192)
    assert plan.total_bytes == 5568
    assert plan.scratch_bytes == 1024
    assert plan.headroom_bytes == 2624
    assert plan.n_tensors == 3

    # Budget overflow -> Trap 9 (OMEGA_TRAP_REQUIRES)
    try:
        DEFAULT_RUNTIME.workspace_plan(specs, budget_bytes=4096)
        raise AssertionError("expected OmegaTrapError(9) on budget overflow")
    except OmegaTrapError as exc:
        assert exc.status == 9
        assert exc.symbol == "OMEGA_TRAP_REQUIRES"

    # Invalid shape (numel == 0) -> Trap 9
    try:
        DEFAULT_RUNTIME.workspace_plan([TensorSpec(numel=0, elem_bytes=4, align_bytes=256)], budget_bytes=8192)
        raise AssertionError("expected OmegaTrapError(9) on numel=0")
    except OmegaTrapError as exc:
        assert exc.status == 9

    # Invalid elem_bytes == 3 -> Trap 9
    try:
        DEFAULT_RUNTIME.workspace_plan([TensorSpec(numel=64, elem_bytes=3, align_bytes=256)], budget_bytes=8192)
        raise AssertionError("expected OmegaTrapError(9) on elem_bytes=3")
    except OmegaTrapError as exc:
        assert exc.status == 9

    # Raw out-buffer atomicity check on Trap 9
    SENTINEL = 0xDEADBEEFCAFEBABE
    res = ctypes.c_uint64(SENTINEL)
    guard_out = (ctypes.c_uint64 * 4)(0x11, 0x22, 0x33, 0x44)
    shapes = (ctypes.c_uint64 * 4)(1000, 4, 256, 1)
    st = DEFAULT_RUNTIME.raw_workspace_plan(ctypes.byref(res), shapes, 4, 1, 1024, guard_out)
    assert st == 9
    assert res.value == SENTINEL
    assert list(guard_out) == [0x11, 0x22, 0x33, 0x44]


def test_bad_arg_32_alias_refusal() -> None:
    # 1. Aliased result and out buffer in torch_omega_ident -> OMEGA_BAD_ARG (32)
    meta = (ctypes.c_uint64 * 6)()
    st = DEFAULT_RUNTIME.raw_omega_ident(ctypes.cast(meta, ctypes.POINTER(ctypes.c_uint64)), meta)
    assert st == OMEGA_BAD_ARG

    # 2. Aliased result and out plan buffer in torch_workspace_plan -> OMEGA_BAD_ARG (32)
    plan = (ctypes.c_uint64 * 4)()
    shapes = (ctypes.c_uint64 * 4)(64, 4, 256, 1)
    st = DEFAULT_RUNTIME.raw_workspace_plan(
        ctypes.cast(plan, ctypes.POINTER(ctypes.c_uint64)), shapes, 4, 1, 8192, plan
    )
    assert st == OMEGA_BAD_ARG

    # 3. Null result pointer -> OMEGA_BAD_ARG (32)
    cert = build_fma_egp3_cert()
    buf = (ctypes.c_uint8 * len(cert)).from_buffer_copy(cert)
    st = DEFAULT_RUNTIME.raw_egp3_verify(None, buf, len(cert))
    assert st == OMEGA_BAD_ARG

    # 4. Negative scalar refused strictly by _U64Param
    res = ctypes.c_uint64(0)
    caught = False
    try:
        DEFAULT_RUNTIME.raw_egp3_verify(ctypes.byref(res), buf, -1)
    except (ValueError, ctypes.ArgumentError):
        caught = True
    assert caught


def test_fx_backend_and_optional_torch_live() -> None:
    # Build lightweight FX graph representing out = add(mul(a, b), c)
    na = om.FxNode("a", "placeholder", "a", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
    nb = om.FxNode("b", "placeholder", "b", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
    nc = om.FxNode("c", "placeholder", "c", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
    nmul = om.FxNode(
        "mul_ab",
        "call_function",
        operator.mul,
        args=(na, nb),
        meta={"tensor_meta": om.FxTensorMeta((16, 16), 4, flags=TENSOR_FLAG_SCRATCH)},
    )
    nadd = om.FxNode(
        "add_fma",
        "call_function",
        operator.add,
        args=(nmul, nc),
        meta={"tensor_meta": om.FxTensorMeta((16, 16), 4, flags=TENSOR_FLAG_OUTPUT)},
    )
    nout = om.FxNode("output", "output", "output", args=(nadd,))
    fx_graph = om.FxGraph([na, nb, nc, nmul, nadd, nout])

    compiled = om.omega_backend(
        fx_graph,
        [om.FxTensorMeta((16, 16), 4), om.FxTensorMeta((16, 16), 4), om.FxTensorMeta((16, 16), 4)],
        budget_bytes=65536,
    )
    assert compiled(6, 7, 10) == 52
    assert len(compiled.omega_plan.fused_rewrites) == 1
    assert compiled.omega_plan.fused_rewrites[0].pattern == "fma_fuse"
    assert compiled.omega_plan.workspace.total_bytes <= 65536

    # Tight budget must fail-closed with Trap 9 before returning executable
    try:
        om.omega_backend(
            fx_graph,
            [om.FxTensorMeta((16, 16), 4)],
            budget_bytes=256,
        )
        raise AssertionError("expected Trap 9 on tight FX workspace budget")
    except OmegaTrapError as exc:
        assert exc.status == 9

    # Real torch.compile live check if torch is installed
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        print("torch_live=NOT_RUN (torch not installed)")
        return

    assert om.register_torch_backend("omega") is True

    class FmaModule(torch.nn.Module):
        def forward(self, x, y, z):
            return x * y + z

    model = FmaModule()
    compiled_mod = torch.compile(model, backend="omega")
    x = torch.ones((4, 4), dtype=torch.float32) * 2.0
    y = torch.ones((4, 4), dtype=torch.float32) * 3.0
    z = torch.ones((4, 4), dtype=torch.float32) * 5.0
    out = compiled_mod(x, y, z)
    assert torch.allclose(out, torch.full((4, 4), 11.0))
    print(f"torch_live=PASS (torch={torch.__version__})")


def main() -> int:
    test_identity_and_fail_closed()
    test_egp3_valid_and_tampered()
    test_arboris_observe_predict_and_hook()
    test_workspace_plan_and_trap9()
    test_bad_arg_32_alias_refusal()
    test_fx_backend_and_optional_torch_live()
    print(
        f"PYTHON_OMEGA_PYTORCH PASS ident={DEFAULT_RUNTIME.ident} "
        "egp3=OK arboris=OK workspace=OK trap9=OK bad_arg=32 fx_backend=OK"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
