# SPDX-License-Identifier: Apache-2.0
"""PyTorch torch.compile(backend="omega") backend and lightweight FX-compatible IR pass.

Validates FMA / linear fusion rewrites via the pure-Omega Helix EGP3 proof checker
(``torch_egp3_verify``) and enforces static zero-OOM workspace admission via
``torch_workspace_plan`` before returning the executable graph callable.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .runtime import (
    DEFAULT_RUNTIME,
    Egp3CertBuilder,
    OmegaRuntime,
    TENSOR_FLAG_OUTPUT,
    TENSOR_FLAG_PERSISTENT,
    TENSOR_FLAG_SCRATCH,
    TensorSpec,
    WorkspacePlan,
    build_fma_egp3_cert,
)


@dataclass
class FxTensorMeta:
    """Minimal tensor shape/dtype metadata compatible with torch.Tensor and standalone FX graphs."""

    shape: tuple[int, ...]
    elem_bytes: int = 4
    align_bytes: int = 256
    flags: int = TENSOR_FLAG_SCRATCH

    @property
    def numel(self) -> int:
        if not self.shape:
            return 1
        return int(math.prod(self.shape))


@dataclass
class FxNode:
    """Lightweight FX-compatible IR node mirroring torch.fx.Node."""

    name: str
    op: str  # "placeholder", "call_function", "call_module", "output"
    target: Any
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class FxGraph:
    """Lightweight FX-compatible graph and executor for torch-free verification and testing."""

    def __init__(self, nodes: Sequence[FxNode], name: str = "omega_fx_graph") -> None:
        self.nodes: list[FxNode] = list(nodes)
        self.name = name

    @property
    def graph(self) -> "FxGraph":
        return self

    def __call__(self, *inputs: Any) -> Any:
        env: dict[str, Any] = {}
        in_idx = 0
        for node in self.nodes:
            if node.op == "placeholder":
                env[node.name] = inputs[in_idx]
                in_idx += 1
            elif node.op == "call_function":
                resolved = [
                    env[a.name] if isinstance(a, FxNode) else a for a in node.args
                ]
                env[node.name] = node.target(*resolved, **node.kwargs)
            elif node.op == "output":
                out_arg = node.args[0]
                return env[out_arg.name] if isinstance(out_arg, FxNode) else out_arg
        return None


@dataclass(frozen=True)
class FusedRewriteRecord:
    """Record of an FX pattern whose rewrite proof was verified by torch_egp3_verify."""

    node_name: str
    pattern: str
    commuted: bool
    cert_bytes: bytes


@dataclass(frozen=True)
class OmegaCompiledPlan:
    """Verification artifact attached to callables produced by omega_backend."""

    ident: str
    workspace: WorkspacePlan
    fused_rewrites: tuple[FusedRewriteRecord, ...]
    budget_bytes: int


def _is_add_target(target: Any) -> bool:
    if target is operator.add:
        return True
    name = getattr(target, "__name__", str(target))
    return name in ("add", "aten.add.Tensor", "aten.add", "torch.add")


def _is_mul_target(target: Any) -> bool:
    if target is operator.mul:
        return True
    name = getattr(target, "__name__", str(target))
    return name in ("mul", "aten.mul.Tensor", "aten.mul", "torch.mul")


def _is_linear_or_matmul_target(target: Any) -> bool:
    name = getattr(target, "__name__", str(target))
    return name in ("matmul", "mm", "bmm", "linear", "addmm", "aten.mm", "aten.addmm")


def _iter_fx_nodes(gm: Any) -> list[Any]:
    g = getattr(gm, "graph", None)
    if g is None:
        return []
    nodes = getattr(g, "nodes", None)
    if nodes is None:
        return []
    return list(nodes)


def _extract_tensor_specs(gm: Any, example_inputs: Sequence[Any]) -> list[TensorSpec]:
    specs: list[TensorSpec] = []

    for inp in example_inputs:
        if isinstance(inp, TensorSpec):
            specs.append(inp)
        elif isinstance(inp, FxTensorMeta):
            specs.append(
                TensorSpec(
                    numel=inp.numel,
                    elem_bytes=inp.elem_bytes,
                    align_bytes=inp.align_bytes,
                    flags=inp.flags,
                )
            )
        elif hasattr(inp, "numel") and hasattr(inp, "element_size"):
            specs.append(
                TensorSpec(
                    numel=int(inp.numel()),
                    elem_bytes=int(inp.element_size()),
                    align_bytes=256,
                    flags=TENSOR_FLAG_PERSISTENT,
                )
            )
        elif isinstance(inp, (list, tuple)):
            specs.append(
                TensorSpec(
                    numel=max(1, len(inp)),
                    elem_bytes=4,
                    align_bytes=256,
                    flags=TENSOR_FLAG_PERSISTENT,
                )
            )

    for node in _iter_fx_nodes(gm):
        meta = getattr(node, "meta", None) or {}
        tmeta = meta.get("tensor_meta") or meta.get("val")
        if isinstance(tmeta, TensorSpec):
            specs.append(tmeta)
        elif isinstance(tmeta, FxTensorMeta):
            specs.append(
                TensorSpec(
                    numel=tmeta.numel,
                    elem_bytes=tmeta.elem_bytes,
                    align_bytes=tmeta.align_bytes,
                    flags=tmeta.flags,
                )
            )
        elif tmeta is not None and hasattr(tmeta, "shape") and hasattr(tmeta, "dtype"):
            numel = int(math.prod(tmeta.shape)) if len(tmeta.shape) else 1
            elem_bytes = getattr(tmeta.dtype, "itemsize", 4)
            flag = TENSOR_FLAG_OUTPUT if getattr(node, "op", "") == "output" else TENSOR_FLAG_SCRATCH
            specs.append(TensorSpec(numel=numel, elem_bytes=int(elem_bytes), align_bytes=256, flags=flag))

    if not specs:
        specs.append(TensorSpec(numel=1, elem_bytes=4, align_bytes=256, flags=TENSOR_FLAG_SCRATCH))
    return specs


def _verify_fx_fusions(gm: Any, runtime: OmegaRuntime) -> list[FusedRewriteRecord]:
    """Detect FMA / linear-bias fusion patterns in an FX graph and prove each via EGP3."""
    verified: list[FusedRewriteRecord] = []
    for node in _iter_fx_nodes(gm):
        if getattr(node, "op", None) != "call_function":
            continue
        if not _is_add_target(node.target) or len(node.args) < 2:
            continue
        lhs, rhs = node.args[0], node.args[1]
        lhs_is_mul = (
            getattr(lhs, "op", None) == "call_function"
            and (_is_mul_target(lhs.target) or _is_linear_or_matmul_target(lhs.target))
        )
        rhs_is_mul = (
            getattr(rhs, "op", None) == "call_function"
            and (_is_mul_target(rhs.target) or _is_linear_or_matmul_target(rhs.target))
        )
        if lhs_is_mul or rhs_is_mul:
            commuted = not lhs_is_mul
            cert = build_fma_egp3_cert(width_bits=32, commuted=commuted)
            runtime.egp3_verify_strict(cert)
            verified.append(
                FusedRewriteRecord(
                    node_name=str(getattr(node, "name", "add")),
                    pattern="fma_fuse_comm" if commuted else "fma_fuse",
                    commuted=commuted,
                    cert_bytes=cert,
                )
            )
    return verified


def omega_backend(
    gm: Any,
    example_inputs: Sequence[Any],
    *,
    budget_bytes: int = 256 * 1024 * 1024,
    runtime: Optional[OmegaRuntime] = None,
    verify_egp3: bool = True,
) -> Callable[..., Any]:
    """Zero-touch PyTorch torch.compile backend backed by OM-2 ABI v2.

    1. Verifies every detected FMA / linear-bias fusion rewrite with ``torch_egp3_verify``.
    2. Admits static workspace requirements against ``budget_bytes`` with
       ``torch_workspace_plan`` (raises ``OmegaTrapError(9)`` on budget overflow or
       invalid tensor shape).
    3. Returns a callable preserving exact execution semantics, annotated with
       ``.omega_plan`` (an ``OmegaCompiledPlan`` instance).
    """
    rt = runtime or DEFAULT_RUNTIME
    rewrites = _verify_fx_fusions(gm, rt) if verify_egp3 else []
    specs = _extract_tensor_specs(gm, example_inputs)
    ws_plan = rt.workspace_plan(specs, budget_bytes=budget_bytes)

    compiled_plan = OmegaCompiledPlan(
        ident=rt.ident,
        workspace=ws_plan,
        fused_rewrites=tuple(rewrites),
        budget_bytes=budget_bytes,
    )

    forward_fn = getattr(gm, "forward", gm)

    def _omega_exec(*args: Any, **kwargs: Any) -> Any:
        return forward_fn(*args, **kwargs)

    _omega_exec.omega_plan = compiled_plan  # type: ignore[attr-defined]
    return _omega_exec


def register_torch_backend(name: str = "omega", budget_bytes: int = 256 * 1024 * 1024) -> bool:
    """Register ``backend='omega'`` with torch._dynamo when PyTorch is installed.

    Returns True if registered with PyTorch, False if torch is not installed.
    """
    try:
        import torch._dynamo as dynamo  # type: ignore[import-not-found]
    except ImportError:
        return False

    def _registered(gm: Any, example_inputs: Sequence[Any]) -> Callable[..., Any]:
        return omega_backend(gm, example_inputs, budget_bytes=budget_bytes)

    dynamo.register_backend(compiler_fn=_registered, name=name)
    return True
