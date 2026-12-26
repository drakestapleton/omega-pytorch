# omega-pytorch

Zero-touch PyTorch optimizer plugin (`torch.compile(model, backend="omega")`) backed by a pure seeded **OM-2** function-mode ABI v2 shared library (`libomega_pytorch.so`, GNU symbol version `OMEGA_ABI_2.0`).

- **Helix EGP3 Structural Rewrite Proof Checker (`torch_egp3_verify`)**: Fail-closed binary `EGP3` verifier (all 18 algebraic/FMA rules including `add(mul(a,b), c) == fma(a,b,c)` and union-find root connectivity) embedded inside the pure-Omega unit, alongside the standalone Helix `egraph_opt.om` -> `dual_checker.om` trust anchor.
- **Live Arboris Zero-Drift MoE Prefetcher (`torch_arboris_observe` / `torch_arboris_predict`)**: Online Space-Saving co-activation tracker over caller-owned `uint32` state with read-only `view` prediction into an isolated ABI v2 `out uint 16` buffer (atomically untouched on trap).
- **Static Zero-OOM Workspace Planner (`torch_workspace_plan`)**: RM2 `requires`/`ensures`-contracted tensor memory-budget admission checker returning exact aligned footprint, scratch allocation, and headroom — refusing invalid shapes or budget overflow via **Trap 9 (`OMEGA_TRAP_REQUIRES`)** before execution.
- **Zero-Touch Fail-Closed Python Runtime (`omega_pytorch`)**: Verifies `omega2_ident_torch_omega_unit()` on import and maps ABI v2 traps `1..14` and statuses `32..36` to typed `OmegaTrapError`.

---

## Architecture & Provenance

All `.om` artifacts are compiled by the pinned seeded Omega compiler (`seed/out/omc`, SHA-256 `85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134` from `drakestapleton/omega-mv@5132074dcc8a4a55e7acaa06be9d9b8698ead402`, recorded in `OMEGA_CORE.lock`) and bound via `bridge/native.om` into ABI v2 (`omega2_*`).

```text
om/torch_omega_unit.om  --(seed/out/omc)-->  AArch64 & x86linux machine code (2x bit-identical)
                                                 |
bridge/native.om  --(ABI v2 wire frame)----------+-->  build/libomega_pytorch.so (OMEGA_ABI_2.0)
                                                              |
                                         +--------------------+--------------------+
                                         |                                         |
                             adapter/test_pytorch_bridge.c              python/omega_pytorch/
                                                                   (ctypes + torch.compile backend)
```

---

## Quick Start

### Build & Run the Fail-Closed Gate

```bash
sh gate.sh
```

`gate.sh` auto-detects `x86_64` (invoking AArch64 `omc` via `/usr/bin/qemu-aarch64-static` and building `x86linux` native bindings) or `aarch64` (native `omc` + BTI `-mbranch-protection=standard`), verifies all `OMEGA_CORE.lock` digests, checks 2x deterministic compilation for both AArch64 and `x86linux`, builds `build/libomega_pytorch.so`, runs both C and Python `ctypes` suites, and executes `egraph_opt -> dual_checker`.

### `torch.compile(model, backend="omega")`

```python
import torch
import omega_pytorch as om

# Fail-closed identity verification runs automatically on import.
assert om.register_torch_backend("omega", budget_bytes=256 * 1024 * 1024)

class LinearFmaBlock(torch.nn.Module):
    def forward(self, x, w, bias):
        return x * w + bias

model = LinearFmaBlock()
compiled = torch.compile(model, backend="omega")
out = compiled(torch.randn(16, 16), torch.randn(16, 16), torch.randn(16, 16))
```

You can also invoke `omega_backend` directly on any `torch.fx.GraphModule` or standalone `FxGraph`:

```python
import operator
import omega_pytorch as om

na = om.FxNode("a", "placeholder", "a", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
nb = om.FxNode("b", "placeholder", "b", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
nc = om.FxNode("c", "placeholder", "c", meta={"tensor_meta": om.FxTensorMeta((16, 16), 4)})
nmul = om.FxNode("mul_ab", "call_function", operator.mul, args=(na, nb))
nadd = om.FxNode("add_fma", "call_function", operator.add, args=(nmul, nc))
nout = om.FxNode("output", "output", "output", args=(nadd,))

compiled = om.omega_backend(om.FxGraph([na, nb, nc, nmul, nadd, nout]), [], budget_bytes=65536)
print(compiled.omega_plan.fused_rewrites[0].pattern, compiled.omega_plan.workspace)
```

### `ArborisMoEPrefetcher` Hook

```python
import omega_pytorch as om

prefetcher = om.ArborisMoEPrefetcher(n_experts=128, n_slots=8, top_k=4, decay_at=60000)

# Attach zero-drift forward pre-hook (never alters module inputs or outputs)
handle = prefetcher.attach_module(
    moe_layer,
    expert_extractor=lambda mod, inputs: inputs[1].tolist(),
    prefetch_callback=lambda next_experts: schedule_async_h2d(next_experts),
)
```

---

## Honest Qualification Verdict Table

Host and emulated results are never reported as GPU or silicon hardware qualification.

| Check | Verdict | Scope & Notes |
|---|---|---|
| `OMEGA_CORE.lock` SHA-256 verification | **PASS** | Verifies `omc`, `native.om`, `egraph_opt.om`, `dual_checker.om`, `irstablehlo.om` |
| 2x deterministic OM-2 build (`AArch64` + `x86linux`) | **PASS** | Bit-identical machine code across repeated runs of pinned `omc` |
| `libomega_pytorch.so` (`OMEGA_ABI_2.0` symbol version) | **PASS** | `dlvsym("OMEGA_ABI_2.0")` resolves; `OMEGA_ABI_1.0` & `ombr_enter` return `NULL` |
| Native C ABI v2 suite (`adapter/test_pytorch_bridge.c`) | **PASS** | Ident, EGP3 valid/tampered, Arboris, Workspace + Trap 9 rollback, `OMEGA_BAD_ARG=32` |
| Python `ctypes` + FX backend suite (`tests/test_omega_pytorch.py`) | **PASS** | Fail-closed ident check, EGP3, Arboris hook, Workspace + Trap 9, `OMEGA_BAD_ARG=32` |
| Helix `egraph_opt -> dual_checker` | **PASS** | 3 kernels verified, 2/2 negative controls killed, 4/4 uor-gpu antibodies killed |
| Live `torch.compile` integration (`torch_live`) | **NOT_RUN** | Host verification VM has no `torch` wheel installed; auto-runs when `torch` is present |
| GB10 / CUDA GPU execution | **BLOCKED_HARDWARE** | Host-only verification environment (no GPU attached) |

---

## License

The first-party software and accompanying documentation use the [MIT License](LICENSE). Sources copied from the specific revision in [OMEGA_CORE.lock](OMEGA_CORE.lock) retain their original notices. See [NOTICE](NOTICE).
