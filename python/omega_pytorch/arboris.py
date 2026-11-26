# SPDX-License-Identifier: Apache-2.0
"""Live Arboris zero-drift MoE / layer-activation prefetcher hook for PyTorch."""

from __future__ import annotations

import ctypes
from typing import Any, Callable, Iterable, Optional, Sequence

from .runtime import DEFAULT_RUNTIME, OmegaRuntime


class ArborisMoEPrefetcher:
    """Zero-drift online Space-Saving MoE expert prefetcher over OM-2 ABI v2.

    The prefetcher owns a fixed caller-allocated ``uint32`` table of size
    ``n_experts * n_slots`` and updates it purely through
    ``omega2_torch_arboris_observe`` while predicting next-layer experts through
    the read-only ``omega2_torch_arboris_predict`` export.
    """

    def __init__(
        self,
        n_experts: int = 128,
        n_slots: int = 8,
        top_k: int = 4,
        decay_at: int = 60000,
        runtime: Optional[OmegaRuntime] = None,
    ) -> None:
        self.n_experts = int(n_experts)
        self.n_slots = int(n_slots)
        self.top_k = int(top_k)
        self.decay_at = int(decay_at)
        self._rt = runtime or DEFAULT_RUNTIME
        self._table = (ctypes.c_uint32 * (self.n_experts * self.n_slots))()
        self._cfg = (ctypes.c_uint64 * 4)(
            self.n_experts, self.n_slots, self.top_k, self.decay_at
        )
        self._last_experts: list[int] = []
        self._last_predictions: list[int] = []

    @property
    def table(self) -> ctypes.Array:
        return self._table

    @property
    def cfg(self) -> ctypes.Array:
        return self._cfg

    @property
    def last_predictions(self) -> list[int]:
        return list(self._last_predictions)

    def observe(self, prev_eid: int, cur_ids: Sequence[int]) -> int:
        """Record co-activation edges from ``prev_eid`` to each ID in ``cur_ids``."""
        return self._rt.arboris_observe(self._table, self._cfg, int(prev_eid), cur_ids)

    def predict(self, cur_ids: Sequence[int]) -> list[int]:
        """Predict up to ``top_k`` next experts without mutating the prefetch table."""
        preds = self._rt.arboris_predict(self._table, self._cfg, cur_ids)
        self._last_predictions = list(preds)
        return preds

    def step(self, active_experts: Iterable[int]) -> list[int]:
        """Observe transitions from previous step's active experts, then predict next."""
        cur = [int(e) for e in active_experts]
        for prev in self._last_experts:
            self.observe(prev, cur)
        self._last_experts = cur
        return self.predict(cur)

    def attach_module(
        self,
        module: Any,
        expert_extractor: Optional[Callable[[Any, tuple[Any, ...]], Sequence[int]]] = None,
        prefetch_callback: Optional[Callable[[list[int]], None]] = None,
    ) -> Any:
        """Attach as a PyTorch ``register_forward_pre_hook`` on an MoE module.

        Zero-drift guarantee: the pre-hook returns ``None``, leaving module inputs,
        weights, and outputs untouched.
        """
        if not hasattr(module, "register_forward_pre_hook"):
            raise TypeError("module must implement register_forward_pre_hook")

        def _pre_hook(mod: Any, inputs: tuple[Any, ...]) -> None:
            if expert_extractor is not None:
                active = expert_extractor(mod, inputs)
            elif inputs and hasattr(inputs[0], "tolist"):
                raw = inputs[0].tolist()
                active = [int(x) for x in (raw if isinstance(raw, list) else [raw])]
            elif inputs and isinstance(inputs[0], (list, tuple)):
                active = [int(x) for x in inputs[0]]
            else:
                active = []
            if active:
                preds = self.step(active)
                if prefetch_callback is not None:
                    prefetch_callback(preds)
            return None

        return module.register_forward_pre_hook(_pre_hook)
