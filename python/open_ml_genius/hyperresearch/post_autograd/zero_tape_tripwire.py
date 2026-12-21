# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""ZeroTapeTripwire: runtime guard proving zero autograd backward calls and zero saved tape bytes."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import torch

class ZeroTapeTripwire:
    """Runtime guard proving a code path performs ZERO autograd backward work.

    Usage::

        with ZeroTapeTripwire() as trip:
            out = model.step(batch)              # any drop-in tape-free path
            assert out.grad_fn is None           # no tape attached to outputs
        trip.assert_zero_backward_calls()        # raises if .backward() was ever seen
        assert trip.tape_memory_bytes == 0       # no saved-tensor graph alive

    Detection layers:
    1. Monkeypatch of `torch.Tensor.backward` and `torch.autograd.backward` /
       `torch.autograd.grad` (counted, optionally hard-raised).
    2. `assert_grad_fn_none` structural scan of every tracked output tensor.
    3. `tape_memory_bytes` walks live grad_fn saved-tensor graphs (autograd
       Function nodes) reachable from tracked outputs and sums nbytes.
    """

    def __init__(self, raise_on_backward: bool = False, track: Optional[Sequence[torch.Tensor]] = None) -> None:
        self.raise_on_backward = bool(raise_on_backward)
        self.backward_calls = 0
        self.grad_fn_none_violations = 0
        self._tracked: List[torch.Tensor] = list(track or [])
        self._saved: Dict[str, object] = {}
        self._in_delegated = False
        self._active = False
        self._tape_bytes_accum = 0
        self._pack_ctx = None

    # ------------------------------------------------------------------ context
    def __enter__(self) -> "ZeroTapeTripwire":
        if self._active:
            return self
        self._saved = {
            "tensor_backward": torch.Tensor.backward,
            "ag_backward": torch.autograd.backward,
            "ag_grad": torch.autograd.grad,
        }
        trip = self

        def _count_entry(kind: str) -> None:
            if trip._in_delegated:
                return  # Tensor.backward() internally calls autograd.backward: count once
            if trip.raise_on_backward:
                raise RuntimeError(f"ZeroTapeTripwire: {kind} called inside tape-free region")
            trip.backward_calls += 1

        def _tensor_backward(self_t, *a, **k):
            _count_entry("torch.Tensor.backward()")
            trip._in_delegated = True
            try:
                return trip._saved["tensor_backward"](self_t, *a, **k)
            finally:
                trip._in_delegated = False

        def _ag_backward(*a, **k):
            _count_entry("torch.autograd.backward()")
            return trip._saved["ag_backward"](*a, **k)

        def _ag_grad(*a, **k):
            _count_entry("torch.autograd.grad()")
            return trip._saved["ag_grad"](*a, **k)

        def _pack(t):
            if isinstance(t, torch.Tensor):
                trip._tape_bytes_accum += int(t.numel() * t.element_size())
            return t

        torch.Tensor.backward = _tensor_backward  # type: ignore[method-assign]
        torch.autograd.backward = _ag_backward  # type: ignore[assignment]
        torch.autograd.grad = _ag_grad  # type: ignore[assignment]
        self._pack_ctx = torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t)
        self._pack_ctx.__enter__()
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._pack_ctx is not None:
            self._pack_ctx.__exit__(None, None, None)
            self._pack_ctx = None
        torch.Tensor.backward = self._saved["tensor_backward"]  # type: ignore[method-assign]
        torch.autograd.backward = self._saved["ag_backward"]  # type: ignore[assignment]
        torch.autograd.grad = self._saved["ag_grad"]  # type: ignore[assignment]
        self._active = False

    # ------------------------------------------------------------------ guards
    def track(self, *tensors: torch.Tensor) -> None:
        self._tracked.extend(t for t in tensors if isinstance(t, torch.Tensor))

    def assert_zero_backward_calls(self) -> int:
        if self.backward_calls != 0:
            raise AssertionError(f"ZeroTapeTripwire: {self.backward_calls} backward/grad call(s) detected")
        return 0

    def assert_grad_fn_none(self, tensors: Optional[Sequence[torch.Tensor]] = None) -> int:
        """Every (tracked or given) output tensor must carry NO autograd tape node."""
        pool = list(tensors) if tensors is not None else list(self._tracked)
        violations = 0
        for t in pool:
            if isinstance(t, torch.Tensor) and t.grad_fn is not None:
                violations += 1
        self.grad_fn_none_violations += violations
        if violations:
            raise AssertionError(f"ZeroTapeTripwire: {violations} output tensor(s) carry a non-None grad_fn tape")
        return 0

    @staticmethod
    def _graph_bytes(t: torch.Tensor) -> int:
        """Sum nbytes of saved tensors reachable from this tensor's grad_fn graph."""
        seen: set = set()
        total = 0

        def walk(node) -> None:
            nonlocal total
            if node is None or id(node) in seen:
                return
            seen.add(id(node))
            try:
                for ch, _idx in node.next_functions:
                    walk(ch)
            except (AttributeError, RuntimeError, TypeError):
                pass
            for attr in dir(node):
                if not attr.startswith("_saved_"):
                    continue
                try:
                    so = getattr(node, attr)
                except Exception:
                    continue
                if isinstance(so, torch.Tensor):
                    total += int(so.numel() * so.element_size())

        walk(t.grad_fn)
        return total

    @property
    def tape_memory_bytes(self) -> int:
        """Bytes ever written to a live backward tape inside this region (0 for tape-free code).

        Primary source: exact `saved_tensors_hooks` accounting during forward. Fallback:
        structural walk of tracked outputs' grad_fn graphs.
        """
        if self._tape_bytes_accum > 0:
            return int(self._tape_bytes_accum)
        return sum(self._graph_bytes(t) for t in self._tracked)

    def receipt(self) -> Dict[str, int]:
        return {
            "backward_calls": int(self.backward_calls),
            "grad_fn_none_violations": int(self.grad_fn_none_violations),
            "tape_memory_bytes": int(self.tape_memory_bytes),
        }


def tripwire_module_report(module: nn.Module, patterns: Sequence[str] = ("*.weight", "*.bias")) -> Dict[str, int]:
    """Count parameters whose grads would need a tape under the given name patterns."""
    hit = 0
    for name, p in module.named_parameters():
        if any(fnmatch.fnmatch(name, pat) for pat in patterns):
            hit += int(p.numel())
    return {"guarded_param_elems": hit}
