#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Sovereign deterministic runtime guards (Bead oss-core, Worker B).

Pure-stdlib programmatic guards enforcing the 12 orthogonal failure-mode
classes of ``IMMUNITY_SPEC.md`` at the Python boundary:

  FM-NUM-01    numeric / precision / cancellation   (overflow-safe scaled L2,
                                                     Neumaier compensated sums)
  FM-DERIV-02  derivative / autograd health         (check_gradients_fast,
                                                     gradcheck_fast)
  FM-PAR-03    parallelism / determinism            (enforce_deterministic_env)
  FM-FFI-04    Rust C-ABI routing                   (optional zero-GIL ctypes
                                                     fast-path, exact-parity
                                                     pure-Python fallback)
  FM-SHELL-05  shell exit contract                  (require_exit_contract)
  FM-IO-06     atomic I/O / timeouts / ReDoS        (atomic_write_*,
                                                     read_json_safe,
                                                     run_subprocess_bounded)
  FM-SCHEMA-10 schema / receipt integrity           (verify_schema_contract)

Zero third-party dependencies. ``numpy`` / ``torch`` / the Rust
``libml_genius_parallel.so`` are OPTIONAL: everything degrades to exact-parity
pure-Python implementations when they are absent.

All guards are fail-closed: corrupt input, missing receipts, timeouts, and
non-canonical exit codes never masquerade as success.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import math
import os
import random
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "MAX_JSON_BYTES",
    "MAX_SUBPROCESS_OUTPUT_BYTES",
    "neumaier_sum",
    "scaled_l2_norm",
    "atomic_write_bytes",
    "atomic_write_json",
    "read_json_safe",
    "run_subprocess_bounded",
    "enforce_deterministic_env",
    "check_gradients_fast",
    "gradcheck_fast",
    "verify_schema_contract",
    "require_exit_contract",
    "rust_caps",
]

MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_SUBPROCESS_OUTPUT_BYTES = 4 * 1024 * 1024

# ---------------------------------------------------------------------------
# FM-NUM-01: compensated summation + overflow-safe norms (FM-NUM-01)
# ---------------------------------------------------------------------------


def neumaier_sum(vals: Iterable[float]) -> float:
    """Neumaier (improved Kahan) compensated summation.

    Resists catastrophic cancellation, e.g. ``[1e16, 1.0, -1e16, 1.0]``
    sums to exactly ``2.0`` instead of ``0.0``.
    """
    s = 0.0
    c = 0.0  # running compensation for lost low-order bits
    for v in vals:
        v = float(v)
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def scaled_l2_norm(vals: Sequence[float]) -> float:
    """Overflow-safe L2 norm via max-abs scaling + compensated accumulation.

    ``1e200`` vectors never overflow to ``Inf`` (norm ~ 1.7e200 stays finite),
    and catastrophic cancellation in the squared-sum is compensated.
    """
    n = len(vals)
    if n == 0:
        return 0.0
    m = 0.0
    for x in vals:
        ax = abs(float(x))
        if math.isinf(ax):
            return math.inf
        if ax > m:
            m = ax
    if m == 0.0:
        return 0.0
    acc = neumaier_sum((float(x) / m) ** 2 for x in vals)
    if acc < 0.0:  # cannot happen mathematically; fail closed
        return math.inf
    return m * math.sqrt(acc)


# ---------------------------------------------------------------------------
# FM-FFI-04: optional zero-GIL Rust fast-path (never required)
# ---------------------------------------------------------------------------

_RUST_REPO = Path("./crates/ml-genius-rs")
_SO_CANDIDATES = (
    _RUST_REPO / "target" / "release" / "libml_genius_parallel.so",
    _RUST_REPO / "target" / "debug" / "libml_genius_parallel.so",
)
_RUST_BIN_CANDIDATES = (
    Path("./.local/bin/ml-genius-rs"),
    _RUST_REPO / "target" / "release" / "ml-genius-rs",
)

_STATE: Dict[str, Any] = {"lib": None, "lib_path": None, "load_error": None, "probed": False}


def _load_rust_lib() -> None:
    """Best-effort load of ``libml_genius_parallel.so``; failures are silent.

    The two Worker-B fast-path symbols are OPTIONAL (Worker A compiles them):
    the CDLL is kept loaded even when they are absent, and each symbol is
    probed independently so a pre-merge ``.so`` still powers existing kernels
    while a post-merge rebuild transparently upgrades the fast-path.
    """
    if _STATE["probed"]:
        return
    _STATE["probed"] = True
    for cand in _SO_CANDIDATES:
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
        except Exception as exc:  # noqa: BLE001 - optional fast-path
            _STATE["load_error"] = repr(exc)
            return
        _STATE["lib"] = lib
        _STATE["lib_path"] = str(cand)
        for sym, restype, argtypes in (
            (
                "mgp_derivative_health_audit",
                ctypes.c_int32,
                (
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                ),
            ),
            (
                "mgp_gradcheck_fd_parity",
                ctypes.c_int32,
                (
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                ),
            ),
        ):
            try:
                fn = getattr(lib, sym)
            except AttributeError:
                continue  # Worker A symbol not compiled yet -> Python fallback
            fn.restype = restype
            fn.argtypes = argtypes
        return
    _STATE["load_error"] = "libml_genius_parallel.so not found"


def rust_caps() -> Dict[str, Any]:
    """Capability report for tests/callers: which zero-GIL Rust paths exist."""
    _load_rust_lib()
    lib = _STATE["lib"]
    caps = {
        "lib": _STATE["lib_path"],
        "lib_loaded": lib is not None,
        "load_error": _STATE["load_error"],
        "derivative_health_audit": False,
        "gradcheck_fd_parity": False,
    }
    if lib is not None:
        for sym, key in (
            ("mgp_derivative_health_audit", "derivative_health_audit"),
            ("mgp_gradcheck_fd_parity", "gradcheck_fd_parity"),
        ):
            try:
                getattr(lib, sym)
                caps[key] = True
            except AttributeError:
                caps[key] = False
    return caps


def _rust_bin() -> Optional[Path]:
    for p in _RUST_BIN_CANDIDATES:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def rust_binary() -> Optional[str]:
    p = _rust_bin()
    return str(p) if p else None


def _darr(vals: Sequence[float]) -> "ctypes.Array[ctypes.c_double]":
    return (ctypes.c_double * len(vals))(*vals)


# ---------------------------------------------------------------------------
# FM-IO-06: atomic writes, bounded reads, bounded subprocesses
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: Any, data: bytes) -> None:
    """Atomically write ``data`` to ``path`` (torn-write immune).

    ``flock`` lockfile + ``NamedTemporaryFile(dir=parent)`` + ``flush()`` +
    ``os.fsync()`` + ``os.replace()`` + parent-dir fsync. Concurrent readers
    always observe either the fully-old or fully-new file, never a torn write.
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("atomic_write_bytes requires bytes-like data")
    p = Path(path)
    parent = p.parent
    parent.mkdir(parents=True, exist_ok=True)
    lock_path = parent / f".{p.name}.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    tmp_path: Optional[Path] = None
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(parent), prefix=f".{p.name}.", suffix=".tmp", delete=False
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(bytes(data))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(p))
        tmp_path = None
        # Durability: fsync the parent directory so the rename itself lands.
        try:
            dfd = os.open(str(parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass  # some filesystems (e.g. certain NFS mounts) reject dir fsync
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def atomic_write_json(path: Any, obj: Any, **json_kwargs: Any) -> None:
    """Atomically write ``obj`` as canonical JSON (deterministic key order)."""
    payload = json.dumps(obj, sort_keys=True, **json_kwargs).encode("utf-8")
    atomic_write_bytes(path, payload)


def read_json_safe(path: Any, max_bytes: int = MAX_JSON_BYTES) -> Any:
    """Size-capped, fail-closed JSON read.

    Raises ``ValueError`` for oversized files, truncated/corrupt JSON, or
    non-UTF8 payloads. Never returns a partially-parsed document.
    """
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise ValueError(f"read_json_safe: cannot stat {p}: {exc}") from exc
    if size > max_bytes:
        raise ValueError(
            f"read_json_safe: {p} is {size} bytes, exceeds cap {max_bytes}"
        )
    try:
        with open(p, "rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError as exc:
        raise ValueError(f"read_json_safe: cannot read {p}: {exc}") from exc
    if len(raw) > max_bytes:
        raise ValueError(f"read_json_safe: {p} grew past cap {max_bytes} during read")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"read_json_safe: {p} is not valid UTF-8") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"read_json_safe: {p} contains corrupt/truncated JSON") from exc


class SubprocessResult:
    """Canonical result record of :func:`run_subprocess_bounded`."""

    __slots__ = ("rc", "stdout", "stderr", "timed_out", "error", "pid")

    def __init__(
        self,
        rc: int,
        stdout: bytes,
        stderr: bytes,
        timed_out: bool = False,
        error: Optional[str] = None,
        pid: Optional[int] = None,
    ) -> None:
        self.rc = rc
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.error = error
        self.pid = pid

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"SubprocessResult(rc={self.rc}, timed_out={self.timed_out}, "
            f"error={self.error!r}, stdout={len(self.stdout)}B, "
            f"stderr={len(self.stderr)}B)"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rc": self.rc,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "error": self.error,
            "pid": self.pid,
        }


def run_subprocess_bounded(
    cmd: Sequence[str],
    *,
    timeout_s: float = 60.0,
    cwd: Optional[Any] = None,
    env: Optional[Dict[str, str]] = None,
    required_receipt: Optional[Any] = None,
    max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
) -> SubprocessResult:
    """Timeout-bounded, process-group-killing, receipt-checking subprocess run.

    FM-IO-06 / FM-SHELL-05 guarantees:

    * ``start_new_session=True`` -> the child leads its own process group, so
      on timeout the ENTIRE group (child + grandchildren) is destroyed with
      ``os.killpg(pid, SIGKILL)``; the direct child is reaped via
      ``communicate()`` -> zero zombies, zero orphan hangs.
    * Output capture is capped at ``max_output_bytes`` (unbounded log reads
      are a hang/OOM vector).
    * ``ml_guard.sh`` contract: if ``required_receipt`` is given and the
      command exited ``rc == 0`` but the receipt file is missing/empty, the
      run fails closed with ``rc = 3`` and ``error = "rc0_missing_receipt"``.
    * Timeouts normalize to ``rc = 124`` with ``timed_out = True``.
    """
    if timeout_s <= 0 or not math.isfinite(timeout_s):
        raise ValueError("run_subprocess_bounded requires a positive finite timeout_s")
    if max_output_bytes <= 0:
        raise ValueError("run_subprocess_bounded requires max_output_bytes > 0")

    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        start_new_session=True,
        close_fds=True,
    )
    timed_out = False
    error: Optional[str] = None
    out = b""
    err = b""
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        error = "timeout_killed_process_group"
        # Kill the ENTIRE process group (child + all grandchildren).
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            out, err = proc.communicate(timeout=15)  # reap + drain pipes
        except Exception:  # noqa: BLE001 - never leak the Popen object
            try:
                proc.kill()
                out, err = proc.communicate(timeout=5)
            except Exception:
                out, err = b"", b""
    rc = proc.returncode if proc.returncode is not None else 1
    if timed_out:
        rc = 124

    # Cap captured output (truncate tail; keep head for diagnostics).
    if len(out) > max_output_bytes:
        out = out[:max_output_bytes]
        error = error or "stdout_truncated"
    if len(err) > max_output_bytes:
        err = err[:max_output_bytes]
        error = error or "stderr_truncated"

    # ml_guard.sh receipt contract: rc=0 with missing/empty receipt fails closed.
    if rc == 0 and required_receipt is not None:
        rp = Path(required_receipt)
        try:
            ok = rp.is_file() and rp.stat().st_size > 0
        except OSError as exc:
            if exc.errno not in (errno.ENOENT,):
                ok = False
            else:
                ok = False
        if not ok:
            rc = 3
            error = "rc0_missing_receipt"

    return SubprocessResult(
        rc=rc, stdout=out, stderr=err, timed_out=timed_out, error=error, pid=proc.pid
    )


# ---------------------------------------------------------------------------
# FM-PAR-03: deterministic environment pinning
# ---------------------------------------------------------------------------

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "ML_GENIUS_THREADS",
)


def enforce_deterministic_env(seed: int = 42, max_threads: int = 16) -> Dict[str, str]:
    """Pin hash/thread/RNG seeds for bit-reproducible runs (FM-PAR-03, FM-AGENT-12).

    Sets ``PYTHONHASHSEED``, the six thread-cap variables, ``random.seed``,
    and (if importable) ``numpy``/``torch`` seeds. Returns the pinned env vars.
    """
    if not isinstance(seed, int):
        raise TypeError("seed must be an int")
    if not isinstance(max_threads, int) or max_threads < 1:
        raise ValueError("max_threads must be a positive int")
    pinned: Dict[str, str] = {"PYTHONHASHSEED": str(int(seed))}
    for key in _THREAD_ENV_KEYS:
        pinned[key] = str(int(max_threads))
    os.environ.update(pinned)
    random.seed(seed)
    try:  # optional numpy
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pinned["NUMPY_SEED_AVAILABLE"] = "0"
    try:  # optional torch
        import torch  # type: ignore

        torch.manual_seed(seed)
        try:
            torch.cuda.manual_seed_all(seed)
        except (RuntimeError, AttributeError):
            pinned["TORCH_CUDA_SEED_AVAILABLE"] = "0"
    except ImportError:
        pinned["TORCH_SEED_AVAILABLE"] = "0"
    return pinned


# ---------------------------------------------------------------------------
# FM-DERIV-02: gradient health + FD parity (Rust fast-path, Python fallback)
# ---------------------------------------------------------------------------

_SUBNORMAL_F64_MIN = 2.2250738585072014e-308  # smallest normal |f64|
_WARN_VANISHING = 1e-12
_WARN_RATIO = 0.5
_P0_EXPLODING_NORM = 1e4

_HEALTH_NAMES = {0: "OK", 1: "WARN", 2: "P0_BLOCK"}


def _coerce_floats(vals: Sequence[Any], name: str) -> List[float]:
    out: List[float] = []
    for i, v in enumerate(vals):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{name}[{i}] is not a real number: {v!r}")
        out.append(float(v))
    return out


def _py_derivative_health(
    grads: List[float], params: Optional[List[float]]
) -> Dict[str, Any]:
    """Exact-parity pure-Python derivative health audit (FM-DERIV-02)."""
    n = len(grads)
    nan_count = sum(1 for g in grads if math.isnan(g))
    inf_count = sum(1 for g in grads if math.isinf(g))
    exact_zero_count = sum(1 for g in grads if g == 0.0)
    subnormal_count = sum(
        1 for g in grads if 0.0 < abs(g) < _SUBNORMAL_F64_MIN
    )
    finite_grads = [g for g in grads if math.isfinite(g)]
    grad_l2 = scaled_l2_norm(finite_grads) if len(finite_grads) < n else scaled_l2_norm(grads)
    param_l2 = scaled_l2_norm(params) if params else 0.0
    ratio = (grad_l2 / param_l2) if param_l2 > 0.0 else 0.0

    health = 0
    if nan_count > 0 or inf_count > 0 or grad_l2 > _P0_EXPLODING_NORM or (
        n > 0 and exact_zero_count == n
    ):
        health = 2
    elif (
        n > 0
        and grad_l2 < _WARN_VANISHING
        and exact_zero_count < n  # all-zero is already P0
    ) or ratio > _WARN_RATIO or subnormal_count > 0:
        health = 1

    return {
        "health_code": health,
        "status": _HEALTH_NAMES[health],
        "nan_count": nan_count,
        "inf_count": inf_count,
        "exact_zero_count": exact_zero_count,
        "subnormal_count": subnormal_count,
        "grad_l2_norm": grad_l2,
        "param_l2_norm": param_l2,
        "grad_to_param_ratio": ratio,
    }


def check_gradients_fast(
    grads: Sequence[float], params: Optional[Sequence[float]] = None
) -> Dict[str, Any]:
    """Derivative/tensor health audit with zero-GIL Rust fast-path.

    Returns ``{health_code, status, nan_count, inf_count, exact_zero_count,
    subnormal_count, grad_l2_norm, param_l2_norm, grad_to_param_ratio}`` where
    ``health_code``: ``0=OK``, ``1=WARN`` (vanishing/high-ratio/subnormal),
    ``2=P0_BLOCK`` (NaN/Inf, exploding norm, or dead all-zero tensor).

    Routes to the Rust ``mgp_derivative_health_audit`` when the compiled
    symbol exists; otherwise uses an exact-parity compensated Python fallback
    (overflow-safe scaled L2 -> ``1e200`` inputs never yield ``Inf`` norms).
    """
    g = _coerce_floats(grads, "grads")
    p: Optional[List[float]] = None
    if params is not None:
        p = _coerce_floats(params, "params")
        if len(p) != len(g):
            raise ValueError(f"params length {len(p)} != grads length {len(g)}")

    _load_rust_lib()
    lib = _STATE["lib"]
    if lib is not None and hasattr(lib, "mgp_derivative_health_audit"):
        ga = _darr(g)
        out = (ctypes.c_double * 8)()
        rc = lib.mgp_derivative_health_audit(
            ga, _darr(p) if p else None, len(g), out
        )
        if rc in (0, 1, 2):
            return {
                "health_code": int(out[7]),
                "status": _HEALTH_NAMES.get(int(out[7]), "P0_BLOCK"),
                "nan_count": int(out[0]),
                "inf_count": int(out[1]),
                "exact_zero_count": int(out[2]),
                "subnormal_count": int(out[3]),
                "grad_l2_norm": float(out[4]),
                "param_l2_norm": float(out[5]),
                "grad_to_param_ratio": float(out[6]),
            }
        # rc == -1 (invalid args) or unexpected -> fall through to Python
        # fallback which fails closed with the same semantics.
    return _py_derivative_health(g, p)


def gradcheck_fast(
    analytic: Sequence[float],
    f_plus: Sequence[float],
    f_minus: Sequence[float],
    eps: float = 1e-5,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Analytic-vs-central-FD gradient parity check (FM-DERIV-02).

    FD: ``(f_plus[i] - f_minus[i]) / (2*eps)`` vs ``analytic[i]``; mismatch
    when ``abs_err > atol + rtol * |fd|``. Fail-closed on ``eps <= 0`` or
    non-finite ``eps`` (mirrors the Rust ``-1`` invalid-args contract), on
    length mismatches, and reports ``nonfinite_count`` for NaN/Inf leaks.

    Routes to zero-GIL Rust ``mgp_gradcheck_fd_parity`` when available with an
    exact-parity Python fallback otherwise.
    """
    a = _coerce_floats(analytic, "analytic")
    fp = _coerce_floats(f_plus, "f_plus")
    fm = _coerce_floats(f_minus, "f_minus")
    if not (len(a) == len(fp) == len(fm)):
        raise ValueError(
            f"gradcheck_fast length mismatch: analytic={len(a)} "
            f"f_plus={len(fp)} f_minus={len(fm)}"
        )
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"gradcheck_fast: invalid eps={eps} (must be > 0 and finite)")
    rtol = float(rtol)
    atol = float(atol)
    if not (math.isfinite(rtol) and rtol >= 0.0 and math.isfinite(atol) and atol >= 0.0):
        raise ValueError("gradcheck_fast: rtol/atol must be finite and >= 0")

    n = len(a)
    _load_rust_lib()
    lib = _STATE["lib"]
    if lib is not None and hasattr(lib, "mgp_gradcheck_fd_parity") and n > 0:
        out = (ctypes.c_double * 4)()
        rc = lib.mgp_gradcheck_fd_parity(
            _darr(a), _darr(fp), _darr(fm), eps, n, rtol, atol, out
        )
        if rc in (0, 1):
            return {
                "ok": rc == 0,
                "rc": rc,
                "max_abs_err": float(out[0]),
                "max_rel_err": float(out[1]),
                "mismatch_count": int(out[2]),
                "nonfinite_count": int(out[3]),
            }
        if rc == -1:
            raise ValueError("gradcheck_fast: Rust gradcheck rejected arguments")

    # Pure-Python exact-parity fallback.
    two_eps = 2.0 * eps
    max_abs_err = 0.0
    max_rel_err = 0.0
    mismatch = 0
    nonfinite = 0
    for i in range(n):
        vals = (a[i], fp[i], fm[i])
        fd = (fp[i] - fm[i]) / two_eps
        if not (math.isfinite(a[i]) and math.isfinite(fp[i]) and math.isfinite(fm[i])):
            nonfinite += 1
            continue
        if not math.isfinite(fd):
            nonfinite += 1
            continue
        err = abs(a[i] - fd)
        rel = err / max(abs(fd), atol)
        if err > atol + rtol * abs(fd):
            mismatch += 1
        if err > max_abs_err:
            max_abs_err = err
        if rel > max_rel_err:
            max_rel_err = rel
    ok = mismatch == 0 and nonfinite == 0
    rc = 0 if ok else 1
    return {
        "ok": ok,
        "rc": rc,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "mismatch_count": mismatch,
        "nonfinite_count": nonfinite,
    }


# ---------------------------------------------------------------------------
# FM-SCHEMA-10: canonical schema contracts (mirror Rust invariants.rs)
# ---------------------------------------------------------------------------

_SCHEMA_CONTRACTS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "core_library": (
        "openml.formal_flow.core_library/v1",
        ("ready", "all_compiled_ready", "modules", "daemon_up"),
    ),
    "formal_context": (
        "openml.formal_flow.ml_context_map/v1",
        (
            "py_files_analyzed",
            "files_scanned",
            "components_indexed",
            "p0_count",
            "p1_count",
            "hazards",
        ),
    ),
    "eval_nongaming": (
        "openml.ml_genius.eval_nongaming/v1",
        ("schema", "ok", "violations"),
    ),
    "rust_status": (
        "openml.ml_genius.rust_status/v1",
        ("schema", "version", "threads", "daemon"),
    ),
    "bench_parallel": (
        "openml.ml_genius.bench_parallel/v1",
        ("schema", "ok", "total_ms", "threads"),
    ),
    "invariant_audit": (
        "openml.ml_genius.invariant_audit/v1",
        (
            "schema",
            "files_scanned",
            "p0_count",
            "p1_count",
            "p2_count",
            "by_class",
            "findings",
            "wall_ms",
            "threads",
            "ok",
        ),
    ),
}


def verify_schema_contract(kind: str, payload: Any) -> Tuple[bool, List[str]]:
    """Deterministic schema validator matching Rust ``invariants.rs``.

    Returns ``(ok, errors)``. Fail-closed: unknown ``kind``, non-dict
    payloads, missing canonical keys, and wrong-typed canonical keys are all
    reported as errors (``ok == False``).
    """
    errors: List[str] = []
    if kind not in _SCHEMA_CONTRACTS:
        return False, [f"unknown schema kind: {kind!r}"]
    _expected_schema, required = _SCHEMA_CONTRACTS[kind]
    if not isinstance(payload, dict):
        return False, [f"payload for {kind!r} must be a dict, got {type(payload).__name__}"]
    for key in required:
        if key not in payload:
            errors.append(f"{kind}: missing canonical key {key!r}")
    # Type sanity on the counters/booleans that gates depend on.
    for key in ("ok", "ready", "all_compiled_ready", "daemon_up"):
        if key in payload and not isinstance(payload[key], bool):
            errors.append(f"{kind}: key {key!r} must be bool")
    for key in (
        "p0_count",
        "p1_count",
        "p2_count",
        "files_scanned",
        "py_files_analyzed",
        "components_indexed",
        "modules",
        "threads",
    ):
        if key in payload:
            v = payload[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                errors.append(f"{kind}: key {key!r} must be a non-negative int")
    if "hazards" in payload and not isinstance(payload["hazards"], list):
        errors.append(f"{kind}: key 'hazards' must be a list")
    if "findings" in payload and not isinstance(payload["findings"], list):
        errors.append(f"{kind}: key 'findings' must be a list")
    if "by_class" in payload and not isinstance(payload["by_class"], dict):
        errors.append(f"{kind}: key 'by_class' must be an object")
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# FM-SHELL-05: canonical exit-contract enforcement
# ---------------------------------------------------------------------------


def require_exit_contract(
    rc: int,
    payload: Optional[Dict[str, Any]] = None,
    receipt_path: Optional[Any] = None,
) -> int:
    """Normalize any tool exit into the canonical set ``{0, 1, 2, 3, 4}``.

    Fail-closed conversions (never let a silent success through):

    * ``rc == 0`` + missing/empty ``receipt_path``          -> ``3``
    * ``rc == 0`` + ``payload["error"]`` truthy             -> ``3``
    * ``rc == 0`` + ``payload["ok"] is False``              -> ``4`` when
      ``p0_count > 0`` (P0 block), else ``3``
    * ``rc in {1, 2, 3, 4}``                               -> passthrough
    * any other rc (e.g. ``124`` timeout, ``-9`` killed)    -> ``1``
    """
    try:
        rc = int(rc)
    except (TypeError, ValueError):
        return 1
    if rc == 0:
        if receipt_path is not None:
            p = Path(receipt_path)
            try:
                ok = p.is_file() and p.stat().st_size > 0
            except OSError:
                ok = False
            if not ok:
                return 3
        if isinstance(payload, dict):
            if payload.get("error"):
                return 3
            if payload.get("ok") is False:
                try:
                    p0 = int(payload.get("p0_count", 0))
                except (TypeError, ValueError):
                    p0 = 1
                return 4 if p0 > 0 else 3
        return 0
    if rc in (1, 2, 3, 4):
        return rc
    return 1


if __name__ == "__main__":  # pragma: no cover - manual smoke
    print(json.dumps(rust_caps(), indent=2))