"""High-performance pure NumPy/SciPy pose-graph kernels.

This module extracts the numerical hot path of
``scripts/gnss_fusion_core.py::LioGnssPoseGraph.optimize`` into standalone
functions.  The state layout and all normal equations are identical to the
original implementation:

* ``state`` has shape ``(N, 4)`` with columns ``[x, y, z, yaw]``.
* The symmetric Hessian is stored as ``N`` dense ``4x4`` diagonal blocks and
  ``N - 1`` dense ``4x4`` super-diagonal blocks (the sub-diagonal block is the
  transpose of the super-diagonal one).
* Loop closures are extra symmetric ``4x4`` off-diagonal blocks and are passed
  as ``(i, j, H_ij, H_ji)`` tuples, exactly like the original PCG matvec.
* GNSS factors are decoupled XY / Z Huber position factors.

SciPy is entirely optional.  When ``scipy.sparse`` and
``scipy.sparse.linalg.spsolve`` are importable, ``solve_chain_plus_loops_sparse``
assembles the full ``(4N, 4N)`` CSC matrix with vectorised NumPy broadcasting
and performs a direct sparse solve.  Otherwise (or if the sparse solve fails or
returns non-finite values) it falls back to a Thomas-preconditioned CG solver
which factors the block-tridiagonal preconditioner exactly once.

Input conventions for the vectorised factor helpers
---------------------------------------------------
``loop_arrays`` accepted by :func:`eval_pose_graph_cost` and
:func:`assemble_loop_and_gnss_factors` is either

* a tuple/list of eight equally sized arrays
  ``(li, lj, dp, d_dyaw, wxy, wz, wyaw, huber_m)`` where ``li``/``lj`` are
  integer indices, ``dp`` is ``(L, 3)``, and the remaining entries are
  ``(L,)`` arrays; or
* a sequence of per-loop tuples ``(li, lj, dp, d_dyaw, wxy, wz, wyaw,
  huber_m)`` with scalar entries (the natural output of the original
  ``valid_loops`` loop); or
* a single such tuple for one loop.

``gnss_arrays`` is either a tuple ``(idx, enu, sigma_xy, sigma_z)`` of arrays
(``idx`` integer ``(G,)``, ``enu`` ``(G, 3)``, sigmas ``(G,)``, already
including any adaptive noise floor), a sequence of per-factor tuples
``(idx, enu, sigma_xy, sigma_z)``, or a single such tuple.

Safety
------
Non-finite inputs to the linear solvers raise :class:`ValueError`, exactly
singular pivots raise :class:`numpy.linalg.LinAlgError` (mirroring
``numpy.linalg.solve`` in the original code), and invalid loop/GNSS indices or
non-finite factors supplied to the evaluator/assembler are skipped.  The cost
evaluator converts a non-finite total cost to ``inf`` instead of propagating
``NaN``.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import warnings
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

try:  # SciPy is optional: this module must import and run without it.
    import scipy.sparse as _sparse
    from scipy.sparse.linalg import spsolve as _spsolve
except Exception:  # pragma: no cover - depends on the deployment image
    _sparse = None
    _spsolve = None


def _load_cpp_solver_fn() -> Optional[Any]:
    """Load optional C++17 Eigen SimplicialLDLT solver (libcallis_pose_graph_solver.so)."""
    candidates = []
    env_override = os.environ.get("CALLIS_POSE_GRAPH_SOLVER_LIB", "").strip()
    if env_override:
        candidates.append(Path(env_override))
    # Workspace devel/lib location relative to src/callis_lio_mapping/src/callis_lio_mapping/pose_graph_solver.py
    here = Path(__file__).resolve()
    for parent_idx in (3, 4):
        if len(here.parents) > parent_idx:
            ws = here.parents[parent_idx]
            candidates.append(ws / "devel" / "lib" / "libcallis_pose_graph_solver.so")
            candidates.append(ws.parent / "devel" / "lib" / "libcallis_pose_graph_solver.so")
    candidates.append(Path("libcallis_pose_graph_solver.so"))

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if key != "libcallis_pose_graph_solver.so" and not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(key)
            fn = lib.callis_solve_pose_graph_4x4
            fn.argtypes = [
                ctypes.c_int,
                c_dbl_p,
                c_dbl_p,
                ctypes.c_int,
                c_i64_p,
                c_i64_p,
                c_dbl_p,
                c_dbl_p,
                c_dbl_p,
                c_dbl_p,
            ]
            fn.restype = ctypes.c_int
            return fn
        except Exception:
            continue
    return None


_cpp_solve_fn = _load_cpp_solver_fn()

__all__ = [
    "factor_block_tridiagonal_4x4",
    "solve_factored_block_tridiagonal_4x4",
    "solve_block_tridiagonal_4x4",
    "solve_chain_plus_loops_sparse",
    "eval_pose_graph_cost",
    "assemble_loop_and_gnss_factors",
]

_TWO_PI = 2.0 * math.pi
_HUBER_EPS = 1e-6
_B_NORM_EPS = 1e-15
_PAP_EPS = 1e-18
_SIGMA_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# Small array / index helpers
# ---------------------------------------------------------------------------


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Vectorised equivalent of ``(a + pi) % 2pi - pi``."""
    return (angle + math.pi) % _TWO_PI - math.pi


def _as_state(state: Any) -> np.ndarray:
    st = np.asarray(state, dtype=np.float64)
    if st.ndim == 1 and st.size == 4:
        st = st.reshape(1, 4)
    if st.ndim != 2 or st.shape[1] != 4:
        raise ValueError(f"state must have shape (N, 4), got {st.shape}")
    return st


def _as_4x4_stack(blocks: Any, name: str) -> np.ndarray:
    arr = np.asarray(blocks, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4, 4), dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape (N, 4, 4), got {arr.shape}")
    return np.ascontiguousarray(arr)


def _as_upper(upper: Any, n: int) -> np.ndarray:
    if n <= 1:
        if upper is None:
            return np.empty((0, 4, 4), dtype=np.float64)
        arr = np.asarray(upper, dtype=np.float64)
        if arr.size == 0:
            return np.empty((0, 4, 4), dtype=np.float64)
        raise ValueError(
            f"upper must be empty for n={n}, got shape {arr.shape}"
        )
    if upper is None:
        raise ValueError(f"upper is required for n={n}")
    arr = np.asarray(upper, dtype=np.float64)
    if arr.shape != (n - 1, 4, 4):
        raise ValueError(
            f"upper must have shape ({n - 1}, 4, 4), got {arr.shape}"
        )
    return np.ascontiguousarray(arr)


def _as_rhs(rhs: Any, n: int) -> np.ndarray:
    arr = np.asarray(rhs, dtype=np.float64)
    if arr.shape == (n, 4):
        return arr
    if arr.size == 4 * n:
        return arr.reshape(n, 4)
    raise ValueError(f"rhs must have shape ({n}, 4), got {arr.shape}")


def _require_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")


def _invert_pivot(block: np.ndarray, index: int) -> np.ndarray:
    """Invert one 4x4 pivot, translating LAPACK failures into LinAlgError."""
    try:
        inv = np.linalg.inv(block)
    except np.linalg.LinAlgError as exc:  # singular matrix
        raise np.linalg.LinAlgError(
            f"singular 4x4 pivot at block {index} in block-tridiagonal factorisation"
        ) from exc
    if not np.all(np.isfinite(inv)):
        raise np.linalg.LinAlgError(
            f"non-finite 4x4 pivot inverse at block {index}"
        )
    return inv


def _is_scalar_like(value: Any) -> bool:
    """True for Python/NumPy scalars without building a ragged array."""
    if np.isscalar(value):
        return True
    return isinstance(value, np.ndarray) and value.ndim == 0


def _empty_loop_arrays() -> Tuple[np.ndarray, ...]:
    return (
        np.empty(0, dtype=np.int64),  # li
        np.empty(0, dtype=np.int64),  # lj
        np.empty((0, 3), dtype=np.float64),  # dp
        np.empty(0, dtype=np.float64),  # d_dyaw
        np.empty(0, dtype=np.float64),  # wxy
        np.empty(0, dtype=np.float64),  # wz
        np.empty(0, dtype=np.float64),  # wyaw
        np.empty(0, dtype=np.float64),  # huber_m
    )


def _empty_gnss_arrays() -> Tuple[np.ndarray, ...]:
    return (
        np.empty(0, dtype=np.int64),
        np.empty((0, 3), dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )


def _normalize_loop_arrays(loop_arrays: Any, n: int) -> Tuple[np.ndarray, ...]:
    """Normalise packed / per-loop loop-closure inputs into flat arrays.

    Invalid indices, self loops and factors containing NaN/Inf are dropped.
    """
    empty = _empty_loop_arrays()
    if loop_arrays is None:
        return empty
    if isinstance(loop_arrays, np.ndarray) and loop_arrays.size == 0:
        return empty
    try:
        length = len(loop_arrays)
    except TypeError as exc:
        raise TypeError(
            "loop_arrays must be a sequence of loop-closure factors"
        ) from exc
    if length == 0:
        return empty

    packed = False
    if length == 8:
        try:
            a0 = np.asarray(loop_arrays[0], dtype=np.int64)
            a2 = np.asarray(loop_arrays[2], dtype=np.float64)
        except (TypeError, ValueError):
            a0 = a2 = None
        if (
            a0 is not None
            and a0.ndim == 1
            and a2 is not None
            and a2.ndim == 2
            and a2.shape[1] == 3
        ):
            packed = True

    if packed:
        li = np.asarray(loop_arrays[0], dtype=np.int64).reshape(-1)
        lj = np.asarray(loop_arrays[1], dtype=np.int64).reshape(-1)
        dp = np.asarray(loop_arrays[2], dtype=np.float64)
        d_dyaw = np.asarray(loop_arrays[3], dtype=np.float64).reshape(-1)
        wxy = np.asarray(loop_arrays[4], dtype=np.float64).reshape(-1)
        wz = np.asarray(loop_arrays[5], dtype=np.float64).reshape(-1)
        wyaw = np.asarray(loop_arrays[6], dtype=np.float64).reshape(-1)
        huber = np.asarray(loop_arrays[7], dtype=np.float64).reshape(-1)
        count = li.size
        if dp.shape != (count, 3):
            raise ValueError(
                "packed loop_arrays[2] must have shape (L, 3), got "
                f"{dp.shape}"
            )
        if lj.size != count:
            raise ValueError("packed loop_arrays have inconsistent lengths")
        if d_dyaw.size != count or wxy.size != count or wz.size != count:
            raise ValueError("packed loop_arrays have inconsistent lengths")
        if wyaw.size != count or huber.size != count:
            raise ValueError("packed loop_arrays have inconsistent lengths")
    else:
        entries: Sequence[Any]
        if _is_scalar_like(loop_arrays[0]):
            entries = [loop_arrays]  # a single (li, lj, dp, ...) tuple
        else:
            entries = list(loop_arrays)
        count = len(entries)
        if count == 0:
            return empty
        li = np.empty(count, dtype=np.int64)
        lj = np.empty(count, dtype=np.int64)
        dp = np.empty((count, 3), dtype=np.float64)
        d_dyaw = np.empty(count, dtype=np.float64)
        wxy = np.empty(count, dtype=np.float64)
        wz = np.empty(count, dtype=np.float64)
        wyaw = np.empty(count, dtype=np.float64)
        huber = np.empty(count, dtype=np.float64)
        for k, entry in enumerate(entries):
            if len(entry) < 8:
                raise ValueError(
                    "each loop factor must have 8 fields "
                    "(li, lj, dp, d_dyaw, wxy, wz, wyaw, huber_m)"
                )
            li[k] = int(entry[0])
            lj[k] = int(entry[1])
            dp[k] = np.asarray(entry[2], dtype=np.float64).reshape(3)
            d_dyaw[k] = float(entry[3])
            wxy[k] = float(entry[4])
            wz[k] = float(entry[5])
            wyaw[k] = float(entry[6])
            huber[k] = float(entry[7])

    if count == 0:
        return empty

    valid = (
        (li >= 0)
        & (li < n)
        & (lj >= 0)
        & (lj < n)
        & (li != lj)
        & np.isfinite(dp).all(axis=1)
        & np.isfinite(d_dyaw)
        & np.isfinite(wxy)
        & np.isfinite(wz)
        & np.isfinite(wyaw)
        & np.isfinite(huber)
    )
    if not np.all(valid):
        li = li[valid]
        lj = lj[valid]
        dp = dp[valid]
        d_dyaw = d_dyaw[valid]
        wxy = wxy[valid]
        wz = wz[valid]
        wyaw = wyaw[valid]
        huber = huber[valid]
    return li, lj, dp, d_dyaw, wxy, wz, wyaw, huber


def _normalize_gnss_arrays(gnss_arrays: Any, n: int) -> Tuple[np.ndarray, ...]:
    """Normalise packed / per-factor GNSS inputs into flat arrays.

    ``sigma_xy`` / ``sigma_z`` must already include the adaptive noise floor
    used by the caller.  Invalid indices and non-finite factors are dropped.
    """
    empty = _empty_gnss_arrays()
    if gnss_arrays is None:
        return empty
    if isinstance(gnss_arrays, np.ndarray) and gnss_arrays.size == 0:
        return empty
    try:
        length = len(gnss_arrays)
    except TypeError as exc:
        raise TypeError(
            "gnss_arrays must be a sequence of GNSS factors"
        ) from exc
    if length == 0:
        return empty

    packed = False
    if length == 4:
        try:
            a0 = np.asarray(gnss_arrays[0], dtype=np.int64)
            a1 = np.asarray(gnss_arrays[1], dtype=np.float64)
        except (TypeError, ValueError):
            a0 = a1 = None
        if (
            a0 is not None
            and a0.ndim == 1
            and a1 is not None
            and a1.ndim == 2
            and a1.shape[1] == 3
        ):
            packed = True

    if packed:
        idx = np.asarray(gnss_arrays[0], dtype=np.int64).reshape(-1)
        enu = np.asarray(gnss_arrays[1], dtype=np.float64)
        sx = np.asarray(gnss_arrays[2], dtype=np.float64).reshape(-1)
        sz = np.asarray(gnss_arrays[3], dtype=np.float64).reshape(-1)
        count = idx.size
        if enu.shape != (count, 3):
            raise ValueError(
                f"packed gnss_arrays[1] must have shape (G, 3), got {enu.shape}"
            )
        if sx.size != count or sz.size != count:
            raise ValueError("packed gnss_arrays have inconsistent lengths")
    else:
        entries: Sequence[Any]
        if _is_scalar_like(gnss_arrays[0]):
            entries = [gnss_arrays]  # a single (idx, enu, sx, sz) tuple
        else:
            entries = list(gnss_arrays)
        count = len(entries)
        if count == 0:
            return empty
        idx = np.empty(count, dtype=np.int64)
        enu = np.empty((count, 3), dtype=np.float64)
        sx = np.empty(count, dtype=np.float64)
        sz = np.empty(count, dtype=np.float64)
        for k, entry in enumerate(entries):
            if len(entry) < 4:
                raise ValueError(
                    "each GNSS factor must have 4 fields "
                    "(idx, enu, sigma_xy, sigma_z)"
                )
            idx[k] = int(entry[0])
            enu[k] = np.asarray(entry[1], dtype=np.float64).reshape(3)
            sx[k] = float(entry[2])
            sz[k] = float(entry[3])

    if count == 0:
        return empty

    valid = (
        (idx >= 0)
        & (idx < n)
        & np.isfinite(enu).all(axis=1)
        & np.isfinite(sx)
        & np.isfinite(sz)
    )
    if not np.all(valid):
        idx = idx[valid]
        enu = enu[valid]
        sx = sx[valid]
        sz = sz[valid]
    # Guard against a zero/negative sigma producing Inf weights.
    sx = np.maximum(sx, _SIGMA_FLOOR)
    sz = np.maximum(sz, _SIGMA_FLOOR)
    return idx, enu, sx, sz


def _normalize_loop_blocks(
    loop_blocks: Any, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalise solver loop blocks into ``(li, lj, H_ij, H_ji)`` arrays."""
    empty = (
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty((0, 4, 4), dtype=np.float64),
        np.empty((0, 4, 4), dtype=np.float64),
    )
    if loop_blocks is None:
        return empty
    if isinstance(loop_blocks, np.ndarray) and loop_blocks.size == 0:
        return empty
    try:
        length = len(loop_blocks)
    except TypeError as exc:
        raise TypeError("loop_blocks must be a sequence of 4x4 blocks") from exc
    if length == 0:
        return empty

    packed = False
    if length == 4:
        try:
            a0 = np.asarray(loop_blocks[0], dtype=np.int64)
        except (TypeError, ValueError):
            a0 = None
        if a0 is not None and a0.ndim == 1:
            try:
                a2 = np.asarray(loop_blocks[2], dtype=np.float64)
            except (TypeError, ValueError):
                a2 = None
            if a2 is not None and a2.ndim == 3 and a2.shape[1:] == (4, 4):
                packed = True

    if packed:
        li = np.asarray(loop_blocks[0], dtype=np.int64).reshape(-1)
        lj = np.asarray(loop_blocks[1], dtype=np.int64).reshape(-1)
        hij = np.asarray(loop_blocks[2], dtype=np.float64)
        hji = np.asarray(loop_blocks[3], dtype=np.float64)
        count = li.size
        if lj.size != count:
            raise ValueError("packed loop_blocks have inconsistent lengths")
        if hij.shape != (count, 4, 4) or hji.shape != (count, 4, 4):
            raise ValueError(
                "packed loop_blocks must contain (L, 4, 4) H_ij and H_ji"
            )
    else:
        entries: Sequence[Any]
        if _is_scalar_like(loop_blocks[0]):
            entries = [loop_blocks]  # a single (li, lj, H_ij[, H_ji]) tuple
        else:
            entries = list(loop_blocks)
        count = len(entries)
        if count == 0:
            return empty
        li = np.empty(count, dtype=np.int64)
        lj = np.empty(count, dtype=np.int64)
        hij = np.empty((count, 4, 4), dtype=np.float64)
        hji = np.empty((count, 4, 4), dtype=np.float64)
        for k, entry in enumerate(entries):
            if len(entry) < 3:
                raise ValueError(
                    "each loop block must be (li, lj, H_ij[, H_ji])"
                )
            li[k] = int(entry[0])
            lj[k] = int(entry[1])
            hij[k] = np.asarray(entry[2], dtype=np.float64).reshape(4, 4)
            if len(entry) >= 4:
                hji[k] = np.asarray(entry[3], dtype=np.float64).reshape(4, 4)
            else:
                hji[k] = hij[k].T

    if count == 0:
        return empty

    valid = (
        (li >= 0)
        & (li < n)
        & (lj >= 0)
        & (lj < n)
        & (li != lj)
        & np.isfinite(hij).all(axis=(1, 2))
        & np.isfinite(hji).all(axis=(1, 2))
    )
    if not np.all(valid):
        li = li[valid]
        lj = lj[valid]
        hij = hij[valid]
        hji = hji[valid]
    return li, lj, hij, hji


# ---------------------------------------------------------------------------
# Block-tridiagonal Thomas factorisation / solve
# ---------------------------------------------------------------------------


def factor_block_tridiagonal_4x4(
    diag: np.ndarray, upper: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Factor an ``N``-block tridiagonal symmetric matrix once.

    The factorisation performs exactly ``N`` 4x4 inversions (one per pivot).
    The returned factors can be reused by
    :func:`solve_factored_block_tridiagonal_4x4` for many right-hand sides,
    which is what makes the PCG fallback cheap.

    Parameters
    ----------
    diag : (N, 4, 4)
        SPD diagonal blocks.
    upper : (N-1, 4, 4) or None
        Super-diagonal blocks ``H_{i, i+1}``.  The sub-diagonal block is
        ``upper[i].T``.  ``None`` or an empty array is accepted for ``N == 1``.

    Returns
    -------
    c_mod : (max(N-1, 0), 4, 4)
        Modified super-diagonal blocks ``inv(pivot_i) @ upper[i]``.
    inv_pivots : (N, 4, 4)
        Inverse of every Thomas pivot, stored once and reused by every
        forward/back substitution.
    """
    d = _as_4x4_stack(diag, "diag")
    n = d.shape[0]
    if n == 0:
        return (
            np.empty((0, 4, 4), dtype=np.float64),
            np.empty((0, 4, 4), dtype=np.float64),
        )
    u = _as_upper(upper, n)
    _require_finite(d, "diag")
    if u.size:
        _require_finite(u, "upper")

    c_mod = np.empty((n - 1, 4, 4), dtype=np.float64)
    inv_pivots = np.empty((n, 4, 4), dtype=np.float64)

    inv0 = _invert_pivot(d[0], 0)
    inv_pivots[0] = inv0
    if n > 1:
        c_mod[0] = inv0 @ u[0]

    for i in range(1, n):
        lower_i = u[i - 1].T
        pivot = d[i] - lower_i @ c_mod[i - 1]
        inv_pivot = _invert_pivot(pivot, i)
        inv_pivots[i] = inv_pivot
        if i < n - 1:
            c_mod[i] = inv_pivot @ u[i]

    return c_mod, inv_pivots


def solve_factored_block_tridiagonal_4x4(
    c_mod: np.ndarray,
    inv_pivots: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve using a factorisation produced by
    :func:`factor_block_tridiagonal_4x4`.

    Performs one forward and one backward substitution and performs **no**
    4x4 inversion, so it is safe to call inside a PCG iteration loop.

    Parameters
    ----------
    c_mod : (max(N-1, 0), 4, 4)
    inv_pivots : (N, 4, 4)
    upper : (N-1, 4, 4) or None
    rhs : (N, 4)

    Returns
    -------
    x : (N, 4)
    """
    inv_pivots_arr = np.asarray(inv_pivots, dtype=np.float64)
    if inv_pivots_arr.ndim != 3 or inv_pivots_arr.shape[1:] != (4, 4):
        raise ValueError(
            "inv_pivots must have shape (N, 4, 4), got "
            f"{inv_pivots_arr.shape}"
        )
    n = inv_pivots_arr.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float64)

    if c_mod is None:
        c_arr = np.empty((n - 1, 4, 4), dtype=np.float64)
    else:
        c_arr = np.asarray(c_mod, dtype=np.float64)
        if c_arr.size == 0 and n <= 1:
            c_arr = np.empty((n - 1, 4, 4), dtype=np.float64)
        if c_arr.shape != (n - 1, 4, 4):
            raise ValueError(
                f"c_mod must have shape ({n - 1}, 4, 4), got {c_arr.shape}"
            )

    u = _as_upper(upper, n)
    b = _as_rhs(rhs, n)
    _require_finite(inv_pivots_arr, "inv_pivots")
    if c_arr.size:
        _require_finite(c_arr, "c_mod")
    if u.size:
        _require_finite(u, "upper")
    _require_finite(b, "rhs")

    # Forward substitution: d_mod[i] = inv(pivot_i) (rhs_i - L_i d_mod[i-1]).
    d_mod = np.empty((n, 4), dtype=np.float64)
    d_mod[0] = inv_pivots_arr[0] @ b[0]
    for i in range(1, n):
        d_mod[i] = inv_pivots_arr[i] @ (b[i] - u[i - 1].T @ d_mod[i - 1])

    # Backward substitution: x[i] = d_mod[i] - c_mod[i] x[i+1].
    x = np.empty((n, 4), dtype=np.float64)
    x[n - 1] = d_mod[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_mod[i] - c_arr[i] @ x[i + 1]
    return x


def solve_block_tridiagonal_4x4(
    diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Compatibility interface: factor then solve an ``N``-block chain.

    Equivalent to the original ``_solve_block_tridiagonal_4x4`` but using the
    reusable factorisation internally.
    """
    c_mod, inv_pivots = factor_block_tridiagonal_4x4(diag, upper)
    return solve_factored_block_tridiagonal_4x4(c_mod, inv_pivots, upper, rhs)


# ---------------------------------------------------------------------------
# Chain + loop-closure solve: exact sparse direct solve, Thomas-PCG fallback
# ---------------------------------------------------------------------------


def _build_sparse_hessian(
    diag: np.ndarray,
    upper: np.ndarray,
    li: np.ndarray,
    lj: np.ndarray,
    h_ij: np.ndarray,
    h_ji: np.ndarray,
) -> Any:
    """Assemble the full symmetric ``(4N, 4N)`` Hessian as CSC.

    Every row/column/data entry is produced with NumPy broadcasting; there is
    no per-element Python ``append``.  Duplicate ``(row, col)`` entries are
    summed by ``coo_matrix.tocsc()``, which also handles multiple loops sharing
    a keyframe pair.
    """
    n = diag.shape[0]
    dim = 4 * n
    k = np.arange(4, dtype=np.int64)
    base = np.arange(n, dtype=np.int64) * 4

    row_diag = base[:, None, None] + k[None, :, None]
    col_diag = base[:, None, None] + k[None, None, :]
    row_parts = [np.broadcast_to(row_diag, (n, 4, 4)).reshape(-1)]
    col_parts = [np.broadcast_to(col_diag, (n, 4, 4)).reshape(-1)]
    data_parts = [diag.reshape(-1)]

    if n > 1:
        base_upper = base[:-1]
        row_upper = base_upper[:, None, None] + k[None, :, None]
        col_upper = (base_upper + 4)[:, None, None] + k[None, None, :]
        row_parts.append(np.broadcast_to(row_upper, (n - 1, 4, 4)).reshape(-1))
        col_parts.append(np.broadcast_to(col_upper, (n - 1, 4, 4)).reshape(-1))
        data_parts.append(upper.reshape(-1))
        # Sub-diagonal block H_{i+1, i} = upper[i].T: swapping row_upper and
        # col_upper places upper[i, a, b] at H[4*(i+1)+b, 4*i+a] = upper[i].T[b, a].
        row_parts.append(np.broadcast_to(col_upper, (n - 1, 4, 4)).reshape(-1))
        col_parts.append(np.broadcast_to(row_upper, (n - 1, 4, 4)).reshape(-1))
        data_parts.append(upper.reshape(-1))

    count = li.size
    if count:
        row_ij = (li[:, None, None] * 4) + k[None, :, None]
        col_ij = (lj[:, None, None] * 4) + k[None, None, :]
        row_parts.append(np.broadcast_to(row_ij, (count, 4, 4)).reshape(-1))
        col_parts.append(np.broadcast_to(col_ij, (count, 4, 4)).reshape(-1))
        data_parts.append(np.ascontiguousarray(h_ij).reshape(-1))
        # Explicit (lj, li) indexing places h_ji[k, a, b] at H[4*lj+a, 4*li+b].
        row_ji = (lj[:, None, None] * 4) + k[None, :, None]
        col_ji = (li[:, None, None] * 4) + k[None, None, :]
        row_parts.append(np.broadcast_to(row_ji, (count, 4, 4)).reshape(-1))
        col_parts.append(np.broadcast_to(col_ji, (count, 4, 4)).reshape(-1))
        data_parts.append(np.ascontiguousarray(h_ji).reshape(-1))

    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    data = np.concatenate(data_parts)
    return _sparse.coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsc()


def _matvec_chain_plus_loops(
    v: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    li: np.ndarray,
    lj: np.ndarray,
    h_ij: np.ndarray,
    h_ji: np.ndarray,
) -> np.ndarray:
    """Vectorised Hessian matvec (identical to the original PCG matvec)."""
    n = diag.shape[0]
    out = np.einsum("nij,nj->ni", diag, v)
    if n > 1:
        out[:-1] += np.einsum("nij,nj->ni", upper, v[1:])
        out[1:] += np.einsum("nji,nj->ni", upper, v[:-1])
    if li.size:
        np.add.at(out, li, np.einsum("nij,nj->ni", h_ij, v[lj]))
        np.add.at(out, lj, np.einsum("nij,nj->ni", h_ji, v[li]))
    return out


def _solve_chain_plus_loops_pcg(
    diag: np.ndarray,
    upper: np.ndarray,
    li: np.ndarray,
    lj: np.ndarray,
    h_ij: np.ndarray,
    h_ji: np.ndarray,
    rhs: np.ndarray,
    max_iters: int = 30,
    tol: float = 1e-8,
) -> np.ndarray:
    """Thomas-preconditioned CG fallback.

    The block-tridiagonal preconditioner is factored exactly once and every CG
    iteration reuses ``solve_factored_block_tridiagonal_4x4``.
    """
    n = diag.shape[0]
    b_flat = rhs.reshape(-1)
    b_norm = float(np.linalg.norm(b_flat))
    if b_norm < _B_NORM_EPS:
        return np.zeros(4 * n, dtype=np.float64)

    c_mod, inv_pivots = factor_block_tridiagonal_4x4(diag, upper)
    x = solve_factored_block_tridiagonal_4x4(
        c_mod, inv_pivots, upper, rhs
    ).reshape(-1)
    r = b_flat - _matvec_chain_plus_loops(
        x.reshape(n, 4), diag, upper, li, lj, h_ij, h_ji
    ).reshape(-1)
    if float(np.linalg.norm(r)) <= tol * b_norm:
        return x

    z = solve_factored_block_tridiagonal_4x4(
        c_mod, inv_pivots, upper, r.reshape(n, 4)
    ).reshape(-1)
    p = z.copy()
    rz_old = float(np.dot(r, z))

    for _ in range(max_iters):
        ap = _matvec_chain_plus_loops(
            p.reshape(n, 4), diag, upper, li, lj, h_ij, h_ji
        ).reshape(-1)
        pap = float(np.dot(p, ap))
        if pap <= _PAP_EPS:
            break
        alpha = rz_old / pap
        x += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= tol * b_norm:
            break
        z = solve_factored_block_tridiagonal_4x4(
            c_mod, inv_pivots, upper, r.reshape(n, 4)
        ).reshape(-1)
        rz_new = float(np.dot(r, z))
        if abs(rz_old) <= _PAP_EPS:
            break
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
    return x


def solve_chain_plus_loops_sparse(
    diag: np.ndarray,
    upper: np.ndarray,
    loop_blocks: Optional[Sequence[Any]],
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve ``(chain + loop-closure) x = rhs`` exactly or via PCG.

    When SciPy is available the full ``(4N, 4N)`` CSC Hessian is assembled
    vectorised and solved with ``scipy.sparse.linalg.spsolve``.  If SciPy is
    unavailable, the sparse assembly/solve raises, or the sparse result is
    non-finite, the Thomas-preconditioned CG fallback is used.

    Parameters
    ----------
    diag : (N, 4, 4)
    upper : (N-1, 4, 4)
    loop_blocks : sequence of ``(i, j, H_ij, H_ji)`` or ``(i, j, H_ij)``
        Off-diagonal loop-closure blocks.  ``H_ji`` defaults to ``H_ij.T``.
    rhs : (N, 4)

    Returns
    -------
    x : (4*N,)
    """
    d = _as_4x4_stack(diag, "diag")
    n = d.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    u = _as_upper(upper, n)
    b = _as_rhs(rhs, n)
    _require_finite(d, "diag")
    if u.size:
        _require_finite(u, "upper")
    _require_finite(b, "rhs")

    li, lj, h_ij, h_ji = _normalize_loop_blocks(loop_blocks, n)

    if _cpp_solve_fn is not None:
        try:
            c_dbl_p = ctypes.POINTER(ctypes.c_double)
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            d_c = np.ascontiguousarray(d, dtype=np.float64)
            u_c = np.ascontiguousarray(u, dtype=np.float64) if n > 1 else np.empty((0, 4, 4), dtype=np.float64)
            b_c = np.ascontiguousarray(b, dtype=np.float64)
            out_x = np.empty(4 * n, dtype=np.float64)
            n_loops = int(li.size)
            if n_loops > 0:
                li_c = np.ascontiguousarray(li, dtype=np.int64)
                lj_c = np.ascontiguousarray(lj, dtype=np.int64)
                hij_c = np.ascontiguousarray(h_ij, dtype=np.float64)
                hji_c = np.ascontiguousarray(h_ji, dtype=np.float64)
                p_li = li_c.ctypes.data_as(c_i64_p)
                p_lj = lj_c.ctypes.data_as(c_i64_p)
                p_hij = hij_c.ctypes.data_as(c_dbl_p)
                p_hji = hji_c.ctypes.data_as(c_dbl_p)
            else:
                p_li = p_lj = ctypes.cast(0, c_i64_p)
                p_hij = p_hji = ctypes.cast(0, c_dbl_p)
            p_u = u_c.ctypes.data_as(c_dbl_p) if n > 1 else ctypes.cast(0, c_dbl_p)
            rc = int(
                _cpp_solve_fn(
                    int(n),
                    d_c.ctypes.data_as(c_dbl_p),
                    p_u,
                    n_loops,
                    p_li,
                    p_lj,
                    p_hij,
                    p_hji,
                    b_c.ctypes.data_as(c_dbl_p),
                    out_x.ctypes.data_as(c_dbl_p),
                )
            )
            if rc == 0 and np.all(np.isfinite(out_x)):
                return out_x
        except Exception:
            pass

    if _sparse is not None and _spsolve is not None:
        try:
            hessian = _build_sparse_hessian(d, u, li, lj, h_ij, h_ji)
            with warnings.catch_warnings():
                # Singular SuperLU factorisations emit MatrixRankWarning and
                # return NaN; the finite check below routes them to the PCG
                # fallback instead of leaking a warning to the caller.
                warnings.simplefilter("ignore")
                x = _spsolve(hessian, b.reshape(-1))
            x = np.asarray(x, dtype=np.float64).reshape(-1)
            if x.size == 4 * n and np.all(np.isfinite(x)):
                return x
        except Exception:
            # Fall through to the reusable-factorisation PCG solver.
            pass

    return _solve_chain_plus_loops_pcg(d, u, li, lj, h_ij, h_ji, b)


# ---------------------------------------------------------------------------
# Vectorised cost evaluation
# ---------------------------------------------------------------------------


def eval_pose_graph_cost(
    state: np.ndarray,
    rel_dp_arr: np.ndarray,
    w_odom_xy: float,
    w_odom_z: float,
    w_odom_yaw: float,
    loop_arrays: Any,
    gnss_arrays: Any,
    gnss_huber_m: float,
) -> Tuple[float, float, int]:
    """Vectorised equivalent of ``LioGnssPoseGraph.optimize.eval_cost``.

    Computes the odometry chain cost, all loop-closure costs (with the same
    geometric Huber weighting), and the decoupled XY/Z Huber GNSS cost, in
    exactly the same units as the original per-factor loops.

    Parameters
    ----------
    state : (N, 4)
        ``[x, y, z, yaw]`` keyframe states.
    rel_dp_arr : (N-1, 3) or (N-1, 4)
        Relative odometry displacements in the aligned frame.  The optional
        fourth column is the relative yaw measurement; when absent it is zero,
        matching the original ``rel_dyaw`` array.
    w_odom_xy, w_odom_z, w_odom_yaw : float
        Odometry information weights (inverse variances).
    loop_arrays : see module docstring
        Loop-closure factors.  ``dp`` is already expressed in the aligned
        ``base_rots[i]`` frame and ``d_dyaw`` is the already-corrected
        relative yaw, exactly as built by ``optimize``.
    gnss_arrays : see module docstring
        GNSS factors ``(idx, enu, sigma_xy, sigma_z)`` with effective sigmas.
    gnss_huber_m : float
        Shared GNSS Huber threshold.

    Returns
    -------
    cost : float
        Total robust cost (odometry + loops + GNSS).
    gnss_rmse_m : float
        Root-mean-square 3D GNSS residual over all GNSS factors (Huber and
        hard gate are intentionally **not** applied here, matching the
        original ``eval_cost``).
    gnss_count : int
        Number of GNSS factors included.
    """
    st = _as_state(state)
    n = st.shape[0]

    cost = 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if n > 1:
            dp, rel_dyaw = _normalize_odom(rel_dp_arr, n)
            c = np.cos(st[:-1, 3])
            s = np.sin(st[:-1, 3])
            dp0 = dp[:, 0]
            dp1 = dp[:, 1]
            dp2 = dp[:, 2]
            pred_dx = c * dp0 - s * dp1
            pred_dy = s * dp0 + c * dp1
            rx = (st[1:, 0] - st[:-1, 0]) - pred_dx
            ry = (st[1:, 1] - st[:-1, 1]) - pred_dy
            rz = (st[1:, 2] - st[:-1, 2]) - dp2
            ryaw = _wrap_angle((st[1:, 3] - st[:-1, 3]) - rel_dyaw)
            cost += 0.5 * float(
                np.sum(
                    w_odom_xy * (rx * rx + ry * ry)
                    + w_odom_z * rz * rz
                    + w_odom_yaw * ryaw * ryaw
                )
            )

        li, lj, dp, d_dyaw, wxy, wz, wyaw, huber = _normalize_loop_arrays(
            loop_arrays, n
        )
        if li.size:
            c = np.cos(st[li, 3])
            s = np.sin(st[li, 3])
            dp0 = dp[:, 0]
            dp1 = dp[:, 1]
            dp2 = dp[:, 2]
            pred_dx = c * dp0 - s * dp1
            pred_dy = s * dp0 + c * dp1
            rx = (st[lj, 0] - st[li, 0]) - pred_dx
            ry = (st[lj, 1] - st[li, 1]) - pred_dy
            rz = (st[lj, 2] - st[li, 2]) - dp2
            ryaw = _wrap_angle((st[lj, 3] - st[li, 3]) - d_dyaw)
            dist = np.sqrt(rx * rx + ry * ry + rz * rz)
            scale = np.where(
                dist <= huber, 1.0, huber / np.maximum(dist, _HUBER_EPS)
            )
            loop_term = (
                wxy * (rx * rx + ry * ry)
                + wz * rz * rz
                + wyaw * ryaw * ryaw
            )
            cost += 0.5 * float(np.sum(scale * loop_term))

        gidx, genu, sx, sz = _normalize_gnss_arrays(gnss_arrays, n)
        gnss_count = int(gidx.size)
        gnss_sq = 0.0
        if gnss_count:
            err = st[gidx, :3] - genu
            gnss_sq = float(np.sum(err * err))
            dist_xy = np.hypot(err[:, 0], err[:, 1])
            dist_z = np.abs(err[:, 2])
            huber = float(gnss_huber_m)
            scale_xy = np.where(
                dist_xy <= huber,
                1.0,
                huber / np.maximum(dist_xy, _HUBER_EPS),
            )
            scale_z = np.where(
                dist_z <= huber,
                1.0,
                huber / np.maximum(dist_z, _HUBER_EPS),
            )
            cost += 0.5 * float(
                np.sum(
                    (scale_xy / (sx * sx))
                    * (err[:, 0] * err[:, 0] + err[:, 1] * err[:, 1])
                    + (scale_z / (sz * sz)) * (err[:, 2] * err[:, 2])
                )
            )

    gnss_rmse = math.sqrt(gnss_sq / gnss_count) if gnss_count else 0.0
    if not math.isfinite(cost):
        cost = math.inf
    if not math.isfinite(gnss_rmse):
        gnss_rmse = 0.0
    return float(cost), float(gnss_rmse), int(gnss_count)


def _normalize_odom(
    rel_dp_arr: Any, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    if n <= 1:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    arr = np.asarray(rel_dp_arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < (n - 1):
        raise ValueError(
            "rel_dp_arr must have shape (N-1, 3) or (N-1, 4), got "
            f"{arr.shape} for N={n}"
        )
    dp = arr[: n - 1, :3]
    if arr.shape[1] >= 4:
        rel_dyaw = arr[: n - 1, 3]
    else:
        rel_dyaw = np.zeros(n - 1, dtype=np.float64)
    return dp, rel_dyaw


# ---------------------------------------------------------------------------
# Vectorised factor assembly
# ---------------------------------------------------------------------------


def assemble_loop_and_gnss_factors(
    state: np.ndarray,
    diag_blocks: np.ndarray,
    upper_blocks: np.ndarray,
    b: np.ndarray,
    loop_arrays: Any,
    gnss_arrays: Any,
    gnss_huber_m: float,
    gnss_hard_gate_m: float,
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Vectorised loop-closure + GNSS factor assembly.

    Adds the same normal-equation contributions as the two per-factor loops in
    ``LioGnssPoseGraph.optimize``:

    * loop factors: ``J_i^T W J_i`` to ``diag[i]``, ``W`` to ``diag[j]``,
      ``J_i^T W`` to the block-tridiagonal off-diagonal (when ``|i-j| == 1``)
      or to the returned ``loop_offdiag`` list, and ``-J_i^T W r`` / ``-W r``
      to the right-hand side;
    * GNSS factors: decoupled XY/Z Huber weights with the original hard gate
      (a factor is skipped only when **both** XY and Z residuals exceed the
      gate).

    ``diag_blocks``, ``upper_blocks`` and ``b`` are modified in place and must
    be writable ``float64`` arrays of shapes ``(N, 4, 4)``, ``(N-1, 4, 4)``
    and ``(N, 4)``.  The odometry chain and the first-keyframe yaw prior are
    assembled by the caller before invoking this function, exactly as in the
    original code.

    Returns
    -------
    loop_offdiag : list of ``(i, j, H_ij, H_ji)``
        Non-adjacent loop-closure blocks, ready for
        :func:`solve_chain_plus_loops_sparse`.
    """
    st = _as_state(state)
    n = st.shape[0]

    d = np.asarray(diag_blocks, dtype=np.float64)
    if d.shape != (n, 4, 4):
        raise ValueError(
            f"diag_blocks must have shape ({n}, 4, 4), got {d.shape}"
        )
    u = np.asarray(upper_blocks, dtype=np.float64)
    if u.shape != (max(n - 1, 0), 4, 4):
        raise ValueError(
            "upper_blocks must have shape "
            f"({max(n - 1, 0)}, 4, 4), got {u.shape}"
        )
    rhs = np.asarray(b, dtype=np.float64)
    if rhs.shape != (n, 4):
        raise ValueError(f"b must have shape ({n}, 4), got {rhs.shape}")

    if n == 0:
        return []
    if not np.all(np.isfinite(st)):
        raise ValueError("state contains NaN or Inf")

    loop_offdiag: List[Tuple[int, int, np.ndarray, np.ndarray]] = []

    # ---------------------------------------------------------------- loops
    li, lj, dp, d_dyaw, wxy, wz, wyaw, huber = _normalize_loop_arrays(
        loop_arrays, n
    )
    if li.size:
        c = np.cos(st[li, 3])
        s = np.sin(st[li, 3])
        dp0 = dp[:, 0]
        dp1 = dp[:, 1]
        dp2 = dp[:, 2]
        pred_dx = c * dp0 - s * dp1
        pred_dy = s * dp0 + c * dp1
        d_pred_dx_dyaw = -s * dp0 - c * dp1
        d_pred_dy_dyaw = c * dp0 - s * dp1

        rx = (st[lj, 0] - st[li, 0]) - pred_dx
        ry = (st[lj, 1] - st[li, 1]) - pred_dy
        rz = (st[lj, 2] - st[li, 2]) - dp2
        ryaw = _wrap_angle((st[lj, 3] - st[li, 3]) - d_dyaw)
        dist = np.sqrt(rx * rx + ry * ry + rz * rz)
        scale = np.where(
            dist <= huber, 1.0, huber / np.maximum(dist, _HUBER_EPS)
        )
        w_lc = np.column_stack(
            (scale * wxy, scale * wxy, scale * wz, scale * wyaw)
        )
        r = np.column_stack((rx, ry, rz, ryaw))

        # j_i is the sparse Jacobian of the residual w.r.t. keyframe i.
        j_i = np.zeros((li.size, 4, 4), dtype=np.float64)
        j_i[:, 0, 0] = -1.0
        j_i[:, 1, 1] = -1.0
        j_i[:, 2, 2] = -1.0
        j_i[:, 3, 3] = -1.0
        j_i[:, 0, 3] = -d_pred_dx_dyaw
        j_i[:, 1, 3] = -d_pred_dy_dyaw

        # h_ii = J_i^T W J_i, h_ij = J_i^T W (J_j is identity).
        h_ii = np.einsum("lki,lk,lkj->lij", j_i, w_lc, j_i)
        h_ij = j_i.transpose(0, 2, 1) * w_lc[:, None, :]

        np.add.at(d, li, h_ii)

        # diag[j] += W (the identity Jacobian of keyframe j).
        diag_j = np.zeros((li.size, 4, 4), dtype=np.float64)
        diag_j[:, 0, 0] = w_lc[:, 0]
        diag_j[:, 1, 1] = w_lc[:, 1]
        diag_j[:, 2, 2] = w_lc[:, 2]
        diag_j[:, 3, 3] = w_lc[:, 3]
        np.add.at(d, lj, diag_j)

        wr = w_lc * r
        np.add.at(rhs, li, -np.einsum("lki,lk->li", j_i, wr))
        np.add.at(rhs, lj, -wr)

        adjacent_next = lj == (li + 1)
        if np.any(adjacent_next):
            np.add.at(u, li[adjacent_next], h_ij[adjacent_next])
        adjacent_prev = li == (lj + 1)
        if np.any(adjacent_prev):
            np.add.at(
                u,
                lj[adjacent_prev],
                np.swapaxes(h_ij[adjacent_prev], 1, 2),
            )

        far = ~(adjacent_next | adjacent_prev)
        if np.any(far):
            li_far = li[far]
            lj_far = lj[far]
            h_far = h_ij[far]
            loop_offdiag = [
                (
                    int(li_far[k]),
                    int(lj_far[k]),
                    h_far[k],
                    h_far[k].T,
                )
                for k in range(li_far.size)
            ]

    # ---------------------------------------------------------------- GNSS
    gidx, genu, sx, sz = _normalize_gnss_arrays(gnss_arrays, n)
    if gidx.size:
        err = st[gidx, :3] - genu
        dist_xy = np.hypot(err[:, 0], err[:, 1])
        dist_z = np.abs(err[:, 2])
        gate = math.inf if gnss_hard_gate_m is None else float(
            gnss_hard_gate_m
        )
        huber = float(gnss_huber_m)

        active_xy = dist_xy <= gate
        active_z = dist_z <= gate

        if np.any(active_xy):
            idx_xy = gidx[active_xy]
            err_xy = err[active_xy]
            scale_xy = np.where(
                dist_xy[active_xy] <= huber,
                1.0,
                huber / np.maximum(dist_xy[active_xy], _HUBER_EPS),
            )
            w_xy = scale_xy / (sx[active_xy] * sx[active_xy])
            np.add.at(d[:, 0, 0], idx_xy, w_xy)
            np.add.at(d[:, 1, 1], idx_xy, w_xy)
            np.add.at(rhs[:, 0], idx_xy, -w_xy * err_xy[:, 0])
            np.add.at(rhs[:, 1], idx_xy, -w_xy * err_xy[:, 1])

        if np.any(active_z):
            idx_z = gidx[active_z]
            err_z = err[active_z]
            scale_z = np.where(
                dist_z[active_z] <= huber,
                1.0,
                huber / np.maximum(dist_z[active_z], _HUBER_EPS),
            )
            w_z = scale_z / (sz[active_z] * sz[active_z])
            np.add.at(d[:, 2, 2], idx_z, w_z)
            np.add.at(rhs[:, 2], idx_z, -w_z * err_z[:, 2])

    return loop_offdiag