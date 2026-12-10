#!/usr/bin/env python3
"""Unit tests for the vectorized CSC sparse / Thomas-PCG pose-graph solver.

Explicitly guards against asymmetric 4x4 block-transpose bugs in the CSC
assembler (yaw-translation coupling blocks in pose graphs have non-zero entries
in row 3, cols 0..1 while rows 0..1, col 3 are zero), verifies exact parity
between SciPy CSC direct solve, pre-factored Thomas-PCG fallback, and dense
``np.linalg.solve``, and validates vectorized Huber cost/factor assembly.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PKG_SRC = _SCRIPTS_DIR.parent / "src"
_CORE_SRC = _SCRIPTS_DIR.parents[1] / "callis_core" / "src"
for _p in (_PKG_SRC, _CORE_SRC, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from callis_lio_mapping import pose_graph_solver as pgs  # noqa: E402


def _assemble_dense(
    diag: np.ndarray,
    upper: np.ndarray,
    loop_blocks: list,
) -> np.ndarray:
    n = diag.shape[0]
    mat = np.zeros((4 * n, 4 * n), dtype=np.float64)
    for i in range(n):
        mat[4 * i : 4 * (i + 1), 4 * i : 4 * (i + 1)] += diag[i]
    for i in range(n - 1):
        mat[4 * i : 4 * (i + 1), 4 * (i + 1) : 4 * (i + 2)] += upper[i]
        mat[4 * (i + 1) : 4 * (i + 2), 4 * i : 4 * (i + 1)] += upper[i].T
    for li, lj, h_ij, h_ji in loop_blocks:
        mat[4 * li : 4 * (li + 1), 4 * lj : 4 * (lj + 1)] += h_ij
        mat[4 * lj : 4 * (lj + 1), 4 * li : 4 * (li + 1)] += h_ji
    return mat


def _make_pose_graph_like_spd(
    n: int,
    seed: int = 7,
    loop_pairs: tuple = (),
) -> tuple:
    rng = np.random.default_rng(seed)
    diag = np.zeros((n, 4, 4), dtype=np.float64)
    for i in range(n):
        m = rng.normal(0.0, 0.3, size=(4, 4))
        diag[i] = 0.5 * (m + m.T) + 12.0 * np.eye(4)

    upper = np.zeros((max(n - 1, 0), 4, 4), dtype=np.float64)
    for i in range(n - 1):
        # Asymmetric block matching pose-graph Jacobian coupling J_i^T W:
        # row 3 cols 0..1 non-zero, rows 0..1 col 3 identically zero.
        u = np.diag([-1.5, -1.5, -2.0, -1.0])
        u[3, 0] = float(rng.uniform(-1.2, 1.2))
        u[3, 1] = float(rng.uniform(-1.2, 1.2))
        u[0, 3] = 0.0
        u[1, 3] = 0.0
        upper[i] = u

    loops = []
    for li, lj in loop_pairs:
        h_ij = np.diag([-0.8, -0.8, -1.1, -0.6])
        h_ij[3, 0] = float(rng.uniform(-0.9, 0.9))
        h_ij[3, 1] = float(rng.uniform(-0.9, 0.9))
        h_ij[0, 3] = 0.0
        h_ij[1, 3] = 0.0
        loops.append((li, lj, h_ij, h_ij.T))

    dense = _assemble_dense(diag, upper, loops)
    min_eig = float(np.linalg.eigvalsh(dense)[0])
    if min_eig < 1.0:
        shift = (1.5 - min_eig) * np.eye(4)
        diag = diag + shift[None, :, :]
        dense = _assemble_dense(diag, upper, loops)
    rhs = rng.normal(0.0, 2.0, size=(n, 4))
    return diag, upper, loops, rhs, dense


class TestBlockTridiagonalSolver(unittest.TestCase):
    def test_factored_matches_dense_across_sizes(self) -> None:
        for n in (1, 2, 25):
            diag, upper, _, rhs, dense = _make_pose_graph_like_spd(n, seed=10 + n)
            expected = np.linalg.solve(dense, rhs.reshape(-1)).reshape(n, 4)

            c_mod, inv_pivots = pgs.factor_block_tridiagonal_4x4(
                diag, None if n == 1 else upper
            )
            sol_fact = pgs.solve_factored_block_tridiagonal_4x4(
                c_mod, inv_pivots, None if n == 1 else upper, rhs
            )
            sol_compat = pgs.solve_block_tridiagonal_4x4(
                diag, None if n == 1 else upper, rhs
            )
            np.testing.assert_allclose(sol_fact, expected, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(sol_compat, expected, atol=1e-10, rtol=1e-10)

            # Reuse the same factorization on a second RHS
            rhs2 = rhs * -0.5 + 1.25
            expected2 = np.linalg.solve(dense, rhs2.reshape(-1)).reshape(n, 4)
            sol_fact2 = pgs.solve_factored_block_tridiagonal_4x4(
                c_mod, inv_pivots, None if n == 1 else upper, rhs2
            )
            np.testing.assert_allclose(sol_fact2, expected2, atol=1e-10, rtol=1e-10)

    def test_singular_and_non_finite_guards(self) -> None:
        singular = np.zeros((2, 4, 4), dtype=np.float64)
        upper = np.zeros((1, 4, 4), dtype=np.float64)
        with self.assertRaises(np.linalg.LinAlgError):
            pgs.factor_block_tridiagonal_4x4(singular, upper)

        diag_nan = np.eye(4)[None, :, :].copy()
        diag_nan[0, 0, 0] = math.nan
        with self.assertRaises(ValueError):
            pgs.factor_block_tridiagonal_4x4(diag_nan, None)


class TestSparseAndPcgEquivalence(unittest.TestCase):
    def test_sparse_pcg_and_dense_three_way_parity_with_asymmetric_blocks(self) -> None:
        loop_pairs = ((0, 10), (3, 18), (5, 22), (12, 24), (2, 15))
        diag, upper, loops, rhs, dense = _make_pose_graph_like_spd(
            26, seed=99, loop_pairs=loop_pairs
        )
        # Verify upper and loop blocks are genuinely asymmetric
        self.assertGreater(
            float(np.max(np.abs(upper - upper.transpose(0, 2, 1)))), 0.1
        )
        self.assertGreater(
            float(np.max(np.abs(loops[0][2] - loops[0][2].T))), 0.05
        )

        expected = np.linalg.solve(dense, rhs.reshape(-1))

        # 1. Direct SciPy CSC sparse solve (default path)
        sol_sparse = pgs.solve_chain_plus_loops_sparse(diag, upper, loops, rhs)
        np.testing.assert_allclose(sol_sparse, expected, atol=1e-9, rtol=1e-9)

        # 2. Pre-factored Thomas-PCG fallback (forced by temporarily disabling _spsolve)
        orig_spsolve = pgs._spsolve
        try:
            pgs._spsolve = None
            sol_pcg = pgs.solve_chain_plus_loops_sparse(diag, upper, loops, rhs)
        finally:
            pgs._spsolve = orig_spsolve
        np.testing.assert_allclose(sol_pcg, expected, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(sol_sparse, sol_pcg, atol=1e-7, rtol=1e-7)

    def test_empty_loops_and_single_node(self) -> None:
        diag, upper, _, rhs, dense = _make_pose_graph_like_spd(1, seed=3)
        expected = np.linalg.solve(dense, rhs.reshape(-1))
        sol = pgs.solve_chain_plus_loops_sparse(diag, upper, [], rhs)
        np.testing.assert_allclose(sol, expected, atol=1e-10)


class TestVectorizedCostAndFactorAssembly(unittest.TestCase):
    def test_eval_cost_and_assembly_match_scalar_reference(self) -> None:
        rng = np.random.default_rng(123)
        n = 12
        state = rng.normal(0.0, 2.0, size=(n, 4))
        state[:, 3] = rng.uniform(-math.pi, math.pi, size=n)
        rel_dp = rng.normal(0.0, 1.0, size=(n - 1, 3))
        w_xy, w_z, w_yaw = 156.25, 277.78, 10000.0
        gnss_huber = 2.0
        gnss_gate = 6.0

        # Include adjacent (li+1 == lj, li == lj+1) and far loops, plus Huber-clamped loop
        loops = [
            (2, 3, np.array([1.0, -0.5, 0.2]), 0.05, 25.0, 30.0, 400.0, 0.5),
            (6, 5, np.array([-0.8, 0.4, -0.1]), -0.02, 25.0, 30.0, 400.0, 5.0),
            (1, 9, np.array([4.0, 2.0, 0.3]), 0.25, 40.0, 50.0, 500.0, 0.6),
            (8, 2, np.array([-3.0, -1.0, 0.0]), -0.15, 20.0, 25.0, 300.0, 1.2),
        ]

        # GNSS: inlier, Huber-clamped XY, gated XY / active Z, both gated
        gnss = [
            (0, state[0, :3] + np.array([0.2, -0.1, 0.3]), 0.4, 0.7),
            (3, state[3, :3] + np.array([3.0, 1.5, 0.5]), 0.5, 0.8),
            (5, state[5, :3] + np.array([8.0, 0.0, 1.2]), 0.5, 0.8),
            (9, state[9, :3] + np.array([9.0, 9.0, 9.0]), 0.5, 0.8),
        ]

        # Scalar reference cost
        ref_cost = 0.0
        for i in range(n - 1):
            c, s = math.cos(state[i, 3]), math.sin(state[i, 3])
            dp = rel_dp[i]
            rx = (state[i + 1, 0] - state[i, 0]) - (c * dp[0] - s * dp[1])
            ry = (state[i + 1, 1] - state[i, 1]) - (s * dp[0] + c * dp[1])
            rz = (state[i + 1, 2] - state[i, 2]) - dp[2]
            ryaw = (state[i + 1, 3] - state[i, 3] + math.pi) % (2.0 * math.pi) - math.pi
            ref_cost += 0.5 * (w_xy * (rx * rx + ry * ry) + w_z * rz * rz + w_yaw * ryaw * ryaw)
        for li, lj, dp, d_dyaw, lxy, lz, lyaw, hm in loops:
            c, s = math.cos(state[li, 3]), math.sin(state[li, 3])
            rx = (state[lj, 0] - state[li, 0]) - (c * dp[0] - s * dp[1])
            ry = (state[lj, 1] - state[li, 1]) - (s * dp[0] + c * dp[1])
            rz = (state[lj, 2] - state[li, 2]) - dp[2]
            ryaw = (state[lj, 3] - state[li, 3] - d_dyaw + math.pi) % (2.0 * math.pi) - math.pi
            dist = math.sqrt(rx * rx + ry * ry + rz * rz)
            ws = 1.0 if dist <= hm else (hm / max(dist, 1e-6))
            ref_cost += 0.5 * ws * (lxy * (rx * rx + ry * ry) + lz * rz * rz + lyaw * ryaw * ryaw)
        gnss_sq = 0.0
        for idx, enu, sx, sz in gnss:
            err = state[idx, :3] - enu
            gnss_sq += float(np.dot(err, err))
            dxy = math.hypot(err[0], err[1])
            dz = abs(err[2])
            wxy = 1.0 if dxy <= gnss_huber else (gnss_huber / max(dxy, 1e-6))
            wz = 1.0 if dz <= gnss_huber else (gnss_huber / max(dz, 1e-6))
            ref_cost += 0.5 * ((wxy / (sx * sx)) * (err[0] ** 2 + err[1] ** 2) + (wz / (sz * sz)) * (err[2] ** 2))
        ref_rmse = math.sqrt(gnss_sq / len(gnss))

        vec_cost, vec_rmse, vec_n = pgs.eval_pose_graph_cost(
            state, rel_dp, w_xy, w_z, w_yaw, loops, gnss, gnss_huber
        )
        self.assertEqual(vec_n, len(gnss))
        self.assertAlmostEqual(vec_cost, ref_cost, places=10)
        self.assertAlmostEqual(vec_rmse, ref_rmse, places=10)

        # Scalar reference factor assembly
        d_ref = np.zeros((n, 4, 4), dtype=np.float64)
        u_ref = np.zeros((n - 1, 4, 4), dtype=np.float64)
        b_ref = np.zeros((n, 4), dtype=np.float64)
        off_ref = []
        for li, lj, dp, d_dyaw, lxy, lz, lyaw, hm in loops:
            c, s = math.cos(state[li, 3]), math.sin(state[li, 3])
            gx = -s * dp[0] - c * dp[1]
            gy = c * dp[0] - s * dp[1]
            rx = (state[lj, 0] - state[li, 0]) - (c * dp[0] - s * dp[1])
            ry = (state[lj, 1] - state[li, 1]) - (s * dp[0] + c * dp[1])
            rz = (state[lj, 2] - state[li, 2]) - dp[2]
            ryaw = (state[lj, 3] - state[li, 3] - d_dyaw + math.pi) % (2.0 * math.pi) - math.pi
            dist = math.sqrt(rx * rx + ry * ry + rz * rz)
            ws = 1.0 if dist <= hm else (hm / max(dist, 1e-6))
            w_lc = np.array([ws * lxy, ws * lxy, ws * lz, ws * lyaw])
            r = np.array([rx, ry, rz, ryaw])
            j_i = np.array(
                [[-1.0, 0.0, 0.0, -gx], [0.0, -1.0, 0.0, -gy], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, -1.0]]
            )
            h_ii = j_i.T @ (w_lc[:, None] * j_i)
            h_ij = j_i.T * w_lc[None, :]
            d_ref[li] += h_ii
            d_ref[lj, np.arange(4), np.arange(4)] += w_lc
            if lj == li + 1:
                u_ref[li] += h_ij
            elif li == lj + 1:
                u_ref[lj] += h_ij.T
            else:
                off_ref.append((li, lj, h_ij, h_ij.T))
            wr = w_lc * r
            b_ref[li] -= j_i.T @ wr
            b_ref[lj] -= wr
        for idx, enu, sx, sz in gnss:
            err = state[idx, :3] - enu
            dxy = math.hypot(err[0], err[1])
            dz = abs(err[2])
            if dxy <= gnss_gate:
                ws_xy = 1.0 if dxy <= gnss_huber else (gnss_huber / max(dxy, 1e-6))
                w = ws_xy / (sx * sx)
                d_ref[idx, 0, 0] += w
                d_ref[idx, 1, 1] += w
                b_ref[idx, 0] -= w * err[0]
                b_ref[idx, 1] -= w * err[1]
            if dz <= gnss_gate:
                ws_z = 1.0 if dz <= gnss_huber else (gnss_huber / max(dz, 1e-6))
                w = ws_z / (sz * sz)
                d_ref[idx, 2, 2] += w
                b_ref[idx, 2] -= w * err[2]

        d_vec = np.zeros((n, 4, 4), dtype=np.float64)
        u_vec = np.zeros((n - 1, 4, 4), dtype=np.float64)
        b_vec = np.zeros((n, 4), dtype=np.float64)
        off_vec = pgs.assemble_loop_and_gnss_factors(
            state, d_vec, u_vec, b_vec, loops, gnss, gnss_huber, gnss_gate
        )

        np.testing.assert_allclose(d_vec, d_ref, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(u_vec, u_ref, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(b_vec, b_ref, atol=1e-10, rtol=1e-10)
        self.assertEqual(len(off_vec), len(off_ref))
        for (li_v, lj_v, hij_v, hji_v), (li_r, lj_r, hij_r, hji_r) in zip(off_vec, off_ref):
            self.assertEqual((li_v, lj_v), (li_r, lj_r))
            np.testing.assert_allclose(hij_v, hij_r, atol=1e-10)
            np.testing.assert_allclose(hji_v, hji_r, atol=1e-10)

    def test_empty_loops_and_empty_gnss(self) -> None:
        state = np.zeros((3, 4), dtype=np.float64)
        rel_dp = np.zeros((2, 3), dtype=np.float64)
        cost, rmse, count = pgs.eval_pose_graph_cost(
            state, rel_dp, 1.0, 1.0, 1.0, [], [], 2.0
        )
        self.assertEqual((cost, rmse, count), (0.0, 0.0, 0))
        d = np.zeros((3, 4, 4), dtype=np.float64)
        u = np.zeros((2, 4, 4), dtype=np.float64)
        b = np.zeros((3, 4), dtype=np.float64)
        off = pgs.assemble_loop_and_gnss_factors(state, d, u, b, [], [], 2.0, 10.0)
        self.assertEqual(off, [])


if __name__ == "__main__":
    unittest.main()
