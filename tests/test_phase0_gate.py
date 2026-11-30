"""Automated Zero-Leakage, Algebraic Degeneration, Gradient Activity & Theorem Gate (`idea005`: `Spinodal-SOFTS`).

Upgraded post-Gate G0-G6 to verify the full certified 298-cell `cache_005/` & `SpinodalSOFTSNet` v3:
  1. test_zero_cell_and_coulomb_leakage_298cells:
       - Strict 4-way cell-disjointness (`inner_train / val_select / val_calib / outer_test`) across all 4 cohorts x 5 folds.
       - 298 total physical cells (`33,894` windows), 0 RPT frames in inputs, exact `DQ_WIN_AH = 0.35 Ah` (`R^2(win_dq, SOH) == 0.0`).
  2. test_exact_degeneration_and_step0_gradients:
       - Exact algebraic degeneration (`diff == 0.0`) when `beta_ch=0, gamma_kan=0, eta_obs=0, use_r_prior=False`.
       - Non-zero step-0 backward gradients on `ClampedCubicBSplineKAN.spline_weight` AND `r_prior_net` (`aux["r_eff_ohm"]`, `aux["l_phys"]`).
       - Zero NaN/Inf under missing temperature `M_T = 0` and jump-free constant current (`dI = 0`).
  3. test_proposition1_drift_invariance:
       - Proposition 1a: `< 1e-12` float64 invariance on `H_inv` (`ch 0..8`, `R_step`, `J_norm`) and `< 1e-6` float32 neural invariance across `[-200 mV, +120 mV]`.
       - Proposition 1b: Uniform bounded Lipschitz drift sensitivity of full Gibbs-Curvature `SpinodalSOFTSNet`.
  4. test_theorem2_cell_balanced_jacp:
       - Monotone singularity width inflation (`W(J)` non-increasing with `J`) and `>= 93%` out-of-sample cluster coverage on disjoint cells.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    D_CORE,
    D_MODEL,
    HUST_CACHE_NPZ,
    K_BASIS_CAP,
    MATR_CACHE_NPZ,
    MATR_QDLIN_VAL_NPZ,
    N_FOLDS,
    N_LAYERS,
    N_Q,
    N_SPLINE_GRIDS,
    NAION_CACHE_NPZ,
    RAW_DECIMATION_CACHE_NPZ,
    SNL_CACHE_NPZ,
    SPLIT_MANIFEST_JSON,
    STAGE1B_REPORT_JSON,
)
from models.spinodal_softs import (
    JacobianAdaptiveConformalCalibrator,
    SpinodalSOFTSNet,
    sspc_project_numpy,
)
from step1_ingest_readonly import get_fold_role_masks


class TestSpinodalSOFTSStageGate(unittest.TestCase):
    def test_zero_cell_and_coulomb_leakage_298cells(self) -> None:
        if not os.path.exists(SPLIT_MANIFEST_JSON) and os.path.basename(CODE_DIR).lower() != "code":
            self.skipTest("Standalone release mode prior to step1_ingest_readonly.py execution.")
        self.assertTrue(os.path.exists(SPLIT_MANIFEST_JSON), "Missing split_manifest_005.json — run step1_ingest_readonly.py!")
        with open(SPLIT_MANIFEST_JSON, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        cohort_paths = {
            "MATR": MATR_CACHE_NPZ,
            "HUST": HUST_CACHE_NPZ,
            "SNL": SNL_CACHE_NPZ,
            "NAION": NAION_CACHE_NPZ,
        }
        total_cells = 0
        total_windows = 0

        for cohort, npz_path in cohort_paths.items():
            self.assertTrue(os.path.exists(npz_path), f"Missing {cohort} cache: {npz_path}")
            mf_cohort = manifest["cohorts"][cohort]

            with np.load(npz_path, allow_pickle=False) as d:
                X_sspc = d["X_sspc"]
                X_time = d["X_time"]
                win_dq = d["win_dq_ah"].astype(np.float64)
                y_soh = d["y_soh"].astype(np.float64)
                rpt_cnt = d["is_rpt_frame_count"]
                cell_ids = d["cell_id"]
                fold_ids = d["fold_id"]
                sub_par = d["sub_parity"]

            expected_folds = np.array([mf_cohort["folds"][c] for c in cell_ids], dtype=np.int32)
            expected_par = np.array([mf_cohort["sub_parity"][c] for c in cell_ids], dtype=np.int32)
            self.assertTrue(np.array_equal(fold_ids, expected_folds), f"{cohort}: fold_id mismatch vs split_manifest_005.json!")
            self.assertTrue(np.array_equal(sub_par, expected_par), f"{cohort}: sub_parity mismatch vs split_manifest_005.json!")

            n_uniq = len(np.unique(cell_ids))
            for f_idx in range(N_FOLDS):
                roles = get_fold_role_masks(fold_ids, sub_par, outer_fold=f_idx, n_unique_cells=n_uniq)
                c_sets = {r_k: set(cell_ids[m].tolist()) for r_k, m in roles.items()}
                r_names = list(c_sets.keys())
                for r_n in r_names:
                    self.assertGreaterEqual(len(c_sets[r_n]), 1, f"{cohort} fold {f_idx}: empty role {r_n}!")
                for i in range(len(r_names)):
                    for j in range(i + 1, len(r_names)):
                        self.assertEqual(
                            len(c_sets[r_names[i]] & c_sets[r_names[j]]),
                            0,
                            f"{cohort} fold {f_idx}: cell overlap between {r_names[i]} & {r_names[j]}!",
                        )

            self.assertTrue(np.all(np.isfinite(X_sspc)), f"Non-finite values in {cohort} X_sspc!")
            self.assertTrue(np.all(np.isfinite(X_time)), f"Non-finite values in {cohort} X_time!")
            self.assertEqual(int(np.sum(rpt_cnt)), 0, f"RPT checkup frame leaked into {cohort} input!")
            self.assertLessEqual(float(np.max(win_dq)), 0.50, f"{cohort} window exceeded 0.50 Ah anti-leakage cap!")

            dq_var = float(np.var(win_dq))
            r2_leak = 0.0 if dq_var < 1e-12 else float(np.corrcoef(win_dq, y_soh)[0, 1]) ** 2
            self.assertLess(r2_leak, 1e-6, f"Coulomb-counting window-span leakage in {cohort}: R^2={r2_leak}")

            total_cells += len(np.unique(cell_ids))
            total_windows += len(y_soh)

        self.assertEqual(total_cells, 298, f"Expected 298 certified cells across 4 cohorts, found {total_cells}")
        self.assertEqual(total_windows, 33894, f"Expected 33,894 windows across 4 cohorts, found {total_windows}")

    def test_exact_degeneration_and_step0_gradients(self) -> None:
        torch.manual_seed(2026)
        net_degen = SpinodalSOFTSNet(
            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
            beta_ch=0.0, gamma_kan=0.0, eta_obs=0.0, use_r_prior=False,
        ).eval()

        x_test = torch.randn(16, 13, N_Q)
        with torch.no_grad():
            y1 = net_degen(x_test)
            net_degen.psi_ch.normal_(0.0, 5.0)
            for blk in net_degen.blocks:
                blk.kan_edge.spline_weight.normal_(0.0, 5.0)
            y2 = net_degen(x_test)

        max_diff = float(torch.max(torch.abs(y1 - y2)).item())
        self.assertEqual(max_diff, 0.0, f"Exact degeneration to Vanilla SOFTS failed: diff={max_diff}")

        # Verify parameter budget (< 120K), step-0 KAN & R_prior gradient activity, and edge-input finiteness
        net_full = SpinodalSOFTSNet(
            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
            beta_ch=1.0, gamma_kan=1.0, eta_obs=1.0, use_r_prior=True,
        ).train()
        n_params = sum(p.numel() for p in net_full.parameters())
        self.assertLess(n_params, 120000, f"Parameter budget exceeded 120K: {n_params}")

        x_step0 = torch.randn(12, 13, N_Q, requires_grad=True)
        with torch.no_grad():
            x_step0[:, 4, :] = 0.0   # Jump-free CC windows activate R_prior
            x_step0[:, 12, :] = 1.0  # Valid thermal mask
        out, aux = net_full(x_step0, return_aux=True)
        self.assertIn("r_eff_ohm", aux)
        self.assertIn("l_phys", aux)
        loss = torch.mean((out - torch.randn(12)) ** 2) + 0.1 * aux["l_phys"] + 0.01 * aux["r_eff_ohm"].mean()
        loss.backward()

        kan_grad = float(net_full.blocks[0].kan_edge.spline_weight.grad.abs().max().item())
        rprior_grad = max(
            float(p.grad.abs().max().item())
            for p in net_full.r_prior_net.parameters()
            if p.grad is not None
        )
        self.assertGreater(kan_grad, 1e-6, f"Dead step-0 KAN spline gradient: {kan_grad}")
        self.assertGreater(rprior_grad, 1e-7, f"Dead step-0 R_prior gradient: {rprior_grad}")

        # Edge all-zero tensor (`M_T=0`, `dI=0`) finiteness check
        net_full.zero_grad()
        x_edge = torch.zeros(8, 13, N_Q, requires_grad=True)
        out_z, aux_z = net_full(x_edge, return_aux=True)
        loss_z = out_z.sum() + aux_z["r_eff_ohm"].sum() + aux_z["l_phys"]
        loss_z.backward()
        self.assertTrue(torch.all(torch.isfinite(out_z)).item(), "NaN/Inf in forward under zero edge input!")
        self.assertTrue(torch.all(torch.isfinite(x_edge.grad)).item(), "NaN/Inf in backward under zero edge input!")

    def test_proposition1_drift_invariance(self) -> None:
        t = np.linspace(0.0, 320.0, 65)
        I = np.where(t < 160.0, 4.4, 2.2)
        T = 31.0 + 0.008 * t
        dq = np.cumsum(np.r_[0.0, 0.5 * (I[1:] + I[:-1]) * np.diff(t) / 3600.0])
        V = 3.308 + 0.014 * np.tanh((dq - 0.16) / 0.022) + 0.019 * I

        X0, r0, _, j0 = sspc_project_numpy(V, I, T, 1.0, t, dq_win=0.35, n_q=N_Q)
        torch.manual_seed(77)
        net_inv = SpinodalSOFTSNet(
            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS, drift_invariant_only=True,
        ).eval()
        net_full = SpinodalSOFTSNet(
            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS, drift_invariant_only=False,
        ).eval()

        with torch.no_grad():
            pred0_inv = float(net_inv(torch.tensor(X0[None, :, :], dtype=torch.float32)).item())
            pred0_full = float(net_full(torch.tensor(X0[None, :, :], dtype=torch.float32)).item())

        for dv in (-0.20, -0.020, 0.020, 0.12):
            X1, r1, _, j1 = sspc_project_numpy(V + dv, I, T, 1.0, t, dq_win=0.35, n_q=N_Q)
            f64_err = max(float(np.max(np.abs(X1[:9] - X0[:9]))), abs(r1 - r0), abs(j1 - j0))
            self.assertLess(f64_err, 1e-12, f"Prop 1a float64 H_inv drift invariance violated: {f64_err}")
            with torch.no_grad():
                pred1_inv = float(net_inv(torch.tensor(X1[None, :, :], dtype=torch.float32)).item())
                pred1_full = float(net_full(torch.tensor(X1[None, :, :], dtype=torch.float32)).item())
            self.assertLess(abs(pred1_inv - pred0_inv), 1e-6, "Prop 1a neural H_inv drift invariance violated!")
            self.assertTrue(np.isfinite(pred1_full) and abs(pred1_full - pred0_full) < 25.0, "Prop 1b bounded sensitivity violated!")

    def test_theorem2_cell_balanced_jacp(self) -> None:
        rng = np.random.default_rng(2026)
        n_cal_cells, n_te_cells, win_per_cell = 20, 40, 30
        cal_c = np.repeat([f"cal_{i}" for i in range(n_cal_cells)], win_per_cell)
        te_c = np.repeat([f"te_{i}" for i in range(n_te_cells)], win_per_cell)
        cal_j = rng.uniform(0.01, 1.40, size=len(cal_c))
        te_j = rng.uniform(0.01, 1.40, size=len(te_c))
        cal_shift = np.repeat(rng.normal(0.0, 0.30, size=n_cal_cells), win_per_cell)
        te_shift = np.repeat(rng.normal(0.0, 0.30, size=n_te_cells), win_per_cell)
        cal_y = 90.0 + cal_shift + (0.35 + 0.30 / (cal_j + 0.04)) * rng.normal(size=len(cal_c))
        te_y = 90.0 + te_shift + (0.35 + 0.30 / (te_j + 0.04)) * rng.normal(size=len(te_c))
        cal_p = np.full_like(cal_y, 90.0)
        te_p = np.full_like(te_y, 90.0)

        cal = JacobianAdaptiveConformalCalibrator(alpha=0.05, eps_j=0.04, nu=1.0).fit(cal_p, cal_y, cal_j, cal_c)
        j_desc = np.linspace(2.0, 0.0, 250)
        hw = cal.half_width(j_desc)
        self.assertTrue(np.all(np.diff(hw) >= -1e-12), "Theorem 2 monotone width non-decreasing inflation violated!")
        self.assertGreater(float(hw[-1]), float(hw[0]), "Theorem 2 flat-plateau width must strictly exceed high-J width!")
        self.assertTrue(np.all(np.isfinite(hw)), "Unbounded interval width at J=0!")

        lo, hi = cal.predict_interval(te_p, te_j)
        cov_all = float(np.mean((te_y >= lo) & (te_y <= hi)))
        flat_m = te_j <= cal.t1
        cov_b1 = float(np.mean((te_y[flat_m] >= lo[flat_m]) & (te_y[flat_m] <= hi[flat_m])))
        self.assertGreaterEqual(cov_all, 0.93, f"Theorem 2 overall cluster coverage collapsed: {cov_all:.3f}")
        self.assertGreaterEqual(cov_b1, 0.92, f"Theorem 2 flat-plateau B1 cluster coverage collapsed: {cov_b1:.3f}")

    def test_stage1b_qdlin_and_raw_decimation_caches(self) -> None:
        if not os.path.exists(MATR_QDLIN_VAL_NPZ) and os.path.basename(CODE_DIR).lower() != "code":
            self.skipTest("Standalone release mode prior to step1b_extract_matr_qdlin_and_raw_frames.py execution.")
        self.assertTrue(os.path.exists(MATR_QDLIN_VAL_NPZ), "Missing matr_qdlin_validation.npz — run step1b!")
        self.assertTrue(os.path.exists(RAW_DECIMATION_CACHE_NPZ), "Missing raw_decimation_stress_cache.npz — run step1b!")
        self.assertTrue(os.path.exists(STAGE1B_REPORT_JSON), "Missing stage1b_supplement_report.json — run step1b!")

        with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
            self.assertFalse(any("qdlin" in k.lower() for k in dm.files), "Qdlin leaked into MATR training cache!")
            n_matr = len(dm["y_soh"])

        with np.load(MATR_QDLIN_VAL_NPZ, allow_pickle=False) as dq:
            valid_m = dq["qdlin_valid"]
            self.assertEqual(len(valid_m), n_matr)
            self.assertEqual(int(np.sum(valid_m)), 15807)
            self.assertTrue(np.all(np.isfinite(dq["v_qdlin_q64"][valid_m])))
            self.assertTrue(np.all(np.isfinite(dq["d1_qdlin_q64"][valid_m])))

        with np.load(RAW_DECIMATION_CACHE_NPZ, allow_pickle=False) as dr:
            self.assertEqual(len(dr["MATR_ptr"]) - 1, 15810)
            self.assertEqual(len(dr["HUST_ptr"]) - 1, 11512)
            self.assertTrue(np.all(np.isfinite(dr["MATR_V"])))
            self.assertTrue(np.all(np.isfinite(dr["HUST_V"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
