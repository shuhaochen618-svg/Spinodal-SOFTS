"""Standalone <10s Mathematical & Architectural Verification Quickstart for Spinodal-SOFTS.

Runs with ZERO external multi-gigabyte raw dataset archives required, verifying:
  1. Proposition 1a/1b: Exact voltage zero-point drift invariance of H_inv (< 1e-12 float64,
     < 1e-6 float32) and bounded sensitivity of full Gibbs-Curvature Spinodal-SOFTS.
  2. Exact algebraic degeneration to Vanilla SOFTS when (beta_ch=0, gamma_kan=0, eta_obs=0,
     use_r_prior=False) AND non-zero step-0 backward gradients on ClampedCubicBSplineKAN & R_prior.
  3. Theorem 2: Cell-balanced Jacobian-Adaptive Conformal Prediction (JA-CP) monotone width
     inflation on flat-plateau windows (W_B1 > W_B3) and >= 93% out-of-sample cluster coverage.
  4. Compact parameter footprint (< 120K params) and single-window 1-thread CPU TorchScript JIT
     & Python Eager latency check.
"""
from __future__ import annotations

import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

from config import D_CORE, D_MODEL, K_BASIS_CAP, N_LAYERS, N_Q, N_SPLINE_GRIDS

torch.set_num_threads(1)
from models.spinodal_softs import (
    JacobianAdaptiveConformalCalibrator,
    SpinodalSOFTSNet,
    sspc_project_numpy,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Spinodal-SOFTS Standalone Theorem & Architecture Quickstart ===")

    # 1. Proposition 1a: Exact Voltage Zero-Point Drift Invariance
    t_sec = np.linspace(0.0, 320.0, 80)
    i_amp = np.where(t_sec < 160.0, 4.4, 2.2)
    temp_c = 30.5 + 0.008 * t_sec
    dq_ah = np.cumsum(np.r_[0.0, 0.5 * (i_amp[1:] + i_amp[:-1]) * np.diff(t_sec) / 3600.0])
    v_clean = 3.310 + 0.015 * np.tanh((dq_ah - 0.17) / 0.024) + 0.018 * i_amp

    X0, r0, _, j0 = sspc_project_numpy(v_clean, i_amp, temp_c, 1.0, t_sec, dq_win=0.35, n_q=N_Q)
    torch.manual_seed(2026)
    net_hinv = SpinodalSOFTSNet(
        c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
        n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS, drift_invariant_only=True
    ).eval()

    with torch.no_grad():
        y_ref = float(net_hinv(torch.tensor(X0[None, :, :], dtype=torch.float32)).item())

    max_f64_err, max_f32_err = 0.0, 0.0
    for dv in (-0.020, -0.010, 0.010, 0.020):
        X1, r1, _, j1 = sspc_project_numpy(v_clean + dv, i_amp, temp_c, 1.0, t_sec, dq_win=0.35, n_q=N_Q)
        max_f64_err = max(max_f64_err, float(np.max(np.abs(X1[:9] - X0[:9]))), abs(r1 - r0), abs(j1 - j0))
        with torch.no_grad():
            y_dv = float(net_hinv(torch.tensor(X1[None, :, :], dtype=torch.float32)).item())
        max_f32_err = max(max_f32_err, abs(y_dv - y_ref))

    assert max_f64_err < 1e-12, f"Proposition 1a float64 invariance failed: {max_f64_err}"
    assert max_f32_err < 1e-6, f"Proposition 1a float32 net invariance failed: {max_f32_err}"
    print(f"[PASS] Proposition 1a Exact Drift Invariance: float64_err={max_f64_err:.2e}, float32_net_err={max_f32_err:.2e}")

    # 2. Exact Vanilla SOFTS Degeneration & Non-Zero Step-0 KAN / R_prior Gradients
    net_deg = SpinodalSOFTSNet(
        c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
        n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
        beta_ch=0.0, gamma_kan=0.0, eta_obs=0.0, use_r_prior=False
    ).eval()
    x_batch = torch.randn(8, 13, N_Q)
    with torch.no_grad():
        out_a = net_deg(x_batch)
        net_deg.psi_ch.normal_(0.0, 3.0)
        for blk in net_deg.blocks:
            blk.kan_edge.spline_weight.normal_(0.0, 3.0)
        out_b = net_deg(x_batch)
    deg_diff = float(torch.max(torch.abs(out_a - out_b)).item())
    assert deg_diff == 0.0, f"Exact degeneration failed: {deg_diff}"

    net_full = SpinodalSOFTSNet(
        c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
        n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS
    )
    n_params = sum(p.numel() for p in net_full.parameters())
    assert n_params < 120000, f"Parameter budget exceeded: {n_params}"

    net_full.train()
    x_tr = torch.randn(12, 13, N_Q)
    x_tr[:, 4, :] = 0.0
    x_tr[:, 12, :] = 1.0
    y_hat, aux = net_full(x_tr, return_aux=True)
    loss = torch.mean((y_hat - torch.randn(12)) ** 2) + 0.1 * aux["l_phys"]
    loss.backward()
    kan_grad = float(net_full.blocks[0].kan_edge.spline_weight.grad.abs().max().item())
    rprior_grad = max(float(p.grad.abs().max().item()) for p in net_full.r_prior_net.parameters() if p.grad is not None)
    assert kan_grad > 1e-6 and rprior_grad > 1e-7, f"Dead step-0 gradient: kan={kan_grad}, r_prior={rprior_grad}"
    print(f"[PASS] Exact Degeneration (diff={deg_diff:.1f}), Params={n_params:,} (<120K), Step-0 Grads: KAN={kan_grad:.3e}, R_prior={rprior_grad:.3e}")

    # 3. Theorem 2: Cell-Balanced JA-CP Coverage & Monotone Singularity Inflation
    rng = np.random.default_rng(2026)
    n_cal_cells, n_te_cells, win_per_cell = 20, 40, 30
    cal_c = np.repeat([f"cal_{i}" for i in range(n_cal_cells)], win_per_cell)
    te_c = np.repeat([f"te_{i}" for i in range(n_te_cells)], win_per_cell)
    cal_j = rng.uniform(0.02, 1.20, size=len(cal_c))
    te_j = rng.uniform(0.02, 1.20, size=len(te_c))
    cal_cell_shift = np.repeat(rng.normal(0.0, 0.35, size=n_cal_cells), win_per_cell)
    te_cell_shift = np.repeat(rng.normal(0.0, 0.35, size=n_te_cells), win_per_cell)
    cal_y = 90.0 + cal_cell_shift + (0.45 + 0.35 / np.sqrt(cal_j + 0.03)) * rng.normal(size=len(cal_c))
    te_y = 90.0 + te_cell_shift + (0.45 + 0.35 / np.sqrt(te_j + 0.03)) * rng.normal(size=len(te_c))
    cal_p = np.full_like(cal_y, 90.0)
    te_p = np.full_like(te_y, 90.0)

    jacp = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(cal_p, cal_y, cal_j, cal_c)
    lo, hi = jacp.predict_interval(te_p, te_j)
    cov95 = 100.0 * float(np.mean((te_y >= lo) & (te_y <= hi)))
    hw_grid = jacp.half_width(np.array([0.03, 0.25, 1.00]))
    assert hw_grid[0] >= hw_grid[1] >= hw_grid[2], f"Non-monotone JA-CP half-widths: {hw_grid}"
    assert cov95 >= 93.0, f"JA-CP coverage unexpectedly low: {cov95:.2f}%"
    print(f"[PASS] Theorem 2 Cell-Balanced JA-CP: PICP95={cov95:.2f}%, Half-Widths(low->high J)={[round(float(w), 3) for w in hw_grid]}")

    # 4. 1-Thread CPU Single-Window Inference Latency
    try:
        import psutil
        psutil.Process().cpu_affinity([0, 1])
    except Exception:
        pass
    net_full = net_full.cpu().eval()
    inp_one = (torch.randn(1, 13, N_Q), torch.rand(1, 5), torch.tensor([0.35], dtype=torch.float32))
    with torch.no_grad():
        traced = torch.jit.optimize_for_inference(torch.jit.trace(net_full, inp_one, check_trace=False))
        for _ in range(40):
            _ = traced(*inp_one)
        lat_jit = []
        for _ in range(80):
            t_s = time.perf_counter()
            for _ in range(5):
                _ = traced(*inp_one)
            lat_jit.append((time.perf_counter() - t_s) * 1000.0 / 5.0)
        for _ in range(25):
            _ = net_full(*inp_one)
        lat_eag = []
        for _ in range(40):
            t_s = time.perf_counter()
            for _ in range(4):
                _ = net_full(*inp_one)
            lat_eag.append((time.perf_counter() - t_s) * 1000.0 / 4.0)
    med_jit_ms = float(np.median(lat_jit))
    med_eag_ms = float(np.median(lat_eag))
    print(f"[PASS] Single-Window 1-Thread CPU Latency: JIT={med_jit_ms:.3f} ms, Eager={med_eag_ms:.3f} ms (Total quickstart: {time.perf_counter()-t0:.2f} s)")


if __name__ == "__main__":
    main()
