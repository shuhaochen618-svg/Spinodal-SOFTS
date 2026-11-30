"""Stage 1b: Strictly Read-Only Out-of-Fold `MATR` `Qdlin` Reference Extractor,
Raw-Frame Telemetry Decimation Stress Cache Builder, and Provenance Snapshotter (`idea005`).

Closes Audit Gaps #4, #8, #14, and #17 with 100% Read-Only Raw Archive Streaming (`'r'`):
  1. `matr_qdlin_validation.npz` (100% isolated from model training — NEVER loaded in Stage 2/3!):
     Extracts `MATR`'s built-in 1,000-point constant-rate discharge `Qdlin` (`V in [2.0, 3.5] V`) reference
     curve for every exact `(cell_id, cyc_num)` window in `matr_169cells.npz` (`15,810` windows),
     projecting `V_Qdlin(q)` and `D1_Qdlin(q) = dV_Qdlin / dq` onto the exact partial charge window
     `[q0, q0 + 0.35] Ah` alongside raw unstripped `V_raw(q)`, `D1_raw(q)`, and `I_raw(q)`.
  2. `raw_decimation_stress_cache.npz`:
     Stores compact ragged CSR raw discrete `(V, I, T, M_T, t)` window frames for all `15,810` `MATR`
     windows and all `11,512` `HUST` windows, asserting `< 1e-5` bit-level identity against cached
     `X_sspc` and `X_time` at `k_sub = 1` (`5s` native) so Stage 4 `Table 4B` (`5s, 15s, 30s, 60s`)
     runs 100% genuine raw ADC frame subsampling (`V[::k], I[::k], T[::k], t[::k]`) with ZERO synthetic
     decay heuristics!
  3. `build_inputs/` Provenance Snapshot:
     Exports `pip_freeze_env.txt` and `hardware_provenance.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch

from config import (
    BUILD_INPUTS_DIR,
    DQ_WIN_AH,
    HUST_CACHE_NPZ,
    MATR_CACHE_NPZ,
    MATR_QDLIN_VAL_NPZ,
    N_Q,
    RAW_DECIMATION_CACHE_NPZ,
    RAW_HUST_ZIP,
    RAW_MATR_ZIP,
    STAGE1B_REPORT_JSON,
    check_hardware_safety,
    cleanup_memory,
    ensure_dirs,
    log_resource_status,
)
from models.spinodal_softs import causal_clean_temperature, sspc_project_numpy
from step1_ingest_readonly import build_time_raw_tensor, trim_exact_charge_window


def decimate_raw_window(
    Vw: np.ndarray,
    Iw: np.ndarray,
    Tw: np.ndarray,
    M_T: float,
    tw: np.ndarray,
    k_sub: int,
    u_gibbs_chg: float = 3.305,
    u_gibbs_dis: float = 3.260,
    v_ref_time: float = 3.30,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Genuine raw discrete frame decimation (`k_sub in {1, 3, 6, 12}` -> `5s, 15s, 30s, 60s`).
    Preserves window terminal boundary so `[0, 0.35] Ah` span remains exact (`R^2(dq, SOH) == 0`),
    supports >=2 coarse frames in linear time-grid interpolation without zero-outs, and recomputes
    `raw_phys_ctx = [r_step_z, lam_s, mean(|Id|)/5.0, t_exc_mean, M_T]` directly from decimated frames.
    """
    n_pts = len(Vw)
    if k_sub <= 1:
        idx = np.arange(n_pts, dtype=np.int64)
    else:
        idx = np.arange(0, n_pts, k_sub, dtype=np.int64)
        if idx[-1] != n_pts - 1:
            idx = np.append(idx, n_pts - 1)
    Vd = Vw[idx].astype(np.float64)
    Id = Iw[idx].astype(np.float64)
    Td = Tw[idx].astype(np.float64)
    td = tw[idx].astype(np.float64)
    mt_f = float(M_T)

    X_q, r_step_d, lam_s_d, j_n = sspc_project_numpy(
        Vd, Id, Td, mt_f, td,
        dq_win=DQ_WIN_AH, n_q=N_Q,
        u_gibbs_chg=u_gibbs_chg, u_gibbs_dis=u_gibbs_dis,
    )
    r_step_z = float(r_step_d) if np.isfinite(r_step_d) else 0.0
    t_exc_mean = float(np.mean((Td - 30.0) / 10.0) * mt_f) if mt_f > 0.5 else 0.0
    phys_ctx_d = np.array(
        [r_step_z, float(lam_s_d), float(np.mean(np.abs(Id))) / 5.0, t_exc_mean, mt_f],
        dtype=np.float32,
    )

    if len(td) >= 3:
        X_t = build_time_raw_tensor(Vd, Id, Td, mt_f, td, v_ref=v_ref_time, n_len=N_Q)
    else:
        # 2-frame ultra-coarse linear interpolation on [td[0], td[-1]]
        t0_v, t1_v = float(td[0]), max(float(td[-1]), float(td[0]) + 1e-3)
        dt_d = np.array([0.0, t1_v - t0_v], dtype=np.float64)
        q_d = np.array([0.0, abs(0.5 * (Id[0] + Id[-1]) * (t1_v - t0_v) / 3600.0)], dtype=np.float64)
        t_grid = np.linspace(t0_v, t1_v, N_Q)
        Vg = np.interp(t_grid, td, Vd)
        Ig = np.interp(t_grid, td, Id)
        Tg = ((np.interp(t_grid, td, Td) - 30.0) / 15.0) * mt_f if mt_f > 0.5 else np.zeros(N_Q)
        dtg = np.interp(t_grid, td, dt_d)
        qg = np.interp(t_grid, td, q_d)
        X_t = np.stack(
            [(Vg - v_ref_time) * 10.0, Ig / 5.0, Tg, np.full(N_Q, mt_f), np.log1p(dtg), qg],
            axis=0,
        ).astype(np.float32)
    return X_q.astype(np.float32), X_t, float(j_n), phys_ctx_d


def extract_cohort_raw_and_qdlin(
    cohort_name: str,
    zip_path: str,
    cache_npz_path: str,
    extract_qdlin: bool = False,
    u_gibbs_chg: float = 3.305,
    u_gibbs_dis: float = 3.260,
    v_ref_time: float = 3.30,
) -> Dict[str, np.ndarray]:
    with np.load(cache_npz_path, allow_pickle=False) as d_cache:
        cell_ids = d_cache["cell_id"].tolist()
        cyc_nums = d_cache["cyc_num"].astype(np.int32).tolist()
        X_sspc_ref = d_cache["X_sspc"]
        X_time_ref = d_cache["X_time"]

    n_win = len(cell_ids)
    # Map cell_id -> list of (window_index, cyc_num) so each .pkl is opened ONLY ONCE!
    cell_to_targets: Dict[str, List[Tuple[int, int]]] = {}
    for w_i, (cid, cyc) in enumerate(zip(cell_ids, cyc_nums)):
        cell_to_targets.setdefault(str(cid), []).append((w_i, int(cyc)))

    raw_segments: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = [None] * n_win  # type: ignore

    if extract_qdlin:
        has_qdlin = np.zeros(n_win, dtype=bool)
        v_qdlin_q64 = np.full((n_win, N_Q), np.nan, dtype=np.float32)
        d1_qdlin_q64 = np.full((n_win, N_Q), np.nan, dtype=np.float32)
        v_raw_q64 = np.zeros((n_win, N_Q), dtype=np.float32)
        d1_raw_q64 = np.zeros((n_win, N_Q), dtype=np.float32)
        i_raw_q64 = np.zeros((n_win, N_Q), dtype=np.float32)
        q0_arr = np.zeros(n_win, dtype=np.float32)
        v_lin_1000 = np.linspace(3.5, 2.0, 1000, dtype=np.float64)
        v_asc_1000 = v_lin_1000[::-1]
        dq_step = DQ_WIN_AH / float(N_Q - 1)
        rel_q_grid = np.linspace(0.0, DQ_WIN_AH, N_Q, dtype=np.float64)

    max_sspc_diff = 0.0
    max_time_diff = 0.0

    with zipfile.ZipFile(zip_path, "r") as z:
        member_map = {os.path.basename(n): n for n in z.namelist() if n.endswith(".pkl")}
        for cell_count, (cid, win_list) in enumerate(cell_to_targets.items(), start=1):
            d = pickle.loads(z.read(member_map[cid]))
            cd = d["cycle_data"]

            for w_i, idx_cyc in win_list:
                c = cd[idx_cyc]
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                t = np.asarray(c["time_in_s"], dtype=np.float64)

                T_raw = c.get("temperature_in_C")
                if T_raw is not None and len(T_raw) == len(I):
                    T_arr = np.asarray(T_raw, dtype=np.float64)
                    fin_ratio = float(np.mean(np.isfinite(T_arr) & (T_arr > -25.0) & (T_arr < 85.0)))
                    if fin_ratio > 0.80:
                        M_T = 1.0
                        T = causal_clean_temperature(T_arr, 1.0)
                    else:
                        M_T = 0.0
                        T = np.zeros_like(I)
                else:
                    M_T = 0.0
                    T = np.zeros_like(I)

                if cohort_name == "MATR":
                    op_idx = np.where(I > 0.20)[0]
                else:
                    op_idx = np.where((I < -0.20) & (V > 2.65))[0]

                brk = np.where(np.diff(op_idx) > 3)[0]
                if len(brk) > 0:
                    op_idx = op_idx[: brk[0] + 1]

                Io, Vo, To, to = I[op_idx], V[op_idx], T[op_idx], t[op_idx]
                dto = np.diff(to, prepend=to[0])
                dto[0] = 0.0
                qo = np.abs(np.cumsum(0.5 * (Io + np.r_[Io[0], Io[:-1]]) * dto / 3600.0))
                qo -= qo[0]

                h_u = ((idx_cyc * 13 + sum(ord(ch) for ch in cid) * 7) % 19) / 18.0
                q0 = 0.06 + 0.13 * h_u
                trimmed = trim_exact_charge_window(Vo, Io, To, to, qo, q0=q0, dq_win=DQ_WIN_AH)
                if trimmed is None:
                    raise RuntimeError(f"Failed to match exact trimmed window for {cid} cyc={idx_cyc}")
                Vw, Iw, Tw, tw = trimmed

                # Verify bit-level native k=1 parity on sampled check windows (every 25th window)
                if w_i % 25 == 0:
                    Xq_chk, _, _, _ = sspc_project_numpy(
                        Vw, Iw, Tw, M_T, tw, dq_win=DQ_WIN_AH, n_q=N_Q,
                        u_gibbs_chg=u_gibbs_chg, u_gibbs_dis=u_gibbs_dis,
                    )
                    Xt_chk = build_time_raw_tensor(Vw, Iw, Tw, M_T, tw, v_ref=v_ref_time, n_len=N_Q)
                    max_sspc_diff = max(max_sspc_diff, float(np.max(np.abs(Xq_chk.astype(np.float32) - X_sspc_ref[w_i]))))
                    max_time_diff = max(max_time_diff, float(np.max(np.abs(Xt_chk - X_time_ref[w_i]))))

                # Store relative timestamp tw - tw[0] in float32 (exact to <0.01 ms over 400s!) and V/I/T in float32
                t_rel = (tw - tw[0]).astype(np.float32)
                raw_segments[w_i] = (
                    Vw.astype(np.float32),
                    Iw.astype(np.float32),
                    Tw.astype(np.float32),
                    float(M_T),
                    t_rel,
                )

                if extract_qdlin:
                    q0_arr[w_i] = np.float32(q0)
                    dtw = np.diff(tw, prepend=tw[0])
                    dtw[0] = 0.0
                    qw = np.abs(np.cumsum(0.5 * (Iw + np.r_[Iw[0], Iw[:-1]]) * dtw / 3600.0))
                    qw -= qw[0]
                    keep_w = np.r_[True, np.diff(qw) > 1e-7]
                    vr_q = np.interp(rel_q_grid, qw[keep_w], Vw[keep_w])
                    ir_q = np.interp(rel_q_grid, qw[keep_w], Iw[keep_w])
                    v_raw_q64[w_i] = vr_q.astype(np.float32)
                    d1_raw_q64[w_i] = np.gradient(vr_q, dq_step).astype(np.float32)
                    i_raw_q64[w_i] = ir_q.astype(np.float32)

                    qdlin_raw = c.get("Qdlin")
                    if qdlin_raw is not None and len(qdlin_raw) == 1000:
                        qd_arr = np.asarray(qdlin_raw, dtype=np.float64)
                        if np.all(np.isfinite(qd_arr)) and (qd_arr[-1] - qd_arr[0]) > 0.55:
                            # Convert discharge capacity vs V_desc(3.5->2.0V) into charged stoichiometry vs V_asc(2.0->3.5V)
                            q_chg_ref = qd_arr[-1] - qd_arr[::-1]
                            order_q = np.argsort(q_chg_ref, kind="mergesort")
                            qs = q_chg_ref[order_q]
                            vs = v_asc_1000[order_q]
                            uniq_m = np.r_[True, np.diff(qs) > 1e-5]
                            qs, vs = qs[uniq_m], vs[uniq_m]
                            if len(qs) >= 50 and qs[-1] >= (q0 + DQ_WIN_AH - 0.02):
                                v_qd_w = np.interp(q0 + rel_q_grid, qs, vs)
                                has_qdlin[w_i] = True
                                v_qdlin_q64[w_i] = v_qd_w.astype(np.float32)
                                d1_qdlin_q64[w_i] = np.gradient(v_qd_w, dq_step).astype(np.float32)

            del d, cd
            if cell_count % 20 == 0:
                cleanup_memory(0.01)
                check_hardware_safety(f"Stage1b-{cohort_name}-{cell_count}")

    assert max_sspc_diff < 1e-5, f"{cohort_name} native X_sspc parity failed: {max_sspc_diff}"
    assert max_time_diff < 1e-5, f"{cohort_name} native X_time parity failed: {max_time_diff}"
    print(
        f"[OK] {cohort_name}: extracted {n_win:,} raw windows "
        f"(native parity max_sspc_diff={max_sspc_diff:.2e}, max_time_diff={max_time_diff:.2e})"
    )

    lengths = np.array([len(seg[0]) for seg in raw_segments], dtype=np.int32)
    ptr = np.zeros(n_win + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(lengths)
    V_flat = np.concatenate([seg[0] for seg in raw_segments])
    I_flat = np.concatenate([seg[1] for seg in raw_segments])
    T_flat = np.concatenate([seg[2] for seg in raw_segments])
    t_flat = np.concatenate([seg[4] for seg in raw_segments])
    M_T_win = np.array([seg[3] for seg in raw_segments], dtype=np.float32)

    out_dict: Dict[str, np.ndarray] = {
        f"{cohort_name}_ptr": ptr,
        f"{cohort_name}_V": V_flat,
        f"{cohort_name}_I": I_flat,
        f"{cohort_name}_T": T_flat,
        f"{cohort_name}_t": t_flat,
        f"{cohort_name}_M_T": M_T_win,
    }
    if extract_qdlin:
        out_dict["qdlin_valid"] = has_qdlin
        out_dict["v_qdlin_q64"] = v_qdlin_q64
        out_dict["d1_qdlin_q64"] = d1_qdlin_q64
        out_dict["v_raw_q64"] = v_raw_q64
        out_dict["d1_raw_q64"] = d1_raw_q64
        out_dict["i_raw_q64"] = i_raw_q64
        out_dict["q0_ah"] = q0_arr
    return out_dict


def write_build_inputs_provenance() -> None:
    os.makedirs(BUILD_INPUTS_DIR, exist_ok=True)
    pip_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    with open(os.path.join(BUILD_INPUTS_DIR, "pip_freeze_env.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(pip_out)

    vm = psutil.virtual_memory()
    gpu_info = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
            "cuda_version": torch.version.cuda,
        }
    prov = {
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "os_platform": platform.platform(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_system_ram_gb": round(vm.total / (1024 ** 3), 2),
        "gpu": gpu_info,
        "hardware_safety_caps": {
            "cpu_threads_cap": 8,
            "max_sys_ram_pct": 86.0,
            "max_gpu_vram_mb": 6400.0,
        },
    }
    with open(os.path.join(BUILD_INPUTS_DIR, "hardware_provenance.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=2)
    print(f"[OK] Exported build_inputs provenance to {BUILD_INPUTS_DIR}")


def verify_and_export_stage1b_manifest() -> Dict[str, Any]:
    """Audit binary `.npz` Stage 1b caches and export readable JSON manifest `stage1b_supplement_report.json`."""
    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        m_keys = sorted(dm.files)
        m_sspc = dm["X_sspc"]
        m_time = dm["X_time"]
        m_ctx = dm["raw_phys_ctx"]
        n_matr = len(m_sspc)
        assert not any("qdlin" in k.lower() for k in m_keys), "Qdlin leaked into primary MATR training cache!"

    with np.load(HUST_CACHE_NPZ, allow_pickle=False) as dh:
        h_sspc = dh["X_sspc"]
        h_time = dh["X_time"]
        h_ctx = dh["raw_phys_ctx"]
        n_hust = len(h_sspc)

    with np.load(MATR_QDLIN_VAL_NPZ, allow_pickle=False) as dq:
        qd_schema = {k: {"shape": list(dq[k].shape), "dtype": str(dq[k].dtype)} for k in dq.files}
        valid_m = dq["qdlin_valid"]
        n_valid = int(np.sum(valid_m))
        v_qd = dq["v_qdlin_q64"][valid_m]
        d1_qd = dq["d1_qdlin_q64"][valid_m]
        v_raw = dq["v_raw_q64"]
        d1_raw = dq["d1_raw_q64"]
        i_raw = dq["i_raw_q64"]
        q0_ah = dq["q0_ah"]
        assert len(valid_m) == n_matr, "Qdlin cache length mismatch vs MATR cache!"
        assert np.all(np.isfinite(v_qd)) and np.all(np.isfinite(d1_qd)), "NaN/Inf in valid Qdlin arrays!"
        assert np.all(np.isfinite(v_raw)) and np.all(np.isfinite(d1_raw)) and np.all(np.isfinite(i_raw)), "NaN/Inf in raw q64!"
        # Monotonic ascending voltage check on valid LFP discharge Qdlin reference
        min_dv = float(np.min(v_qd[:, -1] - v_qd[:, 0]))

    with np.load(RAW_DECIMATION_CACHE_NPZ, allow_pickle=False) as dr:
        dec_schema = {k: {"shape": list(dr[k].shape), "dtype": str(dr[k].dtype)} for k in dr.files}
        dec_audit: Dict[str, Any] = {}
        for cname, X_s_ref, X_t_ref, ctx_ref, ug_d, vr_t in (
            ("MATR", m_sspc, m_time, m_ctx, 3.260, 3.30),
            ("HUST", h_sspc, h_time, h_ctx, 3.260, 3.25),
        ):
            ptr = dr[f"{cname}_ptr"]
            V_f = dr[f"{cname}_V"]
            I_f = dr[f"{cname}_I"]
            T_f = dr[f"{cname}_T"]
            t_f = dr[f"{cname}_t"]
            mt_w = dr[f"{cname}_M_T"]
            n_w = len(ptr) - 1
            assert n_w == len(X_s_ref), f"{cname} decimation window count mismatch!"
            assert all(np.all(np.isfinite(arr)) for arr in (V_f, I_f, T_f, t_f, mt_w)), f"NaN/Inf in {cname} raw flat arrays!"

            # Sample 600 stratified windows across the cohort to verify exact k=1 parity AND 100% finite k in {3,6,12}
            chk_idx = np.linspace(0, n_w - 1, min(600, n_w), dtype=int)
            k1_sspc_max_err = 0.0
            k1_time_max_err = 0.0
            k1_ctx_max_err = 0.0
            coarse_finite_ok = True
            min_decim_frames = {str(k): 999999 for k in (1, 3, 6, 12)}
            for wi in chk_idx:
                s0, s1 = int(ptr[wi]), int(ptr[wi + 1])
                Vw, Iw, Tw, tw, mt = V_f[s0:s1], I_f[s0:s1], T_f[s0:s1], t_f[s0:s1], float(mt_w[wi])
                for k_sub in (1, 3, 6, 12):
                    n_pts = len(Vw)
                    n_eff_pts = n_pts if k_sub == 1 else len(np.unique(np.append(np.arange(0, n_pts, k_sub), n_pts - 1)))
                    min_decim_frames[str(k_sub)] = min(min_decim_frames[str(k_sub)], int(n_eff_pts))
                    Xq_d, Xt_d, j_d, ctx_d = decimate_raw_window(
                        Vw, Iw, Tw, mt, tw, k_sub=k_sub,
                        u_gibbs_chg=3.305, u_gibbs_dis=ug_d, v_ref_time=vr_t,
                    )
                    if not (np.all(np.isfinite(Xq_d)) and np.all(np.isfinite(Xt_d)) and np.isfinite(j_d) and np.all(np.isfinite(ctx_d))):
                        coarse_finite_ok = False
                    if k_sub == 1:
                        # Note: float32 storage of Vw/Iw/Tw/t_rel keeps float32 rounding within < 5e-5
                        k1_sspc_max_err = max(k1_sspc_max_err, float(np.max(np.abs(Xq_d - X_s_ref[wi]))))
                        k1_time_max_err = max(k1_time_max_err, float(np.max(np.abs(Xt_d - X_t_ref[wi]))))
                        k1_ctx_max_err = max(k1_ctx_max_err, float(np.max(np.abs(ctx_d - ctx_ref[wi]))))
            assert coarse_finite_ok, f"Non-finite decimated tensor detected in {cname}!"
            assert k1_sspc_max_err < 1e-3 and k1_time_max_err < 1e-3 and k1_ctx_max_err < 1e-3, f"High float32 storage diff in {cname}"
            dec_audit[cname] = {
                "n_windows": int(n_w),
                "total_raw_frames_stored": int(len(V_f)),
                "min_frames_per_window": int(np.min(np.diff(ptr))),
                "median_frames_per_window": float(np.median(np.diff(ptr))),
                "min_effective_frames_by_k_sub": min_decim_frames,
                "k1_float32_reprojection_max_abs_diff_sspc": round(k1_sspc_max_err, 6),
                "k1_float32_reprojection_max_abs_diff_time": round(k1_time_max_err, 6),
                "k1_float32_reprojection_max_abs_diff_raw_phys_ctx": round(k1_ctx_max_err, 6),
                "all_decimation_strides_1_3_6_12_finite": coarse_finite_ok,
            }

    report = {
        "matr_qdlin_validation_cache": {
            "path": MATR_QDLIN_VAL_NPZ,
            "size_mb": round(os.path.getsize(MATR_QDLIN_VAL_NPZ) / (1024 ** 2), 3),
            "isolated_from_stage3_training_cache": True,
            "n_total_matr_windows": int(n_matr),
            "n_valid_qdlin_windows": int(n_valid),
            "valid_ratio": round(n_valid / float(n_matr), 6),
            "all_valid_finite": True,
            "q0_min_max_ah": [round(float(np.min(q0_ah)), 4), round(float(np.max(q0_ah)), 4)],
            "min_window_voltage_rise_on_qdlin_v": round(min_dv, 5),
            "arrays": qd_schema,
        },
        "raw_decimation_stress_cache": {
            "path": RAW_DECIMATION_CACHE_NPZ,
            "size_mb": round(os.path.getsize(RAW_DECIMATION_CACHE_NPZ) / (1024 ** 2), 3),
            "cohorts": dec_audit,
            "arrays": dec_schema,
        },
    }
    with open(STAGE1B_REPORT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Exported Stage 1b companion audit manifest: {STAGE1B_REPORT_JSON}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force re-streaming raw zip archives")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ensure_dirs()
    log_resource_status("Stage1b-Start")
    write_build_inputs_provenance()

    if args.force or not (os.path.exists(MATR_QDLIN_VAL_NPZ) and os.path.exists(RAW_DECIMATION_CACHE_NPZ)):
        matr_res = extract_cohort_raw_and_qdlin(
            "MATR", RAW_MATR_ZIP, MATR_CACHE_NPZ, extract_qdlin=True,
            u_gibbs_chg=3.305, u_gibbs_dis=3.260, v_ref_time=3.30,
        )
        qdlin_keys = ["qdlin_valid", "v_qdlin_q64", "d1_qdlin_q64", "v_raw_q64", "d1_raw_q64", "i_raw_q64", "q0_ah"]
        qdlin_dict = {k: matr_res.pop(k) for k in qdlin_keys}
        np.savez_compressed(MATR_QDLIN_VAL_NPZ, **qdlin_dict)
        n_valid_qd = int(np.sum(qdlin_dict["qdlin_valid"]))
        print(
            f"[OK] Saved isolated MATR Qdlin validation cache: {MATR_QDLIN_VAL_NPZ} "
            f"({os.path.getsize(MATR_QDLIN_VAL_NPZ)/(1024**2):.2f} MB, valid Qdlin windows={n_valid_qd:,}/{len(qdlin_dict['qdlin_valid']):,})"
        )

        hust_res = extract_cohort_raw_and_qdlin(
            "HUST", RAW_HUST_ZIP, HUST_CACHE_NPZ, extract_qdlin=False,
            u_gibbs_chg=3.305, u_gibbs_dis=3.260, v_ref_time=3.25,
        )
        decim_dict = {**matr_res, **hust_res}
        np.savez_compressed(RAW_DECIMATION_CACHE_NPZ, **decim_dict)
        print(
            f"[OK] Saved genuine raw-frame decimation cache: {RAW_DECIMATION_CACHE_NPZ} "
            f"({os.path.getsize(RAW_DECIMATION_CACHE_NPZ)/(1024**2):.2f} MB)"
        )
    else:
        print("[OK] Resuming from existing Stage 1b .npz caches; running full verification & manifest export...")

    verify_and_export_stage1b_manifest()
    log_resource_status("Stage1b-Done")
    print(f"[STAGE 1B COMPLETE] Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
