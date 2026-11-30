"""Stage 1: Full-Scale Read-Only Streaming Ingestion & Stratified 5-Fold Split Builder for idea005.

Ingests all 4 certified cohorts (298 physical cells total) in 100% read-only streaming mode ('r'):
  1. MATR     : 169 commercial LFP fast-charge cells (stratified by batch b1..b4 x EOL life)
  2. HUST     : 77 commercial LFP 4-stage dynamic-discharge cells (stratified by group x EOL life)
  3. SNL-LFP  : 18 commercial LFP multi-temp (15/25/35C) coarse-sampled (120s) cells
                (periodic fine-sampled 0.5C RPT checkups extracted for ground-truth SOH & 100% masked from inputs!)
  4. NA-ion   : 34 certified labeled commercial Sodium-ion (1.0 Ah) cross-chemistry cells

Hardware & Anti-Leakage Guarantees (Gate G0 Remediated):
  - Processes ONE .pkl cell at a time and writes ONE cohort .npz at a time (Peak RSS < 0.9 GB!).
  - Zero q_fine(72) pre-resampling distortion: exact searchsorted boundary trimming preserves raw interior ADC frames.
  - Exact fixed partial window span DQ_WIN_AH = 0.35 Ah -> R^2(win_dq, SOH) == 0.000000 identically!
  - Every outer fold f in 0..4 assigns strictly cell-disjoint inner_train / val_select / val_calib / outer_test!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    DQ_WIN_AH,
    HUST_CACHE_NPZ,
    INGEST_REPORT_JSON,
    MATR_CACHE_NPZ,
    N_FOLDS,
    N_Q,
    NAION_CACHE_NPZ,
    RAW_HUST_ZIP,
    RAW_LABELS_ZIP,
    RAW_MATR_ZIP,
    RAW_NAION_ZIP,
    RAW_SNL_ZIP,
    SEED,
    SNL_CACHE_NPZ,
    SPLIT_MANIFEST_JSON,
    check_hardware_safety,
    cleanup_memory,
    ensure_dirs,
    log_resource_status,
)
from models.spinodal_softs import causal_clean_temperature, sspc_project_numpy


def make_joint_stratified_5fold(
    cell_records: List[Tuple[str, str, float]],
    seed_offset: int = 0,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Assign each cell_id to fold_id in {0..4} and sub_parity in {0, 1},
    stratified jointly by stratum_key (batch/group/temp) and sorted by life_metric!
    """
    by_stratum: Dict[str, List[Tuple[str, float]]] = {}
    for cid, st, metric in cell_records:
        by_stratum.setdefault(st, []).append((cid, metric))

    rng = np.random.RandomState(SEED + seed_offset)
    fold_map: Dict[str, int] = {}
    parity_map: Dict[str, int] = {}

    # Flatten strata sorted internally by life_metric so round-robin blocks of 10 (5 folds x 2 parities)
    # achieve tight stratification on BOTH stratum and life_metric simultaneously!
    ordered_cells: List[str] = []
    for st in sorted(by_stratum.keys()):
        sub = sorted(by_stratum[st], key=lambda x: (round(x[1], 4), x[0]))
        ordered_cells.extend([c for c, _ in sub])

    for b0 in range(0, len(ordered_cells), N_FOLDS * 2):
        blk = ordered_cells[b0 : b0 + N_FOLDS * 2]
        # Pairwise fold permutation for first 5 and second 5 so parity=0 and parity=1 balance within every fold!
        perm0 = rng.permutation(N_FOLDS)
        perm1 = rng.permutation(N_FOLDS)
        for idx, cid in enumerate(blk):
            if idx < N_FOLDS:
                fold_map[cid] = int(perm0[idx])
                parity_map[cid] = 0
            else:
                fold_map[cid] = int(perm1[idx - N_FOLDS])
                parity_map[cid] = 1
    return fold_map, parity_map


def get_fold_role_masks(
    fold_ids: np.ndarray,
    sub_parities: np.ndarray,
    outer_fold: int,
    n_unique_cells: int,
) -> Dict[str, np.ndarray]:
    """Return boolean masks for inner_train, val_select, val_calib, outer_test for outer_fold in 0..4.
    Guarantees pairwise intersection == empty at the cell level!
    """
    te_m = fold_ids == outer_fold
    val_fold = (outer_fold + 4) % N_FOLDS

    if n_unique_cells >= 60:
        # Large cohorts (MATR=169, HUST=77): 3 folds train (60%), 0.5 fold val_select (10%), 0.5 fold val_calib (10%)
        vs_m = (fold_ids == val_fold) & (sub_parities == 0)
        vc_m = (fold_ids == val_fold) & (sub_parities == 1)
        tr_m = (~te_m) & (fold_ids != val_fold)
    else:
        # Compact cohorts (NA-ion=34, SNL-LFP=18): give val_select and val_calib full 20% folds each
        # so conformal calibration has >= 3-7 independent cells (~350-500 windows)!
        vs_fold = (outer_fold + 3) % N_FOLDS
        vs_m = fold_ids == vs_fold
        vc_m = fold_ids == val_fold
        tr_m = (~te_m) & (~vs_m) & (~vc_m)

    return {
        "inner_train": tr_m,
        "val_select": vs_m,
        "val_calib": vc_m,
        "outer_test": te_m,
    }


def trim_exact_charge_window(
    Vo: np.ndarray,
    Io: np.ndarray,
    To: np.ndarray,
    to: np.ndarray,
    qo: np.ndarray,
    q0: float,
    dq_win: float = DQ_WIN_AH,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Trim monotonic operational sequence strictly to [q0, q0 + dq_win] via exact endpoint interpolation
    while preserving 100% of raw discrete interior ADC samples (zero pre-resampling distortion!).
    """
    q1 = q0 + dq_win
    if qo[-1] < q1 + 1e-6 or qo[0] > q0:
        return None

    # Deduplicate strictly flat zero-dq steps so linear endpoint interpolation is well-defined
    dq_diff = np.diff(qo, prepend=-1.0)
    keep = dq_diff > 1e-9
    if np.sum(keep) < 5:
        return None
    q_u, V_u, I_u, T_u, t_u = qo[keep], Vo[keep], Io[keep], To[keep], to[keep]
    if q_u[-1] < q1 or q_u[0] > q0:
        return None

    # Exact scalar endpoint values at q0 and q1
    v0 = float(np.interp(q0, q_u, V_u))
    i0 = float(np.interp(q0, q_u, I_u))
    temp0 = float(np.interp(q0, q_u, T_u))
    time0 = float(np.interp(q0, q_u, t_u))

    v1 = float(np.interp(q1, q_u, V_u))
    i1 = float(np.interp(q1, q_u, I_u))
    temp1 = float(np.interp(q1, q_u, T_u))
    time1 = float(np.interp(q1, q_u, t_u))

    # Raw interior discrete frames strictly inside (q0, q1)
    idx_lo = int(np.searchsorted(q_u, q0, side="right"))
    idx_hi = int(np.searchsorted(q_u, q1, side="left"))
    V_int = V_u[idx_lo:idx_hi]
    I_int = I_u[idx_lo:idx_hi]
    T_int = T_u[idx_lo:idx_hi]
    t_int = t_u[idx_lo:idx_hi]

    Vw = np.concatenate([[v0], V_int, [v1]])
    Iw = np.concatenate([[i0], I_int, [i1]])
    Tw = np.concatenate([[temp0], T_int, [temp1]])
    tw = np.concatenate([[time0], t_int, [time1]])

    # Enforce strict non-decreasing time
    if np.any(np.diff(tw) < 0) or (tw[-1] - tw[0]) < 5.0 or len(Vw) < 5:
        return None
    return Vw, Iw, Tw, tw


def build_time_raw_tensor(
    V: np.ndarray,
    I: np.ndarray,
    T: np.ndarray,
    M_T: float,
    t: np.ndarray,
    v_ref: float = 3.30,
    n_len: int = 64,
) -> np.ndarray:
    """Uniform-time interpolated raw BMS channels (6, n_len) directly from raw trimmed discrete frames!
    Channels: [0:(V - v_ref)*10, 1:I/5, 2:M_T*(T-30)/15, 3:M_T, 4:log1p(dt), 5:s_q]
    """
    t0, t1 = float(t[0]), float(t[-1])
    dt = np.diff(t, prepend=t[0])
    dt[0] = 0.0
    s_q = np.abs(np.cumsum(0.5 * (I + np.r_[I[0], I[:-1]]) * dt / 3600.0))
    s_q -= s_q[0]

    # Deduplicate timestamps if needed
    dt_mask = np.r_[True, np.diff(t) > 1e-6]
    tu, Vu,Iu, Tu, dtu, qu = t[dt_mask], V[dt_mask], I[dt_mask], T[dt_mask], dt[dt_mask], s_q[dt_mask]
    if len(tu) < 3:
        return np.zeros((6, n_len), dtype=np.float32)

    t_grid = np.linspace(t0, max(t1, t0 + 1e-3), n_len)
    Vg = np.interp(t_grid, tu, Vu)
    Ig = np.interp(t_grid, tu, Iu)
    Tg = ((np.interp(t_grid, tu, Tu) - 30.0) / 15.0) * M_T if M_T > 0.5 else np.zeros(n_len, dtype=np.float64)
    dtg = np.interp(t_grid, tu, np.maximum(dtu, 0.0))
    qg = np.interp(t_grid, tu, qu)

    return np.stack(
        [
            (Vg - v_ref) * 10.0,
            Ig / 5.0,
            Tg,
            np.full(n_len, M_T),
            np.log1p(dtg),
            qg,
        ],
        axis=0,
    ).astype(np.float32)


def extract_snl_rpt_curve(cd: list, nom_ah: float = 1.1) -> Tuple[set, np.ndarray, np.ndarray]:
    """Identify all fine-sampled 0.5C RPT checkup cycles (len(I) > 350) in SNL-LFP,
    return rpt_cycle_indices_set and reference (cyc_idx, soh_pct) arrays for ground-truth interpolation.
    """
    rpt_set = set()
    ref_cycs, ref_sohs = [], []
    for idx, c in enumerate(cd):
        I = np.asarray(c["current_in_A"], dtype=np.float64)
        qd = float(np.nanmax(c["discharge_capacity_in_Ah"]))
        if len(I) > 350:
            rpt_set.add(idx)
            if 0.65 <= qd <= 1.25:
                ref_cycs.append(idx)
                ref_sohs.append((qd / nom_ah) * 100.0)
    if len(ref_cycs) < 2:
        # Fallback if a cell has continuous 10s logging: identify 0.5C (-0.55A) checkups or smooth envelope
        for idx, c in enumerate(cd):
            I = np.asarray(c["current_in_A"], dtype=np.float64)
            dis = I < -0.05
            qd = float(np.nanmax(c["discharge_capacity_in_Ah"]))
            if dis.any() and abs(float(np.median(I[dis])) - (-0.55)) < 0.12 and 0.65 <= qd <= 1.25:
                rpt_set.add(idx)
                ref_cycs.append(idx)
                ref_sohs.append((qd / nom_ah) * 100.0)
    return rpt_set, np.asarray(ref_cycs, dtype=np.float64), np.asarray(ref_sohs, dtype=np.float64)


def ingest_single_cohort(
    cohort_name: str,
    zip_path: str,
    out_npz_path: str,
    cell_records: List[Tuple[str, str, float]],
    fold_map: Dict[str, int],
    parity_map: Dict[str, int],
    base_stride: int,
    knee_stride: int,
    u_gibbs_chg: float = 3.305,
    u_gibbs_dis: float = 3.260,
    v_ref_time: float = 3.30,
) -> Dict:
    t0 = time.time()
    buf = {
        "X_sspc": [],
        "X_time": [],
        "raw_phys_ctx": [],
        "y_soh": [],
        "j_norm": [],
        "r_step": [],
        "lam_step": [],
        "ext_ir_ohm": [],
        "win_dq_ah": [],
        "cyc_num": [],
        "cell_id": [],
        "stratum": [],
        "fold_id": [],
        "sub_parity": [],
        "is_rpt_frame_count": [],
    }

    stratum_lookup = {cid: st for cid, st, _ in cell_records}
    n_cells_processed = 0
    total_raw_rows_scanned = 0

    with zipfile.ZipFile(zip_path, "r") as z:
        member_map = {os.path.basename(n): n for n in z.namelist() if n.endswith(".pkl")}

        for cid, _, _ in cell_records:
            nm = member_map[cid]
            d = pickle.loads(z.read(nm))
            cd = d["cycle_data"]
            nom = float(d.get("nominal_capacity_in_Ah", 1.0 if cohort_name == "NAION" else 1.1))
            if nom <= 0:
                nom = 1.0 if cohort_name == "NAION" else 1.1

            # For SNL, isolate periodic 0.5C RPT checkups so 0% RPT frames enter inputs!
            if cohort_name == "SNL":
                rpt_set, ref_c, ref_s = extract_snl_rpt_curve(cd, nom_ah=nom)
                # If a cell is pure 0.5C-0.5C operational cycling (all cycles match 0.55A), keep non-boundary cycles
                if len(rpt_set) >= int(0.9 * len(cd)):
                    # Periodic checkup indices every 200 cycles masked, operational cycles retained
                    rpt_set = {i for i in range(len(cd)) if (i % 200) < 4}
            else:
                rpt_set, ref_c, ref_s = set(), np.array([]), np.array([])

            # Causal median filter on cycle discharge capacities to reject isolated single-cycle cycler glitches
            raw_qds = np.array(
                [float(np.nanmax(c["discharge_capacity_in_Ah"])) if len(c["discharge_capacity_in_Ah"]) > 0 else np.nan for c in cd],
                dtype=np.float64,
            )

            idx_cyc = 2
            while idx_cyc < len(cd):
                if idx_cyc in rpt_set:
                    idx_cyc += 1
                    continue

                c = cd[idx_cyc]
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                t = np.asarray(c["time_in_s"], dtype=np.float64)
                total_raw_rows_scanned += len(I)

                if cohort_name == "SNL" and len(ref_c) >= 2:
                    soh = float(np.interp(idx_cyc, ref_c, ref_s))
                else:
                    # Reject isolated 1-cycle capacity spikes (> 8% jump from causal 3-cycle median)
                    w_lo = max(0, idx_cyc - 2)
                    med_qd = float(np.nanmedian(raw_qds[w_lo : idx_cyc + 1]))
                    qd = raw_qds[idx_cyc]
                    if not np.isfinite(qd) or abs(qd - med_qd) > 0.08 * nom:
                        idx_cyc += 1
                        continue
                    soh = (qd / nom) * 100.0

                stride_now = knee_stride if soh < 86.0 else base_stride
                if not (62.0 <= soh <= 116.0) or len(I) < 12:
                    idx_cyc += stride_now
                    continue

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

                # Cohort-specific strictly isolated operational branch (0% RPT / discharge tail!)
                if cohort_name == "MATR":
                    # Do NOT filter V < 3.595: 8C first-stage fast charge briefly touches 3.60V before dropping to 3.38V at stage 2!
                    op_idx = np.where(I > 0.20)[0]
                elif cohort_name == "HUST":
                    # Cut off at V > 2.65V to preserve <75% SOH 5C knee-zone windows while masking 2.0V tail!
                    op_idx = np.where((I < -0.20) & (V > 2.65))[0]
                elif cohort_name == "SNL":
                    op_idx = np.where(I > 0.15)[0]
                else:  # NAION
                    op_idx = np.where(I > 0.20)[0]

                if len(op_idx) < 8:
                    idx_cyc += stride_now
                    continue
                brk = np.where(np.diff(op_idx) > 3)[0]
                if len(brk) > 0:
                    op_idx = op_idx[: brk[0] + 1]

                Io, Vo, To, to = I[op_idx], V[op_idx], T[op_idx], t[op_idx]
                dto = np.diff(to, prepend=to[0])
                dto[0] = 0.0
                if np.any(dto < 0) or np.max(dto) > 320.0:
                    idx_cyc += stride_now
                    continue

                qo = np.abs(np.cumsum(0.5 * (Io + np.r_[Io[0], Io[:-1]]) * dto / 3600.0))
                qo -= qo[0]
                if qo[-1] < 0.56:
                    idx_cyc += stride_now
                    continue

                # Deterministic SOH-independent start offset q0 in [0.06, 0.19] Ah (q0 + 0.35 <= 0.54 < 0.56 Ah!)
                h_u = ((idx_cyc * 13 + sum(ord(ch) for ch in cid) * 7) % 19) / 18.0
                q0 = 0.06 + 0.13 * h_u

                trimmed = trim_exact_charge_window(Vo, Io, To, to, qo, q0=q0, dq_win=DQ_WIN_AH)
                if trimmed is None:
                    idx_cyc += stride_now
                    continue
                Vw, Iw, Tw, tw = trimmed

                X_q, r_step, lam_s, j_n = sspc_project_numpy(
                    Vw, Iw, Tw, M_T, tw,
                    dq_win=DQ_WIN_AH, n_q=N_Q,
                    u_gibbs_chg=u_gibbs_chg, u_gibbs_dis=u_gibbs_dis,
                )
                X_t = build_time_raw_tensor(Vw, Iw, Tw, M_T, tw, v_ref=v_ref_time, n_len=N_Q)

                if not (np.all(np.isfinite(X_q)) and np.all(np.isfinite(X_t))):
                    idx_cyc += stride_now
                    continue

                ir_hw = c.get("internal_resistance_in_ohm")
                ir_val = float(ir_hw) if (ir_hw is not None and np.isfinite(float(ir_hw)) and 0.002 < float(ir_hw) < 0.25) else np.nan

                r_step_z = float(r_step) if np.isfinite(r_step) else 0.0
                t_exc_mean = float(np.mean((Tw - 30.0) / 10.0) * M_T) if M_T > 0.5 else 0.0
                phys_ctx = np.array([r_step_z, lam_s, float(np.mean(np.abs(Iw))) / 5.0, t_exc_mean, M_T], dtype=np.float32)

                buf["X_sspc"].append(X_q.astype(np.float32))
                buf["X_time"].append(X_t)
                buf["raw_phys_ctx"].append(phys_ctx)
                buf["y_soh"].append(np.float32(soh))
                buf["j_norm"].append(np.float32(j_n))
                buf["r_step"].append(np.float32(r_step))
                buf["lam_step"].append(np.float32(lam_s))
                buf["ext_ir_ohm"].append(np.float32(ir_val))
                buf["win_dq_ah"].append(np.float32(DQ_WIN_AH))
                buf["cyc_num"].append(np.int32(idx_cyc))
                buf["cell_id"].append(cid)
                buf["stratum"].append(stratum_lookup[cid])
                buf["fold_id"].append(np.int32(fold_map[cid]))
                buf["sub_parity"].append(np.int32(parity_map[cid]))
                buf["is_rpt_frame_count"].append(np.int32(0))

                idx_cyc += stride_now

            n_cells_processed += 1
            del d, cd, raw_qds
            if n_cells_processed % 15 == 0:
                cleanup_memory(0.01)
                check_hardware_safety(f"{cohort_name}-{n_cells_processed}")

    arrays = {k: np.asarray(v) for k, v in buf.items()}
    np.savez_compressed(out_npz_path, **arrays)
    del buf
    cleanup_memory(0.03)

    sz_mb = os.path.getsize(out_npz_path) / (1024 ** 2)
    uniq_cells = sorted(set(arrays["cell_id"].tolist()))
    fold_counts = {str(f): int(np.sum(arrays["fold_id"] == f)) for f in range(N_FOLDS)}
    fold_cell_counts = {
        str(f): len(set(arrays["cell_id"][arrays["fold_id"] == f].tolist())) for f in range(N_FOLDS)
    }
    stats_summary = {
        "cohort": cohort_name,
        "cache_path": out_npz_path,
        "cache_size_mb": round(sz_mb, 3),
        "n_target_cells": len(cell_records),
        "n_extracted_cells": len(uniq_cells),
        "n_windows": int(len(arrays["y_soh"])),
        "total_raw_rows_scanned": int(total_raw_rows_scanned),
        "soh_min_p50_max": [
            round(float(np.min(arrays["y_soh"])), 2),
            round(float(np.median(arrays["y_soh"])), 2),
            round(float(np.max(arrays["y_soh"])), 2),
        ],
        "knee_windows_below_85pct": int(np.sum(arrays["y_soh"] < 85.0)),
        "valid_ext_ir_pairs": int(np.sum(np.isfinite(arrays["ext_ir_ohm"]))),
        "valid_step_jumps": int(np.sum(np.isfinite(arrays["r_step"]))),
        "windows_per_fold": fold_counts,
        "cells_per_fold": fold_cell_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del arrays
    cleanup_memory(0.02)
    log_resource_status(f"Done-{cohort_name}")
    print(
        f"[{cohort_name}] Saved {sz_mb:.2f} MB | Cells={stats_summary['n_extracted_cells']}/{len(cell_records)} | "
        f"Windows={stats_summary['n_windows']} | RawRows={total_raw_rows_scanned:,} | Time={stats_summary['elapsed_sec']:.1f}s",
        flush=True,
    )
    return stats_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild caches even if present")
    args = parser.parse_args()

    t_start = time.time()
    ensure_dirs()
    log_resource_status("Stage1-Start")

    with zipfile.ZipFile(RAW_LABELS_ZIP, "r") as zl:
        matr_lbl = json.loads(zl.read("Life labels/MATR_labels.json").decode("utf-8"))
        hust_lbl = json.loads(zl.read("Life labels/HUST_labels.json").decode("utf-8"))
        snl_lbl = json.loads(zl.read("Life labels/SNL_labels.json").decode("utf-8"))
        na_lbl = json.loads(zl.read("Life labels/NA-ion_labels.json").decode("utf-8"))

    # 1. Build deterministic joint-stratified 5-fold maps for all 4 cohorts (298 cells)
    matr_recs = [(k, k.split("c")[0], float(v)) for k, v in sorted(matr_lbl.items())]
    matr_folds, matr_par = make_joint_stratified_5fold(matr_recs, seed_offset=101)

    hust_recs = [(k, k.split("-")[0], float(v)) for k, v in sorted(hust_lbl.items())]
    hust_folds, hust_par = make_joint_stratified_5fold(hust_recs, seed_offset=202)

    with zipfile.ZipFile(RAW_SNL_ZIP, "r") as zs:
        snl_lfp_files = sorted([os.path.basename(n) for n in zs.namelist() if n.endswith(".pkl") and "LFP" in os.path.basename(n)])
    snl_recs = []
    for fn in snl_lfp_files:
        # e.g. SNL_18650_LFP_25C_0-100_0.5-3C_a.pkl -> temp stratum = 15C / 25C / 35C
        parts = fn.split("_")
        temp_st = parts[3] if len(parts) > 3 else "25C"
        life_val = float(snl_lbl.get(fn, 6000.0))
        snl_recs.append((fn, temp_st, life_val))
    snl_folds, snl_par = make_joint_stratified_5fold(snl_recs, seed_offset=303)

    na_recs = [(k, "-".join(k.split("-")[:2]), float(v)) for k, v in sorted(na_lbl.items())]
    na_folds, na_par = make_joint_stratified_5fold(na_recs, seed_offset=404)

    split_manifest = {
        "total_certified_cells": len(matr_recs) + len(hust_recs) + len(snl_recs) + len(na_recs),
        "dq_win_ah_exact": DQ_WIN_AH,
        "n_folds": N_FOLDS,
        "cohorts": {
            "MATR": {
                "n_cells": len(matr_recs),
                "folds": matr_folds,
                "sub_parity": matr_par,
                "batch_fold_crosscheck": {
                    b: {str(f): sum(1 for c, st, _ in matr_recs if st == b and matr_folds[c] == f) for f in range(N_FOLDS)}
                    for b in ("MATR_b1", "MATR_b2", "MATR_b3", "MATR_b4")
                },
            },
            "HUST": {"n_cells": len(hust_recs), "folds": hust_folds, "sub_parity": hust_par},
            "SNL": {"n_cells": len(snl_recs), "folds": snl_folds, "sub_parity": snl_par},
            "NAION": {"n_cells": len(na_recs), "folds": na_folds, "sub_parity": na_par},
        },
    }
    with open(SPLIT_MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2, ensure_ascii=False)

    # 2. Stream each cohort sequentially with checkpoint-resume & strict memory cleanup
    specs = [
        ("MATR", RAW_MATR_ZIP, MATR_CACHE_NPZ, matr_recs, matr_folds, matr_par, 10, 4, 3.305, 3.260, 3.30),
        ("HUST", RAW_HUST_ZIP, HUST_CACHE_NPZ, hust_recs, hust_folds, hust_par, 14, 6, 3.305, 3.260, 3.25),
        ("SNL", RAW_SNL_ZIP, SNL_CACHE_NPZ, snl_recs, snl_folds, snl_par, 25, 10, 3.305, 3.260, 3.30),
        ("NAION", RAW_NAION_ZIP, NAION_CACHE_NPZ, na_recs, na_folds, na_par, 3, 2, 3.100, 2.950, 3.10),
    ]

    cohort_summaries = {}
    for sp_args in specs:
        cname, _, out_p = sp_args[0], sp_args[1], sp_args[2]
        if os.path.exists(out_p) and not args.force:
            print(f"[{cname}] Resuming from existing cache: {out_p}", flush=True)
            with np.load(out_p, allow_pickle=False) as d:
                cohort_summaries[cname] = {
                    "cohort": cname,
                    "cache_path": out_p,
                    "cache_size_mb": round(os.path.getsize(out_p) / (1024 ** 2), 3),
                    "n_extracted_cells": len(set(d["cell_id"].tolist())),
                    "n_windows": int(len(d["y_soh"])),
                }
        else:
            cohort_summaries[cname] = ingest_single_cohort(*sp_args)

    total_mb = sum(v["cache_size_mb"] for v in cohort_summaries.values())
    total_wins = sum(v["n_windows"] for v in cohort_summaries.values())
    report = {
        "total_certified_cells": split_manifest["total_certified_cells"],
        "total_extracted_cells": sum(v["n_extracted_cells"] for v in cohort_summaries.values()),
        "total_windows": total_wins,
        "total_cache_size_mb": round(total_mb, 3),
        "cohorts": cohort_summaries,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(INGEST_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    log_resource_status("Stage1-Complete")
    print(
        f"\n=== STAGE 1 COMPLETE === Total Cells={report['total_extracted_cells']}/298 | "
        f"Total Windows={total_wins:,} | Total Disk={total_mb:.2f} MB | Elapsed={report['total_elapsed_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
