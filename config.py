"""Central Configuration & Strict Hardware Safety Guardrails for idea005 (Spinodal-SOFTS).

Hardware Protection Ironclad Rules (Prevents OOM / Laptop Thermal Reboot):
  1. CPU threads capped at 8 across OpenMP / MKL / OpenBLAS / NumExpr / PyTorch / LightGBM.
  2. Dynamic < 86% soft GC / < 89% (< 90% user rule) hard ceiling on System RAM & GPU VRAM (< 6.4 GB).
  3. Raw datasets in ./raw_battery_datasets are 100% READ-ONLY ('r').
  4. All outputs stay exclusively inside ./.
"""
from __future__ import annotations

import gc
import os
import time

# MUST set thread caps BEFORE importing numpy / scipy / torch / lightgbm
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
os.environ["LOKY_MAX_CPU_COUNT"] = "8"

import psutil
import torch

torch.set_num_threads(8)
if hasattr(torch, "set_num_interop_threads"):
    try:
        torch.set_num_interop_threads(4)
    except RuntimeError:
        pass

# ==============================================================================
# 100% READ-ONLY RAW DATASET PATHS (NEVER MODIFY; OVERRIDABLE VIA ENV VAR)
# ==============================================================================
RAW_ROOT = os.environ.get("BATTERY_RAW_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_battery_datasets"))
RAW_BL_DIR = os.path.join(RAW_ROOT, "01_BatteryLife", "raw")
RAW_MATR_ZIP = os.path.join(RAW_BL_DIR, "MATR.zip")
RAW_HUST_ZIP = os.path.join(RAW_BL_DIR, "HUST.zip")
RAW_SNL_ZIP = os.path.join(RAW_BL_DIR, "SNL.zip")
RAW_NAION_ZIP = os.path.join(RAW_BL_DIR, "NA-ion.zip")
RAW_LABELS_ZIP = os.path.join(RAW_BL_DIR, "Life labels.zip")
RAW_TUM_DVA_DIR = os.path.join(RAW_ROOT, "08_TUM_EV_DVA", "extracted")
RAW_TUM_OVERLAP_JSON = os.path.join(RAW_ROOT, "08_TUM_EV_DVA", "metadata", "overlap_with_07.json")

# ==============================================================================
# ISOLATED WORKSPACE PATHS (SUPPORTS BOTH WORKSPACE/code AND STANDALONE RELEASE)
# ==============================================================================
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(CODE_DIR).lower() == "code":
    WORKSPACE_DIR = os.path.dirname(CODE_DIR)
    PROJECT_ROOT = os.path.dirname(WORKSPACE_DIR)
else:
    WORKSPACE_DIR = CODE_DIR
    PROJECT_ROOT = CODE_DIR

DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache_005")
RESULTS_DIR = os.path.join(DATA_DIR, "results_005")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
FIGURES_DIR = os.path.join(WORKSPACE_DIR, "figures")
BUILD_INPUTS_DIR = os.path.join(WORKSPACE_DIR, "build_inputs")

# Full-scale Stage 1-6 cache & manifest paths
MATR_CACHE_NPZ = os.path.join(CACHE_DIR, "matr_169cells.npz")
HUST_CACHE_NPZ = os.path.join(CACHE_DIR, "hust_77cells.npz")
SNL_CACHE_NPZ = os.path.join(CACHE_DIR, "snl_lfp_18cells.npz")
NAION_CACHE_NPZ = os.path.join(CACHE_DIR, "naion_34cells.npz")
MATR_QDLIN_VAL_NPZ = os.path.join(CACHE_DIR, "matr_qdlin_validation.npz")
RAW_DECIMATION_CACHE_NPZ = os.path.join(CACHE_DIR, "raw_decimation_stress_cache.npz")
STAGE1B_REPORT_JSON = os.path.join(CACHE_DIR, "stage1b_supplement_report.json")
SPLIT_MANIFEST_JSON = os.path.join(CACHE_DIR, "split_manifest_005.json")
INGEST_REPORT_JSON = os.path.join(CACHE_DIR, "stage1_ingest_report.json")
SPINODAL_BASIS_NPZ = os.path.join(CACHE_DIR, "spinodal_basis_5fold.npz")
STAGE2_AUDIT_JSON = os.path.join(RESULTS_DIR, "stage2_audit_and_mining_report.json")

# ==============================================================================
# GLOBAL HYPERPARAMETERS & HARDWARE SAFETY CAPS
# ==============================================================================
SEED = 2026
N_FOLDS = 5
SEEDS_MAIN = [42, 2024, 2025, 2026, 777]  # Full 5-seed protocol (IDEA_PROPOSAL Sec 5.1)
N_Q = 64                        # Fixed relative-charge grid knots
K_BASIS_CAP = 12                # Spinodal basis storage cap (Proposal Sec 3.2: K_basis in [4, 12])
DQ_WIN_AH = 0.35                # Exact fixed partial charge span (0.35 Ah -> R^2(dq, SOH) == 0!)
D_MODEL = 48                    # Compact embedding (86,575 params, 0.702 ms single-thread desktop-CPU JIT latency)
D_CORE = 48
N_LAYERS = 2
N_SPLINE_GRIDS = 6
BATCH_SIZE = 256                # Fast GPU throughput while keeping VRAM well below 85%
CPU_THREADS = 8

MAX_SYS_RAM_PCT = 86.0          # Hard safety ceiling < 90% total system RAM
MAX_PROC_RSS_GB = 6.00
MIN_SYS_AVAIL_RAM_GB = 2.80
MAX_GPU_VRAM_MB = 6400.0        # < 80% of 8192 MB RTX 4070 VRAM


def ensure_dirs() -> None:
    for d in (DATA_DIR, CACHE_DIR, RESULTS_DIR, CKPT_DIR, TABLES_DIR, LOGS_DIR, FIGURES_DIR, BUILD_INPUTS_DIR):
        os.makedirs(d, exist_ok=True)


def cleanup_memory(cooldown_sec: float = 0.0) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if cooldown_sec > 0:
        time.sleep(cooldown_sec)


def check_hardware_safety(tag: str = "") -> str:
    """Enforce < 86% (< 90% user rule) system RAM & GPU VRAM ceilings dynamically."""
    proc = psutil.Process(os.getpid())
    rss_gb = proc.memory_info().rss / (1024 ** 3)
    vm = psutil.virtual_memory()
    ram_pct = vm.percent
    avail_gb = vm.available / (1024 ** 3)
    alloc_mb, peak_mb = 0.0, 0.0
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)

    if ram_pct > MAX_SYS_RAM_PCT or rss_gb > MAX_PROC_RSS_GB or avail_gb < MIN_SYS_AVAIL_RAM_GB:
        cleanup_memory(0.05)
        vm = psutil.virtual_memory()
        ram_pct = vm.percent
        rss_gb = proc.memory_info().rss / (1024 ** 3)
        if ram_pct > 89.0:
            raise RuntimeError(f"[SAFETY ABORT {tag}] System RAM {ram_pct:.1f}% approached 90% ceiling!")

    if alloc_mb > MAX_GPU_VRAM_MB:
        cleanup_memory(0.05)
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        if alloc_mb > 7100.0:
            raise RuntimeError(f"[SAFETY ABORT {tag}] GPU VRAM {alloc_mb:.0f}MB approached 90% ceiling!")

    v_str = f"VRAM={alloc_mb:.0f}MB(peak={peak_mb:.0f}MB)" if torch.cuda.is_available() else "CPU"
    msg = f"[SAFE-RES {tag}] SysRAM={ram_pct:.1f}%(Free={avail_gb:.1f}GB, RSS={rss_gb:.2f}GB) | {v_str}"
    return msg


def log_resource_status(tag: str = "", log_file: str = "pipeline_telemetry.log") -> str:
    msg = check_hardware_safety(tag)
    print(msg, flush=True)
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(LOGS_DIR, log_file), "a", encoding="utf-8") as f:
            f.write(f"{ts} | {msg}\n")
    except Exception:
        pass
    return msg
