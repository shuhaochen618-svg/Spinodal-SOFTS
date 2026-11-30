# Spinodal-SOFTS

Official MIT-licensed PyTorch/NumPy implementation of **Spinodal-SOFTS** for fixed-charge LFP battery state-of-health estimation.

---

## 1. Overview

Estimating the state of health (SOH) of commercial $\mathrm{LiFePO}_4$ (LFP)/graphite batteries from early-to-mid-cycle fixed-charge operational segments ($q_0 \in [0.06, 0.19]\,\mathrm{Ah}$, $\Delta Q_{\mathrm{win}} = 0.35\,\mathrm{Ah}$) without reference performance tests (RPTs) or explicit initial state-of-charge ($\mathrm{SOC}_0$) inputs is ill-conditioned. Two-phase cathode coexistence flattens equilibrium potential across most usable capacity, leaving subtle full-cell graphite staging inflections masked by current-step overpotentials, quasi-constant millivolt-scale voltage offsets, and coarse logging.

**Spinodal-SOFTS** addresses these challenges over a four-way pairwise-disjoint cell partition (`Inner-Train`, `Val-Select`, `Val-Calib`, `Outer-Test`) through four modules:

1. **End-of-Snippet Causal Step-Stripped Phase-Curvature (`SS-PC`) Operator ($\mathcal{H}_{\mathrm{inv}} \oplus \mathcal{H}_{\mathrm{Gibbs}}$)**: Combines closed-form step-resistance stripping with a learned positive resistance prior $\hat{R}_{\mathrm{prior}}$ on fixed $0.35\,\mathrm{Ah}$ operational segments (`Var(ΔQ_win) == 0`), separating a 9-channel constant-offset-invariant differential branch $\mathcal{H}_{\mathrm{inv}}$ (**Proposition 1a**: `1.71e-15` float64 error; `0.0` float32 shift) from a 4-channel observability-damped electro-thermal branch $\mathcal{H}_{\mathrm{Gibbs}}$ (**Proposition 1b**).
2. **Training-Set Fourth-Order Sobolev-Smoothed Modes ($\mathbf{\Psi}_{\mathrm{CH}}$)**: Extracts smooth differential-voltage staging modes strictly on `Inner-Train` per fold using fourth-order Tikhonov–Sobolev regularization and a Bai–Ng-inspired `IC_p1` rank criterion.
3. **Curvature-KAN `STAD` Series-Core Fusion**: Augments centralized series-core routing (`SOFTS`) with observability-biased channel pooling, a LayerNorm-bypassing validation-gated linear anchor, and zero-initialized cardinal cubic B-spline residual edges (`86,575` parameters; **`0.702 ms`** isolated single-thread desktop-CPU TorchScript forward latency, excluding preprocessing; ablations confirm `SS-PC` and LayerNorm-bypassing paths drive accuracy while B-spline edges are marginal).
4. **Cell-Balanced Jacobian-Adaptive Conformal Prediction (`JA-CP`, Proposition 2)**: Calibrates prediction intervals on strictly disjoint `Val-Calib` cells via between-cell dispersion adjustment and antitonic score pooling, structurally guaranteeing finite, non-increasing interval half-widths as the voltage-slope proxy rises.

---

## 2. Benchmark Summary (298 Cells, 5 Disjoint Folds × 5 Seeds)

All models were evaluated on identical cell-disjoint folds and seeds `{42, 2024, 2025, 2026, 777}` using fixed `0.35 Ah` segments (roughly one-third of nominal capacity). RMSE values are in percentage points (`pp`) of SOH.

| Cohort (`Cells / Windows`) | Vanilla SOFTS RMSE (`B1`) | Spinodal-SOFTS ($\mathcal{H}_{\mathrm{inv}}$) RMSE (`B1`) | **Spinodal-SOFTS (Ours)** RMSE (`B1`) | Ours `PICP95` |
| :--- | :---: | :---: | :---: | :---: |
| **MATR** (`169 / 15,810`) | `1.960` (`1.823`) | `1.846` (`1.647`) | **`1.816 ± 0.031`** (**`1.591` #1**) | `96.94%` |
| **HUST** (`77 / 11,512`) | `2.522` (`2.422`) | `2.647` (`2.257`) | **`2.442 ± 0.029` #1** (**`2.182` #1**) | `96.32%` |
| **SNL-LFP** (`18 / 3,471`, `120 s`) | `4.212` (`4.383`) | **`2.298` #1** (**`2.227` #1**) | `2.496` #2 (`2.485` #2) | `91.14%` |
| **Na-ion** (`34 / 3,101`, sloping control) | `1.629` (`2.123`) | `1.414` (`1.624`) | **`0.692 ± 0.013`** (`0.881`, #2 after Ridge `0.421`) | `94.65%` |

- **Global Rankings (12 Models)**: Lowest pooled mean rank overall (`5.510`) and on flat-plateau $\mathcal{B}_1$ (`5.099`), while pairwise Nemenyi differences against the nearest competitors (`BiGRU`, `LightGBM`) lie within the critical difference ($\mathrm{CD}_{0.05}$).
- **Constant Voltage-Offset Stress ($\pm 20\,\mathrm{mV}$)**: $\mathcal{H}_{\mathrm{inv}}$ incurs no detectable accuracy change (`0.0000 pp`), while full fusion markedly reduces offset error across LFP cohorts relative to sequence and tree baselines.
- **Physical Reference Verification**:
  - *Held-out `MATR` pulse DCIR*: transient step estimate $\hat{R}_{\mathrm{step}}$ achieves Spearman $\rho = 0.7748$ across `4,645` step-jump pairs (per-cell aging median $\rho = 0.8761$); composite $\hat{R}_{\mathrm{eff}}$ gives $\rho = 0.3902$ across all `11,160` pairs ($\mathrm{MAE} = 3.615\,\mathrm{m\Omega}$; step-free constant-current pairs $\rho = 0.0264$).
  - *Held-out `MATR` `1,000`-pt reference `Qdlin`*: on `9,292` two-step jump windows (`15,807` valid windows), `SS-PC` raises $D^{(1)}$ cosine similarity from `0.3863` to `0.7354` ($p = 0.0002$), and out-of-fold $\mathbf{\Psi}_{\mathrm{CH}}$ explains `94.65%` of reference variance.
  - *Independent vehicle LFP pack (`08_TUM_EV_DVA`, Tesla Model 3 `106s` CATL LFP, qualitative cross-format de-polarization and morphology check without SOH labels)*: 25 frozen `MATR` checkpoints reduce overpotential bias vs. `C/57` by `7%–20%` across `5/5` active sessions on `[62.0, 113.23] Ah` (`17.67 -> 15.59 mV`), raise $D^{(1)}$ cosine similarity from `0.4668` to `0.6767`, and explain `97.02%` of smooth 64-knot pack $D^{(1)}$ variance across the 5 active sessions (`97.40%` including `C/57`).
- **Operating Boundaries**: Evaluated segments span early-to-mid-cycle charge/discharge states ($q_0 \in [0.06, 0.19]\,\mathrm{Ah}$, excluding upper-SOC top-ups above $\approx 50\%$ SOC); Proposition 1 covers constant voltage offsets only (excluding Hall current-sensor bias). Under severe uncalibrated raw-frame decimation (`5 s -> 60 s`), gradient-boosted trees (`LightGBM`, `0.042 ms` 1-thread CPU latency) remain preferable due to dwell-time covariate extrapolation; `JA-CP` trades slightly higher Winkler scores than homoscedastic CP on large LFP cohorts (`10.64 vs. 10.32` MATR, `15.02 vs. 14.94` HUST) and falls below 95% coverage under sparse calibration (`SNL-LFP`: `91.14%` window / `93.09%` cell) or low-slope `Na-ion` (`89.86%` window).

---

## 3. Repository Structure

```text
Spinodal-SOFTS/
├── config.py                                  # Global hyperparameters, read-only data paths & hardware safety caps
├── models/
│   ├── spinodal_softs.py                      # SS-PC operator, Sobolev basis, Curvature-KAN STAD & JA-CP
│   └── baselines.py                           # Matched compact baselines (Ridge, LightGBM, 8 neural sequence models)
├── figures_pkg/                               # Modular scripts to reproduce all manuscript figures
├── tests/
│   └── test_phase0_gate.py                    # Unit tests for offset invariance, degeneration & JA-CP monotonicity
├── results_summary/                           # Pre-computed 5-seed CSV/LaTeX tables, macros & split_manifest_005.json
├── step1_ingest_readonly.py                   # Stage 1: Read-only streaming ingestion of fixed-0.35 Ah snippets
├── step1b_extract_matr_qdlin_and_raw_frames.py# Stage 1b: Held-out MATR Qdlin & raw-frame decimation cache
├── step2_audit_cache_and_mining.py            # Stage 2: Split-integrity audit, Sobolev mining & analytical gates
├── step3_run_benchmarks.py                    # Stage 3: 5-fold x 5-seed multi-cohort & cross-polarity benchmarks
├── step4_run_ablations_and_supplements.py     # Stage 4: Ablations, fault stresses, 1T CPU profiling, physics & SHAP
├── step5_generate_figures.py                  # Stage 5: Publication figure generation
├── step6_export_macros_and_release.py         # Stage 6: Programmatic LaTeX table/macro exporter
├── verify_quickstart.py                       # Standalone <10 s verification script (zero external data required)
├── requirements.txt                           # Python dependencies
├── CITATION.cff                               # Machine-readable citation metadata
└── LICENSE                                    # MIT License
```

---

## 4. Quickstart (< 10 Seconds, No External Datasets Required)

Install dependencies and run the standalone mathematical and architectural verification suite:

```bash
pip install -r requirements.txt
python verify_quickstart.py
python tests/test_phase0_gate.py
```

This verifies:
- Constant additive voltage-offset invariance of $\mathcal{H}_{\mathrm{inv}}$ (`Proposition 1a`),
- Exact reduction to Vanilla `SOFTS` when physics/spline gates are disabled (`max |Δ| == 0.0`),
- Non-zero step-0 gradients across zero-initialized B-spline weights and observability gates, and
- Finite, monotonically non-increasing `JA-CP` interval half-widths (`Proposition 2`).

---

## 5. Full End-to-End Reproduction (`step1` – `step6`)

### 5.1 Public Datasets

Download the public archival datasets directly from their original repositories (all raw files are accessed strictly read-only):

- **BatteryLife (`MATR`, `HUST`, `SNL`, `NA-ion`, `Life labels`)**: Tan et al. (KDD 2025), [https://doi.org/10.1145/3711896.3737372](https://doi.org/10.1145/3711896.3737372)
- **TUM EV LFP Pack Differential Voltage Dataset (`08_TUM_EV_DVA`)**: Bilfinger et al. (mediaTUM 2026), [https://doi.org/10.14459/2026mp1840112](https://doi.org/10.14459/2026mp1840112) (associated article: [https://doi.org/10.1016/j.etran.2026.100589](https://doi.org/10.1016/j.etran.2026.100589))

### 5.2 Run Pipeline

Set `BATTERY_RAW_ROOT` to your local read-only dataset folder containing `01_BatteryLife/raw/{MATR,HUST,SNL,NA-ion,Life labels}.zip` and `08_TUM_EV_DVA/`:

```bash
export BATTERY_RAW_ROOT="/path/to/raw_battery_datasets"
python step1_ingest_readonly.py
python step1b_extract_matr_qdlin_and_raw_frames.py
python step2_audit_cache_and_mining.py
python step3_run_benchmarks.py
python step4_run_ablations_and_supplements.py
python step5_generate_figures.py
python step6_export_macros_and_release.py
```

On Windows PowerShell:

```powershell
$env:BATTERY_RAW_ROOT = "D:\path\to\raw_battery_datasets"
python step1_ingest_readonly.py
```

Pre-computed 5-seed CSV/LaTeX result tables and exact cell-disjoint fold split manifests (`split_manifest_005.json`) are already included in `results_summary/`.

---

## 6. License

This project is released under the [MIT License](LICENSE).
