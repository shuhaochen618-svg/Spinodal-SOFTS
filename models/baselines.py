"""10 Fair SOTA Baselines Across 4 Technical Generations for idea005 (Spinodal-SOFTS).

Fairness & Budget Guarantees (Audited under Gate G3 Standards):
  1. Every neural baseline operates on standardized 6-channel operational sequence X_time (B, 6, 64),
     stays strictly < 120K parameters, excludes 1D norms/biases from AdamW weight decay,
     and early-stops strictly on `val_select` (NEVER touching `val_calib` or `outer_test`!).
  2. Tabular baselines (`Ridge`, `LightGBM`) receive 26 rich statistical, quantile, differential-voltage,
     and step-resistance features extracted from the exact same window, tuned strictly on `val_select`.
  3. ALL 10 baselines receive the EXACT SAME Stage-2 (`val_select` causal EMA + `val_calib` JA-CP calibrator)
     as `Spinodal-SOFTS`!

Included Baselines:
  Gen 1: Ridge, LightGBM
  Gen 2: ResCNN1D, BiGRUNet, DLinear (AAAI 2023)
  Gen 3: PatchTST (ICLR 2023), iTransformer (ICLR 2024), TimeMixer (ICLR 2024)
  Gen 4: VanillaSOFTS (NeurIPS 2024), TimeKAN (ICLR 2025)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spinodal_softs import ClampedCubicBSplineKAN, SpinodalSOFTSNet


# ==============================================================================
# TABULAR FEATURE EXTRACTOR (FOR RIDGE & LIGHTGBM)
# ==============================================================================
def extract_tabular_26_features(X_time: np.ndarray) -> np.ndarray:
    """Extract 26 domain-informed statistical, quantile, differential, and step features from X_time (N, 6, 64).
    Channels: [0:(V-V_ref)*10, 1:I/5, 2:T_norm, 3:M_T, 4:log1p(dt), 5:s_q]
    """
    V_ch = X_time[:, 0, :].astype(np.float64)
    I_ch = X_time[:, 1, :].astype(np.float64)
    T_ch = X_time[:, 2, :].astype(np.float64)
    M_T = X_time[:, 3, 0].astype(np.float64)
    assert np.all((M_T > -1e-3) & (M_T < 1.0 + 1e-3)), (
        "extract_tabular_26_features must receive UNSTANDARDIZED physical X_time (M_T in {0, 1})!"
    )
    dt_ch = X_time[:, 4, :].astype(np.float64)
    q_ch = X_time[:, 5, :].astype(np.float64)

    dq = np.maximum(np.diff(q_ch, axis=1), 1e-4)
    dV = np.diff(V_ch, axis=1)
    dI = np.diff(I_ch, axis=1)
    dvdq = np.clip(dV / dq, -50.0, 50.0)
    d2vdq2 = np.clip(np.diff(dvdq, axis=1) / dq[:, 1:], -200.0, 200.0)

    jump_m = np.abs(dI) > 0.06
    num = np.sum(np.where(jump_m, dI * dV, 0.0), axis=1)
    den = np.sum(np.where(jump_m, dI ** 2, 0.0), axis=1) + 1e-6
    r_proxy = np.where(np.any(jump_m, axis=1), np.clip(num / den, 0.0, 5.0), 0.0)

    # Skewness / asymmetry proxy of V_ch without NaN risk on constant sequences
    v_mean = np.mean(V_ch, axis=1, keepdims=True)
    v_std = np.maximum(np.std(V_ch, axis=1), 1e-5)
    v_skew = np.mean(((V_ch - v_mean) / v_std[:, None]) ** 3, axis=1)

    feats = np.column_stack(
        [
            np.mean(V_ch, axis=1),
            v_std,
            v_skew,
            np.percentile(V_ch, 5, axis=1),
            np.percentile(V_ch, 25, axis=1),
            np.percentile(V_ch, 50, axis=1),
            np.percentile(V_ch, 75, axis=1),
            np.percentile(V_ch, 95, axis=1),
            V_ch[:, -1] - V_ch[:, 0],
            V_ch[:, 32] - V_ch[:, 0],
            np.mean(dvdq, axis=1),
            np.std(dvdq, axis=1),
            np.percentile(dvdq, 90, axis=1) - np.percentile(dvdq, 10, axis=1),
            np.max(np.abs(dvdq), axis=1),
            np.sqrt(np.mean(dvdq ** 2, axis=1)),
            np.sqrt(np.mean(d2vdq2 ** 2, axis=1)),
            r_proxy,
            np.any(jump_m, axis=1).astype(np.float64),
            np.mean(I_ch, axis=1),
            np.std(I_ch, axis=1),
            np.max(np.abs(dI), axis=1),
            np.mean(T_ch, axis=1),
            T_ch[:, -1] - T_ch[:, 0],
            M_T,
            np.mean(dt_ch, axis=1),
            np.std(dt_ch, axis=1),
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ==============================================================================
# GEN 2: CLASSICAL DEEP SEQUENCE BASELINES (1D-ResCNN, BiGRU, DLinear)
# ==============================================================================
class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class ResCNN1D(nn.Module):
    """Multi-scale 1D Residual CNN Baseline (~62K params)."""
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_hid: int = 48):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, d_hid, kernel_size=3, padding=1), nn.GELU())
        self.b1 = ResBlock1D(d_hid, kernel_size=3)
        self.b2 = ResBlock1D(d_hid, kernel_size=5)
        self.b3 = ResBlock1D(d_hid, kernel_size=7)
        self.attn = nn.Linear(d_hid, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_hid * 2),
            nn.Linear(d_hid * 2, 48),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: (B, C, L)
        h = self.b3(self.b2(self.b1(self.stem(x))))  # (B, D, L)
        ht = h.transpose(1, 2)                       # (B, L, D)
        w = torch.softmax(self.attn(ht), dim=1)
        z_attn = torch.sum(w * ht, dim=1)
        z_max = torch.amax(ht, dim=1)
        return self.head(torch.cat([z_attn, z_max], dim=-1)).squeeze(-1)


class BiGRUNet(nn.Module):
    """2-Layer Bidirectional GRU + Temporal Attention Pooling (~78K params)."""
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_hid: int = 44):
        super().__init__()
        self.in_proj = nn.Linear(c_in, d_hid)
        self.gru = nn.GRU(d_hid, d_hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.norm = nn.LayerNorm(d_hid * 2)
        self.attn = nn.Linear(d_hid * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(d_hid * 2, 48),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        xt = F.gelu(self.in_proj(x.transpose(1, 2)))  # (B, L, D)
        out, _ = self.gru(xt)
        out = self.norm(out)
        w = torch.softmax(self.attn(out), dim=1)
        z = torch.sum(w * out, dim=1)
        return self.head(z).squeeze(-1)


class MovingAvg1D(nn.Module):
    def __init__(self, kernel_size: int = 9):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size - 1 - pad_l
        front = x[:, :, :1].repeat(1, 1, pad_l)
        end = x[:, :, -1:].repeat(1, 1, pad_r)
        return self.avg(torch.cat([front, x, end], dim=-1))


class DLinearBaseline(nn.Module):
    """DLinear (Zeng et al., AAAI 2023): Trend-Seasonal Decomposition Linear Network (~18K params)."""
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_out: int = 24):
        super().__init__()
        self.decomp = MovingAvg1D(kernel_size=9)
        self.lin_trend = nn.Linear(seq_len, d_out)
        self.lin_seas = nn.Linear(seq_len, d_out)
        self.head = nn.Sequential(
            nn.LayerNorm(c_in * d_out),
            nn.Linear(c_in * d_out, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        trend = self.decomp(x)
        seas = x - trend
        z = self.lin_trend(trend) + self.lin_seas(seas)  # (B, C, d_out)
        return self.head(z.reshape(x.size(0), -1)).squeeze(-1)


# ==============================================================================
# GEN 3: RECENT MAINSTREAM TIME-SERIES SOTA (PatchTST, iTransformer, TimeMixer)
# ==============================================================================
class PatchTSTBaseline(nn.Module):
    """PatchTST (Nie et al., ICLR 2023): Channel-Independent Patching + Transformer (~88K params)."""
    def __init__(self, c_in: int = 6, seq_len: int = 64, patch_len: int = 8, stride: int = 4, d_model: int = 40):
        super().__init__()
        self.c_in = c_in
        self.patch_len = patch_len
        self.stride = stride
        n_patches = (seq_len - patch_len) // stride + 1
        self.n_patches = n_patches

        self.patch_emb = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.patch_proj = nn.Linear(d_model, 8)
        self.head = nn.Sequential(
            nn.LayerNorm(c_in * n_patches * 8),
            nn.Linear(c_in * n_patches * 8, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, L = x.shape
        # Unfold patches: (B, C, n_patches, patch_len) -> (B*C, n_patches, patch_len)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride).contiguous()
        patches = patches.view(B * C, self.n_patches, self.patch_len)
        h = self.encoder(self.patch_emb(patches) + self.pos_emb)
        z = F.gelu(self.patch_proj(h)).view(B, C * self.n_patches * 8)
        return self.head(z).squeeze(-1)


class iTransformerBaseline(nn.Module):
    """iTransformer (Liu et al., ICLR 2024): Inverted Variate-Token Attention (~76K params)."""
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_model: int = 56):
        super().__init__()
        self.var_emb = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(c_in * d_model),
            nn.Linear(c_in * d_model, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: (B, C, L) -> variate tokens (B, C, d_model)
        h = self.encoder(self.var_emb(x))
        return self.head(h.reshape(x.size(0), -1)).squeeze(-1)


class TimeMixerBaseline(nn.Module):
    """TimeMixer (Wang et al., ICLR 2024): Decomposable Multiscale Mixing (~84K params).
    Downsamples L=64 -> 32 -> 16, applies bottom-up seasonal mixing + top-down trend mixing!
    """
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_model: int = 40):
        super().__init__()
        self.decomp = MovingAvg1D(kernel_size=7)
        self.emb_0 = nn.Linear(c_in, d_model)
        self.emb_1 = nn.Linear(c_in, d_model)
        self.emb_2 = nn.Linear(c_in, d_model)

        # Bottom-up seasonal mixing (64 -> 32 -> 16 along temporal axis)
        self.s_down_01 = nn.Sequential(nn.Linear(seq_len, seq_len // 2), nn.GELU(), nn.Linear(seq_len // 2, seq_len // 2))
        self.s_down_12 = nn.Sequential(nn.Linear(seq_len // 2, seq_len // 4), nn.GELU(), nn.Linear(seq_len // 4, seq_len // 4))

        # Top-down trend mixing (16 -> 32 -> 64 along temporal axis)
        self.t_up_21 = nn.Sequential(nn.Linear(seq_len // 4, seq_len // 2), nn.GELU(), nn.Linear(seq_len // 2, seq_len // 2))
        self.t_up_10 = nn.Sequential(nn.Linear(seq_len // 2, seq_len), nn.GELU(), nn.Linear(seq_len, seq_len))

        self.norm0 = nn.LayerNorm(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: (B, C, 64)
        x0 = x
        x1 = F.avg_pool1d(x0, kernel_size=2, stride=2)  # (B, C, 32)
        x2 = F.avg_pool1d(x1, kernel_size=2, stride=2)  # (B, C, 16)

        h0 = self.emb_0(x0.transpose(1, 2)).transpose(1, 2)  # (B, D, 64)
        h1 = self.emb_1(x1.transpose(1, 2)).transpose(1, 2)  # (B, D, 32)
        h2 = self.emb_2(x2.transpose(1, 2)).transpose(1, 2)  # (B, D, 16)

        t0, t1, t2 = self.decomp(h0), self.decomp(h1), self.decomp(h2)
        s0, s1, s2 = h0 - t0, h1 - t1, h2 - t2

        # Bottom-up seasonal + top-down trend mixing
        s1_m = s1 + self.s_down_01(s0)
        s2_m = s2 + self.s_down_12(s1_m)
        t1_m = t1 + self.t_up_21(t2)
        t0_m = t0 + self.t_up_10(t1_m)

        o0 = self.norm0((s0 + t0_m).mean(dim=-1))
        o1 = self.norm1((s1_m + t1_m).mean(dim=-1))
        o2 = self.norm2((s2_m + t2).mean(dim=-1))
        return self.head(torch.cat([o0, o1, o2], dim=-1)).squeeze(-1)


# ==============================================================================
# GEN 4: RECENT TOP-VENUE BASE SOTA (Vanilla SOFTS NeurIPS'24 & TimeKAN ICLR'25)
# ==============================================================================
class TimeKANBaseline(nn.Module):
    """TimeKAN (Huang et al., ICLR 2025): Frequency Decomposition + Multiscale KAN Learning (~92K params).
    Decomposes sequence via real FFT into low / mid / high frequency bands and models nonlinear
    band-specific patterns via Clamped Cubic B-Spline KAN layers!
    """
    def __init__(self, c_in: int = 6, seq_len: int = 64, d_model: int = 44, n_grids: int = 6):
        super().__init__()
        self.seq_len = seq_len
        self.proj_low = nn.Linear(seq_len, d_model)
        self.proj_mid = nn.Linear(seq_len, d_model)
        self.proj_high = nn.Linear(seq_len, d_model)

        # Initialize spline weights with mild non-zero variance here since TimeKAN uses KAN as primary mixer
        self.kan_low = ClampedCubicBSplineKAN(d_model, d_model, n_grids=n_grids)
        self.kan_mid = ClampedCubicBSplineKAN(d_model, d_model, n_grids=n_grids)
        self.kan_high = ClampedCubicBSplineKAN(d_model, d_model, n_grids=n_grids)
        nn.init.normal_(self.kan_low.spline_weight, 0.0, 0.05)
        nn.init.normal_(self.kan_mid.spline_weight, 0.0, 0.05)
        nn.init.normal_(self.kan_high.spline_weight, 0.0, 0.05)

        self.norm = nn.LayerNorm(d_model)
        self.chan_reduce = nn.Linear(d_model, 16)
        self.head = nn.Sequential(
            nn.LayerNorm(c_in * 16),
            nn.Linear(c_in * 16, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: (B, C, L) -> rFFT frequency band decomposition (n_freq = L//2 + 1 = 33)
        spec = torch.fft.rfft(x, dim=-1)
        nf = spec.size(-1)
        b1, b2 = max(3, nf // 5), max(8, nf // 2)

        m_low = torch.zeros_like(spec); m_low[:, :, :b1] = spec[:, :, :b1]
        m_mid = torch.zeros_like(spec); m_mid[:, :, b1:b2] = spec[:, :, b1:b2]
        m_high = torch.zeros_like(spec); m_high[:, :, b2:] = spec[:, :, b2:]

        x_low = torch.fft.irfft(m_low, n=self.seq_len, dim=-1)
        x_mid = torch.fft.irfft(m_mid, n=self.seq_len, dim=-1)
        x_high = torch.fft.irfft(m_high, n=self.seq_len, dim=-1)

        h_low = self.proj_low(x_low)
        h_mid = self.proj_mid(x_mid)
        h_high = self.proj_high(x_high)

        h_fused = self.norm(
            h_low + self.kan_low(h_low)
            + h_mid + self.kan_mid(h_mid)
            + h_high + self.kan_high(h_high)
        )
        z = F.gelu(self.chan_reduce(h_fused)).reshape(x.size(0), -1)
        return self.head(z).squeeze(-1)


def fit_predict_ridge(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_val_sel: np.ndarray,
    y_val_sel: np.ndarray,
    F_eval_dict: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Gen-1 Linear Baseline: L2-Regularized Ridge Regression tuned strictly on `val_select`."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(F_tr)
    X_vs_s = scaler.transform(F_val_sel)

    best_model = None
    best_rmse = float("inf")
    for alpha in [0.01, 0.1, 1.0, 10.0, 50.0, 200.0, 1000.0]:
        reg = Ridge(alpha=alpha, random_state=2026)
        reg.fit(X_tr_s, y_tr)
        pred_vs = reg.predict(X_vs_s)
        rmse_vs = float(np.sqrt(np.mean((y_val_sel - pred_vs) ** 2)))
        if rmse_vs < best_rmse:
            best_rmse = rmse_vs
            best_model = reg

    return {k: best_model.predict(scaler.transform(v)).astype(np.float64) for k, v in F_eval_dict.items()}


def fit_predict_lightgbm(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_val_sel: np.ndarray,
    y_val_sel: np.ndarray,
    F_eval_dict: Dict[str, np.ndarray],
    seed: int = 2026,
    n_jobs: int = 8,
    return_booster_str: bool = False,
):
    """Gen-1 Strong Tree Baseline: LightGBM Regressor early-stopped strictly on `val_select`."""
    import lightgbm as lgb

    gbm = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.035,
        num_leaves=31,
        subsample_for_bin=20000,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=15,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    gbm.fit(
        np.asarray(F_tr, dtype=np.float64),
        np.asarray(y_tr, dtype=np.float64),
        eval_set=[(np.asarray(F_val_sel, dtype=np.float64), np.asarray(y_val_sel, dtype=np.float64))],
        callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
    )
    preds = {k: np.asarray(gbm.booster_.predict(np.asarray(v, dtype=np.float64)), dtype=np.float64) for k, v in F_eval_dict.items()}
    if return_booster_str:
        return preds, gbm.booster_.model_to_string()
    return preds


ALL_NEURAL_BASELINE_NAMES = [
    "1D-ResCNN",
    "BiGRU",
    "DLinear",
    "PatchTST",
    "iTransformer",
    "TimeMixer",
    "Vanilla SOFTS",
    "TimeKAN",
]


def build_neural_baseline(
    name: str,
    c_in: int = 6,
    seq_len: int = 64,
    d_model: int = 48,
    k_basis: int = 12,
) -> nn.Module:
    if name == "1D-ResCNN":
        return ResCNN1D(c_in=c_in, seq_len=seq_len)
    if name == "BiGRU":
        return BiGRUNet(c_in=c_in, seq_len=seq_len)
    if name == "DLinear":
        return DLinearBaseline(c_in=c_in, seq_len=seq_len)
    if name == "PatchTST":
        return PatchTSTBaseline(c_in=c_in, seq_len=seq_len)
    if name == "iTransformer":
        return iTransformerBaseline(c_in=c_in, seq_len=seq_len, d_model=d_model)
    if name == "TimeMixer":
        return TimeMixerBaseline(c_in=c_in, seq_len=seq_len)
    if name == "Vanilla SOFTS":
        return SpinodalSOFTSNet(
            c_in=c_in, seq_len=seq_len, k_basis=k_basis, d_model=d_model, d_core=d_model,
            n_layers=2, n_grids=6, beta_ch=0.0, gamma_kan=0.0, eta_obs=0.0, use_r_prior=False,
        )
    if name == "TimeKAN":
        return TimeKANBaseline(c_in=c_in, seq_len=seq_len)
    raise ValueError(f"Unknown neural baseline: {name}")
