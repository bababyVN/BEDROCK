"""Full-System Horizon Autotune Test: What happens when EVERY fixed day-window
in CVT-H (EMA 21/50/200, TSMOM 14/30/90/180, ER/CI/VR, Vol/Kelly) is switched
to math-driven horizon selection?

Variants compared cleanly (all 100% strictly causal .shift(1)):
  1) Base_CVTH       : Current CVT-H (fixed 21/50/200 + 14/30/90/180 + 252)
  2) Full_Fast_60    : Entire system shifted to fast scales {5,10,21,42,60}
  3) Full_IR_Auto    : Causal Softmax-IR Autotune across ALL trend, vol & chop scales {5..360}
  4) Full_DDS_Clock  : Dambis-Dubins-Schwarz Stochastic Variance-Clock + Causal Softmax-IR
                       (calendar lookbacks dynamically warp by realized quadratic variation)

Benchmarks:
  - 49 Normal + 49 Inverted 1/P Mirrors (= 98 full-period tests)
  - 49 Mountain (P -> 1/P) + 49 Valley (1/P -> P) (= 98 topology tests)
  - 15d / 1m (30d) / 3m (90d) Cold-Start slices (147 slices each)
"""

from __future__ import annotations

import math
import os
import sys
import time
import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import (
    CVTHKConfig,
    _extract_signals,
    _fast_daily_filters,
    _sim_cvt_unified,
    prepare_cvt_features,
)
from run_massive_realworld_audit import full_stats
from run_mountain_vs_valley_all49 import make_valley_mirror
from run_all_mirrors_unified import stitch_mirror
from run_short_horizon_coldstart_audit import load_all_49_assets
from run_symmetry_audit import invert_ohlcv

SCALES = (5, 10, 21, 42, 90, 180, 360)


@njit(cache=True)
def _causal_softmax_ir_blend(sig_mat: np.ndarray, valid_mat: np.ndarray, r_arr: np.ndarray, ks: np.ndarray, temp: float = 4.0, alpha_ir: float = 2.0 / 91.0):
    K, n_d = sig_mat.shape
    out = np.zeros(n_d, np.float64)
    eff_k = np.zeros(n_d, np.float64)
    ew_mean = np.zeros(K, np.float64)
    ew_var = np.full(K, 1e-4, np.float64)

    for i in range(n_d):
        max_sc = -1e18
        scores = np.empty(K, np.float64)
        cnt = 0
        for k in range(K):
            if valid_mat[k, i]:
                ir_k = ew_mean[k] / math.sqrt(max(1e-8, ew_var[k]))
                sc = min(2.2, max(-2.2, ir_k * temp))
                scores[k] = sc
                if sc > max_sc:
                    max_sc = sc
                cnt += 1
            else:
                scores[k] = -1e9

        if cnt > 0:
            sw = 0.0
            ws = np.zeros(K, np.float64)
            for k in range(K):
                if valid_mat[k, i]:
                    w = math.exp(scores[k] - max_sc)
                    ws[k] = w
                    sw += w
            val = 0.0
            ek = 0.0
            for k in range(K):
                if valid_mat[k, i]:
                    wk = ws[k] / sw
                    val += wk * sig_mat[k, i]
                    ek += wk * ks[k]
            out[i] = max(-1.0, min(1.0, val))
            eff_k[i] = ek

        if i > 0:
            for k in range(K):
                if valid_mat[k, i - 1]:
                    pnl = sig_mat[k, i - 1] * r_arr[i]
                    ew_mean[k] = (1.0 - alpha_ir) * ew_mean[k] + alpha_ir * pnl
                    diff = pnl - ew_mean[k]
                    ew_var[k] = (1.0 - alpha_ir) * ew_var[k] + alpha_ir * (diff * diff)

    return out, eff_k


@njit(cache=True)
def _dds_vol_clock_resample_signal(
    c_arr: np.ndarray,
    qv_norm: np.ndarray,
    ks: np.ndarray,
    zb_arr: np.ndarray,
):
    """Dambis-Dubins-Schwarz Stochastic Variance Clock:
    Under quadratic-variation time tau_t = sum(sigma_i^2 / sigma_ref^2),
    compute EMA-Z & TSMOM over equivalent intrinsic volatility-time horizons!"""
    n_d = c_arr.shape[0]
    K = ks.shape[0]
    ema_z = np.zeros((K, n_d), np.float64)
    tsmom = np.zeros((K, n_d), np.float64)
    valid = np.zeros((K, n_d), np.bool_)

    # Causal adaptive EMAs driven by warped dt = clip(qv_norm[i], 0.35, 3.0)
    emas = np.full(K, c_arr[0] if n_d > 0 else 1.0, np.float64)
    tau_cum = 0.0
    tau_hist = np.zeros(n_d, np.float64)

    for i in range(n_d):
        dt = min(3.0, max(0.35, qv_norm[i]))
        tau_cum += dt
        tau_hist[i] = tau_cum
        zb = max(0.008, zb_arr[i])

        for k in range(K):
            span_k = ks[k]
            alpha = min(0.85, 2.0 * dt / (span_k + dt))
            emas[k] = (1.0 - alpha) * emas[k] + alpha * c_arr[i]
            if i >= 2:
                scale_m = max(1.6, 0.85 * math.sqrt(span_k / 5.0))
                z = (c_arr[i] / max(emas[k], 1e-12) - 1.0) / (scale_m * zb)
                ema_z[k, i] = max(-1.0, min(1.0, z))

            # Find causal lookback index j where tau_cum - tau_hist[j] >= span_k
            # Only valid if enough intrinsic volatility time OR min bars elapsed
            if tau_cum >= span_k and i >= 2:
                # Binary search on monotonic tau_hist[0..i]
                target_tau = tau_cum - span_k
                lo = 0
                hi = i - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if tau_hist[mid] <= target_tau:
                        lo = mid
                    else:
                        hi = mid - 1
                eff_dt = max(1.0, float(i - lo))
                lr = math.log(max(c_arr[i], 1e-12) / max(c_arr[lo], 1e-12))
                tsmom[k, i] = max(-1.2, min(1.2, lr / (zb * math.sqrt(eff_dt))))
                valid[k, i] = True
            elif i >= 1 and k == 0:
                lr = math.log(max(c_arr[i], 1e-12) / max(c_arr[0], 1e-12))
                tsmom[k, i] = max(-1.2, min(1.2, lr / (zb * math.sqrt(float(i)))))
                valid[k, i] = True

    return ema_z, tsmom, valid


@njit(cache=True)
def _compute_adaptive_cvt_signal(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    te_arr: np.ndarray,
    er_eff: np.ndarray,
    ci_eff: np.ndarray,
    vr_fast: np.ndarray,
    vr_slow: np.ndarray,
    er_base: np.ndarray,
    bpv_vol_d: np.ndarray,
    ann_vol_slow: np.ndarray,
    spike_ratio: np.ndarray,
    down_semi: np.ndarray,
    dsv_bocpd: np.ndarray,
    asym_ratio: np.ndarray,
    don_pos: np.ndarray,
    gap_share: np.ndarray,
    sr_long: np.ndarray,
    eff_k_norm: np.ndarray,  # 0 (fast ~10-27d) -> 1 (slow ~180-360d)
    tdy: float,
):
    n = opens.shape[0]
    tw_spot = np.empty(n, np.float64)
    eb_arr = np.empty(n, np.float64)
    sch_arr = np.empty(n, np.bool_)
    pl_arr = np.empty(n, np.float64)
    d_ratio_arr = np.empty(n, np.float64)

    sqrt_td = math.sqrt(tdy)
    last_day = ts_ms[0] // 86400000
    schmitt_bear = False
    bear_streak = 0

    for i in range(n):
        te = te_arr[i]
        pers = min(1.0, max(0.0, (vr_slow[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - ann_vol_slow[i]) / 0.20))
        gap_boost = min(1.0, gap_share[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        eff_calm = max(calm_asset, 0.70 * gap_boost)
        bear_center = -0.16 - 0.22 * eff_calm

        # Adaptive Schmitt confirm bars: 2d when fast regime, up to 4d when slow macro regime
        req_streak = 2 if eff_k_norm[i] < 0.35 else (3 if eff_k_norm[i] < 0.75 else 4)
        cur_day = ts_ms[i] // 86400000
        if cur_day > last_day:
            if te < bear_center - 0.05:
                bear_streak += 1
            else:
                bear_streak = 0
            if not schmitt_bear and bear_streak >= req_streak:
                schmitt_bear = True
            elif schmitt_bear and te > bear_center + 0.12:
                schmitt_bear = False
            last_day = cur_day

        bf = (
            1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
            if schmitt_bear
            else 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
        )
        u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
        wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf

        er_lo = max(0.10, er_base[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (er_eff[i] - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci_eff[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr_fast[i] - 0.70) / 0.60))
        )

        diff_vol_d = bpv_vol_d[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))
        tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)

        if ann_vol_fast > 0.85 and spike_ratio[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (spike_ratio[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = down_semi[i] * sqrt_td
        d_base = max(0.05, dsv_bocpd[i])
        dyn_t = (1.35 + 0.25 * eff_calm) * d_base
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (
            1.0
            + (0.75 * (1.0 - 0.5 * eff_calm))
            * max(0.0, asym_ratio[i] - 1.15)
            * max(0.0, 0.55 - don_pos[i]) / 0.55
        )
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        tw_spot[i] = tw
        eb_arr[i] = eb
        sch_arr[i] = schmitt_bear
        pl_arr[i] = pl
        d_ratio_arr[i] = dsv_a / d_base

    return tw_spot, eb_arr, sch_arr, pl_arr, d_ratio_arr


def eval_all_variants(df: pd.DataFrame, tdy: float, modes: list[str], cap: float = 1_000_000.0, fee: float = 0.0002) -> dict[str, dict]:
    """Compute prepare_cvt_features & multi-scale ER/CI ONCE per df, then run all 4 modes cleanly."""
    feat = prepare_cvt_features(df, trading_days_yr=tdy, enable_1h_osc=False)
    d = feat[["timestamp", "open", "high", "low", "close"]].copy().set_index("timestamp")
    c = d["close"]
    c_arr = np.ascontiguousarray(c.to_numpy(float))
    n_d = len(c_arr)
    log_ret = np.log(c / c.shift(1)).fillna(0.0)
    r_arr = np.ascontiguousarray(log_ret.to_numpy(float))
    vol20 = log_ret.rolling(20, min_periods=5).std().fillna(0.025).clip(lower=0.004)
    zb_arr = np.ascontiguousarray(feat["bpv_vol_d"].clip(lower=0.012).to_numpy(float))
    zb = pd.Series(zb_arr, index=d.index)
    ks = np.array(SCALES, dtype=np.float64)
    K = len(SCALES)

    def _er(w: int) -> pd.Series:
        net = (c - c.shift(w)).abs()
        path = c.diff().abs().rolling(w, min_periods=max(2, min(5, w))).sum()
        return (net / path.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)

    def _ci(w: int) -> pd.Series:
        prev_c = c.shift(1).fillna(c)
        tr = pd.concat([d["high"] - d["low"], (d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()], axis=1).max(axis=1)
        atr_s = tr.rolling(w, min_periods=max(2, min(5, w))).sum()
        sp = (d["high"].rolling(w, min_periods=max(2, min(5, w))).max() - d["low"].rolling(w, min_periods=max(2, min(5, w))).min()).replace(0.0, np.nan)
        return (100.0 * np.log10((atr_s / sp).clip(lower=1.0)) / math.log10(float(w))).fillna(50.0).clip(20.0, 80.0)

    er_fast = (0.5 * (_er(10) + _er(20))).shift(1).fillna(0.30).to_numpy(float)
    er_med = (0.5 * (_er(20) + _er(42))).shift(1).fillna(0.30).to_numpy(float)
    er_slow = (0.5 * (_er(42) + _er(90))).shift(1).fillna(0.30).to_numpy(float)
    ci_fast = _ci(10).shift(1).fillna(50.0).to_numpy(float)
    ci_med = _ci(20).shift(1).fillna(50.0).to_numpy(float)
    ci_slow = _ci(42).shift(1).fillna(50.0).to_numpy(float)

    vr_fast_short = ((np.log(c / c.shift(3)).fillna(0.0).rolling(20, min_periods=5).var()) / (3.0 * log_ret.rolling(20, min_periods=5).var().replace(0.0, np.nan))).fillna(1.0).clip(0.3, 2.5).shift(1).fillna(1.0).to_numpy(float)
    vr_slow_short = ((np.log(c / c.shift(5)).fillna(0.0).rolling(60, min_periods=10).var()) / (5.0 * log_ret.rolling(60, min_periods=10).var().replace(0.0, np.nan))).fillna(1.0).clip(0.3, 2.5).shift(1).fillna(1.0).to_numpy(float)

    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 10**6)
    o = np.ascontiguousarray(feat["open"].to_numpy(float))
    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c_np = np.ascontiguousarray(feat["close"].to_numpy(float))
    dz = np.zeros(n_d, np.float64)
    df_b = np.zeros(n_d, np.bool_)
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

    # Precompute common arrays for custom modes
    ez_cal = np.zeros((K, n_d), np.float64)
    ts_cal = np.zeros((K, n_d), np.float64)
    val_cal = np.zeros((K, n_d), np.bool_)
    for j, k in enumerate(SCALES):
        em = c.ewm(span=k, adjust=False).mean()
        sm = max(1.6, 0.85 * math.sqrt(k / 5.0))
        z = ((c / em - 1.0) / (sm * zb)).fillna(0.0).clip(-1.0, 1.0)
        s = (np.log(c / c.shift(k)) / (vol20 * math.sqrt(float(k)))).clip(-1.2, 1.2)
        ez_cal[j] = z.to_numpy(float)
        ts_cal[j] = s.fillna(0.0).to_numpy(float)
        val_cal[j] = s.notna().to_numpy(bool) | (np.arange(n_d) >= min(5, k))

    results: dict[str, dict] = {}
    for mode in modes:
        if mode == "Base_CVTH":
            _, _, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat, CVTHKConfig(enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0))
        else:
            if mode == "Full_Fast_60":
                fast_ks = np.array([5.0, 10.0, 21.0, 42.0], dtype=np.float64)
                ez_b, _ = _causal_softmax_ir_blend(ez_cal[:4], val_cal[:4], r_arr, fast_ks, 3.0, 2.0 / 61.0)
                ts_b, _ = _causal_softmax_ir_blend(ts_cal[:4], val_cal[:4], r_arr, fast_ks, 3.0, 2.0 / 61.0)
                te_raw = 0.65 * ez_b + 0.35 * (ts_b / 1.1)
                eff_k_norm = np.full(n_d, 0.15, np.float64)
                er_eff, ci_eff, vr_f, vr_s = er_fast, ci_fast, vr_fast_short, vr_slow_short
            else:
                if mode == "Full_DDS_Clock":
                    vol_fast = log_ret.rolling(10, min_periods=3).std().fillna(0.025).clip(lower=0.004)
                    vol_base = log_ret.rolling(90, min_periods=10).std().bfill().fillna(0.025).clip(lower=0.005)
                    qv_norm = np.ascontiguousarray(((vol_fast / vol_base) ** 2).fillna(1.0).to_numpy(float))
                    ez_m, ts_m, val_m = _dds_vol_clock_resample_signal(c_arr, qv_norm, ks, zb_arr)
                else:
                    ez_m, ts_m, val_m = ez_cal, ts_cal, val_cal
                comb_mat = np.vstack([ez_m, ts_m / 1.1])
                comb_val = np.vstack([val_m, val_m])
                comb_ks = np.concatenate([ks, ks])
                te_raw, eff_k = _causal_softmax_ir_blend(comb_mat, comb_val, r_arr, comb_ks, 3.5, 2.0 / 91.0)
                eff_k_norm = np.clip((np.log(np.maximum(5.0, eff_k)) - math.log(5.0)) / (math.log(360.0) - math.log(5.0)), 0.0, 1.0)
                eff_k_norm = np.roll(eff_k_norm, 1); eff_k_norm[0] = 0.25
                er_eff = np.where(eff_k_norm < 0.35, er_fast, np.where(eff_k_norm < 0.70, er_med, er_slow))
                ci_eff = np.where(eff_k_norm < 0.35, ci_fast, np.where(eff_k_norm < 0.70, ci_med, ci_slow))
                vr_f = feat["vr5"].to_numpy(float)
                vr_s = feat["vr_slow"].to_numpy(float)

            te_s = pd.Series(te_raw, index=d.index).shift(1).fillna(0.0).to_numpy(float)
            j_w = np.minimum(0.35, 0.12 + 0.30 * np.maximum(feat["jump_share"].to_numpy(float), np.minimum(1.0, feat["gap_share"].to_numpy(float) / 0.35)))
            te = np.ascontiguousarray((1.0 - j_w) * te_s + j_w * feat["kal_sig"].to_numpy(float))
            tw_s, eb, sch, pl, d_rat = _compute_adaptive_cvt_signal(
                ts_ms, o, te,
                np.ascontiguousarray(er_eff), np.ascontiguousarray(ci_eff),
                np.ascontiguousarray(vr_f), np.ascontiguousarray(vr_s),
                np.ascontiguousarray(feat["er_base"].to_numpy(float)),
                np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float)),
                np.ascontiguousarray(feat["ann_vol_slow"].to_numpy(float)),
                np.ascontiguousarray(feat["spike_ratio"].to_numpy(float)),
                np.ascontiguousarray(feat["down_semi"].to_numpy(float)),
                np.ascontiguousarray(feat["dsv_bocpd"].to_numpy(float)),
                np.ascontiguousarray(feat["asym_ratio"].to_numpy(float)),
                np.ascontiguousarray(feat["don_pos"].to_numpy(float)),
                np.ascontiguousarray(feat["gap_share"].to_numpy(float)),
                np.ascontiguousarray(feat["sr_long"].to_numpy(float)),
                np.ascontiguousarray(eff_k_norm), tdy,
            )

        eq, _, _, _, _, _, _ = _sim_cvt_unified(
            ts_ms, o, h, l, c_np, tw_s, eb, sch, te, pl, d_rat,
            np.ascontiguousarray(feat["hk_raw"].to_numpy(float)),
            np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
            np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
            np.ascontiguousarray(feat["borrow_apy"].to_numpy(float)),
            False, dz, dz, dz, dz, df_b,
            False, 1.0, False,
            0.04 / tdy, 0.0, 0.0, fee, 1.10, cap,
        )
        results[mode] = full_stats(eq, cap, yrs)
    return results


def main() -> None:
    t0 = time.perf_counter()
    assets, _ = load_all_49_assets()
    modes = ["Base_CVTH", "Full_Fast_60", "Full_IR_Auto", "Full_DDS_Clock"]

    # Part 1: 49 Normal + 49 Mirror
    res_norm = {m: [] for m in modes}
    res_mirr = {m: [] for m in modes}
    res_mtn = {m: [] for m in modes}
    res_val = {m: [] for m in modes}
    hold_norm, hold_mirr, hold_mtn, hold_val = [], [], [], []

    cap = 1_000_000.0; fee = 0.0002
    hl = {"BTC", "ETH", "SOL", "DOGE", "NVDA", "TSLA", "SPY", "QQQ", "RIOT", "CS2_GloveCase"}
    hl_rows = []

    for name, df, cat, tdy in assets:
        for label_df, h_list, r_dict in [
            (df, hold_norm, res_norm),
            (invert_ohlcv(df), hold_mirr, res_mirr),
            (stitch_mirror(df), hold_mtn, res_mtn),
            (make_valley_mirror(df), hold_val, res_val),
        ]:
            yrs = (label_df["timestamp"].iloc[-1] - label_df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            bh = ((cap * (1.0 - fee)) / float(label_df["open"].iloc[0])) * label_df["close"].to_numpy(float)
            h_list.append(full_stats(bh, cap, yrs))
            res_all = eval_all_variants(label_df, tdy, modes, cap, fee)
            for m in modes:
                r_dict[m].append(res_all[m])

        if name in hl:
            idx = len(hold_norm) - 1
            hl_rows.append({
                "Asset": name,
                "Hold": f"{hold_norm[idx]['Mult']:.2f}x",
                "Base_CVTH": f"{res_norm['Base_CVTH'][idx]['Mult']:.2f}x({res_norm['Base_CVTH'][idx]['MaxDD%']:.0f}%)",
                "Fast60": f"{res_norm['Full_Fast_60'][idx]['Mult']:.2f}x({res_norm['Full_Fast_60'][idx]['MaxDD%']:.0f}%)",
                "IR_Auto": f"{res_norm['Full_IR_Auto'][idx]['Mult']:.2f}x({res_norm['Full_IR_Auto'][idx]['MaxDD%']:.0f}%)",
                "DDS_Clock": f"{res_norm['Full_DDS_Clock'][idx]['Mult']:.2f}x({res_norm['Full_DDS_Clock'][idx]['MaxDD%']:.0f}%)",
            })

    print("=== KEY ASSETS COMPARISON (NORMAL) ===")
    print(pd.DataFrame(hl_rows).to_string(index=False))

    print("\n=== FULL-SYSTEM MATH HORIZON SUMMARY (49 ASSETS x 4 TOPOLOGIES = 196 BENCHMARKS) ===")
    print(f"{'Suite(N)':<20} {'Mode':<15} {'GeoMean':>9} {'Median':>8} {'AvgDD':>7} {'Lose(<1x)':>10} {'>Hold':>8} {'>Base':>8}")
    for suite, h_lst, r_dict in [
        ("1.Normal(49)", hold_norm, res_norm),
        ("2.Mirror_1/P(49)", hold_mirr, res_mirr),
        ("3.Mountain(49)", hold_mtn, res_mtn),
        ("4.Valley(49)", hold_val, res_val),
    ]:
        hm_arr = np.array([x["Mult"] for x in h_lst])
        bm_arr = np.array([x["Mult"] for x in r_dict["Base_CVTH"]])
        for m in ["Hold"] + modes:
            lst = h_lst if m == "Hold" else r_dict[m]
            ms = np.array([max(1e-9, x["Mult"]) for x in lst])
            dds = np.array([x["MaxDD%"] for x in lst])
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            mdd = float(np.mean(dds))
            lose = int(np.sum(ms < 0.9999))
            bh_c = int(np.sum(ms > hm_arr)) if m != "Hold" else 0
            bb_c = int(np.sum(ms > bm_arr)) if m not in ("Hold", "Base_CVTH") else 0
            print(f"{suite:<20} {m:<15} {geo:>8.2f}x {med:>7.2f}x {mdd:>6.1f}% {lose:>4}/{len(ms):<5} {bh_c:>3}/{len(ms):<4} {bb_c:>3}/{len(ms):<4}")

    # Part 2: 30d & 90d Cold-Start Check (does dropping hardcoded 21/50/200 improve 1-3m Cold-Start?)
    rng = np.random.default_rng(42)
    print("\n=== COLD-START 30D & 90D (0 NGAY WARMUP TRUOC DO) ===")
    print(f"{'Horizon':<10} {'Mode':<15} {'N':>4} {'GeoMean':>9} {'Median':>8} {'Min':>8} {'Lose(<1x)':>12} {'>=Base':>10}")
    for label, days in [("1m(30d)", 30), ("3m(90d)", 90)]:
        m_store = {m: [] for m in ["Hold"] + modes}
        for name, df, cat, tdy in assets:
            n = len(df)
            if n < days + 5:
                continue
            for s in rng.integers(0, n - days, size=3):
                sub = df.iloc[int(s) : int(s) + days].reset_index(drop=True)
                p0, p1 = float(sub["open"].iloc[0]), float(sub["close"].iloc[-1])
                m_store["Hold"].append(p1 / max(p0, 1e-12))
                res_sub = eval_all_variants(sub, tdy, modes)
                for m in modes:
                    m_store[m].append(res_sub[m]["Mult"])
        b_arr = np.array(m_store["Base_CVTH"])
        for m in ["Hold"] + modes:
            arr = np.array(m_store[m])
            geo = float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9)))))
            med = float(np.median(arr))
            mn = float(np.min(arr))
            lose = int(np.sum(arr < 0.9999))
            bb = int(np.sum(arr >= b_arr - 1e-6)) if m != "Base_CVTH" else len(arr)
            print(f"{label:<10} {m:<15} {len(arr):>4} {geo:>8.3f}x {med:>7.3f}x {mn:>7.3f}x {lose:>4}/{len(arr):<7} {bb:>4}/{len(arr)}")

    print(f"\nDone in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
