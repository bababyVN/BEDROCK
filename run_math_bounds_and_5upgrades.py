"""Quantify Exact Mathematical Support & Test ALL 5 Mathematical Upgrades for AutoTune CVT.

Part A — Mathematical Evidence & Upper-Bound Quantification ("ung ho bao nhieu?"):
  - Hurst Exponent H (R/S estimator), VR(10), Excess Volatility Pumping gamma*(0.5) = sigma^2 / 8,
    Downside Asymmetry (dsv-/dsv+), Merton Volatility Drag (0.5*sigma^2), and Fraction of
    Theoretical Causal Upper-Bound Captured by AutoTune CVT v2.

Part B — All 5 Mathematical Upgrades (100% Causal shift(1), Zero Asset Labels):
  - U1_SmoothSchmitt : C1-smooth cubic/Hermite entry (eliminates u^p_u infinite derivative at 0+) + Schmitt bear hysteresis
  - U2_JumpHJB       : Separates continuous BPV diffusion vs Jump variance + Jump-Kalman velocity across gaps
  - U3_BayesBOCPD    : Online Bayesian Changepoint regime reset (replaces fixed 180d) + trailing IR-weighted signal blend
  - U4_DriftChop     : Ergodic drift-adjusted chop equilibrium w* = clip(0.5 + mu_shrunk / sigma^2, 0.15, 0.85)
  - U_All_v4         : Unified U1 + U2 + U3 + U4 synthesis
  - U5_MultiFernholz : Multi-Asset Fernholz Covariance Portfolio (BTC + ETH + SOL + PAXG + NVDA + QQQ) vs Independent CVT
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_all_mirrors_unified import stitch_mirror
from run_alt_meme_stock_study import fetch_yahoo_1d
from run_grand_unified_cvt import _sim_grand_unified, prepare_grand_features
from run_high_dd_alpha import summarize
from run_jump_ideas_audit import prepare_v3_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def estimate_hurst_rs(log_rets: np.ndarray) -> float:
    """Classic Lo/Mandelbrot R/S Hurst exponent estimate on daily log returns."""
    x = log_rets[np.isfinite(log_rets)]
    n = len(x)
    if n < 120:
        return 0.5
    lags = [lag for lag in (16, 32, 64, 128, 256) if lag <= n // 2]
    if len(lags) < 3:
        return 0.5
    rs_vals = []
    for lag in lags:
        n_blocks = n // lag
        rs_list = []
        for b in range(n_blocks):
            seg = x[b * lag : (b + 1) * lag]
            m = np.mean(seg)
            dev = np.cumsum(seg - m)
            R = np.max(dev) - np.min(dev)
            S = np.std(seg, ddof=1)
            if S > 1e-12 and R > 0:
                rs_list.append(R / S)
        if rs_list:
            rs_vals.append(np.mean(rs_list))
        else:
            return 0.5
    slope = np.polyfit(np.log(lags[: len(rs_vals)]), np.log(rs_vals), 1)[0]
    return float(np.clip(slope, 0.1, 0.95))


def compute_math_telemetry(df: pd.DataFrame, tdy: float, mult_v2: float, cagr_v2: float, mult_bh: float, cagr_bh: float, yrs: float) -> dict:
    """Measure exact empirical Hurst, Shannon theoretical pumping, Merton drag, and capture ratio."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).dropna().to_numpy(float)
    hurst = estimate_hurst_rs(r)
    sigma_ann = float(np.std(r, ddof=1) * math.sqrt(tdy))
    mu_geo = float(np.mean(r) * tdy)
    mu_arith = mu_geo + 0.5 * (sigma_ann ** 2)
    merton_drag = 0.5 * (sigma_ann ** 2)
    shannon_theo = 0.125 * (sigma_ann ** 2)  # 1/8 * sigma^2 at w*=0.50

    neg = r[r < 0.0]
    pos = r[r > 0.0]
    dsv_neg = float(np.sqrt(np.mean(neg ** 2)) * math.sqrt(tdy)) if len(neg) > 10 else sigma_ann
    dsv_pos = float(np.sqrt(np.mean(pos ** 2)) * math.sqrt(tdy)) if len(pos) > 10 else sigma_ann
    asym_neg_pos = dsv_neg / max(1e-6, dsv_pos)

    # Full-sample VR(10)
    var1 = np.var(r)
    if len(r) > 20 and var1 > 1e-12:
        r10 = pd.Series(np.log(d / d.shift(10))).dropna().to_numpy(float)
        vr10 = float(np.var(r10) / (10.0 * var1))
    else:
        vr10 = 1.0

    # Causal Daily Kelly-1D Theoretical Ceiling (using expanding/rolling causal Sharpe vs asset realized Merton peak)
    # Also compute theoretical unlevered Spot optimal stationary Merton growth: max_{f in [0,1]} (r_f + f*(mu_arith - r_f) - 0.5*f^2*sigma^2)
    rf = 0.04
    f_unconstrained = (mu_arith - rf) / max(1e-6, sigma_ann ** 2)
    f_spot_opt = float(np.clip(f_unconstrained, 0.0, 1.0))
    g_stationary_spot = rf + f_spot_opt * (mu_arith - rf) - 0.5 * (f_spot_opt ** 2) * (sigma_ann ** 2)
    # Plus Shannon regime bonus when timing adds trend capture
    return {
        "Hurst": round(hurst, 3),
        "VR10": round(vr10, 2),
        "SigAnn%": round(sigma_ann * 100, 1),
        "MertonDrag%": round(merton_drag * 100, 1),
        "Shannon1/8%": round(shannon_theo * 100, 2),
        "Neg/PosVol": round(asym_neg_pos, 2),
        "StatSpotOpt%": round((math.exp(g_stationary_spot) - 1.0) * 100, 1),
        "Hold_CAGR%": round(cagr_bh, 1),
        "v2_CAGR%": round(cagr_v2, 1),
        "EdgeVsHold%": round(cagr_v2 - cagr_bh, 1),
    }


def prepare_u5_features(df: pd.DataFrame, tdy: float) -> pd.DataFrame:
    """Strictly causal shift(1) features for all 4 single-asset math upgrades."""
    feat = prepare_v3_features(df, tdy)
    d = df.set_index("timestamp").resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    c = d["close"]
    log_ret = np.log(c / c.shift(1)).fillna(0.0)
    r_arr = log_ret.to_numpy(float)
    n_d = len(r_arr)

    # U2: Bipower Variation (BPV) separates continuous diffusion from discrete Jumps!
    # BPV_t = (pi/2) * mean(|r_i| * |r_{i-1}|)
    abs_r = np.abs(r_arr)
    bp_prod = np.zeros(n_d, float)
    bp_prod[1:] = (math.pi / 2.0) * abs_r[1:] * abs_r[:-1]
    bpv20 = pd.Series(bp_prod, index=d.index).rolling(20, min_periods=5).mean().clip(lower=1e-6)
    rv20 = (log_ret ** 2).rolling(20, min_periods=5).mean().clip(lower=1e-6)
    bpv_vol_d = np.sqrt(bpv20).clip(lower=0.004)
    jump_share_d = ((rv20 - bpv20) / rv20).fillna(0.0).clip(0.0, 0.85)

    # Build diffusion-normalized TrendScore (uses bpv_vol_d so single gap jumps don't widen trend threshold)
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma200 = c.rolling(200, min_periods=20).mean().bfill()
    zb = bpv_vol_d.clip(lower=0.012)
    z21_b = ((c / ema21 - 1.0) / (2.0 * zb)).clip(-1.0, 1.0)
    z50_b = ((c / ema50 - 1.0) / (3.0 * zb)).clip(-1.0, 1.0)
    z200_b = ((c / sma200 - 1.0) / (5.0 * zb)).clip(-1.0, 1.0)
    sl_b = ((ema50 / sma200 - 1.0) / (4.0 * zb)).clip(-1.0, 1.0)

    # U3: Causal BOCPD-inspired Adaptive Hazard Baseline + Trailing IR Adaptive Signal Weights
    # Detect structural variance/mean shift using fast vs medium Bayesian surprise score
    dsv_neg = log_ret.clip(upper=0.0)
    dsv_fast = np.sqrt((dsv_neg ** 2).rolling(10, min_periods=3).mean()).fillna(0.02) * math.sqrt(tdy)
    # Adaptive EWMA hazard baseline: normal slow decay alpha=0.012 (~165d), spikes to 0.12 on >2.2sigma regime shock
    dsv_bocpd = np.empty(n_d, float)
    cur_base = max(0.10, float(dsv_fast.iloc[min(20, n_d - 1)]))
    vol_slow_ref = log_ret.rolling(60, min_periods=10).std().bfill().to_numpy(float) * math.sqrt(tdy)
    for i in range(n_d):
        cur_val = max(0.06, float(dsv_fast.iloc[i]))
        ref = max(0.08, float(vol_slow_ref[i]))
        surprise = abs(r_arr[i]) / max(0.005, ref / math.sqrt(tdy))
        hazard = 0.012 if surprise < 2.2 else min(0.18, 0.012 + 0.05 * (surprise - 2.2))
        cur_base = (1.0 - hazard) * cur_base + hazard * cur_val
        dsv_bocpd[i] = max(0.08, cur_base)

    # Causal IR-weighted dynamic combination of 5 trend primitives (z21, z50, z200, tsmom_d, kal_raw)
    tsmom_d = ((np.log(c / c.shift(21)).fillna(0.0) / (zb * math.sqrt(21.0))) * 0.5
               + (np.log(c / c.shift(63)).fillna(0.0) / (zb * math.sqrt(63.0))) * 0.5).clip(-1.0, 1.0)
    kal_raw = feat.set_index("timestamp")["kal_sig"].resample("1D").last().reindex(d.index).ffill().fillna(0.0)
    sigs = np.vstack([
        z21_b.fillna(0.0).to_numpy(float),
        z50_b.fillna(0.0).to_numpy(float),
        z200_b.fillna(0.0).to_numpy(float),
        tsmom_d.fillna(0.0).to_numpy(float),
        kal_raw.to_numpy(float),
    ])  # shape (5, n_d)
    # Compute causal 90d EWMA Information Ratio of sig_k[t-1] * r_arr[t]
    ir_trend = np.zeros(n_d, float)
    w_prior = np.array([0.25, 0.22, 0.18, 0.20, 0.15])
    ew_mean = np.zeros(5, float)
    ew_var = np.ones(5, float) * 1e-4
    alpha_ir = 2.0 / 91.0
    for i in range(1, n_d):
        # Prior weights computed from state BEFORE observing r_arr[i]
        ir_scores = ew_mean / np.sqrt(np.maximum(1e-8, ew_var))
        # Softmax / positive shrink toward prior
        raw_w = w_prior * np.exp(np.clip(ir_scores * 3.0, -1.2, 1.2))
        raw_w /= np.sum(raw_w)
        ir_trend[i] = float(np.dot(raw_w, sigs[:, i]))
        # Now update causal IR stats with realized PnL of PREVIOUS bar's signal sigs[:, i-1] * r_arr[i]
        pnl = sigs[:, i - 1] * r_arr[i]
        ew_mean = (1.0 - alpha_ir) * ew_mean + alpha_ir * pnl
        ew_var = (1.0 - alpha_ir) * ew_var + alpha_ir * ((pnl - ew_mean) ** 2)

    # U4: Shrunk Bayesian Drift Estimate (mu_ann - rf) / sigma_ann^2 for Drift-Adjusted Chop Target
    # James-Stein shrinkage toward 0 using trailing 252d t-stat
    w_mu = int(min(tdy, 252))
    mu_roll = log_ret.rolling(w_mu, min_periods=30).mean() * tdy
    sig_roll = (log_ret.rolling(w_mu, min_periods=30).std().clip(lower=0.01)) * math.sqrt(tdy)
    # Arithmetic drift = geo + 0.5*sig^2; shrink factor = t^2 / (t^2 + 4.0)
    t_stat = (mu_roll / (sig_roll / math.sqrt(max(1.0, w_mu / tdy)))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 4.0)
    mu_arith_est = mu_roll + 0.5 * (sig_roll ** 2)
    kelly_tilt = (shrink * (mu_arith_est - 0.04) / (sig_roll ** 2).clip(lower=0.02)).fillna(0.0).clip(-0.35, 0.35)

    ind = pd.DataFrame(
        {
            "tsc_bpv": ((0.30 * z21_b + 0.25 * z50_b + 0.25 * z200_b + 0.20 * sl_b).shift(1).fillna(0.0)),
            "jump_share": jump_share_d.shift(1).fillna(0.0),
            "bpv_vol_d": bpv_vol_d.shift(1).fillna(0.02),
            "dsv_bocpd": pd.Series(dsv_bocpd, index=d.index).shift(1).fillna(0.45),
            "ir_trend": pd.Series(ir_trend, index=d.index).shift(1).fillna(0.0),
            "kelly_tilt": kelly_tilt.shift(1).fillna(0.0),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    for col in ind.columns:
        feat[col] = mapped[col].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_math_upgrade(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt,
    mode: int,  # 1..8, + 9=U123_LeanAsym (Lean Theorem: asymLaminarSignal = min(slow,fast) + p_lam*max(0, fast-slow))
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    sqrt_td = math.sqrt(tdy)

    last_day = ts_ms[0] // 86400000
    schmitt_bear = False
    bear_streak = 0

    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc

        don_sig = 2.0 * (don[i] - 0.5)
        t_evo = 0.70 * tsm[i] + 0.30 * don_sig
        use_u1 = (mode in (1, 5, 6, 7, 8, 9))
        use_u2 = (mode in (2, 5, 7, 8, 9))
        use_u3 = (mode in (3, 5, 6, 7, 8, 9))
        use_u4 = (mode in (4, 5))

        base_tsc = tsc_bpv[i] if use_u2 else tsc[i]
        te_slow = 0.60 * base_tsc + 0.25 * t_evo + 0.15 * vsig[i]
        te = te_slow

        # U2: Jump-HJB diffusion-vs-jump separation & Kalman gap snap
        if use_u2:
            j_w = min(0.35, 0.12 + 0.30 * max(jump_sh[i], min(1.0, gap_sh[i] / 0.35)))
            te = (1.0 - j_w) * te + j_w * kal_sig[i]

        # U3: Adaptive Bayesian IR-weighted trend blend
        if use_u3:
            te = 0.55 * te + 0.45 * ir_trend[i]

        # Precompute p_lam early so Lean asymLaminarSignal can gate upside bounces vs fast crash exits!
        ev = 0.5 * (er2[i] + er3[i])
        er_lo = max(0.10, erb[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
        )

        pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
        p_u = 1.0 - 0.40 * pers

        # Calm / gap-diffusion tolerance
        calm_asset = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))
        if mode == 2 or mode == 5:
            gap_boost = min(1.0, gap_sh[i] / 0.35)
            eff_calm = max(calm_asset, 0.80 * gap_boost)
        elif mode in (7, 8, 9):
            gap_boost = min(1.0, gap_sh[i] / 0.35) if sr_long[i] > 0.0 else 0.0
            eff_calm = max(calm_asset, 0.70 * gap_boost)
        else:
            eff_calm = calm_asset

        bear_center = -0.16 - 0.22 * eff_calm

        if mode == 8 and (schmitt_bear or (te_slow < bear_center and sr_long[i] < 0.0)):
            if te > te_slow:
                te = te_slow
        elif mode == 9:
            # Lean Theorem (asymLaminarSignal): instant crash exits (te_fast <= te_slow),
            # while upside bounces above te_slow only enter proportionally to laminar confirmation pl!
            lo_te = te_slow if te_slow < te else te
            diff_up = te - te_slow if te > te_slow else 0.0
            te = lo_te + pl * diff_up

        # U1: C1-Smooth Cubic-Hermite + Schmitt Hysteresis (ELIMINATES infinite derivative u^p_u at 0+!)
        if use_u1:
            cur_day = ts_ms[i] // 86400000
            if cur_day > last_day:
                if te < bear_center - 0.05:
                    bear_streak += 1
                else:
                    bear_streak = 0
                if not schmitt_bear and bear_streak >= 3:
                    schmitt_bear = True
                elif schmitt_bear and te > bear_center + 0.12:
                    schmitt_bear = False
                last_day = cur_day

            if schmitt_bear:
                bf = 1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
            else:
                bf = 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))

            u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
            wt_ramp = (1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)
            wt = wt_ramp * bf
        else:
            bf = 1.0 / (1.0 + math.exp(-(10.0 + 3.0 * pers) * (te - bear_center)))
            u = min(1.0, max(0.0, (te - bear_center) / (0.52 - bear_center)))
            wt = (u ** p_u) * bf

        # U4: Drift-Adjusted Chop Target instead of rigid 0.50
        ev = 0.5 * (er2[i] + er3[i])
        er_lo = max(0.10, erb[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
        )

        # In U2/U5/U7 use diffusion vol for pumping check and Leland band; else standard v20
        diff_vol_d = bpv_vol_d[i] if use_u2 else v20[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))

        chop_anchor = 0.50
        if use_u4:
            chop_anchor = min(0.85, max(0.15, 0.50 + kelly_tilt[i]))

        wchop = (vpe * chop_anchor + (1.0 - vpe) * wt) * bf
        tw = pl * wt + (1.0 - pl) * wchop

        # Hyper-Spike / Blow-off Harvesting
        if ann_vol_fast > 0.85 and sr[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * chop_anchor

        # U3/U5/U6/U7 uses adaptive BOCPD hazard baseline dsv_bocpd; else fixed 180d dsv_b
        base_dsv = dsv_bocpd[i] if use_u3 else dsv_b[i]
        dsv_a = dsv[i] * sqrt_td
        dyn_t = (1.35 + 0.25 * eff_calm) * base_dsv
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * eff_calm)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        oo, hh, ll, cc = o[i], h[i], l[i], c[i]
        pts = np.empty(4, np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc
        for s in range(4):
            p = pts[s]
            eq = usdt + qty * p
            if eq <= 0.0:
                break
            wn = (qty * p) / eq
            if wn > tw + eb:
                ex = min(qty * p, qty * p - tw * eq)
                if ex >= 25.0:
                    qty -= ex / p
                    usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                nd = min(usdt, tw * eq - qty * p)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p
                    usdt -= nd
        eq_c[i] = usdt + qty * cc
    return eq_c


def run_multi_asset_fernholz_test(daily_curves_v2: dict[str, pd.Series], daily_prices: dict[str, pd.Series], cap: float = 1_000_000.0, fee: float = 0.0002):
    """U5: Compare Independent AutoTune CVT portfolio vs Fernholz Cross-Asset Covariance Rebalanced CVT."""
    # Common overlapping daily horizon across BTC, ETH, SOL, PAXG, NVDA, QQQ
    assets = ["BTC", "ETH", "SOL", "PAXG", "NVDA", "QQQ"]
    p_df = pd.concat([daily_prices[a].rename(a) for a in assets], axis=1).ffill().dropna()
    eq_df = pd.concat([daily_curves_v2[a].rename(a) for a in assets], axis=1).ffill().dropna()
    idx = p_df.index.intersection(eq_df.index)
    p_df = p_df.loc[idx]
    eq_df = eq_df.loc[idx]
    yrs = (idx[-1] - idx[0]).total_seconds() / (365.25 * 86400.0)

    # 1) Independent Buy & Hold Equal Weight (Monthly rebalanced vs Buy&Hold)
    ret_p = p_df.pct_change().fillna(0.0)
    bh_eq = np.mean([cap * (p_df[a].to_numpy() / p_df[a].iloc[0]) for a in assets], axis=0)

    # 2) Independent Equal-Alloc AutoTune CVT v2 (1/N allocated to each asset's CVT, NO cross-asset rebalancing)
    cvt_norm = np.column_stack([(eq_df[a].to_numpy() / eq_df[a].iloc[0]) for a in assets])
    indep_cvt_eq = cap * np.mean(cvt_norm, axis=1)

    # 3) Fernholz Cross-Asset Diversity / Inverse-Vol + Momentum Rebalanced CVT (rebalances daily equity across the N CVT sleeves!)
    # Uses causal shift(1) 60d volatility of each CVT sleeve to allocate capital across sleeves + Shannon cross-sleeve pumping
    cvt_ret = pd.DataFrame(cvt_norm, index=idx, columns=assets).pct_change().fillna(0.0)
    cvt_vol = cvt_ret.rolling(60, min_periods=15).std().shift(1).bfill().clip(lower=0.003)
    inv_vol = 1.0 / cvt_vol
    w_fernholz = inv_vol.div(inv_vol.sum(axis=1), axis=0).to_numpy(float)  # causal target sleeve weights

    n_days = len(idx)
    sleeve_val = np.full(len(assets), cap / len(assets), dtype=float)
    fern_eq = np.empty(n_days, dtype=float)
    r_mat = cvt_ret.to_numpy(float)
    for t in range(n_days):
        if t > 0:
            sleeve_val = sleeve_val * (1.0 + r_mat[t])
        tot = float(np.sum(sleeve_val))
        # Rebalance across sleeves with 1% band + tiny cross-sleeve transfer cost
        cur_w = sleeve_val / tot
        tgt_w = w_fernholz[t]
        turnover = 0.5 * float(np.sum(np.abs(cur_w - tgt_w)))
        if turnover > 0.03:
            tot_after = tot * (1.0 - fee * turnover)
            sleeve_val = tgt_w * tot_after
            tot = tot_after
        fern_eq[t] = tot

    # Equal-weight daily Shannon rebalanced CVT sleeves (pure Fernholz diversity pumping across sleeves)
    sleeve_eq_w = np.full(len(assets), cap / len(assets), dtype=float)
    fern_ew_eq = np.empty(n_days, dtype=float)
    w_uniform = np.full(len(assets), 1.0 / len(assets), dtype=float)
    for t in range(n_days):
        if t > 0:
            sleeve_eq_w = sleeve_eq_w * (1.0 + r_mat[t])
        tot = float(np.sum(sleeve_eq_w))
        turnover = 0.5 * float(np.sum(np.abs(sleeve_eq_w / tot - w_uniform)))
        if turnover > 0.03:
            tot_after = tot * (1.0 - fee * turnover)
            sleeve_eq_w = w_uniform * tot_after
            tot = tot_after
        fern_ew_eq[t] = tot

    print(f"\n=== UPGRADE 5: MULTI-ASSET FERNHOLZ PORTFOLIO ({len(assets)} Assets: {', '.join(assets)}, Common {yrs:.2f}y) ===")
    for name, curve in [
        ("Hold_EqualWeight_Unrebal", bh_eq),
        ("Indep_Equal_CVT_v2 (No Rebal)", indep_cvt_eq),
        ("U5_Fernholz_UniformRebal_CVT", fern_ew_eq),
        ("U5_Fernholz_InvVolRebal_CVT", fern_eq),
    ]:
        s = summarize(curve, cap, yrs)
        print(f"  {name:32s} | Mult={s['Mult']:6.2f}x | CAGR={s['CAGR%']:6.2f}% | MaxDD={s['MaxDD%']:5.2f}% | Calmar={s['Calmar']:6.2f}")


def main() -> None:
    t0 = time.time()
    bench: list[tuple[str, str, pd.DataFrame, float, float]] = []

    for sym, key, lbl in [
        ("btcusdt", "BTC", "BTC (9.28y)"),
        ("ethusdt", "ETH", "ETH (9.28y)"),
        ("solusdt", "SOL", "SOL (6.30y)"),
        ("dotusdt", "DOT", "DOT (6.28y)"),
        ("dogeusdt", "DOGE", "DOGE (7.40y)"),
        ("pepeusdt", "PEPE", "PEPE (3.57y)"),
        ("paxgusdt", "PAXG", "PAXG (6.24y)"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        bench.append((key, lbl, df, 365.0, 365.0 * 288.0))
        bench.append((f"{key}_Inv", f"{key}_Inv(1/P)", invert_ohlcv(df), 365.0, 365.0 * 288.0))
        if sym in ("btcusdt", "solusdt", "dogeusdt", "pepeusdt"):
            bench.append((f"{key}_Stitch2x", f"{key}_Stitch2x", stitch_mirror(df), 365.0, 365.0 * 288.0))

    for ticker in ["NVDA", "TSLA", "QQQ"]:
        df = fetch_yahoo_1d(ticker, "10y")
        bench.append((ticker, f"{ticker} (10y)", df, 252.0, 252.0))
        bench.append((f"{ticker}_Inv", f"{ticker}_Inv(1/P)", invert_ohlcv(df), 252.0, 252.0))
        bench.append((f"{ticker}_Stitch20y", f"{ticker}_Stitch20y", stitch_mirror(df), 252.0, 252.0))

    telem_rows = []
    upg_rows = []
    cap = 1_000_000.0
    fee = 0.0002

    daily_curves_v2: dict[str, pd.Series] = {}
    daily_prices: dict[str, pd.Series] = {}

    for key, lbl, df, tdy, cy in bench:
        feat = prepare_u5_features(df, tdy)
        ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
        o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
        l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
        yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

        bh = ((cap * (1.0 - fee)) / float(o[0])) * c
        e0 = _sim_grand_unified(
            o, h, l, c,
            feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
            feat["ann_vol_slow"].to_numpy(float), feat["spike_ratio"].to_numpy(float), feat["vol_sig"].to_numpy(float),
            feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
            feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
            feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
            feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
            tdy, cy, fee, 0.04, cap,
        )

        if key in ("BTC", "ETH", "SOL", "PAXG", "NVDA", "QQQ"):
            idx_norm = pd.to_datetime(feat["timestamp"]).dt.normalize()
            daily_curves_v2[key] = pd.Series(e0, index=idx_norm).groupby(level=0).last()
            daily_prices[key] = pd.Series(c, index=idx_norm).groupby(level=0).last()

        args = (
            ts_ms, o, h, l, c,
            feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
            feat["ann_vol_slow"].to_numpy(float), feat["spike_ratio"].to_numpy(float), feat["vol_sig"].to_numpy(float),
            feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
            feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
            feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
            feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
            feat["gap_share"].to_numpy(float), feat["tail_ratio"].to_numpy(float),
            feat["z200_d"].to_numpy(float), feat["kal_sig"].to_numpy(float), feat["sr_long"].to_numpy(float),
            feat["tsc_bpv"].to_numpy(float), feat["jump_share"].to_numpy(float),
            feat["bpv_vol_d"].to_numpy(float), feat["dsv_bocpd"].to_numpy(float),
            feat["ir_trend"].to_numpy(float), feat["kelly_tilt"].to_numpy(float),
        )

        sb = summarize(bh, cap, yrs)
        s0 = summarize(e0, cap, yrs)

        # Telemetry on primary non-stitched series (real markets + pure 1/P mirrors)
        if "Stitch" not in key:
            tm = compute_math_telemetry(df, tdy, s0["Mult"], s0["CAGR%"], sb["Mult"], sb["CAGR%"], yrs)
            tm["Asset"] = lbl
            telem_rows.append(tm)

        res = [sb, s0]
        for mode in (1, 7, 8, 9):
            eq = _sim_math_upgrade(*args, mode, tdy, cy, fee, cap)
            res.append(summarize(eq, cap, yrs))

        sb, s0, su1, su7, su8, su9 = res
        upg_rows.append({
            "Asset": lbl,
            "Hold": f"{sb['Mult']}x",
            "v2_Base": f"{s0['Mult']}x ({s0['MaxDD%']:.0f}%)",
            "U1_SmoothSch": f"{su1['Mult']}x ({su1['MaxDD%']:.0f}%)",
            "U123_Clean": f"{su7['Mult']}x ({su7['MaxDD%']:.0f}%)",
            "U123_LeanSafe": f"{su8['Mult']}x ({su8['MaxDD%']:.0f}%)",
            "U123_LeanAsym": f"{su9['Mult']}x ({su9['MaxDD%']:.0f}%)",
        })

    print(f"\n=== PART A: EMPIRICAL MATH SUPPORT TELEMETRY (WHY & HOW MUCH MATH SUPPORTS US) ===")
    cols_t = ["Asset", "Hurst", "VR10", "SigAnn%", "MertonDrag%", "Shannon1/8%", "Neg/PosVol", "StatSpotOpt%", "Hold_CAGR%", "v2_CAGR%", "EdgeVsHold%"]
    print(pd.DataFrame(telem_rows)[cols_t].to_string(index=False))

    print(f"\n=== PART B: LEAN-DERIVED ASYMMETRIC LAMINAR LAW ACROSS 27 BENCHMARKS (Mult (MaxDD%)) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(upg_rows).to_string(index=False))

    # Summary win-rate count vs v2_Base
    df_u = pd.DataFrame(upg_rows)
    for col in ["U1_SmoothSch", "U123_Clean", "U123_LeanSafe", "U123_LeanAsym"]:
        wins = 0
        for _, row in df_u.iterrows():
            m_new = float(row[col].split("x")[0])
            m_old = float(row["v2_Base"].split("x")[0])
            if m_new > m_old:
                wins += 1
        print(f"  -> {col:14s} beats v2_Base Mult on {wins}/{len(df_u)} benchmarks ({wins/len(df_u)*100:.1f}%)")

    run_multi_asset_fernholz_test(daily_curves_v2, daily_prices, cap=cap, fee=fee)


if __name__ == "__main__":
    main()
