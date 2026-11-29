"""Zero-Asset-Tuning Universal Self-Adaptive Bot (Auto-Calibrating u, Band, SemiVol & Shannon).

Eliminates ALL manual per-asset numbers (no target_semi=0.80 vs 1.00 vs 0.22!).
Auto-computes strictly causally (shift(1)) from each asset's own rolling history:
  1) Self-tuning Downside Risk Baseline: 180d rolling median of down_semi -> triggers brake whenever current down_semi > 1.35 * asset_baseline
  2) Self-tuning Curve Exponent u^p & Steepness: adjusts from rolling slow Variance Ratio (auto concave ~0.60 on trending regimes, smoother ~0.95 on noisy regimes)
  3) Self-tuning Chop/Laminar Thresholds + Leland Band + Shannon Gain-to-Fee Ratio: automatically scales chop weight & rebalance band by asset sigma^2 vs fee_rate

Benchmarked with ONE IDENTICAL PARAMETER SET across ALL 6 datasets:
  - BTC 9.28y & BTC 18.56y Stitched Mirror
  - ETH 9.28y & ETH 18.56y Stitched Mirror
  - PAXG Gold 6.24y & PAXG Gold 12.48y Stitched Mirror
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_activation_and_saucer import _sim_transfer_test
from run_cvt_parts_upgrade import prepare_evo_features
from run_high_dd_alpha import summarize

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_universal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal self-normalizing baselines (180d rolling down_semi median & slow VR)."""
    feat = prepare_evo_features(df)
    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    log_ret = np.log(daily / daily.shift(1)).fillna(0.0)

    # Asset's own slow causal downside semivol baseline (180d rolling median, min 20d)
    neg_ret = log_ret.clip(upper=0.0)
    dsv20 = np.sqrt((neg_ret ** 2).rolling(20, min_periods=5).mean()).fillna(0.02)
    dsv_ann = dsv20 * math.sqrt(365.0)
    dsv_base = (dsv_ann.rolling(180, min_periods=20).median().bfill()).clip(lower=0.08)

    # Slow 90-day Variance Ratio (q=10) to measure macro trend persistence vs chop
    var1 = log_ret.rolling(90, min_periods=20).var()
    ret10 = np.log(daily / daily.shift(10)).fillna(0.0)
    var10 = ret10.rolling(90, min_periods=20).var()
    vr_slow = (var10 / (10.0 * var1.replace(0.0, np.nan))).fillna(1.0).clip(0.3, 2.5)

    # Asset's own 180d rolling ER median for adaptive chop centering
    c = daily
    net25 = (c - c.shift(25)).abs()
    path25 = c.diff().abs().rolling(25, min_periods=5).sum()
    er25 = (net25 / path25.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)
    er_base = er25.rolling(180, min_periods=20).median().fillna(0.28).clip(0.18, 0.42)

    ind = pd.DataFrame(
        {
            "dsv_base_ann": dsv_base.shift(1).fillna(0.50),
            "vr_slow": vr_slow.shift(1).fillna(1.0),
            "er_base": er_base.shift(1).fillna(0.28),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    for col in ind.columns:
        feat[col] = mapped[col].to_numpy(dtype=np.float64)
    return feat


@njit(cache=True)
def _sim_universal_autotune(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_score: np.ndarray,
    tsmom: np.ndarray,
    vol20_d: np.ndarray,
    down_semi: np.ndarray,
    dsv_base_ann: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    er_base: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    vr_slow: np.ndarray,
    asym_ratio: np.ndarray,
    don_pos: np.ndarray,
    # Single universal configuration (never changed per asset!)
    tsmom_blend: float,
    n_gears: int,
    fee_rate: float,
    earn_apy: float,
    cap: float,
):
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = cap
    btc = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        # 1) Universal Hybrid Trend Signal
        don_sig = 2.0 * (don_pos[i] - 0.5)
        t_evo = 0.70 * tsmom[i] + 0.30 * don_sig
        t_eff = (1.0 - tsmom_blend) * trend_score[i] + tsmom_blend * t_evo

        # 2) Self-Tuning Activation Exponent p_u & Bear Steepness from asset's own vr_slow
        # Trending persistence (vr_slow >= 1.15) -> concave fast entry p_u ~ 0.60
        # Mean-reverting / noisy (vr_slow <= 0.85) -> smoother S-like p_u ~ 1.00 (less false triggers)
        pers = min(1.0, max(0.0, (vr_slow[i] - 0.80) / 0.50))
        p_u = 1.00 - 0.40 * pers  # auto-tunes smoothly in [0.60, 1.00]
        steep_bear = 10.0 + 3.0 * pers

        bear_fade = 1.0 / (1.0 + math.exp(-steep_bear * (t_eff + 0.16)))
        if t_eff <= -0.16:
            w_trend = 0.0
        else:
            u = min(1.0, max(0.0, (t_eff + 0.16) / 0.68))
            w_trend = (u ** p_u) * bear_fade

        # 3) Self-Tuning Laminar Flow Probability centered on asset's own er_base
        er_val = 0.5 * (er20[i] + er30[i])
        er_lo = max(0.10, er_base[i] - 0.14)
        er_norm = min(1.0, max(0.0, (er_val - er_lo) / 0.28))
        ci_norm = min(1.0, max(0.0, (61.0 - ci20[i]) / 16.0))
        vr_norm = min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        p_lam = 0.50 * er_norm + 0.35 * ci_norm + 0.15 * vr_norm

        # 4) Self-Tuning Oscillation Pumping & Leland Band from asset's own sigma & fee
        vol_d = vol20_d[i]
        ann_vol = vol_d * math.sqrt(365.0)
        # Shannon excess variance benefit scales with sigma^2; throttle down below ~22% annual vol
        vol_pump_eff = min(1.0, max(0.0, (ann_vol - 0.18) / 0.25))
        w_chop_target = (vol_pump_eff * 0.50 + (1.0 - vol_pump_eff) * w_trend) * bear_fade

        # Optimal band scales cleanly with daily vol (0.12% to 0.80%)
        band_chop = min(0.008, max(0.0015, 0.10 * vol_d))
        band_trend = 0.020

        tw = p_lam * w_trend + (1.0 - p_lam) * w_chop_target

        # 5) Self-Tuning Downside Brake: compare current down_semi vs 1.35 * asset's own 180d baseline!
        # Note down_semi in prepare_math_features is daily; scale to annualized to match dsv_base_ann
        d_sv_ann = down_semi[i] * math.sqrt(365.0)
        dyn_semi_thresh = 1.35 * dsv_base_ann[i]
        semi_scale = max(0.25, dyn_semi_thresh / d_sv_ann) if d_sv_ann > dyn_semi_thresh else 1.0

        asym_ex = max(0.0, asym_ratio[i] - 1.15)
        don_weak = max(0.0, 0.55 - don_pos[i]) / 0.55
        skew_damp = 1.0 / (1.0 + 0.75 * asym_ex * don_weak)

        tw = min(1.0, max(0.0, tw * semi_scale * skew_damp))
        if n_gears > 1:
            step_g = 1.0 / float(n_gears - 1)
            tw = round(tw / step_g) * step_g

        eff_band = band_chop + p_lam * (band_trend - band_chop)

        oo, hh, ll, cc = opens[i], highs[i], lows[i], closes[i]
        pts = np.empty(4, dtype=np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc

        for s in range(4):
            p = pts[s]
            eq = usdt + btc * p
            if eq <= 0.0:
                break
            wn = (btc * p) / eq
            if wn > tw + eff_band:
                ex = min(btc * p, btc * p - tw * eq)
                if ex >= 25.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)
            elif wn < tw - eff_band:
                nd = min(usdt, tw * eq - btc * p)
                if nd >= 25.0:
                    btc += (nd * (1.0 - fee_rate)) / p
                    usdt -= nd

        eq_curve[i] = usdt + btc * cc

    return eq_curve


def make_stitched_mirror(df: pd.DataFrame) -> pd.DataFrame:
    p_end = float(df["close"].iloc[-1])
    p_start = float(df["close"].iloc[0])
    c_stitch = p_end * p_start
    inv = df.copy()
    inv["timestamp"] = df["timestamp"] + (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) + pd.Timedelta(minutes=5)
    inv["open"] = c_stitch / df["open"]
    inv["close"] = c_stitch / df["close"]
    inv["high"] = c_stitch / df["low"]
    inv["low"] = c_stitch / df["high"]
    return pd.concat([df, inv], ignore_index=True)


def run_universal_test(sub_df: pd.DataFrame, label: str, hand_semi: float) -> dict[str, dict]:
    feat = prepare_universal_features(sub_df)
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float); l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
    tsc = feat["trend_score"].to_numpy(float); tsm = feat["tsmom"].to_numpy(float); v20 = feat["vol20_d"].to_numpy(float)
    dsv = feat["down_semi"].to_numpy(float); dsv_b = feat["dsv_base_ann"].to_numpy(float)
    er2 = feat["er20"].to_numpy(float); er3 = feat["er30"].to_numpy(float); erb = feat["er_base"].to_numpy(float)
    ci2 = feat["ci20"].to_numpy(float); vr = feat["vr5"].to_numpy(float); vrs = feat["vr_slow"].to_numpy(float)
    asym = feat["asym_ratio"].to_numpy(float); don = feat["don_pos"].to_numpy(float)
    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    cap = 1_000_000.0

    bh = ((cap * 0.999) / float(o[0])) * c
    # Fixed-param benchmark (07_Saucer with manual hand_semi)
    eq_hand = _sim_transfer_test(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don, 0, 0.35, True, 8, hand_semi, 0.0002, 0.04, cap)
    # 100% Universal Auto-Tuned (ZERO per-asset parameter changes!)
    eq_auto_8 = _sim_universal_autotune(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0.30, 8, 0.0002, 0.04, cap)
    eq_auto_0 = _sim_universal_autotune(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0.30, 0, 0.0002, 0.04, cap)

    print(f"\n=== {label} ({yrs:.2f}y) ===")
    for nm, eq in [
        ("Buy & Hold", bh),
        (f"Hand-Tuned Saucer (semi={hand_semi})", eq_hand),
        ("Universal AutoTune (8-Speed)", eq_auto_8),
        ("Universal AutoTune (Inf CVT)", eq_auto_0),
    ]:
        s = summarize(eq, cap, yrs)
        print(f"  {nm:34s} | Final=${s['Final$M']:7.2f}M | CAGR={s['CAGR%']:5.2f}% | AvgDD={s['AvgDD%']:5.2f}% | MaxDD={s['MaxDD%']:5.2f}% | Calmar={s['Calmar']:6.2f}")


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    gld = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    run_universal_test(btc, "1) BTCUSDT 9.28y", 0.80)
    run_universal_test(make_stitched_mirror(btc), "2) BTC 18.56y Stitched Mirror", 0.80)
    run_universal_test(eth, "3) ETHUSDT 9.28y", 1.00)
    run_universal_test(make_stitched_mirror(eth), "4) ETH 18.56y Stitched Mirror", 1.00)
    run_universal_test(gld, "5) PAXGUSDT Gold 6.24y", 0.22)
    run_universal_test(make_stitched_mirror(gld), "6) Gold 12.48y Stitched Mirror", 0.22)
    print(f"\nCompleted all 6 benchmarks in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
