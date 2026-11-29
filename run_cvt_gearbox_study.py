"""CVT (Continuously Variable Transmission) Gearbox vs Discrete Multi-Speed vs 3-Speed V4.

Answers two core scientific questions:
  1) Can we trust TrendScore & the gearbox without lookahead, or did 3-speed V4 rely on fragile magic cutoffs (-0.20, ER=0.25, CI=56)?
  2) Does replacing discrete steps with a 6/8-speed or True Smooth CVT (infinite gears, C1-smooth transitions)
     reduce switching shock, improve Calmar/MaxDD, and hold across BTC, ETH, Gold, and 18.56y Mirror?
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_high_dd_alpha import summarize
from run_spot_breakthrough_v4 import _sim_spot_v4, prepare_v4_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_cvt_engine(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_score: np.ndarray,
    down_semi: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    asym_ratio: np.ndarray,
    don_pos: np.ndarray,
    p_bull: np.ndarray,
    p_bear: np.ndarray,
    # CVT / Multi-speed config
    n_gears: int,            # 0 = Continuous infinite-gear CVT; 6 or 8 = quantized N-speed gearbox
    w_max: float,            # 1.00 Spot or 1.35 Smart CVT Margin
    w_shannon: float,        # 0.50 continuous Shannon chop attractor
    bayes_blend: float,      # 0.0 or 0.20-0.30 smooth Bayes blend
    steepness: float,        # logistic sigmoid steepness for Bear->Bull CVT (e.g. 5.5)
    target_semi: float,
    band_trend: float,
    band_chop: float,
    hr: float,
    earn_apy: float,
    fee_rate: float,
    maint_ml: float,
    cap: float,
):
    """Smooth Continuous CVT (or quantized N-gear) Stochastic Control Engine."""
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = cap
    btc = 0.0
    liq = False
    last_hour = ts_ms[0] // 3600000
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if liq:
            eq_curve[i] = max(0.0, usdt)
            continue

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0 and hr > 0.0:
                hrs = cur_hour - last_hour
                usdt -= (-usdt) * ((1.0 + hr) ** hrs - 1.0)
            last_hour = cur_hour

        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        # 1) Smooth blended trend signal in [-1, 1]
        t_raw = trend_score[i]
        if bayes_blend > 0.0:
            t_eff = (1.0 - bayes_blend) * t_raw + bayes_blend * (p_bull[i] - p_bear[i])
        else:
            t_eff = t_raw

        # 2) Smooth Sigmoid Trend Weight w_trend in [0, w_max] (NO -0.20 cliff!)
        # Centered around t_eff = 0.08 so neutral/mild positive aligns naturally, decays smoothly to 0 in Bear
        sig_bull = 1.0 / (1.0 + math.exp(-steepness * (t_eff - 0.05)))
        # Extra smooth Bear cutoff smoothly fading to 0 between t_eff in [-0.05, -0.35]
        bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))

        # Above 1.00x (if w_max > 1.0), ramp smoothly only when t_eff > 0.40
        if w_max <= 1.0:
            w_trend = w_max * sig_bull * bear_fade
        else:
            base_spot = 1.00 * sig_bull * bear_fade
            turbo_sig = 1.0 / (1.0 + math.exp(-8.0 * (t_eff - 0.48)))
            w_trend = base_spot + (w_max - 1.00) * turbo_sig

        # 3) Continuous Laminar Flow Probability p_lam in [0, 1] (NO ER=0.25 or CI=56 cliff!)
        er_val = 0.5 * (er20[i] + er30[i])
        er_norm = (er_val - 0.14) / 0.30
        if er_norm < 0.0:
            er_norm = 0.0
        elif er_norm > 1.0:
            er_norm = 1.0

        ci_norm = (61.0 - ci20[i]) / 16.0
        if ci_norm < 0.0:
            ci_norm = 0.0
        elif ci_norm > 1.0:
            ci_norm = 1.0

        vr_norm = (vr5[i] - 0.70) / 0.60
        if vr_norm < 0.0:
            vr_norm = 0.0
        elif vr_norm > 1.0:
            vr_norm = 1.0

        p_laminar = 0.50 * er_norm + 0.35 * ci_norm + 0.15 * vr_norm

        # 4) Smooth CVT blending between Trend Regime & Non-Bear Shannon 0.50 Attractor
        # When Choppy (p_laminar -> 0) AND NOT Bear (bear_fade -> 1), pull weight smoothly toward w_shannon=0.50
        w_chop_target = w_shannon * bear_fade
        tw = p_laminar * w_trend + (1.0 - p_laminar) * w_chop_target

        # 5) Smooth Downside Risk & Skew Throttle (NO Asym=1.45 binary cliff!)
        d_sv = down_semi[i]
        semi_scale = 1.0
        if target_semi > 0.0 and d_sv > target_semi:
            # smooth ratio with floor 0.22
            semi_scale = max(0.22, target_semi / d_sv)

        # Smooth skew penalty as asym_ratio rises smoothly above 1.15 while price below Donchian midpoint
        asym_ex = max(0.0, asym_ratio[i] - 1.15)
        don_weak = max(0.0, 0.55 - don_pos[i]) / 0.55
        skew_damp = 1.0 / (1.0 + 0.75 * asym_ex * don_weak)

        tw *= semi_scale * skew_damp
        if tw < 0.0:
            tw = 0.0
        elif tw > w_max:
            tw = w_max

        # 6) Optional Quantized Gearbox (6, 8, etc. discrete steps) vs Infinite CVT (n_gears == 0)
        if n_gears > 1:
            step_g = w_max / float(n_gears - 1)
            tw = round(tw / step_g) * step_g

        # 7) Smooth CVT Band (tightens continuously toward 0.3% in chop, widens toward 2.0% in trend)
        eff_band = band_chop + p_laminar * (band_trend - band_chop)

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
                liq = True
                usdt, btc = 0.0, 0.0
                break
            wn = (btc * p) / eq
            if wn > tw + eff_band:
                ex = min(btc * p, btc * p - tw * eq)
                if ex >= 25.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)
            elif wn < tw - eff_band:
                nd = tw * eq - btc * p
                if nd >= 25.0:
                    btc += (nd * (1.0 - fee_rate)) / p
                    usdt -= nd
            if usdt < 0.0 and (btc * p) / (-usdt) < maint_ml:
                usdt += btc * p * (1.0 - fee_rate)
                btc = 0.0
                liq = True
                break

        eq_curve[i] = max(0.0, usdt + btc * cc)

    return eq_curve


def run_benchmark(sub_df: pd.DataFrame, label: str, target_semi: float) -> None:
    feat = prepare_v4_features(sub_df)
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat["close"].to_numpy(np.float64))
    tsc = np.ascontiguousarray(feat["trend_score"].to_numpy(np.float64))
    dsv = np.ascontiguousarray(feat["down_semi"].to_numpy(np.float64))
    er2 = np.ascontiguousarray(feat["er20"].to_numpy(np.float64))
    er3 = np.ascontiguousarray(feat["er30"].to_numpy(np.float64))
    ci2 = np.ascontiguousarray(feat["ci20"].to_numpy(np.float64))
    vr = np.ascontiguousarray(feat["vr5"].to_numpy(np.float64))
    asym = np.ascontiguousarray(feat["asym_ratio"].to_numpy(np.float64))
    don = np.ascontiguousarray(feat["don_pos"].to_numpy(np.float64))
    pb = np.ascontiguousarray(feat["p_bull"].to_numpy(np.float64))
    pc = np.ascontiguousarray(feat["p_chop"].to_numpy(np.float64))
    pbr = np.ascontiguousarray(feat["p_bear"].to_numpy(np.float64))
    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    hr = 0.10 / (365.0 * 24.0)
    cap = 1_000_000.0

    rows = []
    # Baseline 3-Speed V4 Spot (discrete cliffs)
    eq_v4 = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.0, True, 0.0, 0.0002, 0.04, cap,
    )
    rows.append({"Strategy": "01_V4_3Speed_Discrete(0x)", **summarize(eq_v4, cap, yrs)})

    eq_v4_bay = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.35, True, 0.0, 0.0002, 0.04, cap,
    )
    rows.append({"Strategy": "02_V4_3Speed_Bayes35(0x)", **summarize(eq_v4_bay, cap, yrs)})

    gear_configs = [
        ("03_Gearbox_5Speed_Spot(0x)",    5, 1.00, 0.50, 0.00, 5.5),
        ("04_Gearbox_6Speed_Spot(0x)",    6, 1.00, 0.50, 0.00, 5.5),
        ("05_Gearbox_8Speed_Spot(0x)",    8, 1.00, 0.50, 0.00, 5.5),
        ("06_CVT_PureSmooth_Spot(0x)",    0, 1.00, 0.50, 0.00, 5.5),
        ("07_CVT_SharperSigmoid_Spot(0x)",0, 1.00, 0.50, 0.00, 8.0),
        ("08_CVT_Bayes25_Smooth_Spot(0x)",0, 1.00, 0.50, 0.25, 5.5),
        ("09_CVT_SmartTurbo_1.35x",       0, 1.35, 0.50, 0.00, 6.5),
        ("10_CVT_Bayes20_Turbo_1.35x",    0, 1.35, 0.50, 0.20, 6.5),
    ]
    for name, ng, wm, ws, bb, stp in gear_configs:
        eq = _sim_cvt_engine(
            ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pbr,
            ng, wm, ws, bb, stp, target_semi, 0.020, 0.003, hr, 0.04, 0.0002, 1.10, cap,
        )
        rows.append({"Strategy": name, **summarize(eq, cap, yrs)})

    res = pd.DataFrame(rows)
    print(f"\n=== {label} ({yrs:.2f}y) ===")
    print(res.to_string(index=False))


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    gld = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    # Build 18.56y stitched mirror on BTC
    p_end = float(btc["close"].iloc[-1])
    p_start = float(btc["close"].iloc[0])
    c_stitch = p_end * p_start
    inv = btc.copy()
    inv["timestamp"] = btc["timestamp"] + (btc["timestamp"].iloc[-1] - btc["timestamp"].iloc[0]) + pd.Timedelta(minutes=5)
    inv["open"] = c_stitch / btc["open"]
    inv["close"] = c_stitch / btc["close"]
    inv["high"] = c_stitch / btc["low"]
    inv["low"] = c_stitch / btc["high"]
    stitched = pd.concat([btc, inv], ignore_index=True)

    run_benchmark(btc, "BTCUSDT 9.28y", 0.80)
    run_benchmark(eth, "ETHUSDT 9.28y (OOS)", 1.00)
    run_benchmark(gld, "PAXGUSDT Gold 6.24y (OOS)", 0.22)
    run_benchmark(stitched, "BTC 18.56y Stitched Mirror (Up 13.9x -> Back to Start)", 0.80)
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
