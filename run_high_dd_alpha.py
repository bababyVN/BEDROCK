"""High-DD & Convexity Algorithmic Study on 9.28-Yr BTCUSDT ($1M initial capital).

Tests pure algorithmic upgrades beyond static V2_ERLock leverage:
  1) Long-only V2_ERLock baseline at 1.50x (previous Kelly peak: 53.78%/yr) & 2.50x (blowup)
  2) Long + Short V2_ERLock (shorts clean downtrends when trend_score <= -0.35 & ER >= 0.25)
  3) Fast-Breaker Convex Pyramiding (turbo 2.0x-3.0x ONLY in high-ER low-vol breakouts, instant cut on crash)
  4) Isolated Multi-Tranche (N independent sub-wallets running aggressive leverage, accepting 100% sub-wallet DD)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_math_v2_breakthrough import _sim_math_v2_engine, prepare_v2_features

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_long_short_turbo(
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
    w_long: float,
    w_short: float,
    w_side: float,
    w_turbo: float,
    turbo_er_min: float,
    shock_cut_dd: float,
    target_semi: float,
    er_thresh: float,
    ci_thresh: float,
    trend_band: float,
    side_band: float,
    hourly_margin_rate: float,
    earn_apy: float,
    fee_rate: float,
    maint_ml: float,
    initial_capital: float,
):
    """Causal Long/Short + Turbo ER-Breakout + Fast Price Shock Cut engine."""
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = initial_capital
    btc = 0.0
    liquidated = False
    last_hour = ts_ms[0] // 3600000
    earn_per_candle = earn_apy / (365.0 * 288.0)

    # Strictly causal trailing high proxy updated ONLY from COMPLETED prior close (i-1)
    price_peak = opens[0]
    peak_decay = 0.9995  # half-life ~1386 candles (~4.8 days)

    for i in range(n):
        if liquidated:
            eq_curve[i] = max(0.0, usdt)
            continue

        prev_c = opens[0] if i == 0 else closes[i - 1]
        if prev_c > price_peak:
            price_peak = prev_c
        else:
            price_peak = price_peak * peak_decay + prev_c * (1.0 - peak_decay)

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            hrs = cur_hour - last_hour
            # Borrow cost on negative USDT (long margin) OR short BTC notional
            short_notional = (-btc * prev_c) if btc < 0.0 else 0.0
            borrow_base = (-usdt if usdt < 0.0 else 0.0) + short_notional
            if borrow_base > 0.0 and hourly_margin_rate > 0.0:
                usdt -= borrow_base * ((1.0 + hourly_margin_rate) ** hrs - 1.0)
            last_hour = cur_hour

        if earn_per_candle > 0.0 and usdt > 0.0 and btc >= 0.0:
            usdt += usdt * earn_per_candle

        cc = closes[i]

        t_sc = trend_score[i]
        d_sv = down_semi[i]
        er_val = 0.5 * (er20[i] + er30[i])
        ci_val = ci20[i]
        vr_val = vr5[i]

        semi_scale = 1.0
        if target_semi > 0.0 and d_sv > target_semi:
            semi_scale = target_semi / d_sv
            if semi_scale < 0.20:
                semi_scale = 0.20

        is_bear = t_sc <= -0.20
        is_sideway = (not is_bear) and (
            (er_val < er_thresh) or (ci_val > ci_thresh) or (vr_val < 0.85 and abs(t_sc) < 0.35)
        )

        # Target weight calculation
        if is_bear:
            if w_short > 0.0 and t_sc <= -0.35 and er_val >= 0.22:
                # Scale short strength from 0 at -0.35 to -w_short at -0.85
                s_frac = min(1.0, (-0.35 - t_sc) / 0.50)
                tw_eff = -w_short * s_frac * semi_scale
            else:
                tw_eff = 0.0
            eff_band = trend_band
        elif is_sideway:
            tw_eff = w_side * semi_scale
            eff_band = side_band
        else:
            if t_sc < 0.0:
                tw_eff = w_side * ((t_sc + 0.25) / 0.25)
            elif t_sc < 0.60:
                tw_eff = w_side + (w_long - w_side) * (t_sc / 0.60)
            else:
                tw_eff = w_long
            tw_eff *= semi_scale

            # Convex Turbo Boost: only push above w_long when ER & trend are both super clean
            if w_turbo > w_long and t_sc >= 0.65 and er_val >= turbo_er_min and d_sv <= target_semi:
                turbo_frac = min(1.0, (er_val - turbo_er_min) / 0.20)
                tw_eff = w_long + (w_turbo - w_long) * turbo_frac

            eff_band = trend_band

        # Strictly causal Price-Shock Circuit Breaker using ONLY prev_c
        if shock_cut_dd > 0.0 and tw_eff > 0.60 and price_peak > 0.0:
            drop = (price_peak - prev_c) / price_peak
            if drop > shock_cut_dd:
                tw_eff = min(tw_eff, 0.50)

        oo, hh, ll = opens[i], highs[i], lows[i]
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
                liquidated = True
                usdt = 0.0
                btc = 0.0
                break

            wn = (btc * p) / eq
            if abs(wn - tw_eff) > eff_band:
                diff_usd = tw_eff * eq - btc * p
                if abs(diff_usd) >= 25.0:
                    if diff_usd > 0.0:
                        btc += (diff_usd * (1.0 - fee_rate)) / p
                        usdt -= diff_usd
                    else:
                        sell_usd = -diff_usd
                        btc -= sell_usd / p
                        usdt += sell_usd * (1.0 - fee_rate)

            # Maintenance margin check for BOTH long margin (usdt < 0) and short (btc < 0)
            eq_post = usdt + btc * p
            gross_exposure = abs(btc) * p
            if gross_exposure > eq_post and eq_post <= gross_exposure * (maint_ml - 1.0) / maint_ml:
                # Liquidated
                usdt = 0.0
                btc = 0.0
                liquidated = True
                break

        eq_curve[i] = max(0.0, usdt + btc * cc)

    return eq_curve


def summarize(eq: np.ndarray, cap: float, yrs: float) -> dict[str, float | str]:
    fin = float(eq[-1])
    peak = np.maximum.accumulate(eq)
    dd_arr = (peak - eq) / np.where(peak > 0.0, peak, 1.0) * 100.0
    max_dd = float(np.max(dd_arr))
    avg_dd = float(np.mean(dd_arr))
    cagr = ((fin / cap) ** (1.0 / yrs) - 1.0) * 100.0 if fin > 0.0 else -100.0
    cal = ((fin / cap - 1.0) * 100.0 / max_dd) if max_dd > 0.0 else 0.0
    y100 = np.log(100.0) / np.log(1.0 + cagr / 100.0) if cagr > 0.0 and fin > 1.0 else float("inf")
    y1b = np.log(1000.0) / np.log(1.0 + cagr / 100.0) if cagr > 0.0 and fin > 1.0 else float("inf")
    return {
        "Final$M": round(fin / 1e6, 2),
        "Mult": round(fin / cap, 2),
        "CAGR%": round(cagr, 2),
        "AvgDD%": round(avg_dd, 2),
        "MaxDD%": round(max_dd, 2),
        "Calmar": round(cal, 2),
        "Yr_100M": round(y100, 1) if np.isfinite(y100) else "inf",
        "Yr_1B": round(y1b, 1) if np.isfinite(y1b) else "inf",
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat = prepare_v2_features(df)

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

    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    hr_rate = 0.10 / (365.0 * 24.0)
    cap = 1_000_000.0

    rows = []

    # 1) Baselines from V2_ERLock
    for label, wm, ws in [
        ("01_V2_Spot_1.00x", 1.00, 0.40),
        ("02_V2_KellyPeak_1.50x", 1.50, 0.60),
        ("03_V2_OverKelly_2.50x", 2.50, 0.75),
    ]:
        eq = _sim_math_v2_engine(
            ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
            0, wm, ws, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008,
            hr_rate, 0.04, 0.001, 1.10, cap,
        )
        rows.append({"Strategy": label, **summarize(eq, cap, yrs)})

    # 2) Long + Short V2_ERLock variants
    for label, wl, ws, wsh in [
        ("04_LongShort_1.00_0.50", 1.00, 0.40, 0.50),
        ("05_LongShort_1.25_0.50", 1.25, 0.50, 0.50),
        ("06_LongShort_1.50_0.50", 1.50, 0.60, 0.50),
        ("07_LongShort_1.50_0.75", 1.50, 0.60, 0.75),
        ("08_LongShort_1.50_1.00", 1.50, 0.60, 1.00),
    ]:
        eq = _sim_long_short_turbo(
            ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
            wl, wsh, ws, wl, 0.45, 0.0, 0.80, 0.25, 56.0, 0.015, 0.008,
            hr_rate, 0.04, 0.001, 1.10, cap,
        )
        rows.append({"Strategy": label, **summarize(eq, cap, yrs)})

    # 3) Convex ER-Turbo + Fast Shock Circuit Breaker (bursts to 2.0x-3.0x only in clean trend)
    for label, wl, wt, wsh, er_m, cut_dd in [
        ("09_Turbo_1.25->2.25_Cut12%", 1.25, 2.25, 0.00, 0.35, 0.12),
        ("10_Turbo_1.25->2.50_Cut10%", 1.25, 2.50, 0.00, 0.35, 0.10),
        ("11_Turbo_1.25->3.00_Cut10%", 1.25, 3.00, 0.00, 0.38, 0.10),
        ("12_TurboLS_1.25->2.50_S0.5_Cut10%", 1.25, 2.50, 0.50, 0.35, 0.10),
        ("13_TurboLS_1.50->2.50_S0.5_Cut12%", 1.50, 2.50, 0.50, 0.35, 0.12),
    ]:
        eq = _sim_long_short_turbo(
            ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
            wl, wsh, 0.50, wt, er_m, cut_dd, 0.80, 0.25, 56.0, 0.015, 0.008,
            hr_rate, 0.04, 0.001, 1.10, cap,
        )
        rows.append({"Strategy": label, **summarize(eq, cap, yrs)})

    # 4) Sub-Wallet Barbell Simulation: 50% Safe Core (1.25x) + 50% Isolated 3.0x Convex Wallets
    # Split 50% into 5 independent 100k buckets running 3.0x Turbo (re-seeded annually from Core? No, pure isolated)
    eq_core = _sim_long_short_turbo(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
        1.25, 0.50, 0.50, 1.25, 0.45, 0.12, 0.80, 0.25, 56.0, 0.015, 0.008,
        hr_rate, 0.04, 0.001, 1.10, cap * 0.60,
    )
    eq_iso = _sim_long_short_turbo(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
        1.50, 0.50, 0.60, 3.00, 0.35, 0.12, 0.80, 0.25, 56.0, 0.015, 0.008,
        hr_rate, 0.04, 0.001, 1.10, cap * 0.40,
    )
    rows.append({"Strategy": "14_Barbell_60%LS1.25 + 40%IsoTurbo3.0", **summarize(eq_core + eq_iso, cap, yrs)})

    res = pd.DataFrame(rows).sort_values("Final$M", ascending=False)
    print(f"\n=== PURE ALGORITHMIC HIGH-CAGR & HIGH-DD STUDY (BTC 9.28 YRS, $1M START) [{time.time()-t0:.2f}s] ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
