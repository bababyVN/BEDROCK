"""Complete Buy<->Sell Parity / Chart-Inversion Symmetry Audit (P vs C0^2 / P).

Runs ALL major methods from our research journey under BOTH:
  - NORMAL (original asset price history)
  - INVERTED 1/P (exact mirror: every up move becomes down, every Buy becomes Sell)

across:
  1) BTCUSDT (9.28y: 13.92x Bull vs 0.07x Crash)
  2) ETHUSDT (9.28y: 5.47x Bull vs 0.18x Crash)
  3) PAXGUSDT Gold (6.24y: 1.85x Up vs 0.54x Down)
  4) BTC Zero-Trend 3y (2021-02 -> 2024-02)

Computes Geometric Mean (sqrt(Normal * Inv)), Worst-Side (min), and Symmetry Survival!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_high_dd_alpha import summarize
from run_iteration5_synthesis import _sim_fastvol_curve, _sim_pure_grid_curve
from run_math_v2_breakthrough import _sim_math_v2_engine
from run_spot_breakthrough_v4 import _sim_spot_v4, prepare_v4_features

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_bull_mode(
    ts_ms, opens, highs, lows, closes,
    trend_score, down_semi,
    w_bull, w_bull_floor, target_semi,
    band, hr, earn_apy, fee_rate, maint_ml, cap
):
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

        t_sc = trend_score[i]
        d_sv = down_semi[i]

        if t_sc <= -0.25:
            tw = 0.0
        elif t_sc < 0.0:
            tw = w_bull_floor * ((t_sc + 0.25) / 0.25)
        elif t_sc < 0.40:
            tw = w_bull_floor + (w_bull - w_bull_floor) * (t_sc / 0.40)
        else:
            tw = w_bull

        if target_semi > 0.0 and d_sv > target_semi:
            sc = max(0.35, target_semi / d_sv)
            if t_sc > 0.0 and w_bull_floor >= 0.85:
                tw = max(min(tw, w_bull_floor), tw * sc)
            else:
                tw *= sc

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
                liq = True; usdt, btc = 0.0, 0.0; break
            wn = (btc * p) / eq
            if wn > tw + band:
                ex = min(btc * p, btc * p - tw * eq)
                if ex >= 25.0:
                    btc -= ex / p; usdt += ex * (1.0 - fee_rate)
            elif wn < tw - band:
                nd = tw * eq - btc * p
                if nd >= 25.0:
                    btc += (nd * (1.0 - fee_rate)) / p; usdt -= nd
            if usdt < 0.0 and (btc * p) / (-usdt) < maint_ml:
                usdt += btc * p * (1.0 - fee_rate); btc = 0.0; liq = True; break
        eq_curve[i] = max(0.0, usdt + btc * cc)
    return eq_curve


@njit(cache=True)
def _sim_v4_smart_margin(
    ts_ms, opens, highs, lows, closes,
    trend_score, down_semi, er20, er30, ci20, vr5,
    asym_ratio, don_pos,
    w_bull_max, w_side_anchor, gate_er_min, gate_asym_max,
    target_semi, trend_band, side_band,
    hr, earn_apy, fee_rate, maint_ml, cap
):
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

        t_sc = trend_score[i]
        d_sv = down_semi[i]
        er_val = 0.5 * (er20[i] + er30[i])
        ci_val = ci20[i]
        vr_val = vr5[i]

        semi_scale = 1.0
        if target_semi > 0.0 and d_sv > target_semi:
            semi_scale = max(0.20, target_semi / d_sv)

        is_bear = t_sc <= -0.20
        is_chop = (not is_bear) and ((er_val < 0.25) or (ci_val > 56.0) or (vr_val < 0.85 and abs(t_sc) < 0.35))

        bull_cap = w_bull_max
        if w_bull_max > 1.0:
            if (er_val < gate_er_min) or (asym_ratio[i] > gate_asym_max) or (d_sv > target_semi):
                bull_cap = 1.00

        if is_bear:
            tw_eff = 0.0
            eff_band = trend_band
        elif is_chop:
            tw_eff = w_side_anchor * semi_scale
            eff_band = side_band
        else:
            if t_sc < 0.0:
                tw_eff = w_side_anchor * ((t_sc + 0.25) / 0.25)
            elif t_sc < 0.60:
                tw_eff = w_side_anchor + (1.00 - w_side_anchor) * (t_sc / 0.60)
            else:
                tw_eff = 1.00 + (bull_cap - 1.00) * min(1.0, (t_sc - 0.60) / 0.25)
            tw_eff *= semi_scale
            eff_band = trend_band

        if (not is_bear) and asym_ratio[i] > 1.45 and don_pos[i] < 0.45:
            throttle = max(0.25, 1.45 / asym_ratio[i])
            tw_eff = min(tw_eff, w_side_anchor * throttle)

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
                liq = True; usdt, btc = 0.0, 0.0; break
            wn = (btc * p) / eq
            if wn > tw_eff + eff_band:
                ex = min(btc * p, btc * p - tw_eff * eq)
                if ex >= 25.0:
                    btc -= ex / p; usdt += ex * (1.0 - fee_rate)
            elif wn < tw_eff - eff_band:
                nd = tw_eff * eq - btc * p
                if nd >= 25.0:
                    btc += (nd * (1.0 - fee_rate)) / p; usdt -= nd
            if usdt < 0.0 and (btc * p) / (-usdt) < maint_ml:
                usdt += btc * p * (1.0 - fee_rate); btc = 0.0; liq = True; break
        eq_curve[i] = max(0.0, usdt + btc * cc)
    return eq_curve


def invert_ohlcv(sub_df: pd.DataFrame) -> pd.DataFrame:
    inv = sub_df.copy()
    p0 = float(sub_df["close"].iloc[0])
    c2 = p0 * p0
    inv["open"] = c2 / sub_df["open"]
    inv["close"] = c2 / sub_df["close"]
    inv["high"] = c2 / sub_df["low"]
    inv["low"] = c2 / sub_df["high"]
    return inv


def eval_all_strategies(sub_df: pd.DataFrame, target_semi: float) -> dict[str, dict]:
    feat = prepare_v4_features(sub_df)
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat["close"].to_numpy(np.float64))

    pdc = np.ascontiguousarray(feat["prev_close"].to_numpy(np.float64))
    s200 = np.ascontiguousarray(feat["sma200"].to_numpy(np.float64))
    s50 = np.ascontiguousarray(feat["sma50"].to_numpy(np.float64))
    e21 = np.ascontiguousarray(feat["ema21"].to_numpy(np.float64))
    atr = np.ascontiguousarray(feat["atr14_pct"].to_numpy(np.float64))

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

    curves: dict[str, np.ndarray] = {}
    curves["00_Buy_and_Hold"] = ((cap * 0.999) / float(o[0])) * c

    eq_grid, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.015, 4.0, 1, 0.045, 0.95, 0.04, 0.0002, cap)
    curves["01_Pure_Grid_1.5%_TP4(Mk)"] = eq_grid

    curves["02_Pure_50/50_Shannon(Mk)"] = _sim_spot_v4(
        ts_ms, o, h, l, c,
        np.full_like(tsc, 0.10), np.full_like(dsv, 0.10), np.full_like(er2, 0.10),
        np.full_like(er3, 0.10), np.full_like(ci2, 60.0), np.full_like(vr, 1.0),
        np.ones_like(asym), don, pb, pc, pbr,
        0.50, 99.0, 0.003, 0.003, 0.0, False, 0.0, 0.0002, 0.04, cap,
    )

    eq_fv, _, _, _ = _sim_fastvol_curve(
        o, h, l, c, pdc, s200, s50, e21, atr,
        0.85, 0.35, 0.0, 0.02, 0.02, 0.035, 0.04, 0.001, cap
    )
    curves["03_FastVol_TrendMix"] = eq_fv

    curves["04_V2_ERLock_Base(0.10%)"] = _sim_math_v2_engine(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr,
        0, 1.00, 0.40, target_semi, 1.0, 0.25, 56.0, 0.015, 0.008,
        0.0, 0.04, 0.001, 1.10, cap,
    )

    curves["05_V4_H1_Shannon50(Mk0.02)"] = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.0, False, 0.0, 0.0002, 0.04, cap,
    )

    curves["06_V4_Synth(+Asym)(Mk0.02)"] = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.0, True, 0.0, 0.0002, 0.04, cap,
    )

    curves["07_V4_H3_BayesMarkov(35%)"] = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.35, True, 0.0, 0.0002, 0.04, cap,
    )

    curves["08_V4_H4_LimitCap0.25%"] = _sim_spot_v4(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr,
        0.50, target_semi, 0.020, 0.003, 0.0, True, 0.0025, 0.0002, 0.04, cap,
    )

    curves["09_V4_SmartGated_1.35x"] = _sim_v4_smart_margin(
        ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don,
        1.35, 0.50, 0.28, 1.35, target_semi, 0.020, 0.003,
        hr, 0.04, 0.0002, 1.10, cap,
    )

    curves["10_BullMode_1.25x_Flr0.90"] = _sim_bull_mode(
        ts_ms, o, h, l, c, tsc, dsv,
        1.25, 0.90, 0.95, 0.02, hr, 0.04, 0.0002, 1.10, cap,
    )

    return {k: summarize(v, cap, yrs) for k, v in curves.items()}


def audit_dataset(sub_df: pd.DataFrame, label: str, target_semi: float) -> None:
    norm = eval_all_strategies(sub_df, target_semi)
    inv = eval_all_strategies(invert_ohlcv(sub_df), target_semi)
    rows = []
    for name in norm:
        fn = float(norm[name]["Final$M"])
        fi = float(inv[name]["Final$M"])
        geo = math.sqrt(max(0.0, fn) * max(0.0, fi))
        rows.append(
            {
                "Strategy": name,
                "Norm$M": fn,
                "NormCAGR%": norm[name]["CAGR%"],
                "NormDD%": norm[name]["MaxDD%"],
                "Inv$M": fi,
                "InvCAGR%": inv[name]["CAGR%"],
                "InvDD%": inv[name]["MaxDD%"],
                "GeoMean$M": round(geo, 2),
                "WorstSide$M": round(min(fn, fi), 2),
            }
        )
    out = pd.DataFrame(rows).sort_values("GeoMean$M", ascending=False)
    print(f"\n=== SYMMETRY AUDIT (NORMAL vs INVERTED 1/P, $1M START) — {label} ===")
    print(out.to_string(index=False))


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    gld = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    audit_dataset(btc, "BTCUSDT 9.28y", 0.80)
    audit_dataset(eth, "ETHUSDT 9.28y", 1.00)
    audit_dataset(gld, "PAXGUSDT Gold 6.24y", 0.22)
    audit_dataset(
        btc[(btc["timestamp"] >= "2021-02-20") & (btc["timestamp"] <= "2024-02-26")].reset_index(drop=True),
        "BTC Zero-Trend 3y (2021-02 -> 2024-02)",
        0.80,
    )
    print(f"\nCompleted full symmetry audit in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
