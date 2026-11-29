"""Dual-Asset Fernholz-Merton Engine: BTC + Gold (PAXG) + USDT Earn.

Inspired directly by Fernholz's 2-Asset Rebalancing & Merton Stochastic Control:
Tests on real aligned 5m data (2020-09-01 -> 2026-11-28, 656,357 candles):
  - Buy & Hold BTC, Buy & Hold Gold (PAXG), Static 50/50 BTC+Gold
  - Single-Asset BTC V2_ERLock & M1a
  - Single-Asset Gold V2_ERLock
  - Dual-Engine Split: 50% BTC V2_ERLock + 50% Gold V2_ERLock (no cross-rebal vs rebalanced)
  - Fernholz-Merton Dynamic Rotation (BTC + Gold + USDT Earn 4%):
      Each asset gets its own causal V2_ERLock / Merton target weight w_btc(t), w_gold(t),
      normalized if sum > w_total_max, with remaining capital in USDT 4% Earn!
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_iteration5_synthesis import curve_stats
from run_math_v2_breakthrough import _sim_math_v2_engine, prepare_v2_features

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_dual_asset_merton(
    ts_ms: np.ndarray,
    btc_o: np.ndarray,
    btc_c: np.ndarray,
    btc_tsc: np.ndarray,
    btc_dsv: np.ndarray,
    btc_er: np.ndarray,
    btc_ci: np.ndarray,
    btc_vr: np.ndarray,
    gld_o: np.ndarray,
    gld_c: np.ndarray,
    gld_tsc: np.ndarray,
    gld_dsv: np.ndarray,
    gld_er: np.ndarray,
    gld_ci: np.ndarray,
    gld_vr: np.ndarray,
    w_btc_cap: float,
    w_gld_cap: float,
    w_tot_cap: float,
    btc_semi_t: float,
    gld_semi_t: float,
    use_er_lock: bool,
    band: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    """Causal 2-asset (BTC + Gold + USDT) Merton-Fernholz rotation at 5m resolution."""
    n = btc_o.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = initial_capital
    q_btc = 0.0
    q_gld = 0.0
    total_fees = 0.0
    trades = 0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        # Compute BTC raw target weight
        tb = btc_tsc[i]
        if tb <= -0.25:
            wb = 0.0
        elif tb < 0.0:
            wb = 0.35 * ((tb + 0.25) / 0.25)
        elif tb < 0.60:
            wb = 0.35 + (w_btc_cap - 0.35) * (tb / 0.60)
        else:
            wb = w_btc_cap

        if btc_dsv[i] > btc_semi_t:
            sc_b = max(0.20, btc_semi_t / btc_dsv[i])
            wb *= sc_b
        if use_er_lock and tb > -0.20 and (btc_er[i] < 0.25 or btc_ci[i] > 56.0 or (btc_vr[i] < 0.85 and abs(tb) < 0.35)):
            sc_b = max(0.20, btc_semi_t / btc_dsv[i]) if btc_dsv[i] > btc_semi_t else 1.0
            wb = 0.35 * sc_b

        # Compute Gold raw target weight
        tg = gld_tsc[i]
        if tg <= -0.25:
            wg = 0.0
        elif tg < 0.0:
            wg = 0.35 * ((tg + 0.25) / 0.25)
        elif tg < 0.60:
            wg = 0.35 + (w_gld_cap - 0.35) * (tg / 0.60)
        else:
            wg = w_gld_cap

        if gld_dsv[i] > gld_semi_t:
            sc_g = max(0.20, gld_semi_t / gld_dsv[i])
            wg *= sc_g
        if use_er_lock and tg > -0.20 and (gld_er[i] < 0.25 or gld_ci[i] > 56.0 or (gld_vr[i] < 0.85 and abs(tg) < 0.35)):
            sc_g = max(0.20, gld_semi_t / gld_dsv[i]) if gld_dsv[i] > gld_semi_t else 1.0
            wg = 0.35 * sc_g

        # Normalize if combined allocation exceeds w_tot_cap (natural rotation!)
        w_sum = wb + wg
        if w_sum > w_tot_cap and w_sum > 0.0:
            scale = w_tot_cap / w_sum
            wb *= scale
            wg *= scale

        pb = btc_c[i]
        pg = gld_c[i]
        eq = usdt + q_btc * pb + q_gld * pg
        if eq > 0.0:
            cur_wb = (q_btc * pb) / eq
            cur_wg = (q_gld * pg) / eq

            # Trim overweight asset first to free USDT
            if cur_wb > wb + band:
                ex = q_btc * pb - wb * eq
                if ex >= 15.0:
                    q_btc -= ex / pb
                    usdt += ex * (1.0 - fee_rate)
                    total_fees += ex * fee_rate
                    trades += 1
            if cur_wg > wg + band:
                ex = q_gld * pg - wg * eq
                if ex >= 15.0:
                    q_gld -= ex / pg
                    usdt += ex * (1.0 - fee_rate)
                    total_fees += ex * fee_rate
                    trades += 1

            # Buy underweight asset
            eq = usdt + q_btc * pb + q_gld * pg
            cur_wb = (q_btc * pb) / eq
            cur_wg = (q_gld * pg) / eq
            if cur_wb < wb - band:
                nd = min(usdt, wb * eq - q_btc * pb)
                if nd >= 15.0:
                    q_btc += (nd * (1.0 - fee_rate)) / pb
                    usdt -= nd
                    total_fees += nd * fee_rate
                    trades += 1
            if cur_wg < wg - band:
                nd = min(usdt, wg * eq - q_gld * pg)
                if nd >= 15.0:
                    q_gld += (nd * (1.0 - fee_rate)) / pg
                    usdt -= nd
                    total_fees += nd * fee_rate
                    trades += 1

        eq_curve[i] = usdt + q_btc * pb + q_gld * pg

    return eq_curve, total_fees, trades


@njit(cache=True)
def _sim_static_pair(btc_c: np.ndarray, gld_c: np.ndarray, w_btc: float, w_gld: float, band: float, earn_apy: float, fee_rate: float, init_cap: float):
    n = btc_c.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = init_cap * (1.0 - w_btc - w_gld)
    qb = (init_cap * w_btc * (1.0 - fee_rate)) / btc_c[0]
    qg = (init_cap * w_gld * (1.0 - fee_rate)) / gld_c[0]
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle
        pb, pg = btc_c[i], gld_c[i]
        eq = usdt + qb * pb + qg * pg
        if (qb * pb) / eq > w_btc + band:
            ex = qb * pb - w_btc * eq
            qb -= ex / pb; usdt += ex * (1.0 - fee_rate)
        if (qg * pg) / eq > w_gld + band:
            ex = qg * pg - w_gld * eq
            qg -= ex / pg; usdt += ex * (1.0 - fee_rate)
        eq = usdt + qb * pb + qg * pg
        if (qb * pb) / eq < w_btc - band:
            nd = min(usdt, w_btc * eq - qb * pb)
            if nd > 15.0:
                qb += (nd * (1.0 - fee_rate)) / pb; usdt -= nd
        if (qg * pg) / eq < w_gld - band:
            nd = min(usdt, w_gld * eq - qg * pg)
            if nd > 15.0:
                qg += (nd * (1.0 - fee_rate)) / pg; usdt -= nd
        eq_curve[i] = usdt + qb * pb + qg * pg
    return eq_curve


def main() -> None:
    t0 = time.perf_counter()
    raw_btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet")
    raw_gld = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet")
    raw_btc["timestamp"] = pd.to_datetime(raw_btc["timestamp"], utc=True)
    raw_gld["timestamp"] = pd.to_datetime(raw_gld["timestamp"], utc=True)

    df_btc = prepare_v2_features(raw_btc)
    df_gld = prepare_v2_features(raw_gld)

    # Inner align on exact 5m timestamps (2020-09-01 -> 2026-11-28)
    merged = pd.merge(df_btc, df_gld, on="timestamp", suffixes=("_btc", "_gld")).sort_values("timestamp").reset_index(drop=True)
    n_years = (merged["timestamp"].iloc[-1] - merged["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400)
    print(f"Aligned BTC + PAXG(Gold) 5m candles: {len(merged):,} ({n_years:.2f} yrs: {merged['timestamp'].iloc[0].date()} -> {merged['timestamp'].iloc[-1].date()})")

    init_cap = 5000.0
    fee = 0.001

    ts_ms = np.ascontiguousarray(merged["timestamp"].astype("int64").to_numpy() // 1_000_000)
    bo = np.ascontiguousarray(merged["open_btc"].to_numpy(float)); bh = np.ascontiguousarray(merged["high_btc"].to_numpy(float))
    bl = np.ascontiguousarray(merged["low_btc"].to_numpy(float)); bc = np.ascontiguousarray(merged["close_btc"].to_numpy(float))
    btsc = np.ascontiguousarray(merged["trend_score_btc"].to_numpy(float)); bdsv = np.ascontiguousarray(merged["down_semi_btc"].to_numpy(float))
    bmu = np.ascontiguousarray(merged["mu_est_btc"].to_numpy(float)); bdvar = np.ascontiguousarray(merged["ann_down_var_btc"].to_numpy(float))
    ber = np.ascontiguousarray((0.5*(merged["er20_btc"]+merged["er30_btc"])).to_numpy(float))
    bci = np.ascontiguousarray(merged["ci20_btc"].to_numpy(float)); bvr = np.ascontiguousarray(merged["vr5_btc"].to_numpy(float))

    go = np.ascontiguousarray(merged["open_gld"].to_numpy(float)); gh = np.ascontiguousarray(merged["high_gld"].to_numpy(float))
    gl = np.ascontiguousarray(merged["low_gld"].to_numpy(float)); gc = np.ascontiguousarray(merged["close_gld"].to_numpy(float))
    gtsc = np.ascontiguousarray(merged["trend_score_gld"].to_numpy(float)); gdsv = np.ascontiguousarray(merged["down_semi_gld"].to_numpy(float))
    gmu = np.ascontiguousarray(merged["mu_est_gld"].to_numpy(float)); gdvar = np.ascontiguousarray(merged["ann_down_var_gld"].to_numpy(float))
    ger = np.ascontiguousarray((0.5*(merged["er20_gld"]+merged["er30_gld"])).to_numpy(float))
    gci = np.ascontiguousarray(merged["ci20_gld"].to_numpy(float)); gvr = np.ascontiguousarray(merged["vr5_gld"].to_numpy(float))

    bh_btc = ((init_cap * (1 - fee)) / float(bo[0])) * bc
    bh_gld = ((init_cap * (1 - fee)) / float(go[0])) * gc
    static_50_50 = _sim_static_pair(bc, gc, 0.50, 0.50, 0.03, 0.04, fee, init_cap)
    static_35_35_30 = _sim_static_pair(bc, gc, 0.35, 0.35, 0.02, 0.04, fee, init_cap)

    btc_v2 = _sim_math_v2_engine(ts_ms, bo, bh, bl, bc, btsc, bdsv, ber, ber, bci, bvr, 0, 1.00, 0.40, 0.022, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)
    gld_v2 = _sim_math_v2_engine(ts_ms, go, gh, gl, gc, gtsc, gdsv, ger, ger, gci, gvr, 0, 1.00, 0.40, 0.007, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)

    split_50_50 = 0.50 * btc_v2 + 0.50 * gld_v2
    rot_eq, _, _ = _sim_dual_asset_merton(ts_ms, bo, bc, btsc, bdsv, ber, bci, bvr, go, gc, gtsc, gdsv, ger, gci, gvr, 0.75, 0.75, 1.00, 0.022, 0.007, True, 0.015, 0.04, fee, init_cap)
    rot_noer, _, _ = _sim_dual_asset_merton(ts_ms, bo, bc, btsc, bdsv, ber, bci, bvr, go, gc, gtsc, gdsv, ger, gci, gvr, 0.75, 0.75, 1.00, 0.022, 0.007, False, 0.015, 0.04, fee, init_cap)
    rot_btc_tilt, _, _ = _sim_dual_asset_merton(ts_ms, bo, bc, btsc, bdsv, ber, bci, bvr, go, gc, gtsc, gdsv, ger, gci, gvr, 0.85, 0.65, 1.00, 0.022, 0.007, True, 0.015, 0.04, fee, init_cap)
    rot_no_usdt_cap, _, _ = _sim_dual_asset_merton(ts_ms, bo, bc, btsc, bdsv, ber, bci, bvr, go, gc, gtsc, gdsv, ger, gci, gvr, 0.90, 0.90, 1.00, 0.022, 0.007, True, 0.015, 0.04, fee, init_cap)

    models = [
        ("01_Buy_Hold_BTC_Only", bh_btc),
        ("02_Buy_Hold_Gold_Only", bh_gld),
        ("03_Single_BTC_V2_ERLock", btc_v2),
        ("04_Single_Gold_V2_ERLock", gld_v2),
        ("05_Fernholz_50BTC_50Gold_Static", static_50_50),
        ("06_Fernholz_35BTC_35Gold_30Cash", static_35_35_30),
        ("07_Split_50BTC_V2 + 50Gold_V2", split_50_50),
        ("08_DualRotation_75_75_ERLock", rot_eq),
        ("09_DualRotation_85_65_ERLock", rot_btc_tilt),
        ("10_DualRotation_90_90_ERLock", rot_no_usdt_cap),
        ("11_DualRotation_75_75_BaseMerton", rot_noer),
    ]

    # Also evaluate 2021-11 -> 2022-12 BTC Bear and 2025-10 -> 2026-11 BTC Bear
    m_b22 = ((merged["timestamp"] >= pd.Timestamp("2021-11-10", tz="UTC")) & (merged["timestamp"] <= pd.Timestamp("2022-12-31", tz="UTC"))).to_numpy()
    m_b26 = ((merged["timestamp"] >= pd.Timestamp("2025-10-06", tz="UTC")) & (merged["timestamp"] <= pd.Timestamp("2026-11-28", tz="UTC"))).to_numpy()
    i22 = np.where(m_b22)[0]; i26 = np.where(m_b26)[0]

    rows = []
    for nm, cv in models:
        r, d = curve_stats(cv, init_cap)
        cagr = ((cv[-1] / init_cap) ** (1.0 / n_years) - 1.0) * 100.0
        r22 = (cv[i22[-1]] / cv[i22[0]] - 1.0) * 100.0
        r26 = (cv[i26[-1]] / cv[i26[0]] - 1.0) * 100.0
        rows.append({
            "Strategy": nm,
            "Final$": round(float(cv[-1]), 0),
            "ROI%": round(r, 2),
            "CAGR%/yr": round(cagr, 2),
            "MaxDD%": round(d, 2),
            "Calmar": round(r / max(1.0, d), 2),
            "BTC_Bear22%": round(float(r22), 1),
            "BTC_Bear26%": round(float(r26), 1),
        })

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\n=== BTC + GOLD (PAXG) DUAL-ASSET FERNHOLZ-MERTON (2020-09 -> 2026-11, 6.24 YRS) ===")
    print(pd.DataFrame(rows).sort_values("Calmar", ascending=False).to_string(index=False))
    print(f"\nDone in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
