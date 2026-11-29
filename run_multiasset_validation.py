"""Out-of-Sample Multi-Asset Validation: Gold (PAXGUSDT) & Ethereum (ETHUSDT).

Tests whether our math-driven Continuous Merton + Downside Semivariance strategy (M1)
generalizes out-of-sample to completely different asset classes (Gold & ETH) without overfitting.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_or_download_klines
from run_iteration5_synthesis import _sim_fastvol_curve, _sim_pure_grid_curve, curve_stats
from run_math_upgrade_study import _sim_merton_math_curve, prepare_math_features

DATA_DIR = Path(__file__).resolve().parent / "data"


def test_asset(symbol: str, start_month: str, end_month: str, semi_target_low: float, semi_target_btc: float) -> None:
    print(f"\n{'='*95}")
    print(f"TESTING ASSET: {symbol} ({start_month} -> {end_month})")
    print(f"{'='*95}")
    raw = load_or_download_klines(
        symbol=symbol,
        interval="5m",
        start_month=start_month,
        end_month=end_month,
        cache_dir=DATA_DIR,
        cache_format="parquet",
        max_workers=12,
    )
    df = prepare_math_features(raw)
    init_cap = 5000.0
    fee = 0.001

    ts_ms = np.ascontiguousarray(df["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(df["open"].to_numpy(float))
    h = np.ascontiguousarray(df["high"].to_numpy(float))
    l = np.ascontiguousarray(df["low"].to_numpy(float))
    c = np.ascontiguousarray(df["close"].to_numpy(float))
    dc = np.ascontiguousarray(df["prev_close"].to_numpy(float))
    s200 = np.ascontiguousarray(df["sma200"].to_numpy(float))
    s50 = np.ascontiguousarray(df["sma50"].to_numpy(float))
    e21 = np.ascontiguousarray(df["ema21"].to_numpy(float))
    atr = np.ascontiguousarray(df["atr14_pct"].to_numpy(float))

    tsc = np.ascontiguousarray(df["trend_score"].to_numpy(float))
    dsv = np.ascontiguousarray(df["down_semi"].to_numpy(float))
    mu = np.ascontiguousarray(df["mu_est"].to_numpy(float))
    dvar = np.ascontiguousarray(df["ann_down_var"].to_numpy(float))

    n_years = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400)
    print(f"Candles: {len(df):,} ({n_years:.2f} yrs) | Price: ${o[0]:,.2f} -> ${c[-1]:,.2f} | Median daily down-semivol: {np.median(dsv)*100:.2f}%")

    bh = ((init_cap * (1.0 - fee)) / float(o[0])) * c
    g_tight, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.005, 4.0, 1, 0.06, 2.0, 0.04, fee, init_cap)
    g_wide, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.015, 4.0, 1, 0.06, 2.0, 0.04, fee, init_cap)
    v3_old, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.35, 0.00, 0.02, 0.00, semi_target_low * 1.6, 0.04, fee, init_cap)

    # M1 with asset-appropriate semivol target vs BTC default
    m1a_def = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.00, semi_target_btc, 1.0, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
    m1a_scaled = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.00, semi_target_low, 1.0, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
    m1c_scaled = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 0.85, semi_target_low, 1.5, 0.25, 0.015, 0.0, 0.04, fee, 1.10, init_cap)

    models = [
        ("Buy_and_Hold_1x", bh),
        ("PureGrid_0.5%_TP4_Earn4", g_tight),
        ("PureGrid_1.5%_TP4_Earn4", g_wide),
        ("V3_FastVol_Scaled", v3_old),
        ("M1a_ContMerton_100%_BTC_Semi", m1a_def),
        ("M1a_ContMerton_100%_AssetSemi", m1a_scaled),
        ("M1c_ContMerton_85%_AssetSemi", m1c_scaled),
    ]
    for nm, cv in models:
        r, d = curve_stats(cv, init_cap)
        cagr = ((cv[-1] / init_cap) ** (1.0 / n_years) - 1.0) * 100.0
        cal = r / max(1.0, d)
        print(f"  {nm:32s}: Final=${cv[-1]:10,.2f} | ROI={r:+8.2f}% | CAGR={cagr:+6.2f}%/yr | MaxDD={d:5.2f}% | Calmar={cal:5.2f}")


def main() -> None:
    t0 = time.perf_counter()
    # Gold (PAXGUSDT listed on Binance Spot late Aug 2020)
    test_asset("PAXGUSDT", "2020-09", "2026-11", semi_target_low=0.007, semi_target_btc=0.022)
    # Ethereum (ETHUSDT full history 2017-08 -> 2026-11)
    test_asset("ETHUSDT", "2017-08", "2026-11", semi_target_low=0.028, semi_target_btc=0.022)
    print(f"\nDone in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
