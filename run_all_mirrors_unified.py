"""Complete Mirror Stress Test Across Stocks, Altcoins, and Memecoins!

Runs Grand Unified Inf CVT v2 (plus Buy & Hold and Pure 50/50) on:
  1) Standalone INVERTED 1/P (what if NVDA/SPY/SOL/DOGE/PEPE crashed instead of pumped, or DOT/ADA reversed?)
  2) Full Stitched Round-Trip Mirror (Up -> Mirror Back to Exact Starting Price, P_end == P_start!)

Assets tested:
  - Altcoins (5m): SOLUSDT, ADAUSDT, DOTUSDT
  - Memecoins (5m): DOGEUSDT, PEPEUSDT
  - US Stocks (1D, 10y): SPY, QQQ, NVDA, TSLA
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_alt_meme_stock_study import _sim_universal_flex, fetch_yahoo_1d
from run_grand_unified_cvt import _sim_grand_unified, prepare_grand_features
from run_high_dd_alpha import summarize
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def stitch_mirror(df: pd.DataFrame) -> pd.DataFrame:
    p_end = float(df["close"].iloc[-1])
    p_start = float(df["close"].iloc[0])
    c_stitch = p_end * p_start
    dt_step = df["timestamp"].iloc[1] - df["timestamp"].iloc[0]
    inv = df.copy()
    inv["timestamp"] = df["timestamp"] + (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) + dt_step
    inv["open"] = c_stitch / df["open"]
    inv["close"] = c_stitch / df["close"]
    inv["high"] = c_stitch / df["low"]
    inv["low"] = c_stitch / df["high"]
    return pd.concat([df, inv], ignore_index=True)


def run_one(df: pd.DataFrame, tdy: float, cy: float) -> tuple[dict, dict, dict]:
    feat = prepare_grand_features(df, tdy)
    o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
    l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    cap = 1_000_000.0
    fee = 0.0002

    bh = ((cap * (1.0 - fee)) / float(o[0])) * c
    e50 = _sim_universal_flex(
        o, h, l, c,
        feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
        feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
        feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
        feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
        feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
        0, tdy, cy, fee, 0.04, cap,
    )
    eu = _sim_grand_unified(
        o, h, l, c,
        feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
        feat["ann_vol_slow"].to_numpy(float), feat["spike_ratio"].to_numpy(float), feat["vol_sig"].to_numpy(float),
        feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
        feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
        feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
        feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
        tdy, cy, fee, 0.04, cap,
    )
    return summarize(bh, cap, yrs), summarize(e50, cap, yrs), summarize(eu, cap, yrs)


def main() -> None:
    t0 = time.time()
    assets: list[tuple[str, pd.DataFrame, float, float]] = []

    for sym, lbl in [
        ("solusdt", "SOL (Alt)"),
        ("adausdt", "ADA (Alt)"),
        ("dotusdt", "DOT (Alt)"),
        ("dogeusdt", "DOGE (Meme)"),
        ("pepeusdt", "PEPE (Meme)"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        assets.append((lbl, df, 365.0, 365.0 * 288.0))

    for ticker, lbl in [
        ("SPY", "SPY (Stock)"),
        ("QQQ", "QQQ (Stock)"),
        ("NVDA", "NVDA (Stock)"),
        ("TSLA", "TSLA (Stock)"),
    ]:
        df = fetch_yahoo_1d(ticker, "10y")
        assets.append((lbl, df, 252.0, 252.0))

    rows_inv = []
    rows_st = []
    for lbl, df, tdy, cy in assets:
        sb_i, s50_i, su_i = run_one(invert_ohlcv(df), tdy, cy)
        rows_inv.append({
            "Asset_1/P": lbl,
            "Hold_Mult": sb_i["Mult"],
            "Hold_DD%": sb_i["MaxDD%"],
            "5050_Mult": s50_i["Mult"],
            "5050_DD%": s50_i["MaxDD%"],
            "Unified_Mult": su_i["Mult"],
            "Unified_CAGR%": su_i["CAGR%"],
            "Unified_DD%": su_i["MaxDD%"],
        })

        sb_s, s50_s, su_s = run_one(stitch_mirror(df), tdy, cy)
        rows_st.append({
            "Asset_Stitched_2xYrs": lbl,
            "Hold_Mult": sb_s["Mult"],
            "Hold_DD%": sb_s["MaxDD%"],
            "5050_Mult": s50_s["Mult"],
            "5050_DD%": s50_s["MaxDD%"],
            "Unified_Mult": su_s["Mult"],
            "Unified_CAGR%": su_s["CAGR%"],
            "Unified_DD%": su_s["MaxDD%"],
        })

    print(f"\n=== 1) STANDALONE INVERTED 1/P (Crashes if Original Pumped!) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(rows_inv).to_string(index=False))

    print("\n=== 2) STITCHED ROUND-TRIP MIRROR (Original + Mirror Back to Exact Start, P_end == P_start!) ===")
    print(pd.DataFrame(rows_st).to_string(index=False))


if __name__ == "__main__":
    main()
