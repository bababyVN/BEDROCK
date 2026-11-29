"""Mountain (P -> 1/P) vs Valley (1/P -> P) Topology Audit Across ALL 49 Real Assets.

Both timelines end near Hold = 1.00x with the exact same two market halves in reversed order:
  - Mountain : Bull leg FIRST -> crash leg SECOND (tests Top-Reversal cut speed)
  - Valley   : Crash leg FIRST -> recovery leg SECOND (tests Crash-Floor survival & Bottom-Turn speed)
Compares Hold, CVT-H (0x), CVT-HK (Turbo), and CVT-H RS (+Gold Reserve) on both!
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from cvt_hk_engine import CVTHKConfig, run_cvt_backtest, run_cvt_rs_backtest
from run_all_mirrors_unified import stitch_mirror
from run_massive_realworld_audit import full_stats
from run_random_horizon_and_exotic_audit import fetch_cs2_skin_1d, fetch_yahoo_robust, resample_to_1d

DATA_DIR = Path(__file__).resolve().parent / "data"


def make_valley_mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Invert P -> 1/P FIRST, scaled to meet original df smoothly at the bottom trough (1/P -> P)."""
    p_start = float(df["open"].iloc[0])
    p_end = float(df["close"].iloc[-1])
    c_stitch = p_start * p_end

    inv = df.copy()
    inv["open"] = c_stitch / df["open"].to_numpy(float)
    inv["close"] = c_stitch / df["close"].to_numpy(float)
    inv["high"] = c_stitch / df["low"].to_numpy(float)
    inv["low"] = c_stitch / df["high"].to_numpy(float)

    df2 = df.copy()
    span = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0] + pd.Timedelta(days=1)
    df2["timestamp"] = df["timestamp"] + span
    out = pd.concat([inv, df2], ignore_index=True)
    return out[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    universe: list[tuple[str, str, pd.DataFrame, float]] = []

    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"), ("ethusdt", "ETH", "Crypto"), ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"), ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"), ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        universe.append((key, cat, resample_to_1d(pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet")), 365.0))

    for tk, cat, tdy in [
        ("XRP-USD", "Crypto", 365.0), ("BNB-USD", "Crypto", 365.0), ("AVAX-USD", "Crypto", 365.0), ("LINK-USD", "Crypto", 365.0),
        ("SHIB-USD", "Meme", 365.0), ("FLOKI-USD", "Meme", 365.0), ("BONK-USD", "Meme", 365.0), ("WIF-USD", "Meme", 365.0),
        ("SPY", "Index", 252.0), ("QQQ", "Index", 252.0), ("IWM", "Index", 252.0),
        ("TLT", "Bond", 252.0), ("SLV", "Commodity", 252.0), ("USO", "Commodity", 252.0),
        ("NVDA", "Stock", 252.0), ("TSLA", "Stock", 252.0), ("AAPL", "Stock", 252.0),
        ("MSFT", "Stock", 252.0), ("META", "Stock", 252.0), ("BABA", "Stock", 252.0),
        ("PLUG", "PennyStock", 252.0), ("LCID", "PennyStock", 252.0), ("NIO", "PennyStock", 252.0),
        ("AMC", "PennyStock", 252.0), ("SNDL", "PennyStock", 252.0), ("SOFI", "PennyStock", 252.0),
        ("RIOT", "PennyStock", 252.0), ("MARA", "PennyStock", 252.0), ("GME", "PennyStock", 252.0),
        ("APE-USD", "NFT_Web3", 365.0), ("BLUR-USD", "NFT_Web3", 365.0), ("AXS-USD", "NFT_Web3", 365.0),
        ("SAND-USD", "NFT_Web3", 365.0), ("MANA-USD", "NFT_Web3", 365.0), ("RBLX", "NFT_Web3", 252.0), ("TTWO", "NFT_Web3", 252.0),
    ]:
        df = fetch_yahoo_robust(tk, "10y")
        if df is not None:
            universe.append((tk.replace("-USD", ""), cat, resample_to_1d(df), tdy))

    for fname, alias in [
        ("AK-47__Redline_(Field-Tested).csv", "CS2_AK_Redline"),
        ("AK-47__Asiimov_(Field-Tested).csv", "CS2_AK_Asiimov"),
        ("AWP__Fever_Dream_(Factory_New).csv", "CS2_AWP_Fever"),
        ("Glove_Case.csv", "CS2_GloveCase"),
        ("2020_RMR_Legends.csv", "CS2_RMR2020"),
    ]:
        df = fetch_cs2_skin_1d(fname, alias)
        if df is not None:
            universe.append((alias, "CS2_Skin", df, 365.0))

    paxg_1d = [u[2] for u in universe if u[0] == "PAXG"][0]
    cap = 1_000_000.0; fee = 0.0002

    m_res = []; v_res = []
    hl = {"BTC", "ETH", "SOL", "ADA", "DOT", "DOGE", "NVDA", "TSLA", "SPY", "QQQ", "RIOT", "BABA", "CS2_GloveCase"}
    hl_rows = []

    for key, cat, df, tdy in universe:
        ch = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee)
        chk = CVTHKConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee)
        crs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee)

        for topo, mk_fn, store in [("Mountain", stitch_mirror, m_res), ("Valley", make_valley_mirror, v_res)]:
            df_t = mk_fn(df)
            yrs = (df_t["timestamp"].iloc[-1] - df_t["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            bh = ((cap * (1.0 - fee)) / float(df_t["open"].iloc[0])) * df_t["close"].to_numpy(float)
            sh = full_stats(bh, cap, yrs)
            rh = run_cvt_backtest(df_t, ch, cap)
            rhk = run_cvt_backtest(df_t, chk, cap)

            # Align PAXG Gold cyclically across the 2x horizon cleanly
            g_rep = paxg_1d.copy()
            if len(g_rep) < len(df_t):
                # Repeat PAXG blocks cleanly scaled to cover 20y smoothly
                from run_random_horizon_and_exotic_audit import build_random_timeline
                g_rep = build_random_timeline(np.random.default_rng(77), [paxg_1d], len(df_t), allow_mirror_flip=False)
                g_rep["timestamp"] = df_t["timestamp"].values
            else:
                g_rep = g_rep.iloc[: len(df_t)].copy()
                g_rep["timestamp"] = df_t["timestamp"].values

            rrs = run_cvt_rs_backtest(df_t, g_rep, crs, cap, reserve_trading_days_yr=365.0)
            store.append({
                "Asset": key, "Cat": cat, "Yrs": yrs,
                "Hold": sh["Mult"], "Hold_DD": sh["MaxDD%"],
                "CVT_H": rh.multiplier, "CVT_H_DD": rh.max_dd_pct,
                "CVT_HK": rhk.multiplier, "CVT_HK_DD": rhk.max_dd_pct,
                "CVT_RS": rrs.multiplier, "CVT_RS_DD": rrs.max_dd_pct,
                "Liq": rhk.liquidated or rh.liquidated,
            })

        rm = m_res[-1]; rv = v_res[-1]
        if key in hl:
            hl_rows.append({
                "Asset": key,
                "Hold": f"{rm['Hold']:.2f}x",
                "Mtn_CVT-H": f"{rm['CVT_H']:.2f}x ({rm['CVT_H_DD']:.0f}%)",
                "Val_CVT-H": f"{rv['CVT_H']:.2f}x ({rv['CVT_H_DD']:.0f}%)",
                "Mtn_Turbo": f"{rm['CVT_HK']:.2f}x",
                "Val_Turbo": f"{rv['CVT_HK']:.2f}x",
                "Mtn_RS": f"{rm['CVT_RS']:.2f}x",
                "Val_RS": f"{rv['CVT_RS']:.2f}x",
            })

    print("\n=== MOUNTAIN (P -> 1/P) VS VALLEY (1/P -> P) ON KEY ASSETS ===")
    print(pd.DataFrame(hl_rows).to_string(index=False))

    agg = []
    for tname, lst in [("1. MOUNTAIN (P -> 1/P)", m_res), ("2. VALLEY (1/P -> P)", v_res)]:
        df_s = pd.DataFrame(lst)
        n = len(df_s)
        for col, dcol, mn in [
            ("Hold", "Hold_DD", "Hold"),
            ("CVT_H", "CVT_H_DD", "CVT-H (0x)"),
            ("CVT_HK", "CVT_HK_DD", "CVT-HK (Turbo)"),
            ("CVT_RS", "CVT_RS_DD", "CVT-H RS (+Gold)"),
        ]:
            ms = np.maximum(1e-9, df_s[col].to_numpy(float))
            dds = df_s[dcol].to_numpy(float)
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            lose = int(np.sum(ms < 1.0))
            beat_h = int(np.sum(ms > df_s["Hold"].to_numpy(float)))
            liqs = int(df_s["Liq"].sum()) if col != "Hold" else 0
            agg.append({
                "Topology(N)": f"{tname}({n})", "Model": mn,
                "GeoMean": f"{geo:.2f}x", "Median": f"{med:.2f}x",
                "Mean_MaxDD": f"{np.mean(dds):.1f}%",
                "Lose(<1x)": f"{lose}/{n}", ">Hold": f"{beat_h}/{n}", "Liq": liqs,
            })
    print(f"\n=== ALL 49 ASSETS GRAND SUMMARY: MOUNTAIN VS VALLEY [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg).to_string(index=False))


if __name__ == "__main__":
    main()
