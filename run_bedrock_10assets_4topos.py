"""BEDROCK vs Benchmarks across 10 Representative Assets (Au, Ag, Meme, Alt, Stock, Penny, Index, Bond, Web3, CS2)
and ALL 49 Real Assets across all 4 Topologies:
  1) P          (Real History)
  2) 1/P        (Inverted Mirror)
  3) P -> 1/P   (Mountain)
  4) 1/P -> P   (Valley)

Strategies evaluated per asset & topology (1D causal OHLC simulation, $1M start, 0.02% fee, 4%/yr cash):
  - Buy & Hold
  - SMA200 Binary (causal shift(1))
  - Pure 50/50 Shannon Rebalance
  - BEDROCK (0x Pure Spot)
  - BEDROCK MX (Kelly Cushion up to 1.80x)
  - BEDROCK Aurum (0x Spot + Gold Reserve PAXG)
  - BEDROCK MAX (Flagship Full: Turbo + Gold Reserve)
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_rs_backtest
from run_all_mirrors_unified import stitch_mirror
from run_massive_realworld_audit import full_stats
from run_mountain_vs_valley_all49 import make_valley_mirror
from run_short_horizon_coldstart_audit import load_all_49_assets
from run_symmetry_audit import invert_ohlcv


def _sim_sma200_1d(df: pd.DataFrame, tdy: float, cap: float = 1_000_000.0, fee: float = 0.0002) -> dict:
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    s_c = pd.Series(c)
    sma = s_c.rolling(200, min_periods=20).mean().bfill()
    sig = (s_c > sma).astype(float).shift(1).fillna(1.0).to_numpy(float)
    n = len(c)
    eq = np.empty(n, float)
    usdt = cap
    qty = 0.0
    epc = 0.04 / tdy
    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc
        if sig[i] > 0.5 and qty == 0.0 and usdt > 25.0:
            qty = (usdt * (1.0 - fee)) / max(o[i], 1e-12)
            usdt = 0.0
        elif sig[i] < 0.5 and qty > 0.0:
            usdt += qty * o[i] * (1.0 - fee)
            qty = 0.0
        eq[i] = max(0.0, usdt + qty * c[i])
    yrs = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    return full_stats(eq, cap, yrs)


def _sim_shannon50_1d(df: pd.DataFrame, tdy: float, cap: float = 1_000_000.0, fee: float = 0.0002) -> dict:
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(c)
    eq = np.empty(n, float)
    usdt = cap
    qty = 0.0
    epc = 0.04 / tdy
    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc
        tot = usdt + qty * o[i]
        w = (qty * o[i]) / max(tot, 1e-12)
        if w < 0.48 and usdt > 25.0:
            nd = min(usdt, 0.50 * tot - qty * o[i])
            if nd > 25.0:
                qty += (nd * (1.0 - fee)) / max(o[i], 1e-12)
                usdt -= nd
        elif w > 0.52 and qty > 0.0:
            ex = min(qty * o[i], qty * o[i] - 0.50 * tot)
            if ex > 25.0:
                qty -= ex / max(o[i], 1e-12)
                usdt += ex * (1.0 - fee)
        eq[i] = max(0.0, usdt + qty * c[i])
    yrs = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    return full_stats(eq, cap, yrs)


def eval_asset_topo(df: pd.DataFrame, paxg: pd.DataFrame, tdy: float, fee: float = 0.0002) -> dict[str, dict]:
    cap = 1_000_000.0
    yrs = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    bh = ((cap * (1.0 - fee)) / float(df["open"].iloc[0])) * df["close"].to_numpy(float)

    out = {
        "Hold": full_stats(bh, cap, yrs),
        "SMA200": _sim_sma200_1d(df, tdy, cap, fee),
        "Shannon50": _sim_shannon50_1d(df, tdy, cap, fee),
    }

    for key, turbo, res_gold in [
        ("BEDROCK", False, False),
        ("BEDROCK_MX", True, False),
        ("BEDROCK_Aurum", False, True),
        ("BEDROCK_MAX", True, True),
    ]:
        cfg = BedrockConfig(
            enable_turbo=turbo,
            enable_reserve_gold=res_gold,
            enable_1h_osc=False,
            trading_days_yr=tdy,
            candles_per_day=1.0,
            fee_rate=fee,
        )
        if res_gold:
            r = run_bedrock_rs_backtest(df, paxg, cfg, reserve_trading_days_yr=365.0)
        else:
            r = run_bedrock_backtest(df, cfg)
        out[key] = {
            "Mult": r.multiplier,
            "CAGR%": r.cagr_pct,
            "MaxDD%": r.max_dd_pct,
            "Calmar": r.calmar,
            "Liq": r.liquidated,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    assets, paxg = load_all_49_assets()

    # 10 Representative assets spanning ALL asset categories
    reps = [
        ("PAXG", "1. Au (Gold - Commodity)"),
        ("SLV", "2. Ag (Silver - Commodity)"),
        ("DOGE", "3. DOGE (Meme Coin)"),
        ("PEPE", "4. PEPE (New Meme Coin)"),
        ("ETH", "5. ETH (Top Altcoin)"),
        ("SOL", "6. SOL (High-Beta Altcoin)"),
        ("NVDA", "7. NVDA (AI Growth Stock)"),
        ("TSLA", "8. TSLA (High-Vol Stock)"),
        ("RIOT", "9. RIOT (Penny / Miner Stock)"),
        ("SPY", "10. SPY (US Index S&P500)"),
    ]
    rep_map = dict(reps)

    topos = [
        ("P_Real", lambda d: d),
        ("1/P_Inv", invert_ohlcv),
        ("Mtn(P->1/P)", stitch_mirror),
        ("Val(1/P->P)", make_valley_mirror),
    ]
    strats = ["Hold", "SMA200", "Shannon50", "BEDROCK", "BEDROCK_MX", "BEDROCK_Aurum", "BEDROCK_MAX"]

    all_store: dict[str, dict[str, list[dict]]] = {tp[0]: {s: [] for s in strats} for tp in topos}
    rep_results: dict[str, dict[str, dict[str, dict]]] = {}

    for name, df, cat, tdy in assets:
        is_rep = name in rep_map
        if is_rep:
            rep_results[name] = {}
        for tp_name, mk_fn in topos:
            df_t = mk_fn(df)
            res_map = eval_asset_topo(df_t, paxg, tdy)
            for s in strats:
                all_store[tp_name][s].append(res_map[s])
            if is_rep:
                rep_results[name][tp_name] = res_map

    print("=== 10 BANG TIEU BIEU (AU / AG / MEME / ALT / STOCK / PENNY / INDEX) x 4 TOPOLOGIES ===")
    for name, title in reps:
        print(f"\n--- {title} ---")
        rows = []
        for s in strats:
            m_p = rep_results[name]["P_Real"][s]["Mult"]
            d_p = rep_results[name]["P_Real"][s]["MaxDD%"]
            m_i = rep_results[name]["1/P_Inv"][s]["Mult"]
            d_i = rep_results[name]["1/P_Inv"][s]["MaxDD%"]
            m_m = rep_results[name]["Mtn(P->1/P)"][s]["Mult"]
            d_m = rep_results[name]["Mtn(P->1/P)"][s]["MaxDD%"]
            m_v = rep_results[name]["Val(1/P->P)"][s]["Mult"]
            d_v = rep_results[name]["Val(1/P->P)"][s]["MaxDD%"]
            geo4 = (max(1e-9, m_p) * max(1e-9, m_i) * max(1e-9, m_m) * max(1e-9, m_v)) ** 0.25
            rows.append({
                "Strategy": s,
                "P(Real)": f"{m_p:7.2f}x({d_p:2.0f}%)",
                "1/P(Inv)": f"{m_i:6.2f}x({d_i:2.0f}%)",
                "Mtn(P->1/P)": f"{m_m:7.2f}x({d_m:2.0f}%)",
                "Val(1/P->P)": f"{m_v:7.2f}x({d_v:2.0f}%)",
                "GeoMean_4T": f"{geo4:7.2f}x",
            })
        print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n=== ALL 49 REAL ASSETS GRAND SUMMARY ACROSS 4 TOPOLOGIES (196 BENCHMARKS) [{time.perf_counter()-t0:.1f}s] ===")
    print(f"{'Topology(49)':<14} {'Strategy':<15} {'GeoMean':>9} {'Median':>8} {'AvgMaxDD':>9} {'Lose(<1x)':>10} {'>Hold':>8} {'Liq':>4}")
    for tp_name, _ in topos:
        h_arr = np.array([x["Mult"] for x in all_store[tp_name]["Hold"]])
        for s in strats:
            lst = all_store[tp_name][s]
            ms = np.array([max(1e-9, x["Mult"]) for x in lst])
            dds = np.array([x["MaxDD%"] for x in lst])
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            mdd = float(np.mean(dds))
            lose = int(np.sum(ms < 0.9999))
            beat = int(np.sum(ms > h_arr)) if s != "Hold" else 0
            liq = int(np.sum([bool(x.get("Liq", False)) for x in lst]))
            print(f"{tp_name:<14} {s:<15} {geo:>8.2f}x {med:>7.2f}x {mdd:>8.1f}% {lose:>4}/{len(ms):<5} {beat:>3}/{len(ms):<4} {liq:>4}")


if __name__ == "__main__":
    main()
