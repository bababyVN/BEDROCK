"""Canonical SOTA vs BEDROCK Benchmark Suite (4 Topologies: P, 1/P, Mountain P->1/P, Valley 1/P->P).

Evaluates ONLY BEDROCK official variants alongside published academic & well-known baselines:
  - Buy_Hold       : Passive Benchmark
  - GeoGrid_2pct   : Compounding 2% Geometric Market-Making Grid (BTC 5m)
  - SMA200_Faber   : Faber (2007) 200-Day Moving Average Switch
  - TSMOM_MOP12    : Moskowitz, Ooi, & Pedersen (2012) Volatility-Scaled Time-Series Momentum
  - VolManaged_MM17: Moreira & Muir (2017) Volatility-Managed Momentum
  - Shannon_50_50  : Shannon (1966) / Fernholz (2002) Constant-Mix Rebalancing
  - EG_Universal98 : Helmbold et al. (1998) Online Exponentiated Gradient (Cover Universal family)
  - SMA200_1.5x_Lev: Un-gated 1.50x Leveraged Trend (contrasted against BEDROCK MX Half-Kelly)
  - BEDROCK / BEDROCK MX / BEDROCK Aurum / BEDROCK MAX
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_rs_backtest
from grid_engine import GridConfig, run_wallet_backtest
from market_utils import DATA_DIR, invert_ohlcv, load_all_49_assets, make_valley_mirror, stitch_mirror
from sota_baselines import evaluate_sota_baselines


CATEGORY_FEE_RATES = {
    "Stock": 0.0005,      # 5 bps liquid equity / spread
    "Index": 0.0005,      # 5 bps liquid ETF / spread
    "Bond": 0.0005,       # 5 bps liquid Treasury ETF
    "Commodity": 0.0005,  # 5 bps spot commodity ETF / token
    "Crypto": 0.0010,     # 10 bps realistic CEX crypto taker
    "Meme": 0.0025,       # 25 bps alt / meme spread + slippage
    "NFT_Web3": 0.0025,   # 25 bps token spread + slippage
    "PennyStock": 0.0025, # 25 bps small-cap / high-beta spread
    "CS2_Skin": 0.0250,   # 250 bps / side (5% round-trip secondary fee -> triggers Macro Gate)
}


def eval_bedrock_4(df: pd.DataFrame, paxg: pd.DataFrame, tdy: float, cpd: float, fee: float = 0.0002) -> dict[str, dict]:
    use_1h = cpd > 2.0
    out: dict[str, dict] = {}
    for name, turbo, res_au in [
        ("BEDROCK", False, False),
        ("BEDROCK_MX", True, False),
        ("BEDROCK_Aurum", False, True),
        ("BEDROCK_MAX", True, True),
    ]:
        cfg = BedrockConfig(
            enable_turbo=turbo,
            enable_reserve_gold=res_au,
            enable_1h_osc=use_1h,
            trading_days_yr=tdy,
            candles_per_day=cpd,
            fee_rate=fee,
        )
        r = run_bedrock_rs_backtest(df, paxg, cfg, reserve_trading_days_yr=365.0) if res_au else run_bedrock_backtest(df, cfg)
        out[name] = {
            "Mult": r.multiplier,
            "CAGR%": r.cagr_pct,
            "AvgDD%": r.avg_dd_pct,
            "MaxDD%": r.max_dd_pct,
            "Calmar": r.calmar,
            "Liq": r.liquidated,
        }
    return out


def run_btc_5m_sota_showdown() -> None:
    t0 = time.perf_counter()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    topos = [
        ("1. P (Real 2017-2026)", lambda d: d),
        ("2. 1/P (Mirror)", invert_ohlcv),
        ("3. Mountain (P -> 1/P)", stitch_mirror),
        ("4. Valley (1/P -> P)", make_valley_mirror),
    ]
    rows: list[dict] = []
    cap = 1_000_000.0
    fee = 0.0002

    for tp_name, mk_fn in topos:
        df_t = mk_fn(btc)
        yrs = (df_t["timestamp"].iloc[-1] - df_t["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
        sota = evaluate_sota_baselines(df_t, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=fee, cap=cap, reserve_df=paxg, reserve_trading_days_yr=365.0)

        gcfg = GridConfig(name="GeoGrid_2pct", mode="percent", step=0.02, order_usd=20_000.0, tp_grids=1.0, fee_rate=fee, base_price=float(df_t["open"].iloc[0]))
        wg = run_wallet_backtest(df_t, gcfg, initial_capital=cap, compound_mode=True, min_order_usd=100.0, sample_every=288)
        mult_g = wg.final_equity / cap
        sota["GeoGrid_2pct"] = {
            "Mult": mult_g,
            "CAGR%": ((max(1e-9, mult_g)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0,
            "AvgDD%": float("nan"),
            "MaxDD%": wg.max_drawdown_pct,
            "Calmar": wg.net_roi_pct / max(wg.max_drawdown_pct, 1e-6),
            "Liq": wg.liquidated,
        }

        bmap = eval_bedrock_4(df_t, paxg, tdy=365.0, cpd=288.0, fee=fee)
        merged = {**sota, **bmap}
        order = [
            "Buy_Hold", "GeoGrid_2pct", "SMA200_Faber", "TSMOM_MOP12", "VolManaged_MM17",
            "Shannon_50_50", "EG_Universal98", "SMA200_1.5x_Lev", "BEDROCK", "BEDROCK_MX",
            "SMA200_Faber_Au", "TSMOM_MOP12_Au", "VolManaged_MM17_Au", "Shannon_50_50_Au",
            "BEDROCK_Aurum", "BEDROCK_MAX",
        ]
        print(f"\n=== BTC 5m {tp_name} ({yrs:.2f}y) ===")
        tp_rows = []
        for sname in order:
            d = merged[sname]
            rec = {
                "Topology": tp_name,
                "Strategy": sname,
                "Mult": round(float(d["Mult"]), 4),
                "CAGR%": round(float(d["CAGR%"]), 2),
                "MaxDD%": round(float(d["MaxDD%"]), 2),
                "Calmar": round(float(d["Calmar"]), 2),
                "Liq": bool(d["Liq"]),
            }
            rows.append(rec)
            tp_rows.append(rec)
        disp = pd.DataFrame(tp_rows)
        print(disp[["Strategy", "Mult", "CAGR%", "MaxDD%", "Calmar", "Liq"]].to_string(index=False))

    df_btc = pd.DataFrame(rows)
    df_btc.to_csv(OUT_DIR / "btc_4topologies_sota_vs_bedrock.csv", index=False)

    # Cross-topology summary
    strats = list(dict.fromkeys(df_btc["Strategy"]))
    sum_rows = []
    for s in strats:
        sub = df_btc[df_btc["Strategy"] == s]
        ms = [float(sub[sub["Topology"].str.startswith(f"{k}.")]["Mult"].iloc[0]) for k in (1, 2, 3, 4)]
        geo4 = (max(1e-9, ms[0]) * max(1e-9, ms[1]) * max(1e-9, ms[2]) * max(1e-9, ms[3])) ** 0.25
        sum_rows.append({
            "Strategy": s,
            "P_Real": f"{ms[0]:.2f}x", "1/P_Inv": f"{ms[1]:.2f}x",
            "Mountain": f"{ms[2]:.2f}x", "Valley": f"{ms[3]:.2f}x",
            "GeoMean_4T": f"{geo4:.2f}x",
            "WorstMaxDD%": f"{sub['MaxDD%'].max():.1f}%",
            "Liq": int(sub["Liq"].sum()),
        })
    print(f"\n=== BTC 5m SOTA vs BEDROCK 4-TOPOLOGY SUMMARY [{time.perf_counter()-t0:.1f}s] ===")
    print(pd.DataFrame(sum_rows).to_string(index=False))


def run_all49_sota_showdown() -> None:
    t0 = time.perf_counter()
    assets, paxg_1d = load_all_49_assets()
    topos = [
        ("P_Real", lambda d: d),
        ("1/P_Inv", invert_ohlcv),
        ("Mtn(P->1/P)", stitch_mirror),
        ("Val(1/P->P)", make_valley_mirror),
    ]
    strats = [
        "Buy_Hold", "SMA200_Faber", "TSMOM_MOP12", "VolManaged_MM17",
        "Shannon_50_50", "EG_Universal98", "SMA200_1.5x_Lev", "BEDROCK", "BEDROCK_MX",
        "SMA200_Faber_Au", "TSMOM_MOP12_Au", "VolManaged_MM17_Au", "Shannon_50_50_Au",
        "BEDROCK_Aurum", "BEDROCK_MAX",
    ]
    raw_rows: list[dict] = []
    store = {tp[0]: {s: [] for s in strats} for tp in topos}

    for name, df, cat, tdy in assets:
        cat_fee = CATEGORY_FEE_RATES.get(cat, 0.0010)
        for tp_name, mk_fn in topos:
            df_t = mk_fn(df)
            sota = evaluate_sota_baselines(df_t, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=cat_fee, reserve_df=paxg_1d, reserve_trading_days_yr=365.0)
            bmap = eval_bedrock_4(df_t, paxg_1d, tdy=tdy, cpd=1.0, fee=cat_fee)
            merged = {**sota, **bmap}
            for s in strats:
                d = merged[s]
                store[tp_name][s].append(d)
                raw_rows.append({
                    "Asset": name, "Category": cat, "FeeRate": cat_fee, "Topology": tp_name, "Strategy": s,
                    "Mult": round(float(d["Mult"]), 4),
                    "CAGR%": round(float(d["CAGR%"]), 2),
                    "MaxDD%": round(float(d["MaxDD%"]), 2),
                    "Calmar": round(float(d["Calmar"]), 2),
                    "Liq": bool(d["Liq"]),
                })

    pd.DataFrame(raw_rows).to_csv(OUT_DIR / "assets_49_sota_vs_bedrock.csv", index=False)

    sum_rows = []
    print(f"\n=== ALL 49 ASSETS: SOTA BASELINES vs BEDROCK (196 BENCHMARKS) [{time.perf_counter()-t0:.1f}s] ===")
    print(f"{'Topology(49)':<14} {'Strategy':<17} {'GeoMean':>9} {'Median':>8} {'AvgDD':>7} {'Lose(<1x)':>10} {'>Hold':>8} {'Liq':>4}")
    for tp_name, _ in topos:
        h_arr = np.array([x["Mult"] for x in store[tp_name]["Buy_Hold"]])
        for s in strats:
            lst = store[tp_name][s]
            ms = np.array([max(1e-9, x["Mult"]) for x in lst])
            dds = np.array([x["MaxDD%"] for x in lst])
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            mdd = float(np.mean(dds))
            lose = int(np.sum(ms < 0.9999))
            beat = int(np.sum(ms > h_arr)) if s != "Buy_Hold" else 0
            liq = int(np.sum([bool(x["Liq"]) for x in lst]))
            sum_rows.append({
                "Topology": tp_name, "Strategy": s, "N": len(ms),
                "GeoMean": round(geo, 3), "Median": round(med, 3), "AvgMaxDD%": round(mdd, 2),
                "Lose(<1x)": lose, "BeatHold": beat, "Liq": liq,
            })
            print(f"{tp_name:<14} {s:<17} {geo:>8.2f}x {med:>7.2f}x {mdd:>6.1f}% {lose:>4}/{len(ms):<5} {beat:>3}/{len(ms):<4} {liq:>4}")

    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "assets_all49_sota_summary.csv", index=False)


if __name__ == "__main__":
    run_btc_5m_sota_showdown()
    run_all49_sota_showdown()
