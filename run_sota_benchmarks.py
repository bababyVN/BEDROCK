"""Canonical SOTA vs BEDROCK Benchmark Suite (4 Topologies: P, 1/P, Mountain P->1/P, Valley 1/P->P).

Addresses all fairness, accounting, and execution realism controls:
  1. Single-Asset USD-Cash baselines strictly vs USD-Cash BEDROCK / BEDROCK MX.
  2. Fair Gold-Reserve baselines (SMA200_Faber_Au, TSMOM_MOP12_Au, VolManaged_MM17_Au,
     Shannon_50_50_Au) vs BEDROCK Aurum / BEDROCK MAX, using TOPOLOGICALLY MATCHED Gold
     (inverted 1/PAXG on 1/P, stitched Mountain/Valley PAXG on Mtn/Val!).
  3. Realistic Per-Category Fee + Spread schedules (5 bps Equities/ETFs/Commodities,
     15 bps Crypto 1D, 30 bps Memes/NFT/Penny, 500 bps/side = 10% CS2 Skins -> Macro Gate).
  4. Both 4.0% Cash APY and 0.0% Cash APY ablations + BTC 5m Taker 10bps/30bps headlines.
  5. Complete CAGR%, Sharpe, Sortino, Calmar, MaxDD%, and Liquidation reporting.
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
from market_utils import (
    DATA_DIR,
    full_stats,
    invert_ohlcv,
    load_all_49_assets,
    make_valley_mirror,
    stitch_mirror,
    transform_gold_for_topology,
)
from sota_baselines import evaluate_sota_baselines
from stat_tests import (
    daily_returns_from_curve,
    hansen_spa_test,
    ledoit_wolf_sharpe_test,
    probabilistic_and_deflated_sharpe,
)

CATEGORY_FEE_RATES = {
    "Stock": 0.0005,      # 5 bps liquid equity commission + half-spread
    "Index": 0.0005,      # 5 bps liquid ETF
    "Bond": 0.0005,       # 5 bps liquid Treasury ETF
    "Commodity": 0.0005,  # 5 bps spot commodity ETF / token
    "Crypto": 0.0015,     # 15 bps spot crypto taker + impact
    "Meme": 0.0030,       # 30 bps meme coin taker + slippage
    "NFT_Web3": 0.0030,   # 30 bps token spread + slippage
    "PennyStock": 0.0030, # 30 bps small-cap / high-beta spread
    "CS2_Skin": 0.0500,   # 500 bps/side (10% round-trip marketplace fee -> triggers Macro Gate)
}


def eval_bedrock_4(
    df: pd.DataFrame,
    gold_df: pd.DataFrame,
    tdy: float,
    cpd: float,
    fee: float = 0.0002,
    cash_apy: float = 0.04,
) -> dict[str, dict]:
    use_1h = False  # Parsimonious canonical default (KERS_1H pruned via Ablation at >=10bps taker)
    cap = 1_000_000.0
    yrs = (pd.to_datetime(df["timestamp"].iloc[-1]) - pd.to_datetime(df["timestamp"].iloc[0])).total_seconds() / (365.25 * 86400.0)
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
            cash_earn_apy=cash_apy,
            trading_days_yr=tdy,
            candles_per_day=cpd,
            fee_rate=fee,
        )
        r = run_bedrock_rs_backtest(df, gold_df, cfg, reserve_trading_days_yr=365.0) if res_au else run_bedrock_backtest(df, cfg)
        fs = full_stats(r.equity_curve, cap, yrs, cpd=cpd, tdy=tdy)
        out[name] = {**fs, "Liq": bool(r.liquidated), "Curve": r.equity_curve}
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
    ablation_rows: list[dict] = []
    cap = 1_000_000.0
    order = [
        "Buy_Hold", "GeoGrid_2pct", "SMA200_Faber", "TSMOM_MOP12", "VolManaged_MM17",
        "Shannon_50_50", "EG_Universal98", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19",
        "SMA200_1.5x_Lev", "BEDROCK", "BEDROCK_MX",
        "SMA200_Faber_Au", "TSMOM_MOP12_Au", "VolManaged_MM17_Au", "Shannon_50_50_Au",
        "BEDROCK_Aurum", "BEDROCK_MAX",
    ]
    stat_rows: list[dict] = []

    # Run (fee, cash_apy) combinations on P_Real + full 4-topology on (10 bps Taker @ 4%, 10 bps @ 0%, 2 bps @ 4%)
    for scenario_tag, fee, cash_apy, full_4t in [
        ("Taker_10bps_4%APY", 0.0010, 0.04, True),
        ("Taker_10bps_0%APY", 0.0010, 0.00, True),
        ("Maker_2bps_4%APY", 0.0002, 0.04, True),
        ("Maker_2bps_0%APY", 0.0002, 0.00, False),
        ("Heavy_30bps_0%APY", 0.0030, 0.00, False),
    ]:
        t_list = topos if full_4t else [topos[0]]
        for tp_name, mk_fn in t_list:
            df_t = mk_fn(btc)
            gold_t = transform_gold_for_topology(btc, paxg, tp_name)
            yrs = (df_t["timestamp"].iloc[-1] - df_t["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            sota = evaluate_sota_baselines(df_t, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=fee, cash_apy=cash_apy, cap=cap, reserve_df=gold_t, reserve_trading_days_yr=365.0, return_curves=True)

            gcfg = GridConfig(name="GeoGrid_2pct", mode="percent", step=0.02, order_usd=20_000.0, tp_grids=1.0, fee_rate=fee, base_price=float(df_t["open"].iloc[0]))
            wg = run_wallet_backtest(df_t, gcfg, initial_capital=cap, compound_mode=True, min_order_usd=100.0, sample_every=288)
            mult_g = wg.final_equity / cap
            sota["GeoGrid_2pct"] = {
                "Mult": mult_g,
                "CAGR%": ((max(1e-9, mult_g)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0,
                "MaxDD%": wg.max_drawdown_pct,
                "Sharpe": float("nan"), "Sortino": float("nan"),
                "Calmar": wg.net_roi_pct / max(wg.max_drawdown_pct, 1e-6),
                "Liq": wg.liquidated,
            }

            bmap = eval_bedrock_4(df_t, gold_t, tdy=365.0, cpd=288.0, fee=fee, cash_apy=cash_apy)
            merged = {**sota, **bmap}
            if scenario_tag in ("Taker_10bps_4%APY", "Taker_10bps_0%APY"):
                r_b = daily_returns_from_curve(merged["BEDROCK"]["Curve"], 288.0)
                r_mx = daily_returns_from_curve(merged["BEDROCK_MX"]["Curve"], 288.0)
                r_comp = {
                    k: daily_returns_from_curve(merged[k]["Curve"], 288.0)
                    for k in ("Buy_Hold", "SMA200_Faber", "TSMOM_MOP12", "VolManaged_MM17", "Shannon_50_50", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19")
                }
                spa_b = hansen_spa_test(r_b, r_comp, n_boot=1000)
                for sk, r_s in [("BEDROCK", r_b), ("BEDROCK_MX", r_mx), *[(k, r_comp[k]) for k in ("Buy_Hold", "TSMOM_MOP12", "Shannon_50_50", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19")]]:
                    dsr = probabilistic_and_deflated_sharpe(r_s, tdy=365.0, sr_bench_ann=0.0, n_trials=25)
                    lw_vs_hold = ledoit_wolf_sharpe_test(r_s, r_comp["Buy_Hold"], tdy=365.0, n_boot=1000) if sk != "Buy_Hold" else {"dSR": 0.0, "z_lw": 0.0, "p_lw": 1.0}
                    lw_b_vs_s = ledoit_wolf_sharpe_test(r_b, r_s, tdy=365.0, n_boot=1000) if sk not in ("BEDROCK", "BEDROCK_MX") else {"dSR": 0.0, "z_lw": 0.0, "p_lw": 1.0}
                    stat_rows.append({
                        "Scenario": scenario_tag, "Topology": tp_name, "Strategy": sk,
                        "Sharpe": round(dsr["Sharpe"], 3), "PSR": round(dsr["PSR"], 4), "DSR_N25": round(dsr["DSR"], 4),
                        "dSR_vs_Hold": round(lw_vs_hold["dSR"], 3), "LW_p_vs_Hold": round(lw_vs_hold["p_lw"], 4),
                        "dSR_BEDROCK_vs_S": round(lw_b_vs_s["dSR"], 3), "LW_p_BEDROCK_vs_S": round(lw_b_vs_s["p_lw"], 4),
                        "SPA_p_comp_gt_BEDROCK": round(spa_b["SPA_p_comp_gt_target"], 4) if sk == "BEDROCK" else float("nan"),
                    })
            for sname in order:
                d = merged[sname]
                rec = {
                    "Scenario": scenario_tag, "FeeBps": round(fee * 10000, 1), "CashAPY%": round(cash_apy * 100, 1),
                    "Topology": tp_name, "Strategy": sname,
                    "Mult": round(float(d["Mult"]), 4),
                    "CAGR%": round(float(d["CAGR%"]), 2),
                    "MaxDD%": round(float(d["MaxDD%"]), 2),
                    "Sharpe": round(float(d["Sharpe"]), 2) if not np.isnan(d["Sharpe"]) else float("nan"),
                    "Sortino": round(float(d["Sortino"]), 2) if not np.isnan(d["Sortino"]) else float("nan"),
                    "Calmar": round(float(d["Calmar"]), 2),
                    "Liq": bool(d["Liq"]),
                }
                if scenario_tag == "Taker_10bps_4%APY":
                    rows.append(rec)
                ablation_rows.append(rec)

    pd.DataFrame(rows).to_csv(OUT_DIR / "btc_4topologies_sota_vs_bedrock.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "btc_5m_fee_cash_ablation.csv", index=False)
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(OUT_DIR / "statistical_significance_btc5m.csv", index=False)
    print("\n=== BTC 5m STATISTICAL SIGNIFICANCE (Ledoit-Wolf, DSR N=25, Hansen SPA) ===")
    print(df_stat[df_stat["Scenario"] == "Taker_10bps_0%APY"].to_string(index=False))

    # Print clean BTC 5m Taker 10bps (Realistic Headline) vs 0% APY summary
    df_all = pd.DataFrame(ablation_rows)
    for sc in ["Taker_10bps_4%APY", "Taker_10bps_0%APY", "Maker_2bps_4%APY"]:
        sub = df_all[(df_all["Scenario"] == sc)]
        print(f"\n=== BTC 5m 4-TOPOLOGY SUMMARY ({sc}) ===")
        piv_m = sub.pivot(index="Strategy", columns="Topology", values="Mult").reindex(order)
        piv_c = sub.pivot(index="Strategy", columns="Topology", values="CAGR%").reindex(order)
        piv_s = sub.pivot(index="Strategy", columns="Topology", values="Sharpe").reindex(order)
        for s in order:
            r_m, r_c, r_s = piv_m.loc[s], piv_c.loc[s], piv_s.loc[s]
            print(
                f"  {s:<18} | P={r_m.iloc[0]:>6.2f}x({r_c.iloc[0]:>5.1f}%,Sh={r_s.iloc[0]:>4.2f}) | "
                f"1/P={r_m.iloc[1]:>5.2f}x({r_c.iloc[1]:>5.1f}%) | Mtn={r_m.iloc[2]:>6.2f}x({r_c.iloc[2]:>5.1f}%) | Val={r_m.iloc[3]:>6.2f}x({r_c.iloc[3]:>5.1f}%)"
            )
    print(f"BTC 5m completed in {time.perf_counter() - t0:.1f}s")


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
        "Shannon_50_50", "EG_Universal98", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19",
        "SMA200_1.5x_Lev", "BEDROCK", "BEDROCK_MX",
        "SMA200_Faber_Au", "TSMOM_MOP12_Au", "VolManaged_MM17_Au", "Shannon_50_50_Au",
        "BEDROCK_Aurum", "BEDROCK_MAX",
    ]
    raw_rows: list[dict] = []
    sum_rows: list[dict] = []

    for cash_apy in (0.04, 0.00):
        store = {tp[0]: {s: [] for s in strats} for tp in topos}
        for name, df, cat, tdy in assets:
            cat_fee = CATEGORY_FEE_RATES.get(cat, 0.0015)
            for tp_name, mk_fn in topos:
                df_t = mk_fn(df)
                gold_t = transform_gold_for_topology(df, paxg_1d, tp_name)
                sota = evaluate_sota_baselines(df_t, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=cat_fee, cash_apy=cash_apy, reserve_df=gold_t, reserve_trading_days_yr=365.0)
                bmap = eval_bedrock_4(df_t, gold_t, tdy=tdy, cpd=1.0, fee=cat_fee, cash_apy=cash_apy)
                merged = {**sota, **bmap}
                for s in strats:
                    d = merged[s]
                    store[tp_name][s].append(d)
                    if cash_apy == 0.04:
                        raw_rows.append({
                            "Asset": name, "Category": cat, "FeeRate": cat_fee, "Topology": tp_name, "Strategy": s,
                            "Mult": round(float(d["Mult"]), 4),
                            "CAGR%": round(float(d["CAGR%"]), 2),
                            "MaxDD%": round(float(d["MaxDD%"]), 2),
                            "Sharpe": round(float(d["Sharpe"]), 2),
                            "Sortino": round(float(d["Sortino"]), 2),
                            "Calmar": round(float(d["Calmar"]), 2),
                            "Liq": bool(d["Liq"]),
                        })

        print(f"\n=== ALL 49 ASSETS ({int(round(cash_apy*100))}% Cash APY, Fees 5-500bps, Matched Gold) ===")
        for tp_name, _ in topos:
            h_arr = np.array([x["Mult"] for x in store[tp_name]["Buy_Hold"]])
            for s in strats:
                lst = store[tp_name][s]
                ms = np.array([max(1e-9, x["Mult"]) for x in lst])
                dds = np.array([x["MaxDD%"] for x in lst])
                cagrs = np.array([x["CAGR%"] for x in lst])
                shs = np.array([x["Sharpe"] for x in lst])
                geo = float(np.exp(np.mean(np.log(ms))))
                med = float(np.median(ms))
                mdd = float(np.mean(dds))
                med_cagr = float(np.median(cagrs))
                med_sh = float(np.median(shs))
                lose = int(np.sum(ms < 0.9999))
                beat = int(np.sum(ms > h_arr)) if s != "Buy_Hold" else 0
                liq = int(np.sum([bool(x["Liq"]) for x in lst]))
                sum_rows.append({
                    "CashAPY%": round(cash_apy * 100, 1), "Topology": tp_name, "Strategy": s, "N": len(ms),
                    "GeoMean": round(geo, 3), "Median": round(med, 3), "MedCAGR%": round(med_cagr, 2),
                    "MedSharpe": round(med_sh, 2), "AvgMaxDD%": round(mdd, 2),
                    "Lose(<1x)": lose, "BeatHold": beat, "Liq": liq,
                })
                if s in ("Buy_Hold", "TSMOM_MOP12", "Shannon_50_50", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19", "SMA200_1.5x_Lev", "BEDROCK", "BEDROCK_MX", "Shannon_50_50_Au", "BEDROCK_Aurum"):
                    print(f"  [{int(round(cash_apy*100))}%] {tp_name:<12} {s:<17} Geo={geo:>6.2f}x Med={med:>6.2f}x(CAGR {med_cagr:>5.1f}%,Sh {med_sh:>4.2f}) DD={mdd:>5.1f}% >H={beat:>2}/49 Liq={liq}")

    pd.DataFrame(raw_rows).to_csv(OUT_DIR / "assets_49_sota_vs_bedrock.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "assets_all49_sota_summary.csv", index=False)
    print(f"49-Asset suite finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    run_btc_5m_sota_showdown()
    run_all49_sota_showdown()
