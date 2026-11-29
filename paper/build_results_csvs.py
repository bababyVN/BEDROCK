"""Generate all reproducible CSV benchmark datasets for the BEDROCK paper under paper/results/."""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_rs_backtest
from run_all_mirrors_unified import stitch_mirror
from run_bedrock_10assets_4topos import eval_asset_topo
from run_bedrock_vs_all_btc_4topos import eval_topology
from run_future_20yr_mc_test import (
    _ohlcv_from_closes,
    gen_lost_decade_bear,
    gen_markov_regime_jump,
    gen_moderate_future,
    gen_ou_flat_chop,
    gen_shuffled_real_future,
    gen_zero_drift_rw,
)
from run_latency_slippage_stress import _run_sim_with_friction
from cvt_hk_engine import _extract_signals, prepare_cvt_features
from run_mountain_vs_valley_all49 import make_valley_mirror
from run_short_horizon_coldstart_audit import load_all_49_assets
from run_symmetry_audit import invert_ohlcv


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    btc = pd.read_parquet(data_dir / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(data_dir / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    # 1. BTC 4-Topology 15-Method Showdown CSV
    print("[1/4] Exporting btc_4topologies_showdown.csv ...")
    btc_rows: list[dict] = []
    btc_rows += eval_topology(btc, paxg, "1. REAL P (BTC 2017-2026)")
    btc_rows += eval_topology(invert_ohlcv(btc), paxg, "2. MIRROR 1/P (Inv BTC)")
    btc_rows += eval_topology(stitch_mirror(btc), paxg, "3. MOUNTAIN (P -> 1/P)")
    btc_rows += eval_topology(make_valley_mirror(btc), paxg, "4. VALLEY (1/P -> P)")
    pd.DataFrame(btc_rows).to_csv(OUT_DIR / "btc_4topologies_showdown.csv", index=False)

    # 2. All 49 Real Assets x 4 Topologies CSVs (individual + summary)
    print("[2/4] Exporting assets_49_4topologies.csv & assets_all49_grand_summary.csv ...")
    assets, paxg_1d = load_all_49_assets()
    topos = [
        ("P_Real", lambda d: d),
        ("1/P_Inv", invert_ohlcv),
        ("Mtn(P->1/P)", stitch_mirror),
        ("Val(1/P->P)", make_valley_mirror),
    ]
    strats = ["Hold", "SMA200", "Shannon50", "BEDROCK", "BEDROCK_MX", "BEDROCK_Aurum", "BEDROCK_MAX"]
    raw_49_rows: list[dict] = []
    store = {tp[0]: {s: [] for s in strats} for tp in topos}

    for name, df, cat, tdy in assets:
        for tp_name, mk_fn in topos:
            df_t = mk_fn(df)
            rmap = eval_asset_topo(df_t, paxg_1d, tdy)
            for s in strats:
                store[tp_name][s].append(rmap[s])
                raw_49_rows.append({
                    "Asset": name, "Category": cat, "Topology": tp_name, "Strategy": s,
                    "Mult": round(float(rmap[s]["Mult"]), 4),
                    "CAGR%": round(float(rmap[s]["CAGR%"]), 2),
                    "MaxDD%": round(float(rmap[s]["MaxDD%"]), 2),
                    "Calmar": round(float(rmap[s]["Calmar"]), 2),
                    "Liq": bool(rmap[s].get("Liq", False)),
                })
    pd.DataFrame(raw_49_rows).to_csv(OUT_DIR / "assets_49_all_4topologies.csv", index=False)

    grand_rows = []
    for tp_name, _ in topos:
        h_arr = np.array([x["Mult"] for x in store[tp_name]["Hold"]])
        for s in strats:
            lst = store[tp_name][s]
            ms = np.array([max(1e-9, x["Mult"]) for x in lst])
            dds = np.array([x["MaxDD%"] for x in lst])
            grand_rows.append({
                "Topology": tp_name, "Strategy": s, "N": len(ms),
                "GeoMean": round(float(np.exp(np.mean(np.log(ms)))), 3),
                "Median": round(float(np.median(ms)), 3),
                "AvgMaxDD%": round(float(np.mean(dds)), 2),
                "Lose(<1x)": int(np.sum(ms < 0.9999)),
                "BeatHold": int(np.sum(ms > h_arr)) if s != "Hold" else 0,
                "Liq": int(np.sum([bool(x.get("Liq", False)) for x in lst])),
            })
    pd.DataFrame(grand_rows).to_csv(OUT_DIR / "assets_all49_grand_summary.csv", index=False)

    # 3. Latency & Slippage Stress CSV (BTC 5m)
    print("[3/4] Exporting latency_slippage_stress_btc5m.csv ...")
    feat_btc = prepare_cvt_features(btc, trading_days_yr=365.0, enable_1h_osc=True)
    cfg_btc = BedrockConfig(enable_turbo=False, trading_days_yr=365.0, candles_per_day=288.0)
    sig_btc = _extract_signals(feat_btc, cfg_btc)
    cfg_mx = BedrockConfig(enable_turbo=True, trading_days_yr=365.0, candles_per_day=288.0)
    sig_mx = _extract_signals(feat_btc, cfg_mx)
    stress_rows = []
    for sname, d_b, f_s in [
        ("Base_2bps_0lag", 0, 0.0002),
        ("Taker_10bps", 0, 0.0010),
        ("Heavy_30bps", 0, 0.0030),
        ("Brutal_100bps", 0, 0.0100),
        ("Delay_+1h(12b)", 12, 0.0002),
        ("Delay_+1D(288b)", 288, 0.0002),
        ("Delay_+3D(864b)", 864, 0.0002),
        ("Worst_+1D+30bps", 288, 0.0030),
    ]:
        # Extract fee-aware signals matching fee_s for brutal fee scenarios
        c0 = BedrockConfig(enable_turbo=False, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=f_s)
        c1 = BedrockConfig(enable_turbo=True, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=f_s)
        st0 = _run_sim_with_friction(feat_btc, _extract_signals(feat_btc, c0) if f_s > 0.0002 else sig_btc, c0, d_b, f_s)
        st1 = _run_sim_with_friction(feat_btc, _extract_signals(feat_btc, c1) if f_s > 0.0002 else sig_mx, c1, d_b, f_s)
        stress_rows.append({"Scenario": sname, "DelayBars": d_b, "FeeRate": f_s, "BEDROCK_Mult": round(st0["Mult"], 2), "BEDROCK_DD%": round(st0["MaxDD%"], 1), "BEDROCK_Trades": st0["Trades"], "BEDROCK_MX_Mult": round(st1["Mult"], 2), "BEDROCK_MX_DD%": round(st1["MaxDD%"], 1), "BEDROCK_MX_Trades": st1["Trades"]})
    pd.DataFrame(stress_rows).to_csv(OUT_DIR / "latency_slippage_stress_btc5m.csv", index=False)

    # 4. 20-Year Unseen Future Monte Carlo Summary CSV (N=50 worlds per scenario)
    print("[4/4] Exporting future_20yr_montecarlo_summary.csv ...")
    rng = np.random.default_rng(2026)
    pools = []
    for sym in ["btcusdt", "ethusdt", "solusdt", "dogeusdt"]:
        d = pd.read_parquet(data_dir / f"{sym}_5m_full.parquet").sort_values("timestamp").set_index("timestamp")["close"].resample("1D").last().dropna()
        pools.append(np.log(d / d.shift(1)).dropna().to_numpy(float))

    n_days = 365 * 20
    cfg_0 = BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)
    cfg_mx_d = BedrockConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)
    cfg_au_d = BedrockConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)

    mc_rows = []
    for w_name, count, gen_fn in [
        ("1. ZeroDrift_RW (20y, mu=0%)", 50, lambda r: gen_zero_drift_rw(n_days, r)),
        ("2. Flat_OU_Chop (20y, range)", 50, lambda r: gen_ou_flat_chop(n_days, r)),
        ("3. Markov_BullBear+Jumps(20y)", 50, lambda r: gen_markov_regime_jump(n_days, r)),
        ("4. Lost_Decade_Bear (20y,-91%)", 50, lambda r: gen_lost_decade_bear(n_days, r)),
        ("5. Shuffled_Bootstrap (20y)", 50, lambda r: gen_shuffled_real_future(n_days, r, pools)),
        ("6. Moderate_Future (20y,+8%/y)", 50, lambda r: gen_moderate_future(n_days, r)),
    ]:
        hm_l, bm_l, mx_l, au_l = [], [], [], []
        hdd_l, bdd_l, mxdd_l, audd_l = [], [], [], []
        for _ in range(count):
            df_p = gen_fn(rng)
            lr_g = rng.normal(0.05 / 365.0, 0.16 / math.sqrt(365.0), size=n_days)
            df_g = _ohlcv_from_closes(100.0 * np.exp(np.cumsum(lr_g)), np.full(n_days, 0.16 / math.sqrt(365.0)), rng)
            cp = df_p["close"].to_numpy(float)
            pk = np.maximum.accumulate(cp)
            hm_l.append(float(cp[-1] / max(df_p["open"].iloc[0], 1e-12)) * 0.9998)
            hdd_l.append(float(np.max((pk - cp) / np.maximum(pk, 1e-12)) * 100.0))
            rb = run_bedrock_backtest(df_p, cfg_0)
            rmx = run_bedrock_backtest(df_p, cfg_mx_d)
            rau = run_bedrock_rs_backtest(df_p, df_g, cfg_au_d, reserve_trading_days_yr=365.0)
            bm_l.append(rb.multiplier); bdd_l.append(rb.max_dd_pct)
            mx_l.append(rmx.multiplier); mxdd_l.append(rmx.max_dd_pct)
            au_l.append(rau.multiplier); audd_l.append(rau.max_dd_pct)

        hm_arr = np.array(hm_l)
        for mname, ml, dl in [("Hold", hm_l, hdd_l), ("BEDROCK", bm_l, bdd_l), ("BEDROCK_MX", mx_l, mxdd_l), ("BEDROCK_Aurum", au_l, audd_l)]:
            arr = np.array(ml)
            mc_rows.append({
                "FutureRegime": w_name, "Model": mname, "N": count,
                "GeoMean": round(float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9))))), 3),
                "Median": round(float(np.median(arr)), 3),
                "P10": round(float(np.percentile(arr, 10)), 3),
                "P90": round(float(np.percentile(arr, 90)), 3),
                "AvgMaxDD%": round(float(np.mean(dl)), 1),
                "ProfitPct": round(100.0 * float(np.sum(arr >= 1.0)) / count, 1),
                "BeatHold": int(np.sum(arr > hm_arr)) if mname != "Hold" else 0,
            })
    pd.DataFrame(mc_rows).to_csv(OUT_DIR / "future_20yr_montecarlo_summary.csv", index=False)
    print(f"All paper CSV datasets exported cleanly to {OUT_DIR} in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
