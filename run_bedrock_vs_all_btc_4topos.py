"""Complete BTC 4-Topology Showdown:
  1) Real Time P      (BTCUSDT 5m 2017-2026)
  2) Mirror 1/P       (Inverted BTCUSDT 5m)
  3) Mountain P -> 1/P (Stitch Mirror 18.56y)
  4) Valley 1/P -> P  (Valley Mirror 18.56y)

Compares BTC Buy & Hold, Classic 2% Spot Grid, SMA200 Binary, Pure 50/50 Shannon,
all prior AutoTune/Math/Margin generations (V2 -> V4 -> Saucer -> Universal -> GU2 -> U123 -> Margin 1.5x),
and all 4 official BEDROCK variants (BEDROCK, BEDROCK MX, BEDROCK Aurum, BEDROCK MAX).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_rs_backtest
from grid_engine import GridConfig, run_wallet_backtest
from run_activation_and_saucer import _sim_transfer_test
from run_all_mirrors_unified import stitch_mirror
from run_alt_meme_stock_study import _sim_universal_flex
from run_grand_unified_cvt import _sim_grand_unified
from run_massive_realworld_audit import full_stats
from run_math_bounds_and_5upgrades import _sim_math_upgrade, prepare_u5_features
from run_math_v2_breakthrough import _sim_math_v2_engine
from run_mountain_vs_valley_all49 import make_valley_mirror
from run_spot_breakthrough_v4 import _sim_spot_v4, prepare_v4_features
from run_symmetry_audit import invert_ohlcv
from run_universal_autotune import _sim_universal_autotune

DATA_DIR = Path(__file__).resolve().parent / "data"


def _sim_sma200_binary(df: pd.DataFrame, cap: float = 1_000_000.0, fee: float = 0.0002) -> np.ndarray:
    """Strictly causal daily SMA200 100%/0% switch simulated cleanly bar-by-bar at open."""
    d_c = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    sma = d_c.rolling(200, min_periods=20).mean().bfill()
    sig_d = (d_c > sma).astype(float).shift(1).fillna(1.0)
    sig_d.index = sig_d.index.normalize()
    w = sig_d.reindex(df["timestamp"].dt.normalize()).ffill().bfill().fillna(1.0).to_numpy(float)

    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(c)
    eq = np.empty(n, float)
    usdt = cap
    qty = 0.0
    epc_cash = 0.04 / (365.0 * 288.0)
    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc_cash
        tw = w[i]
        tot = usdt + qty * o[i]
        if tw > 0.5 and qty * o[i] < 0.5 * tot and usdt > 25.0:
            nd = usdt
            qty += (nd * (1.0 - fee)) / o[i]
            usdt = 0.0
        elif tw < 0.5 and qty > 0.0:
            ex = qty * o[i]
            usdt += ex * (1.0 - fee)
            qty = 0.0
        eq[i] = max(0.0, usdt + qty * c[i])
    return eq


def eval_topology(df: pd.DataFrame, paxg: pd.DataFrame, title: str) -> list[dict]:
    t0 = time.perf_counter()
    cap = 1_000_000.0
    fee = 0.0002
    tdy = 365.0
    cy = 365.0 * 288.0
    yrs = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

    feat_u5 = prepare_u5_features(df, tdy)
    feat_v4 = prepare_v4_features(df)
    for col in ("p_bull", "p_chop", "p_bear"):
        feat_u5[col] = feat_v4[col].to_numpy(float)

    ts_ms = np.ascontiguousarray(feat_u5["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat_u5["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat_u5["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat_u5["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat_u5["close"].to_numpy(np.float64))

    tsc = np.ascontiguousarray(feat_u5["trend_score"].to_numpy(np.float64))
    tsm = np.ascontiguousarray(feat_u5["tsmom"].to_numpy(np.float64))
    v20 = np.ascontiguousarray(feat_u5["vol20_d"].to_numpy(np.float64))
    dsv = np.ascontiguousarray(feat_u5["down_semi"].to_numpy(np.float64))
    dsv_b = np.ascontiguousarray(feat_u5["dsv_base_ann"].to_numpy(np.float64))
    er2 = np.ascontiguousarray(feat_u5["er20"].to_numpy(np.float64))
    er3 = np.ascontiguousarray(feat_u5["er30"].to_numpy(np.float64))
    erb = np.ascontiguousarray(feat_u5["er_base"].to_numpy(np.float64))
    ci2 = np.ascontiguousarray(feat_u5["ci20"].to_numpy(np.float64))
    vr = np.ascontiguousarray(feat_u5["vr5"].to_numpy(np.float64))
    vrs = np.ascontiguousarray(feat_u5["vr_slow"].to_numpy(np.float64))
    asym = np.ascontiguousarray(feat_u5["asym_ratio"].to_numpy(np.float64))
    don = np.ascontiguousarray(feat_u5["don_pos"].to_numpy(np.float64))
    pb = np.ascontiguousarray(feat_u5["p_bull"].to_numpy(np.float64))
    pc = np.ascontiguousarray(feat_u5["p_chop"].to_numpy(np.float64))
    pbr = np.ascontiguousarray(feat_u5["p_bear"].to_numpy(np.float64))
    avs = np.ascontiguousarray(feat_u5["ann_vol_slow"].to_numpy(np.float64))
    sr = np.ascontiguousarray(feat_u5["spike_ratio"].to_numpy(np.float64))
    vsig = np.ascontiguousarray(feat_u5["vol_sig"].to_numpy(np.float64))
    gap_sh = np.ascontiguousarray(feat_u5["gap_share"].to_numpy(np.float64))
    tail_r = np.ascontiguousarray(feat_u5["tail_ratio"].to_numpy(np.float64))
    z200_d = np.ascontiguousarray(feat_u5["z200_d"].to_numpy(np.float64))
    kal_sig = np.ascontiguousarray(feat_u5["kal_sig"].to_numpy(np.float64))
    sr_long = np.ascontiguousarray(feat_u5["sr_long"].to_numpy(np.float64))
    tsc_bpv = np.ascontiguousarray(feat_u5["tsc_bpv"].to_numpy(np.float64))
    jump_sh = np.ascontiguousarray(feat_u5["jump_share"].to_numpy(np.float64))
    bpv_vol_d = np.ascontiguousarray(feat_u5["bpv_vol_d"].to_numpy(np.float64))
    dsv_bocpd = np.ascontiguousarray(feat_u5["dsv_bocpd"].to_numpy(np.float64))
    ir_trend = np.ascontiguousarray(feat_u5["ir_trend"].to_numpy(np.float64))
    kelly_tilt = np.ascontiguousarray(feat_u5["kelly_tilt"].to_numpy(np.float64))

    rows = []

    def _add(name: str, group: str, eq: np.ndarray, liq: bool = False) -> None:
        st = full_stats(eq, cap, yrs)
        rows.append({
            "Topo": title,
            "Strategy": name,
            "Group": group,
            "Mult": st["Mult"],
            "CAGR%": st["CAGR%"],
            "AvgDD%": st["AvgDD%"],
            "MaxDD%": st["MaxDD%"],
            "Calmar": st["Calmar"],
            "Liq": liq,
        })

    # 0. Buy & Hold
    bh = ((cap * (1.0 - fee)) / float(o[0])) * c
    _add("00_BTC_Buy_&_Hold", "Benchmark", bh)

    # 1. Classic 2% Geometric Spot Grid (finite $1M compounding wallet, order=$20k)
    gcfg = GridConfig(name="GeoGrid_2pct", mode="percent", step=0.02, order_usd=20_000.0, tp_grids=1.0, fee_rate=fee, base_price=float(o[0]))
    wg = run_wallet_backtest(df, gcfg, initial_capital=cap, compound_mode=True, min_order_usd=100.0, sample_every=288)
    rows.append({
        "Topo": title,
        "Strategy": "01_Classic_GeoGrid_2%",
        "Group": "Classic",
        "Mult": wg.final_equity / cap,
        "CAGR%": ((max(1e-9, wg.final_equity / cap)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0,
        "AvgDD%": float("nan"),
        "MaxDD%": wg.max_drawdown_pct,
        "Calmar": (wg.net_roi_pct) / max(wg.max_drawdown_pct, 1e-6),
        "Liq": wg.liquidated,
    })

    # 2. Classic SMA200 Binary Switch
    _add("02_SMA200_Binary", "Classic", _sim_sma200_binary(df, cap, fee))

    # 3. Pure 50/50 Shannon Rebalance
    _add("03_Pure_50_50_Shannon", "Classic", _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0, tdy, cy, fee, 0.04, cap))

    # 4..10 Prior Research Generations
    _add("04_V2_ERLock_Spot", "Prior_Gen", _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.00, 0.40, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, cap))
    _add("05_V4_Bayes_Limit", "Prior_Gen", _sim_spot_v4(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr, 0.50, 0.80, 0.020, 0.003, 0.25, True, 0.0015, fee, 0.04, cap))
    _add("06_Saucer_8Speed", "Prior_Gen", _sim_transfer_test(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don, 0, 0.35, True, 8, 0.80, fee, 0.04, cap))
    _add("07_Universal_Inf_CVT", "Prior_Gen", _sim_universal_autotune(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0.30, 0, fee, 0.04, cap))
    _add("08_Grand_Unified_v2", "Prior_Gen", _sim_grand_unified(o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, tdy, cy, fee, 0.04, cap))
    _add("09_U123_Clean", "Prior_Gen", _sim_math_upgrade(ts_ms, o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, gap_sh, tail_r, z200_d, kal_sig, sr_long, tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, 7, tdy, cy, fee, cap))

    em150 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.50, 0.50, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008, 0.000012, 0.04, fee, 1.10, cap)
    _add("10_Margin_V2_1.50x", "Prior_Margin", em150, liq=bool(em150[-1] < 100.0))

    # 11..14 Official BEDROCK Family
    r_b = run_bedrock_backtest(df, BedrockConfig(enable_turbo=False, enable_reserve_gold=False, fee_rate=fee))
    r_mx = run_bedrock_backtest(df, BedrockConfig(enable_turbo=True, enable_reserve_gold=False, fee_rate=fee))
    r_au = run_bedrock_rs_backtest(df, paxg, BedrockConfig(enable_turbo=False, enable_reserve_gold=True, fee_rate=fee))
    r_max = run_bedrock_rs_backtest(df, paxg, BedrockConfig(enable_turbo=True, enable_reserve_gold=True, fee_rate=fee))

    for nm, res in [("11_BEDROCK (0x)", r_b), ("12_BEDROCK MX (1.8x)", r_mx), ("13_BEDROCK Aurum (+Au)", r_au), ("14_BEDROCK MAX (Full)", r_max)]:
        rows.append({
            "Topo": title,
            "Strategy": nm,
            "Group": "BEDROCK",
            "Mult": res.multiplier,
            "CAGR%": res.cagr_pct,
            "AvgDD%": res.avg_dd_pct,
            "MaxDD%": res.max_dd_pct,
            "Calmar": res.calmar,
            "Liq": res.liquidated,
        })

    df_res = pd.DataFrame(rows)
    disp = df_res.copy()
    disp["Mult"] = disp["Mult"].map(lambda x: f"{x:7.2f}x")
    disp["CAGR%"] = disp["CAGR%"].map(lambda x: f"{x:+6.2f}%")
    disp["AvgDD%"] = disp["AvgDD%"].map(lambda x: "   n/a" if np.isnan(x) else f"{x:5.1f}%")
    disp["MaxDD%"] = disp["MaxDD%"].map(lambda x: f"{x:5.1f}%")
    disp["Calmar"] = disp["Calmar"].map(lambda x: f"{x:7.2f}")
    print(f"\n=== {title} ({yrs:.2f}y) [{time.perf_counter() - t0:.1f}s] ===")
    print(disp[["Strategy", "Group", "Mult", "CAGR%", "AvgDD%", "MaxDD%", "Calmar", "Liq"]].to_string(index=False))
    return rows


def main() -> None:
    t_all = time.perf_counter()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    # Run in the exact sequence requested by user: P -> 1/P -> (P -> 1/P) -> (1/P -> P)
    all_rows: list[dict] = []
    all_rows += eval_topology(btc, paxg, "1. REAL P (BTC 2017-2026)")
    all_rows += eval_topology(invert_ohlcv(btc), paxg, "2. MIRROR 1/P (Inv BTC)")
    all_rows += eval_topology(stitch_mirror(btc), paxg, "3. MOUNTAIN (P -> 1/P)")
    all_rows += eval_topology(make_valley_mirror(btc), paxg, "4. VALLEY (1/P -> P)")

    # Cross-topology summary pivot (Geometric Mean across all 4 BTC topologies!)
    df_all = pd.DataFrame(all_rows)
    strats = list(dict.fromkeys(df_all["Strategy"]))
    summary = []
    for s in strats:
        sub = df_all[df_all["Strategy"] == s]
        m_p = float(sub[sub["Topo"].str.startswith("1.")]["Mult"].iloc[0])
        m_inv = float(sub[sub["Topo"].str.startswith("2.")]["Mult"].iloc[0])
        m_mtn = float(sub[sub["Topo"].str.startswith("3.")]["Mult"].iloc[0])
        m_val = float(sub[sub["Topo"].str.startswith("4.")]["Mult"].iloc[0])
        geo4 = float((max(1e-9, m_p) * max(1e-9, m_inv) * max(1e-9, m_mtn) * max(1e-9, m_val)) ** 0.25)
        max_dd_w = float(sub["MaxDD%"].max())
        liq_any = bool(sub["Liq"].any())
        summary.append({
            "Strategy": s,
            "P_Real": f"{m_p:7.2f}x",
            "1/P_Inv": f"{m_inv:6.2f}x",
            "Mtn(P->1/P)": f"{m_mtn:7.2f}x",
            "Val(1/P->P)": f"{m_val:7.2f}x",
            "GeoMean_4Topo": f"{geo4:7.2f}x",
            "WorstMaxDD": f"{max_dd_w:5.1f}%",
            "Liq?": "YES" if liq_any else "0",
        })

    print(f"\n=== GRAND 4-TOPOLOGY BTC SUMMARY [{time.perf_counter() - t_all:.1f}s] ===")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
