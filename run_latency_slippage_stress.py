"""Stress Test: Signal/Oracle Latency + Slippage/Fee Friction across 5m Intraday & 98 Daily Benchmarks.

Tests real-world execution degradations on official AutoTune CVT-H / CVT-HK / CVT-H RS:
  1. Fee + Slippage per side: 2 bps (baseline) -> 10 bps (taker) -> 30 bps (heavy) -> 100 bps (brutal 1%/side)
  2. Extra Information/Execution Delay beyond strict 1-day causal shift:
       +1h (5m), +1 extra Day, +3 extra Days, +7 extra Days!
  3. Combined Worst-Case: +1 extra Day delay AND 30 bps per-side slippage+fee simultaneously.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import CVTHKConfig, _extract_signals, _sim_cvt_unified, prepare_cvt_features
from run_all_mirrors_unified import stitch_mirror
from run_massive_realworld_audit import full_stats
from run_short_horizon_coldstart_audit import load_all_49_assets
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def _shift_arr(arr: np.ndarray, k: int, fill_val: float | bool) -> np.ndarray:
    if k <= 0:
        return arr
    out = np.empty_like(arr)
    n = len(arr)
    kk = min(k, n)
    out[:kk] = fill_val
    if kk < n:
        out[kk:] = arr[:-kk]
    return np.ascontiguousarray(out)


def _run_sim_with_friction(
    feat_p: pd.DataFrame,
    sig_p: tuple,
    cfg: CVTHKConfig,
    delay_bars: int,
    fee_slip: float,
    gold_pack: tuple | None = None,
    cap: float = 1_000_000.0,
) -> dict:
    ts_ms, o, tw_s, eb, sch, te, pl, d_rat = sig_p
    h = np.ascontiguousarray(feat_p["high"].to_numpy(float))
    l = np.ascontiguousarray(feat_p["low"].to_numpy(float))
    c = np.ascontiguousarray(feat_p["close"].to_numpy(float))
    n = len(c)

    tw_d = _shift_arr(tw_s, delay_bars, 0.0)
    eb_d = _shift_arr(eb, delay_bars, 0.02)
    sch_d = _shift_arr(sch, delay_bars, False)
    te_d = _shift_arr(te, delay_bars, 0.0)
    pl_d = _shift_arr(pl, delay_bars, 0.5)
    dr_d = _shift_arr(d_rat, delay_bars, 1.0)
    hk_d = _shift_arr(np.ascontiguousarray(feat_p["hk_raw"].to_numpy(float)), delay_bars, 0.0)
    kal_d = _shift_arr(np.ascontiguousarray(feat_p["kal_sig"].to_numpy(float)), delay_bars, 0.0)
    jsh_d = _shift_arr(np.ascontiguousarray(feat_p["jump_share"].to_numpy(float)), delay_bars, 0.0)
    bap_d = np.ascontiguousarray(feat_p["borrow_apy"].to_numpy(float))

    candles_yr = cfg.trading_days_yr * cfg.candles_per_day
    if gold_pack is not None:
        o_r, c_r, tw_r, eb_r, val_r = gold_pack
        tw_rd = _shift_arr(tw_r, delay_bars, 0.0)
        eb_rd = _shift_arr(eb_r, delay_bars, 0.02)
        en_r = True
    else:
        dz = np.zeros(n, np.float64)
        o_r = c_r = tw_rd = eb_rd = dz
        val_r = np.zeros(n, np.bool_)
        en_r = False

    eq, _, _, liq, max_l, tr, fees = _sim_cvt_unified(
        ts_ms, o, h, l, c,
        tw_d, eb_d, sch_d, te_d, pl_d, dr_d,
        hk_d, kal_d, jsh_d, bap_d,
        en_r, o_r, c_r, tw_rd, eb_rd, val_r,
        cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
        cfg.cash_earn_apy / candles_yr, cfg.staking_apy / candles_yr, cfg.reserve_staking_apy / candles_yr,
        fee_slip, cfg.maint_ml, cap, 0,
    )
    yrs = (feat_p["timestamp"].iloc[-1] - feat_p["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    st = full_stats(eq, cap, yrs)
    st["Trades"] = int(tr)
    st["Fees%"] = 100.0 * float(fees) / max(float(eq[-1]), 1.0)
    st["Liq"] = bool(liq)
    return st


def main() -> None:
    t0 = time.perf_counter()

    # ==========================================================
    # PART 1: 5m INTRADAY STRESS TEST (BTC, ETH, SOL, DOGE, RS)
    # ==========================================================
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat_paxg = prepare_cvt_features(paxg, trading_days_yr=365.0, enable_1h_osc=True)
    _, _, tw_g, eb_g, _, _, _, _ = _extract_signals(feat_paxg, CVTHKConfig(trading_days_yr=365.0, candles_per_day=288.0))
    g_sig_df = pd.DataFrame({
        "timestamp": feat_paxg["timestamp"],
        "o_r": feat_paxg["open"].to_numpy(float),
        "c_r": feat_paxg["close"].to_numpy(float),
        "tw_r": tw_g,
        "eb_r": eb_g,
    }).set_index("timestamp")
    g_start = feat_paxg["timestamp"].iloc[0]

    intraday_specs = [
        ("BTC_2017-2026", "btcusdt_5m_full.parquet", 0.0, False, False),
        ("BTC_HK_Turbo", "btcusdt_5m_full.parquet", 0.0, True, False),
        ("BTC_H_RS_Gold", "btcusdt_5m_full.parquet", 0.0, False, True),
        ("ETH_stETH", "ethusdt_5m_full.parquet", 0.035, False, False),
        ("SOL_Jito", "solusdt_5m_full.parquet", 0.065, False, False),
        ("DOGE", "dogeusdt_5m_full.parquet", 0.0, False, False),
    ]

    scenarios_5m = [
        ("Base_2bps_0lag", 0, 0.0002),
        ("Taker_10bps", 0, 0.0010),
        ("Heavy_30bps", 0, 0.0030),
        ("Brutal_100bps", 0, 0.0100),
        ("Delay_+1h(12b)", 12, 0.0002),
        ("Delay_+1D(288b)", 288, 0.0002),
        ("Delay_+3D(864b)", 864, 0.0002),
        ("Worst_+1D+30bps", 288, 0.0030),
    ]

    print("=== PART 1: 5m INTRADAY LATENCY & SLIPPAGE STRESS (BTC / ETH / SOL / DOGE) ===")
    cache_5m = {}
    rows_5m = []
    for lbl, fname, stk, turbo, rs in intraday_specs:
        if fname not in cache_5m:
            df = pd.read_parquet(DATA_DIR / fname).sort_values("timestamp").reset_index(drop=True)
            feat = prepare_cvt_features(df, trading_days_yr=365.0, enable_1h_osc=True, staking_apy=stk)
            cache_5m[fname] = (df, feat)
        else:
            df, feat = cache_5m[fname]
        cfg = CVTHKConfig(enable_turbo=turbo, enable_reserve_gold=rs, staking_apy=stk, trading_days_yr=365.0, candles_per_day=288.0)
        sig_p = _extract_signals(feat, cfg)

        g_pack = None
        if rs:
            p_idx = feat["timestamp"]
            aligned = g_sig_df.reindex(p_idx, method="ffill")
            vmask = (p_idx >= g_start) & aligned["c_r"].notna().to_numpy()
            g_pack = (
                np.ascontiguousarray(aligned["o_r"].fillna(1.0).to_numpy(float)),
                np.ascontiguousarray(aligned["c_r"].fillna(1.0).to_numpy(float)),
                np.ascontiguousarray(aligned["tw_r"].fillna(0.0).to_numpy(float)),
                np.ascontiguousarray(aligned["eb_r"].fillna(0.005).to_numpy(float)),
                np.ascontiguousarray(vmask.to_numpy(bool)),
            )

        bh = ((1_000_000.0 * 0.9998) / float(df["open"].iloc[0])) * df["close"].to_numpy(float)
        hold_m = float(bh[-1] / 1_000_000.0)
        row = {"Asset": lbl, "Hold": f"{hold_m:.2f}x"}
        for sname, d_b, f_s in scenarios_5m:
            st = _run_sim_with_friction(feat, sig_p, cfg, d_b, f_s, g_pack)
            assert not st["Liq"], f"LIQUIDATED under {lbl} {sname}!"
            row[sname] = f"{st['Mult']:.2f}x({st['MaxDD%']:.0f}%)"
        rows_5m.append(row)

    print(pd.DataFrame(rows_5m).to_string(index=False))

    # Print trade count comparison on BTC_2017-2026 to see band behavior
    _, feat_btc = cache_5m["btcusdt_5m_full.parquet"]
    cfg_btc = CVTHKConfig(enable_turbo=False, trading_days_yr=365.0, candles_per_day=288.0)
    sig_btc = _extract_signals(feat_btc, cfg_btc)
    print("\nBTC_2017-2026 Friction Breakdown (Trades & MaxDD & Mult):")
    for sname, d_b, f_s in scenarios_5m:
        st = _run_sim_with_friction(feat_btc, sig_btc, cfg_btc, d_b, f_s)
        print(f"  {sname:<18}: Mult={st['Mult']:>6.2f}x  CAGR={st['CAGR%']:>+6.2f}%  MaxDD={st['MaxDD%']:>4.1f}%  Trades={st['Trades']:>5}")

    # ==========================================================
    # PART 2: ALL 98 DAILY BENCHMARKS (49 NORMAL + 49 MIRROR 1/P)
    # ==========================================================
    assets, _ = load_all_49_assets()
    scenarios_1d = [
        ("Base_2bps_0lag", 0, 0.0002),
        ("Heavy_30bps", 0, 0.0030),
        ("Brutal_100bps", 0, 0.0100),
        ("Delay_+1D_extra", 1, 0.0002),
        ("Delay_+3D_extra", 3, 0.0002),
        ("Delay_+7D_extra", 7, 0.0002),
        ("Worst_+1D+30bps", 1, 0.0030),
    ]

    norm_res = {s[0]: [] for s in scenarios_1d}
    mirr_res = {s[0]: [] for s in scenarios_1d}
    hold_n, hold_m = [], []

    for name, df, cat, tdy in assets:
        cfg_1d = CVTHKConfig(enable_turbo=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0)
        for label_df, h_list, store in [(df, hold_n, norm_res), (invert_ohlcv(df), hold_m, mirr_res)]:
            yrs = (label_df["timestamp"].iloc[-1] - label_df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            bh = ((1_000_000.0 * 0.9998) / float(label_df["open"].iloc[0])) * label_df["close"].to_numpy(float)
            h_list.append(full_stats(bh, 1_000_000.0, yrs))
            feat = prepare_cvt_features(label_df, trading_days_yr=tdy, enable_1h_osc=False)
            sig = _extract_signals(feat, cfg_1d)
            for sname, d_b, f_s in scenarios_1d:
                store[sname].append(_run_sim_with_friction(feat, sig, cfg_1d, d_b, f_s))

    print(f"\n=== PART 2: ALL 98 DAILY BENCHMARKS (49 NORMAL + 49 MIRRORS) [{time.perf_counter() - t0:.2f}s] ===")
    print(f"{'Group(N)':<18} {'Scenario':<18} {'GeoMean':>9} {'Median':>8} {'MeanDD':>8} {'Lose(<1x)':>10} {'>Hold':>8} {'Trades':>8}")
    for gname, h_list, store in [("1.Normal(49)", hold_n, norm_res), ("2.Mirror(49)", hold_m, mirr_res), ("ALL_98(98)", hold_n + hold_m, {k: norm_res[k] + mirr_res[k] for k in norm_res})]:
        hm_arr = np.array([x["Mult"] for x in h_list])
        geo_h = float(np.exp(np.mean(np.log(np.maximum(hm_arr, 1e-9)))))
        med_h = float(np.median(hm_arr))
        mdd_h = float(np.mean([x["MaxDD%"] for x in h_list]))
        lose_h = int(np.sum(hm_arr < 0.9999))
        print(f"{gname:<18} {'Hold':<18} {geo_h:>8.2f}x {med_h:>7.2f}x {mdd_h:>7.1f}% {lose_h:>4}/{len(hm_arr):<5} {'-':>8} {'1':>8}")
        for sname, _, _ in scenarios_1d:
            lst = store[sname]
            ms = np.array([max(1e-9, x["Mult"]) for x in lst])
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            mdd = float(np.mean([x["MaxDD%"] for x in lst]))
            lose = int(np.sum(ms < 0.9999))
            beat = int(np.sum(ms > hm_arr))
            tr = float(np.mean([x["Trades"] for x in lst]))
            print(f"{gname:<18} {sname:<18} {geo:>8.2f}x {med:>7.2f}x {mdd:>7.1f}% {lose:>4}/{len(ms):<5} {beat:>3}/{len(ms):<4} {tr:>8.0f}")


if __name__ == "__main__":
    main()
