"""Test Leland-Whalley-Wilmott Fee-Aware Rebalance Band across:
  1) 5m Crypto (BTC, ETH, SOL, DOGE, BTC_RS) at 10 bps, 30 bps, 100 bps
  2) All 98 Daily Benchmarks (49 Normal + 49 Mirrors) at 30 bps, 100 bps
  3) All 5 Real CS2 Skins at REAL Steam Market tax (7.5%/side = ~15% round-trip & 15%/side)

Compares Old Fixed Band (`fee_aware=False`) vs New Leland Fee-Aware Band (`fee_aware=True`).
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import CVTHKConfig, _extract_signals, _sim_cvt_unified, prepare_cvt_features
from run_massive_realworld_audit import full_stats
from run_short_horizon_coldstart_audit import load_all_49_assets
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def apply_leland_fee_band(
    tw_s: np.ndarray,
    eb: np.ndarray,
    sch: np.ndarray,
    pl: np.ndarray,
    bpv_vol_d: np.ndarray,
    fee_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vol-Normalized Leland Band + Macro Binary Hysteresis for extreme-tax markets (e.g. CS2 15%).

    1. At <= 2 bps: untouched.
    2. At 10-30 bps: tiny volatility-scaled floor (`2.5 * fee_rate`) so fast trend & KERS on SOL/DOGE aren't choked.
    3. At 30-200 bps (e.g. 100 bps DEX): Whalley-Wilmott band inversely scaled by daily diffusion vol.
    4. At >= 200 bps (e.g. CS2 Steam 7.5%/side = 15% round-trip): Discrete Macro All-In/All-Out Gate
       (suppresses all fractional rebalancing inside [0.15, 0.72], trading only confirmed macro flips).
    """
    n = len(eb)
    if fee_rate <= 0.0002:
        return tw_s, eb

    tw_out = tw_s.copy()
    eb_out = eb.copy()

    # Regime 4: Extreme tax (>= 2% per side, e.g. Steam CS2 7.5%/side) -> Discrete Binary Swing Gate
    if fee_rate >= 0.020:
        for i in range(n):
            if tw_out[i] >= 0.68 and (not sch[i]):
                tw_out[i] = 1.0
                eb_out[i] = 0.05
            elif tw_out[i] <= 0.18 or sch[i]:
                tw_out[i] = 0.0
                eb_out[i] = 0.05
            else:
                # Hold zone: ultra-wide band blocks fractional churning!
                eb_out[i] = 0.95
        return np.ascontiguousarray(tw_out), np.ascontiguousarray(eb_out)

    # Regime 2 & 3: CEX taker / DEX slippage (10 bps -> 199 bps)
    fee_ex_30 = max(0.0, fee_rate - 0.0030)
    for i in range(n):
        vol_rel = max(0.8, min(3.0, bpv_vol_d[i] / 0.020))
        floor_b = 2.5 * fee_rate
        ww_extra = (0.18 * (fee_ex_30 ** (1.0 / 3.0)) + 2.0 * fee_ex_30) / vol_rel if fee_ex_30 > 0.0 else 0.0

        tw_i = tw_out[i]
        edge_taper = 0.15 if tw_i < 0.06 else (0.30 if sch[i] else (0.40 if tw_i > 0.95 else 1.0))
        eb_out[i] = min(0.25, max(eb_out[i], floor_b * edge_taper) + ww_extra * edge_taper)
    return np.ascontiguousarray(tw_out), np.ascontiguousarray(eb_out)


def _sim_from_sigs(
    feat: pd.DataFrame,
    sigs: tuple,
    cfg: CVTHKConfig,
    fee_rate: float,
    fee_aware: bool,
    gold_pack: tuple | None = None,
    cap: float = 1_000_000.0,
) -> dict:
    ts_ms, o, tw_s, eb, sch, te, pl, d_rat = sigs
    bpv = np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float))
    if fee_aware:
        tw_use, eb_use = apply_leland_fee_band(tw_s, eb, sch, pl, bpv, fee_rate)
    else:
        tw_use, eb_use = tw_s, eb

    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c = np.ascontiguousarray(feat["close"].to_numpy(float))
    n = len(c)
    candles_yr = cfg.trading_days_yr * cfg.candles_per_day

    if gold_pack is not None:
        o_r, c_r, tw_r, eb_r, val_r = gold_pack
        if fee_aware:
            tw_r_use, eb_r_use = apply_leland_fee_band(tw_r, eb_r, np.zeros(len(tw_r), bool), np.full(len(tw_r), 0.5), np.full(len(tw_r), 0.015), fee_rate)
        else:
            tw_r_use, eb_r_use = tw_r, eb_r
        en_r = True
    else:
        dz = np.zeros(n, np.float64)
        o_r = c_r = tw_r_use = eb_r_use = dz
        val_r = np.zeros(n, np.bool_)
        en_r = False

    eq, _, _, liq, _, tr, fees = _sim_cvt_unified(
        ts_ms, o, h, l, c,
        tw_use, eb_use, sch, te, pl, d_rat,
        np.ascontiguousarray(feat["hk_raw"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["borrow_apy"].to_numpy(float)),
        en_r, o_r, c_r, tw_r_use, eb_r_use, val_r,
        cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
        cfg.cash_earn_apy / candles_yr, cfg.staking_apy / candles_yr, cfg.reserve_staking_apy / candles_yr,
        fee_rate, cfg.maint_ml, cap, 0,
    )
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    st = full_stats(eq, cap, yrs)
    st["Trades"] = int(tr)
    st["FeesUSD"] = float(fees)
    return st


def main() -> None:
    t0 = time.perf_counter()

    # ==========================================================
    # PART 1: 5m CRYPTO HIGH-FEE RECOVERY (10 / 30 / 100 bps)
    # ==========================================================
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat_paxg = prepare_cvt_features(paxg, trading_days_yr=365.0, enable_1h_osc=True)
    _, _, tw_g, eb_g, _, _, _, _ = _extract_signals(feat_paxg, CVTHKConfig(trading_days_yr=365.0, candles_per_day=288.0))
    g_sig_df = pd.DataFrame({
        "timestamp": feat_paxg["timestamp"],
        "o_r": feat_paxg["open"].to_numpy(float),
        "c_r": feat_paxg["close"].to_numpy(float),
        "tw_r": tw_g, "eb_r": eb_g,
    }).set_index("timestamp")
    g_start = feat_paxg["timestamp"].iloc[0]

    print("=== PART 1: 5m CRYPTO — OLD FIXED BAND vs NEW LELAND FEE-AWARE BAND ===")
    print(f"{'Asset':<15} {'Fee':<7} {'Hold':>7} {'Old_Band(DD/Tr)':>20} {'New_Leland(DD/Tr)':>22} {'Gain':>8}")
    cache_5m = {}
    for lbl, fname, stk, turbo, rs in [
        ("BTC_2017", "btcusdt_5m_full.parquet", 0.0, False, False),
        ("BTC_HK", "btcusdt_5m_full.parquet", 0.0, True, False),
        ("BTC_RS", "btcusdt_5m_full.parquet", 0.0, False, True),
        ("ETH_stETH", "ethusdt_5m_full.parquet", 0.035, False, False),
        ("SOL_Jito", "solusdt_5m_full.parquet", 0.065, False, False),
        ("DOGE", "dogeusdt_5m_full.parquet", 0.0, False, False),
    ]:
        if fname not in cache_5m:
            df = pd.read_parquet(DATA_DIR / fname).sort_values("timestamp").reset_index(drop=True)
            feat = prepare_cvt_features(df, trading_days_yr=365.0, enable_1h_osc=True, staking_apy=stk)
            cache_5m[fname] = (df, feat)
        else:
            df, feat = cache_5m[fname]
        cfg = CVTHKConfig(enable_turbo=turbo, enable_reserve_gold=rs, staking_apy=stk, trading_days_yr=365.0, candles_per_day=288.0)
        sigs = _extract_signals(feat, cfg)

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

        hold_m = float(df["close"].iloc[-1] / df["open"].iloc[0])
        for flbl, fee in [("10bps", 0.0010), ("30bps", 0.0030), ("100bps", 0.0100)]:
            s_old = _sim_from_sigs(feat, sigs, cfg, fee, False, g_pack)
            s_new = _sim_from_sigs(feat, sigs, cfg, fee, True, g_pack)
            gain = (s_new["Mult"] / max(s_old["Mult"], 1e-9) - 1.0) * 100.0
            print(
                f"{lbl:<15} {flbl:<7} {hold_m:>6.2f}x "
                f"{s_old['Mult']:>6.2f}x({s_old['MaxDD%']:>2.0f}%/{s_old['Trades']:>4}) "
                f"{s_new['Mult']:>7.2f}x({s_new['MaxDD%']:>2.0f}%/{s_new['Trades']:>4}) "
                f"{gain:>+6.1f}%"
            )

    # ==========================================================
    # PART 2: ALL 98 DAILY BENCHMARKS AT 30bps & 100bps
    # ==========================================================
    assets, _ = load_all_49_assets()
    print("\n=== PART 2: ALL 98 DAILY BENCHMARKS (30bps & 100bps) — OLD vs NEW LELAND ===")
    print(f"{'Group(N)':<16} {'Fee':<8} {'Variant':<12} {'GeoMean':>9} {'Median':>8} {'MeanDD':>8} {'Lose(<1x)':>10} {'>Hold':>8} {'Trades':>8}")
    for flbl, fee in [("30bps", 0.0030), ("100bps", 0.0100)]:
        h_n, h_m = [], []
        o_n, n_n, o_m, n_m = [], [], [], []
        for name, df, cat, tdy in assets:
            cfg_1d = CVTHKConfig(enable_turbo=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0)
            for ldf, hl, ol, nl in [(df, h_n, o_n, n_n), (invert_ohlcv(df), h_m, o_m, n_m)]:
                hl.append(float(ldf["close"].iloc[-1] / ldf["open"].iloc[0]) * (1.0 - fee))
                feat = prepare_cvt_features(ldf, trading_days_yr=tdy, enable_1h_osc=False)
                sigs = _extract_signals(feat, cfg_1d)
                ol.append(_sim_from_sigs(feat, sigs, cfg_1d, fee, False))
                nl.append(_sim_from_sigs(feat, sigs, cfg_1d, fee, True))
        for gname, hl, ol, nl in [("1.Normal(49)", h_n, o_n, n_n), ("2.Mirror(49)", h_m, o_m, n_m), ("ALL_98(98)", h_n + h_m, o_n + o_m, n_n + n_m)]:
            hm_arr = np.array(hl)
            for vname, lst in [("Old_Band", ol), ("New_Leland", nl)]:
                ms = np.array([max(1e-9, x["Mult"]) for x in lst])
                geo = float(np.exp(np.mean(np.log(ms))))
                med = float(np.median(ms))
                mdd = float(np.mean([x["MaxDD%"] for x in lst]))
                lose = int(np.sum(ms < 0.9999))
                beat = int(np.sum(ms > hm_arr))
                tr = float(np.mean([x["Trades"] for x in lst]))
                print(f"{gname:<16} {flbl:<8} {vname:<12} {geo:>8.2f}x {med:>7.2f}x {mdd:>7.1f}% {lose:>4}/{len(ms):<5} {beat:>3}/{len(ms):<4} {tr:>8.0f}")

    # ==========================================================
    # PART 3: REAL CS2 SKINS UNDER STEAM MARKET 15% TAX (7.5%/side)
    # ==========================================================
    print(f"\n=== PART 3: CS2 SKINS UNDER STEAM MARKET 15% ROUND-TRIP TAX (7.5%/side) [{time.perf_counter()-t0:.1f}s] ===")
    print(f"{'CS2 Skin':<18} {'Hold(net15%)':>13} {'Old_Band(Tr)':>18} {'New_Leland(Tr)':>20} {'Gain':>8}")
    cs2_assets = [a for a in assets if a[2] == "CS2_Skin"]
    for name, df, cat, tdy in cs2_assets:
        cfg_1d = CVTHKConfig(enable_turbo=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0)
        feat = prepare_cvt_features(df, trading_days_yr=tdy, enable_1h_osc=False)
        sigs = _extract_signals(feat, cfg_1d)
        # Hold buys once & pays 15% Steam exit tax at end
        hold_net = float(df["close"].iloc[-1] / df["open"].iloc[0]) * 0.85
        # Steam charges ~13.04% on sale (= 15% markup) -> ~7.5% symmetric per trade side
        s_old = _sim_from_sigs(feat, sigs, cfg_1d, 0.075, False)
        s_new = _sim_from_sigs(feat, sigs, cfg_1d, 0.075, True)
        gain = (s_new["Mult"] / max(s_old["Mult"], 1e-9) - 1.0) * 100.0
        print(
            f"{name:<18} {hold_net:>12.2f}x "
            f"{s_old['Mult']:>8.2f}x({s_old['Trades']:>3}) "
            f"{s_new['Mult']:>9.2f}x({s_new['Trades']:>3}) "
            f"{gain:>+7.1f}%"
        )


if __name__ == "__main__":
    main()
