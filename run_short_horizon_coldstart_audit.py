"""Apples-to-apples Audit: 1-3 Month Short Horizon & Cold-Start Warmup Risk across 49 Real Assets.

Evaluates the EXACT SAME random 15d, 30d, 60d, 90d market windows under TWO modes:
1. COLD-START (0 days prior history): slice `df.iloc[s:s+days]` passed directly into `prepare_cvt_features`.
2. WARM-START (>200 days prior history): features & signals precomputed on full series, sliced at `[s:s+days]`.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import (
    CVTHKConfig,
    _extract_signals,
    _sim_cvt_unified,
    compute_live_allocation,
    prepare_cvt_features,
    run_cvt_backtest,
    run_cvt_rs_backtest,
)
from market_utils import load_all_49_assets


def _max_dd_pct(eq: np.ndarray) -> float:
    peak = np.maximum.accumulate(eq)
    dd = np.maximum(0.0, (peak - eq) / np.maximum(peak, 1e-9))
    return float(np.max(dd) * 100.0)


def _sim_warm_slice(
    cache_item: dict,
    gold_item: dict | None,
    s: int,
    days: int,
    cfg: CVTHKConfig,
) -> tuple[float, float]:
    e = s + days
    ts_ms = np.ascontiguousarray(cache_item["ts_ms"][s:e])
    o = np.ascontiguousarray(cache_item["o"][s:e])
    h = np.ascontiguousarray(cache_item["h"][s:e])
    l = np.ascontiguousarray(cache_item["l"][s:e])
    c = np.ascontiguousarray(cache_item["c"][s:e])
    tw_s = np.ascontiguousarray(cache_item["tw_s"][s:e])
    eb = np.ascontiguousarray(cache_item["eb"][s:e])
    sch = np.ascontiguousarray(cache_item["sch"][s:e])
    te = np.ascontiguousarray(cache_item["te"][s:e])
    pl = np.ascontiguousarray(cache_item["pl"][s:e])
    d_rat = np.ascontiguousarray(cache_item["d_rat"][s:e])
    hk_raw = np.ascontiguousarray(cache_item["hk_raw"][s:e])
    kal_sig = np.ascontiguousarray(cache_item["kal_sig"][s:e])
    jsh = np.ascontiguousarray(cache_item["jsh"][s:e])
    b_apy = np.ascontiguousarray(cache_item["b_apy"][s:e])

    n = len(c)
    candles_yr = cfg.trading_days_yr * cfg.candles_per_day
    cap = 1_000_000.0

    if cfg.enable_reserve_gold and gold_item is not None:
        r_idx = cache_item["ts"]
        p_idx = r_idx.iloc[s:e]
        r_start = gold_item["r_start"]
        aligned = gold_item["sig_df"].reindex(p_idx, method="ffill")
        valid_mask = (p_idx >= r_start) & aligned["c_r"].notna().to_numpy()
        eq, _, _, _, _, _, _ = _sim_cvt_unified(
            ts_ms, o, h, l, c, tw_s, eb, sch, te, pl, d_rat,
            hk_raw, kal_sig, jsh, b_apy,
            True,
            np.ascontiguousarray(aligned["o_r"].fillna(1.0).to_numpy(float)),
            np.ascontiguousarray(aligned["c_r"].fillna(1.0).to_numpy(float)),
            np.ascontiguousarray(aligned["tw_r"].fillna(0.0).to_numpy(float)),
            np.ascontiguousarray(aligned["eb_r"].fillna(0.005).to_numpy(float)),
            np.ascontiguousarray(valid_mask.to_numpy(bool)),
            cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
            cfg.cash_earn_apy / candles_yr, cfg.staking_apy / candles_yr, cfg.reserve_staking_apy / candles_yr,
            cfg.fee_rate, cfg.maint_ml, cap,
        )
    else:
        dz = np.zeros(n, np.float64)
        df_b = np.zeros(n, np.bool_)
        eq, _, _, _, _, _, _ = _sim_cvt_unified(
            ts_ms, o, h, l, c, tw_s, eb, sch, te, pl, d_rat,
            hk_raw, kal_sig, jsh, b_apy,
            False, dz, dz, dz, dz, df_b,
            cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
            cfg.cash_earn_apy / candles_yr, cfg.staking_apy / candles_yr, 0.0,
            cfg.fee_rate, cfg.maint_ml, cap,
        )
    return float(eq[-1] / cap), _max_dd_pct(eq)


def _print_row(label: str, mname: str, mlist: list[float], dlist: list[float], hm_arr: np.ndarray) -> None:
    arr = np.array(mlist, dtype=float)
    geo = float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9)))))
    med = float(np.median(arr))
    p05 = float(np.percentile(arr, 5))
    mn = float(np.min(arr))
    lose = int(np.sum(arr < 0.9999))
    lose_pct = 100.0 * lose / len(arr)
    beat = int(np.sum(arr >= hm_arr - 1e-6))
    beat_pct = 100.0 * beat / len(arr)
    mdd = float(np.mean(dlist)) if mname != "Hold" else 0.0
    print(f"{label:<10} {mname:<10} {len(arr):>5} {geo:>8.3f}x {med:>7.3f}x {p05:>7.3f}x {mn:>7.3f}x {lose:>4}/{len(arr):<3}({lose_pct:>4.1f}%) {beat:>4}/{len(arr):<3}({beat_pct:>4.1f}%) {mdd:>6.1f}%")


def main() -> None:
    t0 = time.perf_counter()
    assets, gold_df = load_all_49_assets()
    print(f"Loaded {len(assets)} assets")

    btc_df = [u[1] for u in assets if u[0] == "BTC"][0]
    print("\n=== SANITY CHECK: ULTRA-SHORT HISTORY (2 -> 180 NGAY DAU TIEN) ===")
    for k in [2, 5, 10, 19, 20, 30, 60, 90, 180]:
        sub = btc_df.iloc[:k].reset_index(drop=True)
        alloc = compute_live_allocation(sub, CVTHKConfig(enable_turbo=True, enable_1h_osc=False, trading_days_yr=365.0))
        print(f"  n_days={k:>3}: regime={alloc['regime']:<12} w_prim={alloc['w_primary']:.3f} hk_raw={alloc['half_kelly_raw']:.3f} te={alloc['trend_te']:.3f}")

    # Precompute WARM cache once
    feat_g = prepare_cvt_features(gold_df, trading_days_yr=365.0, enable_1h_osc=False)
    _, _, tw_r, ebr, _, _, _, _ = _extract_signals(feat_g, CVTHKConfig(enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0))
    gold_item = {
        "r_start": feat_g["timestamp"].iloc[0],
        "sig_df": pd.DataFrame({
            "timestamp": feat_g["timestamp"],
            "o_r": feat_g["open"].to_numpy(float),
            "c_r": feat_g["close"].to_numpy(float),
            "tw_r": tw_r,
            "eb_r": ebr,
        }).set_index("timestamp"),
    }

    warm_cache = {}
    for name, df, cat, td in assets:
        feat = prepare_cvt_features(df, trading_days_yr=td, enable_1h_osc=False)
        cfg = CVTHKConfig(enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0)
        ts_ms, o, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat, cfg)
        warm_cache[name] = {
            "df_norm": feat,
            "ts": feat["timestamp"],
            "ts_ms": ts_ms, "o": o,
            "h": np.ascontiguousarray(feat["high"].to_numpy(float)),
            "l": np.ascontiguousarray(feat["low"].to_numpy(float)),
            "c": np.ascontiguousarray(feat["close"].to_numpy(float)),
            "tw_s": tw_s, "eb": eb, "sch": sch, "te": te, "pl": pl, "d_rat": d_rat,
            "hk_raw": feat["hk_raw"].to_numpy(float),
            "kal_sig": feat["kal_sig"].to_numpy(float),
            "jsh": feat["jump_share"].to_numpy(float),
            "b_apy": feat["borrow_apy"].to_numpy(float),
            "td": td,
        }

    # Build IDENTICAL random slices for Cold vs Warm across all 49 assets
    rng = np.random.default_rng(42)
    horizons = [("15d", 15), ("1m (30d)", 30), ("2m (60d)", 60), ("3m (90d)", 90)]
    slices: dict[str, list[tuple[str, int, int, float]]] = {}
    for label, days in horizons:
        ep = []
        for name, _, _, td in assets:
            n = len(warm_cache[name]["c"])
            start_lo = 200 if n > days + 210 else min(60, max(0, n - days - 1))
            if n - days <= start_lo:
                continue
            for s in rng.integers(start_lo, n - days, size=3):
                ep.append((name, int(s), days, td))
        slices[label] = ep

    print("\n=== TEST A: COLD-START (0 NGAY LICH SU TRUOC DO - CUNG TAP KHUC THOI GIAN) ===")
    print(f"{'Horizon':<10} {'Mode':<10} {'N':>5} {'GeoMean':>9} {'Median':>8} {'P05':>8} {'Min':>8} {'Lose(<1x)':>14} {'>=Hold':>14} {'AvgDD':>7}")
    for label, _ in horizons:
        hold_m, cvth_m, hk_m, rs_m = [], [], [], []
        cvth_dd, hk_dd, rs_dd = [], [], []
        for name, s, days, td in slices[label]:
            df_full = warm_cache[name]["df_norm"]
            sub = df_full[["timestamp", "open", "high", "low", "close"]].iloc[s : s + days].reset_index(drop=True)
            t_min, t_max = sub["timestamp"].min(), sub["timestamp"].max()
            g_sub = gold_df[(gold_df["timestamp"] >= t_min) & (gold_df["timestamp"] <= t_max)].reset_index(drop=True)

            p0, p1 = float(sub["open"].iloc[0]), float(sub["close"].iloc[-1])
            hold_m.append(p1 / max(p0, 1e-12))

            r_h = run_cvt_backtest(sub, CVTHKConfig(enable_turbo=False, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))
            r_hk = run_cvt_backtest(sub, CVTHKConfig(enable_turbo=True, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))
            cvth_m.append(r_h.multiplier); cvth_dd.append(r_h.max_dd_pct)
            hk_m.append(r_hk.multiplier); hk_dd.append(r_hk.max_dd_pct)

            if len(g_sub) >= max(5, days // 2):
                r_rs = run_cvt_rs_backtest(sub, g_sub, CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))
                rs_m.append(r_rs.multiplier); rs_dd.append(r_rs.max_dd_pct)
            else:
                rs_m.append(r_h.multiplier); rs_dd.append(r_h.max_dd_pct)

        hm_arr = np.array(hold_m, dtype=float)
        for mname, mlist, dlist in [("Hold", hold_m, [0.0]), ("CVT-H", cvth_m, cvth_dd), ("CVT-HK", hk_m, hk_dd), ("CVT-H RS", rs_m, rs_dd)]:
            _print_row(label, mname, mlist, dlist, hm_arr)

    print("\n=== TEST B: WARM-START (DA DU >200 NGAY WARMUP - TREN CHINH CUNG CAC KHUC DO) ===")
    print(f"{'Horizon':<10} {'Mode':<10} {'N':>5} {'GeoMean':>9} {'Median':>8} {'P05':>8} {'Min':>8} {'Lose(<1x)':>14} {'>=Hold':>14} {'AvgDD':>7}")
    for label, _ in horizons:
        hold_m, cvth_m, hk_m, rs_m = [], [], [], []
        cvth_dd, hk_dd, rs_dd = [], [], []
        for name, s, days, td in slices[label]:
            ci = warm_cache[name]
            hold_m.append(float(ci["c"][s + days - 1] / max(ci["o"][s], 1e-12)))

            m_h, d_h = _sim_warm_slice(ci, None, s, days, CVTHKConfig(enable_turbo=False, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))
            m_hk, d_hk = _sim_warm_slice(ci, None, s, days, CVTHKConfig(enable_turbo=True, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))
            m_rs, d_rs = _sim_warm_slice(ci, gold_item, s, days, CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=td, candles_per_day=1.0))

            cvth_m.append(m_h); cvth_dd.append(d_h)
            hk_m.append(m_hk); hk_dd.append(d_hk)
            rs_m.append(m_rs); rs_dd.append(d_rs)

        hm_arr = np.array(hold_m, dtype=float)
        for mname, mlist, dlist in [("Hold", hold_m, [0.0]), ("CVT-H", cvth_m, cvth_dd), ("CVT-HK", hk_m, hk_dd), ("CVT-H RS", rs_m, rs_dd)]:
            _print_row(label, mname, mlist, dlist, hm_arr)

    print(f"\nDone in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
