"""Verify bit-exact Trend/Regime Warm-Start Continuity (`trade_start`) & compare adaptive_horizon."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd

from cvt_hk_engine import CVTHKConfig, run_cvt_backtest, run_cvt_rs_backtest

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    t0 = time.perf_counter()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    # 1. Bit-exact continuity check: continuously running since 2017 vs fresh launch at 2023-01-01
    split_ts = "2023-01-01"
    cfg_h = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False)
    cfg_rs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True)

    full_h = run_cvt_backtest(btc, cfg_h)
    warm_h = run_cvt_backtest(btc, cfg_h, trade_start=split_ts)

    full_rs = run_cvt_rs_backtest(btc, paxg, cfg_rs)
    warm_rs = run_cvt_rs_backtest(btc, paxg, cfg_rs, trade_start=split_ts)

    cold_df = btc[btc["timestamp"] >= pd.Timestamp(split_ts, tz="UTC")].reset_index(drop=True)
    cold_paxg = paxg[paxg["timestamp"] >= pd.Timestamp(split_ts, tz="UTC")].reset_index(drop=True)
    cold_h = run_cvt_backtest(cold_df, cfg_h)
    cold_rs = run_cvt_rs_backtest(cold_df, cold_paxg, cfg_rs)

    n_warm = len(warm_h.primary_weights)
    w_cont_h = full_h.primary_weights[-n_warm:]
    w_cont_rs_p = full_rs.primary_weights[-n_warm:]
    w_cont_rs_r = full_rs.reserve_weights[-n_warm:]

    diff_h = float(np.max(np.abs(warm_h.primary_weights - w_cont_h)))
    diff_rs_p = float(np.max(np.abs(warm_rs.primary_weights - w_cont_rs_p)))
    diff_rs_r = float(np.max(np.abs(warm_rs.reserve_weights - w_cont_rs_r)))

    # First-30-days mismatch between Cold-Start and True-Warm-Start
    bars_30d = min(n_warm, 288 * 30)
    cold_gap_30d = float(np.max(np.abs(cold_h.primary_weights[:bars_30d] - w_cont_h[:bars_30d])))

    print("=== 1. BIT-EXACT WARM-START CONTINUITY CHECK (launch @ 2023-01-01 vs Always-On 2017) ===")
    print(f"  CVT-H   max |w_warm - w_continuous|   : {diff_h:.1e} (len={n_warm} bars)")
    print(f"  CVT-H RS max |w_p_warm - w_p_cont|    : {diff_rs_p:.1e}")
    print(f"  CVT-H RS max |w_gold_warm - w_g_cont| : {diff_rs_r:.1e}")
    print(f"  Cold-Start vs Always-On gap (first 30d): {cold_gap_30d:.4f}")
    assert diff_h == 0.0 and diff_rs_p == 0.0 and diff_rs_r == 0.0

    print("\n=== 2. RESULT SINCE 2023-01-01: COLD-START vs TRUE WARM-START (Always-On) ===")
    print(f"  Cold-Start CVT-H    : {cold_h.multiplier:6.2f}x (MaxDD {cold_h.max_dd_pct:4.1f}%)")
    print(f"  Warm-Start CVT-H    : {warm_h.multiplier:6.2f}x (MaxDD {warm_h.max_dd_pct:4.1f}%)")
    print(f"  Cold-Start CVT-H RS : {cold_rs.multiplier:6.2f}x (MaxDD {cold_rs.max_dd_pct:4.1f}%)")
    print(f"  Warm-Start CVT-H RS : {warm_rs.multiplier:6.2f}x (MaxDD {warm_rs.max_dd_pct:4.1f}%)")

    # 3. Also compare adaptive_horizon=False vs True on BTC & SOL 5m (so numbers are observed honestly)
    print("\n=== 3. 5m INTRADAY ABLATION: adaptive_horizon=False vs True ===")
    for sym, fname, stk in [("BTC", "btcusdt_5m_full.parquet", 0.0), ("ETH", "ethusdt_5m_full.parquet", 0.035), ("SOL", "solusdt_5m_full.parquet", 0.065)]:
        df_p = pd.read_parquet(DATA_DIR / fname).sort_values("timestamp").reset_index(drop=True)
        r_base = run_cvt_backtest(df_p, CVTHKConfig(enable_turbo=False, adaptive_horizon=False, staking_apy=stk))
        r_auto = run_cvt_backtest(df_p, CVTHKConfig(enable_turbo=False, adaptive_horizon=True, staking_apy=stk))
        r_hk_b = run_cvt_backtest(df_p, CVTHKConfig(enable_turbo=True, adaptive_horizon=False, staking_apy=stk))
        r_hk_a = run_cvt_backtest(df_p, CVTHKConfig(enable_turbo=True, adaptive_horizon=True, staking_apy=stk))
        print(f"  {sym:<4} CVT-H : Base={r_base.multiplier:6.2f}x({r_base.max_dd_pct:4.1f}%) | Auto={r_auto.multiplier:6.2f}x({r_auto.max_dd_pct:4.1f}%)")
        print(f"  {sym:<4} CVT-HK: Base={r_hk_b.multiplier:6.2f}x({r_hk_b.max_dd_pct:4.1f}%) | Auto={r_hk_a.multiplier:6.2f}x({r_hk_a.max_dd_pct:4.1f}%)")

    print(f"\nDone in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
