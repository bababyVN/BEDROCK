"""Verification & Full Benchmark Suite for BEDROCK (BEDROCK / BEDROCK MX / BEDROCK Aurum / BEDROCK MAX)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from cvt_hk_engine import (
    CVTHKConfig,
    compute_live_allocation,
    run_cvt_backtest,
    run_cvt_rs_backtest,
)
from run_all_mirrors_unified import stitch_mirror
from run_massive_realworld_audit import fetch_yahoo_safe
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def test_strict_causality_and_bounds(btc_df: pd.DataFrame, paxg_df: pd.DataFrame) -> None:
    print("=== UNIT TEST 1: STRICT CAUSALITY (ZERO LOOKAHEAD) & INVARIANTS ===")
    sub_b = btc_df.tail(288 * 120).reset_index(drop=True)  # 120 days of 5m bars
    sub_g = paxg_df.tail(288 * 120).reset_index(drop=True)

    # Mutate last calendar day wildly (+80% jump) and confirm earlier days never change a single bit!
    mut_b = sub_b.copy()
    last_day = mut_b["timestamp"].iloc[-1].normalize()
    mask_last = mut_b["timestamp"].dt.normalize() == last_day
    for col in ("open", "high", "low", "close"):
        mut_b.loc[mask_last, col] *= 1.80

    cfg_h = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False)
    cfg_rs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True)

    res_orig = run_cvt_backtest(sub_b, cfg_h)
    res_mut = run_cvt_backtest(mut_b, cfg_h)
    # Every bar strictly before last_day (minus 1 hour buffer for 1H KERS) MUST be 100% bit-for-bit identical
    idx_safe = (sub_b["timestamp"] < last_day - pd.Timedelta(hours=1)).to_numpy()
    max_diff_h = float(np.max(np.abs(res_orig.primary_weights[idx_safe] - res_mut.primary_weights[idx_safe])))
    assert max_diff_h == 0.0, f"Lookahead leak detected in CVT-H: max_diff={max_diff_h}"

    res_rs_orig = run_cvt_rs_backtest(sub_b, sub_g, cfg_rs)
    res_rs_mut = run_cvt_rs_backtest(mut_b, sub_g, cfg_rs)
    max_diff_rs_p = float(np.max(np.abs(res_rs_orig.primary_weights[idx_safe] - res_rs_mut.primary_weights[idx_safe])))
    max_diff_rs_r = float(np.max(np.abs(res_rs_orig.reserve_weights[idx_safe] - res_rs_mut.reserve_weights[idx_safe])))
    assert max_diff_rs_p == 0.0 and max_diff_rs_r == 0.0, f"RS lookahead leak: {max_diff_rs_p}, {max_diff_rs_r}"

    # Assert exact Spot [0, 1] & No-Liquidation bounds
    assert np.all(res_orig.primary_weights >= 0.0) and np.all(res_orig.primary_weights <= 1.0)
    assert np.all(res_rs_orig.primary_weights >= 0.0) and np.all(res_rs_orig.reserve_weights >= 0.0)
    assert np.all(res_rs_orig.primary_weights + res_rs_orig.reserve_weights <= 1.0 + 1e-12)
    assert (not res_orig.liquidated) and (not res_rs_orig.liquidated)

    print(f"  [PASS] Bit-exact zero-lookahead verified (CVT-H diff={max_diff_h:.1f}, CVT-H RS diff={max_diff_rs_p:.1f})")
    print(f"  [PASS] Bounded Spot [0, 1] & Reserve Headroom (w_p + w_r <= 1.0) invariants verified.")


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    sol = pd.read_parquet(DATA_DIR / "solusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    dot = pd.read_parquet(DATA_DIR / "dotusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    doge = pd.read_parquet(DATA_DIR / "dogeusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    test_strict_causality_and_bounds(btc, paxg)

    paxg_start = paxg["timestamp"].iloc[0]
    btc_common = btc[btc["timestamp"] >= paxg_start].reset_index(drop=True)

    # Note: for RS on equities/mirrors, align PAXG 1D cleanly!
    paxg_1d = paxg.set_index("timestamp").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()

    tests = [
        ("BTC_2017-2026", btc, paxg, 365.0, 288.0, 0.00),
        ("BTC_2019-2026(PAXG)", btc_common, paxg, 365.0, 288.0, 0.00),
        ("BTC_Inv(1/P)", invert_ohlcv(btc), invert_ohlcv(paxg), 365.0, 288.0, 0.00),  # RS uses real Gold PAXG vs 1/BTC bear!
        ("BTC_Stitch2x", stitch_mirror(btc), paxg, 365.0, 288.0, 0.00),
        ("ETH (3.5% stETH)", eth, paxg, 365.0, 288.0, 0.035),
        ("ETH_Inv(1/P)", invert_ohlcv(eth), paxg, 365.0, 288.0, 0.00),
        ("SOL (6.5% JitoSOL)", sol, paxg, 365.0, 288.0, 0.065),
        ("DOT (10.5% stake)", dot, paxg, 365.0, 288.0, 0.105),
        ("DOGE (0% stake)", doge, paxg, 365.0, 288.0, 0.00),
    ]
    for tk in ["NVDA", "TSLA", "QQQ"]:
        df_s = fetch_yahoo_safe(tk, "10y")
        if df_s is not None:
            tests.append((f"{tk} (10y)", df_s, paxg_1d, 252.0, 1.0, 0.00))

    rows = []
    for lbl, df_p, df_r, tdy, cpd, stk in tests:
        # In real life Reserve Gold is ALWAYS real Gold PAXG (don't invert PAXG when testing BTC_Inv + Gold Reserve!)
        res_gold_df = paxg if (cpd > 2.0) else paxg_1d
        c_h = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, staking_apy=stk, trading_days_yr=tdy, candles_per_day=cpd)
        c_hk = CVTHKConfig(enable_turbo=True, enable_reserve_gold=False, staking_apy=stk, trading_days_yr=tdy, candles_per_day=cpd)
        c_hrs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, staking_apy=stk, trading_days_yr=tdy, candles_per_day=cpd)
        c_hkrs = CVTHKConfig(enable_turbo=True, enable_reserve_gold=True, staking_apy=stk, trading_days_yr=tdy, candles_per_day=cpd)

        r_h = run_cvt_backtest(df_p, c_h)
        r_hk = run_cvt_backtest(df_p, c_hk)
        r_hrs = run_cvt_rs_backtest(df_p, res_gold_df, c_hrs, reserve_trading_days_yr=365.0)
        r_hkrs = run_cvt_rs_backtest(df_p, res_gold_df, c_hkrs, reserve_trading_days_yr=365.0)

        for r in (r_h, r_hk, r_hrs, r_hkrs):
            assert not r.liquidated, f"Unexpected liquidation on {lbl} {r.variant_name}"

        rows.append(
            {
                "Asset": lbl,
                "BEDROCK (0x)": f"{r_h.multiplier:6.2f}x ({r_h.max_dd_pct:4.1f}%)",
                "BEDROCK MX (1.8x)": f"{r_hk.multiplier:6.2f}x ({r_hk.max_dd_pct:4.1f}%)[{r_hk.max_leverage_used:.2f}x]",
                "BEDROCK Aurum (+Au)": f"{r_hrs.multiplier:6.2f}x ({r_hrs.max_dd_pct:4.1f}%)",
                "BEDROCK MAX (Full)": f"{r_hkrs.multiplier:6.2f}x ({r_hkrs.max_dd_pct:4.1f}%)[{r_hkrs.max_leverage_used:.2f}x]",
            }
        )

    print(f"\n=== ALL 4 OFFICIAL BEDROCK PRODUCTION MODELS (0% Liquidations Verified) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Show Live Allocation API output on latest BTC + PAXG bar
    print("\n=== LIVE SIGNAL API READOUT (LATEST BAR: BTC + PAXG RESERVE) ===")
    for nm, cfg in [
        ("BEDROCK", CVTHKConfig(enable_turbo=False, enable_reserve_gold=False)),
        ("BEDROCK MX", CVTHKConfig(enable_turbo=True, enable_reserve_gold=False)),
        ("BEDROCK Aurum", CVTHKConfig(enable_turbo=False, enable_reserve_gold=True)),
        ("BEDROCK MAX", CVTHKConfig(enable_turbo=True, enable_reserve_gold=True)),
    ]:
        sig = compute_live_allocation(btc, cfg, reserve_df=paxg, current_equity_usd=1_300_000.0, basis_60d_equity_usd=1_000_000.0)
        print(f"  {nm:14s} -> {sig}")


if __name__ == "__main__":
    main()
