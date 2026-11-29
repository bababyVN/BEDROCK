"""Unit & UI Smoke Tests for BEDROCK DCA Simulator & bedrock_app.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asset_universe import load_asset_ohlcv
from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_dca_backtest, run_bedrock_rs_backtest


def test_dca_zero_deposit_matches_standard_engine() -> None:
    btc, tdy, _, _ = load_asset_ohlcv("BTC", prefer_daily=True)
    paxg, g_tdy, _, _ = load_asset_ohlcv("PAXG (Gold 24/7)", prefer_daily=True)
    assert btc is not None and paxg is not None

    ts_start = "2020-01-01"
    for turbo, res_au in [(False, False), (True, False), (False, True), (True, True)]:
        cfg = BedrockConfig(enable_turbo=turbo, enable_reserve_gold=res_au, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0)
        if res_au:
            ref = run_bedrock_rs_backtest(btc, paxg, cfg, initial_capital=10_000.0, trade_start=ts_start, reserve_trading_days_yr=g_tdy)
        else:
            ref = run_bedrock_backtest(btc, cfg, initial_capital=10_000.0, trade_start=ts_start)

        dca0 = run_bedrock_dca_backtest(
            btc, cfg, initial_capital=10_000.0, monthly_deposit=0.0, cadence="none",
            trade_start=ts_start, reserve_df=paxg if res_au else None, reserve_trading_days_yr=g_tdy,
        )
        assert abs(dca0["final_equity"] - ref.final_equity) < 1e-4
        assert abs(dca0["total_deposited"] - 10_000.0) < 1e-9
        assert dca0["liquidated"] == ref.liquidated == False


def test_dca_10k_initial_plus_10k_monthly_sample_windows() -> None:
    paxg, g_tdy, _, _ = load_asset_ohlcv("PAXG (Gold 24/7)", prefer_daily=True)
    for key in ["BTC", "DOGE", "NVDA", "PLTR"]:
        df, tdy, stk, _ = load_asset_ohlcv(key, prefer_daily=True)
        assert df is not None
        for start_s in ["2022-01-01", "2026-01-01"]:
            if df["timestamp"].iloc[-1] <= df["timestamp"].iloc[0]:
                continue
            cfg = BedrockConfig(enable_turbo=True, enable_reserve_gold=True, enable_1h_osc=False, staking_apy=stk, trading_days_yr=tdy, candles_per_day=1.0)
            res = run_bedrock_dca_backtest(
                df, cfg, initial_capital=10_000.0, monthly_deposit=10_000.0, cadence="monthly",
                trade_start=start_s, reserve_df=paxg, reserve_trading_days_yr=g_tdy,
            )
            assert not res["liquidated"]
            assert res["total_deposited"] >= 10_000.0
            assert np.isfinite(res["final_equity"]) and res["final_equity"] > 0.0
            assert not res["ledger"].isna().any().any()


def test_streamlit_bedrock_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "bedrock_app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit UI raised exception: {at.exception}"
    assert len(at.dataframe) >= 1


if __name__ == "__main__":
    test_dca_zero_deposit_matches_standard_engine()
    print("[PASS] test_dca_zero_deposit_matches_standard_engine")
    test_dca_10k_initial_plus_10k_monthly_sample_windows()
    print("[PASS] test_dca_10k_initial_plus_10k_monthly_sample_windows")
    test_streamlit_bedrock_app_renders_cleanly()
    print("[PASS] test_streamlit_bedrock_app_renders_cleanly")
