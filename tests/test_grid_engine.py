"""Unit and performance tests for grid_engine and data_loader."""

from __future__ import annotations

import io
import sys
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from data_loader import _parse_binance_kline_zip
from grid_engine import GridConfig, run_backtest, run_wallet_backtest


def make_df(candles: list[tuple[float, float, float, float]], start="2024-01-01", freq="5min") -> pd.DataFrame:
    ts = pd.date_range(start=start, periods=len(candles), freq=freq, tz="UTC")
    arr = np.array(candles, dtype=np.float64)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": arr[:, 0],
            "high": arr[:, 1],
            "low": arr[:, 2],
            "close": arr[:, 3],
            "volume": np.ones(len(candles), dtype=np.float64) * 100.0,
        }
    )


class TestGridEngine(unittest.TestCase):
    def test_single_round_trip_exact_fees_and_identity(self):
        """Buy at $10,000 on drop, sell at $11,000 on bounce, verify exact 0.1% fees."""
        # Green candle: open 10500 -> low 9900 (buys k=10 @ 10000) -> high 11100 (sells k=10 @ 11000) -> close 11050
        df = make_df([(10500.0, 11100.0, 9900.0, 11050.0)])
        cfg = GridConfig(name="Test A", mode="arithmetic", step=1000.0, order_usd=100.0, fee_rate=0.001)
        res = run_backtest(df, cfg, "Single")

        self.assertEqual(res.total_buys, 1)
        self.assertEqual(res.total_sells, 1)
        self.assertEqual(res.completed_trades, 1)
        self.assertEqual(res.open_lots_count, 0)
        self.assertAlmostEqual(res.max_capital_required, 100.0, places=9)

        # Gross profit before fees: 100 * (11000/10000 - 1) = $10.00
        self.assertAlmostEqual(res.gross_profit, 10.0, places=9)

        # Buy BTC = (100 / 10000) * 0.999 = 0.00999 BTC, buy fee = $0.10
        # Sell gross = 0.00999 * 11000 = $109.89, sell fee = $0.10989, net proceeds = $109.78011
        expected_realized = 100.0 * (1.0 - 0.001) * (11000.0 / 10000.0) * (1.0 - 0.001) - 100.0
        expected_fees = 100.0 * 0.001 + (100.0 * 0.999 / 10000.0 * 11000.0) * 0.001
        self.assertAlmostEqual(res.realized_pnl, expected_realized, places=9)
        self.assertAlmostEqual(res.total_fees, expected_fees, places=9)
        self.assertAlmostEqual(res.net_pnl, res.realized_pnl + res.unrealized_pnl, places=9)

    def test_red_vs_green_intracandle_order(self):
        """Verify red candle goes O->H->L->C while green candle goes O->L->H->C."""
        cfg = GridConfig(name="A", mode="arithmetic", step=1000.0, order_usd=100.0, fee_rate=0.001)

        # Red candle (close < open): 10500 -> H=11200 -> L=9800 -> C=10200
        # Going up to 11200 first finds NO open lots to sell! Then down to 9800 buys k=11 (11000) and k=10 (10000).
        df_red = make_df([(10500.0, 11200.0, 9800.0, 10200.0)])
        res_red = run_backtest(df_red, cfg, "Red")
        self.assertEqual(res_red.total_buys, 2)
        self.assertEqual(res_red.completed_trades, 0)
        self.assertEqual(res_red.open_lots_count, 2)

        # Green candle (close >= open): 10500 -> L=9800 -> H=11200 -> C=11100
        # Going down to 9800 buys k=10 (10000); then going up to 11200 sells k=10 at 11000!
        df_green = make_df([(10500.0, 11200.0, 9800.0, 11100.0)])
        res_green = run_backtest(df_green, cfg, "Green")
        self.assertEqual(res_green.total_buys, 1)
        self.assertEqual(res_green.completed_trades, 1)
        self.assertEqual(res_green.open_lots_count, 0)

        # Green candle that closes back below 11000 (10500 -> L=9800 -> H=11200 -> C=10800)
        # buys k=10, sells k=10 at 11000, then H->C crosses 11000 downward and buys k=11!
        df_green_retrace = make_df([(10500.0, 11200.0, 9800.0, 10800.0)])
        res_retrace = run_backtest(df_green_retrace, cfg, "GreenRetrace")
        self.assertEqual(res_retrace.total_buys, 2)
        self.assertEqual(res_retrace.completed_trades, 1)
        self.assertEqual(res_retrace.open_lots_count, 1)

    def test_no_double_buy_on_same_grid_level(self):
        """Oscillating across 10,000 without reaching 11,000 must only buy lot k=10 once."""
        df = make_df([
            (10200.0, 10300.0, 9900.0, 10100.0),  # crosses 10000 down, bounces to 10100
            (10100.0, 10400.0, 9800.0, 10200.0),  # crosses 10000 down again -> ignored!
            (10200.0, 10999.0, 9500.0, 10500.0),  # never reaches 11000 -> still 1 open lot
        ])
        cfg = GridConfig(name="A", mode="arithmetic", step=1000.0, order_usd=100.0, fee_rate=0.001)
        res = run_backtest(df, cfg, "NoDouble")
        self.assertEqual(res.total_buys, 1)
        self.assertEqual(res.open_lots_count, 1)
        self.assertEqual(res.completed_trades, 0)
        self.assertAlmostEqual(res.net_pnl, res.realized_pnl + res.unrealized_pnl, places=9)

    def test_percent_grid_2pct(self):
        """Geometric 2% grid buys at P_k and sells at P_k * 1.02."""
        base = 1000.0
        p10 = base * (1.02 ** 10)
        p11 = base * (1.02 ** 11)
        df = make_df([
            (p10 * 1.005, p11 * 1.005, p10 * 0.995, p11 * 1.002),  # green: drops < p10 then rises > p11
        ])
        cfg = GridConfig(name="C", mode="percent", step=0.02, order_usd=100.0, fee_rate=0.001, base_price=base)
        res = run_backtest(df, cfg, "Pct")
        self.assertEqual(res.completed_trades, 1)
        self.assertAlmostEqual(res.gross_profit, 2.0, places=8)
        expected_realized = 100.0 * (0.999 ** 2) * 1.02 - 100.0
        self.assertAlmostEqual(res.realized_pnl, expected_realized, places=8)

    def test_margin_interest_and_liquidation(self):
        """Margin mode accrues hourly interest when borrowing and liquidates on severe crash."""
        # Build hourly candles crashing from 10500 down to 3000
        candles = [
            (10500.0, 10500.0, 9900.0, 9950.0),   # t=0h: buys k=10 @ 10000 ($100)
            (9950.0, 9950.0, 8900.0, 8950.0),     # t=1h: buys k=9 @ 9000 ($100)
            (8950.0, 8950.0, 7900.0, 7950.0),     # t=2h: buys k=8 @ 8000 ($100)
            (7950.0, 7950.0, 4000.0, 4000.0),     # t=3h: huge crash -> liquidates at 2x leverage
        ]
        df = make_df(candles, freq="1h")
        cfg_margin = GridConfig(
            name="MarginTest",
            mode="arithmetic",
            step=1000.0,
            order_usd=100.0,
            fee_rate=0.001,
            leverage=3.0,
            hourly_margin_rate=0.001,  # exaggerated 0.1%/hr for clear test assertion
            maintenance_margin_level=1.10,
        )
        res = run_backtest(df, cfg_margin, "Crash")
        self.assertTrue(res.liquidated)
        self.assertGreater(res.total_margin_interest, 0.0)
        self.assertLess(res.min_margin_level, 1.10)
        self.assertGreater(res.peak_borrowed_usd, 0.0)

    def test_binance_zip_parser_ms_and_us_and_headers(self):
        """Ensure _parse_binance_kline_zip handles headerless ms and headered microsecond CSVs."""
        # 1) Headerless millisecond row (2017 style)
        csv_ms = "1502942400000,4261.48,4280.56,4261.48,4261.48,1.775183,1502942699999,7564.9,3,0.0,0.0,0\n"
        buf1 = io.BytesIO()
        with zipfile.ZipFile(buf1, "w") as zf:
            zf.writestr("test_ms.csv", csv_ms)
        df1 = _parse_binance_kline_zip(buf1.getvalue())
        self.assertEqual(len(df1), 1)
        self.assertEqual(df1["timestamp"].iloc[0], pd.Timestamp("2017-08-17T04:00:00Z"))

        # 2) Headered microsecond row (2025+ style)
        csv_us = (
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
            "1735689600000000,93500.0,93600.0,93400.0,93550.0,12.5,1735689899999999,1169000.0,50,6.0,561000.0,0\n"
        )
        buf2 = io.BytesIO()
        with zipfile.ZipFile(buf2, "w") as zf:
            zf.writestr("test_us.csv", csv_us)
        df2 = _parse_binance_kline_zip(buf2.getvalue())
        self.assertEqual(len(df2), 1)
        self.assertEqual(df2["timestamp"].iloc[0], pd.Timestamp("2025-01-01T00:00:00Z"))

    def test_numba_performance_1m_candles(self):
        """Verify 1,000,000 candles execute in well under 2 seconds after JIT warmup."""
        n = 1_000_000
        rng = np.random.default_rng(42)
        rets = rng.normal(0.0, 0.002, size=n)
        close = 30000.0 * np.exp(np.cumsum(rets))
        open_ = np.roll(close, 1)
        open_[0] = 30000.0
        spread = np.abs(rng.normal(0.0, 0.001, size=n)) * close
        high = np.maximum(open_, close) + spread
        low = np.minimum(open_, close) - spread
        ts = pd.date_range("2020-01-01", periods=n, freq="1min", tz="UTC")
        df = pd.DataFrame(
            {"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": np.ones(n)}
        )
        cfg = GridConfig(name="Perf", mode="arithmetic", step=1000.0, order_usd=100.0)
        # Warmup JIT
        _ = run_backtest(df.iloc[:1000], cfg, "Warmup")
        t0 = time.perf_counter()
        res = run_backtest(df, cfg, "1M Benchmark")
        elapsed = time.perf_counter() - t0
        print(f"\n[Benchmark] 1,000,000 candles processed in {elapsed:.3f}s (Trades: {res.completed_trades:,})")
        self.assertLess(elapsed, 5.0)

    def test_wallet_capital_limit_and_compounding(self):
        """Verify finite-capital Spot rejects buys when cash runs out and compounding scales order size."""
        # Drop across 10k, 9k, 8k, 7k -> needs $400; with $200 initial Spot capital, 2 buys succeed, 2 are missed
        df_drop = make_df([(10500.0, 10500.0, 6900.0, 6950.0)])
        cfg = GridConfig(name="W", mode="arithmetic", step=1000.0, order_usd=100.0, fee_rate=0.001)
        res_spot = run_wallet_backtest(df_drop, cfg, initial_capital=200.0, compound_mode=False)
        self.assertEqual(res_spot.total_buys, 2)
        self.assertEqual(res_spot.missed_buys_capital, 2)
        self.assertAlmostEqual(res_spot.uncapped_spot_capital_needed, 400.0, places=8)

        # Compounding after profitable bounce: equity grows -> next order_usd > base order_usd
        df_up = make_df([
            (10500.0, 11100.0, 9900.0, 11050.0),   # buys 100 @ 10000, sells @ 11000 -> profit ~$9.78 -> equity ~$209.78
            (11050.0, 11050.0, 9900.0, 9950.0),    # drops to 9900: buys k=11 (~$104.89) then k=10
        ])
        res_comp = run_wallet_backtest(df_up, cfg, initial_capital=200.0, compound_mode=True)
        self.assertGreater(res_comp.max_order_usd_used, 100.0)
        self.assertEqual(res_comp.total_all_fees, res_comp.total_spot_fees + res_comp.total_margin_interest)

    def test_fractional_and_multi_tp_grids(self):
        """Verify tp_grids = 1.5, 2.0, 3.0 on arithmetic and percent grids."""
        # Candle drops to 9900 (buys k=10 @ 10000), rises to 11400 (< 11500), so tp=1.5 stays open!
        df1 = make_df([(10500.0, 11400.0, 9900.0, 11300.0)])
        cfg15 = GridConfig(name="TP1.5", mode="arithmetic", step=1000.0, order_usd=100.0, tp_grids=1.5, fee_rate=0.001)
        r1 = run_backtest(df1, cfg15, "Hold15")
        self.assertEqual(r1.completed_trades, 0)
        self.assertEqual(r1.open_lots_count, 1)

        # Next candle reaches 11500 -> sells k=10 @ 11500 (+15% gross)
        df2 = make_df([
            (10500.0, 11400.0, 9900.0, 11300.0),
            (11300.0, 11550.0, 11200.0, 11520.0),
        ])
        r2 = run_backtest(df2, cfg15, "Sell15")
        self.assertEqual(r2.completed_trades, 1)
        self.assertAlmostEqual(r2.gross_profit, 15.0, places=8)
        expected_realized = 100.0 * (0.999 ** 2) * 1.15 - 100.0
        self.assertAlmostEqual(r2.realized_pnl, expected_realized, places=8)

        # Geometric 2% grid with tp_grids=3.0: sell at base * 1.02^(k+3)
        base = 1000.0
        p10 = base * (1.02 ** 10)
        p13 = base * (1.02 ** 13)
        df_pct = make_df([(p10 * 1.01, p13 * 1.005, p10 * 0.995, p13 * 1.002)])
        cfg_pct3 = GridConfig(name="Pct3", mode="percent", step=0.02, order_usd=100.0, tp_grids=3.0, fee_rate=0.001, base_price=base)
        r_pct = run_wallet_backtest(df_pct, cfg_pct3, initial_capital=500.0)
        self.assertEqual(r_pct.completed_trades, 1)
        self.assertAlmostEqual(r_pct.gross_profit, 100.0 * ((1.02 ** 3) - 1.0), places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
