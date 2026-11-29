"""Comprehensive empirical matrix backtest across real BTCUSDT 5m market regimes.

Tests combinations of:
- Regimes: Uptrend, Downtrend, Sideway, Recent ETF/100k+, and Full 6-Year (2020-2026)
- Grid sizes: Fixed USD ($100/$10, $500/$50, $1,000/$100) and Percentage (1%/$100, 2%/$100)
- Take-profit grids: 1.0, 1.5, 2.0, 3.0
- Margin leverage: 1x (Spot), 2x, 3x, 5x (with real 0.1% spot fee + 10% APR hourly margin interest)
- Finite wallet ($1,000 initial capital) Fixed vs Auto-Compound vs Buy & Hold

Outputs full CSVs and prints concise structured summaries with exact dollar amounts.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from data_loader import load_or_download_klines
from grid_engine import GridConfig, run_backtest, run_wallet_backtest

OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"

FEE_RATE = 0.001  # 0.10% Binance VIP 0 Spot maker/taker
MARGIN_APR = 0.10  # 10% APR realistic Binance USDT Margin average
HOURLY_MARGIN_RATE = MARGIN_APR / (365.0 * 24.0)

REGIMES = [
    ("1_Uptrend_2020_2021", "2020-10-01", "2021-11-10"),
    ("2_Downtrend_2021_2022", "2021-11-10", "2022-12-31"),
    ("3_Sideway_2023", "2023-03-18", "2023-10-15"),
    ("4_Bull_ETF_2023_2025", "2023-10-16", "2025-01-20"),
    ("5_Full_6Yr_2020_2026", "2020-01-01", "2026-01-01"),
]

GRID_SPECS = [
    ("USD_100_10", "arithmetic", 100.0, 10.0),
    ("USD_500_50", "arithmetic", 500.0, 50.0),
    ("USD_1000_100", "arithmetic", 1000.0, 100.0),
    ("PCT_1%_100", "percent", 0.01, 100.0),
    ("PCT_2%_100", "percent", 0.02, 100.0),
]

TP_LIST = [1.0, 1.5, 2.0, 3.0]
LEVERAGES = [1.0, 2.0, 3.0, 5.0]


def slice_period(df: pd.DataFrame, start_d: str, end_d: str) -> pd.DataFrame:
    s_ts = pd.Timestamp(start_d, tz="UTC")
    e_ts = pd.Timestamp(end_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
    return df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)].reset_index(drop=True)


def main() -> None:
    t_start = time.perf_counter()
    df = load_or_download_klines(
        symbol="BTCUSDT",
        interval="5m",
        start_month="2020-01",
        end_month="2026-01",
        cache_dir=DATA_DIR,
        cache_format="parquet",
        max_workers=12,
    )
    print(f"[Loaded] {len(df):,} 5m candles in {time.perf_counter() - t_start:.1f}s\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    uncapped_rows = []
    wallet_rows = []

    for reg_name, s_d, e_d in REGIMES:
        sub = slice_period(df, s_d, e_d)
        p_open = float(sub["open"].iloc[0])
        p_close = float(sub["close"].iloc[-1])
        p_high = float(sub["high"].max())
        p_low = float(sub["low"].min())
        print(
            f"=== {reg_name}: {s_d} -> {e_d} | {len(sub):,} candles | "
            f"BTC ${p_open:,.0f} -> ${p_close:,.0f} ({(p_close/p_open-1)*100:+.1f}%) | "
            f"Low ${p_low:,.0f} / High ${p_high:,.0f} ==="
        )

        for g_name, mode, step, order_usd in GRID_SPECS:
            for tp in TP_LIST:
                for lev in LEVERAGES:
                    h_rate = HOURLY_MARGIN_RATE if lev > 1.0 else 0.0
                    cfg = GridConfig(
                        name=f"{g_name}_TP{tp}_L{int(lev)}",
                        mode=mode,
                        step=step,
                        order_usd=order_usd,
                        tp_grids=tp,
                        fee_rate=FEE_RATE,
                        base_price=1000.0,
                        leverage=lev,
                        hourly_margin_rate=h_rate,
                        maintenance_margin_level=1.10,
                    )

                    # Part A: Uncapped reference (own_capital = spot_max_cap / lev)
                    res_u = run_backtest(sub, cfg, period_name=reg_name, sample_every=288)
                    init_cap_u = res_u.own_capital
                    final_cap_u = init_cap_u + res_u.net_pnl
                    uncapped_rows.append(
                        {
                            "Regime": reg_name,
                            "Grid": g_name,
                            "TP_Grids": tp,
                            "Leverage": lev,
                            "BTC_Start": round(p_open, 2),
                            "BTC_End": round(p_close, 2),
                            "Invested_Own_USD": round(init_cap_u, 2),
                            "Final_Received_USD": round(final_cap_u, 2),
                            "Net_PnL_USD": round(res_u.net_pnl, 2),
                            "Net_ROI_Pct": round(res_u.net_roi_pct, 2),
                            "Spot_Fees_USD": round(res_u.total_fees, 2),
                            "Margin_Interest_USD": round(res_u.total_margin_interest, 2),
                            "Total_All_Fees_USD": round(res_u.total_fees + res_u.total_margin_interest, 2),
                            "Completed_Trades": res_u.completed_trades,
                            "Realized_PnL_USD": round(res_u.realized_pnl, 2),
                            "Unrealized_PnL_USD": round(res_u.unrealized_pnl, 2),
                            "Peak_Borrowed_USD": round(res_u.peak_borrowed_usd, 2),
                            "Liquidated": res_u.liquidated,
                            "Max_DD_Pct": round(res_u.max_drawdown_pct, 2),
                            "BH_Final_On_Own_USD": round(init_cap_u * (1.0 + res_u.buy_hold_roi_pct / 100.0), 2),
                            "BH_ROI_Pct": round(res_u.buy_hold_roi_pct, 2),
                        }
                    )

                    # Part B: Finite Wallet $1,000 (Fixed and Auto-Compound)
                    for comp in (False, True):
                        rw = run_wallet_backtest(
                            sub,
                            cfg,
                            initial_capital=1000.0,
                            compound_mode=comp,
                            min_order_usd=10.0,
                            sample_every=288,
                        )
                        wallet_rows.append(
                            {
                                "Regime": reg_name,
                                "Grid": g_name,
                                "TP_Grids": tp,
                                "Leverage": lev,
                                "Compound": comp,
                                "Invested_USD": 1000.0,
                                "Final_Received_USD": round(rw.final_equity, 2),
                                "Net_PnL_USD": round(rw.net_pnl, 2),
                                "Net_ROI_Pct": round(rw.net_roi_pct, 2),
                                "Spot_Fees_USD": round(rw.total_spot_fees, 2),
                                "Margin_Interest_USD": round(rw.total_margin_interest, 2),
                                "Total_All_Fees_USD": round(rw.total_all_fees, 2),
                                "Completed_Trades": rw.completed_trades,
                                "Missed_Buys": rw.missed_buys_capital,
                                "Spot_Cap_Needed_USD": round(rw.uncapped_spot_capital_needed, 2),
                                "Liquidated": rw.liquidated,
                                "Max_DD_Pct": round(rw.max_drawdown_pct, 2),
                                "BH_Final_1000_USD": round(rw.buy_hold_final_equity, 2),
                                "BH_ROI_Pct": round(rw.buy_hold_roi_pct, 2),
                            }
                        )

    df_u = pd.DataFrame(uncapped_rows)
    df_w = pd.DataFrame(wallet_rows)
    df_u.to_csv(OUT_DIR / "matrix_uncapped.csv", index=False)
    df_w.to_csv(OUT_DIR / "matrix_wallet_1000u.csv", index=False)
    print(f"\n[Done] Total elapsed: {time.perf_counter() - t_start:.1f}s")
    print(f"Saved: {OUT_DIR / 'matrix_uncapped.csv'} ({len(df_u)} rows)")
    print(f"Saved: {OUT_DIR / 'matrix_wallet_1000u.csv'} ({len(df_w)} rows)")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\n" + "=" * 100)
    print("SUMMARY 1: SPOT (1x) — SO SANH CAC LOAI GRID & TP TREN TUNG REGIME (UNCAPPED CAPITAL)")
    print("=" * 100)
    s1 = df_u[(df_u["Leverage"] == 1.0) & (df_u["TP_Grids"].isin([1.0, 2.0, 3.0]))]
    cols1 = [
        "Regime", "Grid", "TP_Grids", "Invested_Own_USD", "Final_Received_USD",
        "Net_PnL_USD", "Net_ROI_Pct", "Total_All_Fees_USD", "Completed_Trades", "BH_ROI_Pct",
    ]
    print(s1[cols1].to_string(index=False))

    print("\n" + "=" * 100)
    print("SUMMARY 2: MARGIN (1x vs 2x vs 3x vs 5x) — GRID PCT_2%_100 & USD_1000_100 (TP=1.0 & TP=2.0)")
    print("=" * 100)
    s2 = df_u[(df_u["Grid"].isin(["PCT_2%_100", "USD_1000_100"])) & (df_u["TP_Grids"].isin([1.0, 2.0]))]
    cols2 = [
        "Regime", "Grid", "TP_Grids", "Leverage", "Invested_Own_USD", "Final_Received_USD",
        "Net_PnL_USD", "Net_ROI_Pct", "Spot_Fees_USD", "Margin_Interest_USD", "Liquidated", "Max_DD_Pct",
    ]
    print(s2[cols2].to_string(index=False))

    print("\n" + "=" * 100)
    print("SUMMARY 3: VI THUC TE $1,000 BAN DAU — CO DINH vs TU TAI DAU TU (TP=1.0 & 2.0, LEV=1x & 2x & 3x)")
    print("=" * 100)
    s3 = df_w[
        (df_w["Grid"].isin(["USD_100_10", "PCT_2%_100", "USD_1000_100"]))
        & (df_w["TP_Grids"].isin([1.0, 2.0]))
        & (df_w["Leverage"].isin([1.0, 2.0, 3.0]))
    ]
    cols3 = [
        "Regime", "Grid", "TP_Grids", "Leverage", "Compound", "Invested_USD",
        "Final_Received_USD", "Net_PnL_USD", "Net_ROI_Pct", "Total_All_Fees_USD",
        "Missed_Buys", "Liquidated", "BH_Final_1000_USD",
    ]
    print(s3[cols3].to_string(index=False))


if __name__ == "__main__":
    main()
