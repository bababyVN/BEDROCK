"""Main runner for BTC/USDT Spot & Margin Grid Backtesting across historical regimes.

Executes:
- 3 grid configurations (A: $1,000/$100, B: $100/$10, C: 2%/$100)
- 5 distinct market regimes + 1 full-history run (2017-08 to latest)
- Spot (100% unleveraged) backtest + Buy & Hold comparison
- Margin Grid simulation (2x & 3x leverage) including 0.1% exchange fees,
  hourly USDT borrow interest, and liquidation monitoring
- Summary tables (console + CSV) and matplotlib equity/locked-cash charts
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_or_download_klines
from grid_engine import BacktestResult, GridConfig, run_backtest


PERIODS: list[tuple[str, str, Optional[str]]] = [
    ("1. Wave 2017-2018", "2017-08-17", "2018-12-31"),
    ("2. Accumulation 2019-2020", "2019-01-01", "2020-09-30"),
    ("3. Uptrend 2020-2021", "2020-10-01", "2021-11-10"),
    ("4. Downtrend 2021-2022", "2021-11-10", "2022-12-31"),
    ("5. ETF & >$100k (2023-Now)", "2023-01-01", None),
    ("6. Full History (2017-2026)", "2017-08-17", None),
]


def build_spot_configs(fee_rate: float = 0.001) -> list[GridConfig]:
    """Return the 3 core Spot Grid configurations."""
    return [
        GridConfig(
            name="Config A ($1,000 / $100)",
            mode="arithmetic",
            step=1000.0,
            order_usd=100.0,
            fee_rate=fee_rate,
        ),
        GridConfig(
            name="Config B ($100 / $10)",
            mode="arithmetic",
            step=100.0,
            order_usd=10.0,
            fee_rate=fee_rate,
        ),
        GridConfig(
            name="Config C (2% / $100)",
            mode="percent",
            step=0.02,
            order_usd=100.0,
            fee_rate=fee_rate,
            base_price=1000.0,
        ),
    ]


def build_margin_configs(
    leverage: float,
    margin_apr: float = 0.08,
    fee_rate: float = 0.001,
) -> list[GridConfig]:
    """Build Margin Grid variants of the 3 configs."""
    hourly_rate = margin_apr / (365.0 * 24.0)
    return [
        GridConfig(
            name=f"{cfg.name} [{leverage:.0f}x Margin]",
            mode=cfg.mode,
            step=cfg.step,
            order_usd=cfg.order_usd,
            fee_rate=fee_rate,
            base_price=cfg.base_price,
            leverage=leverage,
            hourly_margin_rate=hourly_rate,
            maintenance_margin_level=1.10,
        )
        for cfg in build_spot_configs(fee_rate=fee_rate)
    ]


def slice_period(
    df: pd.DataFrame,
    start_date: str,
    end_date: Optional[str],
) -> pd.DataFrame:
    """Filter OHLCV DataFrame inclusively by UTC date bounds."""
    start_ts = pd.Timestamp(start_date, tz="UTC")
    mask = df["timestamp"] >= start_ts
    if end_date is not None:
        end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        mask &= df["timestamp"] <= end_ts
    return df.loc[mask].reset_index(drop=True)


def spot_result_to_row(res: BacktestResult) -> dict:
    """Convert a Spot BacktestResult into a flat dictionary for tables/CSV."""
    return {
        "Period": res.period_name,
        "Config": res.config.name,
        "Start": res.start_ts.strftime("%Y-%m-%d"),
        "End": res.end_ts.strftime("%Y-%m-%d"),
        "BTC Start ($)": round(res.start_price, 2),
        "BTC End ($)": round(res.end_price, 2),
        "Max Capital ($)": round(res.max_capital_required, 2),
        "Completed Trades": res.completed_trades,
        "Gross Profit ($)": round(res.gross_profit, 2),
        "Total Fees ($)": round(res.total_fees, 2),
        "Realized PnL ($)": round(res.realized_pnl, 2),
        "Open Lots": res.open_lots_count,
        "Open Value ($)": round(res.open_inventory_value, 2),
        "Unrealized PnL ($)": round(res.unrealized_pnl, 2),
        "Net PnL ($)": round(res.net_pnl, 2),
        "Net ROI (%)": round(res.net_roi_pct, 2),
        "Max DD (%)": round(res.max_drawdown_pct, 2),
        "B&H Net PnL ($)": round(res.buy_hold_net_pnl, 2),
        "B&H ROI (%)": round(res.buy_hold_roi_pct, 2),
        "B&H Max DD (%)": round(res.buy_hold_max_dd_pct, 2),
    }


def margin_result_to_row(res: BacktestResult) -> dict:
    """Convert a Margin BacktestResult into a flat dictionary for tables/CSV."""
    ml_str = f"{res.min_margin_level:.2f}" if np.isfinite(res.min_margin_level) else "INF"
    return {
        "Period": res.period_name,
        "Config": res.config.name,
        "Leverage": f"{res.config.leverage:.1f}x",
        "Spot Max Cap ($)": round(res.max_capital_required, 2),
        "Own Capital ($)": round(res.own_capital, 2),
        "Peak Borrowed ($)": round(res.peak_borrowed_usd, 2),
        "Completed Trades": res.completed_trades,
        "Exchange Fees ($)": round(res.total_fees, 2),
        "Margin Interest ($)": round(res.total_margin_interest, 2),
        "Min Margin Lvl": ml_str,
        "Liquidated": "YES" if res.liquidated else "NO",
        "Liq Date": res.liquidation_timestamp.strftime("%Y-%m-%d") if res.liquidation_timestamp is not None else "-",
        "Margin Net PnL ($)": round(res.margin_net_pnl, 2),
        "Margin ROI (%)": round(res.margin_roi_pct, 2),
        "B&H 1x ROI (%)": round(res.buy_hold_roi_pct, 2),
    }


def _safe_filename(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace(".", "")
        .replace(">", "gt")
        .replace("$", "")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )


def plot_period_results(
    results: list[BacktestResult],
    period_name: str,
    out_path: Path,
) -> None:
    """Plot Equity Curve (ROI % & Net PnL $) and Locked Cash / Deployed Capital."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # Panel 1: ROI % comparison (normalizes Config A, B, C and Buy & Hold on 1 scale)
    ax0 = axes[0]
    for res, color in zip(results, colors):
        ts = pd.to_datetime(res.curve_timestamps)
        cap = res.max_capital_required if res.config.leverage <= 1.0 else res.own_capital
        if cap > 0:
            roi_curve = (res.curve_equity - cap) / cap * 100.0
        else:
            roi_curve = np.zeros_like(res.curve_equity)
        ax0.plot(ts, roi_curve, label=f"{res.config.name} (End: {res.net_roi_pct:+.1f}%)", color=color, linewidth=1.6)

    # Buy & Hold ROI curve (same across configs for same period, take first non-empty)
    ref = results[0]
    ts_ref = pd.to_datetime(ref.curve_timestamps)
    if ref.max_capital_required > 0:
        bh_roi = (ref.curve_bh_equity - ref.max_capital_required) / ref.max_capital_required * 100.0
        ax0.plot(
            ts_ref,
            bh_roi,
            label=f"Buy & Hold 1x (End: {ref.buy_hold_roi_pct:+.1f}%)",
            color="#555555",
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
        )
    ax0.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)
    ax0.set_ylabel("Net ROI (%)")
    ax0.set_title(
        f"{period_name}  |  BTC: ${ref.start_price:,.0f} -> ${ref.end_price:,.0f}  "
        f"({ref.start_ts.strftime('%Y-%m-%d')} to {ref.end_ts.strftime('%Y-%m-%d')})",
        fontsize=12,
        fontweight="bold",
    )
    ax0.legend(loc="upper left", fontsize=9)
    ax0.grid(True, alpha=0.25)

    # Panel 2: Equity Curve in USD (Initial Capital + Net PnL)
    ax1 = axes[1]
    for res, color in zip(results, colors):
        ts = pd.to_datetime(res.curve_timestamps)
        ax1.plot(
            ts,
            res.curve_equity,
            label=f"{res.config.name} (Cap: ${res.max_capital_required:,.0f} -> ${res.curve_equity[-1]:,.0f})",
            color=color,
            linewidth=1.5,
        )
    ax1.set_ylabel("Total Equity ($)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Panel 3: Locked Cash / Capital Deployed over time
    ax2 = axes[2]
    for res, color in zip(results, colors):
        ts = pd.to_datetime(res.curve_timestamps)
        ax2.plot(
            ts,
            res.curve_locked_cash,
            label=f"{res.config.name} Deployed Cash (Max: ${res.max_capital_required:,.0f})",
            color=color,
            linewidth=1.4,
        )
        ax2.fill_between(ts, 0, res.curve_locked_cash, color=color, alpha=0.08)

    ax2.set_ylabel("Deployed / Locked Cash ($)")
    ax2.set_xlabel("Date (UTC)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_margin_comparison(
    spot_results: list[BacktestResult],
    margin_results: list[BacktestResult],
    period_name: str,
    leverage: float,
    out_path: Path,
) -> None:
    """Plot Spot vs Margin ROI % and Borrowed Debt over time."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    ax0 = axes[0]
    for s_res, m_res, color in zip(spot_results, margin_results, colors):
        ts_s = pd.to_datetime(s_res.curve_timestamps)
        ts_m = pd.to_datetime(m_res.curve_timestamps)
        s_roi = (s_res.curve_equity - s_res.max_capital_required) / s_res.max_capital_required * 100.0 if s_res.max_capital_required > 0 else np.zeros_like(s_res.curve_equity)
        m_roi = (m_res.curve_equity - m_res.own_capital) / m_res.own_capital * 100.0 if m_res.own_capital > 0 else np.zeros_like(m_res.curve_equity)

        ax0.plot(ts_s, s_roi, label=f"Spot {s_res.config.name} ({s_res.net_roi_pct:+.1f}%)", color=color, linestyle=":", linewidth=1.3)
        status = "LIQ" if m_res.liquidated else f"{m_res.margin_roi_pct:+.1f}%"
        ax0.plot(ts_m, m_roi, label=f"{leverage:.0f}x {s_res.config.name} ({status})", color=color, linewidth=1.7)

    ax0.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)
    ax0.set_ylabel("ROI on Own Capital (%)")
    ax0.set_title(f"{period_name} — Spot vs {leverage:.0f}x Margin Grid (incl. Exchange + Borrow Fees)", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax0.grid(True, alpha=0.25)

    ax1 = axes[1]
    for m_res, color in zip(margin_results, colors):
        ts_m = pd.to_datetime(m_res.curve_timestamps)
        ax1.plot(
            ts_m,
            m_res.curve_borrowed_usd,
            label=f"{m_res.config.name} Borrowed (Peak: ${m_res.peak_borrowed_usd:,.0f}, Int: ${m_res.total_margin_interest:,.0f})",
            color=color,
            linewidth=1.4,
        )
    ax1.set_ylabel("Borrowed USDT ($)")
    ax1.set_xlabel("Date (UTC)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_all(
    interval: str = "5m",
    start_month: str = "2017-08",
    end_month: Optional[str] = None,
    cache_dir: str = "data",
    cache_format: str = "parquet",
    force_refresh: bool = False,
    fee_rate: float = 0.001,
    margin_leverages: list[float] = (2.0, 3.0),
    margin_apr: float = 0.08,
    save_plots: bool = True,
    output_dir: str = "outputs",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full Spot and Margin Grid backtests across all historical regimes."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    df = load_or_download_klines(
        symbol="BTCUSDT",
        interval=interval,
        start_month=start_month,
        end_month=end_month,
        cache_dir=cache_dir,
        cache_format=cache_format,
        force_refresh=force_refresh,
    )

    out_root = Path(output_dir)
    chart_dir = out_root / "charts"
    out_root.mkdir(parents=True, exist_ok=True)

    spot_configs = build_spot_configs(fee_rate=fee_rate)
    spot_rows: list[dict] = []
    margin_rows: list[dict] = []

    for period_name, p_start, p_end in PERIODS:
        sub_df = slice_period(df, p_start, p_end)
        if sub_df.empty:
            print(f"[Skip] No candles for {period_name} ({p_start} -> {p_end})")
            continue

        print(f"\n{'=' * 110}")
        print(
            f"PERIOD: {period_name} | Candles: {len(sub_df):,} ({interval}) | "
            f"{sub_df['timestamp'].iloc[0]} -> {sub_df['timestamp'].iloc[-1]}"
        )
        print(f"{'=' * 110}")

        spot_results: list[BacktestResult] = []
        for cfg in spot_configs:
            res = run_backtest(sub_df, cfg, period_name=period_name)
            spot_results.append(res)
            spot_rows.append(spot_result_to_row(res))

        period_spot_df = pd.DataFrame([spot_result_to_row(r) for r in spot_results])
        print("\n--- SPOT GRID (100% UNLEVERAGED, 0.1% FEE/SIDE) ---")
        print(period_spot_df.drop(columns=["Period", "Start", "End"]).to_string(index=False))

        if save_plots:
            chart_file = chart_dir / f"spot_{_safe_filename(period_name)}.png"
            plot_period_results(spot_results, period_name, chart_file)

        for lev in margin_leverages:
            m_configs = build_margin_configs(leverage=lev, margin_apr=margin_apr, fee_rate=fee_rate)
            m_results: list[BacktestResult] = []
            for m_cfg in m_configs:
                m_res = run_backtest(sub_df, m_cfg, period_name=period_name)
                m_results.append(m_res)
                margin_rows.append(margin_result_to_row(m_res))

            period_margin_df = pd.DataFrame([margin_result_to_row(r) for r in m_results])
            print(f"\n--- MARGIN GRID ({lev:.0f}x Leverage, {margin_apr*100:.1f}% APR Borrow Fee, ML Liq < 1.10) ---")
            print(period_margin_df.drop(columns=["Period", "Leverage"]).to_string(index=False))

            if save_plots:
                m_chart = chart_dir / f"margin_{lev:.0f}x_{_safe_filename(period_name)}.png"
                plot_margin_comparison(spot_results, m_results, period_name, lev, m_chart)

    spot_summary = pd.DataFrame(spot_rows)
    margin_summary = pd.DataFrame(margin_rows)

    spot_csv = out_root / "spot_summary.csv"
    spot_summary.to_csv(spot_csv, index=False)
    print(f"\n[Saved] Spot summary CSV   -> {spot_csv}")

    if not margin_summary.empty:
        margin_csv = out_root / "margin_summary.csv"
        margin_summary.to_csv(margin_csv, index=False)
        print(f"[Saved] Margin summary CSV -> {margin_csv}")

    if save_plots:
        print(f"[Saved] Charts directory   -> {chart_dir}")

    return spot_summary, margin_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run BTC/USDT Spot & Margin Grid Backtest")
    parser.add_argument("--interval", default="5m", choices=["1m", "3m", "5m", "15m", "1h"])
    parser.add_argument("--start-month", default="2017-08")
    parser.add_argument("--end-month", default=None)
    parser.add_argument("--cache-dir", default="data")
    parser.add_argument("--cache-format", default="parquet", choices=["parquet", "csv"])
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--margin-leverages", type=float, nargs="*", default=[2.0, 3.0])
    parser.add_argument("--margin-apr", type=float, default=0.08, help="Annual margin borrow rate (e.g. 0.08 = 8%% APR)")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    run_all(
        interval=args.interval,
        start_month=args.start_month,
        end_month=args.end_month,
        cache_dir=args.cache_dir,
        cache_format=args.cache_format,
        force_refresh=args.refresh_data,
        fee_rate=args.fee_rate,
        margin_leverages=args.margin_leverages,
        margin_apr=args.margin_apr,
        save_plots=not args.no_plots,
        output_dir=args.output_dir,
    )
