"""Empirical study comparing Dynamic Position Sizing models for Spot Grid Trading.

Compares 7 sizing strategies on real BTCUSDT 5m data (2020-2026 + 4 market regimes):
  1. Fixed_2pct_Cap       : Fixed 2.0% of initial capital per order (Baseline)
  2. Pct_Equity_2pct      : Dynamic 2.0% of current Equity per order (Auto-Compound)
  3. Pct_Equity_3pct      : Dynamic 3.0% of current Equity per order (Aggressive Compound)
  4. Pct_FreeCash_4pct    : Dynamic 4.0% of remaining free USDT cash (Never hits $0 cash)
  5. Price_Discount_ATH   : Base 1.2% of initial capital * (1 + 2.5 * Drawdown_from_ATH)
  6. Combo_Eq_Discount    : Dynamic Equity * (1.2% -> 3.45% by ATH drawdown), capped <= 15% free cash
  7. Combo_Eq_OpenLots    : Dynamic Equity * (1.2% + 0.1% * open_lots, max 4%), capped <= 12% free cash

All strategies run on Spot 1x, PCT 2% grid, TP = 2.0 grids, 0.10% fee/side,
tested on both $5,000 initial capital and $1,000 initial capital.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from data_loader import load_or_download_klines

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

REGIMES = [
    ("1_Uptrend_2020_2021", "2020-10-01", "2021-11-10"),
    ("2_Downtrend_2021_2022", "2021-11-10", "2022-12-31"),
    ("3_Sideway_2023", "2023-03-18", "2023-10-15"),
    ("4_Bull_ETF_2023_2025", "2023-10-16", "2025-01-20"),
    ("5_Full_6Yr_2020_2026", "2020-01-01", "2026-01-01"),
]

STRATEGIES = [
    (0, "1_Fixed_2pct_Init"),
    (1, "2_Pct_Equity_2pct"),
    (2, "3_Pct_Equity_3pct"),
    (3, "4_Pct_FreeCash_4pct"),
    (4, "5_Price_ATH_Discount"),
    (5, "6_Combo_Eq_x_ATH_Disc"),
    (6, "7_Combo_Eq_x_OpenLots"),
]


@njit(cache=True)
def _calc_order_size(
    strat_id: int,
    initial_capital: float,
    equity_now: float,
    usdt_balance: float,
    pk: float,
    peak_price: float,
    open_lots: int,
    min_order_usd: float,
) -> float:
    dd = (peak_price - pk) / peak_price if peak_price > 0.0 else 0.0
    if dd < 0.0:
        dd = 0.0

    if strat_id == 0:
        # Baseline: fixed 2% of initial capital
        return 0.02 * initial_capital
    elif strat_id == 1:
        # 2% of current total equity
        val = 0.02 * equity_now
        return val if val >= min_order_usd else min_order_usd
    elif strat_id == 2:
        # 3% of current total equity
        val = 0.03 * equity_now
        return val if val >= min_order_usd else min_order_usd
    elif strat_id == 3:
        # 4% of remaining free USDT cash (self-throttling in crashes)
        val = 0.04 * usdt_balance
        return val if val >= min_order_usd else min_order_usd
    elif strat_id == 4:
        # Price discount from ATH (fixed capital base): 1.2% near top -> ~3.45% at -75% crash
        val = (0.012 * initial_capital) * (1.0 + 2.5 * dd)
        return val if val >= min_order_usd else min_order_usd
    elif strat_id == 5:
        # Combo: % of current Equity scaled by ATH price discount + 15% free-cash guard
        raw = (0.012 * equity_now) * (1.0 + 2.5 * dd)
        cap_cash = 0.15 * usdt_balance
        val = raw if raw < cap_cash else cap_cash
        return val if val >= min_order_usd else min_order_usd
    else:
        # Combo: % of current Equity scaled by open inventory depth + 12% free-cash guard
        pct = 0.012 + 0.001 * open_lots
        if pct > 0.04:
            pct = 0.04
        raw = pct * equity_now
        cap_cash = 0.12 * usdt_balance
        val = raw if raw < cap_cash else cap_cash
        return val if val >= min_order_usd else min_order_usd


@njit(cache=True)
def _run_dynamic_sizing_numba(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    step: float,
    base_price: float,
    tp_grids: float,
    fee_rate: float,
    min_k: int,
    n_levels: int,
    initial_capital: float,
    strat_id: int,
    min_order_usd: float,
):
    n = opens.shape[0]
    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    usdt_balance = initial_capital
    open_btc = 0.0
    open_cost = 0.0
    open_lots = 0

    completed_trades = 0
    total_buys = 0
    missed_buys = 0
    total_fees = 0.0
    realized_pnl = 0.0

    min_cash = initial_capital
    peak_eq = initial_capital
    max_dd_pct = 0.0
    peak_price = opens[0]
    min_order_used = 1e12
    max_order_used = 0.0

    log_r = math.log(1.0 + step)
    prev_price = opens[0]

    for i in range(n):
        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

        if h > peak_price:
            peak_price = h

        p_targets = np.empty(4, dtype=np.float64)
        p_targets[0] = o
        if c >= o:
            p_targets[1] = l
            p_targets[2] = h
        else:
            p_targets[1] = h
            p_targets[2] = l
        p_targets[3] = c

        for seg in range(4):
            p0 = prev_price
            p1 = p_targets[seg]
            if p1 == p0:
                continue

            if p1 < p0:
                k_high = int(math.floor(math.log(p0 / base_price) / log_r)) + 2
                k_low = int(math.floor(math.log(p1 / base_price) / log_r)) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = base_price * ((1.0 + step) ** k)
                    if p1 <= pk < p0:
                        idx = k - min_k
                        if 0 <= idx < n_levels and not lot_active[idx]:
                            eq_now = usdt_balance + open_btc * pk
                            order_now = _calc_order_size(
                                strat_id,
                                initial_capital,
                                eq_now,
                                usdt_balance,
                                pk,
                                peak_price,
                                open_lots,
                                min_order_usd,
                            )
                            if usdt_balance < order_now:
                                missed_buys += 1
                                continue

                            if order_now < min_order_used:
                                min_order_used = order_now
                            if order_now > max_order_used:
                                max_order_used = order_now

                            btc_recv = (order_now / pk) * (1.0 - fee_rate)
                            buy_fee = order_now * fee_rate

                            lot_active[idx] = True
                            lot_btc[idx] = btc_recv
                            lot_cost[idx] = order_now

                            usdt_balance -= order_now
                            open_btc += btc_recv
                            open_cost += order_now
                            open_lots += 1
                            total_buys += 1
                            total_fees += buy_fee
                            if usdt_balance < min_cash:
                                min_cash = usdt_balance
            else:
                k_low = int(math.floor(math.log(p0 / base_price) / log_r - tp_grids)) - 2
                k_high = int(math.floor(math.log(p1 / base_price) / log_r - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = base_price * ((1.0 + step) ** (float(buy_k) + tp_grids))
                        if p0 < pm <= p1:
                            btc_qty = lot_btc[idx]
                            cost_usd = lot_cost[idx]
                            gross = btc_qty * pm
                            sell_fee = gross * fee_rate
                            net = gross - sell_fee

                            usdt_balance += net
                            open_btc -= btc_qty
                            open_cost -= cost_usd
                            open_lots -= 1
                            if open_lots == 0:
                                open_btc = 0.0
                                open_cost = 0.0

                            lot_active[idx] = False
                            lot_btc[idx] = 0.0
                            lot_cost[idx] = 0.0

                            completed_trades += 1
                            total_fees += sell_fee
                            realized_pnl += net - cost_usd

            prev_price = p1

        eq_close = usdt_balance + open_btc * c
        if eq_close > peak_eq:
            peak_eq = eq_close
        if peak_eq > 0.0:
            dd_eq = (peak_eq - eq_close) / peak_eq * 100.0
            if dd_eq > max_dd_pct:
                max_dd_pct = dd_eq

    end_price = closes[-1]
    final_eq = usdt_balance + open_btc * end_price
    return (
        final_eq,
        final_eq - initial_capital,
        (final_eq - initial_capital) / initial_capital * 100.0,
        max_dd_pct,
        total_fees,
        completed_trades,
        missed_buys,
        min_cash,
        realized_pnl,
        open_btc * end_price - open_cost,
        min_order_used if total_buys > 0 else 0.0,
        max_order_used,
    )


def slice_period(df: pd.DataFrame, start_d: str, end_d: str) -> pd.DataFrame:
    s_ts = pd.Timestamp(start_d, tz="UTC")
    e_ts = pd.Timestamp(end_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
    return df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)].reset_index(drop=True)


def main() -> None:
    t0 = time.perf_counter()
    df = load_or_download_klines(
        symbol="BTCUSDT",
        interval="5m",
        start_month="2020-01",
        end_month="2026-01",
        cache_dir=DATA_DIR,
        cache_format="parquet",
    )

    step = 0.02
    base_price = 1000.0
    tp_grids = 2.0
    fee_rate = 0.001
    log_r = math.log(1.0 + step)

    rows = []
    for reg_name, s_d, e_d in REGIMES:
        sub = slice_period(df, s_d, e_d)
        opens = np.ascontiguousarray(sub["open"].to_numpy(dtype=np.float64))
        highs = np.ascontiguousarray(sub["high"].to_numpy(dtype=np.float64))
        lows = np.ascontiguousarray(sub["low"].to_numpy(dtype=np.float64))
        closes = np.ascontiguousarray(sub["close"].to_numpy(dtype=np.float64))

        min_k = int(math.floor(math.log(float(lows.min()) / base_price) / log_r)) - 5
        max_k = int(math.ceil(math.log(float(highs.max()) / base_price) / log_r)) + 5
        n_levels = max_k - min_k + 1

        for init_cap in (5000.0, 1000.0):
            bh_final = (init_cap * (1.0 - fee_rate)) / float(opens[0]) * float(closes[-1])
            bh_roi = (bh_final - init_cap) / init_cap * 100.0

            for strat_id, strat_name in STRATEGIES:
                res = _run_dynamic_sizing_numba(
                    opens,
                    highs,
                    lows,
                    closes,
                    step,
                    base_price,
                    tp_grids,
                    fee_rate,
                    min_k,
                    n_levels,
                    init_cap,
                    strat_id,
                    10.0,
                )
                (
                    final_eq,
                    net_pnl,
                    net_roi,
                    max_dd,
                    tot_fees,
                    trades,
                    missed,
                    min_cash,
                    realized,
                    unrealized,
                    min_ord,
                    max_ord,
                ) = res

                rows.append(
                    {
                        "Regime": reg_name,
                        "Init_Cap": init_cap,
                        "Strategy": strat_name,
                        "Final_USD": round(final_eq, 2),
                        "Net_PnL": round(net_pnl, 2),
                        "ROI_Pct": round(net_roi, 2),
                        "Max_DD_Pct": round(max_dd, 2),
                        "ROI_per_DD": round(net_roi / max(1.0, max_dd), 2),
                        "Fees_USD": round(tot_fees, 2),
                        "Trades": int(trades),
                        "Missed": int(missed),
                        "Min_Free_Cash": round(min_cash, 2),
                        "Order_Range": f"${min_ord:.0f}-${max_ord:.0f}",
                        "BH_Final": round(bh_final, 2),
                        "BH_ROI_Pct": round(bh_roi, 2),
                    }
                )

    out_df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sizing_study.csv"
    out_df.to_csv(out_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(f"[Done in {time.perf_counter() - t0:.2f}s] Saved -> {out_path}\n")

    for cap in (5000.0, 1000.0):
        print("=" * 115)
        print(f"INITIAL CAPITAL = ${cap:,.0f} (Spot 1x | PCT 2% Grid | TP = 2.0 | Fee = 0.10%/side)")
        print("=" * 115)
        sub_df = out_df[out_df["Init_Cap"] == cap].drop(columns=["Init_Cap"])
        print(sub_df.to_string(index=False))
        print()


if __name__ == "__main__":
    main()
