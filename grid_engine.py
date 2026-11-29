"""High-speed Spot & Margin Grid Backtest Engine powered by NumPy & Numba.

Supports:
- Arithmetic fixed-step grids (e.g., $1,000 step / $100 order, $100 step / $10 order)
- Geometric percentage grids (e.g., 2% step / $100 order)
- Exact intra-candle OHLC path traversal:
  - Green candle (close >= open): open -> low -> high -> close
  - Red candle   (close <  open): open -> high -> low -> close
- Per-level inventory tracking (at most 1 open lot per grid level k)
- 0.1% spot fee deducted from BTC received on buy, and from USD proceeds on sell
- Exact cash flow & max capital deployed tracking
- Optional Margin mode with borrowed USDT, hourly interest, and liquidation check
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit


@dataclass(frozen=True)
class GridConfig:
    """Configuration for a Spot or Margin Grid strategy."""

    name: str
    mode: str  # "arithmetic" or "percent"
    step: float  # USD step if arithmetic (e.g. 1000.0), or fraction if percent (e.g. 0.02)
    order_usd: float  # Quote USDT spent per buy order
    tp_grids: float = 1.0  # Number of grid steps above buy level k to take profit (e.g. 1.0, 1.5, 2.0, 3.0)
    fee_rate: float = 0.001  # 0.1% Binance Spot maker/taker fee
    base_price: float = 1000.0  # Anchor price for geometric percent grid
    # Margin parameters (used when leverage > 1.0 or own_capital_override is set)
    leverage: float = 1.0
    hourly_margin_rate: float = 0.0  # e.g. 0.08 / (365 * 24) for 8% APR
    maintenance_margin_level: float = 1.10  # Binance Margin liquidation threshold
    own_capital_override: Optional[float] = None


@dataclass
class BacktestResult:
    """Comprehensive performance & accounting metrics for a single backtest run."""

    config: GridConfig
    period_name: str
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    n_candles: int
    start_price: float
    end_price: float

    # Capital & Inventory
    max_capital_required: float
    completed_trades: int
    total_buys: int
    total_sells: int

    # PnL Breakdown (USD)
    gross_profit: float  # Pre-fee spread profit on completed round-trips
    total_fees: float  # Total exchange fees paid (all buys + all sells)
    closed_trade_fees: float  # Fees attributable to completed round-trips
    open_buy_fees: float  # Fees paid on currently open lots
    realized_pnl: float  # After-fee PnL on completed round-trips

    open_lots_count: int
    open_btc_qty: float
    open_inventory_cost: float
    open_inventory_value: float
    unrealized_pnl: float

    net_pnl: float
    net_roi_pct: float
    max_drawdown_pct: float

    # Buy & Hold comparison on the same Max Capital Required
    buy_hold_net_pnl: float
    buy_hold_roi_pct: float
    buy_hold_max_dd_pct: float
    buy_hold_final_equity: float

    # Margin metrics (equal to Spot metrics when leverage == 1.0)
    own_capital: float
    peak_borrowed_usd: float
    total_margin_interest: float
    min_margin_level: float
    liquidated: bool
    liquidation_timestamp: Optional[pd.Timestamp]
    margin_net_pnl: float
    margin_roi_pct: float

    # Downsampled time-series curves for visualization
    curve_timestamps: np.ndarray
    curve_equity: np.ndarray  # Net equity starting from initial_capital
    curve_locked_cash: np.ndarray  # Deployed cash (-cash_t, clipped >= 0)
    curve_open_cost: np.ndarray  # Cost basis of open BTC lots
    curve_bh_equity: np.ndarray  # Buy & Hold equity curve
    curve_borrowed_usd: np.ndarray  # Borrowed USDT curve (Margin mode)


@njit(cache=True)
def _level_price(mode_int: int, step: float, base_price: float, k: float) -> float:
    if mode_int == 0:
        return k * step
    return base_price * ((1.0 + step) ** k)


@njit(cache=True)
def _cont_k(mode_int: int, step: float, base_price: float, price: float) -> float:
    if mode_int == 0:
        return price / step
    return math.log(price / base_price) / math.log(1.0 + step)


@njit(cache=True)
def _calc_max_drawdown_pct(equity_curve: np.ndarray) -> float:
    n = equity_curve.shape[0]
    if n == 0:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for i in range(n):
        val = equity_curve[i]
        if val > peak:
            peak = val
        if peak > 0.0:
            dd = (peak - val) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return max_dd


@njit(cache=True)
def _run_grid_numba(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    mode_int: int,
    step: float,
    base_price: float,
    order_usd: float,
    tp_grids: float,
    fee_rate: float,
    min_k: int,
    n_levels: int,
    sample_every: int,
    is_margin: bool,
    own_capital: float,
    hourly_margin_rate: float,
    maintenance_margin_level: float,
):
    """Core Numba-compiled grid simulation across OHLC arrays."""
    n = opens.shape[0]
    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    n_samples = (n + sample_every - 1) // sample_every + 1
    s_idx_arr = np.empty(n_samples, dtype=np.int64)
    s_pnl_arr = np.empty(n_samples, dtype=np.float64)
    s_cash_arr = np.empty(n_samples, dtype=np.float64)
    s_open_cost_arr = np.empty(n_samples, dtype=np.float64)
    s_borrowed_arr = np.empty(n_samples, dtype=np.float64)
    s_count = 0

    cash = 0.0  # Cumulative net trading cash flow (Spot)
    usdt_balance = own_capital  # Account USDT balance (Margin tracking)
    open_btc = 0.0
    open_cost = 0.0
    open_lots = 0

    min_cash = 0.0
    completed_trades = 0
    total_buys = 0
    total_sells = 0
    gross_profit_closed = 0.0
    realized_pnl = 0.0
    total_buy_fees = 0.0
    total_sell_fees = 0.0
    closed_buy_fees = 0.0

    # Margin state
    total_margin_interest = 0.0
    peak_borrowed_usd = 0.0
    min_margin_level = 1e12
    liquidated = False
    liq_candle_idx = -1
    last_hour = ts_ms[0] // 3600000

    prev_price = opens[0]

    for i in range(n):
        if liquidated:
            if i % sample_every == 0 or i == n - 1:
                s_idx_arr[s_count] = i
                s_pnl_arr[s_count] = usdt_balance - own_capital
                s_cash_arr[s_count] = max(0.0, own_capital - usdt_balance)
                s_open_cost_arr[s_count] = 0.0
                s_borrowed_arr[s_count] = max(0.0, -usdt_balance)
                s_count += 1
            continue

        # Accrue hourly margin interest before processing candle trades
        if is_margin and hourly_margin_rate > 0.0:
            cur_hour = ts_ms[i] // 3600000
            if cur_hour > last_hour:
                if usdt_balance < 0.0:
                    hours_elapsed = cur_hour - last_hour
                    debt = -usdt_balance
                    interest = debt * ((1.0 + hourly_margin_rate) ** hours_elapsed - 1.0)
                    usdt_balance -= interest
                    total_margin_interest += interest
                last_hour = cur_hour

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

        # Build up to 4 intra-candle path targets:
        # Step 0 handles rare candle-to-candle gap (prev_close -> open)
        # Green candle (c >= o): o -> l -> h -> c
        # Red candle   (c <  o): o -> h -> l -> c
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
                # Price moving DOWN: check grid levels k with p1 <= P_k < p0
                k_high = int(math.floor(_cont_k(mode_int, step, base_price, p0))) + 2
                k_low = int(math.floor(_cont_k(mode_int, step, base_price, p1))) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = _level_price(mode_int, step, base_price, k)
                    if p1 <= pk < p0:
                        idx = k - min_k
                        if 0 <= idx < n_levels and not lot_active[idx]:
                            btc_gross = order_usd / pk
                            buy_fee = order_usd * fee_rate
                            btc_recv = btc_gross * (1.0 - fee_rate)

                            lot_active[idx] = True
                            lot_btc[idx] = btc_recv
                            lot_cost[idx] = order_usd

                            cash -= order_usd
                            usdt_balance -= order_usd
                            open_btc += btc_recv
                            open_cost += order_usd
                            open_lots += 1
                            total_buys += 1
                            total_buy_fees += buy_fee

                            if cash < min_cash:
                                min_cash = cash

            else:
                # Price moving UP: check lots k whose TP target P(k + tp_grids) lies in (p0, p1]
                k_low = int(math.floor(_cont_k(mode_int, step, base_price, p0) - tp_grids)) - 2
                k_high = int(math.floor(_cont_k(mode_int, step, base_price, p1) - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = _level_price(mode_int, step, base_price, float(buy_k) + tp_grids)
                        if p0 < pm <= p1:
                            buy_pk = _level_price(mode_int, step, base_price, float(buy_k))
                            btc_qty = lot_btc[idx]
                            cost_usd = lot_cost[idx]

                            gross_proceeds = btc_qty * pm
                            sell_fee = gross_proceeds * fee_rate
                            net_proceeds = gross_proceeds - sell_fee

                            cash += net_proceeds
                            usdt_balance += net_proceeds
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
                            total_sells += 1
                            total_sell_fees += sell_fee
                            closed_buy_fees += cost_usd * fee_rate
                            gross_profit_closed += cost_usd * (pm / buy_pk - 1.0)
                            realized_pnl += net_proceeds - cost_usd

            prev_price = p1

            # Margin check at worst point after downward leg
            if is_margin and p1 == l and usdt_balance < 0.0:
                debt = -usdt_balance
                if debt > peak_borrowed_usd:
                    peak_borrowed_usd = debt
                if debt > 0.0:
                    ml = (open_btc * l) / debt
                    if ml < min_margin_level:
                        min_margin_level = ml
                    if ml < maintenance_margin_level:
                        # Forced liquidation at candle low
                        liq_gross = open_btc * l
                        liq_fee = liq_gross * fee_rate
                        usdt_balance += liq_gross - liq_fee
                        total_sell_fees += liq_fee
                        open_btc = 0.0
                        open_cost = 0.0
                        open_lots = 0
                        for z in range(n_levels):
                            lot_active[z] = False
                            lot_btc[z] = 0.0
                            lot_cost[z] = 0.0
                        liquidated = True
                        liq_candle_idx = i
                        break

        # End-of-candle margin level check if not already liquidated
        if is_margin and not liquidated and usdt_balance < 0.0:
            debt = -usdt_balance
            if debt > peak_borrowed_usd:
                peak_borrowed_usd = debt
            ml_close = (open_btc * c) / debt
            if ml_close < min_margin_level:
                min_margin_level = ml_close
            if ml_close < maintenance_margin_level:
                liq_gross = open_btc * c
                liq_fee = liq_gross * fee_rate
                usdt_balance += liq_gross - liq_fee
                total_sell_fees += liq_fee
                open_btc = 0.0
                open_cost = 0.0
                open_lots = 0
                liquidated = True
                liq_candle_idx = i

        if i % sample_every == 0 or i == n - 1:
            s_idx_arr[s_count] = i
            if is_margin:
                s_pnl_arr[s_count] = (usdt_balance + open_btc * c) - own_capital
                s_cash_arr[s_count] = max(0.0, own_capital - usdt_balance)
                s_borrowed_arr[s_count] = max(0.0, -usdt_balance)
            else:
                s_pnl_arr[s_count] = cash + open_btc * c
                s_cash_arr[s_count] = max(0.0, -cash)
                s_borrowed_arr[s_count] = 0.0
            s_open_cost_arr[s_count] = open_cost
            s_count += 1

    return (
        min_cash,
        completed_trades,
        total_buys,
        total_sells,
        gross_profit_closed,
        realized_pnl,
        total_buy_fees,
        total_sell_fees,
        closed_buy_fees,
        open_lots,
        open_btc,
        open_cost,
        cash,
        usdt_balance,
        total_margin_interest,
        peak_borrowed_usd,
        min_margin_level,
        liquidated,
        liq_candle_idx,
        s_idx_arr[:s_count],
        s_pnl_arr[:s_count],
        s_cash_arr[:s_count],
        s_open_cost_arr[:s_count],
        s_borrowed_arr[:s_count],
    )


def run_backtest(
    df: pd.DataFrame,
    config: GridConfig,
    period_name: str = "Full",
    sample_every: Optional[int] = None,
) -> BacktestResult:
    """Run Spot (or Margin) Grid backtest on an OHLCV DataFrame.

    Args:
        df: DataFrame with columns ``timestamp, open, high, low, close, volume``.
        config: GridConfig defining grid step, order size, fee, and optional margin.
        period_name: Human-readable label for reporting.
        sample_every: Downsampling stride for equity curves (auto-chosen if None).
    """
    if df.empty:
        raise ValueError(f"Empty DataFrame for period '{period_name}'.")

    opens = np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64))
    highs = np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64))
    lows = np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64))
    closes = np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64))

    ts_series = pd.to_datetime(df["timestamp"], utc=True)
    ts_ms = np.ascontiguousarray(ts_series.astype("int64").to_numpy() // 1_000_000)

    n = len(opens)
    if sample_every is None:
        # Target ~1,500-2,500 points per chart for fast rendering & clean visuals
        sample_every = max(1, n // 2000)

    if config.tp_grids <= 0.0:
        raise ValueError("tp_grids must be > 0.")

    mode_int = 0 if config.mode == "arithmetic" else 1
    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    if p_min <= 0.0:
        raise ValueError("Prices must be strictly positive.")

    if mode_int == 0:
        min_k = int(math.floor(p_min / config.step)) - 5
        max_k = int(math.ceil(p_max / config.step)) + 5
    else:
        log_r = math.log(1.0 + config.step)
        min_k = int(math.floor(math.log(p_min / config.base_price) / log_r)) - 5
        max_k = int(math.ceil(math.log(p_max / config.base_price) / log_r)) + 5
    n_levels = max_k - min_k + 1

    # Always run Spot first if margin mode needs Spot max_capital_required to size own_capital
    is_margin = config.leverage > 1.0 or config.own_capital_override is not None
    spot_out = _run_grid_numba(
        ts_ms,
        opens,
        highs,
        lows,
        closes,
        mode_int,
        config.step,
        config.base_price,
        config.order_usd,
        config.tp_grids,
        config.fee_rate,
        min_k,
        n_levels,
        sample_every,
        False,
        0.0,
        0.0,
        config.maintenance_margin_level,
    )

    spot_max_cap = max(0.0, -float(spot_out[0]))

    if is_margin:
        own_capital = (
            float(config.own_capital_override)
            if config.own_capital_override is not None
            else (spot_max_cap / config.leverage if config.leverage > 0 else spot_max_cap)
        )
        out = _run_grid_numba(
            ts_ms,
            opens,
            highs,
            lows,
            closes,
            mode_int,
            config.step,
            config.base_price,
            config.order_usd,
            config.tp_grids,
            config.fee_rate,
            min_k,
            n_levels,
            sample_every,
            True,
            own_capital,
            config.hourly_margin_rate,
            config.maintenance_margin_level,
        )
    else:
        own_capital = spot_max_cap
        out = spot_out

    (
        _min_cash,
        completed_trades,
        total_buys,
        total_sells,
        gross_profit_closed,
        realized_pnl,
        total_buy_fees,
        total_sell_fees,
        closed_buy_fees,
        open_lots,
        open_btc,
        open_cost,
        cash,
        usdt_balance,
        total_margin_interest,
        peak_borrowed_usd,
        min_margin_level,
        liquidated,
        liq_candle_idx,
        s_idx_arr,
        s_pnl_arr,
        s_cash_arr,
        s_open_cost_arr,
        s_borrowed_arr,
    ) = out

    end_price = float(closes[-1])
    start_price = float(opens[0])
    total_fees = float(total_buy_fees + total_sell_fees)
    closed_trade_fees = float(closed_buy_fees + total_sell_fees)
    open_buy_fees = float(total_buy_fees - closed_buy_fees)

    open_inventory_value = float(open_btc * end_price)
    unrealized_pnl = float(open_inventory_value - open_cost)
    spot_net_pnl = float(spot_out[12] + spot_out[10] * end_price)
    spot_roi_pct = (spot_net_pnl / spot_max_cap * 100.0) if spot_max_cap > 0.0 else 0.0

    # Equity curve starting from initial capital
    if is_margin:
        base_cap = own_capital
        margin_final_equity = float(usdt_balance + open_btc * end_price)
        margin_net_pnl = margin_final_equity - own_capital
        margin_roi_pct = (margin_net_pnl / own_capital * 100.0) if own_capital > 0.0 else 0.0
    else:
        base_cap = spot_max_cap
        margin_net_pnl = spot_net_pnl
        margin_roi_pct = spot_roi_pct

    curve_equity = base_cap + s_pnl_arr
    max_dd_pct = float(_calc_max_drawdown_pct(curve_equity))

    # Buy & Hold comparison using the exact same Spot max capital required
    if spot_max_cap > 0.0:
        bh_btc = (spot_max_cap * (1.0 - config.fee_rate)) / start_price
        bh_curve = bh_btc * closes[s_idx_arr]
        bh_final_equity = float(bh_btc * end_price)
        bh_net_pnl = bh_final_equity - spot_max_cap
        bh_roi_pct = (bh_net_pnl / spot_max_cap) * 100.0
        bh_max_dd_pct = float(_calc_max_drawdown_pct(bh_curve))
    else:
        bh_curve = np.zeros_like(curve_equity)
        bh_final_equity = 0.0
        bh_net_pnl = 0.0
        bh_roi_pct = 0.0
        bh_max_dd_pct = 0.0

    liq_ts = ts_series.iloc[int(liq_candle_idx)] if liquidated and liq_candle_idx >= 0 else None

    return BacktestResult(
        config=config,
        period_name=period_name,
        start_ts=ts_series.iloc[0],
        end_ts=ts_series.iloc[-1],
        n_candles=n,
        start_price=start_price,
        end_price=end_price,
        max_capital_required=spot_max_cap,
        completed_trades=int(completed_trades),
        total_buys=int(total_buys),
        total_sells=int(total_sells),
        gross_profit=float(gross_profit_closed),
        total_fees=total_fees,
        closed_trade_fees=closed_trade_fees,
        open_buy_fees=open_buy_fees,
        realized_pnl=float(realized_pnl),
        open_lots_count=int(open_lots),
        open_btc_qty=float(open_btc),
        open_inventory_cost=float(open_cost),
        open_inventory_value=open_inventory_value,
        unrealized_pnl=unrealized_pnl,
        net_pnl=spot_net_pnl if not is_margin else margin_net_pnl,
        net_roi_pct=spot_roi_pct if not is_margin else margin_roi_pct,
        max_drawdown_pct=max_dd_pct,
        buy_hold_net_pnl=bh_net_pnl,
        buy_hold_roi_pct=bh_roi_pct,
        buy_hold_max_dd_pct=bh_max_dd_pct,
        buy_hold_final_equity=bh_final_equity,
        own_capital=float(own_capital),
        peak_borrowed_usd=float(peak_borrowed_usd),
        total_margin_interest=float(total_margin_interest),
        min_margin_level=float(min_margin_level) if peak_borrowed_usd > 0 else float("inf"),
        liquidated=bool(liquidated),
        liquidation_timestamp=liq_ts,
        margin_net_pnl=float(margin_net_pnl),
        margin_roi_pct=float(margin_roi_pct),
        curve_timestamps=ts_series.iloc[s_idx_arr].to_numpy(),
        curve_equity=curve_equity,
        curve_locked_cash=s_cash_arr,
        curve_open_cost=s_open_cost_arr,
        curve_bh_equity=bh_curve,
        curve_borrowed_usd=s_borrowed_arr,
    )


@dataclass
class WalletBacktestResult:
    """Result of a finite-capital (with optional auto-compounding) grid simulation."""

    initial_capital: float
    final_equity: float
    net_pnl: float
    net_roi_pct: float
    max_drawdown_pct: float
    uncapped_spot_capital_needed: float

    completed_trades: int
    total_buys: int
    total_sells: int
    missed_buys_capital: int

    gross_profit: float
    total_spot_fees: float
    total_margin_interest: float
    total_all_fees: float
    realized_pnl: float
    unrealized_pnl: float

    open_lots_count: int
    open_btc_qty: float
    open_inventory_cost: float
    open_inventory_value: float
    final_usdt_balance: float

    peak_borrowed_usd: float
    min_margin_level: float
    liquidated: bool
    liquidation_timestamp: Optional[pd.Timestamp]

    start_price: float
    end_price: float
    buy_hold_final_equity: float
    buy_hold_net_pnl: float
    buy_hold_roi_pct: float
    buy_hold_max_dd_pct: float

    min_order_usd_used: float
    max_order_usd_used: float

    curve_timestamps: np.ndarray
    curve_equity: np.ndarray
    curve_bh_equity: np.ndarray
    curve_usdt_balance: np.ndarray
    curve_borrowed_usd: np.ndarray
    curve_open_cost: np.ndarray
    curve_order_size: np.ndarray


@njit(cache=True)
def _run_wallet_grid_numba(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    mode_int: int,
    step: float,
    base_price: float,
    base_order_usd: float,
    tp_grids: float,
    fee_rate: float,
    min_k: int,
    n_levels: int,
    sample_every: int,
    initial_capital: float,
    leverage: float,
    hourly_margin_rate: float,
    maintenance_margin_level: float,
    compound_mode: bool,
    min_order_usd: float,
):
    """Finite-capital Spot/Margin grid simulation with optional equity compounding."""
    n = opens.shape[0]
    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    n_samples = (n + sample_every - 1) // sample_every + 1
    s_idx_arr = np.empty(n_samples, dtype=np.int64)
    s_eq_arr = np.empty(n_samples, dtype=np.float64)
    s_usdt_arr = np.empty(n_samples, dtype=np.float64)
    s_open_cost_arr = np.empty(n_samples, dtype=np.float64)
    s_borrowed_arr = np.empty(n_samples, dtype=np.float64)
    s_order_arr = np.empty(n_samples, dtype=np.float64)
    s_count = 0

    usdt_balance = initial_capital
    open_btc = 0.0
    open_cost = 0.0
    open_lots = 0

    completed_trades = 0
    total_buys = 0
    total_sells = 0
    missed_buys = 0

    gross_profit_closed = 0.0
    realized_pnl = 0.0
    total_buy_fees = 0.0
    total_sell_fees = 0.0
    total_margin_interest = 0.0
    peak_borrowed_usd = 0.0
    min_margin_level = 1e12
    liquidated = False
    liq_candle_idx = -1

    min_order_used = base_order_usd
    max_order_used = base_order_usd
    last_order_used = base_order_usd
    is_margin = leverage > 1.0

    last_hour = ts_ms[0] // 3600000
    prev_price = opens[0]

    for i in range(n):
        if liquidated:
            if i % sample_every == 0 or i == n - 1:
                s_idx_arr[s_count] = i
                s_eq_arr[s_count] = max(0.0, usdt_balance)
                s_usdt_arr[s_count] = usdt_balance
                s_open_cost_arr[s_count] = 0.0
                s_borrowed_arr[s_count] = max(0.0, -usdt_balance)
                s_order_arr[s_count] = last_order_used
                s_count += 1
            continue

        if is_margin and hourly_margin_rate > 0.0:
            cur_hour = ts_ms[i] // 3600000
            if cur_hour > last_hour:
                if usdt_balance < 0.0:
                    hours_elapsed = cur_hour - last_hour
                    debt = -usdt_balance
                    interest = debt * ((1.0 + hourly_margin_rate) ** hours_elapsed - 1.0)
                    usdt_balance -= interest
                    total_margin_interest += interest
                last_hour = cur_hour

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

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
                k_high = int(math.floor(_cont_k(mode_int, step, base_price, p0))) + 2
                k_low = int(math.floor(_cont_k(mode_int, step, base_price, p1))) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = _level_price(mode_int, step, base_price, k)
                    if p1 <= pk < p0:
                        idx = k - min_k
                        if 0 <= idx < n_levels and not lot_active[idx]:
                            eq_now = usdt_balance + open_btc * pk
                            if compound_mode and initial_capital > 0.0:
                                order_now = base_order_usd * (eq_now / initial_capital)
                                if order_now < min_order_usd:
                                    order_now = min_order_usd
                            else:
                                order_now = base_order_usd

                            # Check finite Spot cash or Margin buying power
                            can_buy = False
                            if not is_margin:
                                if usdt_balance >= order_now:
                                    can_buy = True
                            else:
                                new_usdt = usdt_balance - order_now
                                if new_usdt >= 0.0:
                                    can_buy = True
                                elif eq_now > 0.0 and (-new_usdt) <= (leverage - 1.0) * eq_now:
                                    can_buy = True

                            if not can_buy:
                                missed_buys += 1
                                continue

                            if order_now < min_order_used:
                                min_order_used = order_now
                            if order_now > max_order_used:
                                max_order_used = order_now
                            last_order_used = order_now

                            btc_gross = order_now / pk
                            buy_fee = order_now * fee_rate
                            btc_recv = btc_gross * (1.0 - fee_rate)

                            lot_active[idx] = True
                            lot_btc[idx] = btc_recv
                            lot_cost[idx] = order_now

                            usdt_balance -= order_now
                            open_btc += btc_recv
                            open_cost += order_now
                            open_lots += 1
                            total_buys += 1
                            total_buy_fees += buy_fee
            else:
                k_low = int(math.floor(_cont_k(mode_int, step, base_price, p0) - tp_grids)) - 2
                k_high = int(math.floor(_cont_k(mode_int, step, base_price, p1) - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = _level_price(mode_int, step, base_price, float(buy_k) + tp_grids)
                        if p0 < pm <= p1:
                            buy_pk = _level_price(mode_int, step, base_price, float(buy_k))
                            btc_qty = lot_btc[idx]
                            cost_usd = lot_cost[idx]

                            gross_proceeds = btc_qty * pm
                            sell_fee = gross_proceeds * fee_rate
                            net_proceeds = gross_proceeds - sell_fee

                            usdt_balance += net_proceeds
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
                            total_sells += 1
                            total_sell_fees += sell_fee
                            gross_profit_closed += cost_usd * (pm / buy_pk - 1.0)
                            realized_pnl += net_proceeds - cost_usd

            prev_price = p1

            if is_margin and p1 == l and usdt_balance < 0.0:
                debt = -usdt_balance
                if debt > peak_borrowed_usd:
                    peak_borrowed_usd = debt
                ml = (open_btc * l) / debt
                if ml < min_margin_level:
                    min_margin_level = ml
                if ml < maintenance_margin_level:
                    liq_gross = open_btc * l
                    liq_fee = liq_gross * fee_rate
                    usdt_balance += liq_gross - liq_fee
                    total_sell_fees += liq_fee
                    open_btc = 0.0
                    open_cost = 0.0
                    open_lots = 0
                    for z in range(n_levels):
                        lot_active[z] = False
                        lot_btc[z] = 0.0
                        lot_cost[z] = 0.0
                    liquidated = True
                    liq_candle_idx = i
                    break

        if is_margin and not liquidated and usdt_balance < 0.0:
            debt = -usdt_balance
            if debt > peak_borrowed_usd:
                peak_borrowed_usd = debt
            ml_close = (open_btc * c) / debt
            if ml_close < min_margin_level:
                min_margin_level = ml_close
            if ml_close < maintenance_margin_level:
                liq_gross = open_btc * c
                liq_fee = liq_gross * fee_rate
                usdt_balance += liq_gross - liq_fee
                total_sell_fees += liq_fee
                open_btc = 0.0
                open_cost = 0.0
                open_lots = 0
                liquidated = True
                liq_candle_idx = i

        if i % sample_every == 0 or i == n - 1:
            s_idx_arr[s_count] = i
            s_eq_arr[s_count] = usdt_balance + open_btc * c
            s_usdt_arr[s_count] = usdt_balance
            s_open_cost_arr[s_count] = open_cost
            s_borrowed_arr[s_count] = max(0.0, -usdt_balance)
            s_order_arr[s_count] = last_order_used
            s_count += 1

    return (
        usdt_balance,
        open_lots,
        open_btc,
        open_cost,
        completed_trades,
        total_buys,
        total_sells,
        missed_buys,
        gross_profit_closed,
        realized_pnl,
        total_buy_fees,
        total_sell_fees,
        total_margin_interest,
        peak_borrowed_usd,
        min_margin_level,
        liquidated,
        liq_candle_idx,
        min_order_used,
        max_order_used,
        s_idx_arr[:s_count],
        s_eq_arr[:s_count],
        s_usdt_arr[:s_count],
        s_open_cost_arr[:s_count],
        s_borrowed_arr[:s_count],
        s_order_arr[:s_count],
    )


def run_wallet_backtest(
    df: pd.DataFrame,
    config: GridConfig,
    initial_capital: float,
    compound_mode: bool = False,
    min_order_usd: float = 10.0,
    sample_every: Optional[int] = None,
) -> WalletBacktestResult:
    """Run finite-wallet Spot/Margin Grid simulation with optional compounding."""
    if df.empty:
        raise ValueError("Empty DataFrame provided.")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be > 0.")

    opens = np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64))
    highs = np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64))
    lows = np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64))
    closes = np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64))

    ts_series = pd.to_datetime(df["timestamp"], utc=True)
    ts_ms = np.ascontiguousarray(ts_series.astype("int64").to_numpy() // 1_000_000)

    n = len(opens)
    if sample_every is None:
        sample_every = max(1, n // 2000)

    if config.tp_grids <= 0.0:
        raise ValueError("tp_grids must be > 0.")

    mode_int = 0 if config.mode == "arithmetic" else 1
    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    if mode_int == 0:
        min_k = int(math.floor(p_min / config.step)) - 5
        max_k = int(math.ceil(p_max / config.step)) + 5
    else:
        log_r = math.log(1.0 + config.step)
        min_k = int(math.floor(math.log(p_min / config.base_price) / log_r)) - 5
        max_k = int(math.ceil(math.log(p_max / config.base_price) / log_r)) + 5
    n_levels = max_k - min_k + 1

    # Uncapped reference run to measure minimum capital required without skipping buys
    spot_ref = _run_grid_numba(
        ts_ms,
        opens,
        highs,
        lows,
        closes,
        mode_int,
        config.step,
        config.base_price,
        config.order_usd,
        config.tp_grids,
        config.fee_rate,
        min_k,
        n_levels,
        sample_every,
        False,
        0.0,
        0.0,
        config.maintenance_margin_level,
    )
    uncapped_spot_cap = max(0.0, -float(spot_ref[0]))

    w_out = _run_wallet_grid_numba(
        ts_ms,
        opens,
        highs,
        lows,
        closes,
        mode_int,
        config.step,
        config.base_price,
        config.order_usd,
        config.tp_grids,
        config.fee_rate,
        min_k,
        n_levels,
        sample_every,
        float(initial_capital),
        float(config.leverage),
        float(config.hourly_margin_rate),
        float(config.maintenance_margin_level),
        bool(compound_mode),
        float(min_order_usd),
    )

    (
        usdt_balance,
        open_lots,
        open_btc,
        open_cost,
        completed_trades,
        total_buys,
        total_sells,
        missed_buys,
        gross_profit_closed,
        realized_pnl,
        total_buy_fees,
        total_sell_fees,
        total_margin_interest,
        peak_borrowed_usd,
        min_margin_level,
        liquidated,
        liq_candle_idx,
        min_order_used,
        max_order_used,
        s_idx_arr,
        s_eq_arr,
        s_usdt_arr,
        s_open_cost_arr,
        s_borrowed_arr,
        s_order_arr,
    ) = w_out

    start_price = float(opens[0])
    end_price = float(closes[-1])
    open_inv_val = float(open_btc * end_price)
    unrealized_pnl = float(open_inv_val - open_cost)
    final_equity = float(usdt_balance + open_inv_val)
    net_pnl = final_equity - initial_capital
    net_roi_pct = (net_pnl / initial_capital) * 100.0
    max_dd_pct = float(_calc_max_drawdown_pct(s_eq_arr))

    total_spot_fees = float(total_buy_fees + total_sell_fees)
    total_all_fees = total_spot_fees + float(total_margin_interest)

    bh_btc = (initial_capital * (1.0 - config.fee_rate)) / start_price
    bh_curve = bh_btc * closes[s_idx_arr]
    bh_final_eq = float(bh_btc * end_price)
    bh_net_pnl = bh_final_eq - initial_capital
    bh_roi_pct = (bh_net_pnl / initial_capital) * 100.0
    bh_max_dd = float(_calc_max_drawdown_pct(bh_curve))

    liq_ts = ts_series.iloc[int(liq_candle_idx)] if liquidated and liq_candle_idx >= 0 else None

    return WalletBacktestResult(
        initial_capital=float(initial_capital),
        final_equity=final_equity,
        net_pnl=net_pnl,
        net_roi_pct=net_roi_pct,
        max_drawdown_pct=max_dd_pct,
        uncapped_spot_capital_needed=uncapped_spot_cap,
        completed_trades=int(completed_trades),
        total_buys=int(total_buys),
        total_sells=int(total_sells),
        missed_buys_capital=int(missed_buys),
        gross_profit=float(gross_profit_closed),
        total_spot_fees=total_spot_fees,
        total_margin_interest=float(total_margin_interest),
        total_all_fees=total_all_fees,
        realized_pnl=float(realized_pnl),
        unrealized_pnl=unrealized_pnl,
        open_lots_count=int(open_lots),
        open_btc_qty=float(open_btc),
        open_inventory_cost=float(open_cost),
        open_inventory_value=open_inv_val,
        final_usdt_balance=float(usdt_balance),
        peak_borrowed_usd=float(peak_borrowed_usd),
        min_margin_level=float(min_margin_level) if peak_borrowed_usd > 0 else float("inf"),
        liquidated=bool(liquidated),
        liquidation_timestamp=liq_ts,
        start_price=start_price,
        end_price=end_price,
        buy_hold_final_equity=bh_final_eq,
        buy_hold_net_pnl=bh_net_pnl,
        buy_hold_roi_pct=bh_roi_pct,
        buy_hold_max_dd_pct=bh_max_dd,
        min_order_usd_used=float(min_order_used),
        max_order_usd_used=float(max_order_used),
        curve_timestamps=ts_series.iloc[s_idx_arr].to_numpy(),
        curve_equity=s_eq_arr,
        curve_bh_equity=bh_curve,
        curve_usdt_balance=s_usdt_arr,
        curve_borrowed_usd=s_borrowed_arr,
        curve_open_cost=s_open_cost_arr,
        curve_order_size=s_order_arr,
    )
