"""Iterative Quantitative Research (2017-08 to 2026-11, 974k+ 5m candles).

Iteration 1:
  - Decompose PnL into Grid Realized Alpha vs BTC Beta Exposure vs Earn Interest
  - Test across ALL 8 regimes including 2017-2018 (-84%), 2021-2022 (-75%), and 2025-2026 Bear!
Iteration 2:
  - Test 9 strictly causal Anti-Drawdown / All-Weather Grid ideas:
    * Pure Baselines (PCT 1% TP4 FreeCash 6%, PCT 3% TP4 Fixed 4%)
    * Max BTC Weight Cap (30%, 40%, 50%)
    * Bear Buy-Pause (SMA200, GoldenCross SMA50/200)
    * Bear De-Risk / Trend-Exit (Trim BTC inventory when trend breaks + re-enter on recovery)
    * Equity Drawdown Throttling (Cut BTC weight if portfolio DD > 15% / 20%)
    * Volatility-Scaled FreeCash Sizing (14d ATR% inverse scaling)
    * Trend-Scaled Constant-Mix Rebalance (10% Bear / 40% Side / 60% Bull)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

REGIMES_9YR = [
    ("R1_Crash_2017_2018", "2017-12-17", "2018-12-15"),
    ("R2_Accum_2019_2020", "2019-01-01", "2020-09-30"),
    ("R3_Bull_2020_2021", "2020-10-01", "2021-11-10"),
    ("R4_Bear_2021_2022", "2021-11-10", "2022-12-31"),
    ("R5_Sideway_2023", "2023-03-18", "2023-09-29"),
    ("R6_Bull_2023_2025", "2023-10-16", "2025-10-06"),
    ("R7_Bear_2025_2026", "2025-10-06", "2026-11-28"),
    ("R8_Full_9Yr_17_26", "2017-08-17", "2026-11-28"),
]


def prepare_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal daily indicators shifted by 1 completed UTC day."""
    daily = df.set_index("timestamp").resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    c = daily["close"]
    sma200 = c.rolling(200, min_periods=20).mean()
    sma50 = c.rolling(50, min_periods=10).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()

    prev_c = c.shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_c).abs(),
            (daily["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14_pct = (tr.rolling(14, min_periods=5).mean() / c).fillna(0.03)

    ind = pd.DataFrame(
        {
            "prev_close": c.shift(1).bfill(),
            "sma200": sma200.shift(1).bfill(),
            "sma50": sma50.shift(1).bfill(),
            "ema21": ema21.shift(1).bfill(),
            "atr14_pct": atr14_pct.shift(1).bfill(),
        }
    )
    ind.index = ind.index.normalize()
    dates_5m = df["timestamp"].dt.normalize()
    mapped = ind.reindex(dates_5m).ffill().bfill()

    out = df.copy()
    for col in ("prev_close", "sma200", "sma50", "ema21", "atr14_pct"):
        out[col] = mapped[col].to_numpy(dtype=np.float64)
    return out


@njit(cache=True)
def _sim_advanced_grid(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    prev_dc: np.ndarray,
    sma200: np.ndarray,
    sma50: np.ndarray,
    ema21: np.ndarray,
    atr14_pct: np.ndarray,
    step: float,
    tp_grids: float,
    sizing_mode: int,  # 0=Fixed, 1=FreeCash, 2=ATR_Scaled_FreeCash
    base_frac: float,
    max_btc_weight: float,  # <=1.0 caps BTC weight; >1.0 uncapped
    trend_mode: int,
    # 0=None
    # 1=BearPause_SMA200 (pause buys when prev_dc < p1 * sma200)
    # 2=BearPause_GoldenCross (pause buys when sma50 < sma200)
    # 3=DeRisk_SMA200 (pause buys AND trim BTC to <= p2 weight when prev_dc < p1 * sma200)
    # 4=DeRisk_DualTrend (trim BTC to <= p2 when prev_dc < sma200 AND sma50 < sma200; resume when prev_dc > ema21)
    # 5=DeRisk_GoldenCross (trim BTC to <= p2 when sma50 < sma200 AND prev_dc < sma200)
    # 6=DD_Throttle (if eq DD > p1, trim BTC to <= p2 until prev_dc > ema21)
    p1: float,
    p2: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    n = opens.shape[0]
    base_price = 1000.0
    log_r = math.log(1.0 + step)

    p_min = lows[0]
    p_max = highs[0]
    for i in range(1, n):
        if lows[i] < p_min:
            p_min = lows[i]
        if highs[i] > p_max:
            p_max = highs[i]

    min_k = int(math.floor(math.log(p_min / base_price) / log_r)) - 5
    max_k = int(math.ceil(math.log(p_max / base_price) / log_r)) + 5
    n_levels = max_k - min_k + 1

    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    usdt_balance = initial_capital
    open_btc = 0.0
    open_lots = 0
    total_fees = 0.0
    total_earn = 0.0
    realized_grid_pnl = 0.0
    derisk_pnl = 0.0
    completed_trades = 0
    sum_btc_weight = 0.0

    peak_eq = initial_capital
    max_dd_pct = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)
    prev_price = opens[0]
    in_dd_throttle = False

    for i in range(n):
        if earn_per_candle > 0.0 and usdt_balance > 0.0:
            e_inc = usdt_balance * earn_per_candle
            usdt_balance += e_inc
            total_earn += e_inc

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]
        dc = prev_dc[i]
        s200 = sma200[i]
        s50 = sma50[i]
        e21 = ema21[i]
        atr = atr14_pct[i]

        # Daily / candle trend state evaluation
        allow_buy = True
        trim_target_weight = 2.0  # > 1 means no forced trim

        if trend_mode == 1:
            if dc < p1 * s200:
                allow_buy = False
        elif trend_mode == 2:
            if s50 < s200:
                allow_buy = False
        elif trend_mode == 3:
            if dc < p1 * s200:
                allow_buy = False
                trim_target_weight = p2
        elif trend_mode == 4:
            if dc < s200 and s50 < s200:
                allow_buy = False
                trim_target_weight = p2
            elif dc < s200 and dc < e21:
                allow_buy = False
        elif trend_mode == 5:
            if dc < s200 and s50 < s200:
                allow_buy = False
                trim_target_weight = p2
        elif trend_mode == 6:
            eq_o = usdt_balance + open_btc * o
            cur_dd = (peak_eq - eq_o) / peak_eq if peak_eq > 0.0 else 0.0
            if cur_dd > p1:
                in_dd_throttle = True
            elif in_dd_throttle and dc > e21 and dc > s50:
                in_dd_throttle = False
            if in_dd_throttle:
                allow_buy = False
                trim_target_weight = p2

        # Execute forced de-risk trim at candle open if BTC weight exceeds trim_target_weight
        if trim_target_weight <= 1.0 and open_btc > 0.0:
            eq_o = usdt_balance + open_btc * o
            btc_val_o = open_btc * o
            if eq_o > 0.0 and btc_val_o > trim_target_weight * eq_o:
                sell_val_needed = btc_val_o - trim_target_weight * eq_o
                if sell_val_needed > 20.0:
                    frac_to_sell = sell_val_needed / btc_val_o
                    if frac_to_sell > 1.0:
                        frac_to_sell = 1.0
                    btc_sold = open_btc * frac_to_sell
                    gross = btc_sold * o
                    fee = gross * fee_rate
                    net = gross - fee
                    usdt_balance += net
                    total_fees += fee
                    # Scale down active lots proportionally (or clear if ~100% sold)
                    cost_sold = 0.0
                    for z in range(n_levels):
                        if lot_active[z]:
                            c_part = lot_cost[z] * frac_to_sell
                            cost_sold += c_part
                            lot_btc[z] *= (1.0 - frac_to_sell)
                            lot_cost[z] *= (1.0 - frac_to_sell)
                            if lot_btc[z] * o < 1.0:
                                lot_active[z] = False
                                lot_btc[z] = 0.0
                                lot_cost[z] = 0.0
                    derisk_pnl += net - cost_sold
                    open_btc -= btc_sold
                    if open_btc < 1e-10:
                        open_btc = 0.0
                        open_lots = 0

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
            p1_t = p_targets[seg]
            if p1_t == p0:
                continue

            if p1_t < p0:
                if allow_buy:
                    k_high = int(math.floor(math.log(p0 / base_price) / log_r)) + 2
                    k_low = int(math.floor(math.log(p1_t / base_price) / log_r)) - 2
                    for k in range(k_high, k_low - 1, -1):
                        pk = base_price * ((1.0 + step) ** k)
                        if p1_t <= pk < p0:
                            idx = k - min_k
                            if 0 <= idx < n_levels and not lot_active[idx]:
                                eq_now = usdt_balance + open_btc * pk
                                if max_btc_weight <= 1.0 and eq_now > 0.0:
                                    if (open_btc * pk) / eq_now >= max_btc_weight:
                                        continue

                                if sizing_mode == 0:
                                    order_now = base_frac * initial_capital
                                elif sizing_mode == 1:
                                    order_now = base_frac * usdt_balance
                                else:
                                    # ATR-scaled FreeCash: target base_frac at 3% ATR, smaller when ATR spikes
                                    scale = 0.03 / (atr if atr > 0.01 else 0.01)
                                    if scale > 1.5:
                                        scale = 1.5
                                    if scale < 0.35:
                                        scale = 0.35
                                    order_now = (base_frac * scale) * usdt_balance

                                if order_now < 10.0:
                                    order_now = 10.0
                                if usdt_balance < order_now:
                                    continue

                                if max_btc_weight <= 1.0 and eq_now > 0.0:
                                    max_add = max_btc_weight * eq_now - open_btc * pk
                                    if max_add < 10.0:
                                        continue
                                    if order_now > max_add:
                                        order_now = max_add

                                btc_recv = (order_now / pk) * (1.0 - fee_rate)
                                total_fees += order_now * fee_rate
                                lot_active[idx] = True
                                lot_btc[idx] = btc_recv
                                lot_cost[idx] = order_now
                                usdt_balance -= order_now
                                open_btc += btc_recv
                                open_lots += 1
            else:
                k_low = int(math.floor(math.log(p0 / base_price) / log_r - tp_grids)) - 2
                k_high = int(math.floor(math.log(p1_t / base_price) / log_r - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = base_price * ((1.0 + step) ** (float(buy_k) + tp_grids))
                        if p0 < pm <= p1_t:
                            btc_qty = lot_btc[idx]
                            cost_usd = lot_cost[idx]
                            gross = btc_qty * pm
                            sell_fee = gross * fee_rate
                            net = gross - sell_fee
                            usdt_balance += net
                            open_btc -= btc_qty
                            open_lots -= 1
                            if open_lots == 0:
                                open_btc = 0.0
                            lot_active[idx] = False
                            lot_btc[idx] = 0.0
                            lot_cost[idx] = 0.0
                            completed_trades += 1
                            total_fees += sell_fee
                            realized_grid_pnl += net - cost_usd

            prev_price = p1_t

        eq_close = usdt_balance + open_btc * c
        if eq_close > peak_eq:
            peak_eq = eq_close
        if peak_eq > 0.0:
            dd = (peak_eq - eq_close) / peak_eq * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd
            sum_btc_weight += (open_btc * c) / eq_close

    end_price = closes[-1]
    final_eq = usdt_balance + open_btc * end_price
    open_cost_rem = 0.0
    for z in range(n_levels):
        if lot_active[z]:
            open_cost_rem += lot_cost[z]
    unrealized_pnl = open_btc * end_price - open_cost_rem

    roi = (final_eq - initial_capital) / initial_capital * 100.0
    avg_btc_w = (sum_btc_weight / n) * 100.0
    return (
        roi,
        max_dd_pct,
        total_fees,
        realized_grid_pnl,
        derisk_pnl,
        unrealized_pnl,
        total_earn,
        float(completed_trades),
        avg_btc_w,
    )


@njit(cache=True)
def _sim_trend_rebalance(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    prev_dc: np.ndarray,
    sma200: np.ndarray,
    sma50: np.ndarray,
    w_bull: float,
    w_side: float,
    w_bear: float,
    band: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    """Trend-Scaled Constant-Mix Rebalance (Shannon + Macro Regime)."""
    n = opens.shape[0]
    p0 = opens[0]
    w0 = w_side
    if prev_dc[0] > sma200[0] and sma50[0] > sma200[0]:
        w0 = w_bull
    elif prev_dc[0] < sma200[0] and sma50[0] < sma200[0]:
        w0 = w_bear

    usdt = initial_capital * (1.0 - w0)
    btc = (initial_capital * w0 * (1.0 - fee_rate)) / p0 if w0 > 0.0 else 0.0
    total_fees = initial_capital * w0 * fee_rate
    total_earn = 0.0
    trades = 1 if w0 > 0.0 else 0
    sum_w = 0.0
    peak_eq = initial_capital
    max_dd = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            inc = usdt * earn_per_candle
            usdt += inc
            total_earn += inc

        dc = prev_dc[i]
        s200 = sma200[i]
        s50 = sma50[i]
        target_w = w_side
        if dc > s200 and s50 > s200:
            target_w = w_bull
        elif dc < s200 and s50 < s200:
            target_w = w_bear

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

        pts = np.empty(4, dtype=np.float64)
        pts[0] = o
        if c >= o:
            pts[1] = l
            pts[2] = h
        else:
            pts[1] = h
            pts[2] = l
        pts[3] = c

        for s in range(4):
            p = pts[s]
            btc_val = btc * p
            eq = usdt + btc_val
            if eq <= 0.0:
                continue
            w_now = btc_val / eq
            if w_now > target_w + band:
                ex = btc_val - target_w * eq
                if ex >= 15.0:
                    fee = ex * fee_rate
                    btc -= ex / p
                    usdt += ex - fee
                    total_fees += fee
                    trades += 1
            elif w_now < target_w - band:
                need = target_w * eq - btc_val
                if need > usdt:
                    need = usdt
                if need >= 15.0:
                    fee = need * fee_rate
                    btc += (need - fee) / p
                    usdt -= need
                    total_fees += fee
                    trades += 1

        eq_c = usdt + btc * c
        if eq_c > peak_eq:
            peak_eq = eq_c
        if peak_eq > 0.0:
            dd = (peak_eq - eq_c) / peak_eq * 100.0
            if dd > max_dd:
                max_dd = dd
            sum_w += (btc * c) / eq_c

    final_eq = usdt + btc * closes[-1]
    roi = (final_eq - initial_capital) / initial_capital * 100.0
    return roi, max_dd, total_fees, total_earn, float(trades), (sum_w / n) * 100.0


def main() -> None:
    t0 = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    df = prepare_causal_features(raw)

    init_cap = 5000.0
    fee = 0.001

    # Grid strategies to test
    # (label, step, tp, s_mode, frac, max_btc_w, t_mode, p1, p2, earn)
    grid_configs = [
        ("01_Pure_0.5%_TP4_FC6_Earn4", 0.005, 4.0, 1, 0.06, 2.0, 0, 0.0, 0.0, 0.04),
        ("02_Pure_1.5%_TP4_FC6_Earn4", 0.015, 4.0, 1, 0.06, 2.0, 0, 0.0, 0.0, 0.04),
        ("03_Pure_3.0%_TP4_Fix4_Earn4", 0.030, 4.0, 0, 0.04, 2.0, 0, 0.0, 0.0, 0.04),
        ("04_MaxW30_1.0%_TP3_FC6_Earn4", 0.010, 3.0, 1, 0.06, 0.30, 0, 0.0, 0.0, 0.04),
        ("05_MaxW40_1.0%_TP3_FC6_Earn4", 0.010, 3.0, 1, 0.06, 0.40, 0, 0.0, 0.0, 0.04),
        ("06_MaxW50_1.0%_TP3_FC6_Earn4", 0.010, 3.0, 1, 0.06, 0.50, 0, 0.0, 0.0, 0.04),
        ("07_BearPause_SMA200_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 1, 1.00, 0.0, 0.04),
        ("08_BearPause_GC_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 2, 0.0, 0.0, 0.04),
        ("09_DeRisk_SMA200_to0%_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 3, 1.00, 0.00, 0.04),
        ("10_DeRisk_SMA200_to20%_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 3, 1.00, 0.20, 0.04),
        ("11_DeRisk_SMA200_95_to15%_0.5%_TP4", 0.005, 4.0, 1, 0.06, 2.0, 3, 0.95, 0.15, 0.04),
        ("12_DeRisk_Dual_to15%_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 4, 0.0, 0.15, 0.04),
        ("13_DeRisk_GC_to0%_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 5, 0.0, 0.00, 0.04),
        ("14_DeRisk_GC_to20%_0.5%_TP4", 0.005, 4.0, 1, 0.06, 2.0, 5, 0.0, 0.20, 0.04),
        ("15_DDThrottle_15%_to20%_1%_TP4", 0.010, 4.0, 1, 0.06, 2.0, 6, 0.15, 0.20, 0.04),
        ("16_DDThrottle_20%_to20%_0.5%_TP4", 0.005, 4.0, 1, 0.06, 2.0, 6, 0.20, 0.20, 0.04),
        ("17_ATR_Scaled_1%_TP4_DeRisk20%", 0.010, 4.0, 2, 0.06, 2.0, 3, 0.97, 0.20, 0.04),
    ]

    rebal_configs = [
        ("18_TrendMix_60Bull_35Side_0Bear_b3%", 0.60, 0.35, 0.00, 0.03),
        ("19_TrendMix_60Bull_35Side_15Bear_b3%", 0.60, 0.35, 0.15, 0.03),
        ("20_TrendMix_50Bull_30Side_10Bear_b2%", 0.50, 0.30, 0.10, 0.02),
    ]

    rows = []
    for reg_name, s_d, e_d in REGIMES_9YR:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        o = np.ascontiguousarray(sub["open"].to_numpy(float))
        h = np.ascontiguousarray(sub["high"].to_numpy(float))
        l = np.ascontiguousarray(sub["low"].to_numpy(float))
        c = np.ascontiguousarray(sub["close"].to_numpy(float))
        dc = np.ascontiguousarray(sub["prev_close"].to_numpy(float))
        s200 = np.ascontiguousarray(sub["sma200"].to_numpy(float))
        s50 = np.ascontiguousarray(sub["sma50"].to_numpy(float))
        e21 = np.ascontiguousarray(sub["ema21"].to_numpy(float))
        atr = np.ascontiguousarray(sub["atr14_pct"].to_numpy(float))

        # Buy & Hold benchmark
        bh_btc = (init_cap * (1.0 - fee)) / float(o[0])
        bh_curve = bh_btc * c
        bh_peak = np.maximum.accumulate(bh_curve)
        bh_dd = float(((bh_peak - bh_curve) / bh_peak * 100.0).max())
        bh_roi = (float(bh_curve[-1]) - init_cap) / init_cap * 100.0
        rows.append((
            reg_name, "00_Buy_and_Hold_1x", round(bh_roi, 2), round(bh_dd, 2),
            round(bh_roi / max(1.0, bh_dd), 2), round(init_cap * fee, 2),
            0.0, 0.0, round(float(bh_curve[-1]) - init_cap, 2), 0.0, 1, 100.0,
        ))

        for lbl, st, tp, sm, fr, mw, tm, p1, p2, ea in grid_configs:
            roi, dd, f_usd, r_pnl, dr_pnl, un_pnl, e_usd, tr, avg_w = _sim_advanced_grid(
                o, h, l, c, dc, s200, s50, e21, atr,
                st, tp, sm, fr, mw, tm, p1, p2, ea, fee, init_cap,
            )
            rows.append((
                reg_name, lbl, round(roi, 2), round(dd, 2), round(roi / max(1.0, dd), 2),
                round(f_usd, 2), round(r_pnl, 2), round(dr_pnl, 2), round(un_pnl, 2),
                round(e_usd, 2), int(tr), round(avg_w, 1),
            ))

        for lbl, wb, ws, wbr, bd in rebal_configs:
            roi, dd, f_usd, e_usd, tr, avg_w = _sim_trend_rebalance(
                o, h, l, c, dc, s200, s50, wb, ws, wbr, bd, 0.04, fee, init_cap
            )
            rows.append((
                reg_name, lbl, round(roi, 2), round(dd, 2), round(roi / max(1.0, dd), 2),
                round(f_usd, 2), 0.0, 0.0, 0.0, round(e_usd, 2), int(tr), round(avg_w, 1),
            ))

    res_df = pd.DataFrame(
        rows,
        columns=[
            "Regime", "Strategy", "ROI%", "MaxDD%", "Calmar", "Fees$",
            "Grid_Realized$", "DeRisk_PnL$", "Unrealized$", "Earn4%$", "Trades", "AvgBTC%",
        ],
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_DIR / "iterative_research_9yr.csv", index=False)

    piv_r = res_df.pivot(index="Strategy", columns="Regime", values="ROI%")
    piv_d = res_df.pivot(index="Strategy", columns="Regime", values="MaxDD%")

    comp = pd.DataFrame(index=piv_r.index)
    comp["9Yr_ROI%"] = piv_r["R8_Full_9Yr_17_26"]
    comp["9Yr_DD%"] = piv_d["R8_Full_9Yr_17_26"]
    comp["9Yr_Calmar"] = (comp["9Yr_ROI%"] / comp["9Yr_DD%"].clip(lower=1)).round(2)
    comp["Crash18%"] = piv_r["R1_Crash_2017_2018"]
    comp["Accum19%"] = piv_r["R2_Accum_2019_2020"]
    comp["Bull20%"] = piv_r["R3_Bull_2020_2021"]
    comp["Bear22%"] = piv_r["R4_Bear_2021_2022"]
    comp["Side23%"] = piv_r["R5_Sideway_2023"]
    comp["Bull24_25%"] = piv_r["R6_Bull_2023_2025"]
    comp["Bear25_26%"] = piv_r["R7_Bear_2025_2026"]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"[COMPLETED in {time.perf_counter()-t0:.2f}s] 9.3-Year Full History (2017-08 -> 2026-11, 974,857 candles)\n")
    print("=== 1. ALL STRATEGIES ACROSS ALL 8 REAL REGIMES (SORTED BY 9-YEAR CALMAR) ===")
    print(comp.sort_values("9Yr_Calmar", ascending=False).round(2).to_string())

    print("\n=== 2. ALPHA vs BETA DECOMPOSITION ON FULL 9.3-YEAR RUN (2017-2026, Init = $5,000) ===")
    r8 = res_df[res_df["Regime"] == "R8_Full_9Yr_17_26"].sort_values("Calmar", ascending=False)
    print(r8.drop(columns=["Regime"]).to_string(index=False))

    print("\n=== 3. REGIME PRICE CONTEXT ===")
    for reg_name, s_d, e_d in REGIMES_9YR:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        po, pc = float(sub["open"].iloc[0]), float(sub["close"].iloc[-1])
        print(f"  {reg_name:22s}: ${po:,.0f} -> ${pc:,.0f} ({(pc/po-1)*100:+.1f}%) | Low ${sub['low'].min():,.0f} / High ${sub['high'].max():,.0f}")


if __name__ == "__main__":
    main()
