"""Iteration 3: Hybrid Dynamic-Cap Grid + TrendMix & Core-Satellite Optimization.

Tests on full 9.3-year 5m history (2017-08 -> 2026-11, 974,857 candles) + 30 zero-trend rolling windows:
  - H1: Dynamic-Cap Grid (Micro 1% TP3/4 Grid operating inside Trend-Adaptive Max BTC Weight:
        w_bull in [0.60..0.75], w_side in [0.35..0.50], w_bear in [0.00..0.15])
  - H2: Core-Satellite Split (alpha * TrendMix + (1-alpha) * Active Micro-Grid)
  - H3: Tuned TrendMix with Hysteresis & Faster Sideway Band (band 1%-3%)
  - H4: Dual-Confirmation Bear De-Risk (EMA50 < EMA200 & Close < SMA200 -> trim to w_bear)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_iterative_research import REGIMES_9YR, prepare_causal_features, _sim_trend_rebalance
from run_zero_trend_sweep import build_rolling_zero_trend_windows

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


@njit(cache=True)
def _sim_dynamic_cap_grid(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    prev_dc: np.ndarray,
    sma200: np.ndarray,
    sma50: np.ndarray,
    ema21: np.ndarray,
    step: float,
    tp_grids: float,
    base_frac: float,
    w_bull: float,
    w_side: float,
    w_bear: float,
    rebalance_floor: bool,  # If True, also top-up BTC toward target weight in strong Bull if below w_bull * 0.5
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    """Active Micro-Grid constrained by dynamic trend-based Max BTC Weight."""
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
    completed_trades = 0
    sum_btc_w = 0.0

    # Optional initial seed in Bull regime if rebalance_floor is enabled
    if rebalance_floor and prev_dc[0] > sma200[0] and sma50[0] > sma200[0]:
        seed_usd = initial_capital * (w_bull * 0.5)
        btc_seed = (seed_usd * (1.0 - fee_rate)) / opens[0]
        k0 = int(math.floor(math.log(opens[0] / base_price) / log_r))
        idx0 = k0 - min_k
        if 0 <= idx0 < n_levels:
            lot_active[idx0] = True
            lot_btc[idx0] = btc_seed
            lot_cost[idx0] = seed_usd
            usdt_balance -= seed_usd
            open_btc += btc_seed
            open_lots += 1
            total_fees += seed_usd * fee_rate

    peak_eq = initial_capital
    max_dd = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)
    prev_price = opens[0]
    last_day_idx = -1

    for i in range(n):
        if earn_per_candle > 0.0 and usdt_balance > 0.0:
            inc = usdt_balance * earn_per_candle
            usdt_balance += inc
            total_earn += inc

        dc = prev_dc[i]
        s200 = sma200[i]
        s50 = sma50[i]
        e21 = ema21[i]

        # Determine dynamic max BTC weight for current macro regime
        if dc > s200 and s50 > s200:
            w_cap = w_bull
            is_bull = True
        elif dc < s200 and s50 < s200:
            w_cap = w_bear
            is_bull = False
        else:
            w_cap = w_side
            is_bull = False

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

        # Check daily (every 288 candles) if BTC weight exceeds w_cap by >3% buffer (avoids micro-churn)
        day_idx = i // 288
        if day_idx > last_day_idx:
            last_day_idx = day_idx
            eq_o = usdt_balance + open_btc * o
            btc_val_o = open_btc * o
            if eq_o > 0.0 and btc_val_o > (w_cap + 0.03) * eq_o:
                sell_val = btc_val_o - w_cap * eq_o
                if sell_val > 20.0:
                    frac_sell = min(1.0, sell_val / btc_val_o)
                    btc_sold = open_btc * frac_sell
                    gross = btc_sold * o
                    fee = gross * fee_rate
                    usdt_balance += gross - fee
                    total_fees += fee
                    for z in range(n_levels):
                        if lot_active[z]:
                            lot_btc[z] *= (1.0 - frac_sell)
                            lot_cost[z] *= (1.0 - frac_sell)
                            if lot_btc[z] * o < 1.0:
                                lot_active[z] = False
                                lot_btc[z] = 0.0
                                lot_cost[z] = 0.0
                    open_btc -= btc_sold
                    if open_btc < 1e-10:
                        open_btc = 0.0
                        open_lots = 0
            elif rebalance_floor and is_bull and dc > e21 and eq_o > 0.0 and btc_val_o < (w_bull * 0.45) * eq_o:
                # In confirmed Bull, keep at least a core position if Grid hasn't filled dips
                buy_val = (w_bull * 0.55) * eq_o - btc_val_o
                if buy_val > usdt_balance:
                    buy_val = usdt_balance
                if buy_val > 25.0:
                    k_now = int(math.floor(math.log(o / base_price) / log_r))
                    idx_now = k_now - min_k
                    if 0 <= idx_now < n_levels and not lot_active[idx_now]:
                        btc_b = (buy_val / o) * (1.0 - fee_rate)
                        lot_active[idx_now] = True
                        lot_btc[idx_now] = btc_b
                        lot_cost[idx_now] = buy_val
                        usdt_balance -= buy_val
                        open_btc += btc_b
                        open_lots += 1
                        total_fees += buy_val * fee_rate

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
                if w_cap > 0.0:
                    k_high = int(math.floor(math.log(p0 / base_price) / log_r)) + 2
                    k_low = int(math.floor(math.log(p1_t / base_price) / log_r)) - 2
                    for k in range(k_high, k_low - 1, -1):
                        pk = base_price * ((1.0 + step) ** k)
                        if p1_t <= pk < p0:
                            idx = k - min_k
                            if 0 <= idx < n_levels and not lot_active[idx]:
                                eq_now = usdt_balance + open_btc * pk
                                btc_val = open_btc * pk
                                if eq_now <= 0.0 or btc_val >= w_cap * eq_now:
                                    continue
                                order_now = base_frac * usdt_balance
                                if order_now < 10.0:
                                    order_now = 10.0
                                max_add = w_cap * eq_now - btc_val
                                if order_now > max_add:
                                    order_now = max_add
                                if order_now < 10.0 or usdt_balance < order_now:
                                    continue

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
            if dd > max_dd:
                max_dd = dd
            sum_btc_w += (open_btc * c) / eq_close

    final_eq = usdt_balance + open_btc * closes[-1]
    roi = (final_eq - initial_capital) / initial_capital * 100.0
    return roi, max_dd, total_fees, realized_grid_pnl, total_earn, float(completed_trades), (sum_btc_w / n) * 100.0


def main() -> None:
    t0 = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    df = prepare_causal_features(raw)

    init_cap = 5000.0
    fee = 0.001

    dyn_grid_configs = [
        # (label, step, tp, frac, wb, ws, wbr, rebal_floor, earn)
        ("H1a_DynGrid_1%_TP3_60_40_10_NoSeed", 0.010, 3.0, 0.06, 0.60, 0.40, 0.10, False, 0.04),
        ("H1b_DynGrid_1%_TP3_60_40_0_NoSeed", 0.010, 3.0, 0.06, 0.60, 0.40, 0.00, False, 0.04),
        ("H1c_DynGrid_1%_TP4_70_40_10_NoSeed", 0.010, 4.0, 0.06, 0.70, 0.40, 0.10, False, 0.04),
        ("H2a_DynGrid_1%_TP3_60_40_10_BullSeed", 0.010, 3.0, 0.06, 0.60, 0.40, 0.10, True, 0.04),
        ("H2b_DynGrid_1%_TP3_50_30_10_BullSeed", 0.010, 3.0, 0.06, 0.50, 0.30, 0.10, True, 0.04),
        ("H2c_DynGrid_1%_TP3_50_35_0_BullSeed", 0.010, 3.0, 0.06, 0.50, 0.35, 0.00, True, 0.04),
        ("H2d_DynGrid_0.5%_TP4_55_35_5_BullSeed", 0.005, 4.0, 0.06, 0.55, 0.35, 0.05, True, 0.04),
        ("H2e_DynGrid_1.5%_TP3_60_35_5_BullSeed", 0.015, 3.0, 0.06, 0.60, 0.35, 0.05, True, 0.04),
        ("H2f_DynGrid_1%_TP3_65_35_5_BullSeed", 0.010, 3.0, 0.06, 0.65, 0.35, 0.05, True, 0.04),
    ]

    rebal_configs = [
        ("T1_TrendMix_50_30_10_b2%", 0.50, 0.30, 0.10, 0.02),
        ("T2_TrendMix_55_35_05_b2%", 0.55, 0.35, 0.05, 0.02),
        ("T3_TrendMix_60_35_05_b2%", 0.60, 0.35, 0.05, 0.02),
        ("T4_TrendMix_60_35_00_b2%", 0.60, 0.35, 0.00, 0.02),
        ("T5_TrendMix_70_35_05_b2%", 0.70, 0.35, 0.05, 0.02),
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

        for lbl, st, tp, fr, wb, ws, wbr, rf, ea in dyn_grid_configs:
            roi, dd, fees, r_pnl, e_usd, tr, avg_w = _sim_dynamic_cap_grid(
                o, h, l, c, dc, s200, s50, e21, st, tp, fr, wb, ws, wbr, rf, ea, fee, init_cap
            )
            rows.append((reg_name, lbl, round(roi, 2), round(dd, 2), round(roi / max(1.0, dd), 2), round(fees, 2), round(r_pnl, 2), round(e_usd, 2), int(tr), round(avg_w, 1)))

        for lbl, wb, ws, wbr, bd in rebal_configs:
            roi, dd, fees, e_usd, tr, avg_w = _sim_trend_rebalance(
                o, h, l, c, dc, s200, s50, wb, ws, wbr, bd, 0.04, fee, init_cap
            )
            rows.append((reg_name, lbl, round(roi, 2), round(dd, 2), round(roi / max(1.0, dd), 2), round(fees, 2), 0.0, round(e_usd, 2), int(tr), round(avg_w, 1)))

    res_df = pd.DataFrame(rows, columns=["Regime", "Strategy", "ROI%", "MaxDD%", "Calmar", "Fees$", "GridReal$", "Earn4%$", "Trades", "AvgBTC%"])
    res_df.to_csv(OUT_DIR / "iteration3_hybrid_9yr.csv", index=False)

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

    # Also test top hybrid & TrendMix strategies on 30 rolling zero-trend windows (2017-2026)!
    rolls = build_rolling_zero_trend_windows(df, target_n=30)
    z_rows = []
    for lbl, st, tp, fr, wb, ws, wbr, rf, ea in dyn_grid_configs:
        z_rois = []
        for _, si, ei in rolls:
            sub = df.iloc[si:ei]
            roi, _, _, _, _, _, _ = _sim_dynamic_cap_grid(
                np.ascontiguousarray(sub["open"].to_numpy(float)),
                np.ascontiguousarray(sub["high"].to_numpy(float)),
                np.ascontiguousarray(sub["low"].to_numpy(float)),
                np.ascontiguousarray(sub["close"].to_numpy(float)),
                np.ascontiguousarray(sub["prev_close"].to_numpy(float)),
                np.ascontiguousarray(sub["sma200"].to_numpy(float)),
                np.ascontiguousarray(sub["sma50"].to_numpy(float)),
                np.ascontiguousarray(sub["ema21"].to_numpy(float)),
                st, tp, fr, wb, ws, wbr, rf, ea, fee, init_cap,
            )
            z_rois.append(roi)
        za = np.array(z_rois)
        z_rows.append({"Strategy": lbl, "ZeroT_Win%": round(float((za > 0).mean() * 100), 1), "ZeroT_Mean%": round(float(za.mean()), 2), "ZeroT_Min%": round(float(za.min()), 2)})

    for lbl, wb, ws, wbr, bd in rebal_configs:
        z_rois = []
        for _, si, ei in rolls:
            sub = df.iloc[si:ei]
            roi, _, _, _, _, _ = _sim_trend_rebalance(
                np.ascontiguousarray(sub["open"].to_numpy(float)),
                np.ascontiguousarray(sub["high"].to_numpy(float)),
                np.ascontiguousarray(sub["low"].to_numpy(float)),
                np.ascontiguousarray(sub["close"].to_numpy(float)),
                np.ascontiguousarray(sub["prev_close"].to_numpy(float)),
                np.ascontiguousarray(sub["sma200"].to_numpy(float)),
                np.ascontiguousarray(sub["sma50"].to_numpy(float)),
                wb, ws, wbr, bd, 0.04, fee, init_cap,
            )
            z_rois.append(roi)
        za = np.array(z_rois)
        z_rows.append({"Strategy": lbl, "ZeroT_Win%": round(float((za > 0).mean() * 100), 1), "ZeroT_Mean%": round(float(za.mean()), 2), "ZeroT_Min%": round(float(za.min()), 2)})

    z_df = pd.DataFrame(z_rows).set_index("Strategy")
    final_view = comp.join(z_df).sort_values("9Yr_Calmar", ascending=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"[COMPLETED Iteration 3 in {time.perf_counter()-t0:.2f}s] 9.3 Years + {len(rolls)} Zero-Trend Rolling Windows\n")
    print(final_view.round(2).to_string())


if __name__ == "__main__":
    main()
