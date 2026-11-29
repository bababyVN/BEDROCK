"""Golden Key Search: Fixed USD vs Percentage Grid + Causal Dynamic Buy Caps.

Uses Numba multi-core prange to test 7,000+ configurations across:
  - All 5 market regimes (Uptrend, Downtrend, Sideway, Bull ETF, Full 6-Year 2020-2026)
  - 20 rolling zero-trend (P_start ~= P_end) out-of-sample windows

Compares:
  - Grid type: Fixed USD ($200, $500, $1000, $1500, $2000) vs Percentage (0.5%, 1%, 1.5%, 2%, 3%)
  - TP_Grids: 1.0, 2.0, 3.0, 4.0
  - Sizing: Fixed (2%, 4%), Pct_FreeCash (4%, 6%), Pct_Equity (3%)
  - Causal Dynamic Buy Cap Filters (0 lookahead):
      0: No_Cap (Infinity Grid)
      1: Static_Cap_+10pct (pk <= 1.10 * P_start)
      2: EMA200d_x1.00 (pk <= EMA_200d)
      3: EMA200d_x1.15 (pk <= 1.15 * EMA_200d)
      4: EMA200d_x1.30 (pk <= 1.30 * EMA_200d)
      5: PeakDrop_5pct  (pk <= 0.95 * running_ATH)
      6: PeakDrop_10pct (pk <= 0.90 * running_ATH)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from run_zero_trend_sweep import build_rolling_zero_trend_windows

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

REGIMES = [
    ("1_Uptrend_2020_2021", "2020-10-01", "2021-11-10"),
    ("2_Downtrend_2021_2022", "2021-11-10", "2022-12-31"),
    ("3_Sideway_2023", "2023-03-18", "2023-09-29"),
    ("4_Bull_ETF_2023_2025", "2023-10-16", "2025-01-20"),
    ("5_Full_6Yr_2020_2026", "2020-01-01", "2026-01-01"),
]


@njit(cache=True)
def _lvl_p(mode_int: int, step: float, base_price: float, k: float) -> float:
    if mode_int == 0:
        return k * step
    return base_price * ((1.0 + step) ** k)


@njit(cache=True)
def _ck(mode_int: int, step: float, base_price: float, p: float) -> float:
    if mode_int == 0:
        return p / step
    return math.log(p / base_price) / math.log(1.0 + step)


@njit(cache=True)
def _sim_single_config(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    ema200: np.ndarray,
    mode_int: int,
    step: float,
    base_price: float,
    tp_grids: float,
    sizing_type: int,  # 0=Fixed, 1=FreeCash, 2=Equity
    sizing_frac: float,
    cap_mode: int,  # 0=None, 1=Static+10%, 2=EMA*1.0, 3=EMA*1.15, 4=EMA*1.30, 5=Peak*0.95, 6=Peak*0.90
    fee_rate: float,
    initial_capital: float,
):
    n = opens.shape[0]
    p_min = lows[0]
    p_max = highs[0]
    for i in range(1, n):
        if lows[i] < p_min:
            p_min = lows[i]
        if highs[i] > p_max:
            p_max = highs[i]

    min_k = int(math.floor(_ck(mode_int, step, base_price, p_min))) - 5
    max_k = int(math.ceil(_ck(mode_int, step, base_price, p_max))) + 5
    n_levels = max_k - min_k + 1

    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    usdt_balance = initial_capital
    open_btc = 0.0
    open_lots = 0
    total_fees = 0.0
    completed_trades = 0
    missed_buys = 0

    p0_init = opens[0]
    running_peak = p0_init
    peak_eq = initial_capital
    max_dd_pct = 0.0
    prev_price = p0_init

    for i in range(n):
        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]
        if h > running_peak:
            running_peak = h
        ema_val = ema200[i]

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
                k_high = int(math.floor(_ck(mode_int, step, base_price, p0))) + 2
                k_low = int(math.floor(_ck(mode_int, step, base_price, p1))) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = _lvl_p(mode_int, step, base_price, float(k))
                    if p1 <= pk < p0:
                        # Causal cap filter check
                        if cap_mode == 1 and pk > p0_init * 1.10:
                            continue
                        elif cap_mode == 2 and pk > ema_val:
                            continue
                        elif cap_mode == 3 and pk > ema_val * 1.15:
                            continue
                        elif cap_mode == 4 and pk > ema_val * 1.30:
                            continue
                        elif cap_mode == 5 and pk > running_peak * 0.95:
                            continue
                        elif cap_mode == 6 and pk > running_peak * 0.90:
                            continue

                        idx = k - min_k
                        if 0 <= idx < n_levels and not lot_active[idx]:
                            if sizing_type == 0:
                                order_now = sizing_frac * initial_capital
                            elif sizing_type == 1:
                                order_now = sizing_frac * usdt_balance
                            else:
                                order_now = sizing_frac * (usdt_balance + open_btc * pk)

                            if order_now < 10.0:
                                order_now = 10.0
                            if usdt_balance < order_now:
                                missed_buys += 1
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
                k_low = int(math.floor(_ck(mode_int, step, base_price, p0) - tp_grids)) - 2
                k_high = int(math.floor(_ck(mode_int, step, base_price, p1) - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = _lvl_p(mode_int, step, base_price, float(buy_k) + tp_grids)
                        if p0 < pm <= p1:
                            btc_qty = lot_btc[idx]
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

            prev_price = p1

        eq_close = usdt_balance + open_btc * c
        if eq_close > peak_eq:
            peak_eq = eq_close
        if peak_eq > 0.0:
            dd = (peak_eq - eq_close) / peak_eq * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    final_eq = usdt_balance + open_btc * closes[-1]
    roi = (final_eq - initial_capital) / initial_capital * 100.0
    return roi, max_dd_pct, total_fees, float(completed_trades), float(missed_buys)


@njit(parallel=True, cache=True)
def _batch_eval_parallel(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    ema200: np.ndarray,
    mode_arr: np.ndarray,
    step_arr: np.ndarray,
    tp_arr: np.ndarray,
    stype_arr: np.ndarray,
    sfrac_arr: np.ndarray,
    cap_arr: np.ndarray,
    base_price: float,
    fee_rate: float,
    initial_capital: float,
):
    m = mode_arr.shape[0]
    out_roi = np.empty(m, dtype=np.float64)
    out_dd = np.empty(m, dtype=np.float64)
    out_fees = np.empty(m, dtype=np.float64)
    out_trades = np.empty(m, dtype=np.float64)
    out_missed = np.empty(m, dtype=np.float64)

    for idx in prange(m):
        roi, dd, fees, tr, ms = _sim_single_config(
            opens, highs, lows, closes, ema200,
            mode_arr[idx], step_arr[idx], base_price, tp_arr[idx],
            stype_arr[idx], sfrac_arr[idx], cap_arr[idx],
            fee_rate, initial_capital,
        )
        out_roi[idx] = roi
        out_dd[idx] = dd
        out_fees[idx] = fees
        out_trades[idx] = tr
        out_missed[idx] = ms

    return out_roi, out_dd, out_fees, out_trades, out_missed


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_parquet(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # Causal 200-day EMA on 5m candles (200 * 288 = 57,600 candles)
    df["ema200d"] = df["close"].ewm(span=200 * 288, adjust=False).mean()

    grid_specs = [
        (0, 200.0, "USD_$200"),
        (0, 500.0, "USD_$500"),
        (0, 1000.0, "USD_$1000"),
        (0, 1500.0, "USD_$1500"),
        (0, 2000.0, "USD_$2000"),
        (1, 0.005, "PCT_0.5%"),
        (1, 0.010, "PCT_1.0%"),
        (1, 0.015, "PCT_1.5%"),
        (1, 0.020, "PCT_2.0%"),
        (1, 0.030, "PCT_3.0%"),
    ]
    tps = [1.0, 2.0, 3.0, 4.0]
    sizings = [
        (0, 0.02, "Fixed_2%"),
        (0, 0.04, "Fixed_4%"),
        (1, 0.04, "FreeCash_4%"),
        (1, 0.06, "FreeCash_6%"),
        (2, 0.03, "Equity_3%"),
    ]
    caps = [
        (0, "No_Cap"),
        (1, "Static_Cap+10%"),
        (2, "EMA200_x1.00"),
        (3, "EMA200_x1.15"),
        (4, "EMA200_x1.30"),
        (5, "PeakDrop_5%"),
        (6, "PeakDrop_10%"),
    ]

    meta = []
    for m_i, st, g_lbl in grid_specs:
        for tp in tps:
            for s_t, s_f, s_lbl in sizings:
                for c_m, c_lbl in caps:
                    meta.append((m_i, st, g_lbl, tp, s_t, s_f, s_lbl, c_m, c_lbl))

    m_arr = np.array([x[0] for x in meta], dtype=np.int64)
    st_arr = np.array([x[1] for x in meta], dtype=np.float64)
    tp_arr = np.array([x[3] for x in meta], dtype=np.float64)
    stype_arr = np.array([x[4] for x in meta], dtype=np.int64)
    sfrac_arr = np.array([x[5] for x in meta], dtype=np.float64)
    cap_arr = np.array([x[7] for x in meta], dtype=np.int64)

    n_cfg = len(meta)
    base_price = 1000.0
    fee_rate = 0.001
    init_cap = 5000.0

    all_rows = []
    total_runs = 0

    for reg_name, s_d, e_d in REGIMES:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        o = np.ascontiguousarray(sub["open"].to_numpy(dtype=np.float64))
        h = np.ascontiguousarray(sub["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(sub["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(sub["close"].to_numpy(dtype=np.float64))
        e200 = np.ascontiguousarray(sub["ema200d"].to_numpy(dtype=np.float64))

        rois, dds, fees, trades, missed = _batch_eval_parallel(
            o, h, l, c, e200, m_arr, st_arr, tp_arr, stype_arr, sfrac_arr, cap_arr,
            base_price, fee_rate, init_cap,
        )
        total_runs += n_cfg
        for i in range(n_cfg):
            all_rows.append((
                reg_name, meta[i][2], meta[i][3], meta[i][6], meta[i][8],
                round(float(rois[i]), 2), round(float(dds[i]), 2),
                round(float(fees[i]), 2), int(trades[i]), int(missed[i]),
            ))

    res_df = pd.DataFrame(
        all_rows,
        columns=["Regime", "Grid", "TP", "Sizing", "CapFilter", "ROI%", "MaxDD%", "Fees$", "Trades", "Missed"],
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_DIR / "golden_key_search.csv", index=False)

    piv_roi = res_df.pivot_table(index=["Grid", "TP", "Sizing", "CapFilter"], columns="Regime", values="ROI%")
    piv_dd = res_df.pivot_table(index=["Grid", "TP", "Sizing", "CapFilter"], columns="Regime", values="MaxDD%")

    # Composite Golden Key score:
    # Balance 6-Year ROI, Sideway ROI, Downtrend Resilience, and Worst MaxDD
    summary = pd.DataFrame(index=piv_roi.index)
    summary["6Yr_ROI%"] = piv_roi["5_Full_6Yr_2020_2026"]
    summary["6Yr_Final$"] = (init_cap * (1.0 + summary["6Yr_ROI%"] / 100.0)).round(0)
    summary["6Yr_MaxDD%"] = piv_dd["5_Full_6Yr_2020_2026"]
    summary["Sideway_ROI%"] = piv_roi["3_Sideway_2023"]
    summary["Up20_ROI%"] = piv_roi["1_Uptrend_2020_2021"]
    summary["BullETF_ROI%"] = piv_roi["4_Bull_ETF_2023_2025"]
    summary["Down22_ROI%"] = piv_roi["2_Downtrend_2021_2022"]
    summary["Calmar_6Yr"] = (summary["6Yr_ROI%"] / summary["6Yr_MaxDD%"].clip(lower=1.0)).round(2)

    # Also test top 25 configs on 20 rolling zero-trend windows
    rolls = build_rolling_zero_trend_windows(df, target_n=25)
    top_idxs = summary.sort_values("Calmar_6Yr", ascending=False).head(15).index.tolist()
    top_roi_idxs = summary.sort_values("6Yr_ROI%", ascending=False).head(10).index.tolist()
    eval_keys = list(dict.fromkeys(top_idxs + top_roi_idxs))

    key_to_meta = {(x[2], x[3], x[6], x[8]): x for x in meta}
    roll_stats = []
    for k_tuple in eval_keys:
        m_i, st, _, tp, s_t, s_f, _, c_m, _ = key_to_meta[k_tuple]
        r_rois = []
        r_dds = []
        for _, s_i, e_i in rolls:
            sub = df.iloc[s_i:e_i]
            total_runs += 1
            roi, dd, _, _, _ = _sim_single_config(
                np.ascontiguousarray(sub["open"].to_numpy(float)),
                np.ascontiguousarray(sub["high"].to_numpy(float)),
                np.ascontiguousarray(sub["low"].to_numpy(float)),
                np.ascontiguousarray(sub["close"].to_numpy(float)),
                np.ascontiguousarray(sub["ema200d"].to_numpy(float)),
                m_i, st, base_price, tp, s_t, s_f, c_m, fee_rate, init_cap,
            )
            r_rois.append(roi)
            r_dds.append(dd)
        ra = np.array(r_rois)
        roll_stats.append({
            "Grid": k_tuple[0], "TP": k_tuple[1], "Sizing": k_tuple[2], "CapFilter": k_tuple[3],
            "6Yr_ROI%": summary.loc[k_tuple, "6Yr_ROI%"],
            "6Yr_Final$": summary.loc[k_tuple, "6Yr_Final$"],
            "6Yr_MaxDD%": summary.loc[k_tuple, "6Yr_MaxDD%"],
            "Calmar_6Yr": summary.loc[k_tuple, "Calmar_6Yr"],
            "Sideway%": summary.loc[k_tuple, "Sideway_ROI%"],
            "Down22%": summary.loc[k_tuple, "Down22_ROI%"],
            "ZeroT_Win%": round(float((ra > 0).mean() * 100.0), 1),
            "ZeroT_Mean%": round(float(ra.mean()), 2),
            "ZeroT_Min%": round(float(ra.min()), 2),
        })

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 230)
    print(f"[COMPLETED] {total_runs:,} real 5m backtests in {time.perf_counter() - t0:.2f}s!\n")

    print("=== 1. FIXED USD vs PERCENTAGE GRID (Average & Best across No_Cap / EMA200 / FreeCash) ===")
    summary_reset = summary.reset_index()
    summary_reset["GridType"] = np.where(summary_reset["Grid"].str.startswith("USD"), "Fixed_USD", "Percent_%")
    print(summary_reset.groupby("GridType")[["6Yr_ROI%", "6Yr_MaxDD%", "Calmar_6Yr", "Sideway_ROI%", "Down22_ROI%"]].agg(["mean", "max"]).round(2).to_string())

    print("\n=== 2. BEST BY 6-YEAR CALMAR (ROI / MaxDD) — TOP 15 ===")
    print(summary.sort_values("Calmar_6Yr", ascending=False).head(15).to_string())

    print("\n=== 3. BEST BY RAW 6-YEAR ROI% — TOP 15 ===")
    print(summary.sort_values("6Yr_ROI%", ascending=False).head(15).to_string())

    print("\n=== 4. GOLDEN KEY MATRIX: ALL-ROUNDER PERFORMANCE (6-Year + Regimes + 20 Zero-Trend Rolling Windows) ===")
    print(pd.DataFrame(roll_stats).sort_values("Calmar_6Yr", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
