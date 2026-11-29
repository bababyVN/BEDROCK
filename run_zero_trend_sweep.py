"""Massive Zero-Trend (P_start ~= P_end) Empirical Sweep on Real BTCUSDT 5m Data.

Eliminates trend bias by testing ONLY real historical windows where P_end ~= P_start:
  1. Sideway_2023         (2023-03-18 -> 2023-09-29, 195d, -0.002%)
  2. V_Shape_Bear22_23    (2022-05-05 -> 2023-11-18, 562d, +0.041%, Low -57.7%)
  3. V_Shape_Macro21_24   (2021-04-14 -> 2024-05-13, 1125d, -0.031%, Low -75.4%)
  4. InvV_Pump20_22       (2020-12-20 -> 2022-07-19, 576d, -0.251%, High +194.2%)
  5. InvV_Pump21_22       (2021-01-05 -> 2022-05-08, 488d, +0.262%, High +103.2%)

Tests 4 architectures across parameter grids:
  - A1: Pure Infinity Spot Grid (100% USDT start, Fixed / Pct_FreeCash / Pct_Equity)
  - A2: Anchor-Capped Spot Grid (100% USDT start, stop buying above P0 * (1 + cap))
  - A3: Pre-Seeded 50/50 Dual Grid (50% BTC + 50% USDT at t=0, sells up & buys down)
  - A4: Shannon Constant-Mix Rebalance (target BTC weight w, rebalance band delta)

Also validates top strategies out-of-sample across 25 rolling P_start ~= P_end windows!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

WINDOWS = [
    ("W1_Sideway_2023", "2023-03-18", "2023-09-29"),
    ("W2_V_Mid_22_23", "2022-05-05", "2023-11-18"),
    ("W3_V_Macro_21_24", "2021-04-14", "2024-05-13"),
    ("W4_InvV_20_22", "2020-12-20", "2022-07-19"),
    ("W5_InvV_21_22", "2021-01-05", "2022-05-08"),
]


@njit(cache=True)
def _sim_grid_unified(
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
    sizing_type: int,  # 0=Fixed, 1=Pct_FreeCash, 2=Pct_Equity
    sizing_frac: float,
    max_buy_price: float,  # <= 0 means uncapped (Infinity)
    dual_seed_frac: float,  # 0.0 for 100% USDT, 0.5 for 50/50 pre-seeded grid
):
    n = opens.shape[0]
    lot_active = np.zeros(n_levels, dtype=np.bool_)
    lot_btc = np.zeros(n_levels, dtype=np.float64)
    lot_cost = np.zeros(n_levels, dtype=np.float64)

    p0_init = opens[0]
    log_r = math.log(1.0 + step)

    usdt_balance = initial_capital * (1.0 - dual_seed_frac)
    open_btc = 0.0
    open_cost = 0.0
    open_lots = 0
    total_fees = 0.0

    # Pre-seed upper grid lots if dual_seed_frac > 0
    if dual_seed_frac > 0.0:
        btc_budget_usd = initial_capital * dual_seed_frac
        k0 = int(math.floor(math.log(p0_init / base_price) / log_r))
        # Split btc_budget_usd across upper levels starting from k0 + 1
        # Each tranche has USD value at buy_ref ~ sizing_frac * initial_capital
        tranche_usd = sizing_frac * initial_capital
        if tranche_usd < 10.0:
            tranche_usd = 10.0
        n_tranches = int(btc_budget_usd // tranche_usd)
        if n_tranches < 1:
            n_tranches = 1
        actual_tranche_usd = btc_budget_usd / n_tranches
        buy_fee = btc_budget_usd * fee_rate
        total_fees += buy_fee
        # Allocate tranches to k0, k0+1, ... up to min(n_levels-1)
        for j in range(n_tranches):
            k_tr = k0 + j
            idx = k_tr - min_k
            if 0 <= idx < n_levels:
                pk_ref = base_price * ((1.0 + step) ** k_tr)
                btc_tr = (actual_tranche_usd * (1.0 - fee_rate)) / p0_init
                lot_active[idx] = True
                lot_btc[idx] = btc_tr
                lot_cost[idx] = actual_tranche_usd
                open_btc += btc_tr
                open_cost += actual_tranche_usd
                open_lots += 1

    completed_trades = 0
    missed_buys = 0
    peak_eq = initial_capital
    max_dd_pct = 0.0
    prev_price = p0_init

    for i in range(n):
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
                k_high = int(math.floor(math.log(p0 / base_price) / log_r)) + 2
                k_low = int(math.floor(math.log(p1 / base_price) / log_r)) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = base_price * ((1.0 + step) ** k)
                    if p1 <= pk < p0:
                        if max_buy_price > 0.0 and pk > max_buy_price:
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
                            open_cost += order_now
                            open_lots += 1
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
    return roi, max_dd_pct, total_fees, completed_trades, missed_buys, open_lots


@njit(cache=True)
def _sim_shannon_rebalance(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    fee_rate: float,
    initial_capital: float,
    target_w: float,
    band: float,
):
    """Constant-mix rebalancing (Shannon's Demon) with intra-candle checks."""
    n = opens.shape[0]
    p0_init = opens[0]
    usdt = initial_capital * (1.0 - target_w)
    btc = (initial_capital * target_w * (1.0 - fee_rate)) / p0_init
    total_fees = initial_capital * target_w * fee_rate
    rebalances = 0
    peak_eq = initial_capital
    max_dd_pct = 0.0

    for i in range(n):
        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]

        pts = np.empty(3, dtype=np.float64)
        if c >= o:
            pts[0] = l
            pts[1] = h
        else:
            pts[0] = h
            pts[1] = l
        pts[2] = c

        for s in range(3):
            p = pts[s]
            btc_val = btc * p
            eq = usdt + btc_val
            if eq <= 0.0:
                continue
            w_now = btc_val / eq
            if w_now > target_w + band:
                # Sell excess BTC to restore target_w
                excess_val = btc_val - target_w * eq
                if excess_val >= 10.0:
                    sell_btc = excess_val / p
                    fee = excess_val * fee_rate
                    btc -= sell_btc
                    usdt += excess_val - fee
                    total_fees += fee
                    rebalances += 1
            elif w_now < target_w - band:
                # Buy BTC to restore target_w
                need_val = target_w * eq - btc_val
                if need_val > usdt:
                    need_val = usdt
                if need_val >= 10.0:
                    fee = need_val * fee_rate
                    btc += (need_val - fee) / p
                    usdt -= need_val
                    total_fees += fee
                    rebalances += 1

        eq_c = usdt + btc * c
        if eq_c > peak_eq:
            peak_eq = eq_c
        if peak_eq > 0.0:
            dd = (peak_eq - eq_c) / peak_eq * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    final_eq = usdt + btc * closes[-1]
    roi = (final_eq - initial_capital) / initial_capital * 100.0
    return roi, max_dd_pct, total_fees, rebalances


def build_rolling_zero_trend_windows(df: pd.DataFrame, target_n: int = 25) -> list[tuple[str, int, int]]:
    """Find diverse rolling windows across 2020-2026 where P_end ~= P_start (< 0.5%)."""
    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    ts_list = daily.index
    vals = daily.to_numpy()

    # Map daily dates back to 5m row indices using UTC int64 timestamps
    ts_5m = df["timestamp"].astype("int64").to_numpy()
    candidates = []
    used_starts = []
    for i in range(0, len(vals) - 90, 20):
        p0 = vals[i]
        for j in range(i + 90, min(len(vals), i + 750)):
            if abs(vals[j] / p0 - 1.0) < 0.005:
                if any(abs(i - u) < 45 for u in used_starts):
                    break
                s_idx = int(np.searchsorted(ts_5m, ts_list[i].value))
                e_idx = int(np.searchsorted(ts_5m, ts_list[j].value))
                if e_idx - s_idx > 10000:
                    candidates.append((f"Roll_{ts_list[i].strftime('%y%m%d')}_{ts_list[j].strftime('%y%m%d')}", s_idx, e_idx))
                    used_starts.append(i)
                    break
        if len(candidates) >= target_n:
            break
    return candidates


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_parquet(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Pre-slice primary 5 canonical zero-trend windows
    win_arrays = []
    for wname, s_d, e_d in WINDOWS:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        win_arrays.append((
            wname,
            np.ascontiguousarray(sub["open"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["high"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["low"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["close"].to_numpy(dtype=np.float64)),
        ))

    steps = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10]
    tps = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    base_price = 1000.0
    fee_rate = 0.001
    init_cap = 5000.0

    # Grid configurations across A1, A2, A3
    grid_configs = []
    # A1: Pure Infinity Spot Grid
    for s_type, s_name, fracs in [
        (0, "Fixed", [0.01, 0.02, 0.03, 0.05]),
        (1, "FreeCash", [0.02, 0.04, 0.06, 0.08, 0.10]),
        (2, "Equity", [0.02, 0.03, 0.05]),
    ]:
        for f in fracs:
            grid_configs.append(("A1_Infinity", s_type, s_name, f, -1.0, 0.0))

    # A2: Anchor-Capped Spot Grid (cap buying above P0 * (1 + cap))
    for cap in [0.0, 0.10, 0.25]:
        for s_type, s_name, f in [(0, "Fixed", 0.02), (1, "FreeCash", 0.04), (1, "FreeCash", 0.06)]:
            grid_configs.append((f"A2_Cap{int(cap*100)}pct", s_type, s_name, f, cap, 0.0))

    # A3: Pre-Seeded 50/50 Dual Grid
    for s_type, s_name, f in [(0, "Fixed", 0.02), (1, "FreeCash", 0.04), (1, "FreeCash", 0.06), (2, "Equity", 0.03)]:
        grid_configs.append(("A3_Dual5050", s_type, s_name, f, -1.0, 0.5))

    sweep_csv = OUT_DIR / "zero_trend_sweep.csv"
    total_runs = 0

    if sweep_csv.exists():
        res_df = pd.read_csv(sweep_csv)
        total_runs = len(res_df)
    else:
        rows = []
        for wname, opens, highs, lows, closes in win_arrays:
            p0_init = float(opens[0])
            p_end = float(closes[-1])
            p_min = float(lows.min())
            p_max = float(highs.max())

            for step in steps:
                log_r = math.log(1.0 + step)
                min_k = int(math.floor(math.log(p_min / base_price) / log_r)) - 5
                max_k = int(math.ceil(math.log(p_max / base_price) / log_r)) + 5
                n_levels = max_k - min_k + 1

                for tp in tps:
                    for arch, s_type, s_name, frac, cap_above, dual_frac in grid_configs:
                        max_buy = p0_init * (1.0 + cap_above) if cap_above >= 0.0 else -1.0
                        roi, mdd, fees, trades, missed, open_l = _sim_grid_unified(
                            opens, highs, lows, closes,
                            step, base_price, tp, fee_rate, min_k, n_levels,
                            init_cap, s_type, frac, max_buy, dual_frac,
                        )
                        total_runs += 1
                        rows.append((
                            wname, arch, s_name, frac, step * 100.0, tp,
                            round(roi, 3), round(mdd, 2), round(fees, 2), trades, missed, open_l,
                        ))

            # A4: Shannon Rebalancing sweep
            for w_btc in [0.30, 0.50, 0.70]:
                for band in [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]:
                    roi, mdd, fees, rebs = _sim_shannon_rebalance(
                        opens, highs, lows, closes, fee_rate, init_cap, w_btc, band
                    )
                    total_runs += 1
                    rows.append((
                        wname, f"A4_Shannon_w{int(w_btc*100)}", "Rebalance", band, band * 100.0, 1.0,
                        round(roi, 3), round(mdd, 2), round(fees, 2), rebs, 0, 0,
                    ))

        res_df = pd.DataFrame(
            rows,
            columns=[
                "Window", "Arch", "Sizing", "Size_Frac", "Step_Pct", "TP_Grids",
                "ROI_Pct", "Max_DD_Pct", "Fees_USD", "Trades", "Missed", "Open_Lots",
            ],
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(sweep_csv, index=False)

    # Aggregate across all 5 canonical zero-trend windows (Sideway + 2 V-shape + 2 Inv-V)
    piv = res_df.pivot_table(
        index=["Arch", "Sizing", "Size_Frac", "Step_Pct", "TP_Grids"],
        columns="Window",
        values="ROI_Pct",
    ).dropna()
    piv_dd = res_df.pivot_table(
        index=["Arch", "Sizing", "Size_Frac", "Step_Pct", "TP_Grids"],
        columns="Window",
        values="Max_DD_Pct",
    ).dropna()

    piv["Mean_ROI"] = piv.mean(axis=1)
    piv["Min_ROI"] = piv.min(axis=1)
    piv["Mean_DD"] = piv_dd.mean(axis=1)
    piv["Worst_DD"] = piv_dd.max(axis=1)
    piv["Win_Count"] = (piv[["W1_Sideway_2023", "W2_V_Mid_22_23", "W3_V_Macro_21_24", "W4_InvV_20_22", "W5_InvV_21_22"]] > 0).sum(axis=1)
    piv["Score_Mean_over_WorstDD"] = piv["Mean_ROI"] / piv["Worst_DD"].clip(lower=1.0)

    # Now validate TOP 15 configs + baseline across 25 rolling P_start ~= P_end windows!
    rolling_wins = build_rolling_zero_trend_windows(df, target_n=25)
    roll_arrays = []
    for rname, s_i, e_i in rolling_wins:
        sub = df.iloc[s_i:e_i]
        roll_arrays.append((
            rname,
            np.ascontiguousarray(sub["open"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["high"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["low"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["close"].to_numpy(dtype=np.float64)),
        ))

    top_candidates = piv.sort_values("Min_ROI", ascending=False).head(12).index.tolist()
    top_by_mean = piv.sort_values("Mean_ROI", ascending=False).head(8).index.tolist()
    baseline_idx = ("A1_Infinity", "Fixed", 0.02, 2.0, 1.0)
    eval_list = list(dict.fromkeys([baseline_idx] + top_candidates + top_by_mean))

    roll_rows = []
    for idx_key in eval_list:
        arch, s_name, frac, step_pct, tp = idx_key
        rois = []
        dds = []
        for rname, o, h, l, c in roll_arrays:
            total_runs += 1
            if arch.startswith("A4_Shannon"):
                w_btc = int(arch.split("_w")[1]) / 100.0
                roi, mdd, _, _ = _sim_shannon_rebalance(o, h, l, c, fee_rate, init_cap, w_btc, frac)
            else:
                s_type = 0 if s_name == "Fixed" else (1 if s_name == "FreeCash" else 2)
                step = step_pct / 100.0
                log_r = math.log(1.0 + step)
                min_k = int(math.floor(math.log(float(l.min()) / base_price) / log_r)) - 5
                max_k = int(math.ceil(math.log(float(h.max()) / base_price) / log_r)) + 5
                n_levels = max_k - min_k + 1
                cap_above = -1.0
                if arch.startswith("A2_Cap"):
                    cap_above = int(arch.replace("A2_Cap", "").replace("pct", "")) / 100.0
                dual_frac = 0.5 if arch == "A3_Dual5050" else 0.0
                max_buy = float(o[0]) * (1.0 + cap_above) if cap_above >= 0.0 else -1.0
                roi, mdd, _, _, _, _ = _sim_grid_unified(
                    o, h, l, c, step, base_price, tp, fee_rate, min_k, n_levels,
                    init_cap, s_type, frac, max_buy, dual_frac,
                )
            rois.append(roi)
            dds.append(mdd)
        arr_r = np.array(rois)
        arr_d = np.array(dds)
        roll_rows.append(
            {
                "Arch": arch,
                "Sizing": s_name,
                "Frac": frac,
                "Step%": step_pct,
                "TP": tp,
                "Roll_WinRate%": round(float((arr_r > 0).mean() * 100.0), 1),
                "Roll_Mean_ROI%": round(float(arr_r.mean()), 2),
                "Roll_Median_ROI%": round(float(np.median(arr_r)), 2),
                "Roll_Min_ROI%": round(float(arr_r.min()), 2),
                "Roll_Worst_DD%": round(float(arr_d.max()), 2),
            }
        )

    elapsed = time.perf_counter() - t0
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print(f"[COMPLETED] {total_runs:,} real 5m backtests across {len(win_arrays)} canonical + {len(roll_arrays)} rolling zero-trend windows in {elapsed:.2f}s!\n")

    print("=== 1. TOP 15 BY MIN_ROI ACROSS ALL 5 ZERO-TREND ARCHETYPES (Sideway + 2 V-Shape + 2 Inv-V) ===")
    print(piv.sort_values("Min_ROI", ascending=False).head(15).round(2).to_string())

    print("\n=== 2. TOP 15 PURE A1_INFINITY GRID BY MEAN_ROI (No Pre-seed, No Cap) ===")
    a1_piv = piv.loc[piv.index.get_level_values("Arch") == "A1_Infinity"]
    print(a1_piv.sort_values("Mean_ROI", ascending=False).head(15).round(2).to_string())

    print("\n=== 3. INVERTED-V TRAP CHECK: WHY PUMP-THEN-CRASH HURTS PURE GRID vs CAP vs DUAL 50/50 ===")
    for arch_name in ["A1_Infinity", "A2_Cap0pct", "A2_Cap10pct", "A3_Dual5050", "A4_Shannon_w50"]:
        sub_a = piv.loc[piv.index.get_level_values("Arch") == arch_name]
        best = sub_a.sort_values("Min_ROI", ascending=False).head(2)
        print(f"\n-- Best {arch_name} --")
        print(best.round(2).to_string())

    print(f"\n=== 4. OUT-OF-SAMPLE CHECK ON {len(roll_arrays)} ROLLING P_start ~= P_end WINDOWS ===")
    print(pd.DataFrame(roll_rows).to_string(index=False))


if __name__ == "__main__":
    main()
