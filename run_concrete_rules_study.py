"""Test concrete, causal (zero-lookahead) Overbought/Cap rules to maximize Grid ROI & Calmar.

Tests on real BTCUSDT 5m candles (2020-2026 + 4 regimes + 20 rolling zero-trend windows):
  - Baseline: No_Cap (PCT 0.5%/1.0%/1.5%, TP=3/4, FreeCash 6%)
  - Mayer Multiple Cap: Buy only when price <= M * SMA_200d (M = 1.3, 1.5, 1.8, 2.0)
  - Daily RSI Overbought Freeze: Buy only when RSI_14d <= R (R = 60, 65, 70, 75)
  - Rolling Z-Score Cap: Buy only when (price - SMA_100d)/Std_100d <= Z (Z = 1.0, 1.5, 2.0)
  - Regime-Switching Sizing (Concrete 3-Zone Strategy):
      * Zone Euphoria (Price > M * SMA_200d or RSI > R): Freeze new buys (0%), sell-only!
      * Zone Normal   (SMA_200d <= Price <= M * SMA_200d): FreeCash 5%
      * Zone Discount (Price < SMA_200d): FreeCash 8% or 10%
  - Optional USDT Simple Earn yield (4% APY on idle cash when paused) comparison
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


def compute_causal_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal (shifted by 1 completed UTC day) daily indicators mapped to 5m."""
    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()

    sma200 = daily.rolling(200, min_periods=20).mean()
    sma100 = daily.rolling(100, min_periods=20).mean()
    std100 = daily.rolling(100, min_periods=20).std().fillna(1.0)

    # Wilder-style RSI 14d
    delta = daily.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ind_daily = pd.DataFrame(
        {
            "sma200": sma200.shift(1).bfill(),
            "sma100": sma100.shift(1).bfill(),
            "std100": std100.shift(1).bfill(),
            "rsi14": rsi14.shift(1).fillna(50.0),
        }
    )
    ind_daily.index = ind_daily.index.normalize()

    dates_5m = df["timestamp"].dt.normalize()
    mapped = ind_daily.reindex(dates_5m).ffill().bfill()
    out = df.copy()
    out["sma200"] = mapped["sma200"].to_numpy(dtype=np.float64)
    out["sma100"] = mapped["sma100"].to_numpy(dtype=np.float64)
    out["std100"] = mapped["std100"].to_numpy(dtype=np.float64)
    out["rsi14"] = mapped["rsi14"].to_numpy(dtype=np.float64)
    return out


@njit(cache=True)
def _sim_rule(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    sma200: np.ndarray,
    sma100: np.ndarray,
    std100: np.ndarray,
    rsi14: np.ndarray,
    step: float,
    tp_grids: float,
    rule_type: int,
    # 0=NoCap, 1=Mayer<=p1, 2=RSI<=p1, 3=ZScore<=p1, 4=RegimeSwitch(Mayer<=p1, disc_frac=p2), 5=Combo(Mayer<=p1 & RSI<=p2)
    param1: float,
    param2: float,
    base_frac: float,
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

    usdt_balance = initial_capital
    open_btc = 0.0
    open_lots = 0
    total_fees = 0.0
    completed_trades = 0
    blocked_buys = 0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    peak_eq = initial_capital
    max_dd_pct = 0.0
    prev_price = opens[0]

    for i in range(n):
        if earn_per_candle > 0.0 and usdt_balance > 0.0:
            usdt_balance += usdt_balance * earn_per_candle

        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]
        s200 = sma200[i]
        s100 = sma100[i]
        sd100 = std100[i]
        r14 = rsi14[i]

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
                            # Rule check
                            allow = True
                            frac_now = base_frac
                            if rule_type == 1:
                                if pk > param1 * s200:
                                    allow = False
                            elif rule_type == 2:
                                if r14 > param1:
                                    allow = False
                            elif rule_type == 3:
                                z = (pk - s100) / sd100 if sd100 > 0.0 else 0.0
                                if z > param1:
                                    allow = False
                            elif rule_type == 4:
                                if pk > param1 * s200:
                                    allow = False
                                elif pk < s200:
                                    frac_now = param2
                            elif rule_type == 5:
                                if pk > param1 * s200 or r14 > param2:
                                    allow = False

                            if not allow:
                                blocked_buys += 1
                                continue

                            order_now = frac_now * usdt_balance
                            if order_now < 10.0:
                                order_now = 10.0
                            if usdt_balance < order_now:
                                continue

                            btc_recv = (order_now / pk) * (1.0 - fee_rate)
                            total_fees += order_now * fee_rate
                            lot_active[idx] = True
                            lot_btc[idx] = btc_recv
                            usdt_balance -= order_now
                            open_btc += btc_recv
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
                            gross = btc_qty * pm
                            sell_fee = gross * fee_rate
                            usdt_balance += gross - sell_fee
                            open_btc -= btc_qty
                            open_lots -= 1
                            if open_lots == 0:
                                open_btc = 0.0
                            lot_active[idx] = False
                            lot_btc[idx] = 0.0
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
    return roi, max_dd_pct, total_fees, float(completed_trades), float(blocked_buys)


@njit(parallel=True, cache=True)
def _batch_rules(
    opens, highs, lows, closes, sma200, sma100, std100, rsi14,
    step_arr, tp_arr, rtype_arr, p1_arr, p2_arr, frac_arr, earn_arr,
    fee_rate, init_cap,
):
    m = step_arr.shape[0]
    rois = np.empty(m, dtype=np.float64)
    dds = np.empty(m, dtype=np.float64)
    fees = np.empty(m, dtype=np.float64)
    trades = np.empty(m, dtype=np.float64)
    blocked = np.empty(m, dtype=np.float64)
    for idx in prange(m):
        r, d, f, t, b = _sim_rule(
            opens, highs, lows, closes, sma200, sma100, std100, rsi14,
            step_arr[idx], tp_arr[idx], rtype_arr[idx], p1_arr[idx], p2_arr[idx],
            frac_arr[idx], earn_arr[idx], fee_rate, init_cap,
        )
        rois[idx] = r
        dds[idx] = d
        fees[idx] = f
        trades[idx] = t
        blocked[idx] = b
    return rois, dds, fees, trades, blocked


def main() -> None:
    t0 = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    df = compute_causal_daily_indicators(raw)

    rules = [
        ("No_Cap_Baseline", 0, 0.0, 0.0, 0.06, 0.0),
        ("No_Cap_Earn4%", 0, 0.0, 0.0, 0.06, 0.04),
        ("Mayer<=1.30", 1, 1.30, 0.0, 0.06, 0.0),
        ("Mayer<=1.50", 1, 1.50, 0.0, 0.06, 0.0),
        ("Mayer<=1.50_Earn4%", 1, 1.50, 0.0, 0.06, 0.04),
        ("Mayer<=1.80", 1, 1.80, 0.0, 0.06, 0.0),
        ("Mayer<=2.00", 1, 2.00, 0.0, 0.06, 0.0),
        ("RSI<=60", 2, 60.0, 0.0, 0.06, 0.0),
        ("RSI<=65", 2, 65.0, 0.0, 0.06, 0.0),
        ("RSI<=70", 2, 70.0, 0.0, 0.06, 0.0),
        ("RSI<=70_Earn4%", 2, 70.0, 0.0, 0.06, 0.04),
        ("RSI<=75", 2, 75.0, 0.0, 0.06, 0.0),
        ("ZScore<=1.0", 3, 1.0, 0.0, 0.06, 0.0),
        ("ZScore<=1.5", 3, 1.5, 0.0, 0.06, 0.0),
        ("ZScore<=2.0", 3, 2.0, 0.0, 0.06, 0.0),
        ("Regime_M1.5_Disc8%", 4, 1.50, 0.08, 0.05, 0.0),
        ("Regime_M1.8_Disc8%", 4, 1.80, 0.08, 0.05, 0.0),
        ("Regime_M1.8_Disc10%", 4, 1.80, 0.10, 0.05, 0.0),
        ("Combo_M1.5_RSI70", 5, 1.50, 70.0, 0.06, 0.0),
        ("Combo_M1.8_RSI70", 5, 1.80, 70.0, 0.06, 0.0),
        ("Combo_M1.8_RSI75", 5, 1.80, 75.0, 0.06, 0.0),
    ]

    steps = [0.005, 0.01, 0.015]
    tps = [3.0, 4.0]
    meta = []
    for st in steps:
        for tp in tps:
            for r_lbl, rt, p1, p2, bf, eapy in rules:
                meta.append((st, tp, r_lbl, rt, p1, p2, bf, eapy))

    step_arr = np.array([x[0] for x in meta], dtype=np.float64)
    tp_arr = np.array([x[1] for x in meta], dtype=np.float64)
    rtype_arr = np.array([x[3] for x in meta], dtype=np.int64)
    p1_arr = np.array([x[4] for x in meta], dtype=np.float64)
    p2_arr = np.array([x[5] for x in meta], dtype=np.float64)
    frac_arr = np.array([x[6] for x in meta], dtype=np.float64)
    earn_arr = np.array([x[7] for x in meta], dtype=np.float64)

    init_cap = 5000.0
    rows = []
    for reg_name, s_d, e_d in REGIMES:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        rois, dds, fees, trades, blocked = _batch_rules(
            np.ascontiguousarray(sub["open"].to_numpy(float)),
            np.ascontiguousarray(sub["high"].to_numpy(float)),
            np.ascontiguousarray(sub["low"].to_numpy(float)),
            np.ascontiguousarray(sub["close"].to_numpy(float)),
            np.ascontiguousarray(sub["sma200"].to_numpy(float)),
            np.ascontiguousarray(sub["sma100"].to_numpy(float)),
            np.ascontiguousarray(sub["std100"].to_numpy(float)),
            np.ascontiguousarray(sub["rsi14"].to_numpy(float)),
            step_arr, tp_arr, rtype_arr, p1_arr, p2_arr, frac_arr, earn_arr,
            0.001, init_cap,
        )
        for i in range(len(meta)):
            rows.append((
                reg_name, f"{meta[i][0]*100:.1f}%", meta[i][1], meta[i][2],
                round(float(rois[i]), 2), round(float(dds[i]), 2),
                round(float(fees[i]), 2), int(trades[i]), int(blocked[i]),
            ))

    res_df = pd.DataFrame(rows, columns=["Regime", "Step", "TP", "Rule", "ROI%", "MaxDD%", "Fees$", "Trades", "Blocked"])
    res_df.to_csv(OUT_DIR / "concrete_rules_study.csv", index=False)

    piv_r = res_df.pivot_table(index=["Step", "TP", "Rule"], columns="Regime", values="ROI%")
    piv_d = res_df.pivot_table(index=["Step", "TP", "Rule"], columns="Regime", values="MaxDD%")
    s = pd.DataFrame(index=piv_r.index)
    s["6Yr_ROI%"] = piv_r["5_Full_6Yr_2020_2026"]
    s["6Yr_Final$"] = (init_cap * (1.0 + s["6Yr_ROI%"] / 100.0)).round(0)
    s["6Yr_DD%"] = piv_d["5_Full_6Yr_2020_2026"]
    s["Calmar"] = (s["6Yr_ROI%"] / s["6Yr_DD%"].clip(lower=1)).round(2)
    s["Sideway%"] = piv_r["3_Sideway_2023"]
    s["Up20%"] = piv_r["1_Uptrend_2020_2021"]
    s["BullETF%"] = piv_r["4_Bull_ETF_2023_2025"]
    s["Down22%"] = piv_r["2_Downtrend_2021_2022"]

    # Check 20 rolling zero-trend windows on top 15 by Calmar
    rolls = build_rolling_zero_trend_windows(df, target_n=25)
    top_keys = s.sort_values("Calmar", ascending=False).head(15).index.tolist()
    key_map = {(f"{x[0]*100:.1f}%", x[1], x[2]): x for x in meta}
    z_rows = []
    for k in top_keys:
        st, tp, r_lbl, rt, p1, p2, bf, eapy = key_map[k]
        r_list = []
        for _, si, ei in rolls:
            sub = df.iloc[si:ei]
            r_val, _, _, _, _ = _sim_rule(
                np.ascontiguousarray(sub["open"].to_numpy(float)),
                np.ascontiguousarray(sub["high"].to_numpy(float)),
                np.ascontiguousarray(sub["low"].to_numpy(float)),
                np.ascontiguousarray(sub["close"].to_numpy(float)),
                np.ascontiguousarray(sub["sma200"].to_numpy(float)),
                np.ascontiguousarray(sub["sma100"].to_numpy(float)),
                np.ascontiguousarray(sub["std100"].to_numpy(float)),
                np.ascontiguousarray(sub["rsi14"].to_numpy(float)),
                st, tp, rt, p1, p2, bf, eapy, 0.001, init_cap,
            )
            r_list.append(r_val)
        ra = np.array(r_list)
        z_rows.append({
            "Step": k[0], "TP": k[1], "Rule": k[2],
            "6Yr_ROI%": s.loc[k, "6Yr_ROI%"],
            "6Yr_Final$": s.loc[k, "6Yr_Final$"],
            "6Yr_DD%": s.loc[k, "6Yr_DD%"],
            "Calmar": s.loc[k, "Calmar"],
            "Side%": s.loc[k, "Sideway%"],
            "Down22%": s.loc[k, "Down22%"],
            "ZeroT_Win%": round(float((ra > 0).mean() * 100.0), 1),
            "ZeroT_Mean%": round(float(ra.mean()), 2),
            "ZeroT_Min%": round(float(ra.min()), 2),
        })

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 230)
    print(f"[COMPLETED] {len(meta)*5 + len(top_keys)*len(rolls):,} causal rule tests in {time.perf_counter()-t0:.2f}s!\n")
    print("=== 1. COMPARISON ON STEP=0.5% TP=4.0 ACROSS ALL CAUSAL RULES ===")
    print(s.loc[("0.5%", 4.0)].sort_values("Calmar", ascending=False).to_string())
    print("\n=== 2. TOP 15 OVERALL BY CALMAR + 20 ZERO-TREND ROLLING WINDOWS ===")
    print(pd.DataFrame(z_rows).to_string(index=False))


if __name__ == "__main__":
    main()
