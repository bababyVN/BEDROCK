"""Iteration 5: Hysteresis FastVol-TrendMix + Exact Core-Grid Portfolio Blend.

Tests whether adding:
  1) Hysteresis / confirmation buffer on FastExit (reduces Sideway whipsaw)
  2) Exact Portfolio Blend (Core FastVol/FastExit + Satellite Pure Grid 3% TP4 / 1% TP3)
achieves ALL objectives simultaneously:
  - High 9.3-Yr ROI (beats or rivals Buy & Hold)
  - Ultra-low 9.3-Yr MaxDD (< 25%-35% vs 84% Buy & Hold)
  - Positive Sideway 2023 ROI & High Zero-Trend Rolling Win Rate
  - Small Bear-market losses across 2018 (-83%), 2022 (-75%), and 2025-2026 (-52%)!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_iterative_research import REGIMES_9YR, prepare_causal_features
from run_zero_trend_sweep import build_rolling_zero_trend_windows

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


@njit(cache=True)
def _sim_fastvol_curve(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    prev_dc: np.ndarray,
    sma200: np.ndarray,
    sma50: np.ndarray,
    ema21: np.ndarray,
    atr14_pct: np.ndarray,
    w_bull: float,
    w_side: float,
    w_bear: float,
    band: float,
    hyst: float,  # hysteresis buffer e.g. 0.02 (2%)
    target_atr: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    p0 = opens[0]
    w0 = w_side
    if prev_dc[0] > sma200[0] and sma50[0] > sma200[0]:
        w0 = w_bull
    elif prev_dc[0] < sma200[0] and (prev_dc[0] < ema21[0] or sma50[0] < sma200[0]):
        w0 = w_bear

    usdt = initial_capital * (1.0 - w0)
    btc = (initial_capital * w0 * (1.0 - fee_rate)) / p0 if w0 > 0.0 else 0.0
    total_fees = initial_capital * w0 * fee_rate
    total_earn = 0.0
    trades = 1 if w0 > 0.0 else 0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    regime_state = 1  # 2=Bull, 1=Side, 0=Bear
    if w0 == w_bull:
        regime_state = 2
    elif w0 == w_bear:
        regime_state = 0

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            inc = usdt * earn_per_candle
            usdt += inc
            total_earn += inc

        dc = prev_dc[i]
        s200 = sma200[i]
        s50 = sma50[i]
        e21 = ema21[i]
        atr = atr14_pct[i]

        # Stateful regime transitions with hysteresis buffer
        if dc > s200 * (1.0 + hyst) and dc > e21 * (1.0 + hyst * 0.5) and e21 > s50:
            regime_state = 2
        elif dc < s200 * (1.0 - hyst) and (dc < e21 * (1.0 - hyst * 0.5) or s50 < s200):
            regime_state = 0
        elif regime_state == 2 and dc < e21 * (1.0 - hyst):
            regime_state = 1
        elif regime_state == 0 and dc > s200 * (1.0 + hyst * 0.5):
            regime_state = 1

        target_w = w_side
        if regime_state == 2:
            target_w = w_bull
        elif regime_state == 0:
            target_w = w_bear

        if target_atr > 0.0 and atr > target_atr:
            scale = target_atr / atr
            if scale < 0.25:
                scale = 0.25
            target_w *= scale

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

        eq_curve[i] = usdt + btc * c

    return eq_curve, total_fees, total_earn, trades


@njit(cache=True)
def _sim_pure_grid_curve(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    step: float,
    tp_grids: float,
    sizing_mode: int,  # 0=Fixed, 1=FreeCash
    base_frac: float,
    max_btc_w: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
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
    trades = 0
    earn_per_candle = earn_apy / (365.0 * 288.0)
    prev_price = opens[0]

    for i in range(n):
        if earn_per_candle > 0.0 and usdt_balance > 0.0:
            usdt_balance += usdt_balance * earn_per_candle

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
            p1_t = p_targets[seg]
            if p1_t == p0:
                continue
            if p1_t < p0:
                k_high = int(math.floor(math.log(p0 / base_price) / log_r)) + 2
                k_low = int(math.floor(math.log(p1_t / base_price) / log_r)) - 2
                for k in range(k_high, k_low - 1, -1):
                    pk = base_price * ((1.0 + step) ** k)
                    if p1_t <= pk < p0:
                        idx = k - min_k
                        if 0 <= idx < n_levels and not lot_active[idx]:
                            eq_now = usdt_balance + open_btc * pk
                            if max_btc_w <= 1.0 and eq_now > 0.0 and (open_btc * pk) >= max_btc_w * eq_now:
                                continue
                            order_now = base_frac * initial_capital if sizing_mode == 0 else base_frac * usdt_balance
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
                k_high = int(math.floor(math.log(p1_t / base_price) / log_r - tp_grids)) + 2
                for buy_k in range(k_low, k_high + 1):
                    idx = buy_k - min_k
                    if 0 <= idx < n_levels and lot_active[idx]:
                        pm = base_price * ((1.0 + step) ** (float(buy_k) + tp_grids))
                        if p0 < pm <= p1_t:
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
                            trades += 1
                            total_fees += sell_fee
            prev_price = p1_t

        eq_curve[i] = usdt_balance + open_btc * c

    return eq_curve, total_fees, trades


def curve_stats(curve: np.ndarray, init_cap: float) -> tuple[float, float]:
    peak = np.maximum.accumulate(curve)
    dd = float(((peak - curve) / peak * 100.0).max())
    roi = (float(curve[-1]) - init_cap) / init_cap * 100.0
    return roi, dd


def main() -> None:
    t0 = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    df = prepare_causal_features(raw)

    init_cap = 5000.0
    fee = 0.001

    def run_all_models_on_slice(sub: pd.DataFrame) -> dict[str, tuple[float, float]]:
        o = np.ascontiguousarray(sub["open"].to_numpy(float))
        h = np.ascontiguousarray(sub["high"].to_numpy(float))
        l = np.ascontiguousarray(sub["low"].to_numpy(float))
        c = np.ascontiguousarray(sub["close"].to_numpy(float))
        dc = np.ascontiguousarray(sub["prev_close"].to_numpy(float))
        s200 = np.ascontiguousarray(sub["sma200"].to_numpy(float))
        s50 = np.ascontiguousarray(sub["sma50"].to_numpy(float))
        e21 = np.ascontiguousarray(sub["ema21"].to_numpy(float))
        atr = np.ascontiguousarray(sub["atr14_pct"].to_numpy(float))

        # Core TrendMix variants
        v3_c, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.35, 0.00, 0.02, 0.0, 0.035, 0.04, fee, init_cap)
        v3h_c, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.35, 0.00, 0.02, 0.02, 0.035, 0.04, fee, init_cap)
        v2_c, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.70, 0.35, 0.00, 0.02, 0.0, 0.030, 0.04, fee, init_cap)
        f3_c, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.30, 0.00, 0.02, 0.0, 0.0, 0.04, fee, init_cap)
        f3h_c, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.30, 0.00, 0.02, 0.02, 0.0, 0.04, fee, init_cap)

        # Satellite Pure Grid variants
        g2_c, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.030, 4.0, 0, 0.04, 2.0, 0.04, fee, init_cap)
        g3_c, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.010, 3.0, 1, 0.06, 0.40, 0.04, fee, init_cap)
        g1_c, _, _ = _sim_pure_grid_curve(o, h, l, c, 0.015, 4.0, 1, 0.06, 2.0, 0.04, fee, init_cap)

        bh_c = ((init_cap * (1.0 - fee)) / float(o[0])) * c

        curves = {
            "00_Buy_and_Hold_1x": bh_c,
            "V3_FastVol_80_35_0_ATR3.5": v3_c,
            "V3h_FastVol_Hyst2%": v3h_c,
            "V2_FastVol_70_35_0_ATR3.0": v2_c,
            "F3_FastExit_80_30_0": f3_c,
            "F3h_FastExit_Hyst2%": f3h_c,
            "G2_Pure_3%_TP4_Fix4": g2_c,
            "G3_Pure_1%_TP3_MaxW40": g3_c,
            "G1_Pure_1.5%_TP4_FC6": g1_c,
            # Exact Core-Grid Blends
            "Blend_70_V3_30_G2": 0.70 * v3_c + 0.30 * g2_c,
            "Blend_60_V3_40_G3": 0.60 * v3_c + 0.40 * g3_c,
            "Blend_50_V3_50_G3": 0.50 * v3_c + 0.50 * g3_c,
            "Blend_70_F3_30_G2": 0.70 * f3_c + 0.30 * g2_c,
            "Blend_70_F3_30_G3": 0.70 * f3_c + 0.30 * g3_c,
            "Blend_50_F3_50_G3": 0.50 * f3_c + 0.50 * g3_c,
            "Blend_65_V3h_35_G3": 0.65 * v3h_c + 0.35 * g3_c,
        }
        return {k: curve_stats(cv, init_cap) for k, cv in curves.items()}

    rows = []
    for reg_name, s_d, e_d in REGIMES_9YR:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        res = run_all_models_on_slice(sub)
        for strat, (roi, dd) in res.items():
            rows.append((reg_name, strat, round(roi, 2), round(dd, 2)))

    res_df = pd.DataFrame(rows, columns=["Regime", "Strategy", "ROI%", "MaxDD%"])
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

    # 30 rolling zero-trend windows check
    rolls = build_rolling_zero_trend_windows(df, target_n=30)
    roll_acc: dict[str, list[float]] = {}
    for _, si, ei in rolls:
        sub = df.iloc[si:ei]
        res = run_all_models_on_slice(sub)
        for strat, (roi, _) in res.items():
            roll_acc.setdefault(strat, []).append(roi)

    z_rows = []
    for strat, r_list in roll_acc.items():
        ra = np.array(r_list)
        z_rows.append({
            "Strategy": strat,
            "ZeroT_Win%": round(float((ra > 0).mean() * 100.0), 1),
            "ZeroT_Mean%": round(float(ra.mean()), 2),
            "ZeroT_Min%": round(float(ra.min()), 2),
        })
    z_df = pd.DataFrame(z_rows).set_index("Strategy")

    final_df = comp.join(z_df).sort_values("9Yr_Calmar", ascending=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUT_DIR / "iteration5_synthesis_9yr.csv")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"[COMPLETED Iteration 5 in {time.perf_counter()-t0:.2f}s] 9.3 Years + {len(rolls)} Zero-Trend Rolling Windows\n")
    print(final_df.round(2).to_string())


if __name__ == "__main__":
    main()
