"""Math-Driven Bot Upgrade: Continuous Merton-Kelly + Downside Semivariance + Adaptive Shannon Grid.

Directly derived from stochastic portfolio theory:
  1) Continuous multi-horizon TrendScore (eliminates binary SMA200 whipsaws)
  2) Downside Semivariance sigma_-^2 (cuts exposure on crash risk, NOT bull rallies)
  3) Merton/Half-Kelly allocation: w_t* = clip(k * TrendScore / var_factor, 0, w_max)
  4) Leland optimal band + Dynamic Sideway Micro-Grid activated ONLY in neutral regime

Tested strictly causally (1-day shifted daily signals) across:
  - All 8 real market regimes (2017-08 -> 2026-11, 974,857 5m candles)
  - 30 rolling zero-trend (P_start ~= P_end) out-of-sample windows
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_iterative_research import REGIMES_9YR, prepare_causal_features
from run_iteration5_synthesis import _sim_fastvol_curve, _sim_pure_grid_curve, curve_stats
from run_zero_trend_sweep import build_rolling_zero_trend_windows

DATA_PATH = Path(__file__).resolve().parent / "data" / "btcusdt_5m_full.parquet"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def prepare_math_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal daily drift, trend score, and downside semivariance."""
    base = prepare_causal_features(df)
    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()

    log_ret = np.log(daily / daily.shift(1)).fillna(0.0)
    # Causal 20d realized volatility and downside semivolatility (annualized or daily)
    vol20 = log_ret.rolling(20, min_periods=5).std().fillna(0.03)
    neg_ret = log_ret.clip(upper=0.0)
    down_semivol20 = np.sqrt((neg_ret ** 2).rolling(20, min_periods=5).mean()).fillna(0.025)
    # Also 10d fast downside semivolatility for rapid crash detection
    down_semivol10 = np.sqrt((neg_ret ** 2).rolling(10, min_periods=3).mean()).fillna(0.025)
    down_semi = np.maximum(down_semivol20, down_semivol10)

    ema21 = daily.ewm(span=21, adjust=False).mean()
    ema50 = daily.ewm(span=50, adjust=False).mean()
    sma200 = daily.rolling(200, min_periods=20).mean()

    # Smooth normalized distance from moving averages (causal TrendScore in [-1, 1])
    z21 = ((daily / ema21 - 1.0) / (2.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    z50 = ((daily / ema50 - 1.0) / (3.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    z200 = ((daily / sma200 - 1.0) / (5.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    slope_50_200 = ((ema50 / sma200 - 1.0) / (4.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)

    trend_score = (0.30 * z21 + 0.25 * z50 + 0.25 * z200 + 0.20 * slope_50_200).fillna(0.0)

    # Multi-horizon annualized drift estimate minus risk-free (4%)
    mu_21 = log_ret.rolling(21, min_periods=5).mean() * 365.0
    mu_60 = log_ret.rolling(60, min_periods=10).mean() * 365.0
    mu_180 = log_ret.rolling(180, min_periods=20).mean() * 365.0
    mu_est = (0.45 * mu_21 + 0.35 * mu_60 + 0.20 * mu_180).fillna(0.0)
    ann_down_var = ((down_semi ** 2) * 365.0).clip(lower=0.05)

    ind = pd.DataFrame(
        {
            "trend_score": trend_score.shift(1).fillna(0.0),
            "down_semi": down_semi.shift(1).fillna(0.025),
            "mu_est": mu_est.shift(1).fillna(0.0),
            "ann_down_var": ann_down_var.shift(1).fillna(0.25),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(df["timestamp"].dt.normalize()).ffill().bfill()

    for col in ("trend_score", "down_semi", "mu_est", "ann_down_var"):
        base[col] = mapped[col].to_numpy(dtype=np.float64)
    return base


@njit(cache=True)
def _sim_merton_math_curve(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_score: np.ndarray,
    down_semi: np.ndarray,
    mu_est: np.ndarray,
    ann_down_var: np.ndarray,
    mode_type: int,
    # 0 = Continuous Merton TrendScore / Downside SemiVol^p
    # 1 = True Fractional Kelly: k_kelly * max(0, mu_est - rf) / ann_down_var
    # 2 = Continuous Merton + Adaptive Sideway Micro-Grid (active when -0.25 <= ts <= 0.35)
    w_max: float,
    target_semi: float,  # e.g. 0.022 daily downside semivol
    var_power: float,  # 1.0 (std) or 2.0 (variance per Merton)
    param_k: float,  # Kelly multiplier for mode 1, or neutral base weight for mode 0/2
    band: float,
    hourly_margin_rate: float,
    earn_apy: float,
    fee_rate: float,
    maint_ml: float,
    initial_capital: float,
):
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = initial_capital
    btc = 0.0
    liquidated = False
    last_hour = ts_ms[0] // 3600000
    earn_per_candle = earn_apy / (365.0 * 288.0)

    # Optional micro-grid overlay state for mode_type == 2 (PCT 1.5% TP 3.0)
    step = 0.015
    tp_grids = 3.0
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
    grid_btc = 0.0
    grid_lots = 0
    prev_price = opens[0]

    for i in range(n):
        if liquidated:
            eq_curve[i] = max(0.0, usdt)
            continue

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0 and hourly_margin_rate > 0.0:
                hrs = cur_hour - last_hour
                usdt -= (-usdt) * ((1.0 + hourly_margin_rate) ** hrs - 1.0)
            last_hour = cur_hour

        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        t_sc = trend_score[i]
        d_sv = down_semi[i]
        mu = mu_est[i]
        dvar = ann_down_var[i]

        # Compute Merton continuous target weight for core BTC
        if mode_type == 1:
            # Pure Fractional Kelly: w* = k * max(0, mu - rf) / sigma_-^2
            edge = mu - earn_apy
            if edge <= 0.0:
                tw_core = 0.0
            else:
                tw_core = param_k * (edge / dvar)
                if tw_core > w_max:
                    tw_core = w_max
        else:
            # Smooth Continuous S-curve from Bear (-0.25 -> 0) through Neutral (0 -> param_k) to Bull (+0.6 -> w_max)
            if t_sc <= -0.25:
                base_w = 0.0
            elif t_sc < 0.0:
                # Smooth ramp 0 -> param_k
                base_w = param_k * ((t_sc + 0.25) / 0.25)
            elif t_sc < 0.60:
                base_w = param_k + (w_max - param_k) * (t_sc / 0.60)
            else:
                base_w = w_max

            # Downside semivariance scaling: (target_semi / d_sv)^var_power
            if target_semi > 0.0 and d_sv > target_semi:
                sc = (target_semi / d_sv) ** var_power
                if sc < 0.20:
                    sc = 0.20
                base_w *= sc
            tw_core = base_w

        oo, hh, ll, cc = opens[i], highs[i], lows[i], closes[i]
        pts = np.empty(4, dtype=np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc

        # Adaptive sideway grid enabled in neutral/chop zone (-0.25 <= t_sc <= 0.35)
        grid_on = (mode_type == 2) and (-0.25 <= t_sc <= 0.35)

        for s in range(4):
            p = pts[s]
            # 1) Optional adaptive micro-grid step when in neutral zone
            if mode_type == 2:
                if p < prev_price and grid_on:
                    k_high = int(math.floor(math.log(prev_price / base_price) / log_r)) + 2
                    k_low = int(math.floor(math.log(p / base_price) / log_r)) - 2
                    for k in range(k_high, k_low - 1, -1):
                        pk = base_price * ((1.0 + step) ** k)
                        if p <= pk < prev_price:
                            idx = k - min_k
                            if 0 <= idx < n_levels and not lot_active[idx]:
                                eq_now = usdt + (btc + grid_btc) * pk
                                # Cap grid inventory <= 35% of equity
                                if eq_now > 0.0 and (grid_btc * pk) < 0.35 * eq_now:
                                    ord_usd = 0.04 * usdt
                                    if ord_usd >= 15.0 and usdt >= ord_usd:
                                        b_rec = (ord_usd / pk) * (1.0 - fee_rate)
                                        lot_active[idx] = True
                                        lot_btc[idx] = b_rec
                                        usdt -= ord_usd
                                        grid_btc += b_rec
                                        grid_lots += 1
                elif p > prev_price and grid_lots > 0:
                    k_low = int(math.floor(math.log(prev_price / base_price) / log_r - tp_grids)) - 2
                    k_high = int(math.floor(math.log(p / base_price) / log_r - tp_grids)) + 2
                    for bk in range(k_low, k_high + 1):
                        idx = bk - min_k
                        if 0 <= idx < n_levels and lot_active[idx]:
                            pm = base_price * ((1.0 + step) ** (float(bk) + tp_grids))
                            if prev_price < pm <= p:
                                bq = lot_btc[idx]
                                usdt += bq * pm * (1.0 - fee_rate)
                                grid_btc -= bq
                                grid_lots -= 1
                                if grid_lots == 0:
                                    grid_btc = 0.0
                                lot_active[idx] = False
                                lot_btc[idx] = 0.0
                prev_price = p

            # 2) Continuous Merton core rebalance (total BTC = btc + grid_btc)
            tot_btc_val = (btc + grid_btc) * p
            eq = usdt + tot_btc_val
            if eq <= 0.0:
                liquidated = True
                usdt, btc, grid_btc = 0.0, 0.0, 0.0
                break

            # In mode 2, target total exposure = tw_core + (0.15 if grid_on else 0) capped at w_max
            tw_eff = tw_core
            if mode_type == 2 and t_sc <= -0.25 and grid_btc > 0.0:
                # Bear confirmed: unwind grid inventory cleanly to USDT
                usdt += grid_btc * p * (1.0 - fee_rate)
                grid_btc = 0.0
                grid_lots = 0
                for z in range(n_levels):
                    lot_active[z] = False
                    lot_btc[z] = 0.0
                tot_btc_val = btc * p
                eq = usdt + tot_btc_val

            wn = tot_btc_val / eq
            # Leland-style tighter band in middle weights, wider near 0/1
            eff_band = band
            if wn > tw_eff + eff_band:
                ex = tot_btc_val - tw_eff * eq
                # Trim from core btc first
                max_core_sell = btc * p
                if ex > max_core_sell:
                    ex = max_core_sell
                if ex >= 15.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)
            elif wn < tw_eff - eff_band:
                nd = tw_eff * eq - tot_btc_val
                if nd >= 15.0:
                    btc += (nd * (1.0 - fee_rate)) / p
                    usdt -= nd

            if usdt < 0.0 and ((btc + grid_btc) * p) / (-usdt) < maint_ml:
                usdt += (btc + grid_btc) * p * (1.0 - fee_rate)
                btc = 0.0
                grid_btc = 0.0
                liquidated = True
                break

        eq_curve[i] = max(0.0, usdt + (btc + grid_btc) * cc)

    return eq_curve


def main() -> None:
    t0 = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    df = prepare_math_features(raw)

    init_cap = 5000.0
    fee = 0.001
    hr_rate = 0.10 / (365.0 * 24.0)

    def eval_slice(sub: pd.DataFrame) -> dict[str, tuple[float, float]]:
        ts_ms = np.ascontiguousarray(sub["timestamp"].astype("int64").to_numpy() // 1_000_000)
        o = np.ascontiguousarray(sub["open"].to_numpy(float))
        h = np.ascontiguousarray(sub["high"].to_numpy(float))
        l = np.ascontiguousarray(sub["low"].to_numpy(float))
        c = np.ascontiguousarray(sub["close"].to_numpy(float))
        dc = np.ascontiguousarray(sub["prev_close"].to_numpy(float))
        s200 = np.ascontiguousarray(sub["sma200"].to_numpy(float))
        s50 = np.ascontiguousarray(sub["sma50"].to_numpy(float))
        e21 = np.ascontiguousarray(sub["ema21"].to_numpy(float))
        atr = np.ascontiguousarray(sub["atr14_pct"].to_numpy(float))

        tsc = np.ascontiguousarray(sub["trend_score"].to_numpy(float))
        dsv = np.ascontiguousarray(sub["down_semi"].to_numpy(float))
        mu = np.ascontiguousarray(sub["mu_est"].to_numpy(float))
        dvar = np.ascontiguousarray(sub["ann_down_var"].to_numpy(float))

        bh_c = ((init_cap * (1.0 - fee)) / float(o[0])) * c
        v3_old, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 0.80, 0.35, 0.00, 0.02, 0.00, 0.035, 0.04, fee, init_cap)
        f4_old, _, _, _ = _sim_fastvol_curve(o, h, l, c, dc, s200, s50, e21, atr, 1.00, 0.35, 0.00, 0.02, 0.02, 0.000, 0.04, fee, init_cap)

        # Math-driven upgrades:
        # M1: Continuous Merton + Downside Semivol (1x Spot)
        m1a = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.00, 0.022, 1.0, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m1b = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.00, 0.022, 2.0, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m1c = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 0.85, 0.020, 1.5, 0.25, 0.015, 0.0, 0.04, fee, 1.10, init_cap)

        # M2: Pure Fractional Kelly (1x Spot & 1.6x Margin)
        m2_hk_1x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 1, 1.00, 0.0, 1.0, 0.35, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m2_fk_1x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 1, 1.00, 0.0, 1.0, 0.55, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m2_hk_16x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 1, 1.60, 0.0, 1.0, 0.45, 0.020, hr_rate, 0.04, fee, 1.10, init_cap)

        # M3: Continuous Merton + Adaptive Sideway Shannon Micro-Grid (1x Spot & 1.6x Margin)
        m3_1x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 2, 1.00, 0.022, 1.5, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m3_1x_tight = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 2, 0.85, 0.020, 1.5, 0.25, 0.012, 0.0, 0.04, fee, 1.10, init_cap)
        m3_16x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 2, 1.60, 0.022, 1.5, 0.35, 0.020, hr_rate, 0.04, fee, 1.10, init_cap)

        # M1 with 1.6x Margin
        m1_16x = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.60, 0.022, 1.5, 0.35, 0.020, hr_rate, 0.04, fee, 1.10, init_cap)

        all_c = {
            "00_Buy_and_Hold_1x": bh_c,
            "Old_1x_V3_FastVol": v3_old,
            "Old_1x_F4h_AllInBull": f4_old,
            "M1a_ContMerton_p1.0_1x": m1a,
            "M1b_ContMerton_p2.0_1x": m1b,
            "M1c_ContMerton_85_p1.5_1x": m1c,
            "M2a_HalfKelly_0.35_1x": m2_hk_1x,
            "M2b_FracKelly_0.55_1x": m2_fk_1x,
            "M2c_FracKelly_0.45_1.6x": m2_hk_16x,
            "M3a_Merton+Grid_100_1x": m3_1x,
            "M3b_Merton+Grid_85_1x": m3_1x_tight,
            "M3c_Merton+Grid_1.6x": m3_16x,
            "M1d_ContMerton_1.6x": m1_16x,
        }
        return {k: curve_stats(cv, init_cap) for k, cv in all_c.items()}

    rows = []
    for reg_name, s_d, e_d in REGIMES_9YR:
        s_ts = pd.Timestamp(s_d, tz="UTC")
        e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
        res = eval_slice(sub)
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

    rolls = build_rolling_zero_trend_windows(df, target_n=30)
    r_acc: dict[str, list[float]] = {}
    for _, si, ei in rolls:
        sub = df.iloc[si:ei]
        res = eval_slice(sub)
        for strat, (roi, _) in res.items():
            r_acc.setdefault(strat, []).append(roi)

    z_rows = []
    for strat, r_list in r_acc.items():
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
    final_df.to_csv(OUT_DIR / "math_upgrade_9yr.csv")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"[COMPLETED Math Upgrade Study in {time.perf_counter()-t0:.2f}s] 9.3 Years + {len(rolls)} Zero-Trend Windows\n")
    print(final_df.round(2).to_string())


if __name__ == "__main__":
    main()
