"""Math V2 Breakthrough: Causal Efficiency Ratio (ER) + Choppiness + Merton-Shannon Engine.

Zero lookahead ("khong can mat than"): all daily indicators shifted by 1 completed day.
Tests whether distinguishing Trending vs Mean-Reverting regimes via:
  - Kaufman Efficiency Ratio ER(N)
  - Choppiness Index CI(N)
  - Variance Ratio VR(q)
lets the bot:
  1) Switch into Positive-Gamma Sideway Grid/Shannon harvesting when Choppy/Sideway (ER low / CI high)
  2) Ride full Momentum/Merton in Uptrend (TrendScore > 0, ER high)
  3) Cut cleanly to 0% (100% USDT Earn 4%) in Downtrend (TrendScore < 0)

Benchmarked across:
  - Full 9.3-Yr BTCUSDT (8 regimes, 2017-2026)
  - 30 rolling zero-trend BTC windows
  - Out-of-sample PAXGUSDT (Gold, 6.24 yrs) & ETHUSDT (9.28 yrs)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_iterative_research import REGIMES_9YR
from run_iteration5_synthesis import curve_stats
from run_math_upgrade_study import _sim_merton_math_curve, prepare_math_features
from run_zero_trend_sweep import build_rolling_zero_trend_windows

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def prepare_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal ER, Choppiness Index, and Variance Ratio features."""
    base = prepare_math_features(df)
    daily = df.set_index("timestamp").resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    c = daily["close"]
    h = daily["high"]
    l = daily["low"]
    log_ret = np.log(c / c.shift(1)).fillna(0.0)

    # 1) Kaufman Efficiency Ratio ER(20) and ER(30)
    net_move20 = (c - c.shift(20)).abs()
    path20 = c.diff().abs().rolling(20, min_periods=5).sum()
    er20 = (net_move20 / path20.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)

    net_move30 = (c - c.shift(30)).abs()
    path30 = c.diff().abs().rolling(30, min_periods=10).sum()
    er30 = (net_move30 / path30.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)

    # 2) Choppiness Index CI(20) in [0, 100]
    prev_c = c.shift(1)
    tr1 = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    sum_tr20 = tr1.rolling(20, min_periods=5).sum()
    rng20 = h.rolling(20, min_periods=5).max() - l.rolling(20, min_periods=5).min()
    ci20 = (100.0 * np.log10((sum_tr20 / rng20.replace(0.0, np.nan)).clip(lower=1.0)) / math.log10(20.0)).fillna(50.0)

    # 3) Lo-MacKinlay Variance Ratio VR(q=5 over 30d window)
    var1 = log_ret.rolling(30, min_periods=10).var()
    ret5 = np.log(c / c.shift(5)).fillna(0.0)
    var5 = ret5.rolling(30, min_periods=10).var()
    vr5 = (var5 / (5.0 * var1.replace(0.0, np.nan))).fillna(1.0).clip(0.2, 3.0)

    ind = pd.DataFrame(
        {
            "er20": er20.shift(1).fillna(0.3),
            "er30": er30.shift(1).fillna(0.3),
            "ci20": ci20.shift(1).fillna(50.0),
            "vr5": vr5.shift(1).fillna(1.0),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(df["timestamp"].dt.normalize()).ffill().bfill()
    for col in ("er20", "er30", "ci20", "vr5"):
        base[col] = mapped[col].to_numpy(dtype=np.float64)
    return base


@njit(cache=True)
def _sim_math_v2_engine(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_score: np.ndarray,
    down_semi: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    # Parameters
    engine_mode: int,
    # 0 = ER-Locked Merton + Shannon Sideway Rebalance (locks w_side when ER < er_thresh & Trend not Bear)
    # 1 = CI/ER-Switched Merton + Pure 1.5% TP3 Micro-Grid (switches cleanly to Grid in Choppy Sideway)
    # 2 = Smooth Continuous Merton blended with Mean-Reversion Signal via ER weight:
    #     w = er * w_merton + (1 - er) * w_meanrev_anchor (with tight band in low-ER!)
    w_max: float,
    w_side_anchor: float,
    target_semi: float,
    var_power: float,
    er_thresh: float,
    ci_thresh: float,
    trend_band: float,
    side_band: float,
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

    # Micro-grid state for engine_mode == 1 (1.5% step, TP 3.0 grids)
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
        er_val = 0.5 * (er20[i] + er30[i])
        ci_val = ci20[i]
        vr_val = vr5[i]

        # 1) Base Continuous Merton weight
        if t_sc <= -0.25:
            w_merton = 0.0
        elif t_sc < 0.0:
            w_merton = w_side_anchor * ((t_sc + 0.25) / 0.25)
        elif t_sc < 0.60:
            w_merton = w_side_anchor + (w_max - w_side_anchor) * (t_sc / 0.60)
        else:
            w_merton = w_max

        # Downside semivol scaling
        semi_scale = 1.0
        if target_semi > 0.0 and d_sv > target_semi:
            semi_scale = (target_semi / d_sv) ** var_power
            if semi_scale < 0.20:
                semi_scale = 0.20
        w_merton *= semi_scale

        # 2) Detect Sideway / Choppy vs Directional Trend using ER & Choppiness & VR
        is_bear = (t_sc <= -0.20)
        is_sideway = (not is_bear) and (
            (er_val < er_thresh) or (ci_val > ci_thresh) or (vr_val < 0.85 and abs(t_sc) < 0.35)
        )

        if engine_mode == 0:
            # Mode 0: Freeze directional chasing in Sideway -> hold static w_side_anchor with tight Shannon band!
            if is_bear:
                tw_eff = 0.0
                eff_band = trend_band
            elif is_sideway:
                tw_eff = w_side_anchor * semi_scale
                eff_band = side_band
            else:
                tw_eff = w_merton
                eff_band = trend_band
        elif engine_mode == 2:
            # Mode 2: Smooth ER blending between Merton Momentum and Fixed Sideway Shannon Anchor
            if is_bear:
                tw_eff = 0.0
                eff_band = trend_band
            else:
                # persistence p in [0, 1]: 0 when ER <= 0.15, 1 when ER >= 0.45
                p_pers = (er_val - 0.15) / 0.30
                if p_pers < 0.0:
                    p_pers = 0.0
                if p_pers > 1.0:
                    p_pers = 1.0
                tw_eff = p_pers * w_merton + (1.0 - p_pers) * (w_side_anchor * semi_scale)
                eff_band = p_pers * trend_band + (1.0 - p_pers) * side_band
        else:
            # Mode 1: Merton Core + Active Pure Grid in Sideway
            tw_eff = 0.0 if is_bear else (w_side_anchor * semi_scale if is_sideway else w_merton)
            eff_band = side_band if is_sideway else trend_band

        oo, hh, ll, cc = opens[i], highs[i], lows[i], closes[i]
        pts = np.empty(4, dtype=np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc

        for s in range(4):
            p = pts[s]
            if engine_mode == 1:
                if is_bear and grid_btc > 0.0:
                    usdt += grid_btc * p * (1.0 - fee_rate)
                    grid_btc = 0.0
                    grid_lots = 0
                    for z in range(n_levels):
                        lot_active[z] = False
                        lot_btc[z] = 0.0
                elif is_sideway:
                    if p < prev_price:
                        k_high = int(math.floor(math.log(prev_price / base_price) / log_r)) + 2
                        k_low = int(math.floor(math.log(p / base_price) / log_r)) - 2
                        for k in range(k_high, k_low - 1, -1):
                            pk = base_price * ((1.0 + step) ** k)
                            if p <= pk < prev_price:
                                idx = k - min_k
                                if 0 <= idx < n_levels and not lot_active[idx]:
                                    eq_now = usdt + (btc + grid_btc) * pk
                                    if eq_now > 0.0 and (grid_btc * pk) < 0.45 * eq_now:
                                        ord_usd = 0.05 * usdt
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
                elif not is_sideway and grid_lots > 0 and p > prev_price:
                    # Still allow taking profit on existing grid lots in Bull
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

            tot_btc_val = (btc + grid_btc) * p
            eq = usdt + tot_btc_val
            if eq <= 0.0:
                liquidated = True
                usdt, btc, grid_btc = 0.0, 0.0, 0.0
                break

            wn = tot_btc_val / eq
            if wn > tw_eff + eff_band:
                ex = tot_btc_val - tw_eff * eq
                max_cs = btc * p
                if ex > max_cs:
                    ex = max_cs
                if ex >= 15.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)
            elif wn < tw_eff - eff_band:
                # In Mode 1 during sideway, let the micro-grid handle buys rather than core chasing
                if not (engine_mode == 1 and is_sideway):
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


def evaluate_dataset(df: pd.DataFrame, target_semi: float, asset_label: str, is_btc: bool) -> None:
    init_cap = 5000.0
    fee = 0.001
    hr_rate = 0.10 / (365.0 * 24.0)

    def eval_slice(sub: pd.DataFrame) -> dict[str, tuple[float, float]]:
        ts_ms = np.ascontiguousarray(sub["timestamp"].astype("int64").to_numpy() // 1_000_000)
        o = np.ascontiguousarray(sub["open"].to_numpy(float))
        h = np.ascontiguousarray(sub["high"].to_numpy(float))
        l = np.ascontiguousarray(sub["low"].to_numpy(float))
        c = np.ascontiguousarray(sub["close"].to_numpy(float))
        tsc = np.ascontiguousarray(sub["trend_score"].to_numpy(float))
        dsv = np.ascontiguousarray(sub["down_semi"].to_numpy(float))
        mu = np.ascontiguousarray(sub["mu_est"].to_numpy(float))
        dvar = np.ascontiguousarray(sub["ann_down_var"].to_numpy(float))
        er2 = np.ascontiguousarray(sub["er20"].to_numpy(float))
        er3 = np.ascontiguousarray(sub["er30"].to_numpy(float))
        ci2 = np.ascontiguousarray(sub["ci20"].to_numpy(float))
        vr = np.ascontiguousarray(sub["vr5"].to_numpy(float))

        bh = ((init_cap * (1.0 - fee)) / float(o[0])) * c
        m1a = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 1.00, target_semi, 1.0, 0.30, 0.015, 0.0, 0.04, fee, 1.10, init_cap)
        m1c = _sim_merton_math_curve(ts_ms, o, h, l, c, tsc, dsv, mu, dvar, 0, 0.85, target_semi, 1.5, 0.25, 0.015, 0.0, 0.04, fee, 1.10, init_cap)

        # V2 Innovations:
        v2_m0_100 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.00, 0.40, target_semi, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)
        v2_m0_85  = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 0.85, 0.35, target_semi, 1.5, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)
        v2_m1_100 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 1, 1.00, 0.35, target_semi, 1.0, 0.25, 56.0, 0.015, 0.010, 0.0, 0.04, fee, 1.10, init_cap)
        v2_m2_100 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 2, 1.00, 0.40, target_semi, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)
        v2_m2_85  = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 2, 0.85, 0.35, target_semi, 1.5, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, init_cap)
        v2_m2_16x = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 2, 1.60, 0.45, target_semi, 1.5, 0.25, 56.0, 0.020, 0.010, hr_rate, 0.04, fee, 1.10, init_cap)

        res_d = {
            "00_Buy_and_Hold_1x": bh,
            "M1a_BaseMerton_100_1x": m1a,
            "M1c_BaseMerton_85_1x": m1c,
            "V2_ERLock_100_1x": v2_m0_100,
            "V2_ERLock_85_1x": v2_m0_85,
            "V2_ERGrid_100_1x": v2_m1_100,
            "V2_SmoothBlend_100_1x": v2_m2_100,
            "V2_SmoothBlend_85_1x": v2_m2_85,
            "V2_SmoothBlend_1.6x": v2_m2_16x,
        }
        return {k: curve_stats(cv, init_cap) for k, cv in res_d.items()}

    if is_btc:
        rows = []
        for reg_name, s_d, e_d in REGIMES_9YR:
            s_ts = pd.Timestamp(s_d, tz="UTC")
            e_ts = pd.Timestamp(e_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
            sub = df.loc[(df["timestamp"] >= s_ts) & (df["timestamp"] <= e_ts)]
            res = eval_slice(sub)
            for st_n, (roi, dd) in res.items():
                rows.append((reg_name, st_n, round(roi, 2), round(dd, 2)))

        rdf = pd.DataFrame(rows, columns=["Regime", "Strategy", "ROI%", "MaxDD%"])
        pr = rdf.pivot(index="Strategy", columns="Regime", values="ROI%")
        pd_ = rdf.pivot(index="Strategy", columns="Regime", values="MaxDD%")

        comp = pd.DataFrame(index=pr.index)
        comp["9Yr_ROI%"] = pr["R8_Full_9Yr_17_26"]
        comp["9Yr_DD%"] = pd_["R8_Full_9Yr_17_26"]
        comp["9Yr_Calmar"] = (comp["9Yr_ROI%"] / comp["9Yr_DD%"].clip(lower=1)).round(2)
        comp["Crash18%"] = pr["R1_Crash_2017_2018"]
        comp["Bull20%"] = pr["R3_Bull_2020_2021"]
        comp["Bear22%"] = pr["R4_Bear_2021_2022"]
        comp["Side23%"] = pr["R5_Sideway_2023"]
        comp["Bull24_25%"] = pr["R6_Bull_2023_2025"]
        comp["Bear25_26%"] = pr["R7_Bear_2025_2026"]

        rolls = build_rolling_zero_trend_windows(df, target_n=30)
        r_acc: dict[str, list[float]] = {}
        for _, si, ei in rolls:
            sub = df.iloc[si:ei]
            res = eval_slice(sub)
            for st_n, (roi, _) in res.items():
                r_acc.setdefault(st_n, []).append(roi)
        z_rows = []
        for st_n, r_l in r_acc.items():
            ra = np.array(r_l)
            z_rows.append({"Strategy": st_n, "ZeroT_Win%": round(float((ra > 0).mean() * 100), 1), "ZeroT_Mean%": round(float(ra.mean()), 2), "ZeroT_Min%": round(float(ra.min()), 2)})
        comp = comp.join(pd.DataFrame(z_rows).set_index("Strategy")).sort_values("9Yr_Calmar", ascending=False)
        comp.to_csv(OUT_DIR / "math_v2_btc_9yr.csv")
        print(f"\n=== {asset_label} (9.28 YRS + 30 ZERO-TREND WINDOWS) ===")
        print(comp.round(2).to_string())
    else:
        n_years = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400)
        res = eval_slice(df)
        print(f"\n=== {asset_label} ({n_years:.2f} YRS FULL) ===")
        rows = []
        for st_n, (roi, dd) in res.items():
            cagr = ((1.0 + roi / 100.0) ** (1.0 / n_years) - 1.0) * 100.0
            rows.append({"Strategy": st_n, "ROI%": round(roi, 2), "CAGR%/yr": round(cagr, 2), "MaxDD%": round(dd, 2), "Calmar": round(roi / max(1.0, dd), 2)})
        print(pd.DataFrame(rows).sort_values("Calmar", ascending=False).to_string(index=False))


def main() -> None:
    t0 = time.perf_counter()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)

    for sym, semi, is_btc in [
        ("btcusdt", 0.022, True),
        ("paxgusdt", 0.007, False),
        ("ethusdt", 0.028, False),
    ]:
        raw = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet")
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
        df = prepare_v2_features(raw)
        evaluate_dataset(df, semi, sym.upper(), is_btc)

    print(f"\nCompleted all 3 assets in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
