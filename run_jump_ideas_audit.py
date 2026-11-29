"""Comprehensive Audit of the 4 New Mathematical Jump-Handling Ideas Across ALL Assets & Mirrors.

Tests (all 0x Spot, 100% Causal shift(1), ZERO lookahead):
  0) Baseline: Grand Unified Inf CVT v2
  1) Idea 1: Overnight Gap Share + Tail Kurtosis + Macro-200D Core Anchor
  2) Idea 2: Schmitt Trigger Hysteresis (Fast concave climb u^0.45, sticky asymmetric bear exit)
  3) Idea 3: Jump-Aware 2-State Kalman Filter (boosts Kalman gain K_t on >2.2sigma shocks)
  4) Idea 4: Bayesian Long-Horizon Drift Prior (1Y Sharpe soft anchor into TrendScore)
  5) Idea 5: Unified v3 Synthesis (combines Idea 1 + Idea 2 + Idea 3 + Idea 4 cleanly)

Evaluated across Crypto Majors, Altcoins (-69% DOT to +25x SOL), Memecoins (DOGE, PEPE),
Gold (PAXG), US Growth/Index Stocks (NVDA, TSLA, QQQ), AND their Inverted 1/P & Stitched Mirrors!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_all_mirrors_unified import stitch_mirror
from run_alt_meme_stock_study import fetch_yahoo_1d
from run_grand_unified_cvt import _sim_grand_unified, prepare_grand_features
from run_high_dd_alpha import summarize
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_v3_features(df: pd.DataFrame, tdy: float) -> pd.DataFrame:
    """Add strictly causal Gap Ratio, Kurtosis, Macro z200, Jump-Kalman velocity, and 1Y Drift Prior."""
    feat = prepare_grand_features(df, tdy)
    d = df.set_index("timestamp").resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    o = d["open"].to_numpy(float)
    c = d["close"].to_numpy(float)
    n_d = len(c)

    r_cc = np.zeros(n_d, float)
    r_gap = np.zeros(n_d, float)
    for i in range(1, n_d):
        if c[i - 1] > 0 and c[i] > 0 and o[i] > 0:
            r_cc[i] = math.log(c[i] / c[i - 1])
            r_gap[i] = math.log(o[i] / c[i - 1])

    s_cc = pd.Series(r_cc, index=d.index)
    s_gap = pd.Series(r_gap, index=d.index)
    v20 = s_cc.rolling(20, min_periods=5).std().fillna(0.02).clip(lower=0.004)

    # Idea 1 signals: Overnight Gap Share (0 for 24/7 crypto, high for stocks!) + Excess Tail Kurtosis proxy
    rv60 = (s_cc ** 2).rolling(60, min_periods=15).sum().clip(lower=1e-6)
    gv60 = (s_gap ** 2).rolling(60, min_periods=15).sum()
    gap_share = (gv60 / rv60).fillna(0.0).clip(0.0, 1.0)

    abs_med20 = s_cc.abs().rolling(20, min_periods=5).median().clip(lower=0.002)
    tail_ratio = (s_cc.abs().rolling(20, min_periods=5).max() / abs_med20).fillna(2.5).clip(1.0, 12.0)

    # Macro 200D z-score
    s200 = d["close"].rolling(200, min_periods=20).mean()
    z200 = ((d["close"] / s200 - 1.0) / (4.0 * v20.clip(lower=0.01))).clip(-1.0, 1.0)

    # Idea 3: Jump-Aware 2-State Kalman Filter on log-price y_t = log(close)
    # State = [level, velocity (daily drift)]. When |innovation| > 2.2 * sigma_t, boost gain!
    y = np.log(np.maximum(c, 1e-8))
    kal_sig = np.zeros(n_d, float)
    x_lvl = y[0]
    x_vel = 0.0
    v20_arr = v20.to_numpy(float)
    for i in range(1, n_d):
        pred = x_lvl + x_vel
        innov = y[i] - pred
        sig_i = max(0.005, v20_arr[i])
        z_in = abs(innov) / sig_i
        # Dynamic Kalman Gain: calm -> slow smooth (0.12), shock/jump -> snap up to 0.55!
        k_lvl = 0.12 if z_in < 2.2 else min(0.55, 0.12 + 0.14 * (z_in - 2.2))
        k_vel = 0.015 if z_in < 2.2 else min(0.08, 0.015 + 0.020 * (z_in - 2.2))
        x_lvl = pred + k_lvl * innov
        x_vel = 0.96 * x_vel + k_vel * innov
        # Normalized velocity trend signal in [-1, 1]
        kal_sig[i] = math.tanh((x_vel / sig_i) * 8.0)

    # Idea 4: Bayesian Long-Horizon Drift Prior (rolling 252d/365d Sharpe proxy)
    w_long = int(min(tdy, 252))
    mu_long = s_cc.rolling(w_long, min_periods=30).mean()
    sig_long = s_cc.rolling(w_long, min_periods=30).std().clip(lower=0.005)
    sr_long = ((mu_long / sig_long) * math.sqrt(tdy)).fillna(0.0).clip(-1.5, 2.5) / 2.0  # in [-0.75, 1.25]

    ind = pd.DataFrame(
        {
            "gap_share": gap_share.shift(1).fillna(0.0),
            "tail_ratio": tail_ratio.shift(1).fillna(2.5),
            "z200_d": z200.shift(1).fillna(0.0),
            "kal_sig": pd.Series(kal_sig, index=d.index).shift(1).fillna(0.0),
            "sr_long": sr_long.shift(1).fillna(0.0),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    for col in ind.columns:
        feat[col] = mapped[col].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_jump_idea(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    idea_mode: int,  # 1=Gap+MacroAnchor, 2=SchmittTrigger, 3=JumpKalman, 4=BayesDriftPrior, 5=Combo_v3
    tdy: float, cy: float, fee: float, cap: float
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    sqrt_td = math.sqrt(tdy)

    # Schmitt trigger daily state
    last_day = ts_ms[0] // 86400000
    schmitt_bear = False
    bear_streak = 0

    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc

        don_sig = 2.0 * (don[i] - 0.5)
        t_evo = 0.70 * tsm[i] + 0.30 * don_sig
        te = 0.60 * tsc[i] + 0.25 * t_evo + 0.15 * vsig[i]

        # Idea 3 / 5: Blend Jump-Aware Kalman velocity signal (30%)
        if idea_mode == 3 or idea_mode == 5:
            te = 0.70 * te + 0.30 * kal_sig[i]

        # Idea 4 / 5: Soft Bayesian Long-Term Drift Prior (+0.20 * max(0, sr_long) when not crashing)
        if idea_mode == 4 or idea_mode == 5:
            # Boost positive secular drift prior gently; allow negative sr_long to speed bear exits slightly
            te = te + 0.18 * sr_long[i]
            if te > 1.0:
                te = 1.0
            elif te < -1.0:
                te = -1.0

        pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
        p_u = 1.0 - 0.40 * pers
        calm_asset = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))

        # Idea 1 / 5: Overnight Gap Share + Tail Kurtosis softens calm_asset threshold naturally!
        gap_boost = min(1.0, gap_sh[i] / 0.35) if (idea_mode == 1 or idea_mode == 5) else 0.0
        eff_calm = max(calm_asset, 0.85 * gap_boost)

        bear_center = -0.16 - 0.22 * eff_calm

        # Idea 2 / 5: Schmitt Trigger Hysteresis (updated cleanly at day boundaries)
        if idea_mode == 2 or idea_mode == 5:
            cur_day = ts_ms[i] // 86400000
            if cur_day > last_day:
                if te < bear_center - 0.05:
                    bear_streak += 1
                else:
                    bear_streak = 0
                if not schmitt_bear and bear_streak >= 3:
                    schmitt_bear = True
                elif schmitt_bear and te > bear_center + 0.12:
                    schmitt_bear = False
                last_day = cur_day

            if schmitt_bear:
                bf = 1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
            else:
                # Sticky while not triggered: keeps higher floor on minor dips!
                bf = 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
            # Fast concave entry u^0.45
            u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
            wt = (u ** 0.45) * bf
        else:
            bf = 1.0 / (1.0 + math.exp(-(10.0 + 3.0 * pers) * (te - bear_center)))
            u = min(1.0, max(0.0, (te - bear_center) / (0.52 - bear_center)))
            wt = (u ** p_u) * bf

        # Idea 1 / 5: Macro-200D Core Anchor when gap_share or tail_ratio is high and z200 > 0.15
        if (idea_mode == 1 or idea_mode == 5) and z200_d[i] > 0.15 and te > -0.28:
            # Stronger core hold when overnight gaps exist (growth stocks) vs pure 24/7 crypto
            gap_w = 0.55 + 0.35 * gap_boost
            macro_floor = min(0.88, gap_w * min(1.0, (z200_d[i] - 0.10) / 0.45)) * bf
            if wt < macro_floor:
                wt = macro_floor

        ev = 0.5 * (er2[i] + er3[i])
        er_lo = max(0.10, erb[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
        )

        ann_vol_fast = v20[i] * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))
        wchop = (vpe * 0.50 + (1.0 - vpe) * wt) * bf
        if (idea_mode == 1 or idea_mode == 5) and z200_d[i] > 0.25 and gap_boost > 0.3 and te > -0.15:
            wchop = max(wchop, 0.75 * bf)

        tw = pl * wt + (1.0 - pl) * wchop

        # Hyper-Spike / Tail Kurtosis Pull toward 50/50 on explosive meme spikes
        tail_mult = 1.0 + (0.25 * min(1.0, max(0.0, (tail_r[i] - 4.0) / 4.0)) if (idea_mode == 1 or idea_mode == 5) else 0.0)
        if ann_vol_fast > 0.85 and sr[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r * tail_mult)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = dsv[i] * sqrt_td
        dyn_t = (1.35 + 0.25 * eff_calm) * dsv_b[i]
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * eff_calm)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * v20[i]))
        eb = bc + pl * (0.020 - bc)

        oo, hh, ll, cc = o[i], h[i], l[i], c[i]
        pts = np.empty(4, np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc
        for s in range(4):
            p = pts[s]
            eq = usdt + qty * p
            if eq <= 0.0:
                break
            wn = (qty * p) / eq
            if wn > tw + eb:
                ex = min(qty * p, qty * p - tw * eq)
                if ex >= 25.0:
                    qty -= ex / p
                    usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                nd = min(usdt, tw * eq - qty * p)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p
                    usdt -= nd
        eq_c[i] = usdt + qty * cc
    return eq_c


def main() -> None:
    t0 = time.time()
    bench: list[tuple[str, pd.DataFrame, float, float]] = []

    for sym, lbl in [
        ("btcusdt", "BTC (9.28y)"),
        ("ethusdt", "ETH (9.28y)"),
        ("solusdt", "SOL (6.30y)"),
        ("dotusdt", "DOT (6.28y, -69%)"),
        ("dogeusdt", "DOGE Meme (7.40y)"),
        ("pepeusdt", "PEPE Meme (3.57y)"),
        ("paxgusdt", "Gold (6.24y)"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        bench.append((lbl, df, 365.0, 365.0 * 288.0))
        bench.append((f"{lbl.split()[0]}_Inv(1/P)", invert_ohlcv(df), 365.0, 365.0 * 288.0))
        if sym in ("btcusdt", "solusdt", "dogeusdt", "pepeusdt"):
            bench.append((f"{lbl.split()[0]}_Stitch2x", stitch_mirror(df), 365.0, 365.0 * 288.0))

    for ticker in ["NVDA", "TSLA", "QQQ"]:
        df = fetch_yahoo_1d(ticker, "10y")
        bench.append((f"{ticker} (10y)", df, 252.0, 252.0))
        bench.append((f"{ticker}_Inv(1/P)", invert_ohlcv(df), 252.0, 252.0))
        bench.append((f"{ticker}_Stitch20y", stitch_mirror(df), 252.0, 252.0))

    rows = []
    cap = 1_000_000.0
    fee = 0.0002
    for lbl, df, tdy, cy in bench:
        feat = prepare_v3_features(df, tdy)
        ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
        o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
        l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
        yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

        bh = ((cap * (1.0 - fee)) / float(o[0])) * c
        e0 = _sim_grand_unified(
            o, h, l, c,
            feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
            feat["ann_vol_slow"].to_numpy(float), feat["spike_ratio"].to_numpy(float), feat["vol_sig"].to_numpy(float),
            feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
            feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
            feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
            feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
            tdy, cy, fee, 0.04, cap,
        )
        args = (
            ts_ms, o, h, l, c,
            feat["trend_score"].to_numpy(float), feat["tsmom"].to_numpy(float), feat["vol20_d"].to_numpy(float),
            feat["ann_vol_slow"].to_numpy(float), feat["spike_ratio"].to_numpy(float), feat["vol_sig"].to_numpy(float),
            feat["down_semi"].to_numpy(float), feat["dsv_base_ann"].to_numpy(float),
            feat["er20"].to_numpy(float), feat["er30"].to_numpy(float), feat["er_base"].to_numpy(float),
            feat["ci20"].to_numpy(float), feat["vr5"].to_numpy(float), feat["vr_slow"].to_numpy(float),
            feat["asym_ratio"].to_numpy(float), feat["don_pos"].to_numpy(float),
            feat["gap_share"].to_numpy(float), feat["tail_ratio"].to_numpy(float),
            feat["z200_d"].to_numpy(float), feat["kal_sig"].to_numpy(float), feat["sr_long"].to_numpy(float),
        )
        res_m = [summarize(bh, cap, yrs), summarize(e0, cap, yrs)]
        for im in (1, 2, 3, 4, 5):
            eq = _sim_jump_idea(*args, im, tdy, cy, fee, cap)
            res_m.append(summarize(eq, cap, yrs))

        sb, s0, s1, s2, s3, s4, s5 = res_m
        rows.append({
            "Asset": lbl,
            "Hold": f"{sb['Mult']}x",
            "v2_Base": f"{s0['Mult']}x ({s0['MaxDD%']:.0f}%)",
            "I1_GapMacro": f"{s1['Mult']}x ({s1['MaxDD%']:.0f}%)",
            "I2_Schmitt": f"{s2['Mult']}x ({s2['MaxDD%']:.0f}%)",
            "I3_Kalman": f"{s3['Mult']}x ({s3['MaxDD%']:.0f}%)",
            "I4_DriftPrior": f"{s4['Mult']}x ({s4['MaxDD%']:.0f}%)",
            "I5_Combo_v3": f"{s5['Mult']}x ({s5['MaxDD%']:.0f}%)",
        })

    print(f"\n=== 4 NEW MATH IDEAS + COMBO v3 ACROSS 27 ASSETS & MIRRORS (Mult (MaxDD%), 0x SPOT) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
