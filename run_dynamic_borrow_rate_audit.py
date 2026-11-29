"""Time-Varying Margin Borrow & Funding Rate Audit Across ALL 66 Benchmarks.

Tests what happens across real market borrow-rate regimes:
  1) Spot_0x (Baseline, 0 borrow cost)
  2) LeanSmart_1.5x @ Cheap Broker / Calm Pool (5.5%/yr)
  3) LeanSmart_1.5x @ Standard Crypto Margin (10.5%/yr)
  4) RateBlind_1.5x under Dynamic Euphoria Funding (pays live r_borrow(t) up to 45%/yr while using static 5.5% in Kelly!)
  5) RateAware_1.5x under Dynamic Euphoria Funding (feeds live causal r_borrow(t) into Lean Thm 13 smartHalfKellyCap!)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_all_mirrors_unified import stitch_mirror
from run_lean_breakthrough_levers import add_intraday_1h_osc
from run_massive_realworld_audit import fetch_yahoo_safe, full_stats
from run_math_bounds_and_5upgrades import prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_dynamic_borrow_features(feat: pd.DataFrame, df: pd.DataFrame, tdy: float) -> pd.DataFrame:
    """Compute strictly causal shift(1) effective Kelly drift/variance & time-varying exchange borrow rate r_dyn(t)."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).fillna(0.0)
    neg = r.clip(upper=0.0)

    w_mu = int(min(tdy, 252))
    mu_geo = r.rolling(w_mu, min_periods=30).mean() * tdy
    sig_long = (r.rolling(w_mu, min_periods=30).std().clip(lower=0.01)) * math.sqrt(tdy)
    sig_20 = (r.rolling(20, min_periods=5).std().clip(lower=0.01)) * math.sqrt(tdy)
    dsv_20 = (np.sqrt((neg ** 2).rolling(20, min_periods=5).mean()).clip(lower=0.008)) * math.sqrt(tdy)
    sigma_eff2 = np.maximum(sig_long ** 2, np.maximum(sig_20 ** 2, dsv_20 ** 2)).clip(lower=0.02)

    t_yrs = max(0.5, float(w_mu) / tdy)
    t_stat = (mu_geo / (sig_long / math.sqrt(t_yrs))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 3.5)
    mu_arith_post = shrink * (mu_geo + 0.5 * (sig_long ** 2))

    # Realistic Endogenous Dynamic Borrow / Perp Funding Rate r_dyn(t) (all causal shift(1)):
    # Base = 5.5%/yr; when 30d z-momentum & high vol euphoria spike, borrow/funding jumps up toward 45%/yr!
    m30 = (np.log(d / d.shift(30)).fillna(0.0) / (sig_20 / math.sqrt(tdy) * math.sqrt(30.0)).clip(lower=0.02)).clip(0.0, 3.0)
    # High-vol assets also command higher borrow scarcity spread during manias
    vol_regime = (sig_20 / 0.60).clip(0.2, 2.0)
    r_dyn_ann = (0.055 + 0.14 * (m30 / 1.5) ** 1.5 * vol_regime).clip(0.055, 0.45)

    ind = pd.DataFrame(
        {
            "mu_arith_post": mu_arith_post.shift(1).fillna(0.0),
            "sigma_eff2": sigma_eff2.shift(1).fillna(0.25),
            "r_dyn_ann": r_dyn_ann.shift(1).fillna(0.055),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    for col in ind.columns:
        feat[col] = mapped[col].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_borrow_regime(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, z_1h,
    mu_post, sigma_eff2, r_dyn_ann,
    mode: int,
    # 0 = Spot_0x
    # 1 = CheapBorrow 5.5%/yr (real rate 5.5%, Kelly knows 5.5%)
    # 2 = StdBorrow 10.5%/yr (real rate 10.5%, Kelly knows 10.5%)
    # 3 = DynEuphoria_RateBlind (pays real r_dyn_ann up to 45%/yr, but Kelly blindly assumes 5.5%!)
    # 4 = DynEuphoria_RateAware (pays real r_dyn_ann up to 45%/yr, Lean Thm 13 adapts to live r_dyn_ann!)
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    hrs_yr = cy * (24.0 / (cy / tdy))  # always = tdy * 24.0
    maint_ml = 1.10
    sqrt_td = math.sqrt(tdy)
    is_intraday = cy > (tdy * 2.0)

    last_day = ts_ms[0] // 86400000
    last_hour = ts_ms[0] // 3600000
    schmitt_bear = False
    bear_streak = 0
    liquidated = False

    for i in range(n):
        if liquidated:
            eq_c[i] = max(0.0, usdt)
            continue

        # Determine actual exchange hourly borrow rate for mode
        if mode == 1:
            real_r_ann = 0.055
            kelly_r_ann = 0.055
        elif mode == 2:
            real_r_ann = 0.105
            kelly_r_ann = 0.105
        elif mode == 3:
            real_r_ann = r_dyn_ann[i]
            kelly_r_ann = 0.055  # Rate-blind!
        elif mode == 4:
            real_r_ann = r_dyn_ann[i]
            kelly_r_ann = r_dyn_ann[i]  # Rate-aware Lean Thm 13!
        else:
            real_r_ann = 0.0
            kelly_r_ann = 0.0

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0 and mode > 0:
                hrs = cur_hour - last_hour
                hr_rate = real_r_ann / (365.0 * 24.0)
                usdt -= (-usdt) * ((1.0 + hr_rate) ** hrs - 1.0)
            last_hour = cur_hour

        if usdt > 0.0:
            usdt += usdt * epc

        don_sig = 2.0 * (don[i] - 0.5)
        t_evo = 0.70 * tsm[i] + 0.30 * don_sig
        te = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vsig[i]
        j_w = min(0.35, 0.12 + 0.30 * max(jump_sh[i], min(1.0, gap_sh[i] / 0.35)))
        te = 0.55 * ((1.0 - j_w) * te + j_w * kal_sig[i]) + 0.45 * ir_trend[i]

        pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))
        gap_boost = min(1.0, gap_sh[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        eff_calm = max(calm_asset, 0.70 * gap_boost)
        bear_center = -0.16 - 0.22 * eff_calm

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

        bf = 1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08)))) if schmitt_bear else 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
        u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
        wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf

        ev = 0.5 * (er2[i] + er3[i])
        er_lo = max(0.10, erb[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
        )

        diff_vol_d = bpv_vol_d[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))
        wchop = (vpe * 0.50 + (1.0 - vpe) * wt) * bf
        tw = pl * wt + (1.0 - pl) * wchop

        if ann_vol_fast > 0.85 and sr[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = dsv[i] * sqrt_td
        dyn_t = (1.35 + 0.25 * eff_calm) * dsv_bocpd[i]
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * eff_calm)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        if is_intraday and tw > 0.25:
            z1 = z_1h[i]
            if z1 > 1.10:
                trim = 0.20 * min(1.0, (z1 - 1.10) / 1.40)
                tw = max(0.15, tw - trim)
                eb = min(eb, 0.006)
            elif z1 < -1.10:
                add = 0.18 * min(1.0, (-z1 - 1.10) / 1.40)
                tw = min(1.0, tw + add)
                eb = min(eb, 0.006)

        max_cap = 1.0
        if mode > 0:
            # Exact Lean Theorem 13 using live kelly_r_ann
            hk = (mu_post[i] - kelly_r_ann) / (2.0 * sigma_eff2[i])
            l_smart = min(1.50, max(1.0, hk))
            if (
                l_smart > 1.0
                and (not schmitt_bear)
                and te > 0.25
                and kal_sig[i] > 0.10
                and tw > 0.72
                and jump_sh[i] < 0.35
            ):
                d_ratio = dsv_a / max(0.05, dsv_bocpd[i])
                calm_g = min(1.0, max(0.0, (1.15 - d_ratio) / 0.30))
                trend_g = min(1.0, max(0.0, (te - 0.25) / 0.30))
                tw = tw + (l_smart - 1.0) * calm_g * trend_g * (0.50 + 0.50 * pl)
                max_cap = 1.50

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
                liquidated = True
                usdt = 0.0
                qty = 0.0
                break
            if usdt < 0.0:
                ml = (qty * p) / (-usdt)
                if ml <= maint_ml:
                    liquidated = True
                    usdt = max(0.0, eq)
                    qty = 0.0
                    break
            wn = (qty * p) / eq
            if wn > tw + eb:
                ex = min(qty * p, qty * p - tw * eq)
                if ex >= 25.0:
                    qty -= ex / p
                    usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                max_buy = max_cap * eq - qty * p
                nd = min(tw * eq - qty * p, max_buy)
                if max_cap <= 1.0001:
                    nd = min(nd, usdt)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p
                    usdt -= nd
        eq_c[i] = max(0.0, usdt + qty * cc)
    return eq_c


def main() -> None:
    t0 = time.time()
    raw_assets: list[tuple[str, pd.DataFrame, float, float]] = []
    for sym, key in [
        ("btcusdt", "BTC"), ("ethusdt", "ETH"), ("solusdt", "SOL"),
        ("adausdt", "ADA"), ("dotusdt", "DOT"), ("dogeusdt", "DOGE"),
        ("pepeusdt", "PEPE"), ("paxgusdt", "PAXG"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        raw_assets.append((key, df, 365.0, 365.0 * 288.0))
    for ticker in ["SPY", "QQQ", "IWM", "TLT", "SLV", "USO", "NVDA", "TSLA", "AAPL", "MSFT", "META", "BABA", "XOM", "COIN"]:
        df = fetch_yahoo_safe(ticker, "10y")
        if df is not None:
            raw_assets.append((ticker, df, 252.0, 252.0))

    cap = 1_000_000.0; fee = 0.0002
    records: list[dict] = []
    for key, df_orig, tdy, cy in raw_assets:
        for vtype, lbl, df in [("Normal", key, df_orig), ("Inv_1/P", f"{key}_Inv", invert_ohlcv(df_orig)), ("Stitch_2x", f"{key}_St2x", stitch_mirror(df_orig))]:
            feat = add_dynamic_borrow_features(add_intraday_1h_osc(prepare_u5_features(df, tdy), df), df, tdy)
            ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
            o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float); l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
            yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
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
                feat["tsc_bpv"].to_numpy(float), feat["jump_share"].to_numpy(float),
                feat["bpv_vol_d"].to_numpy(float), feat["dsv_bocpd"].to_numpy(float),
                feat["ir_trend"].to_numpy(float), feat["z_1h"].to_numpy(float),
                feat["mu_arith_post"].to_numpy(float), feat["sigma_eff2"].to_numpy(float), feat["r_dyn_ann"].to_numpy(float),
            )
            res = {}
            for m, nm in [(0, "sp"), (1, "cheap"), (2, "std"), (3, "blind"), (4, "aware")]:
                eq = _sim_borrow_regime(*args, m, tdy, cy, fee, cap)
                res[nm] = full_stats(eq, cap, yrs)
            records.append({"Variant": vtype, "Asset": lbl, **res})

    print("\n=== KEY ASSETS UNDER DIFFERENT EXCHANGE MARGIN BORROW RATES (Mult (MaxDD%)) ===")
    hl = {"BTC", "BTC_St2x", "ETH", "SOL", "NVDA", "TSLA", "SPY", "QQQ", "PAXG", "TLT"}
    print(pd.DataFrame([
        {
            "Asset": r["Asset"],
            "Spot_0x": f"{r['sp']['Mult']:.2f}x",
            "Cheap_5.5%": f"{r['cheap']['Mult']:.2f}x ({r['cheap']['MaxDD%']:.0f}%)",
            "Std_10.5%": f"{r['std']['Mult']:.2f}x ({r['std']['MaxDD%']:.0f}%)",
            "DynRate_Blind": f"{r['blind']['Mult']:.2f}x ({r['blind']['MaxDD%']:.0f}%)",
            "DynRate_LeanAware": f"{r['aware']['Mult']:.2f}x ({r['aware']['MaxDD%']:.0f}%)",
        }
        for r in records if r["Asset"] in hl
    ]).to_string(index=False))

    agg = []
    for gname, filt in [("1.Normal_Real", "Normal"), ("2.Inv_1/P", "Inv_1/P"), ("3.Stitch_2x", "Stitch_2x"), ("ALL_66", None)]:
        sub = records if filt is None else [r for r in records if r["Variant"] == filt]
        n = len(sub)
        for mk, mn in [("sp", "Spot_0x"), ("cheap", "Cheap_5.5%"), ("std", "Std_10.5%"), ("blind", "DynEuph_Blind"), ("aware", "DynEuph_LeanAware")]:
            mults = np.array([max(1e-9, r[mk]["Mult"]) for r in sub])
            cagrs = np.array([r[mk]["CAGR%"] for r in sub])
            maxdds = np.array([r[mk]["MaxDD%"] for r in sub])
            agg.append({
                "Group(N)": f"{gname}({n})", "Model": mn,
                "GeoMean": f"{float(np.exp(np.mean(np.log(mults)))):.2f}x",
                "Median": f"{np.median(mults):.2f}x",
                "MeanCAGR": f"{np.mean(cagrs):+.2f}%",
                "MaxDD%": f"{np.mean(maxdds):.1f}%",
                "Lose(<1x)": f"{int(np.sum(mults < 1.0))}/{n}",
                ">Spot_0x": f"{int(np.sum([r[mk]['Mult'] > r['sp']['Mult'] for r in sub]))}/{n}",
            })
    print(f"\n=== ALL 66 BENCHMARKS VERDICT ACROSS EXCHANGE BORROW-RATE REGIMES [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg).to_string(index=False))


if __name__ == "__main__":
    main()
