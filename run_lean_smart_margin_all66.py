"""Lean Theorem 13 Smart Half-Kelly Margin Audit Across ALL 66 Benchmarks (Real + 1/P + 2x Mirrors).

Compares side-by-side:
  1) Hold                  : Buy & Hold
  2) v2_Base (0x)          : Grand Unified Inf CVT v2
  3) BestSpot_0x           : U123_Clean (+ 1H IntraOsc when 5m intraday available)
  4) Blind_Turbo_1.5x      : Margin without Lean Theorem 13 Half-Kelly Drift/Var Gate
  5) Lean_SmartMargin_1.35x: Exact Lean Theorem 13 Half-Kelly Cap + Instant Crash Cut (10.5%/yr borrow, 1.10 maint_ml)
  6) Lean_SmartMargin_1.50x: Exact Lean Theorem 13 Half-Kelly Cap up to 1.50x
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_all_mirrors_unified import stitch_mirror
from run_grand_unified_cvt import _sim_grand_unified
from run_lean_breakthrough_levers import add_intraday_1h_osc
from run_massive_realworld_audit import fetch_yahoo_safe, full_stats
from run_math_bounds_and_5upgrades import prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_lean_half_kelly_cap(feat: pd.DataFrame, df: pd.DataFrame, tdy: float, r_borrow: float = 0.105) -> pd.DataFrame:
    """Compute strictly causal shift(1) Lean Theorem 13 Half-Kelly ceiling raw ratio: (mu_post - r_borrow) / (2 * sigma_eff^2)."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).fillna(0.0)
    neg = r.clip(upper=0.0)

    w_mu = int(min(tdy, 252))
    mu_geo = r.rolling(w_mu, min_periods=30).mean() * tdy
    sig_long = (r.rolling(w_mu, min_periods=30).std().clip(lower=0.01)) * math.sqrt(tdy)
    sig_20 = (r.rolling(20, min_periods=5).std().clip(lower=0.01)) * math.sqrt(tdy)
    dsv_20 = (np.sqrt((neg ** 2).rolling(20, min_periods=5).mean()).clip(lower=0.008)) * math.sqrt(tdy)

    # Conservative effective annualized variance = max(sig_long^2, sig_20^2, dsv_20^2)
    sigma_eff2 = np.maximum(sig_long ** 2, np.maximum(sig_20 ** 2, dsv_20 ** 2)).clip(lower=0.02)

    # Bayesian James-Stein drift shrinkage (requires persistent multi-month t-stat > ~1.7 before margin turns on)
    t_yrs = max(0.5, float(w_mu) / tdy)
    t_stat = (mu_geo / (sig_long / math.sqrt(t_yrs))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 3.5)
    mu_arith_post = shrink * (mu_geo + 0.5 * (sig_long ** 2))

    # Lean Theorem 13: Half-Kelly = (mu_post - r_borrow) / (2 * sigma_eff^2)
    hk_raw = ((mu_arith_post - r_borrow) / (2.0 * sigma_eff2)).fillna(0.0).clip(0.0, 3.0)

    ind = pd.DataFrame({"hk_raw": hk_raw.shift(1).fillna(0.0)})
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["hk_raw"] = mapped["hk_raw"].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_lean_smart_margin(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, z_1h, hk_raw,
    mode: int,  # 0=BestSpot_0x, 1=BlindTurbo_1.5x, 2=LeanSmart_1.35x, 3=LeanSmart_1.50x
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    hourly_margin_rate = 0.000012  # ~10.5%/yr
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

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0:
                hrs = cur_hour - last_hour
                usdt -= (-usdt) * ((1.0 + hourly_margin_rate) ** hrs - 1.0)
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

        # Intraday 1H oscillation harvesting ONLY when 5m intraday candles exist (prevents 1D leakage/artifacts)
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

        # Smart Margin Control
        max_cap = 1.0
        if mode == 1:
            # Blind Turbo 1.50x (ignores hk_raw drift/var check)
            if (not schmitt_bear) and te > 0.25 and tw > 0.75:
                d_ratio = dsv_a / max(0.05, dsv_bocpd[i])
                calm_g = min(1.0, max(0.0, (1.20 - d_ratio) / 0.35))
                trend_g = min(1.0, max(0.0, (te - 0.25) / 0.35))
                tw = tw + 0.50 * calm_g * trend_g * (0.40 + 0.60 * pl)
            max_cap = 1.50
        elif mode in (2, 3):
            # Lean Theorem 13: Exact Half-Kelly Ceiling + Instant Crash/Jump Deleverage
            l_max = 1.35 if mode == 2 else 1.50
            l_smart = min(l_max, max(1.0, hk_raw[i]))
            # Deleverage cleanly back to <= 1.00x if ANY short-term stress/jump/bear/kalman turn appears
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
                max_cap = l_max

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
    raw_assets: list[tuple[str, str, pd.DataFrame, float, float]] = []

    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"),
        ("ethusdt", "ETH", "Crypto"),
        ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"),
        ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"),
        ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        raw_assets.append((key, cat, df, 365.0, 365.0 * 288.0))

    for ticker, cat in [
        ("SPY", "Index"), ("QQQ", "Index"), ("IWM", "Index"),
        ("TLT", "Bond"), ("SLV", "Commodity"), ("USO", "Commodity"),
        ("NVDA", "Stock"), ("TSLA", "Stock"), ("AAPL", "Stock"),
        ("MSFT", "Stock"), ("META", "Stock"), ("BABA", "Stock"),
        ("XOM", "Stock"), ("COIN", "Stock"),
    ]:
        df = fetch_yahoo_safe(ticker, "10y")
        if df is not None:
            raw_assets.append((ticker, cat, df, 252.0, 252.0))

    cap = 1_000_000.0
    fee = 0.0002
    records: list[dict] = []

    for key, cat, df_orig, tdy, cy in raw_assets:
        for vtype, lbl, df in [
            ("Normal", key, df_orig),
            ("Inv_1/P", f"{key}_Inv", invert_ohlcv(df_orig)),
            ("Stitch_2x", f"{key}_St2x", stitch_mirror(df_orig)),
        ]:
            feat = add_lean_half_kelly_cap(add_intraday_1h_osc(prepare_u5_features(df, tdy), df), df, tdy)
            ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
            o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
            l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
            yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

            bh = ((cap * (1.0 - fee)) / float(o[0])) * c
            ev2 = _sim_grand_unified(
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
                feat["tsc_bpv"].to_numpy(float), feat["jump_share"].to_numpy(float),
                feat["bpv_vol_d"].to_numpy(float), feat["dsv_bocpd"].to_numpy(float),
                feat["ir_trend"].to_numpy(float), feat["z_1h"].to_numpy(float), feat["hk_raw"].to_numpy(float),
            )
            es0 = _sim_lean_smart_margin(*args, 0, tdy, cy, fee, cap)
            ebt = _sim_lean_smart_margin(*args, 1, tdy, cy, fee, cap)
            es1 = _sim_lean_smart_margin(*args, 2, tdy, cy, fee, cap)
            es2 = _sim_lean_smart_margin(*args, 3, tdy, cy, fee, cap)

            records.append({
                "Variant": vtype, "Asset": lbl, "Yrs": round(yrs, 2),
                "sb": full_stats(bh, cap, yrs),
                "sv2": full_stats(ev2, cap, yrs),
                "ss0": full_stats(es0, cap, yrs),
                "sbt": full_stats(ebt, cap, yrs),
                "ss1": full_stats(es1, cap, yrs),
                "ss2": full_stats(es2, cap, yrs),
            })

    # Print Highlight Real & Mirror rows
    print("\n=== KEY ASSETS & MIRRORS HEAD-TO-HEAD (Mult (MaxDD%)) ===")
    hl_keys = {"BTC", "BTC_Inv", "BTC_St2x", "ETH", "ETH_Inv", "SOL", "ADA", "DOT", "DOT_Inv", "DOGE", "PAXG", "NVDA", "NVDA_Inv", "TSLA", "SPY", "QQQ", "BABA", "COIN"}
    hrows = []
    for r in records:
        if r["Asset"] in hl_keys:
            hrows.append({
                "Asset": r["Asset"],
                "Hold": f"{r['sb']['Mult']:.2f}x",
                "Spot_0x": f"{r['ss0']['Mult']:.2f}x ({r['ss0']['MaxDD%']:.0f}%)",
                "Blind_1.5x": f"{r['sbt']['Mult']:.2f}x ({r['sbt']['MaxDD%']:.0f}%)",
                "LeanSmart_1.35x": f"{r['ss1']['Mult']:.2f}x ({r['ss1']['MaxDD%']:.0f}%)",
                "LeanSmart_1.50x": f"{r['ss2']['Mult']:.2f}x ({r['ss2']['MaxDD%']:.0f}%)",
            })
    print(pd.DataFrame(hrows).to_string(index=False))

    # Grand Summary across ALL 66 benchmarks
    agg_rows = []
    for gname, filt in [
        ("1.Normal_Real", "Normal"),
        ("2.Inv_1/P", "Inv_1/P"),
        ("3.Stitch_2x", "Stitch_2x"),
        ("ALL_66", None),
    ]:
        sub = records if filt is None else [r for r in records if r["Variant"] == filt]
        n = len(sub)
        for mk, mn in [("sb", "Hold"), ("sv2", "v2_Base(0x)"), ("ss0", "BestSpot(0x)"), ("sbt", "BlindTurbo_1.5x"), ("ss1", "LeanSmart_1.35x"), ("ss2", "LeanSmart_1.50x")]:
            mults = np.array([max(1e-9, r[mk]["Mult"]) for r in sub])
            cagrs = np.array([r[mk]["CAGR%"] for r in sub])
            maxdds = np.array([r[mk]["MaxDD%"] for r in sub])
            losses = int(np.sum(mults < 1.0))
            ruins = int(np.sum(mults < 0.05))
            beat_spot = int(np.sum([r[mk]["Mult"] > r["ss0"]["Mult"] for r in sub]))
            beat_hold = int(np.sum([r[mk]["Mult"] > r["sb"]["Mult"] for r in sub]))
            geo = float(np.exp(np.mean(np.log(mults))))
            agg_rows.append({
                "Group(N)": f"{gname}({n})",
                "Model": mn,
                "GeoMean": f"{geo:.2f}x",
                "Median": f"{np.median(mults):.2f}x",
                "CAGR%": f"{np.mean(cagrs):+.2f}%",
                "MaxDD%": f"{np.mean(maxdds):.1f}%",
                "Lose(<1x)": f"{losses}/{n}",
                "Ruin(<0.05x)": f"{ruins}/{n}",
                ">Hold": f"{beat_hold}/{n}",
                ">Spot_0x": f"{beat_spot}/{n}",
            })
    print(f"\n=== ALL 66 BENCHMARKS GRAND VERDICT: LEAN SMART MARGIN VS BLIND MARGIN VS 0x SPOT [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
