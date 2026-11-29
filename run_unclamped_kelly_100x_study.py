"""Unclamped 1x - 100x Smart Kelly Margin Discovery Across ALL 66 Benchmarks.

Removes the arbitrary 1.50x ceiling completely (Lmax = 100.0x!) and tests:
  0) Spot_0x                  : [0, 1.0x] baseline
  1) Unclamped_FullKelly_100x : min(100, (mu - r)/sigma^2) WITHOUT Theorem 15 discrete jump check
  2) Unclamped_HalfKelly_100x : min(100, (mu - r)/(2*sigma^2)) WITHOUT Theorem 15 discrete jump check
  3) Lean_JumpSafe_HalfKelly  : min(100, HalfKelly, 0.75 / delta_tail)  [Lean Thm 13 + Thm 15]
  4) Lean_JumpSafe_ThirdKelly : min(100, 0.67*HalfKelly, 0.75 / delta_tail)
Also prints exact Max_L_Used (peak margin math actually picked per asset) and Liquidation count!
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


def add_unclamped_kelly_features(feat: pd.DataFrame, df: pd.DataFrame, tdy: float, r_borrow: float = 0.105) -> pd.DataFrame:
    """Compute strictly causal shift(1) Unclamped Kelly (up to 100x) and Lean Thm 15 Jump-Safe Cap."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).fillna(0.0)
    neg = r.clip(upper=0.0)

    w_mu = int(min(tdy, 252))
    mu_geo = r.rolling(w_mu, min_periods=30).mean() * tdy
    sig_long = (r.rolling(w_mu, min_periods=30).std().clip(lower=0.008)) * math.sqrt(tdy)
    sig_20 = (r.rolling(20, min_periods=5).std().clip(lower=0.008)) * math.sqrt(tdy)
    dsv_20 = (np.sqrt((neg ** 2).rolling(20, min_periods=5).mean()).clip(lower=0.006)) * math.sqrt(tdy)

    sigma_eff2 = np.maximum(sig_long ** 2, np.maximum(sig_20 ** 2, dsv_20 ** 2)).clip(lower=0.01)

    t_yrs = max(0.5, float(w_mu) / tdy)
    t_stat = (mu_geo / (sig_long / math.sqrt(t_yrs))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 3.5)
    mu_arith_post = shrink * (mu_geo + 0.5 * (sig_long ** 2))

    hk_100 = ((mu_arith_post - r_borrow) / (2.0 * sigma_eff2)).fillna(0.0).clip(0.0, 100.0)

    # Lean Theorem 15 (Turkey-Proof): Discrete Tail-Jump Survival Ceiling (0.75 / worst_tail_drop)
    # Use EXPANDING all-past observed worst 2-day cumulative log drop (never forgets historical crashes!)
    r2 = r + r.shift(1).fillna(0.0)
    worst_exp_drop = (-r2.expanding(min_periods=20).min()).fillna(0.08).clip(lower=0.05)
    worst_pct_drop = 1.0 - np.exp(-worst_exp_drop)
    sig_d_max = np.maximum(sig_20, dsv_20) / math.sqrt(tdy)
    delta_tail = np.maximum(1.35 * worst_pct_drop, 5.0 * sig_d_max).clip(lower=0.08, upper=0.95)
    l_jump_safe = (0.75 / delta_tail).clip(lower=1.0, upper=100.0)

    ind = pd.DataFrame(
        {
            "hk_100": hk_100.shift(1).fillna(0.0),
            "l_jump_safe": l_jump_safe.shift(1).fillna(1.0),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["hk_100"] = mapped["hk_100"].to_numpy(float)
    feat["l_jump_safe"] = mapped["l_jump_safe"].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_unclamped_100x(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, z_1h, hk_100, l_jump_safe,
    mode: int,  # 0=Spot_0x, 1=FullKelly_100x, 2=HalfKelly_100x, 3=LeanJumpSafe_HK, 4=LeanJumpSafe_1/3K
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    hourly_margin_rate = 0.000012
    maint_ml = 1.10
    sqrt_td = math.sqrt(tdy)
    is_intraday = cy > (tdy * 2.0)

    last_day = ts_ms[0] // 86400000
    last_hour = ts_ms[0] // 3600000
    schmitt_bear = False
    bear_streak = 0
    liquidated = False
    max_tw_used = 0.0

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
            raw_k = hk_100[i]
            if mode == 1:
                l_tgt = min(100.0, max(1.0, 2.0 * raw_k))
            elif mode == 2:
                l_tgt = min(100.0, max(1.0, raw_k))
            elif mode == 3:
                l_tgt = min(100.0, min(l_jump_safe[i], max(1.0, raw_k)))
            else:
                l_tgt = min(100.0, min(l_jump_safe[i], max(1.0, 0.67 * raw_k)))

            if (
                l_tgt > 1.0
                and (not schmitt_bear)
                and te > 0.25
                and kal_sig[i] > 0.10
                and tw > 0.72
                and jump_sh[i] < 0.35
            ):
                d_ratio = dsv_a / max(0.05, dsv_bocpd[i])
                calm_g = min(1.0, max(0.0, (1.15 - d_ratio) / 0.30))
                trend_g = min(1.0, max(0.0, (te - 0.25) / 0.30))
                tw = tw + (l_tgt - 1.0) * calm_g * trend_g * (0.50 + 0.50 * pl)
                max_cap = l_tgt

        if tw > max_tw_used:
            max_tw_used = tw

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
    return eq_c, liquidated, max_tw_used


def main() -> None:
    t0 = time.time()
    raw_assets: list[tuple[str, str, pd.DataFrame, float, float]] = []

    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"), ("ethusdt", "ETH", "Crypto"), ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"), ("dotusdt", "DOT", "Crypto"), ("dogeusdt", "DOGE", "Meme"),
        ("pepeusdt", "PEPE", "Meme"), ("paxgusdt", "PAXG", "Commodity"),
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
            feat = add_unclamped_kelly_features(add_intraday_1h_osc(prepare_u5_features(df, tdy), df), df, tdy)
            ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
            o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
            l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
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
                feat["hk_100"].to_numpy(float), feat["l_jump_safe"].to_numpy(float),
            )
            res = {}
            for m, nm in [(0, "sp"), (1, "fk"), (2, "hk"), (3, "js_hk"), (4, "js_tk")]:
                eq, liq, max_l = _sim_unclamped_100x(*args, m, tdy, cy, fee, cap)
                st = full_stats(eq, cap, yrs)
                st["liq"] = liq
                st["max_l"] = max_l
                res[nm] = st
            records.append({"Variant": vtype, "Asset": lbl, **res})

    print("\n=== UNCLAMPED 1x-100x MATH LEVERAGE DISCOVERY ON KEY ASSETS (Mult (MaxDD%) [MaxL]) ===")
    hl = {"BTC", "BTC_Inv", "BTC_St2x", "ETH", "ETH_Inv", "SOL", "DOT", "DOGE", "PAXG", "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "NVDA_Inv", "TSLA", "META", "BABA"}
    hrows = []
    for r in records:
        if r["Asset"] in hl:
            def fmt(d: dict) -> str:
                tag = " LIQ!" if d["liq"] else ""
                return f"{d['Mult']:.2f}x ({d['MaxDD%']:.0f}%){tag} [{d['max_l']:.1f}x]"
            hrows.append({
                "Asset": r["Asset"],
                "Spot_0x": fmt(r["sp"]),
                "FullKelly100": fmt(r["fk"]),
                "HalfKelly100": fmt(r["hk"]),
                "LeanJumpSafe_HK": fmt(r["js_hk"]),
                "LeanJumpSafe_1/3K": fmt(r["js_tk"]),
            })
    print(pd.DataFrame(hrows).to_string(index=False))

    agg_rows = []
    for gname, filt in [("1.Normal_Real", "Normal"), ("2.Inv_1/P", "Inv_1/P"), ("3.Stitch_2x", "Stitch_2x"), ("ALL_66", None)]:
        sub = records if filt is None else [r for r in records if r["Variant"] == filt]
        n = len(sub)
        for mk, mn in [
            ("sp", "Spot_0x"),
            ("fk", "FullKelly_100x"),
            ("hk", "HalfKelly_100x"),
            ("js_hk", "LeanJumpSafe_HK"),
            ("js_tk", "LeanJumpSafe_1/3K"),
        ]:
            mults = np.array([max(1e-9, r[mk]["Mult"]) for r in sub])
            cagrs = np.array([r[mk]["CAGR%"] for r in sub])
            maxdds = np.array([r[mk]["MaxDD%"] for r in sub])
            maxls = np.array([r[mk]["max_l"] for r in sub])
            liqs = int(np.sum([1 if r[mk]["liq"] else 0 for r in sub]))
            losses = int(np.sum(mults < 1.0))
            beat_spot = int(np.sum([r[mk]["Mult"] > r["sp"]["Mult"] for r in sub]))
            geo = float(np.exp(np.mean(np.log(mults))))
            agg_rows.append({
                "Group(N)": f"{gname}({n})", "Model": mn,
                "GeoMean": f"{geo:.2f}x", "Median": f"{np.median(mults):.2f}x",
                "CAGR%": f"{np.mean(cagrs):+.2f}%", "MaxDD%": f"{np.mean(maxdds):.1f}%",
                "Med_MaxL": f"{np.median(maxls):.2f}x", "Peak_L": f"{np.max(maxls):.1f}x",
                "Liq_Count": f"{liqs}/{n}", "Lose(<1x)": f"{losses}/{n}", ">Spot_0x": f"{beat_spot}/{n}",
            })
    print(f"\n=== ALL 66 BENCHMARKS GRAND VERDICT (1x - 100x FREE SEARCH) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
