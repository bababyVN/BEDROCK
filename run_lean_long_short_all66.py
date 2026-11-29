"""Lean Theorems 14a-c Long + Short Margin Audit Across ALL 66 Benchmarks (Real + 1/P + 2x Mirrors).

Compares side-by-side:
  1) BestSpot_0x         : U123 + 1H IntraOsc (0x Spot baseline)
  2) LeanSmart_Long_1.5x : Long-Only Lean Thm 13 Smart Half-Kelly (0 to +1.50x)
  3) Blind_LS (-0.5/+1.5): Shorts blindly -0.50x whenever te < -0.25 + Blind Turbo +1.50x
  4) LeanSmart_LS_0.5    : Lean Thm 13 Long (0..1.5x) + Lean Thm 14c Smart Half-Kelly Short (-0.5x..0)
  5) LeanSmart_LS_1.0    : Lean Thm 13 Long (0..1.5x) + Lean Thm 14c Smart Half-Kelly Short (-1.0x..0)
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
from run_lean_smart_margin_all66 import add_lean_half_kelly_cap
from run_massive_realworld_audit import fetch_yahoo_safe, full_stats
from run_math_bounds_and_5upgrades import prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_lean_short_kelly(feat: pd.DataFrame, df: pd.DataFrame, tdy: float, r_cash: float = 0.04, c_borrow: float = 0.105) -> pd.DataFrame:
    """Strictly causal shift(1) Lean Theorem 14c Short Half-Kelly ceiling:
       sk_raw = max(0, (r_cash - c_borrow - mu_arith_post) / (2 * sigma_eff^2))."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).fillna(0.0)
    pos = r.clip(lower=0.0)

    w_mu = int(min(tdy, 252))
    mu_geo = r.rolling(w_mu, min_periods=30).mean() * tdy
    sig_long = (r.rolling(w_mu, min_periods=30).std().clip(lower=0.01)) * math.sqrt(tdy)
    sig_20 = (r.rolling(20, min_periods=5).std().clip(lower=0.01)) * math.sqrt(tdy)
    usv_20 = (np.sqrt((pos ** 2).rolling(20, min_periods=5).mean()).clip(lower=0.008)) * math.sqrt(tdy)

    # Upside squeeze risk + full variance protect against short-squeeze explosions!
    sigma_eff2 = np.maximum(sig_long ** 2, np.maximum(sig_20 ** 2, usv_20 ** 2)).clip(lower=0.02)

    t_yrs = max(0.5, float(w_mu) / tdy)
    t_stat = (mu_geo / (sig_long / math.sqrt(t_yrs))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 3.5)
    # Note: arithmetic drift includes +0.5*sig^2 Ito term, which penalizes shorting high-vol assets!
    mu_arith_post = shrink * mu_geo + 0.5 * (sig_long ** 2)

    sk_raw = ((r_cash - c_borrow - mu_arith_post) / (2.0 * sigma_eff2)).fillna(0.0).clip(0.0, 2.0)

    ind = pd.DataFrame({"sk_raw": sk_raw.shift(1).fillna(0.0)})
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["sk_raw"] = mapped["sk_raw"].to_numpy(float)
    return feat


@njit(cache=True)
def _sim_long_short(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, z_1h, hk_raw, sk_raw,
    mode: int,  # 0=BestSpot_0x, 1=LeanSmart_Long_1.5x, 2=Blind_LS(-0.5/+1.5), 3=LeanSmart_LS_0.5, 4=LeanSmart_LS_1.0
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    hourly_margin_rate = 0.000012  # ~10.5%/yr on borrowed USD (long) OR borrowed asset notional (short)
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
            hrs = cur_hour - last_hour
            if qty >= 0.0:
                if usdt < 0.0:
                    usdt -= (-usdt) * ((1.0 + hourly_margin_rate) ** hrs - 1.0)
            else:
                # Short position pays borrow rate on shorted coin notional (-qty * c[i-1])
                ref_p = c[i - 1] if i > 0 else o[i]
                short_notional = (-qty) * ref_p
                usdt -= short_notional * ((1.0 + hourly_margin_rate) ** hrs - 1.0)
            last_hour = cur_hour

        # Cash earn on net unencumbered equity
        if qty >= 0.0:
            if usdt > 0.0:
                usdt += usdt * epc
        else:
            ref_p = c[i - 1] if i > 0 else o[i]
            eq_est = usdt + qty * ref_p
            if eq_est > 0.0:
                usdt += eq_est * epc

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
        min_cap = 0.0

        # Long Margin Expansion
        if mode == 2:
            # Blind Long/Short (-0.50x to +1.50x)
            if (not schmitt_bear) and te > 0.25 and tw > 0.75:
                d_ratio = dsv_a / max(0.05, dsv_bocpd[i])
                calm_g = min(1.0, max(0.0, (1.20 - d_ratio) / 0.35))
                trend_g = min(1.0, max(0.0, (te - 0.25) / 0.35))
                tw = tw + 0.50 * calm_g * trend_g * (0.40 + 0.60 * pl)
            elif schmitt_bear and te < bear_center - 0.10 and kal_sig[i] < -0.10:
                sh_u = min(1.0, (-te + bear_center - 0.10) / 0.35)
                tw = -0.50 * max(0.25, sh_u)
            max_cap = 1.50
            min_cap = -0.50

        elif mode in (1, 3, 4):
            # Lean Thm 13 Long Half-Kelly
            l_smart = min(1.50, max(1.0, hk_raw[i]))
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

            # Lean Thm 14b/c Smart Half-Kelly Short
            if mode in (3, 4):
                s_max = 0.50 if mode == 3 else 1.00
                s_smart = min(s_max, max(0.0, sk_raw[i]))
                if (
                    s_smart > 0.0
                    and schmitt_bear
                    and te < bear_center - 0.10
                    and kal_sig[i] < -0.15
                    and ann_vol_fast < 0.85
                    and jump_sh[i] < 0.30
                ):
                    sh_strength = min(1.0, (bear_center - 0.10 - te) / 0.35)
                    lam_s = 0.50 + 0.50 * pl
                    tw = -s_smart * sh_strength * lam_s
                    min_cap = -s_max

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
            if qty > 0.0 and usdt < 0.0:
                ml = (qty * p) / (-usdt)
                if ml <= maint_ml:
                    liquidated = True
                    usdt = max(0.0, eq)
                    qty = 0.0
                    break
            elif qty < 0.0:
                # Short liquidation check: collateral usdt / short liability (-qty * p) <= maint_ml
                liab = (-qty) * p
                if usdt <= maint_ml * liab:
                    liquidated = True
                    usdt = max(0.0, eq)
                    qty = 0.0
                    break

            wn = (qty * p) / eq
            if wn > tw + eb:
                # Need to sell/short down toward tw * eq
                tgt_notional = max(min_cap * eq, tw * eq)
                sell_notional = (qty * p) - tgt_notional
                if sell_notional >= 25.0:
                    qty -= sell_notional / p
                    usdt += sell_notional * (1.0 - fee)
            elif wn < tw - eb:
                # Need to buy/cover up toward tw * eq
                tgt_notional = min(max_cap * eq, tw * eq)
                buy_notional = tgt_notional - (qty * p)
                if max_cap <= 1.0001 and qty >= 0.0:
                    buy_notional = min(buy_notional, usdt)
                if buy_notional >= 25.0:
                    qty += (buy_notional * (1.0 - fee)) / p
                    usdt -= buy_notional
        eq_c[i] = max(0.0, usdt + qty * cc)
    return eq_c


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
            feat = add_lean_short_kelly(add_lean_half_kelly_cap(add_intraday_1h_osc(prepare_u5_features(df, tdy), df), df, tdy), df, tdy)
            ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
            o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
            l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
            yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            bh = ((cap * (1.0 - fee)) / float(o[0])) * c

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
                feat["hk_raw"].to_numpy(float), feat["sk_raw"].to_numpy(float),
            )
            e_sp = _sim_long_short(*args, 0, tdy, cy, fee, cap)
            e_lo = _sim_long_short(*args, 1, tdy, cy, fee, cap)
            e_bl = _sim_long_short(*args, 2, tdy, cy, fee, cap)
            e_s5 = _sim_long_short(*args, 3, tdy, cy, fee, cap)
            e_s1 = _sim_long_short(*args, 4, tdy, cy, fee, cap)

            records.append({
                "Variant": vtype, "Asset": lbl,
                "sb": full_stats(bh, cap, yrs),
                "sp": full_stats(e_sp, cap, yrs),
                "lo": full_stats(e_lo, cap, yrs),
                "bl": full_stats(e_bl, cap, yrs),
                "s5": full_stats(e_s5, cap, yrs),
                "s1": full_stats(e_s1, cap, yrs),
            })

    print("\n=== KEY ASSETS & MIRRORS: LONG+SHORT VS LONG-ONLY VS SPOT (Mult (MaxDD%)) ===")
    hl = {"BTC", "BTC_Inv", "BTC_St2x", "ETH", "ETH_Inv", "SOL", "SOL_Inv", "ADA", "ADA_Inv", "DOT", "DOT_Inv", "DOGE", "NVDA", "NVDA_Inv", "TSLA", "TSLA_Inv", "BABA", "COIN", "COIN_Inv"}
    hrows = []
    for r in records:
        if r["Asset"] in hl:
            hrows.append({
                "Asset": r["Asset"],
                "Spot_0x": f"{r['sp']['Mult']:.2f}x ({r['sp']['MaxDD%']:.0f}%)",
                "LeanLong_1.5x": f"{r['lo']['Mult']:.2f}x ({r['lo']['MaxDD%']:.0f}%)",
                "Blind_LS(-0.5/1.5)": f"{r['bl']['Mult']:.2f}x ({r['bl']['MaxDD%']:.0f}%)",
                "LeanLS(-0.5/1.5)": f"{r['s5']['Mult']:.2f}x ({r['s5']['MaxDD%']:.0f}%)",
                "LeanLS(-1.0/1.5)": f"{r['s1']['Mult']:.2f}x ({r['s1']['MaxDD%']:.0f}%)",
            })
    print(pd.DataFrame(hrows).to_string(index=False))

    agg_rows = []
    for gname, filt in [("1.Normal_Real", "Normal"), ("2.Inv_1/P", "Inv_1/P"), ("3.Stitch_2x", "Stitch_2x"), ("ALL_66", None)]:
        sub = records if filt is None else [r for r in records if r["Variant"] == filt]
        n = len(sub)
        for mk, mn in [
            ("sp", "Spot_0x"),
            ("lo", "LeanLong_1.5x"),
            ("bl", "Blind_LS(-0.5/1.5)"),
            ("s5", "LeanLS(-0.5/1.5)"),
            ("s1", "LeanLS(-1.0/1.5)"),
        ]:
            mults = np.array([max(1e-9, r[mk]["Mult"]) for r in sub])
            cagrs = np.array([r[mk]["CAGR%"] for r in sub])
            maxdds = np.array([r[mk]["MaxDD%"] for r in sub])
            losses = int(np.sum(mults < 1.0))
            ruins = int(np.sum(mults < 0.05))
            beat_lo = int(np.sum([r[mk]["Mult"] > r["lo"]["Mult"] for r in sub]))
            geo = float(np.exp(np.mean(np.log(mults))))
            agg_rows.append({
                "Group(N)": f"{gname}({n})", "Model": mn,
                "GeoMean": f"{geo:.2f}x", "Median": f"{np.median(mults):.2f}x",
                "CAGR%": f"{np.mean(cagrs):+.2f}%", "MaxDD%": f"{np.mean(maxdds):.1f}%",
                "Lose(<1x)": f"{losses}/{n}", "Ruin": f"{ruins}/{n}", ">Long1.5x": f"{beat_lo}/{n}",
            })
    print(f"\n=== ALL 66 BENCHMARKS VERDICT: LONG+SHORT VS LONG-ONLY VS SPOT [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
