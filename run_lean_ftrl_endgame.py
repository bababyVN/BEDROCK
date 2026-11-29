"""Lean-Derived Pure Mathematics Architecture Across ALL 27 Benchmarks:
  1) Idea12_PureMath : Replaces hardcoded 0.18 / 0.0015 / p_lam(0.50,0.35,0.15) using:
       - Lean Theorem 8: Leland Cube-Root Band & Exact Fee-Breakeven Gate (sigma^2 > 8 * drag)
       - Lean Idea 2   : Pathwise Quadratic Variation Energy Coherence E_q = (sum r)^2 / (q * sum r^2)
       applied cleanly onto U1_SmoothSch (Lipschitz-2 Hermite + Schmitt Hysteresis)
  2) Meta_FTRL_Slow / Meta_FTRL_Fast : Lean Theorems 9 & 10 (Distribution-Free Minimax Portfolio):
       Fixed-Share Exponentiated Gradient over K=4 causal experts:
         E1 = Buy & Hold (w=1.00)
         E2 = U1_SmoothSch (Lipschitz-2 + Schmitt)
         E3 = U123_Clean (Jump-HJB + BOCPD)
         E4 = Leland-Gated 50/50 Shannon
       Executed inside ONE unified Spot wallet (zero lookahead, internal netting of conflicting trades!).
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
from run_grand_unified_cvt import _sim_grand_unified
from run_high_dd_alpha import summarize
from run_math_bounds_and_5upgrades import prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_pathwise_coherence(feat: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal shift(1) Pathwise Cross-Cov Coherence E_q = (sum r)^2 / (q * sum r^2) for Idea 2."""
    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    r = np.log(d / d.shift(1)).fillna(0.0)
    r2 = r ** 2

    def coh(q: int) -> pd.Series:
        num = (r.rolling(q, min_periods=max(3, q // 2)).sum()) ** 2
        den = (q * r2.rolling(q, min_periods=max(3, q // 2)).sum()).clip(lower=1e-9)
        return (num / den).fillna(1.0 / q).clip(0.0, 1.0)

    e5 = coh(5)
    e20 = coh(20)
    # Random walk expectation of (sum r)^2 / (q * sum r^2) is ~ 1/q (0.20 at q=5, 0.05 at q=20, mean ~0.125)
    e_blend = (0.45 * e5 + 0.55 * e20).shift(1).fillna(0.125)
    ind = pd.DataFrame({"path_coh": e_blend})
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["path_coh"] = mapped["path_coh"].to_numpy(float)
    return feat


@njit(cache=True)
def _compute_expert_targets_and_nav(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, path_coh,
    tdy: float, cy: float, fee: float, cap: float,
):
    """Run all 4 causal experts + Idea12_PureMath cleanly and return their NAVs & target weights."""
    n = o.shape[0]
    sqrt_td = math.sqrt(tdy)
    epc = 0.04 / cy

    # Output arrays: eq_idea12, eq_e1(Hold), eq_e2(U1), eq_e3(U123), eq_e4(Leland50), tw_mat(4, n), eb_vec(n)
    eq12 = np.empty(n, np.float64)
    eq_exp = np.empty((4, n), np.float64)
    tw_exp = np.empty((4, n), np.float64)
    eb_shared = np.empty(n, np.float64)

    usdt = np.full(5, cap, np.float64)  # 0..3 = experts E1..E4, 4 = Idea12_PureMath
    qty = np.zeros(5, np.float64)

    last_day = ts_ms[0] // 86400000
    sch_e2 = False; str_e2 = 0
    sch_e3 = False; str_e3 = 0

    for i in range(n):
        for k in range(5):
            if usdt[k] > 0.0:
                usdt[k] += usdt[k] * epc

        cur_day = ts_ms[i] // 86400000
        new_day = cur_day > last_day

        don_sig = 2.0 * (don[i] - 0.5)
        t_evo = 0.70 * tsm[i] + 0.30 * don_sig
        pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))

        # Common er/pl vs Pathwise Coherence
        ev = 0.5 * (er2[i] + er3[i])
        er_lo = max(0.10, erb[i] - 0.14)
        pl_std = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
        )
        pl_path = min(1.0, max(0.0, (path_coh[i] - 0.125) / 0.45))

        # --- E1: Pure Hold (w = 1.0) ---
        tw1 = 1.0
        eb1 = 0.002

        # --- E2: U1_SmoothSch (Hermite Lipschitz-2 + Schmitt) ---
        te2 = 0.60 * tsc[i] + 0.25 * t_evo + 0.15 * vsig[i]
        bc2 = -0.16 - 0.22 * calm_asset
        if new_day:
            if te2 < bc2 - 0.05:
                str_e2 += 1
            else:
                str_e2 = 0
            if not sch_e2 and str_e2 >= 3:
                sch_e2 = True
            elif sch_e2 and te2 > bc2 + 0.12:
                sch_e2 = False
        bf2 = 1.0 / (1.0 + math.exp(-12.0 * (te2 - (bc2 + 0.08)))) if sch_e2 else 1.0 / (1.0 + math.exp(-8.0 * (te2 - (bc2 - 0.10))))
        u2_r = min(1.0, max(0.0, (te2 - (bc2 - 0.05)) / (0.50 - bc2)))
        wt2 = ((1.0 - pers) * (u2_r * u2_r * (3.0 - 2.0 * u2_r)) + pers * (2.0 * u2_r - u2_r * u2_r)) * bf2

        ann_v2 = v20[i] * sqrt_td
        vpe2 = min(1.0, max(0.0, (ann_v2 - 0.18) / 0.25))
        wchop2 = (vpe2 * 0.50 + (1.0 - vpe2) * wt2) * bf2
        tw2 = pl_std * wt2 + (1.0 - pl_std) * wchop2
        if ann_v2 > 0.85 and sr[i] > 1.55 and te2 > 0.15:
            hv = min(1.0, (ann_v2 - 0.85) / 0.65); sr_c = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * sr_c)
            tw2 = (1.0 - mp) * tw2 + mp * 0.50
        dsv_a = dsv[i] * sqrt_td
        dt2 = (1.35 + 0.25 * calm_asset) * dsv_b[i]
        sc2 = max(0.25, dt2 / dsv_a) if dsv_a > dt2 else 1.0
        sd2 = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * calm_asset)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw2 = min(1.0, max(0.0, tw2 * sc2 * sd2))
        eb2 = min(0.008, max(0.0015, 0.10 * v20[i])) + pl_std * (0.020 - min(0.008, max(0.0015, 0.10 * v20[i])))

        # --- Idea12_PureMath: same U1 core + Lean Theorem 8 Leland-Shannon + Idea 2 Pathwise pl_path ---
        # Cube-root Leland optimal deadband & exact fee breakeven pumping strength!
        eb_lel = min(0.015, max(4.1 * fee, (1.5 * fee * (v20[i] * v20[i])) ** (1.0 / 3.0)))
        net_pump_yr = 0.125 * (ann_v2 * ann_v2) * (1.0 - (4.0 * fee) / eb_lel)
        # Smoothly activate Shannon pumping proportional to exact positive net excess drift over 0.6%..2.5%/yr
        vpe_lel = min(1.0, max(0.0, (net_pump_yr - 0.003) / 0.012))
        wchop_12 = (vpe_lel * 0.50 + (1.0 - vpe_lel) * wt2) * bf2
        tw12 = pl_path * wt2 + (1.0 - pl_path) * wchop_12
        if ann_v2 > 0.85 and sr[i] > 1.55 and te2 > 0.15:
            hv = min(1.0, (ann_v2 - 0.85) / 0.65); sr_c = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * sr_c)
            tw12 = (1.0 - mp) * tw12 + mp * 0.50
        tw12 = min(1.0, max(0.0, tw12 * sc2 * sd2))
        eb12 = eb_lel + pl_path * (0.020 - eb_lel)

        # --- E3: U123_Clean (SmoothSch + JumpHJB + BOCPD) ---
        te3_s = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vsig[i]
        j_w = min(0.35, 0.12 + 0.30 * max(jump_sh[i], min(1.0, gap_sh[i] / 0.35)))
        te3 = 0.55 * ((1.0 - j_w) * te3_s + j_w * kal_sig[i]) + 0.45 * ir_trend[i]
        gap_b3 = min(1.0, gap_sh[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        ec3 = max(calm_asset, 0.70 * gap_b3)
        bc3 = -0.16 - 0.22 * ec3
        if new_day:
            if te3 < bc3 - 0.05:
                str_e3 += 1
            else:
                str_e3 = 0
            if not sch_e3 and str_e3 >= 3:
                sch_e3 = True
            elif sch_e3 and te3 > bc3 + 0.12:
                sch_e3 = False
        bf3 = 1.0 / (1.0 + math.exp(-12.0 * (te3 - (bc3 + 0.08)))) if sch_e3 else 1.0 / (1.0 + math.exp(-8.0 * (te3 - (bc3 - 0.10))))
        u3_r = min(1.0, max(0.0, (te3 - (bc3 - 0.05)) / (0.50 - bc3)))
        wt3 = ((1.0 - pers) * (u3_r * u3_r * (3.0 - 2.0 * u3_r)) + pers * (2.0 * u3_r - u3_r * u3_r)) * bf3
        ann_v3 = bpv_vol_d[i] * sqrt_td
        vpe3 = min(1.0, max(0.0, (ann_v3 - 0.18) / 0.25))
        tw3 = pl_std * wt3 + (1.0 - pl_std) * ((vpe3 * 0.50 + (1.0 - vpe3) * wt3) * bf3)
        if ann_v3 > 0.85 and sr[i] > 1.55 and te3 > 0.15:
            hv = min(1.0, (ann_v3 - 0.85) / 0.65); sr_c = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * sr_c)
            tw3 = (1.0 - mp) * tw3 + mp * 0.50
        dt3 = (1.35 + 0.25 * ec3) * dsv_bocpd[i]
        sc3 = max(0.25, dt3 / dsv_a) if dsv_a > dt3 else 1.0
        sd3 = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * ec3)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw3 = min(1.0, max(0.0, tw3 * sc3 * sd3))
        eb3 = min(0.008, max(0.0015, 0.10 * bpv_vol_d[i])) + pl_std * (0.020 - min(0.008, max(0.0015, 0.10 * bpv_vol_d[i])))

        # --- E4: Leland-Gated Defensive 50/50 Shannon ---
        tw4 = (0.50 * vpe_lel) * bf2 * sc2
        eb4 = eb_lel

        if new_day:
            last_day = cur_day

        tw_exp[0, i] = tw1
        tw_exp[1, i] = tw2
        tw_exp[2, i] = tw3
        tw_exp[3, i] = tw4
        eb_shared[i] = eb2

        tws = np.empty(5, np.float64)
        ebs = np.empty(5, np.float64)
        tws[0] = tw1; ebs[0] = eb1
        tws[1] = tw2; ebs[1] = eb2
        tws[2] = tw3; ebs[2] = eb3
        tws[3] = tw4; ebs[3] = eb4
        tws[4] = tw12; ebs[4] = eb12

        oo, hh, ll, cc = o[i], h[i], l[i], c[i]
        pts = np.empty(4, np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc

        for k in range(5):
            twk = tws[k]; ebk = ebs[k]
            for s in range(4):
                p = pts[s]
                eq = usdt[k] + qty[k] * p
                if eq <= 0.0:
                    break
                wn = (qty[k] * p) / eq
                if wn > twk + ebk:
                    ex = min(qty[k] * p, qty[k] * p - twk * eq)
                    if ex >= 25.0:
                        qty[k] -= ex / p
                        usdt[k] += ex * (1.0 - fee)
                elif wn < twk - ebk:
                    nd = min(usdt[k], twk * eq - qty[k] * p)
                    if nd >= 25.0:
                        qty[k] += (nd * (1.0 - fee)) / p
                        usdt[k] -= nd
            eq_now = usdt[k] + qty[k] * cc
            if k < 4:
                eq_exp[k, i] = eq_now
            else:
                eq12[i] = eq_now

    return eq12, eq_exp, tw_exp, eb_shared


@njit(cache=True)
def _sim_ftrl_meta(
    ts_ms, o, h, l, c,
    eq_exp, tw_exp, eb_shared,
    eta: float, gamma_mix: float,
    cy: float, fee: float, cap: float,
):
    """Single Spot wallet driven by Lean Theorems 9 & 10: Fixed-Share Exponentiated Gradient."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy

    p = np.full(4, 0.25, np.float64)  # Fixed-Share simplex weights summing strictly to 1.0
    prev_day_eq = np.full(4, cap, np.float64)
    ew_disp = 0.0004  # trailing squared return scale for scale-invariant AdaGrad eta!
    last_day = ts_ms[0] // 86400000

    for i in range(n):
        if usdt > 0.0:
            usdt += usdt * epc

        cur_day = ts_ms[i] // 86400000
        if cur_day > last_day and i > 0:
            # Update Fixed-Share weights STRICTLY from yesterday's closed bar eq_exp[:, i-1]!
            r = np.empty(4, np.float64)
            r_mean = 0.0
            for k in range(4):
                e_cur = max(1.0, eq_exp[k, i - 1])
                e_pre = max(1.0, prev_day_eq[k])
                r[k] = math.log(e_cur / e_pre)
                r_mean += 0.25 * r[k]
                prev_day_eq[k] = e_cur

            disp = 0.0
            for k in range(4):
                d = r[k] - r_mean
                disp += 0.25 * d * d
            ew_disp = 0.95 * ew_disp + 0.05 * disp
            scale = max(0.002, math.sqrt(ew_disp))

            # Exponentiated Gradient step + numerical shift-invariance
            max_lp = -1e18
            lp = np.empty(4, np.float64)
            for k in range(4):
                lp[k] = math.log(max(1e-12, p[k])) + eta * ((r[k] - r_mean) / scale)
                if lp[k] > max_lp:
                    max_lp = lp[k]
            s_w = 0.0
            w_raw = np.empty(4, np.float64)
            for k in range(4):
                w_raw[k] = math.exp(lp[k] - max_lp)
                s_w += w_raw[k]

            # Lean Theorem 9: Fixed-Share uniform floor guarantees p_k >= gamma_mix / 4 > 0 and sum = 1!
            for k in range(4):
                p[k] = (1.0 - gamma_mix) * (w_raw[k] / s_w) + 0.25 * gamma_mix
            last_day = cur_day

        # Lean Theorem 9b: convex meta allocation in [0, 1]
        tw = (
            p[0] * tw_exp[0, i]
            + p[1] * tw_exp[1, i]
            + p[2] * tw_exp[2, i]
            + p[3] * tw_exp[3, i]
        )
        eb = eb_shared[i]

        oo, hh, ll, cc = o[i], h[i], l[i], c[i]
        pts = np.empty(4, np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc
        for s in range(4):
            pr = pts[s]
            eq = usdt + qty * pr
            if eq <= 0.0:
                break
            wn = (qty * pr) / eq
            if wn > tw + eb:
                ex = min(qty * pr, qty * pr - tw * eq)
                if ex >= 25.0:
                    qty -= ex / pr
                    usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                nd = min(usdt, tw * eq - qty * pr)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / pr
                    usdt -= nd
        eq_c[i] = usdt + qty * cc
    return eq_c, p


def main() -> None:
    t0 = time.time()
    bench: list[tuple[str, pd.DataFrame, float, float]] = []

    for sym, lbl in [
        ("btcusdt", "BTC (9.28y)"),
        ("ethusdt", "ETH (9.28y)"),
        ("solusdt", "SOL (6.30y)"),
        ("dotusdt", "DOT (6.28y)"),
        ("dogeusdt", "DOGE (7.40y)"),
        ("pepeusdt", "PEPE (3.57y)"),
        ("paxgusdt", "PAXG (6.24y)"),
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
        feat = add_pathwise_coherence(prepare_u5_features(df, tdy), df)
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

        eq12, eq_exp, tw_exp, eb_shared = _compute_expert_targets_and_nav(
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
            feat["ir_trend"].to_numpy(float), feat["kelly_tilt"].to_numpy(float),
            feat["path_coh"].to_numpy(float),
            tdy, cy, fee, cap,
        )

        eq_ftrl_th10, p_th10 = _sim_ftrl_meta(ts_ms, o, h, l, c, eq_exp, tw_exp, eb_shared, 0.04, 1.0 / 365.0, cy, fee, cap)
        eq_ftrl_med, p_med = _sim_ftrl_meta(ts_ms, o, h, l, c, eq_exp, tw_exp, eb_shared, 0.10, 1.0 / 240.0, cy, fee, cap)

        sb = summarize(bh, cap, yrs)
        s0 = summarize(e0, cap, yrs)
        su1 = summarize(eq_exp[1], cap, yrs)
        su123 = summarize(eq_exp[2], cap, yrs)
        s12 = summarize(eq12, cap, yrs)
        sfs = summarize(eq_ftrl_th10, cap, yrs)
        sff = summarize(eq_ftrl_med, cap, yrs)

        rows.append({
            "Asset": lbl,
            "Hold": f"{sb['Mult']}x",
            "v2_Base": f"{s0['Mult']}x ({s0['MaxDD%']:.0f}%)",
            "U1_Smooth": f"{su1['Mult']}x ({su1['MaxDD%']:.0f}%)",
            "U123_Clean": f"{su123['Mult']}x ({su123['MaxDD%']:.0f}%)",
            "Idea12_Pure": f"{s12['Mult']}x ({s12['MaxDD%']:.0f}%)",
            "FTRL_Th10(0.04)": f"{sfs['Mult']}x ({sfs['MaxDD%']:.0f}%)",
            "FTRL_Med(0.10)": f"{sff['Mult']}x ({sff['MaxDD%']:.0f}%)",
            "EndW(H/U1/U123/L50)": f"{p_th10[0]:.2f}/{p_th10[1]:.2f}/{p_th10[2]:.2f}/{p_th10[3]:.2f}",
        })

    df_out = pd.DataFrame(rows)
    print(f"\n=== LEAN ENDGAME BENCHMARK (TRUE THEOREM-10 MINIMAX STEP SIZE) [{time.time()-t0:.2f}s] ===")
    print(df_out.to_string(index=False))

    for col in ["U1_Smooth", "U123_Clean", "Idea12_Pure", "FTRL_Th10(0.04)", "FTRL_Med(0.10)"]:
        wins_v2 = 0
        wins_hold = 0
        min_inv_mult = 999.0
        for _, r in df_out.iterrows():
            m = float(r[col].split("x")[0])
            mv2 = float(r["v2_Base"].split("x")[0])
            mh = float(r["Hold"].split("x")[0])
            if m > mv2:
                wins_v2 += 1
            if m >= mh * 0.999:
                wins_hold += 1
            if "_Inv" in r["Asset"]:
                min_inv_mult = min(min_inv_mult, m)
        print(f"  -> {col:12s} | beats v2_Base: {wins_v2:2d}/{len(df_out)} ({wins_v2/len(df_out)*100:4.1f}%) | >=Hold: {wins_hold:2d}/{len(df_out)} | Worst_Inv={min_inv_mult:.2f}x")


if __name__ == "__main__":
    main()
