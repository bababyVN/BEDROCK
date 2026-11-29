"""Beyond the $40M Spot Ceiling: Lean-Derived Oscillation & Kelly Breakthroughs.

Tests 3 genuinely orthogonal ways to break past the 1D Spot saturation ceiling (~$40M BTC / 40% DD):
  A) Intraday 1H/24H Mean-Reversion Oscillation Overlay (0x Spot, 100% causal shift(1) 1H Z-score):
     - A1_IntraOsc_0x : Modulates +/-0.20 around U123_Clean daily weight to harvest intraday electricity
     - A2_OscReserve_0x: Keeps active w*(1-w) Shannon reserve inside strong bulls + harvests spikes
  B) Lean Theorem 12 Laminar Turbo Kelly (1.35x & 1.50x max ONLY when f* > 1: high trend + calm vol):
     - B1_LaminarTurbo_1.35x (strict 10.5%/yr borrow interest + 1.10 maint_ml liquidation check)
     - B2_LaminarTurbo_1.50x
     - AB_Turbo1.5_Plus_IntraOsc (combines both!)
  C) IdleCash -> PAXG Gold Rotation (0x Spot BTC + idle bear cash deployed into causal PAXG U1_Smooth)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_all_mirrors_unified import stitch_mirror
from run_massive_realworld_audit import full_stats
from run_math_bounds_and_5upgrades import _sim_math_upgrade, prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_intraday_1h_osc(feat: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 1H Z-score (uses ONLY prior completed 1H candle .shift(1))."""
    h1 = df.set_index("timestamp")["close"].resample("1h").last().dropna()
    r1 = np.log(h1 / h1.shift(1)).fillna(0.0)
    ema24 = h1.ewm(span=24, adjust=False).mean()
    vol24 = (r1.rolling(24, min_periods=6).std().fillna(0.005) * math.sqrt(24.0)).clip(lower=0.010)
    z_1h = ((h1 / ema24 - 1.0) / vol24).shift(1).fillna(0.0).clip(-3.5, 3.5)

    ts_5m = pd.to_datetime(feat["timestamp"])
    # Map each 5m candle cleanly to its completed hour bucket via floor('1h')
    mapped = z_1h.reindex(ts_5m.dt.floor("1h")).ffill().bfill().fillna(0.0)
    feat["z_1h"] = mapped.to_numpy(float)
    return feat


@njit(cache=True)
def _sim_breakthrough(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, z_1h,
    mode: int,
    # 0 = U123_Clean (0x Spot baseline)
    # 1 = A1_IntraOsc_0x (0x Spot + 1H intraday mean-reversion harvesting)
    # 2 = A2_OscReserve_0x (0x Spot + reserve w in bull + intraday harvesting)
    # 3 = B1_LaminarTurbo_1.35x (Lean Thm 12: up to 1.35x ONLY in calm laminar bull)
    # 4 = B2_LaminarTurbo_1.50x (Lean Thm 12: up to 1.50x ONLY in calm laminar bull)
    # 5 = AB_Turbo1.5_IntraOsc (1.50x Laminar Turbo + 1H Intraday Oscillation)
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = 0.04 / cy
    hourly_margin_rate = 0.000012  # ~10.5%/yr borrow rate when usdt < 0
    maint_ml = 1.10
    sqrt_td = math.sqrt(tdy)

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

        # --- Breakthrough B: Lean Thm 12 Laminar Turbo Kelly (> 1.0x ONLY when calm + strong laminar trend) ---
        max_cap = 1.0
        if mode in (3, 4, 5):
            l_max = 1.35 if mode == 3 else 1.50
            if (not schmitt_bear) and te > 0.25 and tw > 0.75:
                d_ratio = dsv_a / max(0.05, dsv_bocpd[i])
                calm_gate = min(1.0, max(0.0, (1.20 - d_ratio) / 0.35))
                trend_gate = min(1.0, max(0.0, (te - 0.25) / 0.35))
                lam_gate = 0.40 + 0.60 * pl
                turbo_boost = (l_max - 1.0) * calm_gate * trend_gate * lam_gate
                tw = tw + turbo_boost
            max_cap = l_max

        # --- Breakthrough A: 1H Intraday Mean-Reversion Oscillation Overlay ---
        if mode in (1, 2, 5):
            z1 = z_1h[i]
            if mode == 2 and tw > 0.85:
                # Keep explicit 0.88 bull anchor so w*(1-w) > 0 captures spikes even at max trend
                tw = 0.88 + 0.12 * ((tw - 0.85) / 0.65)
            if tw > 0.25:
                if z1 > 1.10:
                    trim = 0.20 * min(1.0, (z1 - 1.10) / 1.40)
                    tw = max(0.15, tw - trim)
                    eb = min(eb, 0.006)
                elif z1 < -1.10:
                    add = 0.18 * min(1.0, (-z1 - 1.10) / 1.40)
                    tw = min(max_cap, tw + add)
                    eb = min(eb, 0.006)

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
                # Allow borrowing up to max_cap when mode in (3,4,5)
                max_buy_eq = max_cap * eq - qty * p
                nd = min(tw * eq - qty * p, max_buy_eq)
                if max_cap <= 1.0001:
                    nd = min(nd, usdt)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p
                    usdt -= nd
        eq_c[i] = max(0.0, usdt + qty * cc)
    return eq_c


def run_btc_gold_idle_cash_rotation(btc_df: pd.DataFrame, paxg_df: pd.DataFrame, cap: float = 1_000_000.0, fee: float = 0.0002):
    """Breakthrough C: 0x Spot BTC + deploy idle USD into PAXG Gold U1_Smooth signal (synchronized daily)."""
    # Align 1D open/close and causal U1 weights over overlapping 6.24y PAXG horizon
    fb = prepare_u5_features(btc_df, 365.0)
    fg = prepare_u5_features(paxg_df, 365.0)
    b_d = fb.set_index("timestamp").resample("1D").last().dropna()
    g_d = fg.set_index("timestamp").resample("1D").last().dropna()
    idx = b_d.index.intersection(g_d.index)
    b_d = b_d.loc[idx]
    g_d = g_d.loc[idx]
    yrs = (idx[-1] - idx[0]).total_seconds() / (365.25 * 86400.0)

    # Get daily weight paths cleanly via simple daily U1 compute
    def get_u1_daily_weights(d: pd.DataFrame) -> np.ndarray:
        n_d = len(d)
        w = np.empty(n_d, np.float64)
        tsc = d["trend_score"].to_numpy(float); tsm = d["tsmom"].to_numpy(float)
        don = d["don_pos"].to_numpy(float); vsig = d["vol_sig"].to_numpy(float)
        vrs = d["vr_slow"].to_numpy(float); avs = d["ann_vol_slow"].to_numpy(float)
        er2 = d["er20"].to_numpy(float); er3 = d["er30"].to_numpy(float); erb = d["er_base"].to_numpy(float)
        ci2 = d["ci20"].to_numpy(float); vr = d["vr5"].to_numpy(float)
        v20 = d["vol20_d"].to_numpy(float); sr = d["spike_ratio"].to_numpy(float)
        dsv = d["down_semi"].to_numpy(float); dsv_b = d["dsv_base_ann"].to_numpy(float)
        asym = d["asym_ratio"].to_numpy(float)
        sch = False; bstr = 0
        sq = math.sqrt(365.0)
        for i in range(n_d):
            te = 0.60 * tsc[i] + 0.25 * (0.70 * tsm[i] + 0.30 * 2.0 * (don[i] - 0.5)) + 0.15 * vsig[i]
            pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
            calm = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))
            bc = -0.16 - 0.22 * calm
            if te < bc - 0.05: bstr += 1
            else: bstr = 0
            if not sch and bstr >= 3: sch = True
            elif sch and te > bc + 0.12: sch = False
            bf = 1.0 / (1.0 + math.exp(-12.0 * (te - (bc + 0.08)))) if sch else 1.0 / (1.0 + math.exp(-8.0 * (te - (bc - 0.10))))
            u = min(1.0, max(0.0, (te - (bc - 0.05)) / (0.50 - bc)))
            wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf
            ev = 0.5 * (er2[i] + er3[i]); er_lo = max(0.10, erb[i] - 0.14)
            pl = 0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28)) + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0)) + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
            avf = v20[i] * sq
            vpe = min(1.0, max(0.0, (avf - 0.18) / 0.25))
            tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)
            dsv_a = dsv[i] * sq; dt = (1.35 + 0.25 * calm) * dsv_b[i]
            sc = max(0.25, dt / dsv_a) if dsv_a > dt else 1.0
            sd = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * calm)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
            w[i] = min(1.0, max(0.0, tw * sc * sd))
        return w

    wb = get_u1_daily_weights(b_d)
    wg = get_u1_daily_weights(g_d)
    rb = b_d["close"].pct_change().fillna(0.0).to_numpy(float)
    rg = g_d["close"].pct_change().fillna(0.0).to_numpy(float)
    rf_d = 0.04 / 365.0

    # Compare 1) BTC Only vs 2) BTC + Idle Cash in Gold (0.85 * idle * wg[i])
    eq_btc = np.empty(len(idx)); eq_rot = np.empty(len(idx))
    v_b = cap; v_r = cap
    prev_wb = 0.0; prev_wg = 0.0
    for i in range(len(idx)):
        # Fee on daily change
        dw_b = abs(wb[i] - prev_wb)
        v_b = v_b * (1.0 - fee * dw_b) * (wb[i] * (1.0 + rb[i]) + (1.0 - wb[i]) * (1.0 + rf_d))

        w_g_eff = (1.0 - wb[i]) * wg[i]
        w_cash = max(0.0, 1.0 - wb[i] - w_g_eff)
        dw_r = abs(wb[i] - prev_wb) + abs(w_g_eff - prev_wg)
        v_r = v_r * (1.0 - fee * dw_r) * (wb[i] * (1.0 + rb[i]) + w_g_eff * (1.0 + rg[i]) + w_cash * (1.0 + rf_d))

        prev_wb = wb[i]; prev_wg = w_g_eff
        eq_btc[i] = v_b; eq_rot[i] = v_r

    print(f"\n=== BREAKTHROUGH C: IDLE-CASH GOLD ROTATION (0x SPOT, Common {yrs:.2f}y) ===")
    for nm, cv in [("BTC U1_Smooth (4% Cash Earn)", eq_btc), ("BTC + IdleCash->PAXG_U1 Rotation", eq_rot)]:
        s = full_stats(cv, cap, yrs)
        print(f"  {nm:36s} | ${s['FinalM']:6.2f}M ({s['Mult']:5.2f}x) | CAGR={s['CAGR%']:5.2f}% | AvgDD={s['AvgDD%']:5.2f}% | MaxDD={s['MaxDD%']:5.2f}% | Calmar={s['Calmar']:6.2f}")


def eval_dataset(lbl: str, df: pd.DataFrame, sub_2020_btc: bool = False) -> list[dict]:
    feat = add_intraday_1h_osc(prepare_u5_features(df, 365.0), df)
    runs = [(lbl, feat)]
    if sub_2020_btc:
        runs.append(("BTC_2020-2026", feat[feat["timestamp"] >= "2020-01-01"].reset_index(drop=True)))

    out = []
    cap = 1_000_000.0; fee = 0.0002; tdy = 365.0; cy = 365.0 * 288.0
    for r_lbl, f in runs:
        ts_ms = np.ascontiguousarray(f["timestamp"].astype("int64").to_numpy() // 1_000_000)
        o = f["open"].to_numpy(float); h = f["high"].to_numpy(float); l = f["low"].to_numpy(float); c = f["close"].to_numpy(float)
        yrs = (f["timestamp"].iloc[-1] - f["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
        args = (
            ts_ms, o, h, l, c,
            f["trend_score"].to_numpy(float), f["tsmom"].to_numpy(float), f["vol20_d"].to_numpy(float),
            f["ann_vol_slow"].to_numpy(float), f["spike_ratio"].to_numpy(float), f["vol_sig"].to_numpy(float),
            f["down_semi"].to_numpy(float), f["dsv_base_ann"].to_numpy(float),
            f["er20"].to_numpy(float), f["er30"].to_numpy(float), f["er_base"].to_numpy(float),
            f["ci20"].to_numpy(float), f["vr5"].to_numpy(float), f["vr_slow"].to_numpy(float),
            f["asym_ratio"].to_numpy(float), f["don_pos"].to_numpy(float),
            f["gap_share"].to_numpy(float), f["tail_ratio"].to_numpy(float),
            f["z200_d"].to_numpy(float), f["kal_sig"].to_numpy(float), f["sr_long"].to_numpy(float),
            f["tsc_bpv"].to_numpy(float), f["jump_share"].to_numpy(float),
            f["bpv_vol_d"].to_numpy(float), f["dsv_bocpd"].to_numpy(float),
            f["ir_trend"].to_numpy(float), f["kelly_tilt"].to_numpy(float), f["z_1h"].to_numpy(float),
        )
        bh = ((cap * (1.0 - fee)) / float(o[0])) * c
        sb = full_stats(bh, cap, yrs)
        res = {}
        for m, nm in [(0, "U123_0x"), (1, "A1_IntraOsc_0x"), (2, "A2_OscRes_0x"), (3, "B1_Turbo1.35x"), (4, "B2_Turbo1.50x"), (5, "AB_Turbo1.5+Osc")]:
            eq = _sim_breakthrough(*args, m, tdy, cy, fee, cap)
            s = full_stats(eq, cap, yrs)
            res[nm] = f"{s['Mult']:.2f}x ({s['MaxDD%']:.0f}%)"
        out.append({"Asset": r_lbl, "Hold": f"{sb['Mult']:.2f}x ({sb['MaxDD%']:.0f}%)", **res})
    return out


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    sol = pd.read_parquet(DATA_DIR / "solusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    dot = pd.read_parquet(DATA_DIR / "dotusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    doge = pd.read_parquet(DATA_DIR / "dogeusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    paxg = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    rows = []
    rows.extend(eval_dataset("BTC_2017-2026", btc, sub_2020_btc=True))
    rows.extend(eval_dataset("BTC_Inv(1/P)", invert_ohlcv(btc)))
    rows.extend(eval_dataset("BTC_Stitch2x", stitch_mirror(btc)))
    rows.extend(eval_dataset("ETH (9.28y)", eth))
    rows.extend(eval_dataset("ETH_Inv(1/P)", invert_ohlcv(eth)))
    rows.extend(eval_dataset("SOL (6.30y)", sol))
    rows.extend(eval_dataset("DOT (6.28y)", dot))
    rows.extend(eval_dataset("DOGE (7.40y)", doge))
    rows.extend(eval_dataset("PAXG (6.24y)", paxg))

    print(f"\n=== BREAKTHROUGHS BEYOND $40M CEILING: INTRADAY OSCILLATION (0x) + LAMINAR TURBO KELLY (1.35x-1.50x) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(rows).to_string(index=False))

    run_btc_gold_idle_cash_rotation(btc, paxg)


if __name__ == "__main__":
    main()
