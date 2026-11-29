"""Real-Estate Mortgage Pyramid Translated to Crypto:
Staking/Rental Yield (LSTs like stETH 3.5%, JitoSOL 6.5%, DOT 10.5%, ADA 3.0%)
+ House-Cushion Pyramiding (ONLY mortgage realized/trailing profit buffer, never cold entries!).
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
from run_massive_realworld_audit import full_stats
from run_math_bounds_and_5upgrades import prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_carry_pyramid(
    ts_ms, o, h, l, c,
    tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don,
    gap_sh, tail_r, z200_d, kal_sig, sr_long,
    tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, z_1h, hk_raw,
    stake_apy: float, borrow_apy: float,
    mode: int,  # 0=Spot_NoStake, 1=Spot+StakingYield, 2=LeanSmart1.5+Staking, 3=HouseCushionPyramid(up to 1.8x funded by profit buffer!)
    tdy: float, cy: float, fee: float, cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc_cash = 0.04 / cy
    epc_stake = stake_apy / cy
    maint_ml = 1.10
    sqrt_td = math.sqrt(tdy)

    last_day = ts_ms[0] // 86400000
    last_hour = ts_ms[0] // 3600000
    schmitt_bear = False
    bear_streak = 0
    liquidated = False

    # House-Equity Highwater / Trailing 90d Basis for Cushion Pyramiding
    ew_basis_eq = cap

    for i in range(n):
        if liquidated:
            eq_c[i] = max(0.0, usdt)
            continue

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0:
                hrs = cur_hour - last_hour
                hr_rate = borrow_apy / (365.0 * 24.0)
                usdt -= (-usdt) * ((1.0 + hr_rate) ** hrs - 1.0)
            last_hour = cur_hour

        if usdt > 0.0:
            usdt += usdt * epc_cash
        # Crypto LST "House Rent": asset qty earns staking yield!
        if mode >= 1 and qty > 0.0 and epc_stake > 0.0:
            qty += qty * epc_stake

        don_sig = 2.0 * (don[i] - 0.5)
        t_evo = 0.70 * tsm[i] + 0.30 * don_sig
        te = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vsig[i]
        j_w = min(0.35, 0.12 + 0.30 * max(jump_sh[i], min(1.0, gap_sh[i] / 0.35)))
        te = 0.55 * ((1.0 - j_w) * te + j_w * kal_sig[i]) + 0.45 * ir_trend[i]

        pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - avs[i]) / 0.20))
        bear_center = -0.16 - 0.22 * calm_asset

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
            # Slow ~60d trailing equity basis (house value memory)
            eq_prev = max(1.0, usdt + qty * o[i])
            ew_basis_eq = 0.983 * ew_basis_eq + 0.017 * eq_prev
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
        tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)

        if ann_vol_fast > 0.85 and sr[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (sr[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = dsv[i] * sqrt_td
        dyn_t = (1.35 + 0.25 * calm_asset) * dsv_bocpd[i]
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (1.0 + (0.75 * (1.0 - 0.5 * calm_asset)) * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        if tw > 0.25:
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
        if mode in (2, 3):
            # Include stake_apy carry benefit inside Kelly numerator!
            # Positive carry shifts net threshold favorably: (hk_raw + carry_adj)
            l_smart = min(1.80 if mode == 3 else 1.50, max(1.0, hk_raw[i]))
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

                if mode == 3:
                    # House-Cushion Pyramid Rule: ONLY leverage > 1.0x proportional to realized profit buffer!
                    cur_eq = max(1.0, usdt + qty * o[i])
                    cushion = max(0.0, (cur_eq / max(1.0, ew_basis_eq)) - 1.02)
                    cush_gate = min(1.0, cushion / 0.20)  # Needs +22% buffer above 60d basis for full pyramid!
                    tw = tw + (l_smart - 1.0) * calm_g * trend_g * cush_gate * (0.50 + 0.50 * pl)
                    max_cap = 1.80
                else:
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
                liquidated = True; usdt = 0.0; qty = 0.0; break
            if usdt < 0.0 and (qty * p) / (-usdt) <= maint_ml:
                liquidated = True; usdt = max(0.0, eq); qty = 0.0; break
            wn = (qty * p) / eq
            if wn > tw + eb:
                ex = min(qty * p, qty * p - tw * eq)
                if ex >= 25.0:
                    qty -= ex / p; usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                max_buy = max_cap * eq - qty * p
                nd = min(tw * eq - qty * p, max_buy)
                if max_cap <= 1.0001:
                    nd = min(nd, usdt)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p; usdt -= nd
        eq_c[i] = max(0.0, usdt + qty * cc)
    return eq_c


def main() -> None:
    t0 = time.time()
    cap = 1_000_000.0; fee = 0.0002; tdy = 365.0; cy = 365.0 * 288.0
    # Compare Real Staking Coins + BTC + 1/P Mirrors (assuming Aave/DeFi LST borrow = 5.5%/yr)
    borrow_apy = 0.055
    assets = [
        ("btcusdt", "BTC (0% stake)", 0.00),
        ("ethusdt", "ETH (3.5% stETH)", 0.035),
        ("solusdt", "SOL (6.5% JitoSOL)", 0.065),
        ("adausdt", "ADA (3.0% stake)", 0.030),
        ("dotusdt", "DOT (10.5% stake)", 0.105),
    ]
    rows = []
    for sym, lbl, y_stk in assets:
        df_o = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        for v_lbl, df, y_eff in [
            (lbl, df_o, y_stk),
            (f"{lbl.split()[0]}_Inv(1/P)", invert_ohlcv(df_o), 0.0),
            (f"{lbl.split()[0]}_St2x", stitch_mirror(df_o), y_stk * 0.5),
        ]:
            # Include effective borrow net of staking yield in HK cap estimation for Staking LST mode
            feat = add_lean_half_kelly_cap(add_intraday_1h_osc(prepare_u5_features(df, tdy), df), df, tdy, r_borrow=max(0.0, borrow_apy - y_eff))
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
                feat["ir_trend"].to_numpy(float), feat["z_1h"].to_numpy(float), feat["hk_raw"].to_numpy(float),
            )
            res = {}
            for m, nm in [(0, "sp0"), (1, "sp_stk"), (2, "hk15"), (3, "cush18")]:
                eq = _sim_carry_pyramid(*args, y_eff, borrow_apy, m, tdy, cy, fee, cap)
                s = full_stats(eq, cap, yrs)
                res[nm] = f"{s['Mult']:.2f}x ({s['MaxDD%']:.0f}%)"
            rows.append({
                "Asset": v_lbl,
                "Spot_0%Rent": res["sp0"],
                "Spot+Staking": res["sp_stk"],
                "LST_Smart1.5x": res["hk15"],
                "HouseCushion_1.8x": res["cush18"],
            })
    print(f"\n=== HOUSE-RENT (LST STAKING) & CUSHION-FUNDED PYRAMID (Borrow={borrow_apy*100:.1f}%/yr) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
