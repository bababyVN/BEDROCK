"""Component Ablation Study & 4-Era Chronological Sub-Period Audit.

1) Component Ablation (BTC 5m @ 10bps & 2bps, plus 49 Daily Assets x 4 Topologies):
   Measures the marginal contribution of each BEDROCK layer:
     L1. Base_Trend_Linear  : Raw TSMOM + Donchian linear [0, 1] ramp
     L2. +BPV_Jump          : Replaces naive trend with jump-resistant BPV scaling
     L3. +BOCPD_Semidev     : Adds Bayesian changepoint downside semideviation cap
     L4. +Kalman_IR         : Adds Jump-Adaptive Kalman velocity + IR-Softmax blending
     L5. +Hermite_Schmitt   : Adds Lipschitz-2 cubic-Hermite ramp & daily Schmitt hysteresis
     L6. +Shannon_Chop      : Adds turbulent-flow (1 - p_lam) Shannon 50% mean reversion
     L7. +KERS_1H           : Adds intraday 1H Z-score oscillation harvesting (5m only)
     L8. Full_BEDROCK (+Lel): Adds Leland-Whalley-Wilmott fee band & extreme-tax Macro Gate
2) 4-Era Chronological Sub-Periods on BTC 5m @ realistic 10 bps taker (4% & 0% Cash APY):
   2017-08..2019-12 | 2020-01..2021-12 | 2022-01..2023-12 | 2024-01..2026-01
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from cvt_hk_engine import (
    BedrockConfig,
    _compute_cvt_signal_series,
    _sim_cvt_unified,
    prepare_cvt_features,
    run_bedrock_backtest,
)
from market_utils import (
    DATA_DIR,
    full_stats,
    invert_ohlcv,
    load_all_49_assets,
    make_valley_mirror,
    stitch_mirror,
)
from sota_baselines import evaluate_sota_baselines

CATEGORY_FEE_RATES = {
    "Stock": 0.0005, "Index": 0.0005, "Bond": 0.0005, "Commodity": 0.0005,
    "Crypto": 0.0015, "Meme": 0.0030, "NFT_Web3": 0.0030, "PennyStock": 0.0030, "CS2_Skin": 0.0500,
}


@njit(cache=True)
def _ablation_signals(
    stage: int,
    ts_ms: np.ndarray,
    opens: np.ndarray,
    tsc_bpv: np.ndarray,
    tsmom: np.ndarray,
    don_pos: np.ndarray,
    vol_sig: np.ndarray,
    bpv_vol_d: np.ndarray,
    jump_share: np.ndarray,
    ann_vol_slow: np.ndarray,
    spike_ratio: np.ndarray,
    down_semi: np.ndarray,
    dsv_bocpd: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    er_base: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    vr_slow: np.ndarray,
    asym_ratio: np.ndarray,
    gap_share: np.ndarray,
    kal_sig: np.ndarray,
    ir_trend: np.ndarray,
    sr_long: np.ndarray,
    z_1h: np.ndarray,
    is_intraday: bool,
    tdy: float,
    fee_rate: float,
):
    n = opens.shape[0]
    tw_spot = np.empty(n, np.float64)
    eb_arr = np.empty(n, np.float64)
    sch_arr = np.empty(n, np.bool_)
    te_arr = np.empty(n, np.float64)
    pl_arr = np.empty(n, np.float64)
    d_ratio_arr = np.empty(n, np.float64)

    sqrt_td = math.sqrt(tdy)
    last_day = ts_ms[0] // 86400000
    schmitt_bear = False
    bear_streak = 0
    macro_state = 0.0
    last_macro_day = -1_000_000_000
    min_hold_days = min(120, max(30, int(fee_rate * 1200.0))) if fee_rate >= 0.020 else 0
    fee_ex_30 = max(0.0, fee_rate - 0.0030)

    for i in range(n):
        don_sig = 2.0 * (don_pos[i] - 0.5)
        t_evo = 0.70 * tsmom[i] + 0.30 * don_sig

        if stage == 1:
            te = t_evo
        elif stage in (2, 3):
            te = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vol_sig[i]
        else:
            j_w = min(0.35, 0.12 + 0.30 * max(jump_share[i], min(1.0, gap_share[i] / 0.35)))
            te_base = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vol_sig[i]
            te = 0.55 * ((1.0 - j_w) * te_base + j_w * kal_sig[i]) + 0.45 * ir_trend[i]

        pers = min(1.0, max(0.0, (vr_slow[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - ann_vol_slow[i]) / 0.20))
        gap_boost = min(1.0, gap_share[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        eff_calm = max(calm_asset, 0.70 * gap_boost)
        bear_center = -0.16 - 0.22 * eff_calm

        if stage >= 5:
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
            bf = (
                1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
                if schmitt_bear
                else 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
            )
            u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
            wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf
        else:
            schmitt_bear = te < bear_center
            bf = 1.0
            u = min(1.0, max(0.0, (te + 0.16) / 0.66))
            wt = u

        ev = 0.5 * (er20[i] + er30[i])
        er_lo = max(0.10, er_base[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci20[i]) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        )

        diff_vol_d = bpv_vol_d[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        if stage >= 6:
            vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))
            tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)
            if ann_vol_fast > 0.85 and spike_ratio[i] > 1.55 and te > 0.15:
                hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
                s_r = min(1.0, (spike_ratio[i] - 1.55) / 1.20)
                mp = min(0.85, 0.70 * hv * s_r)
                tw = (1.0 - mp) * tw + mp * 0.50
        else:
            tw = wt

        if stage >= 3:
            dsv_a = down_semi[i] * sqrt_td
            d_base = max(0.05, dsv_bocpd[i])
            dyn_t = (1.35 + 0.25 * eff_calm) * d_base
            sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
            sd = 1.0 / (
                1.0
                + (0.75 * (1.0 - 0.5 * eff_calm))
                * max(0.0, asym_ratio[i] - 1.15)
                * max(0.0, 0.55 - don_pos[i]) / 0.55
            )
            tw = min(1.0, max(0.0, tw * sc * sd))
            d_rat = dsv_a / d_base
        else:
            tw = min(1.0, max(0.0, tw))
            d_rat = 1.0

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        if stage >= 7 and is_intraday and tw > 0.25 and fee_rate <= 0.0030:
            z1 = z_1h[i]
            if z1 > 1.10:
                trim = 0.20 * min(1.0, (z1 - 1.10) / 1.40)
                tw = max(0.15, tw - trim)
                eb = min(eb, 0.006)
            elif z1 < -1.10:
                add = 0.18 * min(1.0, (-z1 - 1.10) / 1.40)
                tw = min(1.0, tw + add)
                eb = min(eb, 0.006)

        if stage >= 8:
            if fee_rate >= 0.020:
                cur_d2 = ts_ms[i] // 86400000
                if (cur_d2 - last_macro_day) >= min_hold_days:
                    if macro_state < 0.5 and (not schmitt_bear) and te > 0.25 and tw > 0.65:
                        macro_state = 1.0
                        last_macro_day = cur_d2
                    elif macro_state > 0.5 and schmitt_bear and te < -0.28:
                        macro_state = 0.0
                        last_macro_day = cur_d2
                tw = macro_state
                eb = 0.05
            elif fee_rate > 0.0002:
                vol_rel = max(0.8, min(3.0, diff_vol_d / 0.020))
                floor_b = 2.5 * fee_rate
                ww_extra = (0.18 * (fee_ex_30 ** (1.0 / 3.0)) + 2.0 * fee_ex_30) / vol_rel if fee_ex_30 > 0.0 else 0.0
                edge_taper = 0.15 if tw < 0.06 else (0.30 if schmitt_bear else (0.40 if tw > 0.95 else 1.0))
                eb = min(0.25, max(eb, floor_b * edge_taper) + ww_extra * edge_taper)

        tw_spot[i] = tw
        eb_arr[i] = eb
        sch_arr[i] = schmitt_bear
        te_arr[i] = te
        pl_arr[i] = pl
        d_ratio_arr[i] = d_rat

    return tw_spot, eb_arr, sch_arr, te_arr, pl_arr, d_ratio_arr


def _eval_stage(feat: pd.DataFrame, stage: int, tdy: float, cpd: float, fee: float, cash_apy: float) -> dict:
    ts_ms = np.ascontiguousarray((pd.to_datetime(feat["timestamp"], utc=True).astype("int64") // 1_000_000).to_numpy())
    o = np.ascontiguousarray(feat["open"].to_numpy(float))
    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c = np.ascontiguousarray(feat["close"].to_numpy(float))
    is_intra = cpd > 2.0
    tw, eb, sch, te, pl, dr = _ablation_signals(
        stage, ts_ms, o,
        np.ascontiguousarray(feat["tsc_bpv"].to_numpy(float)),
        np.ascontiguousarray(feat["tsmom"].to_numpy(float)),
        np.ascontiguousarray(feat["don_pos"].to_numpy(float)),
        np.ascontiguousarray(feat["vol_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["ann_vol_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["spike_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["down_semi"].to_numpy(float)),
        np.ascontiguousarray(feat["dsv_bocpd"].to_numpy(float)),
        np.ascontiguousarray(feat["er20"].to_numpy(float)),
        np.ascontiguousarray(feat["er30"].to_numpy(float)),
        np.ascontiguousarray(feat["er_base"].to_numpy(float)),
        np.ascontiguousarray(feat["ci20"].to_numpy(float)),
        np.ascontiguousarray(feat["vr5"].to_numpy(float)),
        np.ascontiguousarray(feat["vr_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["asym_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["gap_share"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["ir_trend"].to_numpy(float)),
        np.ascontiguousarray(feat["sr_long"].to_numpy(float)),
        np.ascontiguousarray(feat["z_1h"].to_numpy(float)),
        is_intra, tdy, fee,
    )
    n = len(o)
    zr = np.zeros(n, np.float64)
    fr = np.zeros(n, np.bool_)
    cy = tdy * cpd
    eq, _, _, _, _, tr, _ = _sim_cvt_unified(
        ts_ms, o, h, l, c, tw, eb, sch, te, pl, dr,
        np.ascontiguousarray(feat["hk_raw"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["borrow_apy"].to_numpy(float)),
        False, zr, zr, zr, zr, fr,
        False, 1.0, True, cash_apy / cy, 0.0, 0.0, fee, 1.10, 1_000_000.0, 0, cpd <= 2.0,
    )
    yrs = (pd.to_datetime(feat["timestamp"].iloc[-1]) - pd.to_datetime(feat["timestamp"].iloc[0])).total_seconds() / (365.25 * 86400.0)
    return {**full_stats(eq, 1_000_000.0, yrs, cpd=cpd, tdy=tdy), "Trades": int(tr)}


def main() -> None:
    t0 = time.perf_counter()
    stages = [
        (1, "1.Base_Trend"), (2, "2.+BPV_Jump"), (3, "3.+BOCPD_Semi"), (4, "4.+Kalman_IR"),
        (5, "5.+Hermite_Schmitt"), (6, "6.+Shannon_Chop"), (7, "7.+KERS_1H"), (8, "8.Full_Leland_BEDROCK"),
    ]

    # 1. BTC 5m Ablation (10 bps Taker @ 4% and 0% APY, plus 2 bps Maker)
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat_btc = prepare_cvt_features(btc, trading_days_yr=365.0, enable_1h_osc=True)
    ab_rows = []
    print("=== 1. BTC 5m COMPONENT ABLATION STUDY ===")
    for sc_lbl, fee, capy in [("BTC5m_10bps_4%APY", 0.0010, 0.04), ("BTC5m_10bps_0%APY", 0.0010, 0.00), ("BTC5m_2bps_4%APY", 0.0002, 0.04)]:
        print(f"  [{sc_lbl}]")
        for st_id, st_name in stages:
            res = _eval_stage(feat_btc, st_id, 365.0, 288.0, fee, capy)
            ab_rows.append({"Dataset": sc_lbl, "Stage": st_name, "Mult": round(res["Mult"], 2), "CAGR%": round(res["CAGR%"], 2), "Sharpe": round(res["Sharpe"], 2), "MaxDD%": round(res["MaxDD%"], 2), "Trades": res["Trades"]})
            print(f"    {st_name:<22}: {res['Mult']:>6.2f}x (CAGR {res['CAGR%']:>5.1f}%, Sh {res['Sharpe']:>4.2f}, DD {res['MaxDD%']:>5.1f}%, Tr {res['Trades']})")

    # 2. 49-Asset Daily Ablation (Stages 1..6 vs 8 across P_Real & Mtn)
    assets, _ = load_all_49_assets()
    print("\n=== 2. 49-ASSET DAILY COMPONENT ABLATION (Realistic 5-500bps Fees, 4% APY) ===")
    for tp_name, mk_fn in [("P_Real", lambda d: d), ("Mtn(P->1/P)", stitch_mirror)]:
        print(f"  [{tp_name}]")
        feats_t = [(cat, prepare_cvt_features(mk_fn(df), trading_days_yr=tdy, enable_1h_osc=False), tdy, CATEGORY_FEE_RATES.get(cat, 0.0015)) for _, df, cat, tdy in assets]
        for st_id, st_name in [stages[0], stages[1], stages[2], stages[3], stages[4], stages[5], stages[7]]:
            ms, dds = [], []
            for _, f_df, tdy_v, fee_v in feats_t:
                r = _eval_stage(f_df, st_id, tdy_v, 1.0, fee_v, 0.04)
                ms.append(max(1e-9, r["Mult"])); dds.append(r["MaxDD%"])
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            mdd = float(np.mean(dds))
            ab_rows.append({"Dataset": f"All49_{tp_name}", "Stage": st_name, "Mult": round(geo, 2), "CAGR%": round(med, 2), "Sharpe": float("nan"), "MaxDD%": round(mdd, 1), "Trades": 0})
            print(f"    {st_name:<22}: Geo={geo:>6.2f}x | Med={med:>6.2f}x | AvgDD={mdd:>5.1f}%")
    pd.DataFrame(ab_rows).to_csv(OUT_DIR / "component_ablation_summary.csv", index=False)

    # 3. 4-Era Chronological Sub-Period Audit (BTC 5m @ realistic 10 bps Taker, 4% & 0% APY)
    print("\n=== 3. BTC 5m 4-ERA CHRONOLOGICAL SUB-PERIOD AUDIT (10 bps Taker) ===")
    ts = pd.to_datetime(btc["timestamp"], utc=True)
    eras = [
        ("1. 2017-2019", None, "2020-01-01"),
        ("2. 2020-2021", "2020-01-01", "2022-01-01"),
        ("3. 2022-2023", "2022-01-01", "2024-01-01"),
        ("4. 2024-2026", "2024-01-01", None),
    ]
    era_rows = []
    for capy in (0.04, 0.00):
        print(f"  [CashAPY = {int(round(capy*100))}%]")
        for e_name, t0_s, t1_s in eras:
            m = pd.Series(True, index=btc.index)
            if t0_s is not None:
                m &= ts >= pd.Timestamp(t0_s, tz="UTC")
            if t1_s is not None:
                m &= ts < pd.Timestamp(t1_s, tz="UTC")
            sub_ev = btc[m].reset_index(drop=True)
            sub_warm = btc if t1_s is None else btc[ts < pd.Timestamp(t1_s, tz="UTC")].reset_index(drop=True)
            sota = evaluate_sota_baselines(sub_ev, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=0.0010, cash_apy=capy)
            yrs_e = (sub_ev["timestamp"].iloc[-1] - sub_ev["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
            rb = run_bedrock_backtest(sub_warm, BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, cash_earn_apy=capy, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=0.0010), trade_start=t0_s)
            rmx = run_bedrock_backtest(sub_warm, BedrockConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, cash_earn_apy=capy, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=0.0010), trade_start=t0_s)
            fs_b = full_stats(rb.equity_curve, 1_000_000.0, yrs_e, cpd=288.0, tdy=365.0)
            fs_mx = full_stats(rmx.equity_curve, 1_000_000.0, yrs_e, cpd=288.0, tdy=365.0)
            row = {
                "CashAPY%": round(capy * 100, 1), "Era": e_name,
                "Hold": f"{sota['Buy_Hold']['Mult']:.2f}x(DD {sota['Buy_Hold']['MaxDD%']:.0f}%)",
                "Faber200": f"{sota['SMA200_Faber']['Mult']:.2f}x",
                "TSMOM": f"{sota['TSMOM_MOP12']['Mult']:.2f}x",
                "Shannon": f"{sota['Shannon_50_50']['Mult']:.2f}x",
                "BEDROCK": f"{fs_b['Mult']:.2f}x(Sh={fs_b['Sharpe']:.2f},DD {fs_b['MaxDD%']:.0f}%)",
                "BEDROCK_MX": f"{fs_mx['Mult']:.2f}x(Sh={fs_mx['Sharpe']:.2f},DD {fs_mx['MaxDD%']:.0f}%)",
            }
            era_rows.append(row)
            print("   ", row)
    pd.DataFrame(era_rows).to_csv(OUT_DIR / "btc_4era_subperiods_10bps.csv", index=False)
    print(f"\nAblation & 4-Era Audit finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
