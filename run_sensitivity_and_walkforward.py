"""Chronological Out-of-Sample Walk-Forward & ±20% Parameter Sensitivity Plateau Audit.

1) Walk-Forward Split (No 2017-2026 Full-Period Overfit):
   Evaluates frozen BEDROCK architecture separately on:
     - Period A: Early Cycle   (start -> 2021-12-31)
     - Period B: Modern OOS    (2022-01-01 -> 2026, strictly warm-started / sliced against SOTA)
2) ±20% Parameter Perturbation Grid (BTC 5m):
   Perturbs 10 internal BEDROCK constants individually (±20%) AND runs 20 joint random
   uniform ±20% perturbations across all constants simultaneously to measure plateau width.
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
    _extract_signals,
    _resolve_start_idx,
    _sim_cvt_unified,
    prepare_cvt_features,
    run_bedrock_backtest,
)
from market_utils import DATA_DIR, full_stats, resample_to_1d
from sota_baselines import evaluate_sota_baselines


@njit(cache=True)
def _compute_perturbed_signals(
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
    tdy: float,
    # 10 sensitivity multipliers (1.0 == exact canonical BEDROCK!)
    m_bear_ctr: float,
    m_hyst_gap: float,
    m_pl_er: float,
    m_pl_ci: float,
    m_vpe_thr: float,
    m_spike_thr: float,
    m_dsv_mult: float,
    m_skew_pen: float,
    m_eb_cap: float,
    m_kers_z: float,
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

    for i in range(n):
        j_w = min(0.35, 0.12 + 0.30 * max(jump_share[i], min(1.0, gap_share[i] / 0.35)))
        don_sig = 2.0 * (don_pos[i] - 0.5)
        t_evo = 0.70 * tsmom[i] + 0.30 * don_sig
        te = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vol_sig[i]
        te = 0.55 * ((1.0 - j_w) * te + j_w * kal_sig[i]) + 0.45 * ir_trend[i]

        pers = min(1.0, max(0.0, (vr_slow[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - ann_vol_slow[i]) / 0.20))
        gap_boost = min(1.0, gap_share[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        eff_calm = max(calm_asset, 0.70 * gap_boost)
        bear_center = (-0.16 * m_bear_ctr) - (0.22 * m_bear_ctr) * eff_calm

        cur_day = ts_ms[i] // 86400000
        if cur_day > last_day:
            if te < bear_center - (0.05 * m_hyst_gap):
                bear_streak += 1
            else:
                bear_streak = 0
            if not schmitt_bear and bear_streak >= 3:
                schmitt_bear = True
            elif schmitt_bear and te > bear_center + (0.12 * m_hyst_gap):
                schmitt_bear = False
            last_day = cur_day

        bf = (
            1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
            if schmitt_bear
            else 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
        )
        u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
        wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf

        ev = 0.5 * (er20[i] + er30[i])
        ci_v = ci20[i]
        er_lo = max(0.10, er_base[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / (0.28 * m_pl_er)))
            + 0.35 * min(1.0, max(0.0, (61.0 * m_pl_ci - ci_v) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        )

        diff_vol_d = bpv_vol_d[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - (0.18 * m_vpe_thr)) / 0.25))
        tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)

        sp_thr = 1.55 * m_spike_thr
        if ann_vol_fast > 0.85 and spike_ratio[i] > sp_thr and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (spike_ratio[i] - sp_thr) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = down_semi[i] * sqrt_td
        d_base = max(0.05, dsv_bocpd[i])
        dyn_t = (1.35 * m_dsv_mult + 0.25 * eff_calm) * d_base
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (
            1.0
            + (0.75 * m_skew_pen * (1.0 - 0.5 * eff_calm))
            * max(0.0, asym_ratio[i] - 1.15)
            * max(0.0, 0.55 - don_pos[i]) / 0.55
        )
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * ((0.020 * m_eb_cap) - bc)

        kz = 1.10 * m_kers_z
        if tw > 0.25:
            z1 = z_1h[i]
            if z1 > kz:
                trim = 0.20 * min(1.0, (z1 - kz) / 1.40)
                tw = max(0.15, tw - trim)
                eb = min(eb, 0.006)
            elif z1 < -kz:
                add = 0.18 * min(1.0, (-z1 - kz) / 1.40)
                tw = min(1.0, tw + add)
                eb = min(eb, 0.006)

        tw_spot[i] = tw
        eb_arr[i] = eb
        sch_arr[i] = schmitt_bear
        te_arr[i] = te
        pl_arr[i] = pl
        d_ratio_arr[i] = dsv_a / d_base

    return tw_spot, eb_arr, sch_arr, te_arr, pl_arr, d_ratio_arr


def run_walkforward_audit() -> None:
    print("=== 1. CHRONOLOGICAL WALK-FORWARD AUDIT (BTC 5m + DAILY ASSETS: 2017-2021 vs OOS 2022-2026) ===")
    wf_rows = []
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(btc["timestamp"], utc=True)
    split_ts = pd.Timestamp("2022-01-01", tz="UTC")
    btc_early = btc[ts < split_ts].reset_index(drop=True)
    btc_oos = btc[ts >= split_ts].reset_index(drop=True)

    for label, sub_df, trade_start_arg, fee_rate, eval_df in [
        ("BTC_5m_Early_2017_2021 (2bps)", btc_early, None, 0.0002, btc_early),
        ("BTC_5m_OOS_2022_2026 (2bps)", btc, "2022-01-01", 0.0002, btc_oos),
        ("BTC_5m_OOS_2022_2026 (10bps)", btc, "2022-01-01", 0.0010, btc_oos),
    ]:
        sota = evaluate_sota_baselines(eval_df, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=fee_rate)
        cfg0 = BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=True, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=fee_rate)
        cfgmx = BedrockConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=True, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=fee_rate)
        rb = run_bedrock_backtest(sub_df, cfg0, trade_start=trade_start_arg)
        rmx = run_bedrock_backtest(sub_df, cfgmx, trade_start=trade_start_arg)
        row = {
            "Window": label,
            "Hold": f"{sota['Buy_Hold']['Mult']:.2f}x (DD {sota['Buy_Hold']['MaxDD%']:.1f}%)",
            "Faber200": f"{sota['SMA200_Faber']['Mult']:.2f}x",
            "TSMOM": f"{sota['TSMOM_MOP12']['Mult']:.2f}x",
            "VolMgd": f"{sota['VolManaged_MM17']['Mult']:.2f}x",
            "Shannon": f"{sota['Shannon_50_50']['Mult']:.2f}x",
            "BEDROCK": f"{rb.multiplier:.2f}x (DD {rb.max_dd_pct:.1f}%)",
            "BEDROCK_MX": f"{rmx.multiplier:.2f}x (DD {rmx.max_dd_pct:.1f}%)",
        }
        wf_rows.append(row)
        print(" ", row)

    # Also test 1D Daily Walk-Forward across local parquets & cached equities split at 2022-01-01
    daily_cases = [
        ("ETH_1D", resample_to_1d(pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp")), 365.0, 0.0010),
        ("ADA_1D", resample_to_1d(pd.read_parquet(DATA_DIR / "adausdt_5m_full.parquet").sort_values("timestamp")), 365.0, 0.0010),
        ("DOGE_1D", resample_to_1d(pd.read_parquet(DATA_DIR / "dogeusdt_5m_full.parquet").sort_values("timestamp")), 365.0, 0.0025),
    ]
    for y_sym, tk_lbl, fee_y in [("nvda", "NVDA_1D", 0.0005), ("tsla", "TSLA_1D", 0.0005), ("spy", "SPY_1D", 0.0005), ("riot", "RIOT_1D", 0.0025)]:
        pq = DATA_DIR / f"yahoo_{y_sym}_1d.parquet"
        if pq.exists():
            daily_cases.append((tk_lbl, resample_to_1d(pd.read_parquet(pq).sort_values("timestamp")), 252.0, fee_y))

    for tk, df1d, tdy_c, fee_c in daily_cases:
        ts1d = pd.to_datetime(df1d["timestamp"], utc=True)
        early1d = df1d[ts1d < split_ts].reset_index(drop=True)
        oos1d = df1d[ts1d >= split_ts].reset_index(drop=True)
        if len(early1d) < 120 or len(oos1d) < 120:
            continue
        fee_bps = int(round(fee_c * 10000))
        for p_lbl, s_df, ts_arg, ev_df in [
            (f"{tk}_Early_17_21({fee_bps}bps)", early1d, None, early1d),
            (f"{tk}_OOS_22_26({fee_bps}bps)", df1d, "2022-01-01", oos1d),
        ]:
            sota = evaluate_sota_baselines(ev_df, trading_days_yr=tdy_c, candles_per_day=1.0, fee_rate=fee_c)
            cfg0 = BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy_c, candles_per_day=1.0, fee_rate=fee_c)
            cfgmx = BedrockConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy_c, candles_per_day=1.0, fee_rate=fee_c)
            rb = run_bedrock_backtest(s_df, cfg0, trade_start=ts_arg)
            rmx = run_bedrock_backtest(s_df, cfgmx, trade_start=ts_arg)
            row = {
                "Window": p_lbl,
                "Hold": f"{sota['Buy_Hold']['Mult']:.2f}x (DD {sota['Buy_Hold']['MaxDD%']:.1f}%)",
                "Faber200": f"{sota['SMA200_Faber']['Mult']:.2f}x",
                "TSMOM": f"{sota['TSMOM_MOP12']['Mult']:.2f}x",
                "VolMgd": f"{sota['VolManaged_MM17']['Mult']:.2f}x",
                "Shannon": f"{sota['Shannon_50_50']['Mult']:.2f}x",
                "BEDROCK": f"{rb.multiplier:.2f}x (DD {rb.max_dd_pct:.1f}%)",
                "BEDROCK_MX": f"{rmx.multiplier:.2f}x (DD {rmx.max_dd_pct:.1f}%)",
            }
            wf_rows.append(row)
            print(" ", row)

    pd.DataFrame(wf_rows).to_csv(OUT_DIR / "walkforward_split_audit.csv", index=False)


def run_sensitivity_audit() -> None:
    print("\n=== 2. ±20% PARAMETER PERTURBATION PLATEAU AUDIT (BTC 5m @ 2bps & 10bps) ===")
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat = prepare_cvt_features(btc, trading_days_yr=365.0, enable_1h_osc=True)
    ts_ms = np.ascontiguousarray((pd.to_datetime(feat["timestamp"], utc=True).astype("int64") // 1_000_000).to_numpy())
    o = np.ascontiguousarray(feat["open"].to_numpy(float))
    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c = np.ascontiguousarray(feat["close"].to_numpy(float))
    hk_raw = np.ascontiguousarray(feat["hk_raw"].to_numpy(float))
    kal_sig = np.ascontiguousarray(feat["kal_sig"].to_numpy(float))
    jsh = np.ascontiguousarray(feat["jump_share"].to_numpy(float))
    bor = np.ascontiguousarray(feat["borrow_apy"].to_numpy(float))
    zero_r = np.zeros(len(o), np.float64)
    false_r = np.zeros(len(o), np.bool_)
    epc_cash = 0.04 / (365.0 * 288.0)

    def _eval_vec(vec: list[float], fee: float, max_lev: float = 1.0) -> tuple[float, float]:
        tw, eb, sch, te, pl, dr = _compute_perturbed_signals(
            ts_ms, o,
            np.ascontiguousarray(feat["tsc_bpv"].to_numpy(float)),
            np.ascontiguousarray(feat["tsmom"].to_numpy(float)),
            np.ascontiguousarray(feat["don_pos"].to_numpy(float)),
            np.ascontiguousarray(feat["vol_sig"].to_numpy(float)),
            np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float)),
            jsh,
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
            kal_sig,
            np.ascontiguousarray(feat["ir_trend"].to_numpy(float)),
            np.ascontiguousarray(feat["sr_long"].to_numpy(float)),
            np.ascontiguousarray(feat["z_1h"].to_numpy(float)),
            365.0,
            vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], vec[6], vec[7], vec[8], vec[9],
        )
        eq, _, _, liq, _, _, _ = _sim_cvt_unified(
            ts_ms, o, h, l, c, tw, eb, sch, te, pl, dr,
            hk_raw, kal_sig, jsh, bor,
            False, zero_r, zero_r, zero_r, zero_r, false_r,
            max_lev > 1.01, max_lev, True, epc_cash, 0.0, 0.0, fee, 1.10, 1_000_000.0, 0, False,
        )
        pk = np.maximum.accumulate(eq)
        dd = float(np.max((pk - eq) / np.maximum(pk, 1e-9)) * 100.0)
        return float(eq[-1] / 1_000_000.0), dd

    base_2, base_dd2 = _eval_vec([1.0] * 10, 0.0002, 1.0)
    base_10, base_dd10 = _eval_vec([1.0] * 10, 0.0010, 1.0)
    assert abs(base_2 - 41.317) < 0.05, f"Canonical baseline mismatch: {base_2}"
    print(f"  Canonical Baseline Verified: 2bps={base_2:.2f}x (DD {base_dd2:.1f}%), 10bps={base_10:.2f}x (DD {base_dd10:.1f}%)")

    names = [
        "bear_center", "hyst_gap", "pl_er_span", "pl_ci_center", "vpe_thr",
        "spike_thr", "dsv_mult", "skew_pen", "eb_cap", "kers_z",
    ]
    rows = [{"Perturbation": "Canonical_1.00x", "Mult_2bps": round(base_2, 2), "DD_2bps%": round(base_dd2, 1), "Mult_10bps": round(base_10, 2), "DD_10bps%": round(base_dd10, 1)}]
    for idx, pname in enumerate(names):
        for mult_val in (0.80, 1.20):
            v = [1.0] * 10
            v[idx] = mult_val
            m2, dd2 = _eval_vec(v, 0.0002, 1.0)
            m10, dd10 = _eval_vec(v, 0.0010, 1.0)
            rows.append({
                "Perturbation": f"{pname}_x{mult_val:.2f}",
                "Mult_2bps": round(m2, 2), "DD_2bps%": round(dd2, 1),
                "Mult_10bps": round(m10, 2), "DD_10bps%": round(dd10, 1),
            })

    # 20 Joint Random Uniform ±20% Perturbations across ALL 10 thresholds simultaneously!
    rng = np.random.default_rng(42)
    j2, j10 = [], []
    for k in range(20):
        rv = rng.uniform(0.80, 1.20, size=10).tolist()
        m2, dd2 = _eval_vec(rv, 0.0002, 1.0)
        m10, dd10 = _eval_vec(rv, 0.0010, 1.0)
        j2.append(m2); j10.append(m10)
        rows.append({
            "Perturbation": f"JointRand_{k+1:02d}",
            "Mult_2bps": round(m2, 2), "DD_2bps%": round(dd2, 1),
            "Mult_10bps": round(m10, 2), "DD_10bps%": round(dd10, 1),
        })

    df_s = pd.DataFrame(rows)
    df_s.to_csv(OUT_DIR / "parameter_sensitivity_btc5m.csv", index=False)
    print(f"  20x 1D-OAT (±20%) Range @2bps : Min={df_s.iloc[1:21]['Mult_2bps'].min():.2f}x | Median={df_s.iloc[1:21]['Mult_2bps'].median():.2f}x | Max={df_s.iloc[1:21]['Mult_2bps'].max():.2f}x")
    print(f"  20x Joint Random (±20%) @2bps : Min={min(j2):.2f}x | Median={np.median(j2):.2f}x | P10={np.percentile(j2, 10):.2f}x | Max={max(j2):.2f}x")
    print(f"  20x Joint Random (±20%) @10bps: Min={min(j10):.2f}x | Median={np.median(j10):.2f}x | P10={np.percentile(j10, 10):.2f}x | Max={max(j10):.2f}x")


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_walkforward_audit()
    run_sensitivity_audit()
    print(f"\nAudit finished in {time.perf_counter() - t0:.2f}s")
