"""Transfer Function Study (Why Sigmoid vs Tanh/Power/Deadzone/Ramp/AsymCurve) + 'Flying Saucer' Test.

All tests are 0x Spot (max exposure 1.00x), strictly causal, tested across:
  BTC 9.28y, ETH 9.28y (OOS), PAXG Gold 6.24y (OOS), and BTC 18.56y Stitched Mirror.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_cvt_parts_upgrade import prepare_evo_features
from run_high_dd_alpha import summarize

DATA_DIR = Path(__file__).resolve().parent / "data"


@njit(cache=True)
def _sim_transfer_test(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_score: np.ndarray,
    tsmom: np.ndarray,
    vol20_d: np.ndarray,
    down_semi: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    asym_ratio: np.ndarray,
    don_pos: np.ndarray,
    # Config
    func_type: int,
    # 0 = Sigmoid (CVT baseline)
    # 1 = Linear Ramp (piecewise linear)
    # 2 = Concave Quick-Entry (sqrt-like p=0.55 above 0)
    # 3 = Convex Trend-Confirm (quadratic p=1.8 above 0)
    # 4 = Cubic Deadzone (flat near 0 to kill noise, sharp transition outside)
    # 5 = Asymmetric Curve (fast concave climb on Bull + fast steep drop on Bear)
    tsmom_blend: float,
    use_vol_drivetrain: bool,
    n_gears: int,
    target_semi: float,
    fee_rate: float,
    earn_apy: float,
    cap: float,
):
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = cap
    btc = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        t_base = trend_score[i]
        if tsmom_blend > 0.0:
            don_sig = 2.0 * (don_pos[i] - 0.5)
            t_evo = 0.70 * tsmom[i] + 0.30 * don_sig
            t_eff = (1.0 - tsmom_blend) * t_base + tsmom_blend * t_evo
        else:
            t_eff = t_base

        # Compute w_trend in [0, 1] using func_type
        if func_type == 0:
            # Sigmoid baseline
            sig_bull = 1.0 / (1.0 + math.exp(-5.5 * (t_eff - 0.05)))
            bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))
            w_trend = sig_bull * bear_fade
        elif func_type == 1:
            # Piecewise Linear Ramp [-0.20 -> +0.55]
            w_trend = min(1.0, max(0.0, (t_eff + 0.20) / 0.75))
            bear_fade = min(1.0, max(0.0, (t_eff + 0.30) / 0.25))
        elif func_type == 2:
            # Concave Quick-Entry (jumps up quickly once t_eff > -0.15)
            u = min(1.0, max(0.0, (t_eff + 0.18) / 0.75))
            w_trend = u ** 0.55
            bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))
        elif func_type == 3:
            # Convex Late-Confirm (stays low until t_eff is strong)
            u = min(1.0, max(0.0, (t_eff + 0.15) / 0.80))
            w_trend = u ** 1.80
            bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))
        elif func_type == 4:
            # Cubic S-Deadzone: flat derivative at center, suppresses jitter near 0!
            # Map t_eff in [-0.25, +0.60] via smoothstep 3u^2 - 2u^3 (or quintic)
            u = min(1.0, max(0.0, (t_eff + 0.25) / 0.85))
            w_trend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))
        else:
            # 5 = Asymmetric Curve ("Flying Saucer" law):
            # Concave fast entry for t_eff > -0.05, sharp exponential brake for t_eff < -0.05
            bear_fade = 1.0 / (1.0 + math.exp(-12.0 * (t_eff + 0.15)))
            if t_eff <= -0.15:
                w_trend = 0.0
            else:
                u = min(1.0, max(0.0, (t_eff + 0.15) / 0.65))
                w_trend = (u ** 0.65) * bear_fade

        # Laminar Flow Probability
        er_val = 0.5 * (er20[i] + er30[i])
        er_norm = min(1.0, max(0.0, (er_val - 0.14) / 0.30))
        ci_norm = min(1.0, max(0.0, (61.0 - ci20[i]) / 16.0))
        vr_norm = min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        p_lam = 0.50 * er_norm + 0.35 * ci_norm + 0.15 * vr_norm

        vol_d = vol20_d[i]
        if use_vol_drivetrain:
            ann_vol = vol_d * math.sqrt(365.0)
            vol_pump_eff = min(1.0, max(0.0, (ann_vol - 0.18) / 0.25))
            w_chop_target = (vol_pump_eff * 0.50 + (1.0 - vol_pump_eff) * w_trend) * bear_fade
            band_chop = min(0.012, max(0.0025, 0.15 * vol_d))
            band_trend = 0.022
        else:
            w_chop_target = 0.50 * bear_fade
            band_chop = 0.003
            band_trend = 0.020

        tw = p_lam * w_trend + (1.0 - p_lam) * w_chop_target

        # Risk Suspension
        d_sv = down_semi[i]
        semi_scale = max(0.22, target_semi / d_sv) if (target_semi > 0.0 and d_sv > target_semi) else 1.0
        asym_ex = max(0.0, asym_ratio[i] - 1.15)
        don_weak = max(0.0, 0.55 - don_pos[i]) / 0.55
        skew_damp = 1.0 / (1.0 + 0.75 * asym_ex * don_weak)
        tw = min(1.0, max(0.0, tw * semi_scale * skew_damp))

        if n_gears > 1:
            step_g = 1.0 / float(n_gears - 1)
            tw = round(tw / step_g) * step_g

        eff_band = band_chop + p_lam * (band_trend - band_chop)

        oo, hh, ll, cc = opens[i], highs[i], lows[i], closes[i]
        pts = np.empty(4, dtype=np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc

        for s in range(4):
            p = pts[s]
            eq = usdt + btc * p
            if eq <= 0.0:
                break
            wn = (btc * p) / eq
            if wn > tw + eff_band:
                ex = min(btc * p, btc * p - tw * eq)
                if ex >= 25.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)
            elif wn < tw - eff_band:
                nd = min(usdt, tw * eq - btc * p)
                if nd >= 25.0:
                    btc += (nd * (1.0 - fee_rate)) / p
                    usdt -= nd

        eq_curve[i] = usdt + btc * cc

    return eq_curve


def run_eval(sub_df: pd.DataFrame, label: str, target_semi: float) -> None:
    feat = prepare_evo_features(sub_df)
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat["close"].to_numpy(np.float64))
    tsc = np.ascontiguousarray(feat["trend_score"].to_numpy(np.float64))
    tsm = np.ascontiguousarray(feat["tsmom"].to_numpy(np.float64))
    v20 = np.ascontiguousarray(feat["vol20_d"].to_numpy(np.float64))
    dsv = np.ascontiguousarray(feat["down_semi"].to_numpy(np.float64))
    er2 = np.ascontiguousarray(feat["er20"].to_numpy(np.float64))
    er3 = np.ascontiguousarray(feat["er30"].to_numpy(np.float64))
    ci2 = np.ascontiguousarray(feat["ci20"].to_numpy(np.float64))
    vr = np.ascontiguousarray(feat["vr5"].to_numpy(np.float64))
    asym = np.ascontiguousarray(feat["asym_ratio"].to_numpy(np.float64))
    don = np.ascontiguousarray(feat["don_pos"].to_numpy(np.float64))
    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    cap = 1_000_000.0

    configs = [
        ("01_F0_Sigmoid_Base_8Spd",       0, 0.00, False, 8),
        ("02_F1_LinearRamp_8Spd",         1, 0.00, False, 8),
        ("03_F2_ConcaveFastEntry_8Spd",   2, 0.00, False, 8),
        ("04_F3_ConvexLateConfirm_8Spd",  3, 0.00, False, 8),
        ("05_F4_QuinticSmoothstep_8Spd",  4, 0.00, False, 8),
        ("06_F5_AsymmetricCurve_8Spd",    5, 0.00, False, 8),
        ("07_Saucer_TSMOM35+VolLeland",   0, 0.35, True,  8),
        ("08_Saucer_AsymCurve+TSMOM35",   5, 0.35, True,  8),
        ("09_Saucer_Concave+TSMOM35+Inf", 2, 0.35, True,  0),
    ]
    print(f"\n=== TRANSFER FUNCTIONS & SAUCER BENCHMARK (0x SPOT) — {label} ({yrs:.2f}y) ===")
    for name, ft, tb, vd, ng in configs:
        eq = _sim_transfer_test(
            ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don,
            ft, tb, vd, ng, target_semi, 0.0002, 0.04, cap,
        )
        s = summarize(eq, cap, yrs)
        print(f"{name:30s} | Final=${s['Final$M']:6.2f}M | CAGR={s['CAGR%']:5.2f}% | AvgDD={s['AvgDD%']:5.2f}% | MaxDD={s['MaxDD%']:5.2f}% | Calmar={s['Calmar']:6.2f}")


def main() -> None:
    t0 = time.time()
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    eth = pd.read_parquet(DATA_DIR / "ethusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    gld = pd.read_parquet(DATA_DIR / "paxgusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)

    p_end = float(btc["close"].iloc[-1])
    p_start = float(btc["close"].iloc[0])
    c_stitch = p_end * p_start
    inv = btc.copy()
    inv["timestamp"] = btc["timestamp"] + (btc["timestamp"].iloc[-1] - btc["timestamp"].iloc[0]) + pd.Timedelta(minutes=5)
    inv["open"] = c_stitch / btc["open"]
    inv["close"] = c_stitch / btc["close"]
    inv["high"] = c_stitch / btc["low"]
    inv["low"] = c_stitch / btc["high"]
    stitched = pd.concat([btc, inv], ignore_index=True)

    run_eval(btc, "BTCUSDT 9.28y", 0.80)
    run_eval(eth, "ETHUSDT 9.28y (OOS)", 1.00)
    run_eval(gld, "PAXGUSDT Gold 6.24y (OOS)", 0.22)
    run_eval(stitched, "BTC 18.56y Stitched Mirror", 0.80)
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
