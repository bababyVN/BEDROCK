"""Subsystem-by-Subsystem Upgrade Study for the CVT Car Architecture (0x Spot Only).

Tests upgrading EACH subsystem independently (and together) vs V4/CVT baseline across:
  BTC 9.28y, ETH 9.28y (OOS), PAXG Gold 6.24y (OOS), and BTC 18.56y Stitched Mirror:
    Baseline: 05_Gearbox_8Speed_Spot ($44.95M BTC / $29.78M ETH / $1.78M Gold / $141.99M Mirror)
    Upgrade 1 (ENGINE):    TrendScore + AQR Multi-Horizon TSMOM + Donchian Structural Trend
    Upgrade 2 (GEARBOX):   Asymmetric CVT Shift Damping (slow shift UP to filter dead-cat bounces, fast shift DOWN for safety!)
    Upgrade 3 (DRIVETRAIN):Vol-Scaled Leland Chop Band + Volatility-Gated Shannon (only pump chop when sigma^2 pays off!)
    Upgrade 4 (FULL EVO):  All 3 subsystem upgrades combined (both Infinite CVT and 8-Speed Quantized)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_cvt_gearbox_study import _sim_cvt_engine
from run_high_dd_alpha import summarize
from run_spot_breakthrough_v4 import prepare_v4_features

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_evo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal AQR TSMOM multi-horizon trend & daily realized vol features."""
    feat = prepare_v4_features(df)
    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    vol20 = np.log(daily / daily.shift(1)).rolling(20, min_periods=5).std().fillna(0.025).clip(lower=0.004)

    # AQR-style Time-Series Momentum normalized by horizon vol * sqrt(k)
    m14 = (np.log(daily / daily.shift(14)) / (vol20 * math.sqrt(14.0))).clip(-1.5, 1.5)
    m30 = (np.log(daily / daily.shift(30)) / (vol20 * math.sqrt(30.0))).clip(-1.5, 1.5)
    m90 = (np.log(daily / daily.shift(90)) / (vol20 * math.sqrt(90.0))).clip(-1.5, 1.5)
    m180 = (np.log(daily / daily.shift(180)) / (vol20 * math.sqrt(180.0))).clip(-1.5, 1.5)
    tsmom = ((0.25 * m14 + 0.30 * m30 + 0.25 * m90 + 0.20 * m180) / 1.2).fillna(0.0).clip(-1.0, 1.0)

    ind = pd.DataFrame(
        {
            "tsmom": tsmom.shift(1).fillna(0.0),
            "vol20_d": vol20.shift(1).fillna(0.025),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["tsmom"] = mapped["tsmom"].to_numpy(dtype=np.float64)
    feat["vol20_d"] = mapped["vol20_d"].to_numpy(dtype=np.float64)
    return feat


@njit(cache=True)
def _sim_cvt_evo(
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
    # Subsystem upgrade switches
    engine_tsmom_blend: float,  # Upgrade 1: blend TrendScore + AQR TSMOM + Donchian (e.g. 0.40)
    use_asym_gear_damp: bool,   # Upgrade 2: smooth shift UP (alpha=0.40/day), fast shift DOWN (1.0/day)
    use_vol_drivetrain: bool,   # Upgrade 3: Leland vol-scaled band + vol-aware Shannon gate
    n_gears: int,
    w_max: float,
    steepness: float,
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

    # Track smoothed gear position updated ONLY once per completed day (prevent 5m churn!)
    last_day = ts_ms[0] // 86400000
    smoothed_tw = -1.0

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        # 1) ENGINE UPGRADE: TrendScore + AQR TSMOM + Donchian centering
        t_base = trend_score[i]
        if engine_tsmom_blend > 0.0:
            don_sig = 2.0 * (don_pos[i] - 0.5)  # in [-1, 1]
            t_evo = 0.70 * tsmom[i] + 0.30 * don_sig
            t_eff = (1.0 - engine_tsmom_blend) * t_base + engine_tsmom_blend * t_evo
        else:
            t_eff = t_base

        sig_bull = 1.0 / (1.0 + math.exp(-steepness * (t_eff - 0.05)))
        bear_fade = 1.0 / (1.0 + math.exp(-10.0 * (t_eff + 0.18)))
        w_trend = w_max * sig_bull * bear_fade

        # Laminar Flow Probability
        er_val = 0.5 * (er20[i] + er30[i])
        er_norm = min(1.0, max(0.0, (er_val - 0.14) / 0.30))
        ci_norm = min(1.0, max(0.0, (61.0 - ci20[i]) / 16.0))
        vr_norm = min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        p_lam = 0.50 * er_norm + 0.35 * ci_norm + 0.15 * vr_norm

        # 3) DRIVETRAIN UPGRADE: Vol-gated Shannon & Leland Vol-Scaled Band
        vol_d = vol20_d[i]
        if use_vol_drivetrain:
            # Annualized vol estimate; only actively target 0.50 chop if variance gain beats drag
            ann_vol = vol_d * math.sqrt(365.0)
            # When ann_vol < 0.25 (e.g. Gold ~0.16), soften chop pull toward trend rather than 0.50 dilution
            vol_pump_eff = min(1.0, max(0.0, (ann_vol - 0.18) / 0.25))
            w_chop_target = (vol_pump_eff * 0.50 + (1.0 - vol_pump_eff) * w_trend) * bear_fade
            # Leland optimal band scales with daily vol, bounded in [0.0025, 0.012]
            band_chop = min(0.012, max(0.0025, 0.15 * vol_d))
            band_trend = 0.022
        else:
            w_chop_target = 0.50 * bear_fade
            band_chop = 0.003
            band_trend = 0.020

        raw_tw = p_lam * w_trend + (1.0 - p_lam) * w_chop_target

        # Brake / Suspension (Downside SemiVol + Skew)
        d_sv = down_semi[i]
        semi_scale = max(0.22, target_semi / d_sv) if (target_semi > 0.0 and d_sv > target_semi) else 1.0
        asym_ex = max(0.0, asym_ratio[i] - 1.15)
        don_weak = max(0.0, 0.55 - don_pos[i]) / 0.55
        skew_damp = 1.0 / (1.0 + 0.75 * asym_ex * don_weak)
        raw_tw = min(w_max, max(0.0, raw_tw * semi_scale * skew_damp))

        # 2) GEARBOX UPGRADE: Asymmetric Shift Damping (updated once per day boundary)
        cur_day = ts_ms[i] // 86400000
        if smoothed_tw < 0.0:
            smoothed_tw = raw_tw
        elif use_asym_gear_damp:
            if cur_day > last_day:
                if raw_tw > smoothed_tw:
                    # Shift UP smoothly (alpha=0.45) to filter 1-day dead-cat bounces
                    smoothed_tw = smoothed_tw + 0.45 * (raw_tw - smoothed_tw)
                else:
                    # Shift DOWN fast (alpha=0.90) to respect brakes immediately!
                    smoothed_tw = smoothed_tw + 0.90 * (raw_tw - smoothed_tw)
                last_day = cur_day
        else:
            smoothed_tw = raw_tw
            last_day = cur_day

        tw = smoothed_tw
        if n_gears > 1:
            step_g = w_max / float(n_gears - 1)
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


def eval_parts(sub_df: pd.DataFrame, label: str, target_semi: float) -> None:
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
    pb = np.ascontiguousarray(feat["p_bull"].to_numpy(np.float64))
    pbr = np.ascontiguousarray(feat["p_bear"].to_numpy(np.float64))
    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    cap = 1_000_000.0

    configs = [
        ("00_Base_8Speed_CVT",            0.00, False, False, 8, 5.5),
        ("01_Base_Infinite_CVT(6.5)",     0.00, False, False, 0, 6.5),
        ("02_Up1_Engine(TSMOM40%)_8Spd",  0.40, False, False, 8, 5.5),
        ("03_Up2_Gearbox(AsymDamp)_8Spd", 0.00, True,  False, 8, 5.5),
        ("04_Up3_Drivetrain(VolLeland)",  0.00, False, True,  8, 5.5),
        ("05_FullEvo_8Speed",             0.35, True,  True,  8, 6.0),
        ("06_FullEvo_InfiniteCVT",        0.35, True,  True,  0, 6.5),
    ]
    print(f"\n=== SUBSYSTEM UPGRADES (0x SPOT) — {label} ({yrs:.2f}y) ===")
    for name, eng, grb, drv, ng, stp in configs:
        eq = _sim_cvt_evo(
            ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don,
            eng, grb, drv, ng, 1.00, stp, target_semi, 0.0002, 0.04, cap,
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

    eval_parts(btc, "BTCUSDT 9.28y", 0.80)
    eval_parts(eth, "ETHUSDT 9.28y (OOS)", 1.00)
    eval_parts(gld, "PAXGUSDT Gold 6.24y (OOS)", 0.22)
    eval_parts(stitched, "BTC 18.56y Stitched Mirror", 0.80)
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
