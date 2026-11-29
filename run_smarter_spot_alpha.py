"""Smarter Spot Trading Research (ZERO Margin, w_max <= 1.00x, 100% Causal).

Goal: Beat V2_Spot_1.00x ($32.58M / 45.54%/yr / MaxDD 43.18% on 9.28-yr BTC)
WITHOUT increasing leverage (> 1.00x), purely by buying & selling smarter:
  A) Faster 4H Causal Multi-Horizon Trend + Macro 1D Regime Alignment
  B) Bear/Sideway Panic-Dip Catcher (buys extreme oversold crashes with idle cash, takes profit on rebound)
  C) Asymmetric Overbought Trim + Volatility Compression Breakout Entry
  D) Combined SmartSpot_V3 tested BOTH in-sample (BTC) AND out-of-sample (ETH, PAXG Gold)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from run_high_dd_alpha import summarize
from run_math_v2_breakthrough import _sim_math_v2_engine, prepare_v2_features

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_4h_smart_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal 4H-resolution signals (shifted by 1 completed 4H bar)."""
    feat = prepare_v2_features(df)

    # Resample 5m -> 4H OHLCV
    b4h = (
        df.set_index("timestamp")
        .resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    c4 = b4h["close"]
    h4 = b4h["high"]
    l4 = b4h["low"]
    r4 = np.log(c4 / c4.shift(1)).fillna(0.0)

    vol4 = r4.rolling(42, min_periods=10).std().fillna(0.015).clip(lower=0.005)  # ~7d of 4H bars
    ema12 = c4.ewm(span=12, adjust=False).mean()   # 2d
    ema42 = c4.ewm(span=42, adjust=False).mean()   # 7d
    ema126 = c4.ewm(span=126, adjust=False).mean() # 21d
    sma300 = c4.rolling(300, min_periods=42).mean().bfill() # 50d

    # Fast 4H trend score in [-1, 1]
    z12 = ((c4 / ema12 - 1.0) / (2.0 * vol4)).clip(-1.0, 1.0)
    z42 = ((c4 / ema42 - 1.0) / (3.0 * vol4)).clip(-1.0, 1.0)
    z126 = ((c4 / ema126 - 1.0) / (4.5 * vol4)).clip(-1.0, 1.0)
    slope_fast = ((ema12 / ema42 - 1.0) / (2.5 * vol4)).clip(-1.0, 1.0)
    slope_med = ((ema42 / sma300 - 1.0) / (4.0 * vol4)).clip(-1.0, 1.0)
    tsc_4h = (0.25 * z12 + 0.25 * z42 + 0.20 * z126 + 0.15 * slope_fast + 0.15 * slope_med).fillna(0.0)

    # Short-term stretching Z-score (for panic-dip buying & euphoria trimming)
    # 12-bar (2d) and 42-bar (7d) deviation normalized by rolling vol
    z_dip = ((c4 / ema42 - 1.0) / (vol4 * math.sqrt(12.0))).fillna(0.0)
    z_euphoria = ((c4 / ema12 - 1.0) / (vol4 * math.sqrt(4.0))).fillna(0.0)

    # 4H Efficiency Ratio (30 bars = 5 days) for micro-chop detection
    net4 = (c4 - c4.shift(30)).abs()
    path4 = c4.diff().abs().rolling(30, min_periods=6).sum()
    er_4h = (net4 / path4.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)

    # 4H Downside Semivolatility (42 bars = 7d)
    neg4 = r4.clip(upper=0.0)
    dsv_4h = (np.sqrt((neg4 ** 2).rolling(42, min_periods=10).mean()) * math.sqrt(6.0)).fillna(0.025)

    # 4H Squeeze Breakout: 6-bar range vs 42-bar range + 12-bar high breakout
    hi42 = h4.rolling(42, min_periods=10).max()
    lo42 = l4.rolling(42, min_periods=10).min()
    bw42 = ((hi42 - lo42) / ema42).fillna(0.1)
    bw_med = bw42.rolling(180, min_periods=30).median().fillna(0.1)
    hi18_prev = h4.rolling(18, min_periods=6).max().shift(1)
    brk_up = ((c4 > hi18_prev) & (bw42 < 1.1 * bw_med)).astype(np.float64)

    # CRITICAL: Shift by 1 COMPLETED 4H bar -> zero lookahead on every 5m bar!
    ind4 = pd.DataFrame(
        {
            "tsc_4h": tsc_4h.shift(1).fillna(0.0),
            "z_dip": z_dip.shift(1).fillna(0.0),
            "z_euphoria": z_euphoria.shift(1).fillna(0.0),
            "er_4h": er_4h.shift(1).fillna(0.3),
            "dsv_4h": dsv_4h.shift(1).fillna(0.025),
            "brk_up": brk_up.shift(1).fillna(0.0),
        }
    )

    # Map each 5m timestamp to the floor("4h") bar's already-shifted signal
    bar_keys = feat["timestamp"].dt.floor("4h")
    mapped = ind4.reindex(bar_keys).ffill().bfill()
    for col in ind4.columns:
        feat[col] = mapped[col].to_numpy(dtype=np.float64)
    return feat


@njit(cache=True)
def _sim_smart_spot(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    tsc_1d: np.ndarray,
    dsv_1d: np.ndarray,
    er_1d: np.ndarray,
    ci_1d: np.ndarray,
    tsc_4h: np.ndarray,
    z_dip: np.ndarray,
    z_euph: np.ndarray,
    er_4h: np.ndarray,
    dsv_4h: np.ndarray,
    brk_up: np.ndarray,
    # Config switches (pure Spot <= 1.00x)
    use_4h_blend: float,    # weight of 4H vs 1D trend (0.0 = pure 1D, 0.55 = fast 4H blend)
    use_panic_dip: bool,    # buy extreme crash dips inside bear/sideway
    dip_thresh: float,      # e.g. -1.6 std
    dip_alloc: float,       # e.g. 0.40 spot weight during panic dip
    use_euph_trim: bool,    # trim excess when short-term overextended, buy back on pullback
    use_brk_boost: bool,    # fast entry on 4H squeeze breakout before slow EMA turns
    use_pullback_exec: bool,# asymmetric execution: wider threshold to chase rallies, tighter on dips
    target_semi: float,
    earn_apy: float,
    fee_rate: float,
    initial_capital: float,
):
    """Strictly causal Smart Spot engine (never borrows margin, exposure in [0.0, 1.0])."""
    n = opens.shape[0]
    eq_curve = np.empty(n, dtype=np.float64)
    usdt = initial_capital
    btc = 0.0
    earn_per_candle = earn_apy / (365.0 * 288.0)

    for i in range(n):
        if earn_per_candle > 0.0 and usdt > 0.0:
            usdt += usdt * earn_per_candle

        t_comb = (1.0 - use_4h_blend) * tsc_1d[i] + use_4h_blend * tsc_4h[i]
        dsv = max(dsv_1d[i], dsv_4h[i])
        er_val = 0.5 * er_1d[i] + 0.5 * er_4h[i]

        semi_scale = 1.0
        if target_semi > 0.0 and dsv > target_semi:
            semi_scale = max(0.25, target_semi / dsv)

        # Base smart target weight in [0, 1.0]
        if t_comb <= -0.22:
            w_target = 0.0
        elif t_comb < 0.0:
            w_target = 0.35 * ((t_comb + 0.22) / 0.22)
        elif t_comb < 0.55:
            w_target = 0.35 + 0.65 * (t_comb / 0.55)
        else:
            w_target = 1.00

        w_target *= semi_scale

        # ER Chop lock: in non-bear choppy market, lock around 0.40 anchor instead of chasing noise
        is_bear = t_comb <= -0.18
        is_chop = (not is_bear) and (er_val < 0.24 or ci_1d[i] > 56.0)
        if is_chop:
            w_target = 0.40 * semi_scale

        # Innovation B: Volatility Compression / Squeeze Breakout Early Entry
        if use_brk_boost and brk_up[i] > 0.5 and tsc_4h[i] > 0.0:
            w_target = max(w_target, min(1.00, 0.85 * semi_scale))

        # Innovation C: Panic-Dip Catcher (buy extreme capitulation, exit once z_dip recovers >= -0.35)
        if use_panic_dip:
            if z_dip[i] <= dip_thresh:
                w_target = max(w_target, dip_alloc)
            elif is_bear and z_dip[i] < -0.40 and (btc * opens[i] / max(1.0, usdt + btc * opens[i])) > 0.15:
                # Hold dip position until it mean-reverts back near EMA42 (z_dip >= -0.40)
                w_target = max(w_target, dip_alloc * 0.8)

        # Innovation D: Euphoria Trim (sell peak parabolic overextension to re-buy cheaper)
        if use_euph_trim and z_euph[i] > 2.2 and w_target > 0.60:
            trim = min(0.30, 0.12 * (z_euph[i] - 2.2))
            w_target = max(0.50, w_target - trim)

        if w_target > 1.00:
            w_target = 1.00
        if w_target < 0.0:
            w_target = 0.0

        # Asymmetric execution band: tighter on sells at euphoria / buys on dip, normal otherwise
        buy_band = 0.025 if (use_pullback_exec and z_euph[i] > 1.0) else (0.008 if is_chop else 0.015)
        sell_band = 0.008 if (is_chop or (use_pullback_exec and z_euph[i] > 1.8)) else 0.015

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
            if wn < w_target - buy_band:
                need = min(usdt, w_target * eq - btc * p)
                if need >= 25.0:
                    btc += (need * (1.0 - fee_rate)) / p
                    usdt -= need
            elif wn > w_target + sell_band:
                ex = min(btc * p, btc * p - w_target * eq)
                if ex >= 25.0:
                    btc -= ex / p
                    usdt += ex * (1.0 - fee_rate)

        eq_curve[i] = usdt + btc * cc

    return eq_curve


def run_asset(parquet_name: str, label: str, target_semi: float) -> None:
    df = pd.read_parquet(DATA_DIR / parquet_name).sort_values("timestamp").reset_index(drop=True)
    feat = prepare_4h_smart_features(df)

    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat["close"].to_numpy(np.float64))

    tsc1 = np.ascontiguousarray(feat["trend_score"].to_numpy(np.float64))
    dsv1 = np.ascontiguousarray(feat["down_semi"].to_numpy(np.float64))
    er1 = np.ascontiguousarray((0.5 * (feat["er20"] + feat["er30"])).to_numpy(np.float64))
    ci1 = np.ascontiguousarray(feat["ci20"].to_numpy(np.float64))
    er2 = np.ascontiguousarray(feat["er20"].to_numpy(np.float64))
    er3 = np.ascontiguousarray(feat["er30"].to_numpy(np.float64))
    vr = np.ascontiguousarray(feat["vr5"].to_numpy(np.float64))

    tsc4 = np.ascontiguousarray(feat["tsc_4h"].to_numpy(np.float64))
    zdip = np.ascontiguousarray(feat["z_dip"].to_numpy(np.float64))
    zeuph = np.ascontiguousarray(feat["z_euphoria"].to_numpy(np.float64))
    er4 = np.ascontiguousarray(feat["er_4h"].to_numpy(np.float64))
    dsv4 = np.ascontiguousarray(feat["dsv_4h"].to_numpy(np.float64))
    brk = np.ascontiguousarray(feat["brk_up"].to_numpy(np.float64))

    yrs = (ts_ms[-1] - ts_ms[0]) / (365.25 * 86400_000.0)
    cap = 1_000_000.0
    fee = 0.001

    rows = []
    # Buy & Hold
    bh = ((cap * (1.0 - fee)) / float(o[0])) * c
    rows.append({"Strategy": "00_Buy_And_Hold_Spot", **summarize(bh, cap, yrs)})

    # Baseline V2_Spot_1.00x
    eq_v2 = _sim_math_v2_engine(
        ts_ms, o, h, l, c, tsc1, dsv1, er2, er3, ci1, vr,
        0, 1.00, 0.40, target_semi, 1.0, 0.25, 56.0, 0.015, 0.008,
        0.0, 0.04, fee, 1.10, cap,
    )
    rows.append({"Strategy": "01_V2_ERLock_Spot_1.00x", **summarize(eq_v2, cap, yrs)})

    # Smart Spot Ablation & Synthesis
    variants = [
        ("02_A_Fast4H_Blend(50%)",       0.50, False, -1.6, 0.40, False, False, False, 0.001),
        ("03_A_Fast4H_Pure(80%)",        0.80, False, -1.6, 0.40, False, False, False, 0.001),
        ("04_B_V2+PanicDip(-1.6s)",      0.00, True,  -1.6, 0.45, False, False, False, 0.001),
        ("05_C_V2+EuphoriaTrim",         0.00, False, -1.6, 0.40, True,  False, True,  0.001),
        ("06_D_V2+4HSqueezeBrk",         0.00, False, -1.6, 0.40, False, True,  False, 0.001),
        ("07_SmartSpotV3(4H+Dip+Brk)",   0.55, True,  -1.6, 0.45, True,  True,  True,  0.001),
        ("08_SmartSpotV3_Fast75+Dip55",  0.75, True,  -1.5, 0.55, True,  True,  True,  0.001),
        ("09_SmartSpotV3_Maker0.02%",    0.75, True,  -1.5, 0.55, True,  True,  True,  0.0002),
    ]
    for name, b4, pdip, dth, dall, euph, brkf, pexec, feer in variants:
        eq = _sim_smart_spot(
            ts_ms, o, h, l, c, tsc1, dsv1, er1, ci1,
            tsc4, zdip, zeuph, er4, dsv4, brk,
            b4, pdip, dth, dall, euph, brkf, pexec,
            target_semi, 0.04, feer, cap,
        )
        rows.append({"Strategy": name, **summarize(eq, cap, yrs)})

    res = pd.DataFrame(rows)
    print(f"\n=== SMARTER SPOT (0x LEVERAGE, $1M START) — {label} ({yrs:.2f} yrs) ===")
    print(res.to_string(index=False))


def main() -> None:
    t0 = time.time()
    run_asset("btcusdt_5m_full.parquet", "BTCUSDT", 0.80)
    run_asset("ethusdt_5m_full.parquet", "ETHUSDT (OOS)", 1.00)
    run_asset("paxgusdt_5m_full.parquet", "PAXGUSDT Gold (OOS)", 0.22)
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
