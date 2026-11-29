"""Volume Microstructure (5m CVD / OBV / VolConfirm) + Strict Walk-Forward Online ML Study.

Compares head-to-head on BTC, ETH, SOL, DOGE, and PAXG Gold (0x Spot, 100% Causal):
  1) Base Universal Inf CVT (Price-Only)
  2) Volume-Enhanced Inf CVT (adds 5m Signed Dollar-Flow CVD proxy + Volume-Weighted Trend + OBV Z-score)
  3) Pure Walk-Forward Ridge ML (expanding causal Ridge trained ONLY on past completed days, re-fit every 7d, predicting 5d vol-normalized forward return from 10 Price+Volume features) -> fed into Inf CVT!
  4) Hybrid (50% Rule Trend/Vol + 50% Walk-Forward ML) -> Inf CVT!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_alt_meme_stock_study import _sim_universal_flex
from run_high_dd_alpha import summarize
from run_universal_autotune import prepare_universal_features

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_volume_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal 5m-aggregated Volume Flow + Walk-Forward ML predictions."""
    feat = prepare_universal_features(df)

    # 1) Build 5m-derived Volume Microstructure aggregated to Daily
    tmp = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    # Signed 5m flow: CLV (Close Location Value) * dollar_volume -> captures intra-5m buying/selling pressure!
    hl = (tmp["high"] - tmp["low"]).replace(0.0, np.nan)
    clv = ((2.0 * tmp["close"] - tmp["high"] - tmp["low"]) / hl).fillna(0.0).clip(-1.0, 1.0)
    tmp["dollar_vol"] = tmp["close"] * tmp["volume"]
    tmp["signed_flow"] = clv * tmp["dollar_vol"]

    daily_v = (
        tmp.set_index("timestamp")
        .resample("1D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "dollar_vol": "sum", "signed_flow": "sum"})
        .dropna()
    )

    c = daily_v["close"]
    dv = daily_v["dollar_vol"].clip(lower=1.0)
    sf = daily_v["signed_flow"]
    log_ret = np.log(c / c.shift(1)).fillna(0.0)
    vol20 = log_ret.rolling(20, min_periods=5).std().fillna(0.025).clip(lower=0.004)

    # Feature V1: Normalized 14d Net Flow Ratio (sum signed_flow / sum dollar_vol) -> in [-1, 1]
    flow_14 = (sf.rolling(14, min_periods=3).sum() / dv.rolling(14, min_periods=3).sum()).fillna(0.0)
    flow_z = ((flow_14 - flow_14.rolling(90, min_periods=15).mean()) / flow_14.rolling(90, min_periods=15).std().clip(lower=0.02)).fillna(0.0).clip(-2.0, 2.0) / 2.0

    # Feature V2: Volume-Weighted Trend Confirmation (price up * relative volume ratio)
    vol_ma30 = dv.rolling(30, min_periods=5).mean().clip(lower=1.0)
    rel_vol = (dv / vol_ma30).clip(0.2, 4.0)
    ret5 = np.log(c / c.shift(5)).fillna(0.0) / (vol20 * math.sqrt(5.0))
    ret20 = np.log(c / c.shift(20)).fillna(0.0) / (vol20 * math.sqrt(20.0))
    vw_mom = ((np.sign(ret5) * np.minimum(np.abs(ret5), 2.0) * np.sqrt(rel_vol)).ewm(span=7, adjust=False).mean()).clip(-1.5, 1.5) / 1.5

    # Feature V3: OBV Momentum Z-score (21d vs 60d OBV)
    obv = (np.sign(c.diff().fillna(0.0)) * dv).cumsum()
    obv_diff = (obv - obv.rolling(30, min_periods=5).mean()) / (dv.rolling(30, min_periods=5).mean() * 5.0)
    obv_sig = obv_diff.fillna(0.0).clip(-1.5, 1.5) / 1.5

    # Daily aligned structural features (already computed in feat -> extract 1 value per day before shift!)
    # We compute daily versions cleanly on daily_v to guarantee ZERO leakage in ML training!
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma200 = c.rolling(200, min_periods=20).mean()
    z21 = ((c / ema21 - 1.0) / (2.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    z50 = ((c / ema50 - 1.0) / (3.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    z200 = ((c / sma200 - 1.0) / (5.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    slp = ((ema50 / sma200 - 1.0) / (4.0 * vol20.clip(lower=0.015))).clip(-1.0, 1.0)
    tsc_d = (0.30 * z21 + 0.25 * z50 + 0.25 * z200 + 0.20 * slp).fillna(0.0)

    m14 = (np.log(c / c.shift(14)) / (vol20 * math.sqrt(14.0))).clip(-1.5, 1.5)
    m30 = (np.log(c / c.shift(30)) / (vol20 * math.sqrt(30.0))).clip(-1.5, 1.5)
    m90 = (np.log(c / c.shift(90)) / (vol20 * math.sqrt(90.0))).clip(-1.5, 1.5)
    tsmom_d = ((0.35 * m14 + 0.40 * m30 + 0.25 * m90) / 1.2).fillna(0.0).clip(-1.0, 1.0)

    hi30 = daily_v["high"].rolling(30, min_periods=10).max()
    lo30 = daily_v["low"].rolling(30, min_periods=10).min()
    don_d = (2.0 * (((c - lo30) / (hi30 - lo30).replace(0.0, np.nan)).fillna(0.5) - 0.5)).clip(-1.0, 1.0)

    net20 = (c - c.shift(20)).abs()
    path20 = c.diff().abs().rolling(20, min_periods=5).sum()
    er_d = ((net20 / path20.replace(0.0, np.nan)).fillna(0.3) - 0.3).clip(-0.3, 0.7)

    neg_r = log_ret.clip(upper=0.0)
    pos_r = log_ret.clip(lower=0.0)
    asym_d = (np.sqrt((neg_r ** 2).rolling(14, min_periods=5).mean()) / np.sqrt((pos_r ** 2).rolling(14, min_periods=5).mean()).clip(lower=0.005) - 1.0).fillna(0.0).clip(-1.0, 2.0)

    # Feature Matrix X on day t (observed AFTER day t closes)
    X_df = pd.DataFrame(
        {
            "tsc": tsc_d,
            "tsmom": tsmom_d,
            "don": don_d,
            "ret5": ret5.fillna(0.0).clip(-2.0, 2.0),
            "flow_z": flow_z,
            "vw_mom": vw_mom,
            "obv_sig": obv_sig,
            "rel_vol": (np.log(rel_vol)).fillna(0.0).clip(-1.5, 1.5),
            "er": er_d,
            "asym": asym_d,
        },
        index=daily_v.index,
    ).fillna(0.0)
    X = X_df.to_numpy(dtype=np.float64)

    # Target y_t: STRICTLY 5-day forward vol-normalized return from day t+1..t+5 -> only known on day t+5!
    fwd5 = np.log(c.shift(-5) / c) / (vol20 * math.sqrt(5.0))
    y = fwd5.fillna(0.0).clip(-3.0, 3.0).to_numpy(dtype=np.float64)

    # STRICT CAUSAL WALK-FORWARD RIDGE REGRESSION:
    # To predict at end of day t (for trading day t+1), only train on rows j <= t - 6 (so y_j is 100% settled in the past!)
    n_d, p_f = X.shape
    ml_pred = np.zeros(n_d, dtype=np.float64)
    lam = 150.0  # Strong L2 regularization (quant standard against financial overfitting!)
    w_ml = np.zeros(p_f, dtype=np.float64)
    X_aug = np.column_stack([np.ones(n_d), X])  # intercept + features
    eye = np.eye(p_f + 1) * lam
    eye[0, 0] = 1.0  # light reg on intercept

    for t in range(180, n_d):
        # Refit weekly (every 7 days) using ONLY settled history [60 .. t-6]
        if (t - 180) % 7 == 0:
            end_tr = t - 5  # last settled target is at t-6
            if end_tr > 90:
                Xt = X_aug[30:end_tr]
                yt = y[30:end_tr]
                A = Xt.T @ Xt + eye
                b = Xt.T @ yt
                w_ml = np.linalg.solve(A, b)
        raw_p = float(X_aug[t] @ w_ml)
        # Scale predicted 5d z-score into [-1, 1] trend signal range
        ml_pred[t] = math.tanh(raw_p * 1.8)

    # Composite Volume Signal (non-ML clean formula) in [-1, 1]
    vol_sig = (0.40 * flow_z + 0.35 * vw_mom + 0.25 * obv_sig).clip(-1.0, 1.0)

    # SHIFT BY 1 COMPLETED DAY before mapping to 5m bars (ZERO LOOKAHEAD!)
    ind = pd.DataFrame(
        {
            "vol_sig": pd.Series(vol_sig, index=daily_v.index).shift(1).fillna(0.0),
            "ml_pred": pd.Series(ml_pred, index=daily_v.index).shift(1).fillna(0.0),
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()
    feat["vol_sig"] = mapped["vol_sig"].to_numpy(dtype=np.float64)
    feat["ml_pred"] = mapped["ml_pred"].to_numpy(dtype=np.float64)
    return feat


def run_asset_ml(sym: str, label: str) -> None:
    df = pd.read_parquet(DATA_DIR / f"{sym.lower()}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat = prepare_volume_ml_features(df)

    o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
    l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
    tsc = feat["trend_score"].to_numpy(float); tsm = feat["tsmom"].to_numpy(float); v20 = feat["vol20_d"].to_numpy(float)
    dsv = feat["down_semi"].to_numpy(float); dsv_b = feat["dsv_base_ann"].to_numpy(float)
    er2 = feat["er20"].to_numpy(float); er3 = feat["er30"].to_numpy(float); erb = feat["er_base"].to_numpy(float)
    ci2 = feat["ci20"].to_numpy(float); vr = feat["vr5"].to_numpy(float); vrs = feat["vr_slow"].to_numpy(float)
    asym = feat["asym_ratio"].to_numpy(float); don = feat["don_pos"].to_numpy(float)
    vsig = feat["vol_sig"].to_numpy(float); mlp = feat["ml_pred"].to_numpy(float)

    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    cap = 1_000_000.0
    bh = ((cap * 0.9998) / float(o[0])) * c

    # 1) Base Universal Inf CVT (Price Only: tsc + 30% tsmom)
    e_base = _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 2, 365.0, 365.0 * 288.0, 0.0002, 0.04, cap)

    # 2) Volume-Enhanced Signal: blend 70% TrendScore + 30% 5m-Volume Flow (passed via tsc with tsm blended!)
    tsc_vol = np.clip(0.75 * tsc + 0.25 * vsig, -1.0, 1.0)
    e_vol = _sim_universal_flex(o, h, l, c, tsc_vol, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 2, 365.0, 365.0 * 288.0, 0.0002, 0.04, cap)

    # 3) Pure Walk-Forward ML Signal replacing TrendScore + TSMOM!
    # Pass mlp for BOTH tsc and tsm so te = mlp!
    e_ml_only = _sim_universal_flex(o, h, l, c, mlp, mlp, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, np.full_like(don, 0.5), 2, 365.0, 365.0 * 288.0, 0.0002, 0.04, cap)

    # 4) Quant Hybrid: 60% Price+Vol Signal + 40% Walk-Forward ML!
    tsc_hyb = np.clip(0.55 * tsc + 0.15 * vsig + 0.30 * mlp, -1.0, 1.0)
    tsm_hyb = np.clip(0.70 * tsm + 0.30 * mlp, -1.0, 1.0)
    e_hyb = _sim_universal_flex(o, h, l, c, tsc_hyb, tsm_hyb, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 2, 365.0, 365.0 * 288.0, 0.0002, 0.04, cap)

    print(f"\n=== {label} ({yrs:.2f}y) ===")
    for nm, eq in [
        ("0_Buy_And_Hold", bh),
        ("1_Base_PriceOnly_InfCVT", e_base),
        ("2_Price + 5mVolumeFlow_InfCVT", e_vol),
        ("3_Pure_WalkForward_ML_InfCVT", e_ml_only),
        ("4_QuantHybrid(Price+Vol+WF_ML)", e_hyb),
    ]:
        s = summarize(eq, cap, yrs)
        print(f"  {nm:32s} | Mult={s['Mult']:6.2f}x | CAGR={s['CAGR%']:6.2f}% | AvgDD={s['AvgDD%']:5.2f}% | MaxDD={s['MaxDD%']:5.2f}% | Calmar={s['Calmar']:6.2f}")


def main() -> None:
    t0 = time.time()
    for sym, lbl in [
        ("btcusdt", "BTCUSDT"),
        ("ethusdt", "ETHUSDT"),
        ("solusdt", "SOLUSDT"),
        ("adausdt", "ADAUSDT (Old Alt -43%)"),
        ("dogeusdt", "DOGEUSDT (Meme)"),
        ("paxgusdt", "PAXGUSDT (Gold)"),
    ]:
        run_asset_ml(sym, lbl)
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
