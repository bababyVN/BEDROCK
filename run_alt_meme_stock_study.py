"""Cross-Asset Discovery Study: Altcoins (SOL, ADA, DOT), Memecoins (DOGE, PEPE), & US Stocks (SPY, QQQ, NVDA, TSLA).

Tests Universal Inf CVT AutoTune (and compares Buy&Hold, Pure 50/50, Trend+TSMOM Only, vs Full Inf CVT)
across 5m Binance klines (Altcoins & Memecoins) and 10y Yahoo 1D klines (US Equities).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

from data_loader import load_or_download_klines
from run_high_dd_alpha import summarize
from run_universal_autotune import prepare_universal_features

DATA_DIR = Path(__file__).resolve().parent / "data"


def fetch_yahoo_1d(ticker: str, range_str: str = "10y") -> pd.DataFrame:
    cache_path = DATA_DIR / f"{ticker.lower()}_1d_{range_str}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range={range_str}"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize()
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", None)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": adj if adj is not None else q["close"],
            "volume": q["volume"],
        }
    ).dropna()
    # Adjust open/high/low proportionally if adjclose used (handles splits + dividends cleanly!)
    if adj is not None:
        raw_c = pd.Series(q["close"], index=df.index).loc[df.index].astype(float)
        ratio = (df["close"].astype(float) / raw_c.replace(0.0, np.nan)).fillna(1.0)
        for col in ("open", "high", "low"):
            df[col] = df[col].astype(float) * ratio
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


@njit(cache=True)
def _sim_universal_flex(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    tsc: np.ndarray,
    tsm: np.ndarray,
    v20: np.ndarray,
    dsv: np.ndarray,
    dsv_b: np.ndarray,
    er2: np.ndarray,
    er3: np.ndarray,
    erb: np.ndarray,
    ci2: np.ndarray,
    vr: np.ndarray,
    vrs: np.ndarray,
    asym: np.ndarray,
    don: np.ndarray,
    mode: int,            # 0=Pure 50/50, 1=Trend+TSMOM ONLY (no brakes/shannon), 2=Universal Inf CVT FULL
    trading_days_yr: float,
    candles_yr: float,
    fee: float,
    earn_apy: float,
    cap: float,
):
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    epc = earn_apy / candles_yr
    sqrt_td = math.sqrt(trading_days_yr)

    for i in range(n):
        if earn_apy > 0.0 and usdt > 0.0:
            usdt += usdt * epc

        if mode == 0:
            tw = 0.50
            eb = min(0.008, max(0.0015, 0.10 * v20[i]))
        else:
            don_sig = 2.0 * (don[i] - 0.5)
            te = 0.70 * tsc[i] + 0.30 * (0.70 * tsm[i] + 0.30 * don_sig)
            pers = min(1.0, max(0.0, (vrs[i] - 0.80) / 0.50))
            p_u = 1.0 - 0.40 * pers
            bf = 1.0 / (1.0 + math.exp(-(10.0 + 3.0 * pers) * (te + 0.16)))
            wt = 0.0 if te <= -0.16 else ((min(1.0, max(0.0, (te + 0.16) / 0.68)) ** p_u) * bf)

            if mode == 1:
                tw = wt
                eb = 0.020
            else:
                ev = 0.5 * (er2[i] + er3[i])
                er_lo = max(0.10, erb[i] - 0.14)
                pl = (
                    0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
                    + 0.35 * min(1.0, max(0.0, (61.0 - ci2[i]) / 16.0))
                    + 0.15 * min(1.0, max(0.0, (vr[i] - 0.70) / 0.60))
                )
                ann_vol = v20[i] * sqrt_td
                vpe = min(1.0, max(0.0, (ann_vol - 0.18) / 0.25))
                wchop = (vpe * 0.50 + (1.0 - vpe) * wt) * bf
                tw = pl * wt + (1.0 - pl) * wchop

                dsv_a = dsv[i] * sqrt_td
                dyn_t = 1.35 * dsv_b[i]
                sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
                sd = 1.0 / (1.0 + 0.75 * max(0.0, asym[i] - 1.15) * max(0.0, 0.55 - don[i]) / 0.55)
                tw = min(1.0, max(0.0, tw * sc * sd))

                bc = min(0.008, max(0.0015, 0.10 * v20[i]))
                eb = bc + pl * (0.020 - bc)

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
                break
            wn = (qty * p) / eq
            if wn > tw + eb:
                ex = min(qty * p, qty * p - tw * eq)
                if ex >= 25.0:
                    qty -= ex / p
                    usdt += ex * (1.0 - fee)
            elif wn < tw - eb:
                nd = min(usdt, tw * eq - qty * p)
                if nd >= 25.0:
                    qty += (nd * (1.0 - fee)) / p
                    usdt -= nd
        eq_c[i] = usdt + qty * cc
    return eq_c


def evaluate_df(raw: pd.DataFrame, label: str, trading_days_yr: float, candles_yr: float, fee: float) -> list[dict]:
    feat = prepare_universal_features(raw)
    o = feat["open"].to_numpy(float); h = feat["high"].to_numpy(float)
    l = feat["low"].to_numpy(float); c = feat["close"].to_numpy(float)
    tsc = feat["trend_score"].to_numpy(float); tsm = feat["tsmom"].to_numpy(float); v20 = feat["vol20_d"].to_numpy(float)
    dsv = feat["down_semi"].to_numpy(float); dsv_b = feat["dsv_base_ann"].to_numpy(float)
    er2 = feat["er20"].to_numpy(float); er3 = feat["er30"].to_numpy(float); erb = feat["er_base"].to_numpy(float)
    ci2 = feat["ci20"].to_numpy(float); vr = feat["vr5"].to_numpy(float); vrs = feat["vr_slow"].to_numpy(float)
    asym = feat["asym_ratio"].to_numpy(float); don = feat["don_pos"].to_numpy(float)
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    cap = 1_000_000.0

    bh = ((cap * (1.0 - fee)) / float(o[0])) * c
    e50 = _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0, trading_days_yr, candles_yr, fee, 0.04, cap)
    etr = _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 1, trading_days_yr, candles_yr, fee, 0.04, cap)
    ecv = _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 2, trading_days_yr, candles_yr, fee, 0.04, cap)

    sb, s50, strd, scv = [summarize(x, cap, yrs) for x in (bh, e50, etr, ecv)]
    return {
        "Asset": label,
        "Yrs": round(yrs, 2),
        "Hold_Mult": sb["Mult"],
        "Hold_CAGR": sb["CAGR%"],
        "Hold_DD": sb["MaxDD%"],
        "5050_Mult": s50["Mult"],
        "5050_DD": s50["MaxDD%"],
        "Trend_Mult": strd["Mult"],
        "Trend_DD": strd["MaxDD%"],
        "InfCVT_Mult": scv["Mult"],
        "InfCVT_CAGR": scv["CAGR%"],
        "InfCVT_AvgDD": scv["AvgDD%"],
        "InfCVT_MaxDD": scv["MaxDD%"],
        "InfCVT_Calmar": scv["Calmar"],
    }


def main() -> None:
    t0 = time.time()
    results = []

    crypto_list = [
        ("SOLUSDT", "SOL (Mega Alt)", "2020-08", "2026-11"),
        ("ADAUSDT", "ADA (Old Alt)", "2018-04", "2026-11"),
        ("DOTUSDT", "DOT (Bear Alt -90%)", "2020-08", "2026-11"),
        ("DOGEUSDT", "DOGE (OG Meme)", "2019-07", "2026-11"),
        ("PEPEUSDT", "PEPE (New Meme)", "2023-05", "2026-11"),
    ]
    for sym, lbl, sm, em in crypto_list:
        print(f"Loading/downloading {sym} 5m...")
        df = load_or_download_klines(symbol=sym, interval="5m", start_month=sm, end_month=em, cache_dir=DATA_DIR, cache_format="parquet", max_workers=12)
        results.append(evaluate_df(df, lbl, 365.0, 365.0 * 288.0, 0.0002))

    for ticker, lbl in [("SPY", "SPY (S&P 500)"), ("QQQ", "QQQ (Nasdaq100)"), ("NVDA", "NVDA (AI Stock)"), ("TSLA", "TSLA (Meme Stock)")]:
        print(f"Loading/downloading {ticker} 1D...")
        df = fetch_yahoo_1d(ticker, "10y")
        results.append(evaluate_df(df, lbl, 252.0, 252.0, 0.0002))

    res_df = pd.DataFrame(results)
    print("\n=== CROSS-ASSET DISCOVERY: ALTCOINS, MEMECOINS & US STOCKS ($1M START, 0x SPOT, Universal Inf CVT) ===")
    print(res_df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
