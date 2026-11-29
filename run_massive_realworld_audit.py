"""Massive Real-World & Mirror Audit (~72 Benchmarks) — PnL, Win/Loss, AvgDD, MaxDD & Market-Wide Averages.

Tests 100% causal (shift(1)), ZERO-asset-label Spot strategies (0x leverage, 0.02% fee, 4% Earn APY, $1M start):
  1) Hold       : Buy & Hold
  2) v2_Base    : Grand Unified Inf CVT v2
  3) U1_Smooth  : Lean-verified Cubic-Hermite Lipschitz-2 + Schmitt Hysteresis
  4) U123_Clean : U1 + Jump-HJB BPV/Kalman + BOCPD + IR weights

Universe (Normal + Inverted 1/P Mirror + Stitched 2x Mirror for EVERY asset):
  - 8x 5m Crypto/Gold: BTC, ETH, SOL, ADA, DOT, DOGE, PEPE, PAXG
  - 16x 10y 1D Global Assets: SPY, QQQ, IWM, TLT, SLV, USO, EURUSD=X, JPY=X,
                              NVDA, TSLA, AAPL, MSFT, META, BABA, XOM, COIN
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from run_all_mirrors_unified import stitch_mirror
from run_grand_unified_cvt import _sim_grand_unified
from run_math_bounds_and_5upgrades import _sim_math_upgrade, prepare_u5_features
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


def fetch_yahoo_safe(ticker: str, range_str: str = "10y") -> pd.DataFrame | None:
    safe_name = ticker.lower().replace("=", "_")
    cache_path = DATA_DIR / f"{safe_name}_1d_{range_str}.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
    else:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range={range_str}"
        try:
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
                    "volume": q["volume"] if q.get("volume") is not None else np.ones(len(ts)),
                }
            ).dropna()
            if adj is not None:
                raw_c = pd.Series(q["close"], index=df.index).loc[df.index].astype(float)
                ratio = (df["close"].astype(float) / raw_c.replace(0.0, np.nan)).fillna(1.0)
                for col in ("open", "high", "low"):
                    df[col] = df[col].astype(float) * ratio
            df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            df.to_parquet(cache_path, index=False)
        except Exception as exc:
            print(f"  [WARN] Failed to fetch {ticker}: {exc}")
            return None

    # Clean non-positive rows if any (needed for valid 1/P inversion)
    for col in ("open", "high", "low", "close"):
        df = df[df[col] > 0.0]
    df["volume"] = df["volume"].fillna(1.0).clip(lower=0.0)
    df = df.sort_values("timestamp").reset_index(drop=True)
    if len(df) < 300:
        return None
    return df


def full_stats(curve: np.ndarray, cap: float, yrs: float) -> dict:
    final_v = float(curve[-1])
    mult = final_v / cap
    net_pct = (mult - 1.0) * 100.0
    cagr = ((max(1e-9, mult)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    peak = np.maximum.accumulate(curve)
    dd = np.maximum(0.0, (peak - curve) / np.maximum(peak, 1e-9))
    max_dd = float(np.max(dd) * 100.0)
    avg_dd = float(np.mean(dd) * 100.0)
    calmar = net_pct / max(max_dd, 1e-6)
    return {
        "Mult": mult,
        "FinalM": final_v / 1e6,
        "Net%": net_pct,
        "CAGR%": cagr,
        "AvgDD%": avg_dd,
        "MaxDD%": max_dd,
        "Calmar": calmar,
    }


def main() -> None:
    t0 = time.time()
    raw_assets: list[tuple[str, str, pd.DataFrame, float, float]] = []

    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"),
        ("ethusdt", "ETH", "Crypto"),
        ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"),
        ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"),
        ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
        raw_assets.append((key, cat, df, 365.0, 365.0 * 288.0))

    yahoo_list = [
        ("SPY", "Index"),
        ("QQQ", "Index"),
        ("IWM", "Index"),
        ("TLT", "Bond"),
        ("SLV", "Commodity"),
        ("USO", "Commodity"),
        ("EURUSD=X", "Forex"),
        ("JPY=X", "Forex"),
        ("NVDA", "Stock"),
        ("TSLA", "Stock"),
        ("AAPL", "Stock"),
        ("MSFT", "Stock"),
        ("META", "Stock"),
        ("BABA", "Stock"),
        ("XOM", "Stock"),
        ("COIN", "Stock"),
    ]
    for ticker, cat in yahoo_list:
        df = fetch_yahoo_safe(ticker, "10y")
        if df is not None:
            tdy = 365.0 if "=X" in ticker else 252.0
            raw_assets.append((ticker.replace("=X", ""), cat, df, tdy, tdy))

    print(f"Loaded {len(raw_assets)} distinct real assets -> testing x3 (Normal + 1/P + Stitch2x) = {len(raw_assets)*3} benchmarks...")

    cap = 1_000_000.0
    fee = 0.0002

    records: list[dict] = []

    for key, cat, df_orig, tdy, cy in raw_assets:
        variants = [
            ("Normal", key, df_orig),
            ("Inv_1/P", f"{key}_Inv", invert_ohlcv(df_orig)),
            ("Stitch_2x", f"{key}_St2x", stitch_mirror(df_orig)),
        ]
        for vtype, lbl, df in variants:
            feat = prepare_u5_features(df, tdy)
            ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
            o = feat["open"].to_numpy(float)
            h = feat["high"].to_numpy(float)
            l = feat["low"].to_numpy(float)
            c = feat["close"].to_numpy(float)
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
                feat["ir_trend"].to_numpy(float), feat["kelly_tilt"].to_numpy(float),
            )
            eu1 = _sim_math_upgrade(*args, 1, tdy, cy, fee, cap)
            eu123 = _sim_math_upgrade(*args, 7, tdy, cy, fee, cap)

            sb = full_stats(bh, cap, yrs)
            sv2 = full_stats(e0, cap, yrs)
            su1 = full_stats(eu1, cap, yrs)
            su123 = full_stats(eu123, cap, yrs)

            records.append(
                {
                    "Variant": vtype,
                    "Cat": cat,
                    "Asset": lbl,
                    "Yrs": round(yrs, 2),
                    "sb": sb,
                    "sv2": sv2,
                    "su1": su1,
                    "su123": su123,
                }
            )

    def fmt_table(sub: list[dict], title: str) -> None:
        print(f"\n=== {title} ($1.00M Start | 0x Spot | 0.02% Fee | 4% Cash Earn) ===")
        trows = []
        for r in sub:
            sb, sv2, su1, su123 = r["sb"], r["sv2"], r["su1"], r["su123"]
            trows.append(
                {
                    "Asset": r["Asset"],
                    "Cat": r["Cat"],
                    "Yrs": r["Yrs"],
                    "Hold_$M (CAGR/DD)": f"${sb['FinalM']:.2f}M ({sb['CAGR%']:+.1f}%/{sb['MaxDD%']:.0f}%)",
                    "v2_$M (CAGR/Avg/Max)": f"${sv2['FinalM']:.2f}M ({sv2['CAGR%']:+.1f}%/{sv2['AvgDD%']:.0f}%/{sv2['MaxDD%']:.0f}%)",
                    "U1_$M (CAGR/Avg/Max)": f"${su1['FinalM']:.2f}M ({su1['CAGR%']:+.1f}%/{su1['AvgDD%']:.0f}%/{su1['MaxDD%']:.0f}%)",
                    "U123_$M (CAGR/Avg/Max)": f"${su123['FinalM']:.2f}M ({su123['CAGR%']:+.1f}%/{su123['AvgDD%']:.0f}%/{su123['MaxDD%']:.0f}%)",
                }
            )
        print(pd.DataFrame(trows).to_string(index=False))

    for vt, title in [
        ("Normal", "TABLE 1: REAL MARKETS (NORMAL)"),
        ("Inv_1/P", "TABLE 2: INVERTED MIRRORS (1/P BEAR TESTS)"),
        ("Stitch_2x", "TABLE 3: FULL-CYCLE STITCHED MIRRORS (2x P -> 1/P)"),
    ]:
        fmt_table([r for r in records if r["Variant"] == vt], title)

    # Grand Aggregate Table across subsets
    def summarize_group(sub: list[dict], gname: str) -> list[dict]:
        n = len(sub)
        out = []
        for mkey, mname in [("sb", "Hold"), ("sv2", "v2_Base"), ("su1", "U1_Smooth"), ("su123", "U123_Clean")]:
            mults = np.array([max(1e-9, r[mkey]["Mult"]) for r in sub])
            cagrs = np.array([r[mkey]["CAGR%"] for r in sub])
            avgdds = np.array([r[mkey]["AvgDD%"] for r in sub])
            maxdds = np.array([r[mkey]["MaxDD%"] for r in sub])
            calms = np.array([r[mkey]["Calmar"] for r in sub])
            losses = int(np.sum(mults < 1.0))
            beat_hold = int(np.sum([r[mkey]["Mult"] > r["sb"]["Mult"] for r in sub]))
            beat_v2 = int(np.sum([r[mkey]["Mult"] > r["sv2"]["Mult"] for r in sub]))
            geo_mult = float(np.exp(np.mean(np.log(mults))))
            med_mult = float(np.median(mults))
            mean_mult = float(np.mean(mults))
            out.append(
                {
                    "Group(N)": f"{gname} ({n})",
                    "Model": mname,
                    "GeoMean_Mult": f"{geo_mult:.2f}x",
                    "Median_Mult": f"{med_mult:.2f}x",
                    "ArithMean": f"{mean_mult:.2f}x",
                    "Mean_CAGR%": f"{np.mean(cagrs):+.2f}%",
                    "Mean_AvgDD%": f"{np.mean(avgdds):.1f}%",
                    "Mean_MaxDD%": f"{np.mean(maxdds):.1f}%",
                    "Med_Calmar": f"{np.median(calms):.2f}",
                    "Losing(<1x)": f"{losses}/{n}",
                    ">Hold": f"{beat_hold}/{n}",
                    ">v2_Base": f"{beat_v2}/{n}",
                }
            )
        return out

    agg_rows = []
    agg_rows.extend(summarize_group([r for r in records if r["Variant"] == "Normal"], "1.Normal_Real"))
    agg_rows.extend(summarize_group([r for r in records if r["Variant"] == "Inv_1/P"], "2.Inv_1/P"))
    agg_rows.extend(summarize_group([r for r in records if r["Variant"] == "Stitch_2x"], "3.Stitch_2x"))
    agg_rows.extend(summarize_group(records, "ALL_COMBINED"))

    print(f"\n=== TABLE 4: MARKET-WIDE GRAND AVERAGES ({len(records)} BENCHMARKS) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
