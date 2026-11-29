"""Market Data Loaders, Topology Transformations (P, 1/P, Mountain, Valley), and Metrics."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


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
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
        except Exception as exc:
            print(f"  [WARN] Failed to fetch {ticker}: {exc}")
            return None

    for col in ("open", "high", "low", "close"):
        df = df[df[col] > 0.0]
    df["volume"] = df["volume"].fillna(1.0).clip(lower=0.0)
    df = df.sort_values("timestamp").reset_index(drop=True)
    if len(df) < 300:
        return None
    return df


def fetch_yahoo_robust(ticker: str, range_str: str = "10y") -> pd.DataFrame | None:
    df = fetch_yahoo_safe(ticker, range_str)
    if df is not None:
        return df
    safe_name = ticker.lower().replace("=", "_")
    cache_path = DATA_DIR / f"{safe_name}_1d_{range_str}.parquet"
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range={range_str}"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        res = r.json()["chart"]["result"][0]
        ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize()
        q = res["indicators"]["quote"][0]
        n = min(len(ts), len(q["open"]), len(q["high"]), len(q["low"]), len(q["close"]))
        df2 = pd.DataFrame({
            "timestamp": ts[:n],
            "open": q["open"][:n], "high": q["high"][:n], "low": q["low"][:n], "close": q["close"][:n],
            "volume": (q["volume"][:n] if q.get("volume") is not None else np.ones(n)),
        }).dropna()
        for col in ("open", "high", "low", "close"):
            df2 = df2[df2[col] > 0.0]
        df2 = df2.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if len(df2) >= 300:
            df2.to_parquet(cache_path, index=False)
            return df2
    except Exception:
        pass
    return None


def fetch_cs2_skin_1d(filename: str, alias: str) -> pd.DataFrame | None:
    cache_path = DATA_DIR / f"cs2_{alias.lower()}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    url = f"https://raw.githubusercontent.com/Sapphirine/202412-22-CSGO-Skin-Price-Predictor/main/csgo_market_data/prices/{filename}"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        raw = pd.read_csv(pd.io.common.StringIO(r.text))
        raw["timestamp"] = pd.to_datetime(raw["date"], utc=True)
        raw = raw[raw["price"] > 0.0].sort_values("timestamp")
        d = raw.set_index("timestamp").resample("1D").agg({"price": ["first", "max", "min", "last"], "volume": "sum"})
        d.columns = ["open", "high", "low", "close", "volume"]
        d = d.dropna(subset=["close"]).ffill().reset_index()
        d = d[(d["open"] > 0.0) & (d["close"] > 0.0)].sort_values("timestamp").reset_index(drop=True)
        if len(d) < 350:
            return None
        d.to_parquet(cache_path, index=False)
        return d
    except Exception as exc:
        print(f"  [WARN] CS2 {alias}: {exc}")
        return None


def resample_to_1d(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"])
    if len(tmp) <= tmp["timestamp"].dt.normalize().nunique() * 2:
        out = tmp[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        out["timestamp"] = out["timestamp"].dt.normalize()
        return out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    d = (
        tmp.set_index("timestamp")
        .resample("1D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    return d[["timestamp", "open", "high", "low", "close", "volume"]]


def invert_ohlcv(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Reciprocal 1/P mirror topology anchored at initial close P_0."""
    inv = sub_df.copy()
    p0 = float(sub_df["close"].iloc[0])
    c2 = p0 * p0
    inv["open"] = c2 / sub_df["open"]
    inv["close"] = c2 / sub_df["close"]
    inv["high"] = c2 / sub_df["low"]
    inv["low"] = c2 / sub_df["high"]
    return inv


def stitch_mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Mountain topology (P -> 1/P): real leg followed by exact reciprocal crash leg anchored on open[0]."""
    p_end = float(df["close"].iloc[-1])
    p_start = float(df["open"].iloc[0])
    c_stitch = p_end * p_start
    dt_step = df["timestamp"].iloc[1] - df["timestamp"].iloc[0]
    inv = df.copy()
    inv["timestamp"] = df["timestamp"] + (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) + dt_step
    inv["open"] = c_stitch / df["open"]
    inv["close"] = c_stitch / df["close"]
    inv["high"] = c_stitch / df["low"]
    inv["low"] = c_stitch / df["high"]
    return pd.concat([df, inv], ignore_index=True)


def make_valley_mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Valley topology (1/P -> P): crash leg first followed by exact reciprocal recovery leg."""
    p_start = float(df["open"].iloc[0])
    p_end = float(df["close"].iloc[-1])
    c_stitch = p_start * p_end
    inv = df.copy()
    inv["open"] = c_stitch / df["open"].to_numpy(float)
    inv["close"] = c_stitch / df["close"].to_numpy(float)
    inv["high"] = c_stitch / df["low"].to_numpy(float)
    inv["low"] = c_stitch / df["high"].to_numpy(float)
    df2 = df.copy()
    span = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0] + pd.Timedelta(days=1)
    df2["timestamp"] = df["timestamp"] + span
    out = pd.concat([inv, df2], ignore_index=True)
    return out[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def transform_gold_for_topology(df_prim: pd.DataFrame, gold_df: pd.DataFrame, tp_name: str) -> pd.DataFrame:
    """Apply matched topological transform to the Gold reserve across P, 1/P, Mountain, and Valley.

    Prevents un-inverted bull Gold from biasing inverted (1/P) or cycle (Mtn/Val) tests,
    while guaranteeing strictly non-overlapping monotone timestamps for Mountain/Valley legs.
    """
    if tp_name.startswith("1.") or tp_name == "P_Real":
        return gold_df
    g0 = gold_df.copy()
    g0["timestamp"] = pd.to_datetime(g0["timestamp"], utc=True)
    if tp_name.startswith("2.") or tp_name == "1/P_Inv":
        return invert_ohlcv(g0)
    t_p0 = pd.to_datetime(df_prim["timestamp"].iloc[0], utc=True)
    t_p1 = pd.to_datetime(df_prim["timestamp"].iloc[-1], utc=True)
    dt_step = pd.to_datetime(df_prim["timestamp"].iloc[1], utc=True) - t_p0
    span = (t_p1 - t_p0) + dt_step
    g_inv = invert_ohlcv(g0)
    if tp_name.startswith("3.") or "Mtn" in tp_name or "Mountain" in tp_name:
        leg1 = g0[g0["timestamp"] <= t_p1].copy()
        leg2 = g_inv[g_inv["timestamp"] >= t_p0].copy()
        leg2["timestamp"] = leg2["timestamp"] + span
        leg2 = leg2[leg2["timestamp"] > t_p1]
        return pd.concat([leg1, leg2], ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    # Valley (1/P -> P)
    leg1 = g_inv[g_inv["timestamp"] <= t_p1].copy()
    leg2 = g0[g0["timestamp"] >= t_p0].copy()
    leg2["timestamp"] = leg2["timestamp"] + span
    leg2 = leg2[leg2["timestamp"] > t_p1]
    return pd.concat([leg1, leg2], ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def full_stats(curve: np.ndarray, cap: float, yrs: float, cpd: float = 1.0, tdy: float = 365.0) -> dict:
    final_v = float(curve[-1])
    mult = final_v / cap
    net_pct = (mult - 1.0) * 100.0
    cagr = ((max(1e-9, mult)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    peak = np.maximum.accumulate(curve)
    dd = np.maximum(0.0, (peak - curve) / np.maximum(peak, 1e-9))
    max_dd = float(np.max(dd) * 100.0)
    avg_dd = float(np.mean(dd) * 100.0)
    calmar = net_pct / max(max_dd, 1e-6)

    step = max(1, int(round(cpd)))
    d_eq = curve[::step]
    if len(d_eq) >= 5:
        r_d = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(r_d))
        down = np.minimum(0.0, r_d)
        ds = float(np.sqrt(np.mean(down * down)))
        mu_d = float(np.mean(r_d))
        sharpe = (mu_d / sd * math.sqrt(tdy)) if sd > 1e-12 else 0.0
        sortino = (mu_d / ds * math.sqrt(tdy)) if ds > 1e-12 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    return {
        "Mult": mult,
        "FinalM": final_v / 1e6,
        "Net%": net_pct,
        "CAGR%": cagr,
        "AvgDD%": avg_dd,
        "MaxDD%": max_dd,
        "Calmar": calmar,
        "Sharpe": sharpe,
        "Sortino": sortino,
    }


def load_all_49_assets() -> tuple[list[tuple[str, pd.DataFrame, str, float]], pd.DataFrame]:
    """Load the complete 49-asset multi-class 1D benchmark universe + PAXG Gold reserve."""
    universe: list[tuple[str, pd.DataFrame, str, float]] = []
    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"), ("ethusdt", "ETH", "Crypto"), ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"), ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"), ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        universe.append((key, resample_to_1d(pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet")), cat, 365.0))

    for tk, cat, tdy in [
        ("XRP-USD", "Crypto", 365.0), ("BNB-USD", "Crypto", 365.0), ("AVAX-USD", "Crypto", 365.0), ("LINK-USD", "Crypto", 365.0),
        ("SHIB-USD", "Meme", 365.0), ("FLOKI-USD", "Meme", 365.0), ("BONK-USD", "Meme", 365.0), ("WIF-USD", "Meme", 365.0),
        ("SPY", "Index", 252.0), ("QQQ", "Index", 252.0), ("IWM", "Index", 252.0),
        ("TLT", "Bond", 252.0), ("SLV", "Commodity", 252.0), ("USO", "Commodity", 252.0),
        ("NVDA", "Stock", 252.0), ("TSLA", "Stock", 252.0), ("AAPL", "Stock", 252.0),
        ("MSFT", "Stock", 252.0), ("META", "Stock", 252.0), ("BABA", "Stock", 252.0),
        ("PLUG", "PennyStock", 252.0), ("LCID", "PennyStock", 252.0), ("NIO", "PennyStock", 252.0),
        ("AMC", "PennyStock", 252.0), ("SNDL", "PennyStock", 252.0), ("SOFI", "PennyStock", 252.0),
        ("RIOT", "PennyStock", 252.0), ("MARA", "PennyStock", 252.0), ("GME", "PennyStock", 252.0),
        ("APE-USD", "NFT_Web3", 365.0), ("BLUR-USD", "NFT_Web3", 365.0), ("AXS-USD", "NFT_Web3", 365.0),
        ("SAND-USD", "NFT_Web3", 365.0), ("MANA-USD", "NFT_Web3", 365.0), ("RBLX", "NFT_Web3", 252.0), ("TTWO", "NFT_Web3", 252.0),
    ]:
        df = fetch_yahoo_robust(tk, "10y")
        if df is not None:
            universe.append((tk.replace("-USD", ""), resample_to_1d(df), cat, tdy))

    for fname, alias in [
        ("AK-47__Redline_(Field-Tested).csv", "CS2_AK_Redline"),
        ("AK-47__Asiimov_(Field-Tested).csv", "CS2_AK_Asiimov"),
        ("AWP__Fever_Dream_(Factory_New).csv", "CS2_AWP_Fever"),
        ("Glove_Case.csv", "CS2_GloveCase"),
        ("2020_RMR_Legends.csv", "CS2_RMR2020"),
    ]:
        df = fetch_cs2_skin_1d(fname, alias)
        if df is not None:
            universe.append((alias, df, "CS2_Skin", 365.0))

    gold_df = [u[1] for u in universe if u[0] == "PAXG"][0]
    return universe, gold_df
