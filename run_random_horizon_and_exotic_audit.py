"""Random Start/Stop (1 Month -> 100 Years) Stress Test + 51-Asset Exotic Universe Audit.

Stages:
  Stage 1: Random Start/Stop durations [30d .. 36,525d (100y)] on NORMAL real assets -> Bucketed & Overall stats
  Stage 2: Random Start/Stop durations [30d .. 36,525d (100y)] on INVERTED 1/P MIRRORS -> Bucketed & Overall stats
  Stage 3: COMBINED Random Start/Stop timelines mixing Real P & Mirror 1/P regimes [30d .. 100y]
  Stage 4: Full Category & Asset-by-Asset Audit across ALL ~51 Real Assets:
           Crypto Majors/Alts, Memecoins, Penny Stocks, Big Tech/Indices/Bonds/Commodities,
           NFT Tokens (APE, BLUR, AXS, SAND, MANA, RBLX), and CS2 Skins (0.02% & realistic 2.0% CSFloat fee!)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cvt_hk_engine import CVTHKConfig, run_cvt_backtest, run_cvt_rs_backtest
from run_massive_realworld_audit import fetch_yahoo_safe, full_stats
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"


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
        raw = raw.sort_values("timestamp")
        raw = raw[raw["price"] > 0.0]
        # Resample intraday/daily points cleanly to 1D OHLCV
        d = (
            raw.set_index("timestamp")
            .resample("1D")
            .agg({"price": ["first", "max", "min", "last"], "volume": "sum"})
        )
        d.columns = ["open", "high", "low", "close", "volume"]
        d = d.dropna(subset=["close"]).ffill().reset_index()
        # Fill occasional empty gap days smoothly via ffill on price if volume missing? Actually dropna then keep continuous daily grid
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
    return d


def build_random_timeline(
    rng: np.random.Generator,
    dfs: list[pd.DataFrame],
    target_days: int,
    allow_mirror_flip: bool = False,
) -> pd.DataFrame:
    """Create a 100% real-block timeline of length `target_days` (30d up to 36,525d = 100y).

    - If target_days <= chosen df length and not multi-asset stitch: slices an authentic contiguous real window!
    - If target_days > df length (or combined mode): stitches real 60..180d blocks scaled seamlessly
      so price ratios and intra-day OHLC structure remain 100% real without artificial gaps.
    """
    base_df = dfs[int(rng.integers(0, len(dfs)))]
    if allow_mirror_flip and rng.random() < 0.5:
        base_df = invert_ohlcv(base_df)

    n_avail = len(base_df)
    if (not allow_mirror_flip) and target_days <= n_avail:
        start = int(rng.integers(0, max(1, n_avail - target_days + 1)))
        return base_df.iloc[start : start + target_days].reset_index(drop=True)

    # Stitch continuous real market blocks of 60..180 days until target_days reached
    chunks = []
    cur_end_price = 100.0
    cur_ts = pd.Timestamp("2000-01-01", tz="UTC")
    collected = 0
    while collected < target_days:
        src = dfs[int(rng.integers(0, len(dfs)))] if allow_mirror_flip else base_df
        if allow_mirror_flip and rng.random() < 0.5:
            src = invert_ohlcv(src)
        ns = len(src)
        blk_len = int(min(ns, rng.integers(60, 181), target_days - collected))
        blk_len = max(20, blk_len)
        st = int(rng.integers(0, max(1, ns - blk_len + 1)))
        seg = src.iloc[st : st + blk_len][["open", "high", "low", "close", "volume"]].copy()
        first_o = float(seg["open"].iloc[0])
        scale = cur_end_price / max(1e-12, first_o)
        for col in ("open", "high", "low", "close"):
            seg[col] = seg[col].to_numpy(float) * scale
        seg["timestamp"] = pd.date_range(cur_ts, periods=len(seg), freq="1D", tz="UTC")
        cur_end_price = float(seg["close"].iloc[-1])
        cur_ts = seg["timestamp"].iloc[-1] + pd.Timedelta(days=1)
        chunks.append(seg)
        collected += len(seg)

    out = pd.concat(chunks, ignore_index=True).iloc[:target_days].reset_index(drop=True)
    return out[["timestamp", "open", "high", "low", "close", "volume"]]


def bucket_name(days: int) -> str:
    if days <= 95:
        return "1) 1-3 Months"
    if days <= 366:
        return "2) 3-12 Months"
    if days <= 1826:
        return "3) 1-5 Years"
    if days <= 7305:
        return "4) 5-20 Years"
    return "5) 20-100 Years"


def run_random_stage(
    stage_title: str,
    pool_dfs: list[tuple[str, pd.DataFrame, float]],
    paxg_1d: pd.DataFrame,
    n_trials: int,
    seed: int,
    allow_mirror_flip: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    # Generate synthetic 100y gold reserve pool cleanly from paxg_1d blocks so 100y RS tests have continuous Gold!
    gold_100y = build_random_timeline(np.random.default_rng(seed + 999), [paxg_1d], 36600, allow_mirror_flip=False)

    raw_dfs = [x[1] for x in pool_dfs]
    records = []
    cap = 1_000_000.0
    fee = 0.0002

    # Stratified log-uniform durations spanning 30 days (1m) to 36,525 days (100y)
    durs = np.unique(np.round(np.exp(np.linspace(math.log(30), math.log(36525), n_trials))).astype(int))
    rng.shuffle(durs)

    for dur in durs[:n_trials]:
        # Require at least 200d warmup BEFORE start when slicing sub-windows? Wait: simulate real bot start with warmup=0 or 120d prior!
        # build_random_timeline slices fresh window OR stitches; prepare_cvt_features works cleanly even from day 1 (min_periods=5/20).
        df = build_random_timeline(rng, raw_dfs, int(dur), allow_mirror_flip=allow_mirror_flip)
        yrs = max(1.0 / 12.0, len(df) / 365.0)
        bkt = bucket_name(int(dur))

        # Fast Gold Reserve slice matching df length
        g_slice = gold_100y.iloc[: len(df)].copy().reset_index(drop=True)
        g_slice["timestamp"] = df["timestamp"].values

        bh = ((cap * (1.0 - fee)) / float(df["open"].iloc[0])) * df["close"].to_numpy(float)
        s_hold = full_stats(bh, cap, yrs)

        cfg_h = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0)
        cfg_hk = CVTHKConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0)
        cfg_rs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0)

        rh = run_cvt_backtest(df, cfg_h, cap)
        rhk = run_cvt_backtest(df, cfg_hk, cap)
        rrs = run_cvt_rs_backtest(df, g_slice, cfg_rs, cap, reserve_trading_days_yr=365.0)

        records.append({
            "Bucket": bkt,
            "Days": int(dur),
            "hold_m": s_hold["Mult"], "hold_c": s_hold["CAGR%"], "hold_dd": s_hold["MaxDD%"],
            "h_m": rh.multiplier, "h_c": rh.cagr_pct, "h_dd": rh.max_dd_pct, "h_liq": rh.liquidated,
            "hk_m": rhk.multiplier, "hk_c": rhk.cagr_pct, "hk_dd": rhk.max_dd_pct, "hk_liq": rhk.liquidated,
            "rs_m": rrs.multiplier, "rs_c": rrs.cagr_pct, "rs_dd": rrs.max_dd_pct, "rs_liq": rrs.liquidated,
        })

    df_res = pd.DataFrame(records)
    print(f"\n=== {stage_title} (N={len(df_res)} Random Start/Stop Trials, 1 Month -> 100 Years) ===", flush=True)
    summary_rows = []
    for bkt_lbl, sub in list(df_res.groupby("Bucket")) + [("ALL_DURATIONS", df_res)]:
        n = len(sub)
        for prefix, mname in [("hold", "Hold"), ("h", "CVT-H (0x)"), ("hk", "CVT-HK (Turbo)"), ("rs", "CVT-H RS (+Gold)")]:
            ms = np.maximum(1e-9, sub[f"{prefix}_m"].to_numpy(float))
            dds = sub[f"{prefix}_dd"].to_numpy(float)
            geo = float(np.exp(np.mean(np.log(ms))))
            med = float(np.median(ms))
            # Annualize GeoMean back to CAGR for clean interpretation across mixed durations
            mean_yrs = float(np.mean(sub["Days"]) / 365.0)
            lose = int(np.sum(ms < 1.0))
            beat_h = int(np.sum(ms > sub["hold_m"].to_numpy(float)))
            liqs = 0 if prefix == "hold" else int(np.sum(sub[f"{prefix}_liq"]))
            summary_rows.append({
                "Horizon": bkt_lbl,
                "Model": mname,
                "N": n,
                "GeoMean": f"{geo:.2f}x" if geo < 1000 else f"{geo:.1e}x",
                "Median": f"{med:.2f}x" if med < 1000 else f"{med:.1e}x",
                "Med_CAGR%": f"{np.median(sub[f'{prefix}_c']):+.1f}%",
                "Mean_MaxDD": f"{np.mean(dds):.1f}%",
                "Lose(<1x)": f"{lose}/{n} ({lose/n*100:.0f}%)",
                ">Hold": f"{beat_h}/{n} ({beat_h/n*100:.0f}%)" if prefix != "hold" else "-",
                "Liq": liqs,
            })
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)


def main() -> None:
    t0 = time.time()
    universe: list[tuple[str, str, pd.DataFrame, float]] = []

    # 1) Core cached 5m resampled to 1D for clean long-horizon coverage
    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"), ("ethusdt", "ETH", "Crypto"), ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"), ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"), ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        df = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet")
        universe.append((key, cat, resample_to_1d(df), 365.0))

    paxg_1d = [u[2] for u in universe if u[0] == "PAXG"][0]

    # 2) Expanded Yahoo Finance Assets (New Alts, New Memes, Penny Stocks, Big Tech, Indices, Bonds, NFT/Web3)
    yahoo_specs = [
        # New Alts
        ("XRP-USD", "Crypto", 365.0), ("BNB-USD", "Crypto", 365.0), ("AVAX-USD", "Crypto", 365.0), ("LINK-USD", "Crypto", 365.0),
        # New Memes
        ("SHIB-USD", "Meme", 365.0), ("FLOKI-USD", "Meme", 365.0), ("BONK-USD", "Meme", 365.0), ("WIF-USD", "Meme", 365.0),
        # Commodities / Bonds / Indices / Big Tech
        ("SPY", "Index", 252.0), ("QQQ", "Index", 252.0), ("IWM", "Index", 252.0),
        ("TLT", "Bond", 252.0), ("SLV", "Commodity", 252.0), ("USO", "Commodity", 252.0),
        ("NVDA", "Stock", 252.0), ("TSLA", "Stock", 252.0), ("AAPL", "Stock", 252.0),
        ("MSFT", "Stock", 252.0), ("META", "Stock", 252.0), ("BABA", "Stock", 252.0),
        # Penny Stocks (<$5) & High-Beta Microcaps
        ("PLUG", "PennyStock", 252.0), ("LCID", "PennyStock", 252.0), ("NIO", "PennyStock", 252.0),
        ("AMC", "PennyStock", 252.0), ("SNDL", "PennyStock", 252.0), ("SOFI", "PennyStock", 252.0),
        ("RIOT", "PennyStock", 252.0), ("MARA", "PennyStock", 252.0), ("GME", "PennyStock", 252.0),
        # NFT / Web3 Ecosystem Tokens & Gaming
        ("APE-USD", "NFT_Web3", 365.0), ("BLUR-USD", "NFT_Web3", 365.0),
        ("AXS-USD", "NFT_Web3", 365.0), ("SAND-USD", "NFT_Web3", 365.0),
        ("MANA-USD", "NFT_Web3", 365.0), ("RBLX", "NFT_Web3", 252.0), ("TTWO", "NFT_Web3", 252.0),
    ]
    for tk, cat, tdy in yahoo_specs:
        df = fetch_yahoo_robust(tk, "10y")
        if df is not None:
            universe.append((tk.replace("-USD", ""), cat, resample_to_1d(df), tdy))

    # 3) Real CS2 Skins & Cases (Historical Steam Market Daily Series!)
    cs2_specs = [
        ("AK-47__Redline_(Field-Tested).csv", "CS2_AK_Redline"),
        ("AK-47__Asiimov_(Field-Tested).csv", "CS2_AK_Asiimov"),
        ("AWP__Fever_Dream_(Factory_New).csv", "CS2_AWP_Fever"),
        ("Glove_Case.csv", "CS2_GloveCase"),
        ("M4A1-S__Black_Lotus_(Minimal_Wear).csv", "CS2_M4_Lotus"),
        ("2020_RMR_Legends.csv", "CS2_RMR2020"),
    ]
    for fname, alias in cs2_specs:
        df = fetch_cs2_skin_1d(fname, alias)
        if df is not None:
            universe.append((alias, "CS2_Skin", df, 365.0))

    print(f"LOADED TOTAL UNIVERSE: {len(universe)} DISTINCT REAL ASSETS!", flush=True)

    # --- STAGES 1, 2, 3: 1 Month -> 100 Years Random Start/Stop Simulations ---
    normal_pool = [(u[0], u[2], u[3]) for u in universe]
    mirror_pool = [(f"{u[0]}_Inv", invert_ohlcv(u[2]), u[3]) for u in universe]

    run_random_stage("STAGE 1: NORMAL REAL ASSETS", normal_pool, paxg_1d, n_trials=120, seed=101, allow_mirror_flip=False)
    run_random_stage("STAGE 2: INVERTED 1/P MIRRORS", mirror_pool, paxg_1d, n_trials=120, seed=202, allow_mirror_flip=False)
    run_random_stage("STAGE 3: COMBINED NORMAL + MIRROR REGIMES", normal_pool, paxg_1d, n_trials=120, seed=303, allow_mirror_flip=True)

    # --- STAGE 4: Full Category & Individual Exotic Breakdown (Alts, Memes, PennyStocks, NFTs, CS2 Skins) ---
    cap = 1_000_000.0
    exotic_rows = []
    cat_records = []
    for key, cat, df, tdy in universe:
        yrs = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
        fee_std = 0.0002
        bh = ((cap * (1.0 - fee_std)) / float(df["open"].iloc[0])) * df["close"].to_numpy(float)
        sh = full_stats(bh, cap, yrs)

        ch = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee_std)
        chk = CVTHKConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee_std)
        crs = CVTHKConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee_std)

        rh = run_cvt_backtest(df, ch, cap)
        rhk = run_cvt_backtest(df, chk, cap)
        rrs = run_cvt_rs_backtest(df, paxg_1d, crs, cap, reserve_trading_days_yr=365.0)

        # Also compute 1/P mirror cleanly for every single asset!
        df_inv = invert_ohlcv(df)
        bh_inv = ((cap * (1.0 - fee_std)) / float(df_inv["open"].iloc[0])) * df_inv["close"].to_numpy(float)
        sh_inv = full_stats(bh_inv, cap, yrs)
        rh_inv = run_cvt_backtest(df_inv, ch, cap)
        rrs_inv = run_cvt_rs_backtest(df_inv, paxg_1d, crs, cap, reserve_trading_days_yr=365.0)

        cat_records.append({
            "Cat": cat, "Asset": key, "Yrs": round(yrs, 1),
            "hold": sh["Mult"], "hold_dd": sh["MaxDD%"],
            "h": rh.multiplier, "h_dd": rh.max_dd_pct,
            "hk": rhk.multiplier, "hk_dd": rhk.max_dd_pct,
            "rs": rrs.multiplier, "rs_dd": rrs.max_dd_pct,
            "hold_inv": sh_inv["Mult"], "h_inv": rh_inv.multiplier, "rs_inv": rrs_inv.multiplier,
        })

        # For CS2 Skins, ALSO compute realistic 2.0% CSFloat marketplace fee!
        if cat == "CS2_Skin":
            ch_real = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=0.020)
            rh_2pct = run_cvt_backtest(df, ch_real, cap)
            extra = f" | Real2%Fee={rh_2pct.multiplier:.2f}x"
        else:
            extra = ""

        if cat in ("Meme", "PennyStock", "NFT_Web3", "CS2_Skin") or key in ("XRP", "BNB", "AVAX", "LINK", "BTC", "SOL"):
            exotic_rows.append({
                "Cat": cat, "Asset": key, "Yrs": round(yrs, 1),
                "Hold": f"{sh['Mult']:.2f}x ({sh['MaxDD%']:.0f}%)",
                "CVT-H": f"{rh.multiplier:.2f}x ({rh.max_dd_pct:.0f}%){extra}",
                "CVT-HK": f"{rhk.multiplier:.2f}x ({rhk.max_dd_pct:.0f}%)",
                "CVT-H_RS": f"{rrs.multiplier:.2f}x ({rrs.max_dd_pct:.0f}%)",
                "Inv_Hold->CVT-H": f"{sh_inv['Mult']:.2f}x -> {rh_inv.multiplier:.2f}x",
            })

    print(f"\n=== STAGE 4A: NEW EXOTIC ASSETS (ALT, MEME, PENNY, NFT, CS2 SKIN) ===")
    print(pd.DataFrame(exotic_rows).to_string(index=False))

    df_c = pd.DataFrame(cat_records)
    cat_summary = []
    for cname, sub in list(df_c.groupby("Cat")) + [(f"ALL_{len(df_c)}_ASSETS", df_c)]:
        n = len(sub)
        g_h = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["hold"])))))
        g_cv = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["h"])))))
        g_hk = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["hk"])))))
        g_rs = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["rs"])))))
        g_hi = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["hold_inv"])))))
        g_cvi = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["h_inv"])))))
        g_rsi = float(np.exp(np.mean(np.log(np.maximum(1e-9, sub["rs_inv"])))))
        cat_summary.append({
            "Category (N)": f"{cname} ({n})",
            "Geo_Hold": f"{g_h:.2f}x (DD {sub['hold_dd'].mean():.0f}%)",
            "Geo_CVT-H": f"{g_cv:.2f}x (DD {sub['h_dd'].mean():.0f}%)",
            "Geo_CVT-HK": f"{g_hk:.2f}x (DD {sub['hk_dd'].mean():.0f}%)",
            "Geo_CVT-H_RS": f"{g_rs:.2f}x (DD {sub['rs_dd'].mean():.0f}%)",
            ">Hold": f"{int(np.sum(sub['h'] > sub['hold']))}/{n}",
            "Inv_Hold->H->RS": f"{g_hi:.2f}x -> {g_cvi:.2f}x -> {g_rsi:.2f}x",
        })
    print(f"\n=== STAGE 4B: CATEGORY SUMMARY ACROSS ALL {len(df_c)} REAL ASSETS [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(cat_summary).to_string(index=False))


if __name__ == "__main__":
    main()
