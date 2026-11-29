"""Expanded 69+ Asset Universe Loader & Live Yahoo/Binance/CS2 Cache for BEDROCK UI."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import requests

from run_random_horizon_and_exotic_audit import fetch_cs2_skin_1d, fetch_yahoo_robust, resample_to_1d

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# Format: (Display Key, Source Type, Symbol/Filename, Category, TradingDays/Yr, Default Staking APY)
CURATED_CATALOG: list[tuple[str, str, str, str, float, float]] = [
    # --- Crypto Majors & L1/L2 (5m local + 1D) ---
    ("BTC", "parquet_5m", "btcusdt_5m_full.parquet", "Crypto", 365.0, 0.0),
    ("ETH", "parquet_5m", "ethusdt_5m_full.parquet", "Crypto", 365.0, 0.035),
    ("SOL", "parquet_5m", "solusdt_5m_full.parquet", "Crypto", 365.0, 0.065),
    ("ADA", "parquet_5m", "adausdt_5m_full.parquet", "Crypto", 365.0, 0.030),
    ("DOT", "parquet_5m", "dotusdt_5m_full.parquet", "Crypto", 365.0, 0.105),
    ("XRP", "yahoo", "XRP-USD", "Crypto", 365.0, 0.0),
    ("BNB", "yahoo", "BNB-USD", "Crypto", 365.0, 0.025),
    ("AVAX", "yahoo", "AVAX-USD", "Crypto", 365.0, 0.055),
    ("LINK", "yahoo", "LINK-USD", "Crypto", 365.0, 0.0),
    ("SUI", "yahoo", "SUI20947-USD", "Crypto", 365.0, 0.030),
    ("NEAR", "yahoo", "NEAR-USD", "Crypto", 365.0, 0.060),
    ("APT", "yahoo", "APT21794-USD", "Crypto", 365.0, 0.060),
    ("TAO", "yahoo", "TAO22974-USD", "Crypto", 365.0, 0.0),
    ("INJ", "yahoo", "INJ-USD", "Crypto", 365.0, 0.080),
    ("LTC", "yahoo", "LTC-USD", "Crypto", 365.0, 0.0),

    # --- Memecoins ---
    ("DOGE", "parquet_5m", "dogeusdt_5m_full.parquet", "Meme", 365.0, 0.0),
    ("PEPE", "parquet_5m", "pepeusdt_5m_full.parquet", "Meme", 365.0, 0.0),
    ("SHIB", "yahoo", "SHIB-USD", "Meme", 365.0, 0.0),
    ("FLOKI", "yahoo", "FLOKI-USD", "Meme", 365.0, 0.0),
    ("BONK", "yahoo", "BONK-USD", "Meme", 365.0, 0.0),
    ("WIF", "yahoo", "WIF-USD", "Meme", 365.0, 0.0),

    # --- US Tech / AI / Growth Stocks ---
    ("NVDA", "yahoo", "NVDA", "Stock", 252.0, 0.0),
    ("TSLA", "yahoo", "TSLA", "Stock", 252.0, 0.0),
    ("AAPL", "yahoo", "AAPL", "Stock", 252.0, 0.0),
    ("MSFT", "yahoo", "MSFT", "Stock", 252.0, 0.0),
    ("META", "yahoo", "META", "Stock", 252.0, 0.0),
    ("GOOGL", "yahoo", "GOOGL", "Stock", 252.0, 0.0),
    ("AMZN", "yahoo", "AMZN", "Stock", 252.0, 0.0),
    ("AMD", "yahoo", "AMD", "Stock", 252.0, 0.0),
    ("PLTR", "yahoo", "PLTR", "Stock", 252.0, 0.0),
    ("MSTR", "yahoo", "MSTR", "Stock", 252.0, 0.0),
    ("COIN", "yahoo", "COIN", "Stock", 252.0, 0.0),
    ("NFLX", "yahoo", "NFLX", "Stock", 252.0, 0.0),
    ("AVGO", "yahoo", "AVGO", "Stock", 252.0, 0.0),
    ("BRK-B", "yahoo", "BRK-B", "Stock", 252.0, 0.0),
    ("BABA", "yahoo", "BABA", "Stock", 252.0, 0.0),

    # --- Commodities (Au / Ag / Oil / Uranium / NatGas) ---
    ("PAXG (Gold 24/7)", "parquet_5m", "paxgusdt_5m_full.parquet", "Commodity", 365.0, 0.0),
    ("GLD (Gold ETF)", "yahoo", "GLD", "Commodity", 252.0, 0.0),
    ("SLV (Silver ETF)", "yahoo", "SLV", "Commodity", 252.0, 0.0),
    ("USO (Oil ETF)", "yahoo", "USO", "Commodity", 252.0, 0.0),
    ("URA (Uranium ETF)", "yahoo", "URA", "Commodity", 252.0, 0.0),
    ("COPX (Copper Miners)", "yahoo", "COPX", "Commodity", 252.0, 0.0),

    # --- Indices & Bonds ---
    ("SPY (S&P 500)", "yahoo", "SPY", "Index", 252.0, 0.0),
    ("QQQ (Nasdaq 100)", "yahoo", "QQQ", "Index", 252.0, 0.0),
    ("IWM (Russell 2000)", "yahoo", "IWM", "Index", 252.0, 0.0),
    ("SMH (Semiconductors)", "yahoo", "SMH", "Index", 252.0, 0.0),
    ("EEM (Emerging Mkts)", "yahoo", "EEM", "Index", 252.0, 0.0),
    ("TLT (US 20Y Bond)", "yahoo", "TLT", "Bond", 252.0, 0.0),

    # --- High-Beta / Penny Stocks ---
    ("RIOT", "yahoo", "RIOT", "PennyStock", 252.0, 0.0),
    ("MARA", "yahoo", "MARA", "PennyStock", 252.0, 0.0),
    ("GME", "yahoo", "GME", "PennyStock", 252.0, 0.0),
    ("AMC", "yahoo", "AMC", "PennyStock", 252.0, 0.0),
    ("PLUG", "yahoo", "PLUG", "PennyStock", 252.0, 0.0),
    ("LCID", "yahoo", "LCID", "PennyStock", 252.0, 0.0),
    ("NIO", "yahoo", "NIO", "PennyStock", 252.0, 0.0),
    ("SNDL", "yahoo", "SNDL", "PennyStock", 252.0, 0.0),
    ("SOFI", "yahoo", "SOFI", "PennyStock", 252.0, 0.0),

    # --- Web3 / NFT / Gaming ---
    ("APE", "yahoo", "APE-USD", "NFT_Web3", 365.0, 0.0),
    ("BLUR", "yahoo", "BLUR-USD", "NFT_Web3", 365.0, 0.0),
    ("AXS", "yahoo", "AXS-USD", "NFT_Web3", 365.0, 0.0),
    ("SAND", "yahoo", "SAND-USD", "NFT_Web3", 365.0, 0.0),
    ("MANA", "yahoo", "MANA-USD", "NFT_Web3", 365.0, 0.0),
    ("RBLX", "yahoo", "RBLX", "NFT_Web3", 252.0, 0.0),
    ("TTWO", "yahoo", "TTWO", "NFT_Web3", 252.0, 0.0),

    # --- CS2 Collectibles ---
    ("CS2_GloveCase", "cs2", "Glove_Case.csv", "CS2_Skin", 365.0, 0.0),
    ("CS2_AK_Redline", "cs2", "AK-47__Redline_(Field-Tested).csv", "CS2_Skin", 365.0, 0.0),
    ("CS2_AK_Asiimov", "cs2", "AK-47__Asiimov_(Field-Tested).csv", "CS2_Skin", 365.0, 0.0),
    ("CS2_AWP_Fever", "cs2", "AWP__Fever_Dream_(Factory_New).csv", "CS2_Skin", 365.0, 0.0),
    ("CS2_RMR2020", "cs2", "2020_RMR_Legends.csv", "CS2_Skin", 365.0, 0.0),
]


def load_asset_ohlcv(entry_key: str, prefer_daily: bool = True) -> tuple[pd.DataFrame | None, float, float, str]:
    """Load an asset from CURATED_CATALOG (or fallback Yahoo) -> (df, tdy, staking_apy, category)."""
    for key, kind, ref, cat, tdy, stk in CURATED_CATALOG:
        if key == entry_key:
            if kind == "parquet_5m":
                df = pd.read_parquet(DATA_DIR / ref).sort_values("timestamp").reset_index(drop=True)
                if prefer_daily:
                    df = resample_to_1d(df)
                return df, tdy, stk, cat
            if kind == "yahoo":
                df = fetch_yahoo_robust(ref, "10y")
                if df is None and ref == "APE3-USD":
                    df = fetch_yahoo_robust("APE-USD", "10y")
                if df is not None and prefer_daily:
                    df = resample_to_1d(df)
                return df, tdy, stk, cat
            if kind == "cs2":
                alias = key
                df = fetch_cs2_skin_1d(ref, alias)
                return df, tdy, stk, cat
    return fetch_custom_yahoo(entry_key)


def fetch_custom_yahoo(ticker: str, range_str: str = "10y") -> tuple[pd.DataFrame | None, float, float, str]:
    """Download ANY custom Yahoo Finance ticker on demand and cache it locally."""
    tk = ticker.strip().upper()
    if not tk:
        return None, 252.0, 0.0, "Custom"
    tdy = 365.0 if "-USD" in tk else 252.0
    df = fetch_yahoo_robust(tk, range_str)
    if df is not None:
        df = resample_to_1d(df)
    return df, tdy, 0.0, "Custom"


def prefetch_all_curated() -> tuple[int, list[str]]:
    ok = 0
    failed = []
    for key, _, _, _, _, _ in CURATED_CATALOG:
        df, _, _, _ = load_asset_ohlcv(key, prefer_daily=True)
        if df is not None and len(df) >= 100:
            ok += 1
        else:
            failed.append(key)
    return ok, failed


if __name__ == "__main__":
    ok, failed = prefetch_all_curated()
    print(f"Asset catalog ready: {ok}/{len(CURATED_CATALOG)} assets cached! Failed: {failed}")
