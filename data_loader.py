"""Historical Binance Spot Kline Downloader and Local Cache Manager.

Downloads monthly (and current-month daily) BTCUSDT klines from Binance Vision
public data repository, normalizes timestamps/columns, and caches to Parquet
(and optionally CSV) for instant reloads.
"""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data/spot"
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]
STANDARD_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _month_range(start_ym: str, end_ym: str) -> list[str]:
    """Generate YYYY-MM strings inclusive from start_ym to end_ym."""
    start_y, start_m = map(int, start_ym.split("-"))
    end_y, end_m = map(int, end_ym.split("-"))
    months: list[str] = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _parse_binance_kline_zip(content: bytes) -> pd.DataFrame:
    """Parse a zipped Binance kline CSV (with or without header, ms or us timestamps)."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pd.DataFrame(columns=STANDARD_COLUMNS)
        with zf.open(csv_names[0]) as f:
            raw_head = f.read(128).decode("utf-8", errors="ignore")
            f.seek(0)
            has_header = raw_head.lstrip().startswith("open_time")
            df = pd.read_csv(
                f,
                header=0 if has_header else None,
                names=None if has_header else KLINE_COLUMNS,
                usecols=[0, 1, 2, 3, 4, 5],
            )

    if df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    df.columns = STANDARD_COLUMNS
    # Binance switched Spot Vision open_time from milliseconds (13 digits)
    # to microseconds (16 digits) starting 2025-01-01. Normalize everything to ms.
    ts = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=np.int64)
    ts = np.where(ts >= 10**14, ts // 1000, ts)

    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
            "open": pd.to_numeric(df["open"], errors="coerce").astype(np.float64),
            "high": pd.to_numeric(df["high"], errors="coerce").astype(np.float64),
            "low": pd.to_numeric(df["low"], errors="coerce").astype(np.float64),
            "close": pd.to_numeric(df["close"], errors="coerce").astype(np.float64),
            "volume": pd.to_numeric(df["volume"], errors="coerce").astype(np.float64),
        }
    )
    return out.dropna()


def _download_zip_df(url: str, timeout: int = 30, retries: int = 3) -> Optional[pd.DataFrame]:
    """Download and parse a single Binance Vision zip file; return None on 404."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return _parse_binance_kline_zip(resp.content)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
    return None


def _download_month_or_daily_fallback(
    symbol: str,
    interval: str,
    ym: str,
    today_utc: date,
) -> Optional[pd.DataFrame]:
    """Fetch monthly zip; if current incomplete month returns 404, fetch daily zips."""
    monthly_url = (
        f"{BASE_URL}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
    )
    df = _download_zip_df(monthly_url)
    if df is not None:
        return df

    # Fall back to daily klines only if ym is current or immediately previous month
    year, month = map(int, ym.split("-"))
    month_start = date(year, month, 1)
    if month == 12:
        next_month_start = date(year + 1, 1, 1)
    else:
        next_month_start = date(year, month + 1, 1)

    if month_start > today_utc:
        return None

    # Only fall back to daily files for recent months (current or last month)
    if (today_utc - month_start).days > 65:
        return None

    last_day = min(today_utc - timedelta(days=1), next_month_start - timedelta(days=1))
    if last_day < month_start:
        return None

    daily_frames: list[pd.DataFrame] = []
    cur = month_start
    while cur <= last_day:
        d_str = cur.strftime("%Y-%m-%d")
        daily_url = (
            f"{BASE_URL}/daily/klines/{symbol}/{interval}/"
            f"{symbol}-{interval}-{d_str}.zip"
        )
        ddf = _download_zip_df(daily_url)
        if ddf is not None and not ddf.empty:
            daily_frames.append(ddf)
        cur += timedelta(days=1)

    if not daily_frames:
        return None
    return pd.concat(daily_frames, ignore_index=True)


def load_or_download_klines(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    start_month: str = "2017-08",
    end_month: Optional[str] = None,
    cache_dir: str | Path = "data",
    cache_format: str = "parquet",
    force_refresh: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Load BTCUSDT historical klines from local cache or download from Binance Vision.

    Args:
        symbol: Trading pair symbol (default ``"BTCUSDT"``).
        interval: Candle interval, e.g. ``"5m"`` or ``"1m"``.
        start_month: First YYYY-MM month to fetch (default ``"2017-08"``).
        end_month: Last YYYY-MM month to fetch (defaults to current UTC month).
        cache_dir: Directory to store merged local cache file.
        cache_format: ``"parquet"`` (recommended) or ``"csv"``.
        force_refresh: Ignore local cache and re-download all data.
        max_workers: Concurrent download threads.

    Returns:
        DataFrame with standardized columns:
        ``timestamp`` (UTC datetime64), ``open``, ``high``, ``low``, ``close``, ``volume``.
    """
    if cache_format not in ("parquet", "csv"):
        raise ValueError("cache_format must be 'parquet' or 'csv'")

    cache_path_dir = Path(cache_dir)
    cache_path_dir.mkdir(parents=True, exist_ok=True)
    ext = "parquet" if cache_format == "parquet" else "csv"
    cache_file = cache_path_dir / f"{symbol.lower()}_{interval}_full.{ext}"

    today_utc = datetime.now(timezone.utc).date()
    if end_month is None:
        end_month = today_utc.strftime("%Y-%m")

    requested_months = _month_range(start_month, end_month)
    existing_df: Optional[pd.DataFrame] = None
    months_to_fetch = requested_months

    if cache_file.exists() and not force_refresh:
        print(f"[DataLoader] Reading cached data from: {cache_file}")
        if cache_format == "parquet":
            existing_df = pd.read_parquet(cache_file)
        else:
            existing_df = pd.read_csv(cache_file)
        existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"], utc=True)

        if not existing_df.empty:
            have_months = set(existing_df["timestamp"].dt.strftime("%Y-%m").unique())
            # Always re-check ongoing current month if requested, plus any missing months
            cur_ym = today_utc.strftime("%Y-%m")
            months_to_fetch = [
                ym for ym in requested_months
                if ym not in have_months or ym == cur_ym
            ]
            if not months_to_fetch:
                return existing_df

    print(
        f"[DataLoader] Downloading {symbol} {interval} klines for "
        f"{len(months_to_fetch)} month(s) ({months_to_fetch[0]} .. {months_to_fetch[-1]})..."
    )

    frames: list[pd.DataFrame] = []
    if existing_df is not None and not existing_df.empty and not force_refresh:
        frames.append(existing_df)
    failed_months: list[str] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(_download_month_or_daily_fallback, symbol, interval, ym, today_utc): ym
            for ym in months_to_fetch
        }
        completed = 0
        for fut in as_completed(future_map):
            ym = future_map[fut]
            completed += 1
            try:
                mdf = fut.result()
                if mdf is not None and not mdf.empty:
                    frames.append(mdf)
                if completed % 12 == 0 or completed == len(months_to_fetch):
                    print(f"  Progress: {completed}/{len(months_to_fetch)} months processed (latest: {ym})")
            except Exception as exc:
                failed_months.append(f"{ym} ({exc})")

    if failed_months:
        print(f"[DataLoader] Warning - failed months: {', '.join(failed_months)}")

    if not frames:
        raise RuntimeError(
            f"No kline data downloaded for {symbol} {interval} ({start_month}..{end_month})."
        )

    full_df = pd.concat(frames, ignore_index=True)
    full_df = (
        full_df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if cache_format == "parquet":
        full_df.to_parquet(cache_file, index=False, compression="snappy")
    else:
        full_df.to_csv(cache_file, index=False)

    print(
        f"[DataLoader] Saved {len(full_df):,} candles "
        f"({full_df['timestamp'].iloc[0]} -> {full_df['timestamp'].iloc[-1]}) to {cache_file}"
    )
    return full_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download & cache Binance Spot klines")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="5m", choices=["1m", "3m", "5m", "15m", "1h", "1d"])
    parser.add_argument("--start-month", default="2017-08")
    parser.add_argument("--end-month", default=None)
    parser.add_argument("--cache-dir", default="data")
    parser.add_argument("--format", default="parquet", choices=["parquet", "csv"])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    df = load_or_download_klines(
        symbol=args.symbol,
        interval=args.interval,
        start_month=args.start_month,
        end_month=args.end_month,
        cache_dir=args.cache_dir,
        cache_format=args.format,
        force_refresh=args.refresh,
    )
    print(df.head(3))
    print(df.tail(3))
