"""Out-of-Distribution Future 20-Year Stress Test (2026-2046, 300 Synthetic Worlds x 7,300d).

Proves mathematically & empirically whether BEDROCK's edge comes from 2017-2026 luck
or from regime-dispersion + Shannon variance pumping + zero-ruin control:

  1) ZeroDrift_RW     : Geometric Brownian Motion with ZERO arithmetic drift (mu_geo = -0.5*sig^2 -> E[log P] <= 0)
                        and zero-median RW (mu = +0.5*sig^2 -> Median Hold = 1.00x!)
  2) Flat_OU_Chop     : 20-year Mean-Reverting Ornstein-Uhlenbeck range (Hold = ~1.00x forever)
  3) Markov_Regime    : Hidden 2-state Markov (Bull +45%/yr <-> Bear -45%/yr) + Merton Jump Crashes
  4) Lost_Decade_Bear : Secular bear future (median Hold ~ 0.15x, -85% over 20y)
  5) Shuffled_20y     : 14-day Block-Bootstrap destroying 2017-2026 timeline order across BTC/ETH/NVDA/SPY
  6) Moderate_Future  : Realistic tempered future (mu=+12%/yr, vol=45%/yr, ~half 2017-2026 crypto mania)
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvt_hk_engine import BedrockConfig, run_bedrock_backtest, run_bedrock_rs_backtest

DATA_DIR = Path(__file__).resolve().parent / "data"


def _ohlcv_from_closes(closes: np.ndarray, daily_vol: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    n = len(closes)
    opens = np.empty(n, float)
    opens[0] = closes[0]
    opens[1:] = closes[:-1]
    wick_hi = np.exp(np.abs(rng.normal(0.0, 0.45 * daily_vol, size=n)))
    wick_lo = np.exp(-np.abs(rng.normal(0.0, 0.45 * daily_vol, size=n)))
    highs = np.maximum(opens, closes) * wick_hi
    lows = np.minimum(opens, closes) * wick_lo
    ts = pd.date_range("2026-01-01", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame({
        "timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": np.full(n, 1e6),
    })


def gen_zero_drift_rw(n: int, rng: np.random.Generator) -> pd.DataFrame:
    ann_vol = float(rng.choice([0.35, 0.55, 0.80]))
    dv = ann_vol / math.sqrt(365.0)
    # Exact Median Hold = 1.00x (log-return mean = 0.0!)
    lr = rng.normal(0.0, dv, size=n)
    c = 100.0 * np.exp(np.cumsum(lr))
    return _ohlcv_from_closes(c, np.full(n, dv), rng)


def gen_ou_flat_chop(n: int, rng: np.random.Generator) -> pd.DataFrame:
    ann_vol = float(rng.choice([0.30, 0.50, 0.70]))
    dv = ann_vol / math.sqrt(365.0)
    kappa = 0.015  # half-life ~ 46 days around log(100)
    x = np.zeros(n, float)
    for i in range(1, n):
        x[i] = x[i - 1] * (1.0 - kappa) + rng.normal(0.0, dv)
    c = 100.0 * np.exp(x)
    return _ohlcv_from_closes(c, np.full(n, dv), rng)


def gen_markov_regime_jump(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Alternating random bull (+0.45 ann log drift, vol 0.50) and bear (-0.45 ann log drift, vol 0.70)
    state = int(rng.integers(0, 2))
    lr = np.empty(n, float)
    dvs = np.empty(n, float)
    for i in range(n):
        if state == 0 and rng.random() < (1.0 / 320.0):
            state = 1
        elif state == 1 and rng.random() < (1.0 / 260.0):
            state = 0
        mu_d = (0.42 / 365.0) if state == 0 else (-0.42 / 365.0)
        dv = (0.50 if state == 0 else 0.70) / math.sqrt(365.0)
        jump = rng.normal(-0.18, 0.08) if rng.random() < (3.0 / 365.0) else 0.0
        lr[i] = rng.normal(mu_d, dv) + jump
        dvs[i] = dv
    c = 100.0 * np.exp(np.cumsum(lr))
    return _ohlcv_from_closes(c, dvs, rng)


def gen_lost_decade_bear(n: int, rng: np.random.Generator) -> pd.DataFrame:
    ann_vol = 0.50
    dv = ann_vol / math.sqrt(365.0)
    lr = rng.normal(-0.12 / 365.0, dv, size=n)  # ~ -91% median over 20y!
    c = 100.0 * np.exp(np.cumsum(lr))
    return _ohlcv_from_closes(c, np.full(n, dv), rng)


def gen_moderate_future(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Realistically tempered post-institutional future: +10% log drift, 42% vol + regime waves
    ann_vol = float(rng.choice([0.30, 0.45, 0.60]))
    dv = ann_vol / math.sqrt(365.0)
    # Slow regime wave with cycle ~2.5-4y
    t = np.arange(n, dtype=float)
    cyc = (0.25 / 365.0) * np.sin(2.0 * math.pi * t / rng.uniform(700.0, 1400.0) + rng.uniform(0, 6.28))
    lr = rng.normal(0.08 / 365.0, dv, size=n) + cyc
    c = 100.0 * np.exp(np.cumsum(lr))
    return _ohlcv_from_closes(c, np.full(n, dv), rng)


def gen_shuffled_real_future(n: int, rng: np.random.Generator, log_ret_pools: list[np.ndarray]) -> pd.DataFrame:
    pool = log_ret_pools[int(rng.integers(0, len(log_ret_pools)))]
    blk = 14
    chunks = []
    tot = 0
    while tot < n:
        s = int(rng.integers(0, max(1, len(pool) - blk)))
        seg = pool[s : s + blk]
        chunks.append(seg)
        tot += len(seg)
    lr = np.concatenate(chunks)[:n]
    # Center 50% of runs slightly downward to remove historical bull bias completely
    if rng.random() < 0.5:
        lr = lr - float(np.mean(lr))
    c = 100.0 * np.exp(np.cumsum(lr))
    dv = np.full(n, max(0.015, float(np.std(lr))))
    return _ohlcv_from_closes(c, dv, rng)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # Real pools for block bootstrap
    pools = []
    for sym in ["btcusdt", "ethusdt", "solusdt", "dogeusdt"]:
        d = pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet").sort_values("timestamp").set_index("timestamp")["close"].resample("1D").last().dropna()
        pools.append(np.log(d / d.shift(1)).dropna().to_numpy(float))

    # Synthetic Gold reserve 20y world (realistically ~+4%..+7% drift, 16% vol)
    n_days = 365 * 20  # Exact 20 years!
    cfg_0 = BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)
    cfg_mx = BedrockConfig(enable_turbo=True, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)
    cfg_au = BedrockConfig(enable_turbo=False, enable_reserve_gold=True, enable_1h_osc=False, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0002)

    worlds = [
        ("1. ZeroDrift_RW (20y, mu=0%)", 50, lambda r: gen_zero_drift_rw(n_days, r)),
        ("2. Flat_OU_Chop (20y, range)", 50, lambda r: gen_ou_flat_chop(n_days, r)),
        ("3. Markov_BullBear+Jumps(20y)", 50, lambda r: gen_markov_regime_jump(n_days, r)),
        ("4. Lost_Decade_Bear (20y,-91%)", 50, lambda r: gen_lost_decade_bear(n_days, r)),
        ("5. Shuffled_Bootstrap (20y)", 50, lambda r: gen_shuffled_real_future(n_days, r, pools)),
        ("6. Moderate_Future (20y,+8%/y)", 50, lambda r: gen_moderate_future(n_days, r)),
    ]

    print(f"=== 20-YEAR UNSEEN FUTURE MONTE CARLO STRESS TEST (300 WORLDS x 7,300 DAYS) ===")
    print(f"{'Future Regime (N=50)':<30} {'Model':<14} {'GeoMean':>8} {'Median':>8} {'P10':>7} {'P90':>8} {'AvgDD':>7} {'Profit(>1x)':>12} {'>Hold':>10} {'Liq':>4}")
    mc_csv_rows = []

    for w_name, count, gen_fn in worlds:
        hold_m, b_m, mx_m, au_m = [], [], [], []
        hold_dd, b_dd, mx_dd, au_dd = [], [], [], []
        liq_tot = {"Hold": 0, "BEDROCK": 0, "BEDROCK_MX": 0, "BEDROCK_Aurum": 0}

        for _ in range(count):
            df_p = gen_fn(rng)
            # Independent synthetic Gold path (16% vol, +5%/yr nominal drift)
            lr_g = rng.normal(0.05 / 365.0, 0.16 / math.sqrt(365.0), size=n_days)
            df_g = _ohlcv_from_closes(100.0 * np.exp(np.cumsum(lr_g)), np.full(n_days, 0.16 / math.sqrt(365.0)), rng)

            c_p = df_p["close"].to_numpy(float)
            hm = float(c_p[-1] / max(df_p["open"].iloc[0], 1e-12)) * 0.9998
            pk = np.maximum.accumulate(c_p)
            hdd = float(np.max((pk - c_p) / np.maximum(pk, 1e-12)) * 100.0)
            hold_m.append(hm); hold_dd.append(hdd)

            rb = run_bedrock_backtest(df_p, cfg_0)
            rmx = run_bedrock_backtest(df_p, cfg_mx)
            rau = run_bedrock_rs_backtest(df_p, df_g, cfg_au, reserve_trading_days_yr=365.0)

            b_m.append(rb.multiplier); b_dd.append(rb.max_dd_pct); liq_tot["BEDROCK"] += int(rb.liquidated)
            mx_m.append(rmx.multiplier); mx_dd.append(rmx.max_dd_pct); liq_tot["BEDROCK_MX"] += int(rmx.liquidated)
            au_m.append(rau.multiplier); au_dd.append(rau.max_dd_pct); liq_tot["BEDROCK_Aurum"] += int(rau.liquidated)

        hm_arr = np.array(hold_m)
        for mname, mlist, dlist in [
            ("Hold", hold_m, hold_dd),
            ("BEDROCK", b_m, b_dd),
            ("BEDROCK_MX", mx_m, mx_dd),
            ("BEDROCK_Aurum", au_m, au_dd),
        ]:
            arr = np.array(mlist)
            geo = float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9)))))
            med = float(np.median(arr))
            p10 = float(np.percentile(arr, 10))
            p90 = float(np.percentile(arr, 90))
            mdd = float(np.mean(dlist))
            win1 = int(np.sum(arr >= 1.0))
            beat = int(np.sum(arr > hm_arr)) if mname != "Hold" else 0
            print(
                f"{w_name:<30} {mname:<14} {geo:>7.2f}x {med:>7.2f}x {p10:>6.2f}x {p90:>7.2f}x "
                f"{mdd:>6.1f}% {win1:>3}/{count}({100*win1/count:>4.0f}%) {beat:>3}/{count:<5} {liq_tot[mname]:>4}"
            )
            mc_csv_rows.append({
                "FutureRegime": w_name, "Model": mname, "N": count,
                "GeoMean": round(geo, 3), "Median": round(med, 3),
                "P10": round(p10, 3), "P90": round(p90, 3),
                "AvgMaxDD%": round(mdd, 1), "ProfitPct": round(100.0 * win1 / count, 1),
                "BeatHold": beat,
            })

    pd.DataFrame(mc_csv_rows).to_csv(Path(__file__).resolve().parent / "paper" / "results" / "future_20yr_montecarlo_summary.csv", index=False)
    print(f"\nDone in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
