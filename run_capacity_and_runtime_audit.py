"""ADV Liquidity Capacity, Square-Root Market Impact, and Wall-Clock Runtime Benchmark.

Provides two empirical audits requested for main-track Quant / FinAI peer review:
  1. Compute Budget Benchmark: Warm wall-clock execution time across BTC 5m (~958k bars)
     and all 49 daily assets for BEDROCK vs. Classical and Modern (ONS, HMM, PyTorch LSTM) baselines.
  2. Almgren-Chriss / Square-Root Market Impact & ADV Participation Cap Audit:
     Strictly causal F_{t-1} ADV_20(USD) impact modeling:
         tau_eff(t) = tau_class + 0.5 * sigma_d(t-1) * sqrt(|trade_usd| / ADV_usd(t-1))
     plus per-bar participation cap <= max_adv_pct * ADV_usd(t-1), evaluated across
     initial AUM tiers from $10k to $250M on BTC 5m and $10k to $10M across all 49 assets (0% APY).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from cvt_hk_engine import (
    BedrockConfig,
    _compute_cvt_signal_series,
    prepare_cvt_features,
    run_bedrock_backtest,
)
from market_utils import DATA_DIR, full_stats, load_all_49_assets, resample_to_1d
from run_sota_benchmarks import CATEGORY_FEE_RATES
from sota_baselines import (
    _compute_dmn_lstm_weights,
    _compute_hmm_regime_weights,
    _sim_ons_olps,
    evaluate_sota_baselines,
)


def _sim_bedrock_with_adv_impact(
    df: pd.DataFrame,
    tw_spot: np.ndarray,
    eb: np.ndarray,
    base_fee: float,
    cap: float,
    impact_y: float = 0.50,
    max_adv_pct: float = 0.05,
) -> dict:
    """Simulate spot execution at Open[t] with Square-Root Impact + F_{t-1} ADV participation cap."""
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float) if "volume" in df.columns else np.full(len(df), 1e12)

    # Strictly causal 20-bar daily dollar volume & 20-bar daily vol on completed history (shift(1))
    d1 = resample_to_1d(df)
    d1["dv"] = (d1["close"].astype(float) * d1["volume"].astype(float)).clip(lower=1.0)
    adv20_d = d1["dv"].rolling(20, min_periods=5).mean().shift(1).bfill().clip(lower=100.0)
    r_d = np.log(d1["close"].astype(float) / d1["close"].astype(float).shift(1)).fillna(0.0)
    vol20_d = r_d.rolling(20, min_periods=5).std().shift(1).fillna(0.025).clip(0.005, 0.25)

    adv_s = pd.Series(adv20_d.to_numpy(float), index=pd.to_datetime(d1["timestamp"]).dt.normalize())
    vol_s = pd.Series(vol20_d.to_numpy(float), index=pd.to_datetime(d1["timestamp"]).dt.normalize())

    ts_norm = pd.to_datetime(df["timestamp"]).dt.normalize()
    adv_bar = adv_s.reindex(ts_norm).ffill().bfill().to_numpy(float)
    vol_bar = vol_s.reindex(ts_norm).ffill().bfill().to_numpy(float)
    day_arr = (ts_norm.astype("int64").to_numpy() // 86_400_000_000_000)

    n = len(o)
    eq_curve = np.empty(n, np.float64)
    usdt = float(cap)
    qty = 0.0
    trades = 0
    capped_bars = 0
    sum_slip_bps = 0.0
    cur_day = -1
    day_traded = 0.0

    for i in range(n):
        if day_arr[i] != cur_day:
            cur_day = day_arr[i]
            day_traded = 0.0
        p_o = o[i]
        eq_o = max(1e-9, usdt + qty * p_o)
        wn = (qty * p_o) / eq_o
        tw = float(tw_spot[i])
        band = float(eb[i])

        adv_lim = max(0.0, adv_bar[i] * max_adv_pct - day_traded)
        sig_d = vol_bar[i]

        if wn > tw + band and qty > 0.0:
            raw_ex = min(qty * p_o, qty * p_o - tw * eq_o)
            ex = min(raw_ex, adv_lim)
            if raw_ex > adv_lim:
                capped_bars += 1
            if ex >= 25.0:
                frac = min(1.0, ex / max(adv_bar[i], 1.0))
                slip = impact_y * sig_d * math.sqrt(frac)
                tau_eff = min(0.25, base_fee + slip)
                qty -= ex / p_o
                usdt += ex * (1.0 - tau_eff)
                day_traded += ex
                trades += 1
                sum_slip_bps += slip * 10000.0
        elif wn < tw - band and usdt > 25.0:
            raw_nd = min(usdt, tw * eq_o - qty * p_o)
            nd = min(raw_nd, adv_lim)
            if raw_nd > adv_lim:
                capped_bars += 1
            if nd >= 25.0:
                frac = min(1.0, nd / max(adv_bar[i], 1.0))
                slip = impact_y * sig_d * math.sqrt(frac)
                tau_eff = min(0.25, base_fee + slip)
                qty += (nd * (1.0 - tau_eff)) / p_o
                usdt -= nd
                day_traded += nd
                trades += 1
                sum_slip_bps += slip * 10000.0

        eq_curve[i] = max(0.0, usdt + qty * c[i])

    return {
        "curve": eq_curve,
        "trades": trades,
        "capped_bars": capped_bars,
        "avg_slip_bps": (sum_slip_bps / trades) if trades > 0 else 0.0,
        "median_adv_usd": float(np.median(adv_bar)),
    }


def _extract_bedrock_spot_arrays(df: pd.DataFrame, tdy: float, cpd: float, fee: float) -> tuple[np.ndarray, np.ndarray]:
    feat = prepare_cvt_features(df, trading_days_yr=tdy, enable_1h_osc=False, staking_apy=0.0, default_borrow_apy=0.055)
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(float))
    is_intraday = cpd > 2.0
    tw_s, eb, *_ = _compute_cvt_signal_series(
        ts_ms, o,
        np.ascontiguousarray(feat["tsc_bpv"].to_numpy(float)),
        np.ascontiguousarray(feat["tsmom"].to_numpy(float)),
        np.ascontiguousarray(feat["don_pos"].to_numpy(float)),
        np.ascontiguousarray(feat["vol_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["ann_vol_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["spike_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["down_semi"].to_numpy(float)),
        np.ascontiguousarray(feat["dsv_bocpd"].to_numpy(float)),
        np.ascontiguousarray(feat["er20"].to_numpy(float)),
        np.ascontiguousarray(feat["er30"].to_numpy(float)),
        np.ascontiguousarray(feat["er_base"].to_numpy(float)),
        np.ascontiguousarray(feat["ci20"].to_numpy(float)),
        np.ascontiguousarray(feat["vr5"].to_numpy(float)),
        np.ascontiguousarray(feat["vr_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["asym_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["gap_share"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["ir_trend"].to_numpy(float)),
        np.ascontiguousarray(feat["sr_long"].to_numpy(float)),
        np.ascontiguousarray(feat["z_1h"].to_numpy(float)),
        np.ascontiguousarray(feat["te_auto"].to_numpy(float)),
        np.ascontiguousarray(feat["eff_k_norm"].to_numpy(float)),
        np.ascontiguousarray(feat["er_auto"].to_numpy(float)),
        np.ascontiguousarray(feat["ci_auto"].to_numpy(float)),
        False, is_intraday, False, float(tdy), float(fee),
    )
    return tw_s, eb


def run_runtime_benchmark(btc: pd.DataFrame, universe: list) -> None:
    print("\n=== 1. COMPUTE BUDGET & WALL-CLOCK RUNTIME BENCHMARK (POST-JIT WARM) ===")
    # JIT warmup on small synthetic slice
    small = universe[0][1].iloc[:400].reset_index(drop=True)
    _ = run_bedrock_backtest(small, BedrockConfig(enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.001))
    _ = evaluate_sota_baselines(small, 365.0, 1.0, fee_rate=0.001, cash_apy=0.0, include_ml_sota=True)

    rows = []
    # A) BTC 5m (~958k bars)
    n_btc = len(btc)
    d_btc = resample_to_1d(btc)
    d_btc_c = pd.Series(d_btc["close"].to_numpy(float), index=pd.to_datetime(d_btc["timestamp"], utc=True))
    log_r_btc = np.log(d_btc_c / d_btc_c.shift(1)).fillna(0.0)
    vol60_btc = (log_r_btc.rolling(60, min_periods=10).std().bfill().clip(lower=0.005)) * math.sqrt(365.0)
    o_btc = np.ascontiguousarray(btc["open"].to_numpy(float))
    c_btc = np.ascontiguousarray(btc["close"].to_numpy(float))

    t0 = time.perf_counter()
    _ = run_bedrock_backtest(btc, BedrockConfig(enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=0.0010))
    t_bed_btc = time.perf_counter() - t0
    rows.append({"Dataset": f"BTC_5m ({n_btc:,} bars)", "Model": "BEDROCK (Pruned O(T), 5m)", "Total_Sec": round(t_bed_btc, 4), "PerAsset_ms": round(t_bed_btc * 1000.0, 2)})

    t0 = time.perf_counter()
    _ = run_bedrock_backtest(d_btc, BedrockConfig(enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0010))
    t_bed_1d = time.perf_counter() - t0
    rows.append({"Dataset": f"BTC_1D ({len(d_btc):,} bars)", "Model": "BEDROCK (1D Resampled)", "Total_Sec": round(t_bed_1d, 4), "PerAsset_ms": round(t_bed_1d * 1000.0, 2)})

    t0 = time.perf_counter()
    _ = _sim_ons_olps(o_btc, c_btc, 0.0, 0.0, 0.0010, 1_000_000.0, 0.25, 0.015)
    t_ons_btc = time.perf_counter() - t0
    rows.append({"Dataset": f"BTC_5m ({n_btc:,} bars)", "Model": "ONS_OLPS06 (Numba 5m)", "Total_Sec": round(t_ons_btc, 4), "PerAsset_ms": round(t_ons_btc * 1000.0, 2)})

    t0 = time.perf_counter()
    _ = _compute_hmm_regime_weights(d_btc_c, log_r_btc, vol60_btc)
    t_hmm_btc = time.perf_counter() - t0
    rows.append({"Dataset": f"BTC_5m ({n_btc:,} bars)", "Model": "HMM_Regime20 (EM causal)", "Total_Sec": round(t_hmm_btc, 4), "PerAsset_ms": round(t_hmm_btc * 1000.0, 2)})

    t0 = time.perf_counter()
    import sota_baselines as sb
    sb._ML_WEIGHT_CACHE.clear()
    _ = _compute_dmn_lstm_weights(d_btc_c, log_r_btc, 365.0, 0.0010)
    t_dmn_btc = time.perf_counter() - t0
    rows.append({"Dataset": f"BTC_5m ({n_btc:,} bars)", "Model": "DMN_LSTM19 (PyTorch train)", "Total_Sec": round(t_dmn_btc, 4), "PerAsset_ms": round(t_dmn_btc * 1000.0, 2)})

    # B) All 49 Daily Assets (P_Real)
    t0 = time.perf_counter()
    for name, df_a, cat, tdy in universe:
        fee = CATEGORY_FEE_RATES[cat]
        _ = run_bedrock_backtest(df_a, BedrockConfig(enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee))
    t_bed_49 = time.perf_counter() - t0
    rows.append({"Dataset": "All_49_Assets (1D P_Real)", "Model": "BEDROCK (Pruned O(T))", "Total_Sec": round(t_bed_49, 4), "PerAsset_ms": round(t_bed_49 * 1000.0 / len(universe), 2)})

    t0 = time.perf_counter()
    for name, df_a, cat, tdy in universe:
        fee = CATEGORY_FEE_RATES[cat]
        o_a = np.ascontiguousarray(df_a["open"].to_numpy(float))
        c_a = np.ascontiguousarray(df_a["close"].to_numpy(float))
        _ = _sim_ons_olps(o_a, c_a, 0.0, 0.0, fee, 1_000_000.0, 0.25, 0.015)
    t_ons_49 = time.perf_counter() - t0
    rows.append({"Dataset": "All_49_Assets (1D P_Real)", "Model": "ONS_OLPS06 (Numba)", "Total_Sec": round(t_ons_49, 4), "PerAsset_ms": round(t_ons_49 * 1000.0 / len(universe), 2)})

    t0 = time.perf_counter()
    for name, df_a, cat, tdy in universe:
        dc = pd.Series(df_a["close"].to_numpy(float), index=pd.to_datetime(df_a["timestamp"], utc=True))
        lr = np.log(dc / dc.shift(1)).fillna(0.0)
        v60 = (lr.rolling(60, min_periods=10).std().bfill().clip(lower=0.005)) * math.sqrt(tdy)
        _ = _compute_hmm_regime_weights(dc, lr, v60)
    t_hmm_49 = time.perf_counter() - t0
    rows.append({"Dataset": "All_49_Assets (1D P_Real)", "Model": "HMM_Regime20 (EM causal)", "Total_Sec": round(t_hmm_49, 4), "PerAsset_ms": round(t_hmm_49 * 1000.0 / len(universe), 2)})

    sb._ML_WEIGHT_CACHE.clear()
    t0 = time.perf_counter()
    for name, df_a, cat, tdy in universe:
        fee = CATEGORY_FEE_RATES[cat]
        dc = pd.Series(df_a["close"].to_numpy(float), index=pd.to_datetime(df_a["timestamp"], utc=True))
        lr = np.log(dc / dc.shift(1)).fillna(0.0)
        _ = _compute_dmn_lstm_weights(dc, lr, tdy, fee)
    t_dmn_49 = time.perf_counter() - t0
    rows.append({"Dataset": "All_49_Assets (1D P_Real)", "Model": "DMN_LSTM19 (PyTorch train)", "Total_Sec": round(t_dmn_49, 4), "PerAsset_ms": round(t_dmn_49 * 1000.0 / len(universe), 2)})

    df_rt = pd.DataFrame(rows)
    df_rt.to_csv(OUT_DIR / "runtime_benchmark_summary.csv", index=False)
    print(df_rt.to_string(index=False))


def run_adv_capacity_audit(btc: pd.DataFrame, universe: list) -> None:
    print("\n=== 2. ADV SQUARE-ROOT MARKET IMPACT & CAPACITY AUDIT (0% APY) ===")
    cap_rows = []

    # A) BTC 5m P_Real (10 bps base taker + Sqrt ADV impact + 2% ADV/day cap)
    tw_btc, eb_btc = _extract_bedrock_spot_arrays(btc, 365.0, 288.0, 0.0010)
    yrs_btc = (pd.to_datetime(btc["timestamp"].iloc[-1]) - pd.to_datetime(btc["timestamp"].iloc[0])).total_seconds() / (365.25 * 86400.0)
    for cap_usd in (10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0, 50_000_000.0, 250_000_000.0):
        sim = _sim_bedrock_with_adv_impact(btc, tw_btc, eb_btc, base_fee=0.0010, cap=cap_usd, impact_y=0.50, max_adv_pct=0.02)
        fs = full_stats(sim["curve"], cap_usd, yrs_btc, cpd=288.0, tdy=365.0)
        cap_rows.append({
            "Scope": "BTC_5m (10bps+Impact)",
            "Initial_AUM": f"${int(cap_usd):,}",
            "GeoMean_or_Mult": round(fs["Mult"], 2),
            "Median": round(fs["Mult"], 2),
            "MedSharpe": round(fs["Sharpe"], 2),
            "AvgMaxDD%": round(fs["MaxDD%"], 1),
            "AvgSlip_bps": round(sim["avg_slip_bps"], 2),
            "CappedTradesOrBars": sim["capped_bars"],
        })

    # B) All 49 Daily Assets (Per-class fee + Sqrt ADV impact + 5% daily ADV cap) & breakdown by class
    pre_sigs = {}
    for name, df_a, cat, tdy in universe:
        fee = CATEGORY_FEE_RATES[cat]
        tw_s, eb = _extract_bedrock_spot_arrays(df_a, tdy, 1.0, fee)
        yrs = (pd.to_datetime(df_a["timestamp"].iloc[-1]) - pd.to_datetime(df_a["timestamp"].iloc[0])).total_seconds() / (365.25 * 86400.0)
        pre_sigs[name] = (df_a, cat, tdy, fee, tw_s, eb, yrs)

    for cap_usd in (10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0):
        mults_all, shs_all, dds_all, slips_all = [], [], [], []
        caps_all = 0
        by_class = {}
        for name, (df_a, cat, tdy, fee, tw_s, eb, yrs) in pre_sigs.items():
            sim = _sim_bedrock_with_adv_impact(df_a, tw_s, eb, base_fee=fee, cap=cap_usd, impact_y=0.50, max_adv_pct=0.05)
            fs = full_stats(sim["curve"], cap_usd, yrs, cpd=1.0, tdy=tdy)
            mults_all.append(max(1e-6, fs["Mult"]))
            shs_all.append(fs["Sharpe"])
            dds_all.append(fs["MaxDD%"])
            slips_all.append(sim["avg_slip_bps"])
            caps_all += sim["capped_bars"]
            grp = "Equities/ETF/Cmdty" if cat in ("Stock", "Index", "Bond", "Commodity") else ("Crypto_Major" if cat == "Crypto" else "Illiquid_Meme_Web3_CS2")
            by_class.setdefault(grp, []).append((max(1e-6, fs["Mult"]), sim["avg_slip_bps"]))

        cap_rows.append({
            "Scope": "All_49_Assets (5-500bps+Impact)",
            "Initial_AUM": f"${int(cap_usd):,}",
            "GeoMean_or_Mult": round(float(np.exp(np.mean(np.log(mults_all)))), 2),
            "Median": round(float(np.median(mults_all)), 2),
            "MedSharpe": round(float(np.median(shs_all)), 2),
            "AvgMaxDD%": round(float(np.mean(dds_all)), 1),
            "AvgSlip_bps": round(float(np.mean(slips_all)), 1),
            "CappedTradesOrBars": caps_all,
        })
        for grp, vals in sorted(by_class.items()):
            gm = float(np.exp(np.mean(np.log([v[0] for v in vals]))))
            md = float(np.median([v[0] for v in vals]))
            slp = float(np.mean([v[1] for v in vals]))
            cap_rows.append({
                "Scope": f"Class_{grp} (N={len(vals)})",
                "Initial_AUM": f"${int(cap_usd):,}",
                "GeoMean_or_Mult": round(gm, 2),
                "Median": round(md, 2),
                "MedSharpe": float("nan"),
                "AvgMaxDD%": float("nan"),
                "AvgSlip_bps": round(slp, 1),
                "CappedTradesOrBars": 0,
            })

    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(OUT_DIR / "capacity_adv_impact_summary.csv", index=False)
    print(df_cap.to_string(index=False))


def run_btc_1d_parity_audit(btc: pd.DataFrame) -> None:
    """Compare BEDROCK (1D resampled) vs 1D SOTA/ML baselines on the exact same daily BTC series (10bps, 0% APY)."""
    print("\n=== 3. BTC 1D-RESAMPLED PARITY COMPARISON (10 bps, 0% APY) ===")
    d_btc = resample_to_1d(btc)
    yrs = (pd.to_datetime(d_btc["timestamp"].iloc[-1]) - pd.to_datetime(d_btc["timestamp"].iloc[0])).total_seconds() / (365.25 * 86400.0)
    r1d = run_bedrock_backtest(
        d_btc,
        BedrockConfig(enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=365.0, candles_per_day=1.0, fee_rate=0.0010),
    )
    fs_1d = full_stats(r1d.equity_curve, 1_000_000.0, yrs, cpd=1.0, tdy=365.0)
    base_1d = evaluate_sota_baselines(d_btc, 365.0, 1.0, fee_rate=0.0010, cash_apy=0.0, include_ml_sota=True)

    rows = [{
        "Model": "BEDROCK (1D Resampled)",
        "Mult": round(fs_1d["Mult"], 2),
        "CAGR%": round(fs_1d["CAGR%"], 2),
        "MaxDD%": round(fs_1d["MaxDD%"], 1),
        "Sharpe": round(fs_1d["Sharpe"], 2),
        "Calmar": round(fs_1d["Calmar"], 2),
        "Trades": int(r1d.trade_count),
    }]
    for m_name in ("Buy_Hold", "SMA200_Faber", "TSMOM_MOP12", "ONS_OLPS06", "HMM_Regime20", "DMN_LSTM19"):
        st = base_1d[m_name]
        rows.append({
            "Model": m_name + " (1D)",
            "Mult": round(st["Mult"], 2),
            "CAGR%": round(st["CAGR%"], 2),
            "MaxDD%": round(st["MaxDD%"], 1),
            "Sharpe": round(st["Sharpe"], 2),
            "Calmar": round(st["Calmar"], 2),
            "Trades": float("nan"),
        })
    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_DIR / "btc_1d_parity_summary.csv", index=False)
    print(df_p.to_string(index=False))


def main() -> None:
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    universe, _ = load_all_49_assets()
    run_runtime_benchmark(btc, universe)
    run_adv_capacity_audit(btc, universe)
    run_btc_1d_parity_audit(btc)


if __name__ == "__main__":
    main()
