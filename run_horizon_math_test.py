"""Ablation of Trend Horizon Scales: 27d vs 90d vs 180d vs 1080d vs Scale-Free Log-Ladder vs Math-Adaptive IR.

Tests across ALL 49 Real Assets + ALL 49 Inverted 1/P Mirrors (= 98 Benchmarks, plus BTC 2017-2026 & 2020-2026):
  1) M_27_Short     : {7, 14, 27}
  2) M_90_Medium    : {14, 30, 60, 90}
  3) M_180_Curr     : {14, 30, 90, 180} (Current CVT-H)
  4) M_1080_Macro   : {90, 180, 360, 720, 1080}
  5) ScaleFree_Log  : Uniform over full log-spaced ladder {7, 14, 27, 60, 90, 180, 360, 720, 1080}
  6) Math_Adaptive  : Strictly causal Softmax-IR over full ladder {7..1080} (lets math choose best scale live!)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from cvt_hk_engine import CVTHKConfig, _extract_signals, _sim_cvt_unified, prepare_cvt_features
from run_massive_realworld_audit import full_stats
from run_random_horizon_and_exotic_audit import fetch_cs2_skin_1d, fetch_yahoo_robust, resample_to_1d
from run_symmetry_audit import invert_ohlcv

DATA_DIR = Path(__file__).resolve().parent / "data"
LADDER = (7, 14, 27, 60, 90, 180, 360, 720, 1080)


@njit(cache=True)
def _compute_adaptive_ladder_tsmom(sig_mat: np.ndarray, r_arr: np.ndarray, valid_mat: np.ndarray):
    """Compute:
       - scale_free_log: equal weight across all available horizons in ladder
       - math_adaptive : strictly causal EWMA IR-weighted blend across all available horizons!"""
    K, n_d = sig_mat.shape
    out_sf = np.zeros(n_d, np.float64)
    out_ad = np.zeros(n_d, np.float64)
    avg_best_k = np.zeros(n_d, np.float64)
    ks = np.array([7.0, 14.0, 27.0, 60.0, 90.0, 180.0, 360.0, 720.0, 1080.0])

    ew_mean = np.zeros(K, np.float64)
    ew_var = np.full(K, 1e-4, np.float64)
    alpha_ir = 2.0 / 121.0  # ~120d evaluation window for horizon selection

    for i in range(n_d):
        # 1) Scale-free uniform over valid horizons
        s_sf = 0.0
        cnt_v = 0
        for k in range(K):
            if valid_mat[k, i]:
                s_sf += sig_mat[k, i]
                cnt_v += 1
        if cnt_v > 0:
            out_sf[i] = max(-1.0, min(1.0, (s_sf / cnt_v) / 1.2))

        # 2) Causal Math-Adaptive Softmax over trailing IR (computed strictly BEFORE observing r_arr[i]!)
        max_sc = -1e18
        scores = np.empty(K, np.float64)
        for k in range(K):
            if valid_mat[k, i]:
                ir_k = ew_mean[k] / math.sqrt(max(1e-8, ew_var[k]))
                sc = min(2.0, max(-2.0, ir_k * 4.0))
            else:
                sc = -1e9
            scores[k] = sc
            if valid_mat[k, i] and sc > max_sc:
                max_sc = sc

        if cnt_v > 0:
            sw = 0.0
            ws = np.zeros(K, np.float64)
            for k in range(K):
                if valid_mat[k, i]:
                    w = math.exp(scores[k] - max_sc)
                    ws[k] = w
                    sw += w
            val = 0.0
            ek = 0.0
            for k in range(K):
                if valid_mat[k, i]:
                    wk = ws[k] / sw
                    val += wk * sig_mat[k, i]
                    ek += wk * ks[k]
            out_ad[i] = max(-1.0, min(1.0, val / 1.2))
            avg_best_k[i] = ek

        # Now update trailing IR using realized return r_arr[i] on previous bar's signal sig_mat[k, i-1]!
        if i > 0:
            for k in range(K):
                if valid_mat[k, i - 1]:
                    pnl = sig_mat[k, i - 1] * r_arr[i]
                    ew_mean[k] = (1.0 - alpha_ir) * ew_mean[k] + alpha_ir * pnl
                    diff = pnl - ew_mean[k]
                    ew_var[k] = (1.0 - alpha_ir) * ew_var[k] + alpha_ir * (diff * diff)

    return out_sf, out_ad, avg_best_k


def eval_horizon_variants(df: pd.DataFrame, tdy: float, cap: float = 1_000_000.0, fee: float = 0.0002) -> dict:
    cfg = CVTHKConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, trading_days_yr=tdy, candles_per_day=1.0, fee_rate=fee)
    feat = prepare_cvt_features(df, trading_days_yr=tdy, enable_1h_osc=False)

    d = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    log_ret = np.log(d / d.shift(1)).fillna(0.0)
    vol20 = log_ret.rolling(20, min_periods=5).std().fillna(0.025).clip(lower=0.004)
    n_d = len(d)

    sig_mat = np.zeros((len(LADDER), n_d), np.float64)
    valid_mat = np.zeros((len(LADDER), n_d), np.bool_)
    for idx_k, k in enumerate(LADDER):
        s = (np.log(d / d.shift(k)) / (vol20 * math.sqrt(float(k)))).clip(-1.5, 1.5)
        valid_mat[idx_k] = s.notna().to_numpy(bool)
        sig_mat[idx_k] = s.fillna(0.0).to_numpy(float)

    def fixed_subset(keys_w: list[tuple[int, float]]) -> pd.Series:
        acc = pd.Series(0.0, index=d.index)
        wsum = pd.Series(0.0, index=d.index)
        for k, w in keys_w:
            ik = LADDER.index(k)
            vm = valid_mat[ik].astype(float)
            acc += w * sig_mat[ik] * vm
            wsum += w * vm
        raw = (acc / wsum.replace(0.0, np.nan)).fillna(0.0)
        return (raw / 1.2).clip(-1.0, 1.0)

    ts_27 = fixed_subset([(7, 0.30), (14, 0.35), (27, 0.35)])
    ts_90 = fixed_subset([(14, 0.20), (27, 0.30), (60, 0.25), (90, 0.25)])
    ts_180 = fixed_subset([(14, 0.25), (27, 0.30), (90, 0.25), (180, 0.20)])
    ts_1080 = fixed_subset([(90, 0.20), (180, 0.25), (360, 0.25), (720, 0.15), (1080, 0.15)])

    sf_arr, ad_arr, eff_k_arr = _compute_adaptive_ladder_tsmom(sig_mat, np.ascontiguousarray(log_ret.to_numpy(float)), valid_mat)
    ts_sf = pd.Series(sf_arr, index=d.index)
    ts_ad = pd.Series(ad_arr, index=d.index)

    # Map all 6 shifted(1) tsmom series cleanly onto feat timestamps
    ind = pd.DataFrame({
        "ts_27": ts_27.shift(1).fillna(0.0),
        "ts_90": ts_90.shift(1).fillna(0.0),
        "ts_180": ts_180.shift(1).fillna(0.0),
        "ts_1080": ts_1080.shift(1).fillna(0.0),
        "ts_sf": ts_sf.shift(1).fillna(0.0),
        "ts_ad": ts_ad.shift(1).fillna(0.0),
    })
    ind.index = ind.index.normalize()
    mapped = ind.reindex(feat["timestamp"].dt.normalize()).ffill().bfill()

    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c = np.ascontiguousarray(feat["close"].to_numpy(float))
    n = len(c)
    dummy_z = np.zeros(n, np.float64)
    dummy_f = np.zeros(n, np.bool_)
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

    out = {"eff_k": float(np.mean(eff_k_arr[min(200, n_d - 1):])) if n_d > 0 else 180.0}
    bh = ((cap * (1.0 - fee)) / float(feat["open"].iloc[0])) * c
    out["Hold"] = full_stats(bh, cap, yrs)

    for nm, col in [("M27", "ts_27"), ("M90", "ts_90"), ("M180", "ts_180"), ("M1080", "ts_1080"), ("ScaleFree", "ts_sf"), ("MathAdapt", "ts_ad")]:
        f_tmp = feat.copy()
        f_tmp["tsmom"] = mapped[col].to_numpy(float)
        ts_ms, o, tw_s, eb, sch, te, pl, d_rat = _extract_signals(f_tmp, cfg)
        eq, _, _, _, _, _, _ = _sim_cvt_unified(
            ts_ms, o, h, l, c,
            tw_s, eb, sch, te, pl, d_rat,
            np.ascontiguousarray(f_tmp["hk_raw"].to_numpy(float)),
            np.ascontiguousarray(f_tmp["kal_sig"].to_numpy(float)),
            np.ascontiguousarray(f_tmp["jump_share"].to_numpy(float)),
            np.ascontiguousarray(f_tmp["borrow_apy"].to_numpy(float)),
            False, dummy_z, dummy_z, dummy_z, dummy_z, dummy_f,
            False, 1.0, False,
            cfg.cash_earn_apy / tdy, 0.0, 0.0, fee, cfg.maint_ml, cap,
        )
        out[nm] = full_stats(eq, cap, yrs)
    return out


def main() -> None:
    t0 = time.time()
    universe: list[tuple[str, str, pd.DataFrame, float]] = []
    for sym, key, cat in [
        ("btcusdt", "BTC", "Crypto"), ("ethusdt", "ETH", "Crypto"), ("solusdt", "SOL", "Crypto"),
        ("adausdt", "ADA", "Crypto"), ("dotusdt", "DOT", "Crypto"),
        ("dogeusdt", "DOGE", "Meme"), ("pepeusdt", "PEPE", "Meme"),
        ("paxgusdt", "PAXG", "Commodity"),
    ]:
        universe.append((key, cat, resample_to_1d(pd.read_parquet(DATA_DIR / f"{sym}_5m_full.parquet")), 365.0))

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
            universe.append((tk.replace("-USD", ""), cat, resample_to_1d(df), tdy))

    for fname, alias in [
        ("AK-47__Redline_(Field-Tested).csv", "CS2_AK_Redline"),
        ("AK-47__Asiimov_(Field-Tested).csv", "CS2_AK_Asiimov"),
        ("AWP__Fever_Dream_(Factory_New).csv", "CS2_AWP_Fever"),
        ("Glove_Case.csv", "CS2_GloveCase"),
        ("2020_RMR_Legends.csv", "CS2_RMR2020"),
    ]:
        df = fetch_cs2_skin_1d(fname, alias)
        if df is not None:
            universe.append((alias, "CS2_Skin", df, 365.0))

    normal_res = []
    mirror_res = []
    hl = {"BTC", "ETH", "SOL", "DOT", "DOGE", "NVDA", "TSLA", "SPY", "QQQ", "RIOT", "CS2_GloveCase"}
    hl_rows = []

    for key, cat, df, tdy in universe:
        rn = eval_horizon_variants(df, tdy)
        rm = eval_horizon_variants(invert_ohlcv(df), tdy)
        normal_res.append({"Asset": key, **rn})
        mirror_res.append({"Asset": f"{key}_Inv", **rm})
        if key in hl:
            hl_rows.append({
                "Asset": key,
                "Math_MeanK": f"{rn['eff_k']:.0f}d",
                "M27": f"{rn['M27']['Mult']:.2f}x ({rn['M27']['MaxDD%']:.0f}%)",
                "M90": f"{rn['M90']['Mult']:.2f}x ({rn['M90']['MaxDD%']:.0f}%)",
                "M180": f"{rn['M180']['Mult']:.2f}x ({rn['M180']['MaxDD%']:.0f}%)",
                "M1080": f"{rn['M1080']['Mult']:.2f}x ({rn['M1080']['MaxDD%']:.0f}%)",
                "ScaleFree": f"{rn['ScaleFree']['Mult']:.2f}x ({rn['ScaleFree']['MaxDD%']:.0f}%)",
                "MathAdapt": f"{rn['MathAdapt']['Mult']:.2f}x ({rn['MathAdapt']['MaxDD%']:.0f}%)",
            })

    print("\n=== KEY ASSETS HORIZON ABLATION: 27d vs 90d vs 180d vs 1080d vs SCALE-FREE vs MATH-ADAPTIVE ===")
    print(pd.DataFrame(hl_rows).to_string(index=False))

    agg = []
    for gname, lst in [("1.Normal_49", normal_res), ("2.Mirror_49", mirror_res), ("ALL_98_BENCH", normal_res + mirror_res)]:
        n = len(lst)
        for m in ["Hold", "M27", "M90", "M180", "M1080", "ScaleFree", "MathAdapt"]:
            ms = np.array([max(1e-9, r[m]["Mult"]) for r in lst])
            dds = np.array([r[m]["MaxDD%"] for r in lst])
            cagrs = np.array([r[m]["CAGR%"] for r in lst])
            b_180 = int(np.sum([r[m]["Mult"] > r["M180"]["Mult"] for r in lst]))
            agg.append({
                "Group(N)": f"{gname}({n})", "Horizon": m,
                "GeoMean": f"{float(np.exp(np.mean(np.log(ms)))):.2f}x",
                "Median": f"{np.median(ms):.2f}x",
                "MeanCAGR": f"{np.mean(cagrs):+.2f}%",
                "MeanMaxDD": f"{np.mean(dds):.1f}%",
                ">Hold": f"{int(np.sum([r[m]['Mult'] > r['Hold']['Mult'] for r in lst]))}/{n}",
                ">M180": f"{b_180}/{n}" if m != "M180" else "-",
            })
    print(f"\n=== ALL 98 BENCHMARKS VERDICT (49 NORMAL + 49 MIRRORS) [{time.time()-t0:.2f}s] ===")
    print(pd.DataFrame(agg).to_string(index=False))


if __name__ == "__main__":
    main()
