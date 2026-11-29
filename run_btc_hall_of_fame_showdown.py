"""Hall-of-Fame BTCUSDT Showdown: 2017-2026 (9.28y) vs 2020-2026 (~6.8y Modern Era).

Compares ALL top historical strategies from our entire research evolution apples-to-apples
(exact 5m intra-candle OHLC paths, 100% causal shift(1), $1.00M start per window, 0.02% fee, 4% cash earn):
  - Buy & Hold, Pure 50/50 Shannon
  - V2_ERLock_Spot, V4_Bayes_Limit
  - FlyingSaucer (8-Speed & Inf CVT, hand_semi=0.80)
  - Universal AutoTune Inf CVT
  - Grand Unified v2, I2_Schmitt_Shield
  - New Math/Lean Winners: U1_Smooth_Lean, U123_Clean, U123_LeanAsym
  - Leveraged Benchmarks: Margin V2 1.35x & 1.50x (for risk-return context)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_activation_and_saucer import _sim_transfer_test
from run_alt_meme_stock_study import _sim_universal_flex
from run_grand_unified_cvt import _sim_grand_unified
from run_jump_ideas_audit import _sim_jump_idea
from run_massive_realworld_audit import full_stats
from run_math_bounds_and_5upgrades import _sim_math_upgrade, prepare_u5_features
from run_math_v2_breakthrough import _sim_math_v2_engine
from run_spot_breakthrough_v4 import _sim_spot_v4, prepare_v4_features
from run_universal_autotune import _sim_universal_autotune

DATA_DIR = Path(__file__).resolve().parent / "data"


def run_window(feat: pd.DataFrame, title: str) -> None:
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(np.float64))
    h = np.ascontiguousarray(feat["high"].to_numpy(np.float64))
    l = np.ascontiguousarray(feat["low"].to_numpy(np.float64))
    c = np.ascontiguousarray(feat["close"].to_numpy(np.float64))

    tsc = np.ascontiguousarray(feat["trend_score"].to_numpy(np.float64))
    tsm = np.ascontiguousarray(feat["tsmom"].to_numpy(np.float64))
    v20 = np.ascontiguousarray(feat["vol20_d"].to_numpy(np.float64))
    dsv = np.ascontiguousarray(feat["down_semi"].to_numpy(np.float64))
    dsv_b = np.ascontiguousarray(feat["dsv_base_ann"].to_numpy(np.float64))
    er2 = np.ascontiguousarray(feat["er20"].to_numpy(np.float64))
    er3 = np.ascontiguousarray(feat["er30"].to_numpy(np.float64))
    erb = np.ascontiguousarray(feat["er_base"].to_numpy(np.float64))
    ci2 = np.ascontiguousarray(feat["ci20"].to_numpy(np.float64))
    vr = np.ascontiguousarray(feat["vr5"].to_numpy(np.float64))
    vrs = np.ascontiguousarray(feat["vr_slow"].to_numpy(np.float64))
    asym = np.ascontiguousarray(feat["asym_ratio"].to_numpy(np.float64))
    don = np.ascontiguousarray(feat["don_pos"].to_numpy(np.float64))

    pb = np.ascontiguousarray(feat["p_bull"].to_numpy(np.float64))
    pc = np.ascontiguousarray(feat["p_chop"].to_numpy(np.float64))
    pbr = np.ascontiguousarray(feat["p_bear"].to_numpy(np.float64))

    avs = np.ascontiguousarray(feat["ann_vol_slow"].to_numpy(np.float64))
    sr = np.ascontiguousarray(feat["spike_ratio"].to_numpy(np.float64))
    vsig = np.ascontiguousarray(feat["vol_sig"].to_numpy(np.float64))
    gap_sh = np.ascontiguousarray(feat["gap_share"].to_numpy(np.float64))
    tail_r = np.ascontiguousarray(feat["tail_ratio"].to_numpy(np.float64))
    z200_d = np.ascontiguousarray(feat["z200_d"].to_numpy(np.float64))
    kal_sig = np.ascontiguousarray(feat["kal_sig"].to_numpy(np.float64))
    sr_long = np.ascontiguousarray(feat["sr_long"].to_numpy(np.float64))
    tsc_bpv = np.ascontiguousarray(feat["tsc_bpv"].to_numpy(np.float64))
    jump_sh = np.ascontiguousarray(feat["jump_share"].to_numpy(np.float64))
    bpv_vol_d = np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(np.float64))
    dsv_bocpd = np.ascontiguousarray(feat["dsv_bocpd"].to_numpy(np.float64))
    ir_trend = np.ascontiguousarray(feat["ir_trend"].to_numpy(np.float64))
    kelly_tilt = np.ascontiguousarray(feat["kelly_tilt"].to_numpy(np.float64))

    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)
    cap = 1_000_000.0
    fee = 0.0002
    tdy = 365.0
    cy = 365.0 * 288.0

    models: list[tuple[str, str, np.ndarray]] = []
    # 0. Buy & Hold
    bh = ((cap * (1.0 - fee)) / float(o[0])) * c
    models.append(("00_Buy_And_Hold", "0x_Passive", bh))

    # 1. Pure 50/50 Shannon
    e50 = _sim_universal_flex(o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0, tdy, cy, fee, 0.04, cap)
    models.append(("01_Pure_50_50_Shannon", "0x_Spot", e50))

    # 2. V2_ERLock Spot (best of Gen-2)
    ev2_s = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.00, 0.40, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008, 0.0, 0.04, fee, 1.10, cap)
    models.append(("02_V2_ERLock_Spot", "0x_Spot_Hand", ev2_s))

    # 3. V4 Bayes + Limit + Asym (best of Gen-4)
    ev4 = _sim_spot_v4(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, asym, don, pb, pc, pbr, 0.50, 0.80, 0.020, 0.003, 0.25, True, 0.0015, fee, 0.04, cap)
    models.append(("03_V4_Bayes_Limit", "0x_Spot_Hand", ev4))

    # 4 & 5. Flying Saucer TSMOM35 + VolLeland (8-Speed & Inf CVT, hand_semi=0.80 — best hand-tuned Gen-5)
    es8 = _sim_transfer_test(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don, 0, 0.35, True, 8, 0.80, fee, 0.04, cap)
    es0 = _sim_transfer_test(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, er2, er3, ci2, vr, asym, don, 0, 0.35, True, 0, 0.80, fee, 0.04, cap)
    models.append(("04_Saucer_8Speed(BTC)", "0x_Spot_Hand", es8))
    models.append(("05_Saucer_InfCVT(BTC)", "0x_Spot_Hand", es0))

    # 6. Universal AutoTune Inf CVT (zero per-asset tuning Gen-6)
    euni = _sim_universal_autotune(ts_ms, o, h, l, c, tsc, tsm, v20, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, 0.30, 0, fee, 0.04, cap)
    models.append(("06_Universal_Inf_CVT", "0x_AutoTune", euni))

    # 7. Grand Unified v2 (with 5m VolFlow + HyperSpike + CalmFloor Gen-7)
    egu2 = _sim_grand_unified(o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, tdy, cy, fee, 0.04, cap)
    models.append(("07_Grand_Unified_v2", "0x_AutoTune", egu2))

    # 8. I2_Schmitt_Shield (Jump Audit Winner on BTC)
    ei2 = _sim_jump_idea(ts_ms, o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, gap_sh, tail_r, z200_d, kal_sig, sr_long, 2, tdy, cy, fee, cap)
    models.append(("08_I2_Schmitt_Shield", "0x_AutoTune", ei2))

    # 9, 10, 11. New Lean/Math Upgrades (Gen-8)
    eu1 = _sim_math_upgrade(ts_ms, o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, gap_sh, tail_r, z200_d, kal_sig, sr_long, tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, 1, tdy, cy, fee, cap)
    eu123 = _sim_math_upgrade(ts_ms, o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, gap_sh, tail_r, z200_d, kal_sig, sr_long, tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, 7, tdy, cy, fee, cap)
    euasym = _sim_math_upgrade(ts_ms, o, h, l, c, tsc, tsm, v20, avs, sr, vsig, dsv, dsv_b, er2, er3, erb, ci2, vr, vrs, asym, don, gap_sh, tail_r, z200_d, kal_sig, sr_long, tsc_bpv, jump_sh, bpv_vol_d, dsv_bocpd, ir_trend, kelly_tilt, 9, tdy, cy, fee, cap)
    models.append(("09_U1_Smooth_Lean", "0x_LeanMath", eu1))
    models.append(("10_U123_Clean", "0x_LeanMath", eu123))
    models.append(("11_U123_LeanAsym", "0x_LeanMath", euasym))

    # 12 & 13. Margin V2 benchmarks (1.35x & 1.50x, ~10.5%/yr borrow)
    em135 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.35, 0.50, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008, 0.000012, 0.04, fee, 1.10, cap)
    em150 = _sim_math_v2_engine(ts_ms, o, h, l, c, tsc, dsv, er2, er3, ci2, vr, 0, 1.50, 0.50, 0.80, 1.0, 0.25, 56.0, 0.015, 0.008, 0.000012, 0.04, fee, 1.10, cap)
    models.append(("12_Margin_V2_1.35x", "Margin_Hand", em135))
    models.append(("13_Margin_V2_1.50x", "Margin_Hand", em150))

    rows = []
    for nm, typ, eq in models:
        s = full_stats(eq, cap, yrs)
        rows.append({
            "Strategy": nm,
            "Type": typ,
            "Final_$M": f"${s['FinalM']:6.2f}M",
            "Mult": f"{s['Mult']:6.2f}x",
            "CAGR%": f"{s['CAGR%']:6.2f}%",
            "AvgDD%": f"{s['AvgDD%']:5.2f}%",
            "MaxDD%": f"{s['MaxDD%']:5.2f}%",
            "Calmar": f"{s['Calmar']:6.2f}",
        })
    print(f"\n=== BTCUSDT {title} ({yrs:.2f}y: {feat['timestamp'].iloc[0].strftime('%Y-%m-%d')} -> {feat['timestamp'].iloc[-1].strftime('%Y-%m-%d')}) ===")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    feat_u5 = prepare_u5_features(df, 365.0)
    feat_v4 = prepare_v4_features(df)
    for col in ("p_bull", "p_chop", "p_bear"):
        feat_u5[col] = feat_v4[col].to_numpy(float)

    run_window(feat_u5, "2017-2026 FULL HISTORY")
    sub_2020 = feat_u5[feat_u5["timestamp"] >= "2020-01-01"].reset_index(drop=True)
    run_window(sub_2020, "2020-2026 INSTITUTIONAL ERA")
    print(f"\nCompleted in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
