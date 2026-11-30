"""Generate publication-quality vector PDF and PNG figures for the ACM ICAIF / JFDS manuscript."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "paper" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from cvt_hk_engine import BedrockConfig, run_bedrock_backtest
from market_utils import DATA_DIR, invert_ohlcv, make_valley_mirror, stitch_mirror
from sota_baselines import evaluate_sota_baselines

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_btc_4topologies() -> None:
    btc = pd.read_parquet(DATA_DIR / "btcusdt_5m_full.parquet").sort_values("timestamp").reset_index(drop=True)
    topos = [
        ("1. Real History P (2017-2026)", lambda d: d),
        ("2. Bear Mirror 1/P", invert_ohlcv),
        ("3. Mountain (P -> 1/P)", stitch_mirror),
        ("4. Valley (1/P -> P)", make_valley_mirror),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4), sharex=False)
    palette = {
        "BEDROCK": ("#0b5394", "-", 1.9, "BEDROCK (Pruned)"),
        "TSMOM_MOP12": ("#e69138", "--", 1.3, "TSMOM (MOP12)"),
        "DMN_LSTM19": ("#674ea7", "-.", 1.3, "DMN LSTM (Lim19)"),
        "Shannon_50_50": ("#38761d", ":", 1.4, "Shannon 50/50"),
        "HMM_Regime20": ("#a64d79", "--", 1.1, "HMM Regime"),
        "Buy_Hold": ("#777777", "-", 1.0, "Buy & Hold"),
    }

    for ax, (title, mk_fn) in zip(axes.flat, topos):
        df_t = mk_fn(btc)
        sota = evaluate_sota_baselines(df_t, 365.0, 288.0, fee_rate=0.0010, cash_apy=0.0, return_curves=True)
        rb = run_bedrock_backtest(
            df_t,
            BedrockConfig(enable_turbo=False, enable_reserve_gold=False, enable_1h_osc=False, cash_earn_apy=0.0, trading_days_yr=365.0, candles_per_day=288.0, fee_rate=0.0010),
        )
        curves = {**{k: sota[k]["Curve"] for k in ("Buy_Hold", "TSMOM_MOP12", "Shannon_50_50", "HMM_Regime20", "DMN_LSTM19")}, "BEDROCK": rb.equity_curve}
        step = max(1, len(df_t) // 450)
        x_yrs = np.linspace(0.0, (len(df_t) / 288.0) / 365.0, len(df_t))[::step]

        for k in ("Buy_Hold", "HMM_Regime20", "Shannon_50_50", "DMN_LSTM19", "TSMOM_MOP12", "BEDROCK"):
            col, ls, lw, lbl = palette[k]
            y = np.maximum(0.01, curves[k][::step] / 1_000_000.0)
            end_m = curves[k][-1] / 1_000_000.0
            ax.plot(x_yrs, y, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({end_m:.1f}x)")

        ax.set_yscale("log")
        if title.startswith("2."):
            ax.set_ylim(0.025, 11.0)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Wealth Multiple (log)")
        ax.set_xlabel("Elapsed Years")
        ax.grid(True, which="major", alpha=0.22, linewidth=0.5)
        ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.4)

    fig.suptitle("BTC 5-Minute Wealth Trajectories Across 4 Topologies (10 bps Taker, 0% Cash APY)", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_btc_4topologies.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_btc_4topologies.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig2_ablation_and_plateau() -> None:
    ab = pd.read_csv(RES_DIR / "component_ablation_summary.csv")
    sens = pd.read_csv(RES_DIR / "parameter_sensitivity_btc5m.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3))

    # Left: Normalized component ablation across BTC 5m vs 49-Asset Mountain
    b10 = ab[ab["Dataset"] == "BTC5m_10bps_4%APY"]
    a49p = ab[ab["Dataset"] == "All49_P_Real"]
    a49m = ab[ab["Dataset"] == "All49_Mtn(P->1/P)"]
    common_stages = ["1.Base_Trend", "2.+BPV_Jump", "3.+BOCPD_Semi", "4.+Kalman_IR", "5.+Hermite_Schmitt", "6.+Shannon_Chop", "8.Full_Leland_BEDROCK"]
    x = np.arange(len(common_stages))
    short_lbl = ["Base", "+BPV", "+BOCPD", "+Kalman\n+IR", "+Hermite\nSchmitt", "+Shannon\nChop", "+Leland\nBand"]

    m_btc = [float(b10[b10["Stage"] == s]["Mult"].iloc[0]) for s in common_stages]
    m_49p = [float(a49p[a49p["Stage"] == s]["Mult"].iloc[0]) for s in common_stages]
    m_49m = [float(a49m[a49m["Stage"] == s]["Mult"].iloc[0]) for s in common_stages]

    ax1.plot(x, np.array(m_btc) / m_btc[0], "o-", color="#0b5394", lw=1.7, label="BTC 5m (10bps, /Base)")
    ax1.plot(x, np.array(m_49p) / m_49p[0], "s-", color="#38761d", lw=1.7, label="49-Asset P GeoMean (/Base)")
    ax1.plot(x, np.array(m_49m) / m_49m[0], "^-", color="#b45f06", lw=1.7, label="49-Asset Mtn GeoMean (/Base)")
    ax1.axhline(1.0, color="#888", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_lbl, fontsize=6.7)
    ax1.set_ylabel("Relative Multiple vs. Stage 1 (Base)")
    ax1.set_title("(a) Layer Ablation: Cross-Asset vs. Single-BTC", fontweight="bold")
    ax1.grid(True, alpha=0.22, lw=0.5)
    ax1.legend(loc="upper left", frameon=True, fontsize=6.8)

    # Right: +/-20% Parameter Jitter Plateau
    oat = sens[sens["Perturbation"].str.contains("_x0.80|_x1.20")]
    jnt = sens[sens["Perturbation"].str.startswith("JointRand_")]
    bp = ax2.boxplot(
        [oat["Mult_2bps"].values, jnt["Mult_2bps"].values, oat["Mult_10bps"].values, jnt["Mult_10bps"].values],
        tick_labels=["1D +/-20%\n(2 bps)", "Joint +/-20%\n(2 bps)", "1D +/-20%\n(10 bps)", "Joint +/-20%\n(10 bps)"],
        patch_artist=True, widths=0.45,
    )
    colors = ["#9fc5e8", "#6fa8dc", "#f9cb9c", "#e69138"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    ax2.axhline(13.92, color="#cc0000", ls="--", lw=1.1, label="Buy & Hold (13.92x)")
    ax2.set_ylabel("BTC 5m Final Multiple (x)")
    ax2.set_title("(b) +/-20% Parameter Sensitivity Plateau", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.22, lw=0.5)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_and_plateau.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_ablation_and_plateau.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig3_all49_and_mc20y() -> None:
    s49 = pd.read_csv(RES_DIR / "assets_all49_sota_summary.csv")
    mc = pd.read_csv(RES_DIR / "future_20yr_montecarlo_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3))

    # Left: 49-Asset 0% APY P_Real Median vs AvgMaxDD%
    sub = s49[(s49["CashAPY%"] == 0.0) & (s49["Topology"] == "P_Real") & (~s49["Strategy"].str.endswith("_Au")) & (~s49["Strategy"].isin(["BEDROCK_Aurum", "BEDROCK_MAX"]))]
    offsets = {
        "BEDROCK": (-24, 7),
        "BEDROCK_MX": (7, 4),
        "Shannon_50_50": (-45, -3),
        "EG_Universal98": (6, 2),
        "ONS_OLPS06": (7, -6),
        "VolManaged_MM17": (6, 3),
        "DMN_LSTM19": (6, -2),
        "TSMOM_MOP12": (6, 3),
        "HMM_Regime20": (6, -2),
        "SMA200_Faber": (-12, 7),
        "Buy_Hold": (-16, 7),
        "SMA200_1.5x_Lev": (-32, 6),
    }
    for _, r in sub.iterrows():
        st = r["Strategy"]
        col = "#0b5394" if "BEDROCK" in st else ("#38761d" if "Shannon" in st else ("#674ea7" if st in ("DMN_LSTM19", "HMM_Regime20", "ONS_OLPS06") else "#666666"))
        mk = "*" if "BEDROCK" in st else ("D" if st in ("DMN_LSTM19", "HMM_Regime20", "ONS_OLPS06") else "o")
        sz = 95 if st == "BEDROCK" else (55 if st == "BEDROCK_MX" else 38)
        ax1.scatter(r["AvgMaxDD%"], r["Median"], color=col, marker=mk, s=sz, zorder=4 if "BEDROCK" in st else 3)
        short = st.replace("_MOP12", "").replace("_MM17", "").replace("_50_50", "").replace("_Universal98", "").replace("SMA200_", "")
        ax1.annotate(short, (r["AvgMaxDD%"], r["Median"]), textcoords="offset points", xytext=offsets.get(st, (5, 2)), fontsize=6.4)
    ax1.set_ylim(0.15, 3.22)
    ax1.set_xlim(40.0, 86.5)
    ax1.set_xlabel("Average Max Drawdown (%)")
    ax1.set_ylabel("Median Terminal Multiple (x)")
    ax1.set_title("(a) 49 Assets P_Real (5-500 bps, 0% APY)", fontweight="bold")
    ax1.grid(True, alpha=0.22, lw=0.5)

    # Right: 20-Year Monte Carlo @ 0% Cash APY
    worlds = ["1. ZeroDrift_RW (20y, mu=0%)", "2. Flat_OU_Chop (20y, range)", "4. Lost_Decade_Bear (20y,-91%)", "5b.DeMeaned_Bootstrap(0%drft)"]
    w_lbls = ["ZeroDrift\nRW", "Flat OU\nChop", "Lost Decade\nBear", "De-Meaned\nBootstrap"]
    models = [("Buy_Hold", "#888888"), ("TSMOM_MOP12", "#e69138"), ("Shannon_50_50", "#38761d"), ("BEDROCK", "#0b5394")]
    x = np.arange(len(worlds))
    w_bar = 0.19
    mc0 = mc[mc["CashAPY%"] == 0.0]
    for idx, (mname, col) in enumerate(models):
        vals = [float(mc0[(mc0["FutureRegime"] == w) & (mc0["Model"] == mname)]["GeoMean"].iloc[0]) for w in worlds]
        ax2.bar(x + (idx - 1.5) * w_bar, vals, width=w_bar, color=col, label=mname.replace("_MOP12", "").replace("_50_50", ""))
    ax2.axhline(1.0, color="#222", ls="--", lw=0.9, label="0% Cash (1.00x)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(w_lbls, fontsize=7.0)
    ax2.set_ylabel("20-Year GeoMean Multiple (log)")
    ax2.set_title("(b) 20-Year Unseen Monte Carlo (0% Cash APY)", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.22, lw=0.5)
    ax2.legend(loc="upper left", frameon=True, fontsize=6.4, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_all49_and_mc20y.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_all49_and_mc20y.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_btc_4topologies()
    make_fig2_ablation_and_plateau()
    make_fig3_all49_and_mc20y()
    print("Generated all 3 vector PDF + PNG figures in", FIG_DIR)
