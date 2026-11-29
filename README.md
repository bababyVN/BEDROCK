# BEDROCK: Formalized Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly Allocation

[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-Safety%20%26%20Algebra%20(0%20sorry)-2ea44f)](proofs/BEDROCK.lean)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](cvt_hk_engine.py)
[![SOTA Benchmarks](https://img.shields.io/badge/Benchmarks-Taker%20%2B%200%25%20APY%20%2B%20Ablation-orange)](sota_baselines.py)

**BEDROCK** is a strictly causal ($\mathcal{F}_{t-1}$) quantitative portfolio controller evaluated under **realistic `10–30 bps` taker execution**, **`0%` cash APY** interest-stripped controls, **topologically symmetric Gold inversions**, **8-step component ablation**, **4 chronological sub-periods (`2017–2026`)**, **$\pm 20\%$ joint parameter perturbations**, and a **100% de-meaned (`0%` drift) 20-year block bootstrap**.

- **Repository:** [https://github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)
- **Paper (Markdown + Appendix A):** [`paper/BEDROCK_Paper.md`](paper/BEDROCK_Paper.md)
- **Paper (LaTeX + Appendix A):** [`paper/BEDROCK_Paper.tex`](paper/BEDROCK_Paper.tex)
- **Paper (Compiled PDF):** [`paper/BEDROCK_Paper.pdf`](paper/BEDROCK_Paper.pdf)
- **Lean 4 Proofs (Safety & Algebraic Invariants, `0 sorry`):** [`proofs/BEDROCK.lean`](proofs/BEDROCK.lean)
- **Interactive Real-Time Wealth & DCA Simulator UI:** [`bedrock_app.py`](bedrock_app.py) (`streamlit run bedrock_app.py`)

---

## Core Empirical Summary

### 1. BTC-USDT 5m Across 4 Topologies — Realistic `10 bps` Taker (`4%` & `0%` Cash APY)
*(From [`paper/results/btc_4topologies_sota_vs_bedrock.csv`](paper/results/btc_4topologies_sota_vs_bedrock.csv) & [`paper/results/btc_5m_fee_cash_ablation.csv`](paper/results/btc_5m_fee_cash_ablation.csv))*

| Strategy | **10bps / 4% APY:** $P$ (CAGR, Sh) | $1/P$ | Mtn ($P\!\to\!1/P$) | Val ($1/P\!\to\!P$) | **10bps / 0% APY:** $P$ (Sh) | $1/P$ | Mtn | Val |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Buy_Hold` | 13.92x (32.8%, Sh 0.76) | 0.07x | 1.00x | 1.00x | 13.92x (Sh 0.76) | 0.07x | 1.00x | 1.00x |
| `SMA200_Faber` | 16.22x (35.0%, Sh 0.86) | 1.56x | 14.83x | 15.10x | 13.70x (Sh 0.82) | 1.26x | 10.02x | 10.29x |
| `TSMOM_MOP12` | 10.24x (28.5%, Sh 1.15) | **3.12x** | 28.19x | 40.29x | 8.08x (Sh 1.05) | **2.38x** | 16.92x | 24.24x |
| `Shannon_50_50` | 8.43x (25.8%, Sh 0.85) | 0.59x | 4.98x | 4.98x | 6.87x (Sh 0.79) | 0.49x | 3.39x | 3.39x |
| **`BEDROCK` (0x)** | **34.16x (46.3%, Sh 1.24)** | 2.48x | **103.56x** | **81.23x** | **27.56x (Sh 1.17)** | 1.93x | **65.09x** | **51.01x** |
| **`BEDROCK_MX`** | **41.90x (49.5%, Sh 1.23)** | 2.48x | **127.03x** | **79.89x** | **33.77x (Sh 1.17)** | 1.93x | **79.74x** | **50.24x** |
| **`BEDROCK_Aurum`** *(matched Gold)* | **46.30x (51.1%, Sh 1.30)** | 1.93x | **112.90x** | **111.26x** | **40.39x (Sh 1.26)** | 1.60x | **80.98x** | **86.17x** |
| **`BEDROCK_MAX`** *(matched Gold)* | **56.65x (54.5%, Sh 1.29)** | 1.93x | **138.15x** | **109.62x** | **49.42x (Sh 1.25)** | 1.60x | **99.06x** | **84.97x** |

### 2. Robustness Highlights
- **30 bps Heavy Friction + 0% Cash APY (BTC 5m $P$):** `BEDROCK` **`17.16x`** (Sharpe `1.03`, DD `47.1%`) vs. `Buy_Hold` `13.89x` (`0.76`, `84.0%`), `Faber200` `11.67x`, `Shannon` `6.70x`; `+24h` (`288` bars) lag + `30 bps`: **`16.30x`** (`19.60x` MX).
- **49 Daily Assets (`5–500 bps` Fees, Fixed Mountain `Hold=1.00x`):** `Shannon_50_50` retains higher GeoMean (`4.60x` vs. `3.93x` on $P$), whereas `BEDROCK` leads **Median** return (`3.67x` vs. `3.01x` on $P$, `6.15x` vs. `5.79x` on Mtn, `6.16x` vs. `5.78x` on Val) with **`0/196` liquidations**.
- **Component Ablation (`10 bps`):** `Base_Trend` drops to `1.42x` GeoMean across 49 assets; `+Shannon_Chop`, `+Leland_Band`, `+BOCPD`, and `+Kalman_IR` generate the cross-asset alpha (`3.93x` $P$, `8.60x` Mtn), whereas `+KERS_1H` adds ~1,230 trades for near-zero gain at `10 bps` taker (`enable_1h_osc=False` recommended for taker venues).
- **4-Era Sub-Periods (`10 bps` Taker, `0%` APY):** Profitable across all `4/4` eras (`3.68x`, `4.75x`, `1.10x`, `1.43x`; `MX` `5.35x` / `1.55x`).
- **±20% Parameter Plateau & 100% De-Meaned 20y Bootstrap (`0%` APY):** Simultaneous $\pm 20\%$ jitter (`N=20`) yields `37.03x–42.40x` (`2 bps`) and `30.75x–35.62x` (`10 bps`); de-meaned 20y block bootstrap (`Hold = 0.99x`, `Cash = 1.00x`) yields **`19.62x`** (`Shannon 12.27x`, `TSMOM 4.18x`), while `Flat_OU_Chop` decays to `0.08x`.

---

## Reproduction

```powershell
lean proofs/BEDROCK.lean
python verify_warm_start_continuity.py
python tests/test_bedrock_dca.py
python tests/test_grid_engine.py
python run_sota_benchmarks.py
python run_ablation_and_4era_audit.py
python run_sensitivity_and_walkforward.py
python run_latency_slippage_stress.py
python run_future_20yr_mc_test.py
streamlit run bedrock_app.py
```
