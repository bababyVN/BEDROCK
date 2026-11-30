# BEDROCK: A Formally Verified Spot-Safe Capital Allocation Architecture and Multi-Topology Benchmark Across Trend, Mean-Reversion, and Machine Learning Baselines

> **Author:** Le Quang Huy (`lequanghuy564738@gmail.com`)  
> **ORCID:** [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664)  
> **Code & Reproducibility:** [github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
> **Formal Risk & Algebraic Invariants:** [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`Lean 4`, `0 sorry`)  
> **Econometric Significance Tests:** [`stat_tests.py`](../stat_tests.py) (Ledoit–Wolf, PSR/DSR, Hansen SPA)

---

## Abstract

We present **BEDROCK** (*Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly*), a strictly causal ($\mathcal{F}_{t-1}$) capital allocation controller paired with two primary contributions:
1. **Formal Safety Architecture:** Machine-checked Lean 4 proofs in [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`) establishing unit-interval spot bounds, non-negative solvency under finite fees, Lipschitz-2 smooth gate ramps, asymmetric crash exits, and zero-drift rebalancing bounds—explicitly separating deterministic structural invariants from empirical forecasting claims.
2. **Four-Topology Stress Evaluation Protocol:** Evaluation across Real History ($P$), Inverted Bear Mirror ($1/P$), $1.00\times$-anchored Mountain ($P \to 1/P$), and Valley ($1/P \to P$), alongside $0\%$ vs. $4\%$ cash APY ablations, $5\text{--}500\text{ bps}$ per-class friction schedules, econometric bootstrap tests, **Canonical Literature Baselines (1966–2017)**, and **Modern OLPS / Regime / Deep Learning Baselines (2006–2020)** (`ONS_OLPS06`, `HMM_Regime20`, PyTorch Sharpe-loss `DMN_LSTM19`).

Based on component ablation evidence, we permanently **prune** the redundant 1-hour oscillator (`KERS_1H`, `enable_1h_osc = False`), whose $+34.5\%$ increase in fill count ($3{,}566 \to 4{,}798$ trades) yields zero net Sharpe edge. Key empirical results:
- **BTC 5m (`10 bps` Taker, `0%` Cash APY):** Canonical `BEDROCK` achieves **27.53x** ($42.9\%$ CAGR, Sharpe **1.17**, MaxDD $44.8\%$) vs. `Buy_Hold` $13.92\times$ ($0.76$), `TSMOM_MOP12` $8.08\times$ ($1.05$), `Shannon_50_50` $6.87\times$ ($0.79$), `HMM_Regime20` $3.92\times$ ($0.69$), `ONS_OLPS06` $3.88\times$ ($0.56$), and `DMN_LSTM19` $2.30\times$ ($0.44$). At $4\%$ Cash APY (`10 bps`), `BEDROCK` achieves **34.12x** (Sharpe **1.23**, $\text{DSR}_{N=25}=0.970$, Hansen SPA $p=1.000$, Ledoit–Wolf $p=0.045$ vs. `Buy_Hold`, $p=0.004$ on Mountain), whereas stripping cash interest reduces single-asset $P$-only significance against `Buy_Hold` to $p=0.081$.
- **49 Daily Assets (`5–500 bps` Fees, `0%` APY):** `Shannon_50_50` ($3.92\times$) and `ONS_OLPS06` ($3.62\times$) retain higher cross-asset geometric means, whereas **BEDROCK achieves the highest median terminal wealth ($2.93\times$, CAGR $14.0\%$) and median Sharpe ($0.69$)** with **$0/196$ liquidations** (vs. $29/196$ at $4\%$ APY for `SMA200_1.5x_Lev`).
- **20-Year Unseen Monte Carlo (`0%` Cash APY) & Failure Modes:** On a $100\%$ de-meaned BTC bootstrap (`Buy_Hold` = $0.99\times$), `BEDROCK` delivers $19.62\times$ vs. `Shannon` $12.27\times$ and `TSMOM` $4.18\times$, while collapsing openly to $0.08\times$ under pure stationary Ornstein–Uhlenbeck chop where `Shannon_50_50` thrives ($2.04\times$).

---

## 1. Visual Figures

| BTC 5m 4-Topology Trajectories | Layer Ablation & $\pm 20\%$ Sensitivity Plateau | 49-Asset Risk/Return & 20y Monte Carlo |
|:---:|:---:|:---:|
| ![Fig 1](figures/fig1_btc_4topologies.png) | ![Fig 2](figures/fig2_ablation_and_plateau.png) | ![Fig 3](figures/fig3_all49_and_mc20y.png) |

---

## 2. Formal Mathematical Guarantees (Lean 4 Scope)

All theorems in [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`) verify **structural safety invariants and algebraic cost boundaries**, not future return forecasting:

1. **Spot Bounds & Discrete Solvency (`cvt_pipeline_unit`, `spot_zero_ruin_pos`, `discrete_jump_survival_iff`):** Recursive convex blends of $\mathcal{F}_{t-1}$ factors stay in $[0,1]$, keeping equity strictly positive for any finite friction $\tau < 1$ and positive asset gross return $R_t > 0$. Leverage $L > 1$ has discrete shock threshold $L < 1/\delta$.
2. **Lipschitz-2 Smooth Gate & Asymmetric Crash Exit (`hermiteRamp_monotone_and_lipschitz2`, `asymLaminar_fast_exit`, `short_kills_shannon`):** Cubic-quadratic Hermite blending bounds gate slope to $\le 2$, while asymmetric minimum-trend throttling exits downturns without fast-bounce whipsaw and non-negative spot bounds prevent negative harvesting on inverted paths.
3. **Zero-Drift Cycle Identity & Failure Conditions (`zero_drift_roundtrip_beats_hold`, `pathwise_energy_conservation`):** Rebalancing around symmetric flat cycles $(1+u)(1-d)=1$ earns excess multiple $1 + \frac{w(1-w)u^2}{1+u}$ over friction iff $\sigma^2 > 8 c_{\text{drag}}$. Exact failure occurs under zero variance, fee dominance, negative lag covariance ($2x_1x_2 < 0$, stationary OU chop), or low-drawdown secular trends favoring pure passive beta (`NVDA`, `SPY`).

---

## 3. Baseline Taxonomy & Execution Realism

- **Canonical Literature Baselines (1966–2017):** `Buy_Hold`, `GeoGrid_2pct`, `SMA200_Faber` (2007), `TSMOM_MOP12` (Moskowitz et al., 2012), `VolManaged_MM17` (Moreira & Muir, 2017), `Shannon_50_50` (Fernholz, 2002), `EG_Universal98` (Helmbold et al., 1998), and `SMA200_1.5x_Lev`.
- **Modern ML, Regime, & OLPS Baselines (2006–2020):**
  - `ONS_OLPS06` (Agarwal et al., ICML 2006): Online Newton Step log-wealth portfolio updater.
  - `HMM_Regime20` (Hamilton, 1989): Strictly causal expanding-window 2-state Markov EM regime posterior sizing.
  - `DMN_LSTM19` (Lim, Zohren, & Roberts, JFDS 2019): Causal expanding/rolling PyTorch Sharpe-loss Deep Momentum LSTM fed normalized multi-scale returns, MACD, and EWMA volatility.
- **Gold Reserve Parity:** Gold-reserve variants (`BEDROCK_Aurum`, `BEDROCK_MAX`) are benchmarked exclusively against Gold-equipped baselines (`TSMOM_Au`, `Shannon_Au`, `Faber_Au`, `VolMgd_Au`), applying the identical topological transformation ($1/\text{PAXG}$ on $1/P$ mirrors and stitched Mountain/Valley PAXG).
- **Realism Standards:** `1D` series trade at bar `open` with 4-point OHLC liquidation checks and per-class fees ($5\text{ bps}$ equities/ETFs/commodities, $15\text{ bps}$ crypto, $30\text{ bps}$ memes/NFTs/penny stocks, $500\text{ bps}$/side CS2 skins). Symmetric Mountain seams anchor strictly at $P_0^{\text{open}} P_T^{\text{close}}$ (`Buy_Hold` $= 1.00\times$ pre-fee across all 49 assets).

---

## 4. Empirical Benchmarks & Statistical Significance

### 4.1 BTC 5-Minute 4-Topology Performance (`10 bps` Taker)

| Strategy | $P$ (`4%`) | $1/P$ (`4%`) | Mtn (`4%`) | Val (`4%`) | $P$ (`0%`) | $1/P$ (`0%`) | Mtn (`0%`) | Val (`0%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Buy_Hold` | 13.92x (0.76) | 0.07x | 1.00x | 1.00x | 13.92x (0.76) | 0.07x | 1.00x | 1.00x |
| `SMA200_Faber` | 16.22x (0.86) | 1.56x | 14.83x | 15.10x | 13.70x (0.82) | 1.26x | 10.02x | 10.29x |
| `TSMOM_MOP12` | 10.24x (1.15) | **3.12x** | 28.19x | 40.29x | 8.08x (1.05) | **2.38x** | 16.92x | 24.24x |
| `VolManaged_MM17` | 13.98x (0.87) | 1.52x | 22.71x | 10.41x | 11.85x (0.83) | 1.16x | 14.65x | 6.66x |
| `Shannon_50_50` | 8.43x (0.85) | 0.59x | 4.98x | 4.98x | 6.87x (0.79) | 0.49x | 3.39x | 3.39x |
| `ONS_OLPS06` | 4.55x (0.60) | 0.35x | 2.59x | 2.17x | 3.88x (0.56) | 0.28x | 1.61x | 1.61x |
| `HMM_Regime20` | 4.94x (0.79) | 1.26x | 5.45x | 5.95x | 3.92x (0.69) | 0.96x | 3.29x | 3.55x |
| `DMN_LSTM19` | 2.79x (0.50) | 1.81x | 1.74x | 7.41x | 2.30x (0.44) | 1.38x | 1.10x | 4.46x |
| **`BEDROCK` (Pruned)** | **34.12x (1.23)** | 2.40x | **102.02x** | **80.93x** | **27.53x (1.17)** | 1.87x | **64.13x** | **50.81x** |
| **`BEDROCK_MX`** | **42.14x (1.23)** | 2.40x | **126.01x** | **79.34x** | **33.99x (1.17)** | 1.87x | **79.19x** | **49.86x** |
| `BEDROCK_Aurum` (vs Au) | 46.91x (1.31) | 1.88x | 113.88x | 113.36x | 40.94x (1.27) | 1.56x | 81.70x | 87.80x |

- **Econometric Significance (`10 bps` Taker, `stat_tests.py`):**
  - At `4%` Cash APY (`P`): `BEDROCK` Sharpe $= 1.235$, `PSR` $= 0.9999$, `DSR (N=25)` $= 0.9700$, Hansen SPA $p = 1.000$. Ledoit–Wolf bootstrap $p$-values vs. `Buy_Hold`: **$p = 0.045$** (`P`), **$p = 0.004$** (`Mountain`), **$p = 0.006$** (`Valley`), **$p = 0.067$** (`1/P`); vs. `ONS_OLPS06` **$p = 0.005$**; vs. `DMN_LSTM19` **$p = 0.023$**.
  - At `0%` Cash APY (`P`): `BEDROCK` Sharpe $= 1.170$, `PSR` $= 0.9999$, `DSR (N=25)` $= 0.9531$, Hansen SPA $p = 1.000$. Ledoit–Wolf $p$-values: $p = 0.081$ vs. `Buy_Hold` (`P`), **$p = 0.007$** (`Mountain`), **$p = 0.015$** (`Valley`), **$p = 0.025$** vs. `DMN_LSTM19`, **$p = 0.006$** vs. `ONS_OLPS06`.
- **Stressed Execution (`0%` APY, `30 bps` Heavy Friction on `P`):** `BEDROCK` achieves **18.16x** (Sharpe `1.04`, DD `47.2%`) and `BEDROCK_MX` **21.01x**, vs. `Buy_Hold` $13.89\times$ and `TSMOM` $6.42\times$. Under simultaneous $+24\text{h}$ lag and $30\text{ bps}$ friction, pre-pruned `BEDROCK` retained $16.30\times$ (DD $51.1\%$).

### 4.2 49-Asset Daily Benchmark & 20-Year Unseen Monte Carlo (`0%` APY)

| Suite | `Buy_Hold` | `TSMOM_MOP12` | `Shannon_50_50` | `ONS_OLPS06` | `HMM_Regime20` | `DMN_LSTM19` | **`BEDROCK`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-49 $P_{\text{Real}}$ GeoMean (`0%`)** | 1.52x | 1.19x | **3.92x** | 3.62x | 0.98x | 2.46x | 3.28x |
| **All-49 $P_{\text{Real}}$ Median (`0%`)** | 1.85x | 1.71x | 2.57x | 2.76x | 1.35x | 1.95x | **2.93x** |
| **All-49 $P_{\text{Real}}$ Med Sharpe / AvgDD** | 0.61 / 83.1% | 0.50 / **42.1%** | 0.59 / 61.7% | 0.54 / 64.9% | 0.30 / 44.9% | 0.45 / 61.1% | **0.69** / 60.6% |
| **All-49 Mtn Median (`0%`)** | 1.00x | 3.64x | 4.44x | **5.32x** | 1.54x | 1.21x | 3.99x |
| **MC 20y `ZeroDrift_RW` (`0%` APY)** | 1.11x | 1.64x | **2.71x** | --- | --- | --- | 1.50x |
| **MC 20y `Flat_OU_Chop` (`0%` APY)** | 0.99x | 0.12x | **2.04x** | --- | --- | --- | 0.08x |
| **MC 20y `DeMeaned_Boot` (`0%` APY)** | 0.99x | 4.18x | 12.27x | --- | --- | --- | **19.62x** |

- **4-Era Chronological Split (BTC 5m, `10 bps` Taker, `0%` APY):**
  - `2017–2019`: `BEDROCK` **3.63x** (Sh `1.41`, DD `45%`) vs. `Hold` `1.69x` (DD `84%`), `TSMOM` `1.51x`, `Shannon` `1.72x`.
  - `2020–2021`: `BEDROCK` `4.76x` (`MX` `5.38x`, Sh `2.08`, DD `26%`) vs. `Hold` **6.42x** (DD `63%`).
  - `2022–2023`: `BEDROCK` `1.11x` (Sh `0.33`, DD `32%`) vs. `Hold` `0.91x` (DD `68%`), `TSMOM` **1.49x**.
  - `2024–2026`: `BEDROCK` **1.43x** (`MX` `1.56x`, Sh `0.61`, DD `28%`) vs. `Hold` `1.40x` (DD `56%`), `TSMOM` `1.10x`.
- **Component Pruning (`component_ablation_summary.csv`):** Adding `KERS_1H` (Stage 7) raised fills from $3{,}566 \to 4{,}798$ on BTC~5m ($10\text{ bps}$) for only $34.13\times \to 34.17\times$ ($4\%$ APY), justifying permanent pruning (`enable_1h_osc=False`).
