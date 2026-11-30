# BEDROCK: A Formally Verified Spot-Safe Capital Allocation Architecture and Multi-Topology Benchmark Across Trend, Mean-Reversion, and Machine Learning Baselines

> **Author:** Le Quang Huy (`lequanghuy564738@gmail.com`)  
> **ORCID:** [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664)  
> **Code & Reproducibility:** [github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
> **Formal Risk & Algebraic Invariants:** [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`Lean 4`, `0 sorry`)  
> **Econometric Significance Tests:** [`stat_tests.py`](../stat_tests.py) (Ledoit–Wolf, PSR/DSR, Hansen SPA)

---

## Abstract

We present **BEDROCK** (*Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly*), a strictly causal ($\mathcal{F}_{t-1}$) capital allocation controller paired with a formally verified risk-control architecture and a reproducible four-topology stress benchmark. Unlike static trend filters or un-gated constant-mix rebalancers, BEDROCK integrates Bipower Variation (`BPV`) jump filtration, Bayesian Online Changepoint Detection (`BOCPD`), adaptive Kalman velocity filtering, causal Information-Ratio (`IR`) ensembling, a $C^1$ Lipschitz-2 Cubic–Hermite hysteresis trigger, Shannon entropy chop modulation, rate-aware Half-Kelly scaling, and Leland–Whalley–Wilmott no-trade bands. Formal proofs in [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`) verify unit-interval spot bounds, strictly positive post-fee solvency, asymmetric crash exits, and exact zero-drift rebalancing and failure conditions—explicitly separating deterministic operational safety from empirical forecasting hypotheses.

Guided by component ablation evidence, we permanently **prune** the auxiliary 1-hour oscillator (`KERS_1H`, `enable_1h_osc = False`), whose $+34.5\%$ increase in fill count ($3{,}566 \to 4{,}798$ trades) adds zero net Sharpe edge. Across Real History ($P$), Inverted Bear Mirror ($1/P$), $1.00\times$-anchored Mountain ($P \to 1/P$), and Valley ($1/P \to P$) topologies against 11 baselines (1966–2020) including `ONS_OLPS06`, causal `HMM_Regime20`, and PyTorch Sharpe-loss `DMN_LSTM19`:
- **BTC 5m (`10 bps` Taker, `0%` Cash APY):** Canonical `BEDROCK` achieves **27.53x** ($42.9\%$ CAGR, Sharpe **1.17**, MaxDD $44.8\%$) vs. `Buy_Hold` $13.92\times$ ($0.76$), `TSMOM_MOP12` $8.08\times$ ($1.05$), `Shannon_50_50` $6.87\times$ ($0.79$), `HMM_Regime20` $3.92\times$ ($0.69$), `ONS_OLPS06` $3.88\times$ ($0.56$), and `DMN_LSTM19` $2.30\times$ ($0.44$). At `4%` APY (`10 bps`), `BEDROCK` achieves **34.12x** (Sharpe **1.23**, $\text{DSR}_{N=25}=0.970$, Hansen SPA $p=1.000$, Ledoit–Wolf $p=0.045$ vs. `Buy_Hold`, $p=0.004$ on Mountain), whereas stripping cash interest reduces single-asset $P$-only significance against `Buy_Hold` to $p=0.081$.
- **49 Daily Assets (`5–500 bps` Fees, `0%` APY):** `Shannon_50_50` ($3.92\times$) and `ONS_OLPS06` ($3.62\times$) retain higher geometric means, whereas **BEDROCK achieves the highest median wealth ($2.93\times$, CAGR $14.0\%$) and median Sharpe ($0.69$)** with **$0/196$ liquidations**.
- **20-Year Unseen Monte Carlo (`0%` Cash APY):** On a $100\%$ de-meaned BTC block bootstrap (`Buy_Hold` = $0.99\times$), `BEDROCK` delivers $19.62\times$ vs. `Shannon` $12.27\times$ and `TSMOM` $4.18\times$, while collapsing openly to $0.08\times$ under pure stationary Ornstein–Uhlenbeck chop (`Flat_OU_Chop`) where `Shannon_50_50` thrives ($2.04\times$).

---

## 1. Introduction & Allocation Trilemma

Evaluating quantitative allocation policies solely on historical bull runs conflates secular price drift, risk-free interest carry, and genuine execution skill:
1. **Passive Buy-and-Hold** harvests positive drift alongside $\sim 84\text{--}96\%$ crashes and ends strictly at $1.00\times$ minus entry fee over any symmetric reversal cycle ($P \to 1/P$).
2. **Constant-Mix Rebalancing (`Shannon_50_50`, `EG_Universal98`, `GeoGrid_2pct`)** extracts stationary variance $\frac{1}{8}\sigma^2$ but bleeds into absorbing crashes ($1/P$).
3. **Un-Gated Leveraged Trend (`SMA200_1.5x_Lev`)** suffers discrete intra-bar liquidations ($29/196$ across 49 daily series at $4\%$ APY, $28/196$ at $0\%$ APY), while online/deep baselines (`ONS_OLPS06`, `HMM_Regime20`, `DMN_LSTM19`) often decay out-of-sample once realistic taker friction penalizes turnover.

We separate **Canonical Literature Baselines (1966–2017)** from **Modern OLPS, Regime, and Deep Learning Baselines (2006–2020)**, isolate USD-cash controllers (`BEDROCK`, `BEDROCK_MX`) from Gold-reserve overlays (`BEDROCK_Aurum`, `BEDROCK_MAX`), and require matching PAXG topological inversions on all Gold baselines.

---

## 2. Complete Causal Methodology ($\mathcal{F}_{t-1} \to \text{Open}_t$)

Every estimator in [`cvt_hk_engine.py`](../cvt_hk_engine.py) executes strictly on completed calendar history (`shift(1)`) before executing at bar $t$ opening price $P_t^{\text{open}}$.

### 2.1 Bipower Variation (`BPV`), Multi-Scale Primitives, Kalman Velocity, & Causal IR Blend
Given daily closes $c_d$, log returns $r_d = \ln(c_d/c_{d-1})$, and annualization factor $\sqrt{T_{\text{yr}}}$ ($T_{\text{yr}}=365$ crypto, $252$ equities):
$$\text{BPV}_{20,d} = \frac{1}{20}\sum_{k=d-19}^{d}\frac{\pi}{2}|r_k||r_{k-1}|, \qquad J_d = \operatorname{clip}_{[0,0.85]}\!\left(\frac{\text{RV}_{20,d}-\text{BPV}_{20,d}}{\text{RV}_{20,d}}\right),$$
yielding jump-filtered diffusion volatility $\sigma_{\text{bpv},d} = \max(\sqrt{\text{BPV}_{20,d}}, 0.004)$ and $\tilde{\sigma}_b = \max(\sigma_{\text{bpv},d}, 0.012)$. Four normalized EMA primitives sit in $[-1,1]$:
$$z_{n,d} = \operatorname{clip}_{[-1,1]}\!\left(\frac{c_d/\text{EMA}_n(c_d)-1}{\kappa_n \tilde{\sigma}_b}\right), \quad (\kappa_{21},\kappa_{50},\kappa_{200})=(2,3,5), \quad \text{tsc}_{\text{bpv},d} = 0.30z_{21}+0.25z_{50}+0.25z_{200}+0.20\,\text{sl}_d.$$
Alongside volatility-scaled TSMOM ($14, 30, 90, 180$d) and 30d Donchian positioning ($T_{\text{evo},d}=0.70\,\text{tsmom}_d + 0.30\,\text{don}_{\text{sig},d}$), a causal two-state Kalman filter tracks log-price level $x_{\text{lvl},d}$ and velocity $x_{\text{vel},d}$:
$$\epsilon_d = \ln c_d - (x_{\text{lvl},d-1}+x_{\text{vel},d-1}), \quad z_{\text{in}} = \frac{|\epsilon_d|}{\max(0.005,\sigma_{20,d})}, \quad x_{\text{vel},d} = 0.96\,x_{\text{vel},d-1} + k_{\text{vel}}\epsilon_d,$$
producing $k_{\text{kal},d} = \tanh(8\,x_{\text{vel},d}/\sigma_{20,d})$. Five primitives $\mathbf{s}_d = (z_{21}, z_{50}, z_{200}, \text{tsmom}_{21/63}, k_{\text{kal}})^\top$ are blended online via EWMA Information-Ratio ($\alpha_{\text{IR}}=2/91$, prior $\boldsymbol{\pi}=[0.25,0.22,0.18,0.20,0.15]$):
$$\omega_{k,d} \propto \pi_k \exp\!\left(\operatorname{clip}_{[-1.2,1.2]}\!\left(3\,\frac{\hat{\mu}_{k,d-1}}{\sqrt{\max(10^{-8},\hat{v}_{k,d-1})}}\right)\right), \qquad \text{ir\_trend}_d = \sum_{k=1}^5 \omega_{k,d} s_{k,d}.$$
Combining jump share $J_d$ and overnight gap ratio $g_d$ via $j_w = \min(0.35, 0.12 + 0.30\max(J_d, \min(1, g_d/0.35)))$ yields the causal composite trend score $T_e \in [-1,1]$:
$$T_e = 0.55\Big((1-j_w)\big(0.60\,\text{tsc}_{\text{bpv}} + 0.25\,T_{\text{evo}} + 0.15\,v_{\text{flow}}\big) + j_w k_{\text{kal}}\Big) + 0.45\,\text{ir\_trend}.$$

### 2.2 Schmitt Bear Hysteresis & Cubic–Hermite Lipschitz-2 Smooth Gate
Let $\text{pers} = \operatorname{clip}_{[0,1]}((\text{VR}_{10,90}-0.80)/0.50)$ denote slow variance-ratio persistence and $\theta_b = -0.16 - 0.22\,c_{\text{calm}}$ denote the asset-calmness bear center. Daily hysteresis enters bear mode after 3 closes below $\theta_b - 0.05$ and clears only above $\theta_b + 0.12$:
$$b_f = \begin{cases}
(1 + \exp(-12(T_e - (\theta_b + 0.08))))^{-1}, & \text{if } \texttt{schmitt\_bear},\\
(1 + \exp(-8(T_e - (\theta_b - 0.10))))^{-1}, & \text{otherwise.}
\end{cases}$$
Mapping $u = \operatorname{clip}_{[0,1]}\!\big((T_e - (\theta_b - 0.05))/(0.50 - \theta_b)\big)$, the Cubic–Hermite activation eliminates infinite $0^+$ derivative spikes of $u^{0.6}$:
$$w_{\text{trend}} = \big[(1-\text{pers})(3u^2 - 2u^3) + \text{pers}(2u - u^2)\big]\,b_f.$$

### 2.3 Laminar Modulation, Shannon Chop, & BOCPD Downside Scaling
Laminar regime probability $p_{\text{lam}} = 0.50\,\tilde{\text{ER}} + 0.35\,\tilde{\text{CI}} + 0.15\,\tilde{\text{VR}}_5 \in [0,1]$ mixes pure trend against Shannon variance pumping ($w^*=0.50$) gated by volatility $\text{vpe}=\operatorname{clip}_{[0,1]}((\sigma_{\text{bpv}}\sqrt{T_{\text{yr}}}-0.18)/0.25)$:
$$w_{\text{chop}} = (\text{vpe}\cdot 0.50 + (1-\text{vpe})w_{\text{trend}})b_f, \qquad \tilde{w} = p_{\text{lam}}w_{\text{trend}} + (1-p_{\text{lam}})w_{\text{chop}}.$$
A causal BOCPD baseline updates downside risk $\sigma_{\text{bocpd},d} = (1-\lambda_d)\sigma_{\text{bocpd},d-1} + \lambda_d\sigma_{\text{dsv10},d}$ with surprise hazard $\lambda_d \in [0.012,0.18]$, multiplying by downside risk-parity scale $s_c \in [0.25,1]$ and skew-tail dampener $s_d \in (0,1]$ to produce $w_t^{\text{spot}} = \operatorname{clip}_{[0,1]}(\tilde{w}\,s_c\,s_d)$.

### 2.4 Leland Bands, Pruning of `KERS_1H`, and `MX` / `Aurum` Overlays
Rebalancing triggers only when live weight breaches $w_t^{\text{spot}} \pm b_t$, with Leland–Whalley–Wilmott hysteresis $b_t$ scaling as $O((\tau - 0.003)^{1/3}/\text{vol\_rel})$ plus fee floor $2.5\tau$ and extreme-tax macro switching for $\tau \ge 2\%$/side. Stagewise ablation (Section 4.2) proved `KERS_1H` inflated BTC 5m trades by $+34.5\%$ for zero net Sharpe gain, justifying permanent pruning (`enable_1h_osc = False`).
- **`BEDROCK_MX`:** Applies Bayesian shrinkage $t^2/(t^2+3.5)$ to Half-Kelly leverage $L_{\text{smart}}\in[1,1.80]$ gated by a $\ge 2\%$ EWMA House-Cushion buffer under 4-point OHLC maintenance checks ($\text{ML}\le 1.10$).
- **`BEDROCK_Aurum` / `MAX`:** Deploys solely idle cash headroom $(1-w_t^{\text{spot}})w_t^{\text{PAXG}}$ into PAXG gold using the identically inverted/stitched PAXG series on mirror/Mountain/Valley paths.

```text
Algorithm 1: Strictly Causal BEDROCK Allocation Step (bar t)
1. Observe F_{t-1}: Update BPV_20, Jump J_t, Kalman velocity, and causal IR weights on d <= t-1.
2. Compute Trend Core: Evaluate T_e in [-1, 1], update Schmitt bear flag, bf, and Cubic-Hermite w_trend.
3. Modulate Chop & Tails: Mix p_lam trend vs Shannon chop; apply BOCPD downside scale s_c and skew s_d -> w_spot in [0, 1].
4. Apply Modular Overlay: [Optional MX] L_smart <= 1.80 via cushion gate; [Optional Aurum] (1 - w_spot) * w_PAXG.
5. Rebalance at Open_t: Execute only if |w_cur - w_tgt| > b_t and trade >= $25; pay taker fee; check 4-point OHLC solvency.
```

---

## 3. Visual Figures

| BTC 5m 4-Topology Trajectories | Layer Ablation & $\pm 20\%$ Sensitivity Plateau | 49-Asset Risk/Return & 20y Monte Carlo |
|:---:|:---:|:---:|
| ![Fig 1](figures/fig1_btc_4topologies.png) | ![Fig 2](figures/fig2_ablation_and_plateau.png) | ![Fig 3](figures/fig3_all49_and_mc20y.png) |

---

## 4. Formal Safety Invariants (`Lean 4`, `0 sorry`)

All theorems in [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`) certify **structural operational guarantees and zero-drift algebraic identities**, not future return predictions (full proofs in Appendix A):

1. **Proposition 1 (Spot Bounds, Zero Ruin, & Shock Ceiling; `cvt_pipeline_unit`, `spot_zero_ruin_pos`, `margin_ruin_threshold`, `discrete_jump_survival_iff`):** Recursive convex mixtures stay inside $[0,1]$, keeping post-fee equity $W_{t+1} = W_t(1-\tau\Delta w)((1-w_t)(1+r_f)+w_t R_t) > 0$ for all $\tau < 1, R_t > 0$. Un-gated leverage $L>1$ wipes out at $R_{\text{ruin}}=(L-1)/L > 0$ and survives discrete shock $\delta \in (0,1)$ iff $L < 1/\delta$.
2. **Proposition 2 (Lipschitz-2 Smooth Gate, Asymmetric Exit, & Short Bias; `hermiteRamp_monotone_and_lipschitz2`, `asymLaminar_fast_exit`, `short_kills_shannon`, `smartHalfKelly_disables_on_weak_or_mirror`):** $H_p(u) = (1-p)(3u^2-2u^3)+p(2u-u^2)$ satisfies $0 \le H_p(u_2)-H_p(u_1) \le 2(u_2-u_1)$, while shorting flips Shannon excess growth negative ($\gamma^*(-s)=-\frac{1}{2}s(1+s)\sigma^2 < 0$).
3. **Theorem 1 (Zero-Drift Cycle, Lag Conservation, & Exact Failure Boundaries; `zero_drift_roundtrip_beats_hold`, `leland_breakeven_iff`, `pathwise_energy_conservation`):** Rebalancing around symmetric flat cycles $(1+u)(1-d)=1$ earns $1 + \frac{w(1-w)u^2}{1+u} > 1$ over cost drag iff $\sigma^2 > 8c_{\text{drag}}$. Exact failure occurs when (i) $u=0$, (ii) $\sigma^2 \le 8c_{\text{drag}}$, (iii) negative lag covariance $2x_1x_2 < 0$ in stationary OU chop triggers whipsaw, or (iv) smooth vertical compounders favor 100\% passive equity beta.

---

## 5. Empirical Benchmarks & Statistical Significance

### 5.1 BTC 5-Minute 4-Topology Performance (`10 bps` Taker)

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

- **Econometric Significance (`10 bps`, `stat_tests.py`):** At `4%` APY (`P`), `BEDROCK` Sharpe $=1.235$, `PSR` $=0.9999$, `DSR (N=25)` $=0.9700$, Hansen SPA $p=1.000$ (testing $H_0$: none of the 8 evaluated non-leveraged/non-grid baselines—`Buy_Hold`, `SMA200_Faber`, `TSMOM_MOP12`, `VolManaged_MM17`, `Shannon_50_50`, `ONS_OLPS06`, `HMM_Regime20`, `DMN_LSTM19`—achieves higher expected log-return than `BEDROCK`), Ledoit–Wolf **$p=0.045$** vs. `Buy_Hold` (**$p=0.004$** Mountain, **$p=0.006$** Valley), **$p=0.023$** vs. `DMN_LSTM19`, **$p=0.005$** vs. `ONS_OLPS06`. At `0%` Cash APY (`P`), `BEDROCK` Sharpe $=1.170$, `DSR` $=0.9531$, SPA $p=1.000$, **$p=0.025$** vs. `DMN_LSTM19`, **$p=0.006$** vs. `ONS_OLPS06`, **$p=0.007$** vs. `Buy_Hold` (`Mountain`), while `P`-only vs. `Buy_Hold` relaxes to $p=0.081$.
- **Stressed Execution & Apples-to-Apples 1D Parity (`0%` APY):** At stressed `30 bps` on `P`, `BEDROCK` yields **18.16x** (Sharpe `1.04`, DD `47.2%`) and `BEDROCK_MX` **21.01x** vs. `Buy_Hold` $13.89\times$ and `TSMOM` $6.42\times$. Under simultaneous $+24\text{h}$ lag + $30\text{ bps}$, pre-pruned `BEDROCK` preserved $16.30\times$ (DD $51.1\%$). Furthermore, because `HMM_Regime20` and `DMN_LSTM19` (`1`-layer PyTorch LSTM, `hidden=10`, `8` causal features, `12` Adam steps at `lr=0.03` per rolling `504d` window refit every `540d`) operate on daily closes, evaluating `BEDROCK` restricted strictly to the identical `1D` resampled BTC series (`3,391` bars, `10 bps`, `0%` APY, [`btc_1d_parity_summary.csv`](results/btc_1d_parity_summary.csv)) yields **24.92x** (`41.4%` CAGR, Sharpe **1.15**, DD `45.5%`, `0.205s`) vs. `ONS_OLPS06 (1D)` `14.67x` (Sh `0.90`), `Buy_Hold` `13.92x` (`0.76`), `TSMOM` `7.59x` (`1.03`), `HMM_Regime20` `3.85x` (`0.68`, `0.175s`), and `DMN_LSTM19` `2.16x` (`0.42`, `0.376s`).

### 5.2 49-Asset Daily Benchmark, Component Ablation, 4-Era Audit, & 20y MC

| Suite | `Buy_Hold` | `TSMOM_MOP12` | `Shannon_50_50` | `ONS_OLPS06` | `HMM_Regime20` | `DMN_LSTM19` | **`BEDROCK`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-49 $P_{\text{Real}}$ GeoMean (`0%`)** | 1.52x | 1.19x | **3.92x** | 3.62x | 0.98x | 2.46x | 3.28x |
| **All-49 $P_{\text{Real}}$ Median (`0%`)** | 1.85x | 1.71x | 2.57x | 2.76x | 1.35x | 1.95x | **2.93x** |
| **All-49 $P_{\text{Real}}$ Med Sharpe / AvgDD** | 0.61 / 83.1% | 0.50 / **42.1%** | 0.59 / 61.7% | 0.54 / 64.9% | 0.30 / 44.9% | 0.45 / 61.1% | **0.69** / 60.6% |
| **All-49 `Mountain` Med / AvgDD (`0%`)** | 1.00x / 84.7% | 3.55x / **47.8%** | 4.44x / 78.3% | **5.32x** / 77.8% | --- | 2.38x / 71.1% | 3.99x / 73.1% |
| **All-49 `Valley` Med / AvgDD (`0%`)** | 1.00x / 83.9% | 3.47x / **47.0%** | 4.44x / 76.5% | **5.32x** / 76.8% | --- | 2.31x / 70.6% | 3.94x / 71.7% |
| **MC 20y `ZeroDrift_RW` (`0%` APY)** | 1.11x | 1.64x | **2.71x** | --- | --- | --- | 1.50x |
| **MC 20y `Flat_OU_Chop` (`0%` APY)** | 0.99x | 0.12x | **2.04x** | --- | --- | --- | 0.08x |
| **MC 20y `DeMeaned_Boot` (`0%` APY)** | 0.99x | 4.18x | 12.27x | --- | --- | --- | **19.62x** |

- **4-Era Chronological Split (`10 bps`, `0%` APY):** 2017–2019 (`3.63x` vs. Hold `1.69x`), 2020–2021 (`4.76x` vs. `6.42x`), 2022–2023 bear (`1.11x` vs. `0.91x`), and 2024–2026 (`1.43x` vs. `1.40x`).
- **Component Pruning & $\pm 20\%$ Plateau:** `Base_Trend` ($44.68\times$ BTC, $1.42\times$ All-49 $P$) $\to$ full pruned `BEDROCK` ($34.13\times$ BTC, $3.93\times$ All-49 $P$, $8.60\times$ All-49 Mountain at $4\%$ APY). Across 20 joint $\pm 20\%$ perturbations, BTC~5m remains inside $37.03\times\text{--}42.40\times$ ($2\text{ bps}$) and $30.75\times\text{--}35.62\times$ ($10\text{ bps}$).

### 5.3 Liquidity Capacity (`ADV` Market Impact) & Wall-Clock Runtime (`0%` APY)

| Scope | Initial AUM | Mult / Median | Sharpe | Avg Impact | Capped Bars |
|---|---:|---:|---:|---:|---:|
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$10,000` | 25.24x | 1.14 | `+0.35 bps` | 0 |
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$100,000` | 24.60x | 1.14 | `+1.11 bps` | 288 |
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$1,000,000` | 22.77x | 1.11 | `+3.42 bps` | 11,262 |
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$10,000,000` | **15.36x** | 1.01 | `+8.75 bps` | 100,705 |
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$50,000,000` | 8.75x | 0.86 | `+13.57 bps` | 270,751 |
| BTC 5m (`10 bps` + `2%` ADV Cap) | `$250,000,000` | 4.88x | 0.73 | `+18.82 bps` | 582,666 |
| All-49 (`5–500 bps` + `5%` ADV Cap) | `$10,000` | Med 2.87x (Geo 2.71x) | 0.55 | `+9.6 bps` | 6,427 |
| All-49 (`5–500 bps` + `5%` ADV Cap) | `$1,000,000` | Med 2.25x (Geo 2.90x) | 0.48 | `+18.1 bps` | 19,483 |
| All-49 (`5–500 bps` + `5%` ADV Cap) | `$10,000,000` | Med 2.01x (Geo 2.61x) | 0.51 | `+27.4 bps` | 27,058 |

- **Post-JIT Runtime Benchmark ([`runtime_benchmark_summary.csv`](results/runtime_benchmark_summary.csv)):** `BEDROCK` processes all **974,857 BTC 5m bars** in **`2.292s`**, **3,391 resampled BTC 1D bars** in **`0.205s`** (vs. `HMM_Regime20` `0.175s`, `DMN_LSTM19` `0.376s`), and all **49 daily assets** in **`5.299s` (`108.2 ms/asset`)** vs. `HMM_Regime20` `4.303s` (`87.8 ms/asset`), `ONS_OLPS06` `0.004s` (`0.1 ms/asset`), and rolling PyTorch `DMN_LSTM19` `7.428s` (`151.6 ms/asset`, $28.7\%$ slower than `BEDROCK`).

---

## Appendix A: Step-by-Step Algebraic Proofs

1. **Proposition 1 (`cvt_pipeline_unit`, `spot_zero_ruin_pos`, `margin_ruin_threshold`, `discrete_jump_survival_iff`):**
   - For any $p, a, b \in [0, 1]$, non-negativity $p a + (1-p)b \ge 0$ and upper residual $1 - (pa+(1-p)b) = p(1-a) + (1-p)(1-b) \ge 0$ preserve $[0,1]$ under convex combinations and products.
   - Equity step $W_{t+1} = W_t(1-\tau\Delta w)((1-w_t)(1+r_f)+w_t R_t)$ satisfies $1-\tau\Delta w > 0$ ($\Delta w \le 1, \tau < 1$) and $(1-w_t)(1+r_f)+w_t R_t > 0$ cleanly by splitting cases $w_t=0$ ($1+r_f \ge 1$) and $w_t > 0$ ($w_t R_t > 0$).
   - With leverage $L>1$, setting $R_{\text{ruin}}=(L-1)/L > 0$ yields exact bankruptcy $(1-L) + L R_{\text{ruin}} = 0$. Under discrete drop $\delta \in (0,1)$, post-shock equity $(1-L)+L(1-\delta) = 1 - L\delta > 0 \iff L < 1/\delta$.
2. **Proposition 2 (`hermiteRamp_monotone_and_lipschitz2`, `short_kills_shannon`):**
   - Factoring $H_p(u_2)-H_p(u_1) = (u_2-u_1)[(1-p)\Phi(u_1,u_2) + p((1-u_1)+(1-u_2))]$ where $\Phi = 2u_1(1-u_1)+2u_2(1-u_2)+u_1(1-u_2)+u_2(1-u_1) \ge 0$ obeys $2(2-\Phi) = 3(u_1+u_2-1)^2 + 1 + (u_2-u_1)^2 > 0 \implies \Phi \in [0,2]$, securing global slope $\in [0,2]$.
   - Substituting $w = -s$ ($s>0$) into $\gamma^*(w) = \frac{1}{2}w(1-w)\sigma^2$ proves $\gamma^*(-s) = -\frac{1}{2}s(1+s)\sigma^2 < 0$, reversing volatility harvesting into compounding drain.
3. **Theorem 1 (`zero_drift_roundtrip_beats_hold`, `leland_breakeven_iff`, `pathwise_energy_conservation`):**
   - Over $(1+u)$ followed by $1/(1+u)$ ($u>0$), rebalancing at fixed $w\in(0,1)$ yields
     $$(1+wu)\left(1-\frac{wu}{1+u}\right) = \frac{(1+u) + w(1-w)u^2}{1+u} = 1 + \frac{w(1-w)u^2}{1+u} > 1.$$
   - Subtracting quadratic cost drag yields net surplus $\frac{1}{8}\sigma^2 - c_{\text{drag}} > 0 \iff \sigma^2 > 8c_{\text{drag}}$. Expanding $(x_1+x_2)^2 - (x_1^2+x_2^2) = 2x_1x_2$ confirms negative lag covariance in strict mean-reverting chop harms trend switches while benefiting constant-mix.

---

## Appendix B: Representative Asset Breakdown (`4%` APY, Per-Class Fees)

| Asset | Class / Fee | `Buy_Hold` | `TSMOM_MOP12` | `Shannon_50_50` | `ONS_OLPS06` | `DMN_LSTM19` | **`BEDROCK`** |
|---|---|---:|---:|---:|---:|---:|---:|
| `BTC` | Crypto (`15 bps`) | 13.91x | 9.16x | 7.71x | 16.70x | 2.91x | **28.09x** (DD 43.9%) |
| `ETH` | Crypto (`15 bps`) | 5.46x | 6.18x | 6.76x | 12.06x | 1.67x | **21.98x** (DD 42.9%) |
| `SOL` | Crypto (`15 bps`) | 24.71x | 5.86x | 14.94x | 32.58x | 8.62x | **111.20x** (Sh 1.48) |
| `DOGE` | Meme (`30 bps`) | 12.61x | 9.90x | 16.77x | 17.19x | 1.70x | **53.34x** (DD 60.1%) |
| `PEPE` | Meme (`30 bps`) | 1.71x | 3.01x | 2.95x | 2.40x | 2.68x | **4.05x** (DD 58.9%) |
| `PAXG` | Commodity (`5 bps`) | 1.85x | 1.89x | 1.59x | 1.94x | 1.17x | **2.02x** (DD 18.6%) |
| `SPY` | Index (`5 bps`) | **3.85x** | 2.42x | 2.48x | 2.52x | 2.25x | 2.41x (DD **14.5%**) |
| `NVDA` | Stock (`5 bps`) | **65.22x** | 16.78x | 13.55x | 17.83x | 7.68x | 14.60x (DD 34.6%) |

---

## References

1. Kelly, J. L. (1956). A New Interpretation of Information Rate. *Bell System Technical Journal*, 35(4), 917–926.
2. Fernholz, R. (2002). *Stochastic Portfolio Theory*. Springer.
3. Cover, T. M. (1991). Universal Portfolios. *Mathematical Finance*, 1(1), 1–29.
4. Helmbold, D. P., Schapire, R. E., Singer, Y., & Warmuth, M. K. (1998). On-Line Portfolio Selection Using Multiplicative Updates. *Mathematical Finance*, 8(4), 325–347.
5. Agarwal, A., Hazan, E., Kale, S., & Schapire, R. E. (2006). Algorithms for Portfolio Management based on the Newton Method (`ONS_OLPS06`). *ICML*.
6. Faber, M. T. (2007). A Quantitative Approach to Tactical Asset Allocation (`SMA200_Faber`). *Journal of Wealth Management*, 9(4), 69–79.
7. Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time Series Momentum (`TSMOM_MOP12`). *Journal of Financial Economics*, 104(2), 228–250.
8. Moreira, A., & Muir, T. (2017). Volatility-Managed Portfolios (`VolManaged_MM17`). *Journal of Finance*, 72(4), 1611–1644.
9. Hamilton, J. D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle (`HMM_Regime20`). *Econometrica*, 57(2), 357–384.
10. Lim, B., Zohren, S., & Roberts, S. (2019). Enhancing Time-Series Momentum Strategies Using Deep Neural Networks (`DMN_LSTM19`). *Journal of Financial Data Science*, 1(4), 19–38.
11. Ledoit, O., & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. *Journal of Empirical Finance*, 15(5), 850–859.
12. Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94–107.
13. Hansen, P. R. (2005). A Test for Superior Predictive Ability (SPA). *Journal of Business & Economic Statistics*, 23(4), 365–380.
14. Leland, H. E. (1985). Option Pricing and Replication with Transactions Costs. *Journal of Finance*, 40(5), 1283–1301.
15. Whalley, A. E., & Wilmott, P. (1997). An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs. *Mathematical Finance*, 7(3), 307–324.
16. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. *Journal of Financial Econometrics*, 2(1), 1–37.
17. Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection (`BOCPD`). *arXiv:0710.3742*.
