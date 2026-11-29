# BEDROCK: Formalized Bayesian Equilibrium, Regime-Adaptive Oscillation Harvesting, and Cost-Aware Kelly Allocation Across Bull, Mirror-Bear, Mountain, and Valley Topologies

**Repository:** [https://github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
**Formal Verification (Safety & Algebraic Invariants):** Lean 4 ([`proofs/BEDROCK.lean`](https://github.com/bababyVN/BEDROCK/blob/main/proofs/BEDROCK.lean), `0 sorry`, exit code `0`)  
**Interactive Wealth & DCA Simulator:** [`bedrock_app.py`](https://github.com/bababyVN/BEDROCK/blob/main/bedrock_app.py)  

---

## Abstract

We present **BEDROCK** (*Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly*), a strictly causal ($\mathcal{F}_{t-1}$) multi-horizon capital allocation controller designed for drawdown invariance across regime reversals while harvesting stochastic volatility under realistic transaction costs. BEDROCK integrates causal Bipower Variation ($\text{BPV}$), Bayesian Online Changepoint Detection ($\text{BOCPD}$), Jump-Adaptive Kalman velocity filtering, Information-Ratio ($\text{IR}$) Softmax horizon blending, a Lipschitz-2 cubic-Hermite regime ramp with daily Schmitt hysteresis, Shannon chop harvesting, Leland–Whalley–Wilmott fee-aware bands, and discrete jump-capped Half-Kelly sizing.

To separate mathematical verification from empirical extrapolation, our Lean 4 formalization ([`proofs/BEDROCK.lean`](https://github.com/bababyVN/BEDROCK/blob/main/proofs/BEDROCK.lean)) proves **structural safety invariants, algebraic continuity, and stylized rebalancing identities** (spot weights in $[0,1]$, zero spot liquidation, negative short Shannon gamma, jump ruin threshold $L < 1/\delta$)—and does **not** prove out-of-sample forecasting alpha. Empirically, we eliminate carry, Gold-reserve, fee, and drift distortions across five stress controls: (i) evaluating realistic **10 bps / 30 bps taker execution** alongside **0% cash APY** ablations (stripping out flat T-bill carry and noting idle CEX cash carries counterparty yield risk if moved off-book); (ii) applying **topologically symmetric Gold inversions** ($1/\text{PAXG}$ on $1/P$, stitched Mountain/Valley $\text{PAXG}$) identically to all Gold-augmented SOTA baselines (`*_Au`); (iii) enforcing per-class fee schedules (`5 bps` equities/ETFs, `15 bps` crypto, `30 bps` memes/penny stocks, `500 bps/side = 10%` round-trip CS2 skins) with exact `1.00x` Mountain seam anchoring; (iv) auditing **8-step component ablation**, **4 chronological sub-periods (`2017–2026`)**, and **±20% simultaneous parameter perturbations**; and (v) running 20-year Monte Carlo evaluations with `Cash_Only`, `Shannon_50_50`, and a **100% de-meaned (`0%` drift) block bootstrap**. Under realistic `10 bps` taker fees and `0%` cash APY on BTC 5m (`2017–2026`), pure `BEDROCK` delivers `27.56x` (`42.9%` CAGR, Sharpe `1.17`, MaxDD `44.6%`) vs. `Buy_Hold` `13.92x` (`32.8%` CAGR, Sharpe `0.76`, DD `84.0%`), `SMA200_Faber` `13.70x`, and `TSMOM_MOP12` `8.08x`, while preserving `17.16x` even at `30 bps` + `0%` APY and `16.30x` under `+24h` latency + `30 bps` fees. Across 49 daily assets under `5–500 bps` fees, constant-mix `Shannon_50_50` retains higher geometric means due to wide-band resistance on hyper-volatile and CS2 outliers (`4.60x` vs. `3.93x` on $P$), whereas `BEDROCK` leads cross-asset **median** return (`3.67x` vs. `3.01x` on $P$, `6.15x` vs. `5.79x` on Mountain, `6.16x` vs. `5.78x` on Valley) with `0/196` liquidations. Parameter perturbations confirm a flat plateau (`37.03x–42.40x`, median `39.37x`), and a 100% de-meaned 20-year block bootstrap at `0%` APY yields `19.62x` (`46/50` beating `Hold = 0.99x` and `Cash = 1.00x`).

---

## 1. Introduction

Non-stationary asset allocation faces a structural trilemma:
1. **Passive Buy-and-Hold** captures secular equity/crypto drift only while $\mu > \frac{1}{2}\sigma^2$, finishing at `1.00x` (minus entry fee) over symmetric Mountain ($P \to 1/P$) or Valley ($1/P \to P$) reversals after ~94% average drawdowns.
2. **Symmetric Constant-Mix & Grid Market Makers** (`Shannon_50_50`, `GeoGrid_2pct`, `EG_Universal98`) capture Fernholz–Shannon variance pumping $\gamma^*(w) = \frac{1}{2}w(1-w)\sigma^2$ in oscillating regimes, yet retain 50% crash beta during bear trends (`Shannon_50_50` falls to `0.59x` on BTC 5m $1/P$ at `10 bps`, and `0.02x` in Markov crash-jump paths).
3. **Un-gated Leveraged Trend** (`SMA200_1.5x_Lev`) accelerates smooth bull markets (`NVDA`), yet suffers irreversible discrete tail liquidation whenever drop $\delta \ge 1/L$ (`29` liquidations across `196` daily benchmark runs).

We separate single-asset USD-cash BEDROCK controllers (`BEDROCK` in $[0,1]$ and `BEDROCK MX` up to $1.80\times$) cleanly from Gold-reserve overlays (`BEDROCK Aurum` and `BEDROCK MAX`), which are benchmarked exclusively against SOTA baselines equipped with the identical causal and topologically matched Gold reserve (`*_Au`).

---

## 2. Related Work

BEDROCK synthesizes four quantitative literatures: (i) ergodic fractional Kelly growth and carry constraints (Kelly, 1956; MacLean, Thorp, & Ziemba, 2011); (ii) Universal Portfolios and Stochastic Portfolio Theory (Cover, 1991; Helmbold et al., 1998; Shannon, 1966; Fernholz, 2002) alongside AMM Loss-Versus-Rebalancing duality (Milionis et al., 2022); (iii) tactical moving-average timing (`SMA200_Faber`; Faber, 2007), multi-horizon volatility-scaled time-series momentum (`TSMOM_MOP12`; Moskowitz, Ooi, & Pedersen, 2012), volatility-managed momentum (`VolManaged_MM17`; Moreira & Muir, 2017), Bipower Variation (`BPV`; Barndorff-Nielsen & Shephard, 2004), and Bayesian Online Changepoint Detection (`BOCPD`; Adams & MacKay, 2007); and (iv) Leland–Whalley–Wilmott transaction-cost hysteresis bands ($\mathcal{O}(\tau^{1/3})$; Leland, 1985; Whalley & Wilmott, 1997).

---

## 3. Core Idea & Topological Symmetry

To prevent single-trajectory bull bias, every asset is evaluated across four topologies anchored strictly on bar-0 opening price $P_0^{\text{open}}$:
- **$P$ (Real):** Historical OHLCV sequence $[P_0, \dots, P_T]$.
- **$1/P$ (Bear Mirror):** Exact reciprocal path $(P_0^{\text{close}})^2 / P_t$ (`high` $\leftrightarrow$ `low`).
- **Mountain ($P \to 1/P$):** Historical bull leg stitched smoothly at $c_{\text{stitch}} = P_0^{\text{open}} P_T^{\text{close}}$ into its reciprocal crash leg (`Buy_Hold` finishes at exact `1.00x` minus entry fee across all 49 assets).
- **Valley ($1/P \to P$):** Crash leg entered first, stitched smoothly into the recovery leg (`Buy_Hold` = exact `1.00x` minus fee).

Critically, whenever a baseline or `Aurum`/`MAX` uses the `PAXG` Gold reserve on `1/P`, Mountain, or Valley, `transform_gold_for_topology` applies the **exact matching inversion / stitched mirror to Gold** (`1/PAXG` on `1/P`, `Mtn(PAXG)` on Mountain, `Val(PAXG)` on Valley) so un-inverted bull Gold can never distort inverted bear returns.

---

## 4. Mathematical Theory, Hand Proofs, and Scope of Lean 4 Verification

### 4.0 Explicit Scope Boundary of Lean 4 Verification
All proofs in [`proofs/BEDROCK.lean`](https://github.com/bababyVN/BEDROCK/blob/main/proofs/BEDROCK.lean) (`namespace BEDROCK`, `lean proofs/BEDROCK.lean` → exit code `0`, `0 sorry`) formally verify **structural risk-control invariants, Lipschitz smoothness, fee-breakeven conditions, and deterministic zero-drift payoff identities over exact rationals (`Rat`)**. They establish that the execution algebra cannot silently blow up from division, leverage overrun, or non-monotone gating—they do **not** mathematically prove out-of-sample predictability of `BPV`, `BOCPD`, `Kalman`, or `IR-Softmax` signals, which is tested empirically in Section 7.

### 4.1 Spot Bounds & Zero Ruin (`cvt_pipeline_unit`, `spot_zero_ruin_pos`, `margin_ruin_threshold`)
For normalized factors $w_{\text{trend}}, \eta_{\text{vol}}, \beta_{\text{bear}}, p_{\text{lam}}, s_{\text{semi}}, s_{\text{skew}} \in [0, 1]$, recursive convex blending and multiplication preserve $w_t \in [0, 1]$. Whenever $W_t > 0$, $r_f \ge 0$, $\tau \in [0, 1)$, $\Delta w \in [0, 1]$, and $R_t > 0$, post-step equity satisfies:
$$W_{t+1} = W_t (1 - \tau\Delta w)\big((1 - w_t)(1 + r_f) + w_t R_t\big) > 0.$$
Conversely, any linear margin $L > 1$ suffers complete wipeout at positive price factor $R_{\text{ruin}} = (L - 1)/L > 0$.

### 4.2 Drawdown Convexity & Valley Base Law (`drawdown_recovery_strict_excess`, `mountain_equals_valley_ideal`, `valley_crash_preservation_multiplies_recovery`)
For $d \in (0, 1)$, required recovery gain exceeds $d$ strictly by $\frac{d}{1-d} - d = \frac{d^2}{1-d} > 0$. In a Valley path $W_{\text{val}} = W_0 G_{\text{bear}} G_{\text{bull}}$, crash avoidance ($G_{\text{bear}}^{\text{BOT}} > G_{\text{bear}}^{\text{Hold}}$) multiplies all recovery compounding proportionally.

### 4.3 Smooth Allocation & Asymmetric Laminar Law (`hermiteRamp_monotone_and_lipschitz2`, `asymLaminar_fast_exit`, `asymLaminar_choppy_shield`)
Defining $H_p(u) = (1 - p)(3u^2 - 2u^3) + p(2u - u^2)$ ($p, u \in [0, 1]$) eliminates the divergent slope of power ramps $u^{0.6}$ at $0^+$ and satisfies global 2-Lipschitz monotonicity: $0 \le H_p(u_2) - H_p(u_1) \le 2(u_2 - u_1)$ since $C(u_1,u_2) = 2u_1(1-u_1) + 2u_2(1-u_2) + u_1(1-u_2) + u_2(1-u_1) \in [0, 2)$. Defining $T_{\text{asym}} = \min(T_{\text{slow}}, T_{\text{fast}}) + p_{\text{lam}} \max(0, T_{\text{fast}} - T_{\text{slow}})$ exits crashes with zero lag ($T_{\text{fast}} \le T_{\text{slow}} \implies T_{\text{asym}} = T_{\text{fast}}$) while blocking choppy bear rallies ($p_{\text{lam}} = 0 \implies T_{\text{asym}} \le T_{\text{slow}}$).

### 4.4 Short Volatility Drain & Discrete Jump Cap (`short_kills_shannon`, `smartHalfKelly_disables_on_weak_or_mirror`, `discrete_jump_survival_iff`)
Under $\gamma^*(w) = \frac{1}{2}w(1-w)\sigma^2$, any short weight $w = -s < 0$ flips Shannon harvesting negative ($\gamma^*(-s) = -\frac{1}{2}s(1+s)\sigma^2 < 0$). Long leverage $L \ge 1$ survives discrete bar drop $\delta \in (0,1)$ iff $(1-L) + L(1-\delta) = 1 - L\delta > 0 \iff L < 1/\delta$; rate-aware Half-Kelly $L_{\text{smart}} = \max(1, \min(L_{\max}, \frac{\mu - r_{\text{borrow}}}{2\sigma^2}))$ reverts automatically to $1.00\times$ Spot whenever $\mu - r_{\text{borrow}} \le 2\sigma^2$, while $L_{\max} = 1.80$ survives all single-bar shocks $\delta < 55.56\%$.

### 4.5 Zero-Drift Rebalancing Theorem & Exact Failure Boundaries (`zero_drift_roundtrip_beats_hold`, `leland_breakeven_iff`, `pathwise_energy_conservation`)
Across any round-trip cycle $(1+u)(1-d)=1$ ($u > 0$, `Buy_Hold = 1.00x`), fixed rebalancing weight $w \in (0, 1)$ yields exact wealth multiple:
$$G_{\text{reb}}(w, u) = (1 + wu)\left(1 - \frac{wu}{1+u}\right) = 1 + \frac{w(1-w)u^2}{1+u} > 1.$$
**Failure Boundaries:** (i) Dead zero-volatility ($u = 0 \implies G_{\text{reb}} = 1$); (ii) Sub-breakeven volatility ($\sigma^2 \le 8c_{\text{drag}}$); (iii) Negative lag covariance ($2x_1 x_2 < 0$, stationary OU chop) inducing trend-whipsaw decay; and (iv) Monotone low-vol bull lag (`NVDA`, `SPY`) relative to $100\%$ passive equity beta.

---

## 5. Execution Protocol, Realistic Friction, & Taker Focus

1. **Strict Daily `1D` Open Execution:** Both BEDROCK and all SOTA baselines execute rebalances strictly once per bar at daily **`open`**, while still evaluating worst-case liquidation across all 4 points `[open, low, high, close]`.
2. **Realism on `5m` Taker Execution vs. `2 bps` Maker:** Running 4,800+ rebalances on 5m bars at `2 bps` maker ignores limit-order adverse selection (passive bids fill 100% when price slices through them and miss bounces). We therefore highlight **`Taker_10bps`** (`10 bps` deterministic taker + slippage) and **`Heavy_30bps`** (`30 bps`) alongside **`0% Cash APY`** as the realistic live baselines, treating `2 bps` maker as an idealized upper bound.
3. **Cash APY Accounting & Live Yield Risk:** Real spot exchange USDT sitting ready to buy fills earns `0%`; earning `4%` requires shifting idle cash off-book (e.g., T-bills / lending protocols) with settlement delay and counterparty risk. Every major benchmark below therefore reports **both `4% Cash APY` and stripped `0% Cash APY`**.
4. **Per-Category Realistic Fee Schedule (49 Assets):** `Stock/Index/Bond/Commodity`: `5 bps`; `Crypto (1D)`: `15 bps`; `Meme/NFT/Penny`: `30 bps`; `CS2 Digital Skins`: `500 bps/side` (`10%` round-trip marketplace fee, triggering BEDROCK's Macro Binary Gate).

---

## 6. Empirical Results & Audit Controls

### 6.1 BTC 5m SOTA vs. BEDROCK: Realistic `10 bps` Taker (`4%` & `0%` APY), `30 bps` Heavy, & `2 bps` Maker

Sources: [`btc_4topologies_sota_vs_bedrock.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/btc_4topologies_sota_vs_bedrock.csv), [`btc_5m_fee_cash_ablation.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/btc_5m_fee_cash_ablation.csv)

#### Table 7.1a: BTC 5m Realistic Taker (`10 bps`) Across All 4 Topologies (`4% Cash APY` & `0% Cash APY`)

| Group & Strategy | **10bps / 4% APY:** $P$ (CAGR, Sh) | $1/P$ | Mtn ($P\!\to\!1/P$) | Val ($1/P\!\to\!P$) | **10bps / 0% APY:** $P$ (CAGR, Sh) | $1/P$ | Mtn | Val |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USD-Cash Single-Asset** | | | | | | | | |
| `Buy_Hold` | 13.92x (32.8%, Sh 0.76) | 0.07x | 1.00x (-0.0%) | 1.00x (-0.0%) | 13.92x (32.8%, Sh 0.76) | 0.07x | 1.00x | 1.00x |
| `GeoGrid_2pct` | 5.28x (19.6%) | 0.18x | 0.70x (-1.9%) | 3.12x (6.3%) | 5.28x (19.6%) | 0.18x | 0.70x | 3.12x |
| `SMA200_Faber` | 16.22x (35.0%, Sh 0.86) | 1.56x | 14.83x (15.6%) | 15.10x (15.7%) | 13.70x (32.6%, Sh 0.82) | 1.26x | 10.02x | 10.29x |
| `TSMOM_MOP12` | 10.24x (28.5%, Sh 1.15) | **3.12x** | 28.19x (19.7%) | 40.29x (22.0%) | 8.08x (25.2%, Sh 1.05) | **2.38x** | 16.92x | 24.24x |
| `VolManaged_MM17` | 13.98x (32.9%, Sh 0.87) | 1.52x | 22.71x (18.3%) | 10.41x (13.4%) | 11.85x (30.5%, Sh 0.83) | 1.16x | 14.65x | 6.66x |
| `Shannon_50_50` | 8.43x (25.8%, Sh 0.85) | 0.59x | 4.98x (9.0%) | 4.98x (9.0%) | 6.87x (23.1%, Sh 0.79) | 0.49x | 3.39x | 3.39x |
| `EG_Universal98` | 8.10x (25.3%, Sh 0.84) | 0.59x | 4.55x (8.5%) | 4.56x (8.5%) | 6.77x (22.9%, Sh 0.78) | 0.49x | 3.13x | 3.13x |
| `SMA200_1.5x_Lev` | 15.69x (34.5%, Sh 0.77) | 0.78x | 5.77x (9.9%) | 5.22x (9.3%) | 13.25x (32.1%, Sh 0.75) | 0.62x | 3.90x | 3.56x |
| **`BEDROCK` (0x)** | **34.16x** (**46.3%**, **Sh 1.24**) | 2.48x | **103.56x** (28.4%) | **81.23x** (26.7%) | **27.56x** (**42.9%**, **Sh 1.17**) | 1.93x | **65.09x** | **51.01x** |
| **`BEDROCK_MX`** | **41.90x** (**49.5%**, Sh 1.23) | 2.48x | **127.03x** (29.8%) | **79.89x** (26.6%) | **33.77x** (**46.1%**, **Sh 1.17**) | 1.93x | **79.74x** | **50.24x** |
| **Symmetric Gold Overlays (`*_Au`)** | | | | | | | | |
| `SMA200_Faber_Au` | 17.40x (36.0%, Sh 0.86) | 1.32x | 13.90x (15.2%) | 13.23x (14.9%) | 15.56x (34.4%, Sh 0.84) | 1.12x | 10.25x | 10.63x |
| `TSMOM_MOP12_Au` | 11.64x (30.3%, Sh 1.16) | **2.42x** | 26.30x (19.2%) | 44.50x (22.7%) | 9.97x (28.1%, Sh 1.09) | **1.95x** | 18.13x | 33.84x |
| `VolManaged_MM17_Au` | 11.82x (30.5%, Sh 0.82) | 1.30x | 16.64x (16.4%) | 6.91x (11.0%) | 10.48x (28.8%, Sh 0.79) | 1.04x | 11.56x | 5.06x |
| `Shannon_50_50_Au` | 10.02x (28.2%, Sh 0.88) | 0.39x | 2.76x (5.6%) | 5.22x (9.3%) | 9.43x (27.3%, Sh 0.87) | 0.37x | 2.60x | 4.95x |
| **`BEDROCK_Aurum`** | **46.30x** (**51.1%**, **Sh 1.30**) | 1.93x | **112.90x** (29.0%) | **111.26x** (28.9%) | **40.39x** (**49.0%**, **Sh 1.26**) | 1.60x | **80.98x** | **86.17x** |
| **`BEDROCK_MAX`** | **56.65x** (**54.5%**, Sh 1.29) | 1.93x | **138.15x** (30.4%) | **109.62x** (28.8%) | **49.42x** (**52.2%**, Sh 1.25) | 1.60x | **99.06x** | **84.97x** |

- Under **simultaneous `Heavy_30bps` (`30 bps`) + `0%` Cash APY** on BTC 5m $P_{\text{Real}}$: `Buy_Hold` `13.89x` (`32.8%`, DD `84.0%`, Sh `0.76`) | `SMA200_Faber` `11.67x` (Sh `0.78`) | `TSMOM` `6.42x` (Sh `0.94`) | `Shannon` `6.70x` (Sh `0.78`) | **`BEDROCK` `17.16x` (`35.8%`, DD `47.1%`, Sh `1.03`, Sortino `1.68`)** | **`BEDROCK_MX` `19.63x` (`37.8%`, Sh `1.02`, Sortino `1.69`)** | **`BEDROCK_MAX` `21.54x` (`39.2%`, Sh `1.03`)**.
- At idealized `2 bps` maker (`4%` APY), `BEDROCK` achieves `41.32x` / `2.95x` / `148.39x` / `116.65x`, and `BEDROCK_MAX` with symmetric Gold achieves `79.56x` / `2.57x` / `255.98x` / `211.36x` (dropping from `4.08x` to `2.57x` on $1/P$ once Gold is consistently inverted!). Under **+24h (`288` bars) latency + `30 bps`**, `BEDROCK` preserves `16.30x` (`19.60x` MX, MaxDD `51.1%`).

### 6.2 All 49 Daily Assets Under Realistic `5–500 bps` Fees & Symmetric Gold (`4%` & `0%` Cash APY)

Sources: [`assets_all49_sota_summary.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/assets_all49_sota_summary.csv), [`assets_49_sota_vs_bedrock.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/assets_49_sota_vs_bedrock.csv)

| Topology | Strategy | GeoMean (`4%`) | **Median (`4%`)** | MedCAGR / MedSh (`4%`) | GeoMean (`0%`) | **Median (`0%`)** | AvgMaxDD (`4%` / `0%`) | Liq |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P_Real`** | `Buy_Hold` | 1.52x | 1.85x | 9.6% / 0.61 | 1.52x | 1.85x | 83.1% / 83.1% | 0 |
| | `TSMOM_MOP12` | 1.46x | 2.27x | 10.8% / 0.63 | 1.19x | 1.71x | **37.8%** / **42.1%** | 0 |
| | `Shannon_50_50` | **4.60x** | 3.01x | 13.1% / 0.65 | **3.92x** | 2.57x | 60.6% / 61.7% | 0 |
| | `SMA200_1.5x_Lev` | 0.05x | 0.31x | -14.3% / 0.39 | 0.04x | 0.27x | 83.6% / 84.2% | **6** |
| | **`BEDROCK`** | 3.93x | **3.67x** | **16.3% / 0.73** | 3.28x | **2.93x** | 58.0% / 60.6% | **0** |
| | **`BEDROCK_MX`** | 3.95x | 3.49x | **16.4% / 0.73** | 3.29x | 2.92x | 58.4% / 60.9% | **0** |
| | `Shannon_50_50_Au` | **5.41x** | 3.64x | 15.4% / 0.69 | **5.17x** | 3.53x | 61.8% / 62.0% | 0 |
| | **`BEDROCK_Aurum`** | 4.11x | **4.31x** | **18.7% / 0.73** | 3.69x | **4.18x** | 59.2% / 60.5% | **0** |
| **`1/P_Inv`** | `Buy_Hold` | 0.65x | 0.54x | -8.8% / 0.37 | 0.65x | 0.54x | 90.3% / 90.3% | 0 |
| | `TSMOM_MOP12` | 1.33x | 1.79x | 7.5% / **0.43** | 1.06x | 1.43x | **40.0%** / **45.0%** | 0 |
| | `Shannon_50_50` | **3.01x** | 1.71x | **8.5% / 0.43** | **2.56x** | **1.59x** | 68.3% / 70.3% | 0 |
| | **`BEDROCK`** | 2.03x | **1.81x** | 6.1% / 0.36 | 1.67x | 1.43x | 59.0% / 63.1% | **0** |
| | `Shannon_50_50_Au` | **1.95x** | **1.17x** | **2.5% / 0.31** | **1.86x** | **1.17x** | 76.1% / 76.5% | 0 |
| | `BEDROCK_Aurum` | 1.41x | 0.98x | -0.2% / 0.21 | 1.22x | 0.83x | 67.3% / 69.8% | **0** |
| **`Mtn (P->1/P)`** | `Buy_Hold` | 0.99x | 1.00x | -0.0% / 0.43 | 0.99x | 1.00x | 94.2% / 94.2% | 0 |
| | `TSMOM_MOP12` | 2.60x | 4.64x | **13.5% / 0.59** | 1.73x | 3.64x | **44.9%** / **52.6%** | 0 |
| | `Shannon_50_50` | **13.87x** | 5.79x | 12.7% / 0.49 | **10.09x** | **4.44x** | 75.8% / 78.3% | 0 |
| | **`BEDROCK`** | 8.60x | **6.15x** | 11.5% / 0.54 | 5.91x | 3.99x | 68.4% / 73.1% | **0** |
| | **`BEDROCK_Aurum`** | 6.17x | **6.32x** | 10.5% / 0.50 | 4.75x | **4.80x** | 73.9% / 76.8% | **0** |
| **`Val (1/P->P)`** | `Buy_Hold` | 0.99x | 1.00x | -0.0% / 0.43 | 0.99x | 1.00x | 93.8% / 93.8% | 0 |
| | `Shannon_50_50` | **13.87x** | 5.78x | 12.7% / 0.48 | **10.09x** | **4.44x** | 74.4% / 76.5% | 0 |
| | **`BEDROCK`** | 8.25x | **6.16x** | **13.9%** / 0.52 | 5.68x | 3.94x | 67.1% / 71.7% | **0** |

*Critical Finding:* Once Gold is inverted on `1/P`, **pure USD cash (`BEDROCK`: `2.03x` @ `4%` / `1.67x` @ `0%`) beats symmetric Gold-overlay `BEDROCK_Aurum` (`1.41x` / `1.22x`) on `1/P`, Mountain, and Valley**—proving `Aurum` is strictly a bull-commodity diversification overlay rather than a topological bear hedge.

### 6.3 Selected Multi-Asset Showcases (`5–500 bps` Realistic Fees, Matched Gold)

| Asset (Fee) | Topo | Hold | Faber200 | TSMOM | Shannon | BEDROCK | MAX | TSMOM_Au | Shan_Au |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PAXG`** (`5bps`) | `P/1/P/Mtn/Val` | 1.85/0.54/1.00/1.00 | 1.71/1.06/1.95/1.90 | 1.89/1.06/1.93/1.86 | 1.59/0.86/1.37/1.37 | **2.02/1.04/2.12/2.09** | 2.05/0.93/1.91/1.97 | 1.83/0.96/1.73/1.71 | 1.85/0.54/0.77/1.42 |
| **`DOGE`** (`30bps`) | `P/1/P/Mtn/Val` | 12.61/0.08/1.00/1.00 | 16.25/1.20/20.65/24.50 | 9.90/1.79/17.80/15.04 | 16.77/1.32/22.19/22.19 | **53.34/3.55/179.59/181.31** | **55.11**/2.17/118.28/169.07 | 10.75/1.23/13.41/17.88 | 18.36/0.82/11.42/20.80 |
| **`ETH`** (`15bps`) | `P/1/P/Mtn/Val` | 5.46/0.18/1.00/1.00 | 15.86/1.66/39.56/39.51 | 6.18/3.18/19.22/24.29 | 6.76/1.23/8.33/8.33 | **21.98/6.07/141.14/141.35** | **27.48**/4.34/123.75/148.47 | 7.35/2.40/17.51/26.76 | 7.89/0.78/4.42/8.01 |
| **`SOL`** (`15bps`) | `P/1/P/Mtn/Val` | 24.71/0.04/1.00/1.00 | 105.20/1.53/121.30/64.71 | 5.86/2.52/15.79/17.22 | 14.94/0.60/9.01/9.01 | **111.20**/2.30/**314.16/271.43** | **136.57**/1.79/**283.56/384.63** | 7.07/1.89/14.41/23.88 | 17.94/0.39/5.39/9.76 |
| **`RIOT`** (`30bps`) | `P/1/P/Mtn/Val` | 7.00/0.14/1.00/1.00 | 4.54/0.49/4.99/4.32 | 6.46/3.19/18.51/25.65 | 15.62/2.26/35.39/35.21 | **17.07/5.60/87.48/88.61** | **18.85**/4.28/71.67/83.81 | 6.81/2.25/13.95/26.90 | 17.91/1.38/17.48/32.12 |
| **`NVDA`** (`5bps`) | `P/1/P/Mtn/Val` | **65.22**/0.02/1.00/1.00 | 60.59/**1.17/98.86/98.75** | 16.78/0.97/16.63/20.96 | 13.55/0.21/2.85/2.85 | 14.60/0.53/8.86/8.37 | 20.75/0.38/8.91/8.55 | 20.34/0.76/15.93/19.87 | 16.62/0.14/1.60/2.94 |
| **`SPY`** (`5bps`) | `P/1/P/Mtn/Val` | **3.85**/0.26/1.00/1.00 | 2.72/0.83/2.28/2.28 | 2.42/0.96/2.27/2.48 | 2.48/0.65/1.61/1.61 | 2.41/0.84/2.07/2.05 | 2.43/0.68/1.65/1.64 | 2.47/0.83/2.04/2.14 | 3.05/0.43/0.93/1.72 |
| **`CS2_AK`** (`500bps`) | `P/1/P/Mtn/Val` | 0.83/1.09/0.95/0.95 | 0.00/0.00/0.00/0.00 | 0.00/0.00/0.00/0.00 | **1.35/1.55/2.14/2.14** | 0.46/0.40/0.26/0.18 | 0.17/0.12/0.03/0.01 | 0.00/0.00/0.00/0.00 | 1.31/1.07/0.96/1.29 |

### 6.4 Component Ablation Study (Isolating Every Layer's True Contribution)

Source: [`component_ablation_summary.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/component_ablation_summary.csv)

| Ablation Stage | BTC 5m (`10bps`, `4%`) Mult (CAGR, Sh, DD, Tr) | BTC 5m (`10bps`, `0%`) | 49 Assets (`P_Real`) Geo / Med / DD | 49 Assets (`Mtn`) Geo / Med / DD |
| :--- | :---: | :---: | :---: | :---: |
| `1. Base_Trend` | **44.68x** (50.6%, 1.23, 45.9%, 2,350) | **36.55x** | 1.42x / 2.36x / 64.8% | 1.92x / 3.84x / 74.9% |
| `2. +BPV_Jump` | 40.78x (49.1%, 1.15, 58.3%, 2,042) | 33.47x | 1.38x / 2.10x / 66.6% | 1.96x / 3.49x / 74.5% |
| `3. +BOCPD_Semi` | 40.00x (48.8%, 1.20, 53.9%, 2,297) | 32.54x | 1.51x / 2.29x / 64.6% | 2.02x / 4.14x / 72.2% |
| `4. +Kalman_IR` | 37.71x (47.8%, 1.16, 51.3%, 2,093) | 30.76x | 1.59x / 2.82x / 65.3% | 2.45x / 4.58x / 74.7% |
| `5. +Hermite_Schmitt` | 33.94x (46.2%, 1.11, 52.5%, 1,945) | 27.97x | 1.50x / 2.54x / 67.4% | 2.21x / 4.68x / 77.0% |
| `6. +Shannon_Chop` | 34.13x (46.3%, **1.23**, **42.7%**, 3,566) | 27.54x | 2.07x / 3.26x / 61.3% | 3.28x / 6.11x / 70.8% |
| `7. +KERS_1H` | 34.17x (46.3%, **1.24**, 42.5%, 4,798) | 27.57x | *(intraday only)* | *(intraday only)* |
| `8. Full_Leland_BEDROCK` | 34.16x (46.3%, **1.24**, **42.5%**, 4,743) | 27.56x | **3.93x / 3.67x / 58.0%** | **8.60x / 6.15x / 68.4%** |

*Ablation Takeaways & Component Pruning Note:* Naive `Base_Trend` looks inflated on single-path bull `BTC` (`44.68x`), yet fails across 49 heterogeneous assets (`1.42x` GeoMean on $P$, `1.92x` on Mountain). Cross-asset lift comes from `+BOCPD` / `+Kalman_IR`, `+Shannon_Chop` (slashing BTC DD from `52.5%` to `42.7%` and lifting 49-asset Mountain `2.21x -> 3.28x`), and `+Leland_Band` (jumping 49-asset GeoMean from `2.07x -> 3.93x` on $P$ and `3.28x -> 8.60x` on Mountain). Conversely, **`+KERS_1H` adds `~1,230` trades for virtually zero lift at `10 bps` taker (`34.13x -> 34.17x`)** (adding `+1.06x` only at idealized `2 bps`), so we explicitly recommend disabling `enable_1h_osc=False` in taker/high-fee production.

### 6.5 4-Era Chronological Audit (`10 bps` Taker, `4%` & `0%` APY) & ±20% Sensitivity

Sources: [`btc_4era_subperiods_10bps.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/btc_4era_subperiods_10bps.csv), [`parameter_sensitivity_btc5m.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/parameter_sensitivity_btc5m.csv)

| BTC 5m Era (`10bps`) | Hold (DD%) | Faber200 (`4%`/`0%`) | TSMOM (`4%`/`0%`) | Shannon (`4%`/`0%`) | **BEDROCK (`4%` / `0%` APY)** | **BEDROCK_MX (`4%` / `0%`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. 2017–2019` | 1.69x (84%) | 2.22x / 2.10x | 1.63x / 1.51x | 1.80x / 1.72x | **3.91x** / **3.68x** (Sh 1.48/1.43, DD 42%/45%) | **3.91x** / **3.68x** |
| `2. 2020–2021` | **6.42x** (63%) | 2.68x / 2.63x | 2.76x / 2.62x | 3.15x / 3.03x | **4.94x** / **4.75x** (Sh 2.13/2.08, DD **26%**) | **5.56x** / **5.35x** |
| `3. 2022–2023` | 0.91x (68%) | 1.44x / 1.38x | **1.56x / 1.49x** | 1.08x / 1.02x | 1.16x / 1.10x (Sh 0.42/0.32, DD **30%**) | 1.16x / 1.10x |
| `4. 2024–2026` | 1.40x (56%) | 1.47x / 1.40x | 1.18x / 1.10x | 1.36x / 1.28x | **1.53x / 1.43x** (Sh 0.69/0.61, DD **26%**) | **1.65x / 1.55x** |

**±20% Parameter Plateau:** Randomly perturbing all 10 major thresholds simultaneously across `20` Monte Carlo draws (`Uniform[0.80, 1.20]`) produces **`37.03x–42.40x` (median `39.37x`)** at `2 bps` and **`30.75x–35.62x` (median `32.54x`)** at `10 bps`.

### 6.6 20-Year Unseen Monte Carlo: Including `Cash_Only`, `Shannon`, `0%` Cash APY, & `100% De-Meaned Bootstrap`

Source: [`future_20yr_montecarlo_summary.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/future_20yr_montecarlo_summary.csv) (`N = 50` 7,300-day worlds per regime)

| World (20y, `N=50`) | Model | GeoMean (`4%` APY) | **GeoMean (`0%` APY)** | **Median (`0%` APY)** | AvgDD (`0%` APY) | >Cash (`0%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1. ZeroDrift_RW`** | `Cash_Only` | 2.23x | 1.00x | 1.00x | **0.0%** | — |
| | `Buy_Hold` / `TSMOM` | 1.11x / 2.82x | 1.11x / 1.64x | 1.05x / 1.58x | 92.7% / 58.3% | 25 / 35 |
| | `Shannon_50_50` / `BEDROCK` | **4.03x** / 2.46x | **2.71x** / 1.50x | **2.45x** / 1.44x | 70.6% / 71.0% | **37** / 31 |
| **`2. Flat_OU_Chop`** | `Cash_Only` / `Shannon` | 2.23x / **3.05x** | 1.00x / **2.04x** | 1.00x / **1.87x** | 0.0% / 32.8% | — / **50** |
| | `TSMOM` / `BEDROCK` | 0.21x / 0.14x | 0.12x / 0.08x | 0.13x / 0.09x | 88.7% / 91.3% | 0 / 0 |
| **`3. Markov+Jumps`** | `Cash_Only` / `TSMOM` / `BEDROCK` | **2.23x** / 0.61x / 0.21x | **1.00x** / 0.33x / 0.12x | **1.00x** / 0.38x / 0.13x | 0.0% / 80.4% / 92.7% | — / 5 / 3 |
| **`4. Lost_Decade_Bear`** | `Cash_Only` / `TSMOM` / `Shannon` / `BEDROCK` | **2.23x** / 1.03x / 0.71x / 0.80x | **1.00x** / 0.59x / 0.47x / 0.47x | **1.00x** / 0.53x / 0.44x / 0.42x | 0.0% / 70.0% / 76.8% / 76.0% | — / 13 / 12 / 12 |
| **`5. Shuffled_Boot(Raw)`** | `Hold` / `TSMOM` / `Shannon` / `BEDROCK` | 23.98 / 18.11 / 87.13 / **165.22x** | 23.98 / 9.73 / 58.38 / **99.13x** | 1.05 / 7.99 / 40.27 / **85.37x** | 96.0 / 51.9 / 76.7 / 72.8% | 37 / 50 / 50 / **50** |
| **`5b.DeMeaned_Boot(0%drift)`** | `Hold` / `TSMOM` / `Shannon` / `BEDROCK` | 0.99 / 7.90 / 18.29 / **33.27x** | 0.99 / 4.18 / 12.27 / **19.62x** | 1.00 / 4.14 / 12.62 / **18.02x** | 98.5 / 54.7 / 82.2 / 76.6% | 27 / 47 / 50 / **46** |

Even after subtracting **both** 100% of historical upward drift (`Hold = 0.99x`, Median `1.00x`) and `4%` interest carry (`0% Cash APY`), `BEDROCK` earns **`19.62x`** (`19.82x` `MX`) on `5b.DeMeaned_Bootstrap`, beating `TSMOM` (`4.18x`) and `Shannon` (`12.27x`).

---

## 7. Live Validation Plan & Limitations

1. **Live Paper / Small-Capital Forward Log (3–6 Months Required Before Scale):** Before deploying leveraged `MX`/`MAX` tiers live, operators should log 3–6 months of small-size `BEDROCK` (`0x` spot, `enable_1h_osc=False` on taker venues) capturing daily causality snapshots (`compute_live_allocation`), actual order-book limit/taker fill slippage vs. daily `open` simulated prints, and realized idle USDT interest.
2. **Stationary Range & Smooth Equity Limits:** BEDROCK underperforms `Shannon_50_50` on `Flat_OU_Chop` (`0.08x`) and CS2 `500 bps` skins (`0.46x` vs. `1.35x`), and trails passive `Buy_Hold` on low-crash equity beta (`NVDA`, `SPY`).

---

## Appendix A: Full Mathematical Specification & Hyperparameter Registry

Every quantity below uses strictly $\mathcal{F}_{t-1}$ daily bars shifted by one period (`.shift(1)` in `prepare_cvt_features`):

| Module | Exact Mathematical Formula / Update Rule | Key Constants |
| :--- | :--- | :--- |
| **BPV & Jump Decomposition** | $\text{BPV}_d = \sqrt{\frac{\pi}{2}}\sqrt{\text{EMA}_{20}(\|r_t\|\|r_{t-1}\|)}$; $J_t = \max(0, \sigma_{r,20}^2 - \text{BPV}_d^2)$; `jump_share` $= J_t / \sigma_{r,20}^2$ | span $=20$ d, `j_w` $= \min(0.35, 0.12 + 0.30 \max(J_{\text{sh}}, \text{gap}/0.35))$ |
| **BOCPD Hazard Baseline** | Surprise $z_t = \|r_t\| / (\sigma_{\text{slow}}/\sqrt{T_y})$; hazard $h_t = 0.012$ if $z_t < 2.2$ else $\min(0.18, 0.012 + 0.05(z_t - 2.2))$; $\hat{d}_t = (1-h_t)\hat{d}_{t-1} + h_t \cdot d_t$ | $z_{\text{thr}} = 2.2$, $h_0 = 0.012$ |
| **Jump-Adaptive Kalman** | $x^{\text{lvl}}_{t\|t} = \hat{x}_t + k_1 \nu_t$, $v_t = 0.96 v_{t-1} + k_2 \nu_t$; $k_1 = 0.12$ ($\|z_\nu\| < 2.2$) else $\min(0.55, 0.12 + 0.14(\|z_\nu\| - 2.2))$; $k_{\text{sig}} = \tanh(8 v_t / \sigma_{20})$ | $z_\nu = 2.2$, gain $= 8.0$, vel decay $= 0.96$ |
| **IR-Softmax Blending** | Multi-horizon causal signals over scales $k \in \{5,\dots,360\}$ weighted by $\text{softmax}(3.5 \cdot \text{clip}(\text{IR}_k, \pm 2.2))$, EWMA decay $\alpha_{\text{IR}} = 2/91$ | temp $\tau_{\text{IR}} = 3.5$, $\alpha_{\text{IR}} = 2/91$ |
| **Hermite-Schmitt Regime** | Daily streak flips `schmitt_bear` $\to$ True if $T_t < c_{\text{bear}} - 0.05$ for 3d, False if $T_t > c_{\text{bear}} + 0.12$; $u = \text{clip}((T_t - c_{\text{bear}} + 0.05)/(0.50 - c_{\text{bear}}), 0, 1)$; $w_{\text{trend}} = H_{\text{pers}}(u)\cdot \beta_f$ | $c_{\text{bear}} = -0.16 - 0.22 c_{\text{calm}}$, streak $=3$d |
| **Flow Laminarity & Shannon** | $p_{\text{lam}} = 0.50\text{clip}(\frac{\text{ER} - \text{ER}_{\text{lo}}}{0.28}) + 0.35\text{clip}(\frac{61 - \text{CI}_{20}}{16}) + 0.15\text{clip}(\frac{\text{VR}_5 - 0.70}{0.60})$; $w = p_{\text{lam}} w_t + (1-p_{\text{lam}})(\eta_{\text{vol}}\cdot 0.5 + (1-\eta_{\text{vol}})w_t)\beta_f$ | Weights $0.50/0.35/0.15$, $\text{CI}_{\text{hi}}=61$ |
| **KERS 1H Oscillation** | Intraday completed 1H close Z-score $z_{1h}$; trim $0.20\text{clip}(\frac{z_{1h}-1.10}{1.40})$ if $z_{1h} > 1.10$; add $0.18$ if $z_{1h} < -1.10$ | Prunable when $\tau \ge 10\text{ bps}$ (`enable_1h_osc=False`) |
| **Leland Band & Macro Gate** | $\text{eb} = \min(0.25, \max(\text{eb}_0, 2.5\tau\cdot e) + \frac{0.18(\tau - 0.003)_+^{1/3} + 2(\tau - 0.003)_+}{\sigma_{\text{rel}}} e)$; for $\tau \ge 0.020$, binary hold $\ge \min(120, \max(30, 1200\tau))$ days | Base cap $0.020$, Extreme hurdle $\tau \ge 2\%$ |
| **Half-Kelly House Cushion** | $L_{\text{smart}} = \min(L_{\max}, \max(1, \frac{\mu - r_{\text{bor}}}{2\sigma^2}))$; $c_{\text{g}} = \text{clip}(\frac{E_t / \bar{E}_{60\text{d}} - 1.02}{0.20}, 0, 1)$; unlocks $> 1.0\times$ only when non-bear & $T_t > 0.25$ | $L_{\max}=1.80$, cushion span $20\%$, EWMA $0.017$/d |

---

## References

1. Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection. *arXiv:0710.3742*.
2. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. *J. Financial Econometrics*, 2(1), 1–37.
3. Cover, T. M. (1991). Universal Portfolios. *Mathematical Finance*, 1(1), 1–29.
4. Faber, M. T. (2007). A Quantitative Approach to Tactical Asset Allocation. *J. Wealth Management*, 9(4), 69–79.
5. Fernholz, E. R. (2002). *Stochastic Portfolio Theory*. Springer-Verlag.
6. Helmbold, D. P., Schapire, R. E., Singer, Y., & Warmuth, M. K. (1998). On-Line Portfolio Selection Using Multiplicative Updates. *Math. Finance*, 8(4), 325–347.
7. Kelly, J. L., Jr. (1956). A New Interpretation of Information Rate. *Bell Syst. Tech. J.*, 35(4), 917–926.
8. Leland, H. E. (1985). Option Pricing and Replication with Transactions Costs. *J. Finance*, 40(5), 1283–1301.
9. MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2011). *The Kelly Capital Growth Investment Criterion*. World Scientific.
10. Milionis, J., Moallemi, C. C., Roughgarden, T., & Zhang, A. L. (2022). Automated Market Making and Loss-Versus-Rebalancing. *arXiv:2208.06046*.
11. Moreira, A., & Muir, T. (2017). Volatility-Managed Portfolios. *J. Finance*, 72(4), 1611–1644.
12. Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time Series Momentum. *J. Financial Economics*, 104(2), 228–250.
13. Shannon, C. E. (1966). Random Walk and Volatility Harvesting Lecture.
14. Whalley, A. E., & Wilmott, P. (1997). An Asymptotic Analysis of an Optimal Hedging Model with Transaction Costs. *Math. Finance*, 7(3), 307–324.
