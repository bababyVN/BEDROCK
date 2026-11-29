# BEDROCK: Formalized Bayesian Equilibrium, Regime-Adaptive Oscillation Harvesting, and Cost-Aware Kelly Allocation Across Bull, Mirror-Bear, Mountain, and Valley Topologies

**Repository:** [https://github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
**Formal Verification (Safety & Algebraic Invariants):** Lean 4 ([`proofs/BEDROCK.lean`](https://github.com/bababyVN/BEDROCK/blob/main/proofs/BEDROCK.lean), `0 sorry`, exit code `0`)  
**Interactive Wealth & DCA Simulator:** [`bedrock_app.py`](https://github.com/bababyVN/BEDROCK/blob/main/bedrock_app.py)  

---

## Abstract

We present **BEDROCK** (*Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly*), a strictly causal ($\mathcal{F}_{t-1}$) multi-horizon allocation controller engineered to manage crash survival across trend reversals while harvesting stochastic volatility under realistic transaction costs. BEDROCK unifies four decoupled mechanisms: (1) causal Bipower Variation ($\text{BPV}$), Bayesian Online Changepoint Detection ($\text{BOCPD}$), Jump-Adaptive Kalman filtering, and Information-Ratio ($\text{IR}$) Softmax horizon blending; (2) a Laminar Equilibrium regime filter governed by an Asymmetric Laminar-Gated signal law and a globally 2-Lipschitz cubic-Hermite smooth ramp; (3) Shannon variance-pumping coupled with a Leland–Whalley–Wilmott cost-aware no-trade band; and (4) rate-aware Half-Kelly and profit-cushion (`House-Cushion`) margin scaling bounded strictly below discrete tail-jump ruin ($L < 1/\delta_{\max}$).

We establish pen-and-paper algebraic proofs paired with machine-checked Lean 4 theorems verifying **execution/risk-control invariants and non-drift rebalancing mechanics** (distinct from empirical alpha claims, which require statistical out-of-sample testing). We evaluate single-asset USD-cash BEDROCK variants (`BEDROCK`, `BEDROCK MX`) and Gold-reserve overlays (`BEDROCK Aurum`, `BEDROCK MAX`) strictly against eight canonical published SOTA & academic baselines—with **matching idle-cash Gold reserves supplied equally to every SOTA baseline** (`*_Au`) to prevent asymmetric reserve tailwinds—under **realistic per-category fee tiers** (`5 bps` equities/ETFs, `10 bps` crypto, `25 bps` memes/penny stocks, `250 bps/side` = `5%` round-trip CS2 skins) across four topological symmetries ($P$, $1/P$, Mountain $P \to 1/P$, Valley $1/P \to P$). On BTC 5-minute trajectories (2017–2026), `BEDROCK` achieves `41.32x` ($P$, `34.16x` at `10 bps` taker, `21.25x` at `30 bps` taker, `16.30x` under simultaneous $+24\text{h}$ latency and `30 bps` fees), `2.95x` ($1/P$), `148.39x` (Mountain), and `116.65x` (Valley) with zero liquidations; against Gold-augmented SOTA baselines, `BEDROCK MAX` achieves `79.56x`, `4.08x`, `285.64x`, and `160.81x` vs. `TSMOM_MOP12_Au` (`13.88x`, `4.62x`, `41.67x`, `65.32x`). Across all 49 daily assets under realistic `5–250 bps` fees, constant-mix `Shannon_50_50` retains higher geometric means due to wide-band resistance on hyper-volatile outliers and high-fee CS2 skins (`4.68x` vs. `4.12x` on $P$), whereas `BEDROCK` outperforms `Shannon_50_50` on **median asset return** across `P` (`3.72x` vs. `3.02x`), Mountain (`6.71x` vs. `5.84x`), and Valley (`7.05x` vs. `5.84x`) with zero liquidations (`0/196` vs. `29/196` for fixed 1.50x trend). Parameter jitter tests across $\pm 20\%$ simultaneous perturbations confirm a flat performance plateau (`37.03x–42.40x`, median `39.37x`), while 0% cash-APY Monte Carlo stress tests isolate pure strategy alpha from T-bill carry and confirm exact theoretical failure modes in stationary mean-reverting ranges (`0.08x`).

---

## 1. Introduction

Non-stationary financial time series impose an allocation trilemma:

1. **Passive Buy-and-Hold** compounds drift only when $\mu > \frac{1}{2}\sigma^2$, finishing near `1.00x` across symmetric Mountain ($P \to 1/P$) or Valley ($1/P \to P$) cycles after enduring $94\%$ interim drawdowns.
2. **Symmetric Constant-Mix & Grid Market Makers** (`Shannon_50_50`, `GeoGrid_2pct`, `EG_Universal98`) harvest Fernholz–Shannon excess growth $\gamma^*(w) = \frac{1}{2} w(1-w)\sigma^2$ in oscillating regimes and resist turnover drag when bands are wide, yet stay $50\%$ exposed during secular collapses (`Shannon_50_50` falls to `0.60x` with a `73.86%` drawdown on BTC 5m $1/P$, and `0.02x` in Markov crash-jump simulations).
3. **Un-gated Leveraged Trend Systems** (`SMA200_1.5x_Lev`) amplify smooth bull equities (`NVDA`), yet suffer irreversible discrete tail-jump liquidation whenever crash drop $\delta \ge 1/L$ (`SMA200_1.5x_Lev` suffers `29` liquidations across `196` daily benchmarks and collapses geometric means to `0.02x–0.11x`).

We organize BEDROCK around two **single-asset USD-cash controllers** (`BEDROCK` in $[0,1]$ and `BEDROCK MX` up to $1.80\times$ margin) compared directly against USD-cash SOTA baselines, plus two **Gold-reserve overlays** (`BEDROCK Aurum` and `BEDROCK MAX`) benchmarked exclusively against SOTA baselines equipped with the identical `PAXG` Gold reserve mechanism.

---

## 2. Related Work

BEDROCK synthesizes four quantitative finance traditions:
1. **Ergodic Kelly Growth & Risk Bounds:** Kelly (1956), Thorp (1997), and MacLean, Thorp, & Ziemba (2011) establish $g(f) = r + f(\mu - r) - \frac{1}{2}f^2\sigma^2$ and Half-Kelly variance reduction; we pair this with borrow carry $r_{\text{borrow}}$ and discrete single-bar ruin ceiling $L < 1/\delta_{\max}$.
2. **Stochastic Portfolio Theory & Online Universal Learning:** Cover (1991), Helmbold et al. (1998) (`EG`), Shannon (1966), and Fernholz (2002) derive constant-mix variance pumping $\gamma^*(w) = \frac{1}{2}w(1-w)\sigma^2$ and its AMM negative dual, Loss-Versus-Rebalancing (Milionis et al., 2022).
3. **Trend Timing, Volatility Scaling, & Econometric Filtering:** Faber (2007) (`SMA200`), Moskowitz, Ooi, & Pedersen (2012) (`TSMOM`), and Moreira & Muir (2017) (`VolManaged`) guide trend/vol scaling; Bipower Variation ($\text{BPV}$; Barndorff-Nielsen & Shephard, 2004) and Bayesian Online Changepoint Detection ($\text{BOCPD}$; Adams & MacKay, 2007) separate jumps from continuous diffusion causally.
4. **Transaction-Cost No-Trade Bands:** Leland (1985) and Whalley & Wilmott (1997) motivate $\mathcal{O}(\tau^{1/3})$ hysteresis bandwidths against turnover decay.

---

## 3. Core Idea & Topological Duality

To guard against single-path bull bias, we enforce price-inversion duality ($P_t \mapsto 1/P_t$) across four canonical topologies: $P$ (real history), $1/P$ (reciprocal crash mirror), **Mountain ($P \to 1/P$)**, and **Valley ($1/P \to P$)**. Anchoring the stitch factor strictly at bar-0 entry price $c_{\text{stitch}} = P_0^{\text{open}} \cdot P_T^{\text{close}}$ guarantees continuous seam transitions and exact `Buy_Hold = 1.00x` (`1.0000 - fee`) on both Mountain and Valley paths across all 49 assets.

BEDROCK decouples market control along two orthogonal causal axes:
1. **Directional Equilibrium ($T_t \in [-1, +1]$):** Jump-filtered BPV trend fused with IR-Softmax multi-horizon trend and Jump-Adaptive Kalman velocity via daily Schmitt-trigger hysteresis and our Asymmetric Laminar-Gated Law.
2. **Flow Laminarity ($p_{\text{lam}} \in [0, 1]$):** Combines Kaufman Efficiency Ratio ($\text{ER}$), Choppiness Index ($\text{CI}$), and 5-day Variance Ratio ($\text{VR}_5$). High laminarity follows trend smoothly; turbulent non-bear regimes blend toward the Shannon midpoint $w^* = 0.50$ and trigger causal 1H Z-score mean reversion (`KERS`) only when expected diffusive volatility justifies fees.

---

## 4. Mathematical Theory, Hand Proofs, and Scope of Lean 4 Verification

### 4.0 Explicit Scope Distinction: Risk/Algebraic Verification vs. Empirical Alpha
All theorems in [`proofs/BEDROCK.lean`](https://github.com/bababyVN/BEDROCK/blob/main/proofs/BEDROCK.lean) (`namespace BEDROCK`, compiled cleanly with `lean proofs/BEDROCK.lean`, exit code `0`, `0 sorry`) establish **deterministic portfolio safety, smoothness, cost-breakeven conditions, and deterministic rebalancing identities over rational numbers**. They do **not** guarantee out-of-sample forecasting power of the empirical econometric estimators (`BPV`, `BOCPD`, `Kalman`, `IR-Softmax`), which must be judged strictly by the walk-forward, perturbation, and Monte Carlo audits in Section 7.

### 4.1 Convex Invariance & Zero Liquidation Ruin

**Proposition 1 (`cvt_pipeline_unit`, `spot_zero_ruin_pos`, `margin_ruin_threshold`).**  
Let $w_{\text{trend}}, \eta_{\text{vol}}, \beta_{\text{bear}}, p_{\text{lam}}, s_{\text{semi}}, s_{\text{skew}} \in [0, 1]$, and define:
$$w_{\text{chop}} = \big(\eta_{\text{vol}}\cdot \tfrac{1}{2} + (1 - \eta_{\text{vol}})w_{\text{trend}}\big)\beta_{\text{bear}}, \qquad w_t = \big(p_{\text{lam}}w_{\text{trend}} + (1 - p_{\text{lam}})w_{\text{chop}}\big) s_{\text{semi}} s_{\text{skew}}.$$
Then $w_t \in [0, 1]$, and for $W_t > 0$, $r_f \ge 0$, $\tau \in [0, 1)$, $\Delta w \in [0, 1]$, and $R_t = P_{t+1}/P_t > 0$:
$$W_{t+1} = W_t (1 - \tau \Delta w)\big((1 - w_t)(1 + r_f) + w_t R_t\big) > 0.$$
Conversely, any linear margin $L > 1$ has a strictly positive wipeout threshold $R_{\text{ruin}} = (L - 1)/L > 0$ satisfying $(1 - L) + L R_{\text{ruin}} = 0$.

*Proof.* Closure of $[0, 1]$ under convex combinations and products forces $w_t \in [0, 1]$. Since $\tau \Delta w \le \tau < 1$, $1 - \tau \Delta w > 0$; if $w_t = 0$, the bracket equals $1 + r_f \ge 1 > 0$, and if $w_t > 0$, $w_t R_t > 0$ plus non-negative cash return yields strict positivity. For $L > 1$, $(1 - L) + L \frac{L - 1}{L} = 0$. $\square$

### 4.2 Drawdown Asymmetry & Topological Duality

**Proposition 2 (`drawdown_recovery_strict_excess`, `mountain_equals_valley_ideal`, `valley_crash_preservation_multiplies_recovery`).**  
For $d \in (0, 1)$, required recovery gain exceeds $d$ by $\frac{d}{1 - d} - d = \frac{d^2}{1 - d} > 0$. Over a Valley cycle $W_{\text{val}} = W_0 G_{\text{bear}} G_{\text{bull}}$, improving crash survival $G_{\text{bear}}^{\text{BOT}} > G_{\text{bear}}^{\text{Hold}}$ multiplies every subsequent bull recovery unit strictly: $W_0 G_{\text{bear}}^{\text{BOT}} G_{\text{bull}} > W_0 G_{\text{bear}}^{\text{Hold}} G_{\text{bull}}$.

### 4.3 Smooth Allocation & Asymmetric Laminar Law

**Proposition 3 (`hermiteRamp_monotone_and_lipschitz2`, `hermiteRamp_bounded`).**  
For $p, u \in [0, 1]$, define $H_p(u) = (1 - p)(3u^2 - 2u^3) + p(2u - u^2)$. Then $H_p(0) = 0$, $H_p(1) = 1$, and for all $0 \le u_1 \le u_2 \le 1$:
$$0 \le H_p(u_2) - H_p(u_1) \le 2(u_2 - u_1).$$

*Proof.* Factoring $H_p(u_2) - H_p(u_1) = (u_2 - u_1)[(1-p)C(u_1, u_2) + p((1-u_1)+(1-u_2))]$ where $C(u_1,u_2) = 2u_1(1-u_1) + 2u_2(1-u_2) + u_1(1-u_2) + u_2(1-u_1) \ge 0$, note that $2(2 - C(u_1, u_2)) = 3(u_1 + u_2 - 1)^2 + 1 + (u_2 - u_1)^2 \ge 1 > 0$. Both $C(u_1,u_2)$ and $(1-u_1)+(1-u_2)$ lie in $[0, 2]$, so their convex combination lies in $[0, 2]$, removing the unbounded $0^+$ slope of fractional power ramps $u^{0.6}$. $\square$

**Proposition 4 (`asymLaminar_fast_exit`, `asymLaminar_choppy_shield`).**  
Defining $T_{\text{asym}} = \min(T_{\text{slow}}, T_{\text{fast}}) + p_{\text{lam}}\max(0, T_{\text{fast}} - T_{\text{slow}})$ guarantees: (i) crash exit with zero lag ($T_{\text{fast}} \le T_{\text{slow}} \implies T_{\text{asym}} = T_{\text{fast}}$), and (ii) dead-cat bounce gating when turbulent ($p_{\text{lam}} = 0 \implies T_{\text{asym}} \le T_{\text{slow}}$).

### 4.4 Short Volatility Drain, Rate-Aware Half-Kelly, & Discrete Jump Survival

**Proposition 5 (`kelly_optimality`, `half_and_double_kelly`, `short_kills_shannon`, `smartHalfKelly_disables_on_weak_or_mirror`, `discrete_jump_survival_iff`).**  
For $\gamma^*(w) = \frac{1}{2}w(1-w)\sigma^2$: any short weight $w = -s < 0$ ($s > 0$) turns rebalancing excess negative ($\gamma^*(-s) = -\frac{1}{2}s(1+s)\sigma^2 < 0$) alongside upside liquidation at $R = 1 + 1/s$. On the long side, leverage $L \ge 1$ survives discrete bar drop $\delta \in (0, 1)$ iff $(1-L) + L(1-\delta) = 1 - L\delta > 0 \iff L < 1/\delta$. Under rate-aware Half-Kelly $L_{\text{smart}} = \max(1, \min(L_{\max}, \frac{\mu - r_{\text{borrow}}}{2\sigma^2}))$, any weak or mirror regime ($\mu - r_{\text{borrow}} \le 2\sigma^2$) disables margin identically to $1.00\times$ Spot. Setting $L_{\max} = 1.80$ protects solvency for all discrete bar crashes $\delta < 1/1.80 \approx 55.56\%$.

### 4.5 Non-Drift Rebalancing Theorem & Exact Failure Boundaries

**Theorem 6 (`zero_drift_roundtrip_beats_hold`, `regime_spread_beats_flat_cycle`, `leland_breakeven_iff`, `zero_vol_dead_market_zero_excess`, `pathwise_energy_conservation`).**  
On any round-trip cycle $(1+u)(1-d)=1$ ($u > 0$, `Buy_Hold = 1.00x`):
1. Fixed rebalancing fraction $w \in (0, 1)$ achieves $(1+wu)(1-\frac{wu}{1+u}) = 1 + \frac{w(1-w)u^2}{1+u} > 1$ without net drift.
2. Causal regime spread $0 \le w_{\text{dn}} < w_{\text{up}} \le 1$ achieves $(1 + w_{\text{up}}u)(1 - w_{\text{dn}}d) > 1$.
3. Under fee drag $c_{\text{drag}}$, net pumping is positive iff $\sigma^2 > 8 c_{\text{drag}}$.
4. **Exact Failure Boundaries:** (i) When $u = 0$, excess return vanishes ($G_{\text{reb}} = 1$); (ii) when $\sigma^2 \le 8 c_{\text{drag}}$, rebalancing bleeds fees faster than volatility harvests; (iii) by $(x_1+x_2)^2 - (x_1^2+x_2^2) = 2x_1x_2$, strongly negative lag covariance ($x_1 x_2 < 0$, stationary Ornstein–Uhlenbeck chop) creates momentum whipsaw drag that destroys capital (`0.08x` over 20y at `0%` cash APY); and (iv) on smooth vertical bull assets (`NVDA`, `SPY`), risk-scaling cash cushions underperform $100\%$ beta (`Buy_Hold`).

---

## 5. Methodology & Execution Protocol

All daily indicators shifted by `.shift(1)` enforce $\mathcal{F}_{t-1}$ causality (`prepare_cvt_features` in [`cvt_hk_engine.py`](https://github.com/bababyVN/BEDROCK/blob/main/cvt_hk_engine.py)), yielding `0.0e+00` maximum warm-start continuity divergence (`verify_warm_start_continuity.py`).

**Execution Rules & Caveats:**
- **Daily `1D` Benchmarks:** Both BEDROCK and all SOTA baselines execute strictly once per bar at daily **`open`**, while monitoring liquidation across all four OHLC extremes `[open, low, high, close]`. This eliminates phantom intra-bar `low -> high` wick fills.
- **Intraday `5m` Benchmarks:** Use 4-point candle order (`[O,L,H,C]` on green bars, `[O,H,L,C]` on red bars). At `2 bps` maker fees (`4,801–5,875` trades), limit-order adverse selection is not explicitly simulated; Table 7.4 therefore audits taker fees (`10–100 bps`) and multi-bar execution delays (`+1h`, `+1D`, `+3D`).
- **Extreme-Friction Macro Gate:** For $\tau \ge 2.0\%$/side, BEDROCK replaces continuous rebalancing with a discrete binary Macro Gate enforcing minimum hold $\min(120, \max(30, 1200\tau))$ days.

---

## 6. Experimental Setup, Realistic Per-Asset Fees, & Matched Gold SOTA Baselines

We evaluate exclusively published literature baselines ([`sota_baselines.py`](https://github.com/bababyVN/BEDROCK/blob/main/sota_baselines.py)): `Buy_Hold`, `GeoGrid_2pct`, `SMA200_Faber` (2007), `TSMOM_MOP12` (2012), `VolManaged_MM17` (2017), `Shannon_50_50` (1966/2002), `EG_Universal98` (1998), and `SMA200_1.5x_Lev`.

**Realistic Per-Category Transaction Fees (Replacing Uniform 2 bps):**
- **Equities (`6`), Index ETFs (`3`), Bonds (`1`), Commodities (`3`):** `5 bps` (`0.0005`) per side.
- **Crypto Majors (`9`):** `10 bps` (`0.0010`) on `1D` daily suite (`BTC 5m` reports `2 bps` maker baseline plus `10/30/100 bps` stress tiers).
- **Memes (`6`), NFT/Web3 (`7`), Penny/High-Beta (`9`):** `25 bps` (`0.0025`).
- **CS2 Digital Skins (`5`):** `250 bps` (`2.5%` per side = `5%` round-trip marketplace fee, triggering BEDROCK's Macro Gate).

**Level Playing Field for Gold Reserve (`*_Au`):** Every single-asset comparison pits USD-cash `BEDROCK` / `BEDROCK_MX` strictly against USD-cash baselines. Separate Gold-overlay rows (`SMA200_Faber_Au`, `TSMOM_MOP12_Au`, `VolManaged_MM17_Au`, `Shannon_50_50_Au`) equip the baselines with the identical causal `PAXG` reserve mechanism (`(1 - w_p) * w_gold`) to benchmark `BEDROCK_Aurum` and `BEDROCK_MAX` fairly.

---

## 7. Empirical Results & Stress Audits

### 7.1 BTC-USDT 5-Minute Across All 4 Topologies (Single-Asset & Fair Gold Reserve)

Source: [`paper/results/btc_4topologies_sota_vs_bedrock.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/btc_4topologies_sota_vs_bedrock.csv) (`2 bps` maker; see Sec. 7.4 for `10–100 bps` taker stress)

| Group & Strategy | $P$ Real (2017–26) | $1/P$ Mirror | Mtn ($P\!\to\!1/P$) | Val ($1/P\!\to\!P$) | Worst DD% | Liq |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Asset (USD Cash Reserve)** | | | | | | |
| `Buy_Hold` | 13.93x | 0.07x | 1.00x | 1.00x | 98.41% | 0 |
| `GeoGrid_2pct` | 6.33x | 0.19x | 0.90x | 3.56x | 95.47% | 0 |
| `SMA200_Faber` | 17.30x | 1.67x | 17.03x | 17.28x | 76.23% | 0 |
| `TSMOM_MOP12` | 11.24x | **3.41x** | 33.73x | 48.28x | **35.69%** | 0 |
| `VolManaged_MM17` | 15.32x | 1.63x | 26.51x | 12.21x | 58.62% | 0 |
| `Shannon_50_50` | 8.51x | 0.60x | 5.07x | 5.07x | 73.86% | 0 |
| `EG_Universal98` | 8.22x | 0.60x | 4.69x | 4.69x | 74.40% | 0 |
| `SMA200_1.5x_Lev` | 18.54x | 0.90x | 7.93x | 7.20x | 91.47% | 0 |
| **`BEDROCK` (0x Spot)** | **41.32x** | 2.95x | **148.39x** | **116.65x** | 57.07% | 0 |
| **`BEDROCK_MX` (1.8x Cushion)** | **52.20x** | 2.95x | **187.49x** | **116.47x** | 57.07% | 0 |
| **Gold-Reserve Overlays (`PAXG` Idle Headroom)** | | | | | | |
| `SMA200_Faber_Au` | 19.59x | 2.01x | 19.29x | 20.79x | 76.23% | 0 |
| `TSMOM_MOP12_Au` | 13.88x | **4.62x** | 41.67x | 65.32x | **35.69%** | 0 |
| `VolManaged_MM17_Au` | 13.83x | 2.72x | 23.94x | 20.39x | 59.69% | 0 |
| `Shannon_50_50_Au` | 10.22x | 0.76x | 5.11x | 5.28x | 77.75% | 0 |
| **`BEDROCK_Aurum`** | **63.03x** | 4.08x | **226.28x** | **161.07x** | 52.95% | 0 |
| **`BEDROCK_MAX`** | **79.56x** | 4.08x | **285.64x** | **160.81x** | 52.95% | 0 |

Giving Gold overlays to SOTA baselines visibly improves `TSMOM_MOP12_Au` (`4.62x` on `1/P`, `65.32x` on Valley) and `SMA200_Faber_Au` (`19.59x` on `P`). Even so, `BEDROCK_Aurum` (`63.03x` / `226.28x` / `161.07x`) and `BEDROCK_MAX` (`79.56x` / `285.64x` / `160.81x`) exceed every Gold-equipped baseline by `2.5x–5.4x` on $P$, Mountain, and Valley.

### 7.2 Aggregate Across 49 Assets Under Realistic Fees (`5–250 bps`, `196` Series)

Source: [`paper/results/assets_all49_sota_summary.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/assets_all49_sota_summary.csv) (also showing `44` liquid assets excluding the `5` CS2 skins at `250 bps`)

| Topology | Strategy | GeoMean (49) | Median (49) | GeoMean (44 Liq) | Median (44 Liq) | AvgMaxDD% | BeatHold | Liq |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P_Real`** | `Buy_Hold` | 1.53x | 1.85x | 1.77x | 2.41x | 83.1% | — | 0 |
| | `SMA200_Faber` | 1.38x | 1.93x | — | — | 73.7% | 22/49 | 0 |
| | `TSMOM_MOP12` | 2.00x | 2.42x | 2.76x | 2.78x | **36.1%** | 24/49 | 0 |
| | `VolManaged_MM17` | 2.10x | 2.89x | — | — | 65.1% | 21/49 | 0 |
| | `Shannon_50_50` | **4.68x** | 3.02x | **5.62x** | 3.37x | 60.5% | **34/49** | 0 |
| | `EG_Universal98` | 4.62x | 3.03x | — | — | 60.6% | **34/49** | 0 |
| | `SMA200_1.5x_Lev` | 0.06x | 0.45x | — | — | 83.4% | 13/49 | **7** |
| | **`BEDROCK`** | 4.12x | **3.72x** | 4.70x | **4.01x** | 58.2% | 33/49 | **0** |
| | **`BEDROCK_MX`** | 4.16x | 3.66x | 4.77x | 3.95x | 58.6% | 33/49 | **0** |
| | `Shannon_50_50_Au` | **5.56x** | 3.65x | **6.80x** | 4.12x | 61.6% | **37/49** | 0 |
| | **`BEDROCK_Aurum`** | 4.53x | **4.54x** | 5.68x | **5.05x** | 58.6% | 33/49 | **0** |
| | **`BEDROCK_MAX`** | 4.58x | 4.46x | — | — | 58.9% | 33/49 | **0** |
| **`1/P_Inv`** | `Buy_Hold` | 0.65x | 0.54x | 0.56x | 0.42x | 90.3% | — | 0 |
| | `TSMOM_MOP12` | 1.81x | 1.85x | 2.49x | **2.10x** | **38.7%** | 39/49 | 0 |
| | `VolManaged_MM17` | 2.86x | 1.52x | — | — | 62.4% | 37/49 | 0 |
| | `Shannon_50_50` | **3.06x** | 1.83x | **3.17x** | 1.69x | 68.1% | 42/49 | 0 |
| | `BEDROCK` | 2.08x | 1.81x | 2.21x | 1.98x | 59.1% | 35/49 | **0** |
| | `Shannon_50_50_Au` | **3.73x** | **2.22x** | **3.95x** | **2.20x** | 65.9% | **43/49** | 0 |
| | `BEDROCK_Aurum` | 2.09x | 1.95x | 2.39x | 2.13x | 60.0% | 37/49 | **0** |
| **`Mtn (P->1/P)`** | `Buy_Hold` | **1.00x** | **1.00x** | **1.00x** | **1.00x** | 94.2% | — | 0 |
| | `SMA200_Faber` | 2.24x | 2.77x | — | — | 80.3% | 35/49 | 0 |
| | `TSMOM_MOP12` | 3.77x | 5.25x | 6.72x | **7.66x** | **43.5%** | 44/49 | 0 |
| | `VolManaged_MM17` | 5.50x | 4.59x | — | — | 70.8% | 43/49 | 0 |
| | `Shannon_50_50` | **14.34x** | 5.84x | **17.82x** | **8.07x** | 75.6% | **49/49** | 0 |
| | **`BEDROCK`** | 9.21x | **6.71x** | 10.46x | 7.49x | 68.4% | 40/49 | **0** |
| | `Shannon_50_50_Au` | **14.42x** | 6.07x | **18.07x** | 8.32x | 78.7% | **49/49** | 0 |
| | **`BEDROCK_Aurum`** | 10.09x | **8.83x** | 12.67x | **9.30x** | 68.1% | 41/49 | **0** |
| **`Val (1/P->P)`** | `Buy_Hold` | **1.00x** | **1.00x** | **1.00x** | **1.00x** | 93.8% | — | 0 |
| | `SMA200_Faber` | 2.21x | 4.14x | — | — | 79.3% | 35/49 | 0 |
| | `TSMOM_MOP12` | 4.28x | 6.89x | 8.20x | 9.61x | **43.0%** | 45/49 | 0 |
| | `Shannon_50_50` | **14.33x** | 5.84x | **17.82x** | 8.07x | 74.2% | **49/49** | 0 |
| | **`BEDROCK`** | 8.83x | **7.05x** | 10.76x | **9.11x** | 67.0% | 40/49 | **0** |
| | `Shannon_50_50_Au` | **14.85x** | 6.52x | **18.69x** | 8.76x | 72.6% | **49/49** | 0 |
| | **`BEDROCK_Aurum`** | 8.94x | **7.14x** | 11.61x | **9.89x** | 66.4% | 41/49 | **0** |

*Crucial Insight Unlocked by Realistic Per-Asset Fees:* Enforcing `250 bps` per side on CS2 skins and `10–25 bps` on crypto/memes drops trend-following `TSMOM` and `SMA200` severely and pulls `BEDROCK`'s 49-asset GeoMean below `Shannon_50_50` (`4.12x` vs. `4.68x` on $P$; `9.21x` vs. `14.34x` on Mountain). However, `BEDROCK` consistently achieves the **highest Median return across `P`, Mountain, and Valley** while reducing average drawdowns below `Shannon_50_50` across every topology.

### 7.3 Representative Cross-Asset Case Studies (Including High-Fee CS2 Benchmark)

Source: [`paper/results/assets_49_sota_vs_bedrock.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/assets_49_sota_vs_bedrock.csv)

| Asset (Fee) | Topo | Hold | Faber200 | TSMOM | VolMgd | Shannon | BEDROCK | MAX | TSMOM_Au | Shan_Au |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PAXG`** (`5bps`) | `P / 1/P / Mtn / Val` | 1.85/0.54/1.00/1.00 | 1.71/1.06/1.95/1.90 | 1.89/1.06/1.93/1.86 | 1.65/0.94/1.47/1.37 | 1.59/0.86/1.37/1.37 | **2.02/1.04/2.12/2.09** | **2.05/1.48/2.15/3.02** | 1.83/1.52/1.87/2.67 | 1.85/1.12/1.40/1.58 |
| **`SLV`** (`5bps`) | `P / 1/P / Mtn / Val` | **2.51**/0.40/1.00/1.00 | 1.99/0.89/1.78/1.72 | 1.79/0.72/1.28/1.29 | 1.65/1.14/**2.18/2.25** | 2.24/0.89/2.02/2.02 | 1.74/0.74/1.38/1.33 | 2.18/1.07/1.73/2.17 | 1.84/0.94/1.31/1.68 | **2.55/1.18**/1.85/2.18 |
| **`DOGE`** (`25bps`) | `P / 1/P / Mtn / Val` | 12.61/0.08/1.00/1.00 | 16.89/1.26/22.46/26.71 | 10.22/1.85/18.95/16.02 | 4.85/3.00/8.56/9.87 | 16.89/1.33/22.50/22.50 | **56.72/3.81/204.58/206.52** | **62.65/3.19/225.87**/173.00 | 11.68/2.09/21.67/18.08 | 18.67/1.61/20.87/22.86 |
| **`PEPE`** (`25bps`) | `P / 1/P / Mtn / Val` | 1.71/0.58/1.00/1.00 | 0.58/0.41/0.41/0.18 | 3.05/1.24/4.75/2.57 | **5.86/3.57/18.93/22.00** | 2.96/1.72/5.12/5.13 | 4.19/2.15/6.57/9.85 | 5.52/2.22/8.64/10.18 | 4.21/1.59/6.56/3.28 | 3.57/2.19/5.59/5.87 |
| **`ETH`** (`10bps`) | `P / 1/P / Mtn / Val` | 5.47/0.18/1.00/1.00 | 16.44/1.72/42.20/42.26 | 6.43/3.30/20.78/26.27 | 3.89/1.17/7.16/5.87 | 6.80/1.24/8.44/8.44 | **24.07/6.63/168.70/168.98** | **31.98/7.59/224.06/189.82** | 8.02/4.19/25.92/33.34 | 7.93/1.51/7.95/8.31 |
| **`SOL`** (`10bps`) | `P / 1/P / Mtn / Val` | 24.72/0.04/1.00/1.00 | 108.08/1.58/129.01/68.85 | 6.02/2.59/16.61/18.12 | 11.20/0.93/14.22/14.06 | 15.09/0.61/9.16/9.16 | **117.81**/2.44/**353.72/306.04** | **154.15**/2.91/**462.55/374.60** | 7.64/**3.38**/21.10/23.68 | 18.17/0.77/9.64/10.20 |
| **`NVDA`** (`5bps`) | `P / 1/P / Mtn / Val` | **65.22**/0.02/1.00/1.00 | 60.59/**1.17/98.86/98.75** | 16.78/0.97/16.63/20.96 | 30.41/0.62/21.34/19.30 | 13.55/0.21/2.85/2.85 | 14.60/0.53/8.86/8.37 | 20.75/0.73/12.57/14.39 | 20.34/**1.25**/20.16/27.00 | 16.62/0.26/2.80/2.94 |
| **`TSLA`** (`5bps`) | `P / 1/P / Mtn / Val` | **30.68**/0.03/1.00/1.00 | 4.42/0.16/0.67/0.67 | 6.88/**1.16/7.61/9.62** | 6.17/0.56/3.50/3.63 | 11.23/0.36/4.10/4.10 | 9.60/0.59/5.71/5.42 | 13.85/0.69/8.22/6.35 | 8.57/**1.56/9.48/12.92** | 13.54/0.45/4.08/4.10 |
| **`RIOT`** (`25bps`) | `P / 1/P / Mtn / Val` | 7.00/0.14/1.00/1.00 | 4.76/0.52/5.45/4.69 | 6.63/3.27/19.48/27.01 | 4.87/3.29/9.14/13.02 | 15.79/2.28/36.18/35.99 | **18.22/5.98/99.59/100.98** | **21.09/5.43/115.23/91.68** | 7.29/3.63/21.43/29.95 | 18.19/2.80/32.38/34.81 |
| **`SPY`** (`5bps`) | `P / 1/P / Mtn / Val` | **3.85**/0.26/1.00/1.00 | 2.72/0.83/2.28/2.28 | 2.42/0.96/2.27/2.48 | 2.89/**1.27/3.48/3.51** | 2.48/0.65/1.61/1.61 | 2.41/0.84/2.07/2.05 | 2.43/1.14/2.09/2.76 | 2.47/**1.32**/2.32/**3.43** | 3.05/0.81/1.62/1.66 |
| **`CS2_AK_Red`** (`250bps`) | `P / 1/P / Mtn / Val` | 0.85/1.12/0.98/0.98 | 0.02/0.02/0.00/0.00 | 0.02/0.01/0.00/0.00 | 0.04/0.30/0.01/0.02 | **1.60/1.83/2.96/2.95** | 0.47/0.26/0.17/0.12 | 0.20/0.14/0.07/0.06 | 0.00/0.00/0.00/0.00 | **1.64/1.82/2.54/2.51** |

*Notice the honest trade-offs revealed:* Every `Mountain Buy_Hold` now anchors at exact `1.00x`. On illiquid `250 bps/side` (`5%` round-trip) `CS2_AK_Redline`, BEDROCK's Macro Gate protects equity relative to trend baselines (`0.47x` vs. `0.02x` Faber/TSMOM) yet still trails `Shannon_50_50` (`1.60x` / `2.96x`), whose $2\%$ constant-mix band exploits gentle mean reversion cleanly.

### 7.4 BTC 5m Execution Latency & Fee Stress Test

Source: [`paper/results/latency_slippage_stress_btc5m.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/latency_slippage_stress_btc5m.csv)

| Scenario | Delay Bars | Fee ($\tau$) | `BEDROCK` (MaxDD%, Trades) | `BEDROCK_MX` (MaxDD%, Trades) |
| :--- | :---: | :---: | :---: | :---: |
| `Base_2bps_0lag` | 0 | 2 bps | **41.32x** (41.4%, 4,801) | **52.20x** (42.0%, 5,875) |
| `Taker_10bps` | 0 | 10 bps | **34.16x** (42.5%, 4,743) | **41.90x** (43.2%, 5,842) |
| `Heavy_30bps` | 0 | 30 bps | **21.25x** (45.1%, 4,016) | **24.29x** (46.2%, 5,123) |
| `Brutal_100bps` | 0 | 100 bps | **6.53x** (53.8%, 1,133) | **6.77x** (55.5%, 1,451) |
| `Delay_+1h (12b)` | 12 | 2 bps | **36.79x** (42.7%, 4,840) | **44.75x** (44.6%, 5,916) |
| `Delay_+1D (288b)` | 288 | 2 bps | **31.67x** (47.8%, 4,840) | **42.13x** (47.8%, 5,867) |
| `Delay_+3D (864b)` | 864 | 2 bps | **20.21x** (49.6%, 4,951) | **26.18x** (53.1%, 6,006) |
| `Worst_+1D+30bps` | 288 | 30 bps | **16.30x** (51.1%, 4,038) | **19.60x** (51.1%, 5,085) |

### 7.5 Chronological Walk-Forward (`2017–2021` vs. OOS `2022–2026`) & ±20% Parameter Plateau

Source: [`paper/results/walkforward_split_audit.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/walkforward_split_audit.csv) & [`paper/results/parameter_sensitivity_btc5m.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/parameter_sensitivity_btc5m.csv)

| Walk-Forward Window (Fee) | Hold (DD%) | Faber200 | TSMOM | VolMgd | Shannon | **BEDROCK (DD%)** | **BEDROCK_MX (DD%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC_5m_Early_17_21 (2bps)` | 10.84x (84.0%) | 5.09x | 4.93x | 7.05x | 5.72x | **21.06x** (41.4%) | **24.19x** (42.0%) |
| `BTC_5m_OOS_22_26 (2bps)` | 1.28x (67.6%) | **2.42x** | 2.34x | 2.08x | 1.49x | 1.96x (**29.1%**) | 2.16x (**29.1%**) |
| `BTC_5m_OOS_22_26 (10bps)` | 1.28x (67.6%) | **2.33x** | 2.22x | 2.01x | 1.49x | 1.77x (**30.1%**) | 1.93x (**30.1%**) |
| `ETH_1D_Early_17_21 (10bps)` | 12.20x (94.0%) | 8.58x | 5.16x | 5.29x | 6.88x | **15.96x** (42.8%) | 15.72x (43.2%) |
| `ETH_1D_OOS_22_26 (10bps)` | 0.45x (74.0%) | 1.40x | 1.28x | 0.74x | 0.99x | **1.51x** (37.8%) | 1.50x (37.8%) |
| `ADA_1D_Early_17_21 (10bps)` | 5.11x (93.7%) | **23.26x** | 3.01x | 2.58x | 4.27x | 18.91x (41.6%) | 18.91x (41.6%) |
| `ADA_1D_OOS_22_26 (10bps)` | 0.11x (91.1%) | 0.27x | **1.57x** | 1.40x | 0.56x | 1.03x (62.8%) | 1.03x (62.8%) |
| `DOGE_1D_Early_17_21 (25bps)` | **37.83x** (77.2%) | 28.40x | 5.12x | 4.31x | 16.67x | 20.10x (48.2%) | 20.10x (48.2%) |
| `DOGE_1D_OOS_22_26 (25bps)` | 0.33x (88.3%) | 0.32x | 2.01x | 1.08x | 1.01x | **2.82x** (43.1%) | **2.82x** (43.1%) |

**±20% Parameter Plateau Audit (`BTC 5m`, 10 internal thresholds):**
- Canonical baseline: **`41.32x`** @ `2 bps` (DD `41.4%`), **`34.17x`** @ `10 bps` (DD `42.5%`).
- Across `20` single-parameter $\pm 20\%$ sweeps (`1D-OAT`): range `37.59x–42.38x`, median **`41.03x`**.
- Across `20` simultaneous random `Uniform[0.80, 1.20]` joint perturbations of all 10 thresholds: **`37.03x–42.40x` (median `39.37x`, P10 `38.06x`)** @ `2 bps`, and **`30.75x–35.62x` (median `32.54x`, P10 `31.05x`)** @ `10 bps`—verifying a broad structural plateau rather than brittle constant-tuning.

### 7.6 20-Year Unseen Future Monte Carlo: 4% Cash APY vs. Stripped 0% Cash APY

Source: [`paper/results/future_20yr_montecarlo_summary.csv`](https://github.com/bababyVN/BEDROCK/blob/main/paper/results/future_20yr_montecarlo_summary.csv) (`N = 50` 7,300-day worlds per regime, single-asset USD cash only, including `Cash_Only`, `TSMOM_MOP12`, `Shannon_50_50`)

| World (20y, `N=50`) | Model | GeoMean (`4%` APY) | AvgDD (`4%`) | >Cash (`4%`) | **GeoMean (`0%` APY)** | **Median (`0%`)** | **>Cash (`0%`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1. ZeroDrift_RW`** | `Cash_Only` | 2.23x | **0.0%** | — | 1.00x | 1.00x | — |
| | `Buy_Hold` | 1.11x | 92.7% | 17/50 | 1.11x | 1.05x | 25/50 |
| | `TSMOM_MOP12` | 2.82x | 50.0% | **29/50** | 1.64x | 1.58x | 35/50 |
| | `Shannon_50_50` | **4.03x** | 67.3% | **29/50** | **2.71x** | **2.45x** | **37/50** |
| | `BEDROCK` | 2.46x | 65.3% | 26/50 | 1.50x | 1.44x | 31/50 |
| **`2. Flat_OU_Chop`** | `Cash_Only` | 2.23x | **0.0%** | — | 1.00x | 1.00x | — |
| | `Buy_Hold` | 0.99x | 59.8% | 0/50 | 0.99x | 0.99x | 24/50 |
| | `TSMOM_MOP12` | 0.21x | 81.7% | 0/50 | 0.12x | 0.13x | 0/50 |
| | `Shannon_50_50` | **3.05x** | 31.3% | **35/50** | **2.04x** | **1.87x** | **50/50** |
| | `BEDROCK` | 0.14x | 86.7% | 0/50 | 0.08x | 0.09x | 0/50 |
| **`3. Markov_BullBear+Jumps`** | `Cash_Only` | **2.23x** | **0.0%** | — | **1.00x** | **1.00x** | — |
| | `Buy_Hold` | 0.00x | 99.8% | 1/50 | 0.00x | 0.00x | 1/50 |
| | `TSMOM_MOP12` | 0.61x | 70.5% | 2/50 | 0.33x | 0.38x | 5/50 |
| | `Shannon_50_50` | 0.04x | 96.3% | 1/50 | 0.02x | 0.03x | 1/50 |
| | `BEDROCK` | 0.21x | 89.4% | 2/50 | 0.12x | 0.13x | 3/50 |
| **`4. Lost_Decade_Bear (-91%)`** | `Cash_Only` | **2.23x** | **0.0%** | — | **1.00x** | **1.00x** | — |
| | `Buy_Hold` | 0.06x | 95.9% | 2/50 | 0.06x | 0.06x | 3/50 |
| | `TSMOM_MOP12` | 1.03x | 60.4% | 8/50 | 0.59x | 0.53x | 13/50 |
| | `Shannon_50_50` | 0.71x | 72.9% | 5/50 | 0.47x | 0.44x | 12/50 |
| | `BEDROCK` | 0.80x | 68.7% | 8/50 | 0.47x | 0.42x | 12/50 |
| **`5. Shuffled_Bootstrap`** *(Empirical Crypto Blocks)* | `Cash_Only` | 2.23x | 0.0% | — | 1.00x | 1.00x | — |
| | `Buy_Hold` | 23.98x | 96.0% | 22/50 | 23.98x | 1.05x | 37/50 |
| | `TSMOM_MOP12` | 18.11x | 44.6% | 49/50 | 9.73x | 7.99x | 50/50 |
| | `Shannon_50_50` | 87.13x | 75.4% | 49/50 | 58.38x | 40.27x | 50/50 |
| | **`BEDROCK`** | **165.22x** | 70.1% | **49/50** | **99.13x** | **85.37x** | **50/50** |
| **`6. Moderate_Future (+8%/y)`** | `Cash_Only` | 2.23x | 0.0% | — | 1.00x | 1.00x | — |
| | `Buy_Hold` | 6.07x | 77.6% | 38/50 | **6.07x** | **5.58x** | 43/50 |
| | `TSMOM_MOP12` | 5.38x | 46.0% | 42/50 | 3.43x | 3.43x | 44/50 |
| | `Shannon_50_50` | **6.17x** | 48.1% | 42/50 | 4.13x | 4.14x | **47/50** |
| | `BEDROCK` | 4.73x | 52.6% | 39/50 | 2.98x | 2.74x | 43/50 |

**What Stripping out `4%` Cash APY Proves:**
1. On driftless `ZeroDrift_RW`, BEDROCK still generates **`+50%` pure excess return (`1.50x`, median `1.44x`, `62%` profitable) at `0%` Cash APY**—ruling out pure T-bill mirage—yet trails `TSMOM_MOP12` (`1.64x`) and `Shannon_50_50` (`2.71x`) in pure IID geometric Brownian diffusion.
2. In `Lost_Decade_Bear`, roughly half of BEDROCK's `0.80x` headline preservation came from `4%` T-bill carry (`0.47x` at `0%` carry), and risk-free `Cash_Only` dominates all risky trend/rebalance strategies in prolonged secular bear markets and `Markov_BullBear+Jumps`.
3. In stationary `Flat_OU_Chop`, `Shannon_50_50` prints `2.04x` (`100%` win rate at `0%` APY), whereas both `TSMOM` (`0.12x`) and `BEDROCK` (`0.08x`) bleed out via trend-whipsaw drag.
4. Only when real crypto multi-day momentum clustering & regime waves exist (`Shuffled_Bootstrap` at `0%` APY) does BEDROCK (`99.13x`) decouple cleanly ahead of `Shannon_50_50` (`58.38x`), `Buy_Hold` (`23.98x`), and `TSMOM` (`9.73x`).

---

## 8. Limitations & Conclusion

1. **Stationary Range Whipsaw:** Trend-gated entry loses to passive constant-mix (`Shannon_50_50`) under rapid stationary mean reversion (`Flat_OU_Chop`, high-fee CS2 skins). Adding a statistical stationarity detector to suppress trend filters during pure cointegrated/OU anchors remains open work.
2. **Smooth Equity Beta Drag:** Continuous risk-scaling underperforms passive buy-and-hold on low-crash secular compounders (`NVDA`, `SPY`).
3. **Intraday Limit-Fill Adverse Selection:** `5m` backtests verify taker/latency resilience (`10–30 bps` + `+1D` delay), though institutional capacity requires non-linear Almgren–Chriss market impact modeling.

**Conclusion:** Removing T-bill carry illusions, enforcing realistic `5–250 bps` per-category friction, giving Gold overlays equally to SOTA baselines, checking `2022–2026` out-of-sample splits, and perturbing parameters by $\pm 20\%$ narrows BEDROCK's verified strength honestly: it is a **wide-plateau, risk-controlled multi-regime trend-and-volatility allocator** that slashes drawdowns (`0/196` liquidations), leads multi-asset median returns, survives extreme execution delays (`16.30x` at `+1D` + `30 bps`), and thrives wherever real asset paths exhibit regime momentum clustering alongside large cycle reversals.

---

## References

1. Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection. *arXiv:0710.3742*.
2. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. *J. Financial Econometrics*, 2(1), 1–37.
3. Cover, T. M. (1991). Universal Portfolios. *Mathematical Finance*, 1(1), 1–29.
4. Faber, M. T. (2007). A Quantitative Approach to Tactical Asset Allocation. *J. Wealth Management*, 9(4), 69–79.
5. Fernholz, E. R. (2002). *Stochastic Portfolio Theory*. Springer-Verlag.
6. Helmbold, D. P., Schapire, R. E., Singer, Y., & Warmuth, M. K. (1998). On-Line Portfolio Selection Using Multiplicative Updates. *Math. Finance*, 8(4), 325–347.
7. Kaufman, P. J. (1995). *Smarter Trading*. McGraw-Hill.
8. Kelly, J. L., Jr. (1956). A New Interpretation of Information Rate. *Bell Syst. Tech. J.*, 35(4), 917–926.
9. Leland, H. E. (1985). Option Pricing and Replication with Transactions Costs. *J. Finance*, 40(5), 1283–1301.
10. MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2011). *The Kelly Capital Growth Investment Criterion*. World Scientific.
11. Milionis, J., Moallemi, C. C., Roughgarden, T., & Zhang, A. L. (2022). Automated Market Making and Loss-Versus-Rebalancing. *arXiv:2208.06046*.
12. Moreira, A., & Muir, T. (2017). Volatility-Managed Portfolios. *J. Finance*, 72(4), 1611–1644.
13. Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time Series Momentum. *J. Financial Economics*, 104(2), 228–250.
14. Shannon, C. E. (1966). Random Walk and Volatility Harvesting Lecture.
15. Whalley, A. E., & Wilmott, P. (1997). An Asymptotic Analysis of an Optimal Hedging Model with Transaction Costs. *Math. Finance*, 7(3), 307–324.
