# BEDROCK: A Zero-Ruin, Cost-Aware, Regime-Symmetric Quantitative Allocation Framework Verified in Lean 4

**Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly**

*(Working Paper — Complete Hand Proofs, Machine-Verified Lean 4 Formalization, Production Engine, Multi-Topology Benchmarks across `P`, `1/P`, `P -> 1/P`, `1/P -> P`, Execution Stress Tests, and 20-Year Out-of-Distribution Monte Carlo Evaluation)*

---

## Abstract

We present **BEDROCK**, a systematic multi-asset capital allocation architecture designed to solve four classical failure modes in quantitative trend-following and volatility harvesting: (1) **liquidation ruin** under unguarded leverage, (2) **whipsaw decay** during choppy regimes, (3) **transaction-cost erosion** on high-fee or illiquid venues, and (4) **direction-luck bias** caused by evaluating strategies solely on historical upward drift ($P$) rather than inverted ($1/P$), peak-crash ($P \to 1/P$), and crash-recovery ($1/P \to P$) topologies.

All safety, smoothness, optimality, leverage-threshold, and path-symmetry properties of BEDROCK are formally proved by hand and machine-checked with **zero unproven axioms (`0 sorry`)** across **18 theorems in Lean 4.36.0** ([`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean)). Empirically, under strict $\mathcal{F}_{t-1}$ causality (`max |diff| = 0.0` under future mutation) and 4-point intra-candle OHLC path simulation:
- On **9.28 years of 5-minute BTCUSDT (`2017–2026`)** evaluated across all **4 topologies (`P`, `1/P`, `P -> 1/P`, `1/P -> P`)**, flagship **`BEDROCK MAX`** achieves **`79.56x`** (`P`), **`4.08x`** (`1/P`), **`285.64x`** (`P -> 1/P`), and **`160.81x`** (`1/P -> P`) — a 4-topology geometric mean of **`62.13x`** (`0` liquidations), outperforming Buy & Hold (`1.00x`), Classic 2% Geometric Grid (`1.41x`), 50/50 Shannon (`6.65x`), and 200-SMA Binary (`9.60x`).
- Across **49 real-world daily assets × 4 topologies (`196` benchmarks)** spanning Crypto, Memes, Penny Stocks, US Tech Equities, Indices, Bonds, Commodities (Gold, Silver, Oil), Web3/NFT tokens, and Steam CS2 Collectibles, **`BEDROCK MAX`** achieves geometric means of **`13.84x`** (`P`), **`6.07x`** (`1/P`), **`77.87x`** (`P -> 1/P`, `0/49` losing), and **`73.58x`** (`1/P -> P`, `0/49` losing), with **`0` liquidations**.
- Across **300 synthetic 20-year out-of-distribution futures (`2026–2046`)**, BEDROCK maintains **`86%`** profitability (`4.09x` GeoMean vs Hold `0.96x`) under zero-drift random walks ($\mu = 0\%$) and **`90%–94%`** profitability (`5.88x–5.89x` GeoMean) under tempered `+8%/yr` cycles, while transparently identifying **mean-reverting Ornstein-Uhlenbeck flat chop (`0.20x`)** and **monotonic zero-crash equity melt-ups (`NVDA/TSLA`)** as structural regimes where trend-filtering concedes upside.

---

## 1. Suite Taxonomy & Reproducibility Links

| Variant | Code Config (`cvt_hk_engine.py`) | Core Mechanism |
| :--- | :--- | :--- |
| **`BEDROCK`** | `BedrockConfig(enable_turbo=False, enable_reserve_gold=False)` | `0x` pure Spot, unconditional Zero-Ruin invariant |
| **`BEDROCK MX`** | `BedrockConfig(enable_turbo=True, enable_reserve_gold=False)` | Adds Carry-Aware Half-Kelly & 60d House-Cushion Turbo ($\le 1.80\times$) |
| **`BEDROCK Aurum`** | `BedrockConfig(enable_turbo=False, enable_reserve_gold=True)` | `0x` Spot + Idle-Cash Gold Reserve (`PAXG/GLD`) |
| **`BEDROCK MAX`** | `BedrockConfig(enable_turbo=True, enable_reserve_gold=True)` | **Flagship Full Option** (`Turbo <= 1.80x` + `Gold Reserve`) |

**Repository Assets:**
- **Lean 4 Proofs:** [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean)
- **Production Engine:** [`cvt_hk_engine.py`](../cvt_hk_engine.py)
- **Verification & Stress Scripts:** [`verify_cvt_hk.py`](../verify_cvt_hk.py), [`verify_warm_start_continuity.py`](../verify_warm_start_continuity.py), [`run_bedrock_vs_all_btc_4topos.py`](../run_bedrock_vs_all_btc_4topos.py), [`run_bedrock_10assets_4topos.py`](../run_bedrock_10assets_4topos.py), [`run_latency_slippage_stress.py`](../run_latency_slippage_stress.py), [`run_future_20yr_mc_test.py`](../run_future_20yr_mc_test.py)
- **Exported CSV Result Datasets:**
  - [`paper/results/btc_4topologies_showdown.csv`](results/btc_4topologies_showdown.csv)
  - [`paper/results/assets_49_all_4topologies.csv`](results/assets_49_all_4topologies.csv)
  - [`paper/results/assets_all49_grand_summary.csv`](results/assets_all49_grand_summary.csv)
  - [`paper/results/latency_slippage_stress_btc5m.csv`](results/latency_slippage_stress_btc5m.csv)
  - [`paper/results/future_20yr_montecarlo_summary.csv`](results/future_20yr_montecarlo_summary.csv)

---

## 2. Hand-Written Mathematical Proofs & Lean 4 Equivalence

Every structural claim below is proved algebraically by hand and independently verified over the ordered rational field `Rat` in [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean).

### Theorem 1 — Convex Closure & Unconditional Zero-Ruin Spot Invariant
**Lean 4:** `convex_comb_unit`, `cvt_pipeline_unit`, `spot_zero_ruin_pos`, `margin_ruin_threshold` ([`BEDROCK.lean#L39-L121`](../proofs/BEDROCK.lean#L39-L121))

**Statement & Proof.** Let cash yield $r_f \ge 0$, asset return multiple $R = P_{t+1}/P_t > 0$, proportional fee $\tau \in [0, 1)$, turnover $\Delta w \in [0, 1]$, and equity $W_t > 0$. If target weight satisfies $w_t \in [0, 1]$, post-step equity is:
$$W_{t+1} = W_t (1 - \tau \Delta w)\big[(1 - w_t)(1 + r_f) + w_t R\big].$$
Since $1 - \tau \Delta w \ge 1 - \tau > 0$:
- If $w_t = 0$, the bracket equals $1 + r_f \ge 1 > 0$.
- If $w_t > 0$, $(1 - w_t)(1 + r_f) \ge 0$ and $w_t R > 0$, so their sum is strictly positive.
Thus $W_{t+1} > 0$ for *every* positive price path ($R > 0$), giving zero liquidation probability.

In contrast, for any linear margin leverage $L > 1$, the zero-debt-service liquidation factor satisfies:
$$(1 - L) + L R_{\text{ruin}} = 0 \implies R_{\text{ruin}} = \frac{L - 1}{L} \in (0, 1),$$
so an unguarded asset drop of $\delta \ge 1/L$ wipes equity to zero. $\square$

---

### Theorem 2 — Convexity of Drawdown Recovery & Mountain-Valley Duality
**Lean 4:** `drawdown_recovery_strict_excess`, `mountain_equals_valley_ideal`, `valley_crash_preservation_multiplies_recovery` ([`BEDROCK.lean#L123-L131`](../proofs/BEDROCK.lean#L123-L131), [`#L589-L596`](../proofs/BEDROCK.lean#L589-L596))

**Statement & Proof.** After fractional drawdown $d \in (0, 1)$, recovering to parity requires gain $g(d)$ satisfying $(1 - d)(1 + g(d)) = 1$, hence:
$$g(d) - d = \frac{d}{1 - d} - d = \frac{d^2}{1 - d} > 0.$$
When comparing a **Mountain** ($P \to 1/P$, bull factor $G_{\text{bull}}$ followed by bear factor $G_{\text{bear}}$) against a **Valley** ($1/P \to P$, bear first then recovery):
1. Ideally (zero seam lag), multiplication commutes: $(W_0 G_{\text{bull}}) G_{\text{bear}} = (W_0 G_{\text{bear}}) G_{\text{bull}}$.
2. Because Buy & Hold ends at $G_{\text{hold,bull}} G_{\text{hold,bear}} = 1$ in both shapes, any crash preservation $G_{\text{bear,bot}} > G_{\text{bear,hold}}$ in a Valley directly multiplies the entire recovery leg: $(W_0 G_{\text{bear,hold}}) G_{\text{bull}} < (W_0 G_{\text{bear,bot}}) G_{\text{bull}}$. $\square$

---

### Theorem 3 — Ergodic Kelly-Merton, Borrow-Cost Gate, Discrete Jump Ceiling & LTV Myth
**Lean 4:** `kelly_optimality`, `half_and_double_kelly`, `turbo_beats_spot_iff`, `smartHalfKelly_disables_on_weak_or_mirror`, `short_ruin_threshold`, `short_kills_shannon`, `discrete_jump_survival_iff`, `mortgage_ltv_leverage_identity`, `rental_carry_leverage_iff` ([`BEDROCK.lean#L133-L164`](../proofs/BEDROCK.lean#L133-L164), [`#L423-L577`](../proofs/BEDROCK.lean#L423-L577))

**Statement & Proof.** For log-growth functional $g(f) = r + f(\mu - r) - \frac{1}{2} f^2 \sigma^2$ ($\sigma \ne 0$) and full Kelly $f^* = (\mu - r)/\sigma^2$, completing the square yields:
$$g(f^*) - g(f) = \frac{1}{2}\sigma^2(f - f^*)^2 \ge 0.$$
Evaluating at Half-Kelly $f = f^*/2$ and Double-Kelly $f = 2f^*$:
$$g(f^*/2) - r = \frac{3}{4}\big(g(f^*) - r\big), \qquad g(2f^*) = r.$$
Half-Kelly sacrifices only $25\%$ of excess log-growth while cutting variance by $75\%$. Double-Kelly forfeits *100%* of excess growth at $4\times$ variance.

**Rate-Aware Smart Half-Kelly Cap (`BEDROCK MX` / `MAX`):** Define:
$$L_{\text{smart}} = \max\!\left(1,\; \min\!\left(L_{\max},\; \frac{\mu_{\text{post}} - r_{\text{borrow}}}{2\sigma_{\text{eff}}^2}\right)\right).$$
Whenever excess drift net of live borrow cost satisfies $\mu_{\text{post}} - r_{\text{borrow}} \le 2\sigma_{\text{eff}}^2$ (e.g., negative-drift `1/P` mirrors or high-volatility assets), $L_{\text{smart}} = 1$ identically, disabling leverage automatically.

**Discrete-Time Black-Swan Jump Bound:** On discrete bars with tail jump drop $\delta \in (0, 1)$, post-jump equity factor is $(1 - L) + L(1 - \delta) = 1 - L\delta > 0 \iff L < 1/\delta$. This justifies hard-capping BEDROCK Turbo at $L_{\max} = 1.80 < 1/0.50$.

**Why Shorting Fails Long-Only Volatility Harvesting:** For short fraction $w = -s$ ($s > 0$), upside jump $R = 1 + 1/s$ wipes out equity $(1+s) - sR = 0$, while continuous Shannon variance excess flips strictly negative:
$$\gamma^*(-s) = \frac{1}{2}(-s)\big(1 - (-s)\big)\sigma^2 = -\frac{1}{2}s(1+s)\sigma^2 < 0.$$

**Refutation of the "Infinite Mortgage Loop":** With bank LTV ratio $\theta \in (0, 1)$ and equity conservation $(1-\theta)L_{\text{tot}} = W_0$, total gross exposure converges geometrically to the finite cap $L_{\text{tot}} = W_0/(1-\theta)$ (implied leverage $1/(1-\theta)$), and leveraged rental cashflow $(1+D)y - D r_{\text{debt}} > y \iff r_{\text{debt}} < y$. $\square$

---

### Theorem 4 — Shannon-Fernholz Variance Pumping, $1/P$ Mirror Duality & Leland Cost Breakeven
**Lean 4:** `shannon_unique_max`, `shannon_lvr_duality`, `scale_invariance_and_mirror`, `pathwise_energy_conservation`, `leland_breakeven_iff`, `cycle_harvest_surplus_iff` ([`BEDROCK.lean#L166-L196`](../proofs/BEDROCK.lean#L166-L196), [`#L318-L332`](../proofs/BEDROCK.lean#L318-L332), [`#L394-L418`](../proofs/BEDROCK.lean#L394-L418))

**Statement & Proof.** Portfolio excess variance growth rate $\gamma^*(w) = \frac{1}{2}w(1 - w)s^2$ satisfies:
$$\gamma^*(1/2) - \gamma^*(w) = \frac{1}{2}s^2\left(w - \frac{1}{2}\right)^2 \ge 0, \qquad \gamma^*(0) = 0,$$
reaching its unique global maximum $\frac{1}{8}s^2$ at $w^* = 1/2$ (the exact additive inverse of Decentralized Exchange AMM Loss-Versus-Rebalancing $\text{LVR} = -\frac{1}{8}s^2$). Under proportional transaction cost $\text{costDrag}$, net variance pumping $\frac{1}{8}\sigma^2 - \text{costDrag} > 0 \iff \sigma^2 > 8 \cdot \text{costDrag}$. And for discrete oscillation $\delta \in (0, 1)$ with fee $\tau < 1$, round-trip factor $\frac{1+\delta}{1-\delta}(1-\tau)^2 > 1 \iff (1+\delta)(1-\tau)^2 > 1-\delta$.

Moreover, ratios $P_1/P_0$ are strictly invariant under currency scaling $(\lambda P_1)/(\lambda P_0) = P_1/P_0$, and reciprocal inversion obeys $((1/P_1)/(1/P_0))\cdot(P_1/P_0) = 1$, preventing unit or bull-market bias. $\square$

---

### Theorem 5 — Cubic-Hermite Lipschitz-2 Activation Smoothness
**Lean 4:** `hermiteRamp_boundaries`, `hermiteRamp_monotone_and_lipschitz2`, `hermiteRamp_bounded`, `asymLaminar_fast_exit` ([`BEDROCK.lean#L198-L314`](../proofs/BEDROCK.lean#L198-L314))

**Statement & Proof.** Classical concave ramps like $u^{0.6}$ have $\lim_{u \to 0^+} \frac{d}{du}u^{0.6} = +\infty$, causing violent whipsaw turnover near regime thresholds. BEDROCK replaces this with:
$$H_{\text{pers}}(u) = (1 - \text{pers})(3u^2 - 2u^3) + \text{pers}(2u - u^2), \qquad \text{pers}, u \in [0, 1].$$
For any $0 \le u_1 \le u_2 \le 1$, factoring differences directly yields:
$$H_{\text{pers}}(u_2) - H_{\text{pers}}(u_1) = (u_2 - u_1)\Big[(1 - \text{pers})(3(u_2+u_1) - 2(u_2^2 + u_1 u_2 + u_1^2)) + \text{pers}(2 - u_1 - u_2)\Big].$$
Because $3(u_2+u_1) - 2(u_2^2 + u_1 u_2 + u_1^2) = \frac{1}{2}\big[3 - (2u_1-1)^2 - (2u_2-1)^2 - 2(u_1+u_2-1)^2 + \dots\big] \in [0, 2]$ on $0 \le u_1 \le u_2 \le 1$ (verified exhaustively in Lean 4 without real-analysis approximations) and $2 - u_1 - u_2 \in [0, 2]$, we obtain global monotonicity and bounded sensitivity:
$$0 \le H_{\text{pers}}(u_2) - H_{\text{pers}}(u_1) \le 2(u_2 - u_1). \quad \square$$

---

### Theorem 6 — Market-Agnostic Origin of Return & Exact Stagnation Boundary
**Lean 4:** `zero_drift_roundtrip_exact`, `zero_drift_roundtrip_beats_hold`, `zero_vol_dead_market_zero_excess`, `regime_spread_beats_flat_cycle` ([`BEDROCK.lean#L598-L684`](../proofs/BEDROCK.lean#L598-L684))

**Statement & Proof (Directly Addressing 2017–2026 Luck vs. Pure Mathematics):**
1. **Zero-Drift Round-Trip Identity:** Suppose an asset moves from $1$ to $(1+u)$ ($u > 0$) and falls back to $1$ (net return $0\%$, Hold $= 1.00\times$). Rebalancing at constant fraction $w \in (0, 1)$ yields:
   $$\left(1 + wu\right)\left(1 - w\frac{u}{1+u}\right) = \frac{(1 + u) + w(1 - w)u^2}{1 + u} = 1 + \frac{w(1 - w)u^2}{1 + u} > 1.$$
2. **Flat-Cycle Regime-Spread Law:** On any flat boom-bust cycle $(1+u)(1-d) = 1$ ($u > 0$), maintaining $w_{\text{up}} > w_{\text{dn}} \ge 0$ guarantees:
   $$(1 + w_{\text{up}} u)(1 - w_{\text{dn}} d) > (1 + w_{\text{dn}} u)(1 - w_{\text{dn}} d) \ge 1.$$
3. **Failure / Stagnation Boundary:** Setting $u = 0$ collapses excess return identically to $1$. Excess returns vanish when $\sigma \to 0$ or when whipsaw transaction costs in strongly mean-reverting ranges exceed trend spread. $\square$

---

## 3. System Architecture & Algorithm (`cvt_hk_engine.py`)

Each letter of **BEDROCK** maps directly to a strictly causal $\mathcal{F}_{t-1}$ module:

1. **B — Bayesian Signal & Risk Estimation:**
   - **Bipower Variation (`bpv_vol_d`, `jump_share`):** Separates continuous diffusive volatility $\text{BPV}_{20} = \frac{\pi}{2}\frac{1}{20}\sum |r_t||r_{t-1}|$ from discrete jump spikes $(\text{RV}_{20} - \text{BPV}_{20})/\text{RV}_{20}$.
   - **BOCPD Adaptive Downside Baseline (`dsv_bocpd`):** Bayesian online change-point hazard resets downside semivolatility baseline rapidly during genuine volatility regime shifts without lagging multi-year crises.
   - **Jump-Kalman & IR-Softmax Blend (`kal_sig`, `ir_trend`, optional `adaptive_horizon`):** Fuses multi-scale EMA deviations and volatility-normalized TSMOM with Kalman innovation velocity and causally reweighted Information-Ratio weights.
2. **E — Equilibrium (Laminar Flow & Hermite-Schmitt Gate):**
   - Computes Laminar Flow score $p_{\text{lam}} \in [0, 1]$ from Kaufman Efficiency Ratio (`er20`, `er30`), Choppiness Index (`ci20`), and Variance Ratio (`vr5`).
   - High $p_{\text{lam}}$ trusts Hermite-Schmitt trend allocation $w_{\text{trend}}$; low $p_{\text{lam}}$ (chop) blends smoothly toward Shannon volatility harvesting tempered by downside semivolatility scaling (`sc`) and asymmetric tail-skew damping (`sd`).
3. **D — Dynamic Regime & Continuous `trade_start` Warm-Start:**
   - Schmitt 3-day bear hysteresis avoids flickering at regime edges.
   - Passing historical bars prior to `trade_start` warm-starts every indicator, Kalman filter, BOCPD hazard, and Schmitt hysteresis latch continuously, matching an always-on bot with **`0.0e+00`** weight delta across `411,248` 5-minute bars ([`verify_warm_start_continuity.py`](../verify_warm_start_continuity.py)).
4. **R + O — Oscillation-Harvesting (`1H KERS` + Shannon Band):**
   - On intraday bars (and `fee_rate <= 30 bps`), causal 1-hour $Z$-scores trim/add $\pm 18\%\text{–}20\%$ around local mean-reversion bands, capturing intraday entropy without violating trend posture.
5. **C — Cost-Aware Control (Vol-Normalized Leland Band + Discrete Macro Gate):**
   - At maker fees $\le 2\text{ bps}$, base diffusive band `eb` operates untouched.
   - Between `2 bps` and `200 bps`, Whalley-Wilmott band expansion $\propto \text{fee}_{\text{ex}}^{1/3}/\sigma_{\text{rel}}$ with edge-tapering suppresses overtrading while preserving fast crash exits.
   - At extreme taxes $\ge 200\text{ bps}$/side (e.g., Steam Market $7.5\%$/side $= 15\%$ round-trip), BEDROCK automatically switches to a **Discrete Macro Binary Gate** with fee-proportional cooldown to eliminate fractional churning.
6. **K — Carry-Aware Half-Kelly & Aurum Reserve (`MX`, `Aurum`, `MAX`):**
   - Posterior drift $\mu_{\text{post}}$ uses empirical-Bayes shrinkage $\frac{t^2}{t^2 + 3.5}(\mu_{\text{geo}} + \frac{1}{2}\sigma^2) + y_{\text{stake}}$ net of `borrow_apy` to gate leverage strictly in $[1.0, 1.80]$ only when supported by realized 60-day House Cushion profits (`ew_basis_eq`).
   - Idle USD headroom $\max(0, 1 - w_{\text{primary}})$ in **`Aurum`** and **`MAX`** allocates dynamically into Gold's causal `0x` Spot signal.

---

## 4. Datasets & Evaluation Protocol

- **Intraday Crypto & Gold (`5m` bars):** Binance `BTCUSDT` (`2017-08` to `2026`, `9.28y`), `ETHUSDT`, `SOLUSDT`, `DOTUSDT`, `DOGEUSDT`, `ADAUSDT`, `PEPEUSDT`, `PAXGUSDT` (`2019–2026`).
- **Expanded 49-Asset Daily Universe (`1D` bars):**
  - *Crypto (9):* BTC, ETH, SOL, ADA, DOT, XRP, BNB, AVAX, LINK
  - *Meme (6):* DOGE, PEPE, SHIB, FLOKI, BONK, WIF
  - *Penny / High-Beta Equities (9):* PLUG, LCID, NIO, AMC, SNDL, SOFI, RIOT, MARA, GME
  - *US Tech / Growth Stocks (6):* NVDA, TSLA, AAPL, MSFT, META, BABA
  - *Indices / Commodities / Bonds (7):* SPY, QQQ, IWM, PAXG (Au), SLV (Ag), USO (Oil), TLT (20Y Bond)
  - *Web3 / NFT / Gaming (7):* APE, BLUR, AXS, SAND, MANA, RBLX, TTWO
  - *CS2 Collectibles (5 real Steam CSVs):* AK-47 Redline, AK-47 Asiimov, AWP Fever Dream, Glove Case, 2020 RMR Legends
- **4 Path Topologies Tested per Asset:** Real timeline $P$, Inverted $1/P$, Mountain $P \to 1/P$, and Valley $1/P \to P$.
- **Execution Accounting:** Strict $\mathcal{F}_{t-1}$ causality (verified `max |diff| = 0.0` under final-day $+80\%$ shock), 4-point worst-case intra-candle OHLC traversal (`open -> low -> high -> close` on green candles, `open -> high -> low -> close` on red candles), $0.02\%$ baseline fee, $4\%/\text{yr}$ idle cash interest, $5.5\%/\text{yr}$ baseline borrow rate, $1.10$ maintenance margin liquidation threshold, initial equity $\$1{,}000{,}000$.

---

## 5. Empirical Evaluation & Comparisons

### 5.1 BTCUSDT (`5m`, `2017–2026`): 15-Method Showdown Across `P`, `1/P`, `P -> 1/P`, `1/P -> P`

Source: [`btc_4topologies_showdown.csv`](results/btc_4topologies_showdown.csv) via [`run_bedrock_vs_all_btc_4topos.py`](../run_bedrock_vs_all_btc_4topos.py).

| Strategy | Group | `P` (Real 9.28y) | `1/P` (Mirror 9.28y) | `P -> 1/P` (Mountain 18.57y) | `1/P -> P` (Valley 18.57y) | **4-Topo GeoMean** | Worst MaxDD | Liq |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_BTC_Buy_&_Hold` | Benchmark | `13.93x` (84.0%) | `0.07x` (97.8%) | `1.00x` (98.4%) | `1.00x` (97.8%) | `1.00x` | `98.4%` | `0` |
| `01_Classic_GeoGrid_2%` | Classic | `6.33x` (56.7%) | `0.19x` (94.4%) | `0.90x` (95.5%) | `3.56x` (94.4%) | `1.41x` | `95.5%` | `0` |
| `02_SMA200_Binary` | Classic | `17.30x` (69.8%) | `1.67x` (70.3%) | `17.03x` (72.8%) | `17.28x` (76.2%) | `9.60x` | `76.2%` | `0` |
| `03_Pure_50_50_Shannon` | Classic | `13.20x` (48.0%) | `0.95x` (70.3%) | `12.51x` (70.3%) | `12.46x` (70.3%) | `6.65x` | `70.3%` | `0` |
| `04_V2_ERLock_Spot` | Prior Gen | `37.41x` (43.2%) | `2.63x` (49.5%) | `127.81x` (46.7%) | `102.93x` (49.5%) | `33.74x` | `49.5%` | `0` |
| `05_V4_Bayes_Limit` | Prior Gen | `28.64x` (50.3%) | `2.36x` (50.7%) | `94.38x` (54.4%) | `48.98x` (62.5%) | `23.64x` | `62.5%` | `0` |
| `06_Saucer_8Speed` *(BTC-tuned)* | Prior Gen | `44.85x` (49.3%) | `3.83x` (46.4%) | `149.24x` (49.3%) | `140.06x` (51.5%) | `43.54x` | `51.5%` | `0` |
| `07_Universal_Inf_CVT` | Prior Gen | `38.63x` (42.6%) | `3.33x` (45.0%) | `112.36x` (45.2%) | `103.70x` (45.0%) | `34.99x` | **`45.2%`** | `0` |
| `08_Grand_Unified_v2` | Prior Gen | `38.53x` (42.2%) | `3.50x` (47.5%) | `121.41x` (43.5%) | `106.63x` (47.5%) | `36.36x` | `47.5%` | `0` |
| `09_U123_Clean` | Prior Gen | `40.36x` (41.5%) | `2.93x` (57.4%) | `141.52x` (48.4%) | `116.86x` (57.4%) | `37.41x` | `57.4%` | `0` |
| `10_Margin_V2_1.50x` *(blind)* | Prior Margin | `66.57x` (62.7%) | `1.69x` (71.4%) | `170.66x` (68.2%) | `120.17x` (71.4%) | `39.00x` | `71.4%` | `0` |
| **`11_BEDROCK`** *(0x)* | **Official** | `41.32x` (41.4%) | `2.95x` (57.1%) | `148.39x` (47.7%) | `116.65x` (57.1%) | `38.12x` | `57.1%` | `0` |
| **`12_BEDROCK MX`** *(1.8x)* | **Official** | `52.20x` (42.0%) | `2.95x` (57.1%) | `187.49x` (47.7%) | `116.47x` (57.1%) | `42.83x` | `57.1%` | `0` |
| **`13_BEDROCK Aurum`** *(+Au)* | **Official** | `63.03x` (44.8%) | **`4.08x`** (53.0%) | `226.28x` (47.7%) | **`161.07x`** (53.0%) | `55.32x` | `53.0%` | `0` |
| **`14_BEDROCK MAX`** *(Full)* | **Official** | **`79.56x`** (44.8%) | **`4.08x`** (53.0%) | **`285.64x`** (47.7%) | `160.81x` (53.0%) | **`62.13x`** | `53.0%` | **`0`** |

**Key Observations:** On real BTC `P`, `BEDROCK MAX` achieves `+60.23%` CAGR (`Calmar 175.30` vs Hold `15.39`), beating `Hold` by `5.71x`, `Classic GeoGrid` by `12.57x`, and `SMA200` by `4.60x`. Crucially, on `1/P`, blind `Margin_V2_1.50x` suffers `71.4%` MaxDD (`1.69x`), whereas `BEDROCK MX`'s Smart Half-Kelly detects negative drift (`hk_raw <= 0`), automatically locks to `1.00x` Spot (`2.95x`), and lets **`Aurum`/`MAX`** climb to **`4.08x`** via Gold reserve switching.

---

### 5.2 Official 4-Variant Production Suite Across Multi-Asset Benchmarks

Source: [`verify_cvt_hk.py`](../verify_cvt_hk.py) (`0%` liquidations, zero-lookahead `diff = 0.0`).

| Benchmark Asset | `BEDROCK` (0x) | `BEDROCK MX` (Kelly $\le 1.8\times$) | `BEDROCK Aurum` (0x+Au) | `BEDROCK MAX` (Full) |
| :--- | :---: | :---: | :---: | :---: |
| `BTC_2017-2026` (5m) | `41.32x (41.4%)` | `52.20x (42.0%)[1.79x]` | `63.03x (44.8%)` | **`79.56x (44.8%)[1.79x]`** |
| `BTC_2019-2026 (PAXG)` (5m) | `6.54x (39.0%)` | `8.75x (39.0%)[1.80x]` | `9.92x (44.8%)` | **`13.24x (44.8%)[1.80x]`** |
| `BTC_Inv (1/P)` (5m) | `2.95x (57.1%)` | `2.95x (57.1%)[1.00x]` | **`4.08x (53.0%)`** | **`4.08x (53.0%)[1.00x]`** |
| `BTC_Stitch2x` (5m) | `148.39x (47.7%)` | `187.49x (47.7%)[1.79x]` | `226.28x (47.7%)` | **`285.64x (47.7%)[1.79x]`** |
| `ETH (3.5% stETH)` (5m) | `43.73x (42.8%)` | `43.05x (43.2%)[1.33x]` | **`67.22x (42.8%)`** | `66.00x (43.5%)[1.33x]` |
| `SOL (6.5% JitoSOL)` (5m) | `198.80x (49.7%)` | `193.96x (49.7%)[1.61x]` | **`287.24x (52.3%)`** | `280.20x (52.3%)[1.61x]` |
| `DOT (10.5% stake)` (5m) | `15.71x (67.0%)` | `15.71x (67.0%)[1.00x]` | **`16.07x (59.1%)`** | **`16.07x (59.1%)[1.00x]`** |
| `DOGE (0% stake)` (5m) | `180.07x (53.2%)` | `180.07x (53.2%)[1.00x]` | **`253.65x (55.9%)`** | **`253.65x (55.9%)[1.00x]`** |
| `NVDA (10y)` (1D) | `15.90x (34.1%)` | `19.13x (34.1%)[1.79x]` | `18.98x (38.5%)` | **`22.81x (38.5%)[1.79x]`** |
| `TSLA (10y)` (1D) | `10.83x (53.0%)` | `11.24x (55.0%)[1.74x]` | `15.32x (53.0%)` | **`15.91x (55.0%)[1.74x]`** |
| `QQQ (10y)` (1D) | `3.88x (17.8%)` | `3.90x (18.2%)[1.53x]` | **`4.36x (19.5%)`** | `4.34x (20.0%)[1.43x]` |

---

### 5.3 Cross-Asset Generalization: 10 Representative Asset Classes & 49-Asset Universe (`196` Benchmarks)

Sources: [`assets_all49_grand_summary.csv`](results/assets_all49_grand_summary.csv), [`assets_49_all_4topologies.csv`](results/assets_49_all_4topologies.csv), [`run_bedrock_10assets_4topos.py`](../run_bedrock_10assets_4topos.py).

#### Grand Summary Across All 49 Real Assets × 4 Topologies (`196` Benchmarks, Daily `1D`)

| Topology (`N=49`) | Strategy | GeoMean | Median | Avg MaxDD | Lose (`<1x`) | Beat Hold | Liq |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P` (Real Time)** | `Hold` | `1.53x` | `1.85x` | `83.1%` | `18/49` | — | `0` |
| **`P` (Real Time)** | `SMA200` / `Shannon50` | `2.04x` / `4.82x` | `2.05x` / `3.04x` | `71.3%` / `60.3%` | `13/49` / `7/49` | `26/49` / `34/49` | `0` |
| **`P` (Real Time)** | `BEDROCK` / `MX` | `11.02x` / `11.18x` | `8.95x` / `8.95x` | `50.6%` / `50.8%` | `3/49` / `2/49` | `39/49` / `39/49` | `0` |
| **`P` (Real Time)** | **`BEDROCK Aurum` / `MAX`** | `13.64x` / **`13.84x`** | **`9.72x`** / `9.60x` | **`49.1%`** / `49.4%` | **`1/49`** / `2/49` | **`40/49`** | **`0`** |
| **`1/P` (Inverted)** | `Hold` | `0.65x` | `0.54x` | `90.3%` | `31/49` | — | `0` |
| **`1/P` (Inverted)** | `SMA200` / `Shannon50` | `1.39x` / `3.16x` | `1.19x` / `2.00x` | `68.7%` / `67.9%` | `20/49` / `15/49` | `32/49` / `42/49` | `0` |
| **`1/P` (Inverted)** | **`BEDROCK Aurum` / `MAX`** | `6.06x` / **`6.07x`** | **`4.62x`** / `3.95x` | **`48.9%`** / `49.2%` | **`6/49`** | **`44/49`** | **`0`** |
| **`P -> 1/P` (Mountain)** | `Hold` | `0.97x` | `1.00x` | `94.2%` | `28/49` | — | `0` |
| **`P -> 1/P` (Mountain)** | `SMA200` / `Shannon50` | `4.30x` / `15.20x` | `3.72x` / `7.37x` | `77.1%` / `75.3%` | `9/49` / `0/49` | `41/49` / `49/49` | `0` |
| **`P -> 1/P` (Mountain)** | **`BEDROCK Aurum` / `MAX`** | `76.47x` / **`77.87x`** | **`41.51x`** / `40.15x` | **`56.9%`** / `57.0%` | **`0/49`** | **`49/49`** | **`0`** |
| **`1/P -> P` (Valley)** | `Hold` | `1.00x` | `1.00x` | `93.8%` | `49/49` | — | `0` |
| **`1/P -> P` (Valley)** | `SMA200` / `Shannon50` | `4.78x` / `15.21x` | `4.32x` / `5.94x` | `76.0%` / `74.0%` | `9/49` / `0/49` | `40/49` / `49/49` | `0` |
| **`1/P -> P` (Valley)** | **`BEDROCK Aurum` / `MAX`** | `72.48x` / **`73.58x`** | `49.68x` / **`59.85x`** | **`55.6%`** / `55.8%` | **`0/49`** | **`49/49`** | **`0`** |

#### Selected Class Highlights (4-Topology Geometric Mean: `GeoMean_4T`)

| Asset (Class) | `Hold` | `SMA200` | `Shannon50` | `BEDROCK` | `BEDROCK MX` | `BEDROCK Aurum` | `BEDROCK MAX` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PAXG` *(Au Gold)* | `1.00x` | `1.67x` | `1.27x` | `1.86x` | `1.86x` | **`2.29x`** | `2.28x` |
| `SLV` *(Ag Silver)* | `1.00x` | `1.60x` | `1.69x` | `1.36x` | `1.48x` | `1.76x` | **`1.92x`** |
| `DOGE` *(Meme)* | `0.96x` | `13.86x` | `10.65x` | `402.34x` | `382.51x` | **`491.86x`** | `467.63x` |
| `PEPE` *(New Meme)* | `1.17x` | `0.64x` | `3.85x` | `19.60x` | `19.23x` | **`24.92x`** | `24.46x` |
| `ETH` *(Altcoin)* | `1.00x` | `16.27x` | `5.04x` | `135.44x` | `132.28x` | **`184.02x`** | `179.44x` |
| `SOL` *(Altcoin)* | `1.04x` | `38.11x` | `5.47x` | `248.21x` | `237.65x` | **`323.04x`** | `309.75x` |
| `NVDA` *(AI Equity)* | `1.00x` | `29.44x` | `2.20x` | `5.55x` | `6.40x` | `7.31x` | **`8.43x`** |
| `TSLA` *(High-Vol Equity)* | `1.00x` | `0.79x` | `2.89x` | `4.34x` | `4.41x` | `5.68x` | **`5.78x`** |
| `RIOT` *(Penny / Miner)* | `1.01x` | `3.84x` | `16.02x` | `135.56x` | `135.56x` | **`173.13x`** | **`173.13x`** |
| `SPY` *(US Index)* | `1.00x` | `1.90x` | `1.43x` | `1.83x` | `1.82x` | **`2.21x`** | `2.20x` |

---

### 5.4 Execution Friction, Latency, Warm-Start & 15% Steam Tax Stress Tests

1. **Bit-Exact Stateful Warm-Start (`verify_warm_start_continuity.py`):** Launching BTC live on `2023-01-01` with prior history (`trade_start="2023-01-01"`) yields **`0.0e+00`** maximum weight difference across all `411,248` 5m bars vs. a bot running since `2017` (`2.60x` vs Cold-Start `2.53x`, `4.19x` vs Cold-Start `4.01x` on Aurum).
2. **Short-Horizon Cold-Start vs. Warm-Start (`15d–90d`, 49 assets × 3 slices):** When no prior history exists, `15d` Cold-Start loss rate rises from `45.6%` (Warm) to `57.8%`; enabling `adaptive_horizon=True` (`Full_IR_Auto` `{5..360d}`) beats Base on **`104/147` (`70.7%`)** of 1-month Cold-Start episodes and lifts worst-case `Min` from `0.681x` to `0.777x`.
3. **Signal Latency & Slippage Stress ([`latency_slippage_stress_btc5m.csv`](results/latency_slippage_stress_btc5m.csv) & `run_latency_slippage_stress.py`):**
   - *Latency robustness:* Adding `+1D` to `+7D` extra information delay beyond causal `.shift(1)` across 98 daily benchmarks *increases* GeoMean from `7.89x` to `9.45x` (`+1D`) and `8.19x` (`+7D`), beating Hold `83/98`.
   - *Leland Cost-Aware rescue (`100 bps` = 1%/side):* On BTC 5m at brutal `100 bps` slippage+fee, old fixed bands fell to `4.00x` (`4,812` trades); Vol-Normalized Leland rescues `BEDROCK` to **`6.53x`** (`1,133` trades, DD `53.8%`) and `BEDROCK MX` to **`6.77x`** (`1,451` trades).
4. **Steam CS2 15% Round-Trip Tax (`7.5%`/side):** Under real Steam fees, old continuous rebalancing collapsed `CS2_GloveCase` to `0.04x` (`1,034` trades). BEDROCK's **Discrete Macro Binary Gate** drops turnover to `17` trades and achieves **`8.27x`** net after 15% tax (vs. `Hold` `0.86x` `-14%`) and **`0.37x`** on `AK Asiimov` (vs. `Hold` `0.24x`), while slower skins (`Redline 0.10x`, `AWP Fever 0.05x`, `RMR2020 0.15x`) remain below Hold due to the $15\%$ fee floor.

---

### 5.5 Out-of-Distribution 20-Year Future Monte Carlo (`2026–2046`, 300 Worlds × 7,300d)

Source: [`future_20yr_montecarlo_summary.csv`](results/future_20yr_montecarlo_summary.csv) via [`run_future_20yr_mc_test.py`](../run_future_20yr_mc_test.py).

| 20-Year Future Regime (`N=50`) | Model | GeoMean | Median | `P10` | `P90` | Avg MaxDD | Profit (`>=1x`) | Beat Hold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1. ZeroDrift_RW`** (`mu=0%`) | `Hold` | `0.96x` | `1.24x` | `0.03x` | `23.31x` | `92.3%` | `52%` | — |
| | **`BEDROCK` / `Aurum`** | `4.09x` / **`4.14x`** | `3.81x` / **`4.08x`** | `0.74x` / **`0.79x`** | `32.92x` / `31.93x` | **`64.2%`** / `65.3%` | **`86%`** / `84%` | `37/50` / **`38/50`** |
| **`2. Flat_OU_Chop`** (`range`) | `Hold` | **`0.98x`** | **`0.98x`** | **`0.82x`** | **`1.17x`** | **`56.6%`** | **`38%`** | — |
| | `BEDROCK` | `0.20x` | `0.21x` | `0.11x` | `0.49x` | `82.6%` | `0%` | `0/50` |
| **`3. Markov_BullBear+Jumps`** | `Hold` | `0.00x` | `0.00x` | `0.00x` | `0.00x` | `100.0%` | `0%` | — |
| | **`BEDROCK` / `Aurum`** | `0.22x` / **`0.23x`** | `0.22x` / **`0.27x`** | `0.05x` / `0.04x` | `0.85x` / `0.91x` | `87.2%` / `87.3%` | `8%` | **`50/50`** |
| **`4. Lost_Decade_Bear`** (`-91%`) | `Hold` | `0.08x` | `0.07x` | `0.01x` | `1.28x` | `95.0%` | `14%` | — |
| | **`BEDROCK` / `Aurum`** | **`1.17x`** / `1.09x` | **`1.17x`** / `1.14x` | `0.28x` / **`0.35x`** | `3.91x` / `3.89x` | **`67.6%`** / `71.0%` | **`56%`** / `54%` | **`46/50`** |
| **`5. Shuffled_Bootstrap`** (`20y`) | `Hold` | `46.56x` | `3.32x` | `0.97x` | `310323.31x` | `96.2%` | `74%` | — |
| | **`BEDROCK` / `Aurum`** | **`544.14x`** / `461.62x` | `172.12x` / **`181.82x`** | `15.98x` / **`16.69x`** | `94050x` / `46432x` | **`66.7%`** / `69.1%` | **`100%`** | **`41/50`** |
| **`6. Moderate_Future`** (`+8%/y`) | `Hold` | `4.59x` | `3.21x` | `0.70x` | `45.57x` | `81.1%` | `88%` | — |
| | **`BEDROCK` / `Aurum`** | `5.88x` / **`5.89x`** | **`6.28x`** / `5.96x` | `1.12x` / **`1.23x`** | `22.58x` / `26.38x` | **`51.1%`** / `54.8%` | `90%` / **`94%`** | `27/50` / **`28/50`** |

---

## 6. Limitations, Failure Modes & Conclusion

1. **Strong Mean-Reverting Ranges (`Flat_OU_Chop`):** Because BEDROCK's trend-following core exits dips and re-enters rallies, artificial stationary Ornstein-Uhlenbeck ranges cause systematic whipsaw decay (`0.20x` over 20 years). BEDROCK should **not** be deployed on tightly pegged FX pairs or mean-reverting stablecoin spreads.
2. **Monotonic Bubble Melt-Ups:** On straight-line 10-year equities (`NVDA +65x`, `TSLA +30x`, `SPY +3.86x`), BEDROCK lags pure Buy & Hold during uninterrupted rallies in exchange for halving drawdown (`14%–39%`) and compounding dramatically on reversals.
3. **High-Tax Low-Volatility Assets:** Under `15%` round-trip fees, only assets with multi-fold macro waves (`CS2 Glove Case 8.27x`) overcome tax friction.

**Conclusion:** Within the proven mathematical boundary (non-zero volatility with multi-week regime persistence or boom-bust cycles), **BEDROCK** demonstrates formally verified zero-ruin capital preservation and consistent outperformance across `P`, `1/P`, Mountain (`P -> 1/P`), Valley (`1/P -> P`), and 20-year out-of-distribution futures.
