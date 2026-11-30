# Understanding BEDROCK: How a Strictly Spot-Safe Allocator Survives Crashes and Harvests Volatility Without Predicting the Future

> **Author:** Le Quang Huy (`lequanghuy564738@gmail.com` · ORCID: [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664))  
> **Repository:** [github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
> **Formal Conference Manuscript (2-Column PDF):** [`paper/BEDROCK_Paper.pdf`](../paper/BEDROCK_Paper.pdf) · **Lean 4 Proofs (`0 sorry`):** [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean)

This guide explains the intuition, mathematical design, and honest failure boundaries of **BEDROCK** in clear, plain English—without marketing hype, cherry-picked assumptions, or hand-waving. Every number reported here comes directly from the repository's reproducible benchmarks.

---

## 1. The Core Problem: Why Most Strategies Fail on At Least One Market Topology

Suppose you start with $\$10{,}000$ and do not know whether the next decade will bring a secular bull run, a $-90\%$ structural collapse, or a brutal round-trip boom and bust:

1. **Buy and Hold (`Buy_Hold`):** Unbeatable on smooth secular compounders like `NVDA` ($65.22\times$) or `SPY` ($3.85\times$). However, on volatile assets it endures $83\%\text{--}96\%$ drawdowns, and across any symmetric **"Mountain" cycle ($P \to 1/P$)** returning to its starting price, passive holding ends at **$1.00\times$** minus entry fees after 10+ years.
2. **Constant-Mix Rebalancing (`Shannon 50/50`):** Holding a fixed $50\%$ cash / $50\%$ asset split mechanically sells rallies and buys dips, harvesting stationary variance $\frac{1}{8}\sigma^2$ even when price goes nowhere. Yet in an absorbing bear collapse ($1/P$), buying every step down bleeds equity ($0.49\times$ on BTC $1/P$ at $0\%$ cash yield).
3. **Un-Gated Leveraged Trend (`SMA200 1.5x Lev`):** Borrowing whenever price trades above its 200-day average is fragile to sudden intra-bar crashes—suffering **28 discrete liquidations out of 196 runs** across our 49-asset benchmark at $0\%$ cash APY ($29/196$ at $4\%$ APY).

**BEDROCK takes a completely different stance:** instead of trying to forecast tomorrow's direction, it dynamically answers three structural questions using only past closed data ($\mathcal{F}_{t-1}$):
> *"Is the market cleanly trending, smoothly oscillating, or breaking into a volatility jump? How much capital can safely stay exposed without risking ruin, and is the expected move larger than transaction friction?"*

---

## 2. Anatomy of BEDROCK's Six Causal Layers

Every estimator updates exclusively on completed calendar history (`shift(1)`) and executes at the next bar open:

### Layer 1 — Separating Real Drift from Sudden Spikes (`BPV` & Two-State `Kalman`)
- Standard volatility explodes after a single macro shock day. BEDROCK computes **Bipower Variation ($\text{BPV}_{20}$)** using adjacent absolute returns $\frac{\pi}{2}|r_k||r_{k-1}|$, isolating continuous diffusion volatility from discrete jump share $J_d \in [0, 0.85]$.
- When jumps spike, Bayesian blending shifts weight from slow moving averages toward an adaptive-gain **Kalman velocity filter** ($x_{\text{lvl}}, x_{\text{vel}}$) that accelerates updates only when prediction errors exceed $2.2\sigma$.
- Five causal trend primitives ($z_{21}, z_{50}, z_{200}, \text{TSMOM}_{21/63}, k_{\text{kal}}$) compete daily via their trailing **Information Ratio ($\text{IR}$)**, exponentially up-weighting whichever horizon has delivered stable risk-adjusted returns recently.

### Layer 2 — `Schmitt` Bear Hysteresis & `Cubic–Hermite` Smooth Gate
- Naive zero-crossing signals whip back and forth in choppy markets (*whipsaw*), burning capital on exchange fees.
- BEDROCK enforces a daily **Schmitt trigger**: it confirms bear regime (`schmitt_bear = True`) only after **3 consecutive daily closes** below $\theta_b - 0.05$, and clears it only above $\theta_b + 0.12$.
- Instead of concave fractional powers like $u^{0.6}$ (whose slope explodes to $+\infty$ near $0^+$), BEDROCK maps normalized trend into allocation via a **Cubic–Hermite ramp**:
  $$H_p(u) = (1-p)(3u^2 - 2u^3) + p(2u - u^2).$$
  **Lean 4 formally proves** (`hermiteRamp_monotone_and_lipschitz2`) that its derivative is bounded globally inside $[0, 2]$, eliminating sudden weight spikes near threshold boundaries.

### Layer 3 — Switching Between Trend & Oscillation (`Laminar Gate` + `BOCPD`)
- Combining Kaufman Efficiency Ratio (`ER`), Choppiness Index (`CI`), and Variance Ratio (`VR5`), a laminar probability $p_{\text{lam}} \in [0, 1]$ blends directional trend against Shannon variance pumping ($w^* = 0.50$) whenever annualized diffusion volatility exceeds $18\%$.
- Simultaneously, **BOCPD (Bayesian Online Changepoint Detection)** monitors 10-day downside semivolatility. If a sudden sell-off exceeds $2.2\sigma$, changepoint hazard $\lambda_d$ jumps up to `0.18`, compressing the baseline risk budget and attenuating exposure down to $0.25\times$ of target when downside tail skew dominates.

### Layer 4 — Leland Fee Bands & Pruning `KERS_1H`
- Small target fluctuations inside the **Leland–Whalley–Wilmott hysteresis band** $b_t$ ($\propto (\tau - 0.003)^{1/3}$ plus $2.5\tau$ floor) are ignored completely to prevent fee churn. On ultra-high-fee venues ($\tau \ge 2\%$ per side, such as CS2 virtual items), execution automatically snaps to a macro binary gate with $30\text{--}120$ day cooldowns.
- **Evidence-Driven Pruning of `KERS_1H`:** Earlier prototypes included a 1-hour intraday oscillator to trade micro-dips. Controlled component ablation revealed that `KERS_1H` inflated BTC 5m fills by **$+34.5\%$ ($3{,}566 \to 4{,}798$ trades)** while changing $10\text{ bps}$ terminal wealth from `34.13x` to `34.17x` (`27.54x -> 27.57x` at `0%` APY)—zero net Sharpe gain. Canonical BEDROCK therefore permanently prunes `KERS_1H` (`enable_1h_osc = False`).

### Layers 5 & 6 — Modular Overlays (`BEDROCK_MX` & `BEDROCK_Aurum`)
- **`BEDROCK_MX` (Cushion-Gated Half-Kelly):** Unlocks capped leverage ($L_{\text{smart}} \le 1.80\times$, proven safe against intra-bar crashes up to $-55.5\%$) only when Bayesian-shrunk excess drift beats borrowing costs AND live equity exceeds its EWMA basis by $\ge +2\%$ (*House-Cushion Gate*).
- **`BEDROCK_Aurum`:** Deploys strictly unallocated cash headroom $(1 - w_t^{\text{spot}})w_t^{\text{PAXG}}$ into Gold (`PAXG`), benchmarked exclusively against Gold-equipped competitors undergoing matching $1/\text{PAXG}$ topological inversions.

---

## 3. What Lean 4 Actually Proves (And What It Does Not)

Having formal Lean 4 proofs does **not** mean "future profits are mathematically guaranteed."  
What [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`) guarantees unconditionally across *all* possible price trajectories is:
1. **Zero Spot Ruin (`spot_zero_ruin_pos`):** For any spot weight $w_t \in [0, 1]$, fee $\tau < 1$, and gross return $R_t > 0$, post-step equity $W_{t+1}$ remains strictly positive—liquidation is mathematically impossible. Conversely, un-gated leverage $L > 1$ has exact ruin at $R = (L-1)/L$.
2. **Smooth Sensitivity (`hermiteRamp_monotone_and_lipschitz2`):** Position changes cannot blow up discontinuously around activation thresholds.
3. **Why Volatility Harvesting Works Without Upward Drift (`zero_drift_roundtrip_beats_hold`):** Across any flat cycle rising by $(1+u)$ and falling back by $1/(1+u)$ (`Buy_Hold` $= 1.00\times$), constant fractional exposure $w \in (0, 1)$ generates $1 + \frac{w(1-w)u^2}{1+u} > 1$, remaining profitable net of friction whenever $\sigma^2 > 8c_{\text{drag}}$ (`leland_breakeven_iff`).
4. **Exact Failure Boundary (`pathwise_energy_conservation`):** Expanding $(x_1 + x_2)^2 - (x_1^2 + x_2^2) = 2x_1x_2$ explains mathematically why strict negative autocorrelation ($x_1x_2 < 0$, stationary Ornstein–Uhlenbeck chop) causes trend filters to lose to `50/50` rebalancing.

---

## 4. Honest Empirical Scorecard (`0%` Cash APY Baseline)

Many backtests quietly rely on $4\%$ annual risk-free cash carry, which creates a passive $1.04^{20} = 2.225\times$ floor over 20 years. Below is BEDROCK's isolated performance with **$0\%$ idle cash interest** and realistic execution costs:

| Benchmark | Canonical `BEDROCK` (`0%` APY) | Key Competitor Comparison | Honest Verdict |
|---|---:|---|---|
| **BTC 5m (`10 bps` Taker, $P$)** | **`27.53x`** (Sh `1.17`, DD `44.8%`) | `Hold` `13.92x` (DD `84.0%`), `TSMOM` `8.08x`, `Shannon` `6.87x`, `DMN_LSTM19` `2.30x` | Clear win on return, Sharpe, and drawdown halving. |
| **BTC 5m Mountain / Valley (`0%`)** | **`64.13x`** / **`50.81x`** | `Buy_Hold` $= 1.00\times$, `TSMOM` `16.92x` / `24.24x` | Preserving capital on crash legs compounds recovery. |
| **Statistical Significance (`10 bps`)** | Sh `1.235` (`4%`) / `1.170` (`0%`) | `DSR(N=25) = 0.970` (`4%`) / `0.953` (`0%`), SPA `p = 1.000` | Significant vs. `DMN_LSTM19` ($p=0.025$) and `ONS` ($p=0.006$); on single-asset BTC $P$ (`0%` APY) vs. `Hold`, $p = 0.081$. |
| **49 Daily Assets (`5–500 bps`, `0%`)** | **Median `2.93x`**, Sh **`0.69`**, `0/196` Liq | `Shannon` GeoMean **`3.92x`**; `TSMOM` AvgDD **`42.1%`**; `1.5x Lev` Liq **`28/196`** | **BEDROCK leads cross-asset Median & Sharpe**, while `Shannon` leads `GeoMean` due to extreme tails. |
| **20y Monte Carlo (`0%` APY)** | `DeMeaned_Boot`: **`19.62x`** · `Flat_OU`: **`0.08x`** | `Shannon`: `12.27x` (`Boot`) / **`2.04x` (`Flat_OU`)** | **Clear weakness:** stationary mean-reverting chop destroys $92\%$ of equity over 20 years. |
| **Smooth Compounders (`4%` APY)** | `NVDA`: `14.60x` · `SPY`: `2.41x` | `Buy_Hold`: **`65.22x` (`NVDA`)** · **`3.85x` (`SPY`)** | Low-drawdown vertical bull stocks naturally favor $100\%$ passive exposure. |

---

## 5. Scalability (`ADV` Market Impact) & Compute Speed

Fixed-fee backtests overlook a practical question: *how much capital can actually run this strategy before slippage destroys the edge?* Using a causal Almgren–Chriss square-root impact penalty ($\tau_{\text{eff}} = \tau_{\text{class}} + 0.50\sigma_d\sqrt{\text{order}/\text{ADV}_{20}}$) with strict daily participation caps ($2\%$ ADV on BTC, $5\%$ ADV across 49 daily assets) at `0%` cash APY:

- **BTC Spot Capacity (`10 bps` base + Impact):**
  - `$10k`: **`25.24x`** (`+0.35 bps` avg slip) $\to$ `$100k`: **`24.60x`** (`+1.11 bps`) $\to$ `$1M`: **`22.77x`** (`+3.42 bps`)
  - **`$10M` AUM:** **`15.36x`** (Sharpe `1.01`, `+8.75 bps`) — still outperforms passive `Buy_Hold` (`13.92x`)!
  - `$50M`–`$250M`: drops to `8.75x`–`4.88x` as participation caps throttle fills. Realistic BTC capacity sits around **`$10M–$20M`**.
- **Cross-Asset Capacity by Liquidity Tier (`$10k` $\to$ `$10M`):**
  - **Equities / ETFs / Gold ($N=13$):** virtually unaffected up to `$10M` (`2.68x -> 2.56x` GeoMean, `+2.7 bps`).
  - **Major Crypto ($N=9$):** solid through `$1M` (`24.29x -> 19.54x`), tapering to `14.38x` at `$10M`.
  - **Illiquid Memes / Web3 / CS2 Skins ($N=27$):** slippage jumps from `+16.9 bps` (`$10k`) to **`+40.3 bps` (`$10M`)**, compressing median return to **`1.01x`**. Small illiquid markets strictly suit `$10k–$100k` accounts.
- **Execution Speed (`Runtime Benchmark`):** Post-JIT single-thread CPU processes all **974,857 BTC 5m bars in `2.292s`**, **3,391 resampled 1D BTC bars in `0.205s`** (`24.92x` / Sharpe `1.15` vs. `DMN_LSTM19` `2.16x` / `0.42` in `0.376s`), and all **49 daily assets in `5.299s` (`108.2 ms/asset`)**—`28.7%` faster than rolling PyTorch `DMN_LSTM19` (`7.428s`, `151.6 ms/asset`) and comparable to causal `HMM_Regime20` (`4.303s`).

---

## 6. Reproducing Everything Locally

```powershell
# Verify all Lean 4 formal proofs (0 sorry)
lean proofs/BEDROCK.lean

# Run continuity & engine test suites
python verify_warm_start_continuity.py
python tests/test_bedrock_dca.py
python -m unittest discover -s tests -v

# Run SOTA baselines, statistical tests, and ADV capacity/runtime benchmarks
python run_sota_benchmarks.py
python run_capacity_and_runtime_audit.py
```

Or launch the interactive Streamlit dashboard ([`bedrock_app.py`](../bedrock_app.py)) across all 49 assets:
```powershell
streamlit run bedrock_app.py
```
