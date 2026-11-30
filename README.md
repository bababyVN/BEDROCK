# BEDROCK

**Author:** Le Quang Huy (`lequanghuy564738@gmail.com`) | **ORCID:** [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664)  
**Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly** — a formally verified spot-safe capital allocation architecture paired with a four-topology ($P$, $1/P$, Mountain, Valley), zero-cash-APY, econometric benchmark across **11 baselines (1966–2020)** including modern Online Newton Step (`ONS_OLPS06`), causal Markov `HMM_Regime20`, and PyTorch Sharpe-loss `DMN_LSTM19`.

- **Research Paper (LaTeX / PDF / Markdown):**
  - 2-Column Conference LaTeX: [`paper/BEDROCK_Paper.tex`](paper/BEDROCK_Paper.tex)
  - Compiled PDF: [`paper/BEDROCK_Paper.pdf`](paper/BEDROCK_Paper.pdf)
  - Synchronized Markdown Report: [`paper/BEDROCK_Paper.md`](paper/BEDROCK_Paper.md)
- **Lean 4 Formal Safety Proofs (`0 sorry`):** [`proofs/BEDROCK.lean`](proofs/BEDROCK.lean) — proves `[0, 1]` spot bounds, zero ruin under finite fees, Lipschitz-2 smooth ramp gates, asymmetric trend exit, shock leverage ceilings, and exact zero-drift round-trip/OU failure conditions.
- **Econometric Significance Tests:** [`stat_tests.py`](stat_tests.py) — Ledoit–Wolf (2008) Studentized Circular Block-Bootstrap Sharpe test, Bailey–López de Prado (2014) PSR/DSR, and Hansen (2005) SPA test.

---

## Canonical Architecture & Key Benchmarks

Based on component ablation ([`run_ablation_and_4era_audit.py`](run_ablation_and_4era_audit.py)), the redundant 1-hour stochastic oscillator (`KERS_1H`) is permanently pruned (`enable_1h_osc = False`), cutting BTC 5m fill count by $25.7\%$ ($4{,}798 \to 3{,}566$) with zero Sharpe loss.

### Headline Verification Summary (`0%` Cash APY & Real Friction)

| Benchmark | Canonical `BEDROCK` (`0%` APY) | Key Comparison & Statistical Significance |
|---|---:|---|
| **BTC 5m (`10 bps` Taker, $P$)** | **27.53x** (CAGR `42.9%`, Sh `1.17`, DD `44.8%`) | vs. `Hold` `13.92x` (DD `84.0%`, LW $p=0.081$), `TSMOM` `8.08x`, `DMN_LSTM19` `2.30x` ($p=0.025$), `ONS_OLPS06` `3.88x` ($p=0.006$); at `4%` APY: **34.12x**, $\text{DSR}=0.970$, SPA $p=1.000$, LW $p=0.045$. |
| **BTC 5m (`10 bps` Taker, `Mtn` / `Val` / `1/P`)** | **64.13x** / **50.81x** / **1.87x** | `Buy_Hold` $= 1.00\times$ / $1.00\times$ / $0.07\times$ (LW $p=0.007$ on Mtn, `DSR=0.943`). |
| **BTC 5m (`30 bps` Heavy Friction, $P$)** | **18.16x** (Sh `1.04`, DD `47.2%`) | `BEDROCK_MX` `21.01x` vs. `Buy_Hold` `13.89x`, `Faber200` `11.67x`. |
| **49 Daily Assets (`5–500 bps`, $P_{\text{Real}}$)** | **2.93x Median** (Geo `3.28x`, Sh **0.69**, `0/196` Liq) | Highest median wealth & Sharpe (`Shannon` Geo `3.92x`, Med `2.57x`; `ONS` Med `2.76x`; `DMN_LSTM19` Med `1.95x`; `1.5x Lev` Liq `28/196` at `0%` APY). |
| **20y Unseen Bootstrap (`De-Meaned`, `0%` APY)** | **19.62x GeoMean** (`Buy_Hold` = `0.99x`) | vs. `Shannon` `12.27x`, `TSMOM` `4.18x`. **Known weakness:** stationary `Flat_OU_Chop` drops to `0.08x` vs. `Shannon` `2.04x`. |

---

## Reproducing Benchmarks & Verification

```powershell
# 1. Verify Lean 4 formal safety & algebraic proofs
lean proofs/BEDROCK.lean

# 2. Run causal engine & DCA verification tests
python verify_warm_start_continuity.py
pytest tests/test_bedrock_dca.py tests/test_grid_engine.py

# 3. Reproduce SOTA (Classical + OLPS/HMM/DMN-LSTM) & Statistical Significance CSVs
python run_sota_benchmarks.py

# 4. Reproduce component ablation, 4-era chronological split & 20-year Monte Carlo
python run_ablation_and_4era_audit.py
python run_future_20yr_mc_test.py

# 5. Regenerate publication PDF & PNG figures
python generate_paper_figures.py
```

### Interactive Live Replay App
Launch the local Web UI (`live_replay_ui/server.py` + `live_replay_ui/index.html`) to test daily DCA / cash-injection simulations across all 49 assets with strict $\mathcal{F}_{t-1}$ causality:
```powershell
python live_replay_ui/server.py
```
