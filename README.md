# BEDROCK

**Author:** Le Quang Huy (`lequanghuy564738@gmail.com`) | **ORCID:** [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664)  
**Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly** — a formally verified spot-safe capital allocation architecture paired with a four-topology ($P$, $1/P$, Mountain, Valley), zero-cash-APY, econometric benchmark across **11 baselines (1966–2020)** including modern Online Newton Step (`ONS_OLPS06`), causal Markov `HMM_Regime20`, and PyTorch Sharpe-loss `DMN_LSTM19`.

- **Research Paper (LaTeX / PDF / Markdown):**
  - 2-Column Conference LaTeX: [`paper/BEDROCK_Paper.tex`](paper/BEDROCK_Paper.tex)
  - Compiled PDF: [`paper/BEDROCK_Paper.pdf`](paper/BEDROCK_Paper.pdf)
  - Full Technical Markdown: [`paper/BEDROCK_Paper.md`](paper/BEDROCK_Paper.md)
  - **Reader-Friendly Explainer Guide (Plain-English Intuition & Honest Boundaries):** [`docs/BEDROCK_Explained.md`](docs/BEDROCK_Explained.md)
- **Lean 4 Formal Safety Proofs (`0 sorry`):** [`proofs/BEDROCK.lean`](proofs/BEDROCK.lean) — proves `[0, 1]` spot bounds, zero ruin under finite fees, Lipschitz-2 smooth ramp gates, asymmetric trend exit, shock leverage ceilings, and exact zero-drift round-trip/OU failure conditions.
- **Econometric & Capacity Audits:** [`stat_tests.py`](stat_tests.py) (Ledoit–Wolf, PSR/DSR, Hansen SPA) & [`run_capacity_and_runtime_audit.py`](run_capacity_and_runtime_audit.py) (Square-Root ADV Market Impact + Compute Budget).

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
| **Liquidity Capacity (`ADV` Sqrt Impact, `0%` APY)** | **15.36x @ `$10M` BTC** (`+8.75 bps`) · **2.01x Med** All-49 @ `$10M` | Beats `Buy_Hold` (`13.92x`) up to `$10M` on BTC; Equities/ETF (`2.68x->2.56x`) scale cleanly, while illiquid Meme/CS2 fall to `1.01x` Med (`+40.3 bps`). |
| **Compute Budget (Post-JIT Single-Thread)** | **2.292s** (BTC 5m) · **0.205s** (BTC 1D: `24.92x` vs `DMN` `2.16x`) · **5.299s** (All-49) | `28.7%` faster than rolling PyTorch `DMN_LSTM19` on All-49 (`7.428s`, `151.6 ms/asset`; BTC 1D `0.376s`) and comparable to causal `HMM_Regime20` (`4.303s`). |

---

## Reproducing Benchmarks & Verification

```powershell
# 1. Verify Lean 4 formal safety & algebraic proofs
lean proofs/BEDROCK.lean

# 2. Run causal engine & DCA verification tests
python verify_warm_start_continuity.py
python -m unittest discover -s tests -v

# 3. Reproduce SOTA (Classical + OLPS/HMM/DMN-LSTM) & Statistical Significance CSVs
python run_sota_benchmarks.py

# 4. Reproduce component ablation, 4-era chronological split & 20-year Monte Carlo
python run_ablation_and_4era_audit.py
python run_future_20yr_mc_test.py

# 5. Reproduce compute runtime, 1D parity, & square-root ADV capacity audit
python run_capacity_and_runtime_audit.py

# 6. Regenerate publication PNG/PDF figures
python generate_paper_figures.py
```

### Interactive Live Replay App
Launch the local Streamlit Live Replay & Multi-Asset Allocator UI ([`bedrock_app.py`](bedrock_app.py)) to inspect causal walk-forward simulations across all 49 assets:
```powershell
streamlit run bedrock_app.py
```
