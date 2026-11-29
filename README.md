# BEDROCK — Quantitative Trading Strategy & Formal Lean 4 Verification Suite

**BEDROCK** (*Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly*) is a strictly causal, zero-ruin-proven multi-asset systematic strategy engine backed by **18 machine-verified Lean 4.36.0 theorems** (`0` errors, `0` warnings, `0 sorry`) and evaluated across **49 real assets × 4 path topologies (`P`, `1/P`, `P -> 1/P`, `1/P -> P` = 196 benchmarks)** plus **300 unseen 20-year synthetic future worlds (`2026–2046`)**.

---

## Strategy Lineup (`cvt_hk_engine.py`)

| Variant | Leverage | Reserve Asset | Primary Use Case | BTC 4-Topo GeoMean | 49-Asset `P -> 1/P` / `1/P -> P` |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`BEDROCK`** | `0x` Spot | Cash (`4%/yr`) | Pure single-asset, unconditional zero liquidation | `38.12x` | `60.96x` / `65.50x` |
| **`BEDROCK MX`** | Smart `<= 1.80x` | Cash (`4%/yr`) | Rate-aware Half-Kelly + 60d House-Cushion Turbo | `42.83x` | `62.13x` / `66.49x` |
| **`BEDROCK Aurum`** | `0x` Spot | Gold (`PAXG/GLD`) | Maximum risk-adjusted robustness across all 49 assets | `55.32x` | `76.47x` (`0/49` lose) / `72.48x` (`0/49` lose) |
| **`BEDROCK MAX`** | Smart `<= 1.80x` | Gold (`PAXG/GLD`) | **Flagship Full Option** (#1 on BTC 4-Topo & 49-Asset) | **`62.13x`** | **`77.87x`** (`0/49` lose) / **`73.58x`** (`0/49` lose) |

---

## Repository Map

- **Formal Mathematics (Lean 4.36.0):** [proofs/BEDROCK.lean](proofs/BEDROCK.lean) — All 18 machine-verified theorems (`Zero-Ruin`, `Drawdown Convexity`, `Half-Kelly & Carry Bounds`, `Discrete Jump Survival`, `Mortgage LTV`, `Shannon-Fernholz 1/P Duality`, `Cubic-Hermite Lipschitz-2`, `Mountain vs Valley Duality`, `Zero-Drift Round-Trip & Regime-Spread`).
- **Research Paper (Full Hand Proofs + Empirical Evals):** [paper/BEDROCK_Paper.md](paper/BEDROCK_Paper.md)
- **Generated Result Datasets (`CSV`):**
  - [paper/results/btc_4topologies_showdown.csv](paper/results/btc_4topologies_showdown.csv)
  - [paper/results/assets_49_all_4topologies.csv](paper/results/assets_49_all_4topologies.csv)
  - [paper/results/assets_all49_grand_summary.csv](paper/results/assets_all49_grand_summary.csv)
  - [paper/results/latency_slippage_stress_btc5m.csv](paper/results/latency_slippage_stress_btc5m.csv)
  - [paper/results/future_20yr_montecarlo_summary.csv](paper/results/future_20yr_montecarlo_summary.csv)
- **Production Engine:** [cvt_hk_engine.py](cvt_hk_engine.py) (`BedrockConfig`, `run_bedrock_backtest`, `run_bedrock_rs_backtest`, `compute_live_allocation`, `trade_start` bit-exact warm-start, Leland fee band + Extreme-Tax Macro Gate).
- **Verification & Benchmark Scripts:**
  - [verify_cvt_hk.py](verify_cvt_hk.py) — Strict `.shift(1)` zero-lookahead check (`diff = 0.0`), `[0, 1]` bounds, 4-variant benchmark, live readout.
  - [verify_warm_start_continuity.py](verify_warm_start_continuity.py) — Proves `trade_start` warm-start continuity (`0.0e+00` weight delta over `411,248` 5m bars).
  - [run_bedrock_vs_all_btc_4topos.py](run_bedrock_vs_all_btc_4topos.py) — 15-method BTC 5m showdown across `P`, `1/P`, `P -> 1/P`, `1/P -> P`.
  - [run_bedrock_10assets_4topos.py](run_bedrock_10assets_4topos.py) — 10 representative asset classes (`Au`, `Ag`, `DOGE`, `PEPE`, `ETH`, `SOL`, `NVDA`, `TSLA`, `RIOT`, `SPY`) + 49-asset summary.
  - [run_latency_slippage_stress.py](run_latency_slippage_stress.py) & [run_leland_band_test.py](run_leland_band_test.py) — Delay (`+1h..+7D`), slippage (`10..100 bps`), and Steam CS2 15% tax testing.
  - [run_future_20yr_mc_test.py](run_future_20yr_mc_test.py) — 300 unseen 20-year Monte Carlo futures (`2026–2046`).

---

## Quick Reproduction

```powershell
# 1. Machine-verify all Lean 4 theorems (0 errors, 0 sorry)
lean proofs/BEDROCK.lean

# 2. Verify zero-lookahead causality, invariants, and 4 BEDROCK production variants
python verify_cvt_hk.py

# 3. Verify bit-exact trade_start continuous warm-start
python verify_warm_start_continuity.py

# 4. Run full paper comparisons & regenerate all CSVs in paper/results/
python paper/build_results_csvs.py
```

---

## Publishing to GitHub

This workspace is initialized as a clean local Git repository (with large `data/*.parquet` caches excluded via `.gitignore`). To publish online and activate remote GitHub URLs in documentation:

```powershell
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
