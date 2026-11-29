# BEDROCK: Formalized Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly Allocation

[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-Safety%20Invariants%20(0%20sorry)-2ea44f)](proofs/BEDROCK.lean)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](cvt_hk_engine.py)
[![SOTA Benchmarks](https://img.shields.io/badge/Benchmarks-8%20SOTA%20%2B%20Gold%20Overlays-orange)](sota_baselines.py)

**BEDROCK** is a strictly causal ($\mathcal{F}_{t-1}$) quantitative portfolio controller designed to compound wealth robustly across opposing market topologies ($P$, $1/P$, Mountain $P \to 1/P$, Valley $1/P \to P$) while exposing its exact mathematical failure boundaries and out-of-sample audits transparently.

- **Repository:** [https://github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)
- **Paper (Markdown):** [`paper/BEDROCK_Paper.md`](paper/BEDROCK_Paper.md)
- **Paper (LaTeX Manuscript):** [`paper/BEDROCK_Paper.tex`](paper/BEDROCK_Paper.tex)
- **Lean 4 Proofs (Safety & Algebraic Invariants):** [`proofs/BEDROCK.lean`](proofs/BEDROCK.lean) (`lean.exe proofs/BEDROCK.lean` → `0`, `0 sorry`)
- **Interactive Real-Time Wealth & DCA Simulator UI:** [`bedrock_app.py`](bedrock_app.py) (`streamlit run bedrock_app.py`)

---

## Benchmarks (Matched Gold Overlays, Realistic Per-Asset Fees `5–250 bps`, Fixed `1.00x` Mountain Stitching)

### 1. BTC-USDT 5-Minute Across All 4 Topologies (`2 bps` maker baseline; see stress CSV for `10–100 bps` & `+1D` delay)
*(From [`paper/results/btc_4topologies_sota_vs_bedrock.csv`](paper/results/btc_4topologies_sota_vs_bedrock.csv))*

| Group | Strategy | $P$ (Real) | $1/P$ (Mirror) | Mtn ($P\!\to\!1/P$) | Val ($1/P\!\to\!P$) | Worst MaxDD% | Liq |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **USD-Cash** | `Buy_Hold` | 13.93x | 0.07x | 1.00x | 1.00x | 98.41% | 0 |
| | `SMA200_Faber` | 17.30x | 1.67x | 17.03x | 17.28x | 76.23% | 0 |
| | `TSMOM_MOP12` | 11.24x | **3.41x** | 33.73x | 48.28x | **35.69%** | 0 |
| | `Shannon_50_50` | 8.51x | 0.60x | 5.07x | 5.07x | 73.86% | 0 |
| | **`BEDROCK`** | **41.32x** | 2.95x | **148.39x** | **116.65x** | 57.07% | 0 |
| | **`BEDROCK_MX`** | **52.20x** | 2.95x | **187.49x** | **116.47x** | 57.07% | 0 |
| **+ Gold (`PAXG`)** | `SMA200_Faber_Au` | 19.59x | 2.01x | 19.29x | 20.79x | 76.23% | 0 |
| | `TSMOM_MOP12_Au` | 13.88x | **4.62x** | 41.67x | 65.32x | **35.69%** | 0 |
| | `Shannon_50_50_Au` | 10.22x | 0.76x | 5.11x | 5.28x | 77.75% | 0 |
| | **`BEDROCK_Aurum`** | **63.03x** | 4.08x | **226.28x** | **161.07x** | 52.95% | 0 |
| | **`BEDROCK_MAX`** | **79.56x** | 4.08x | **285.64x** | **160.81x** | 52.95% | 0 |

### 2. Aggregate Across 49 Assets (`196` Runs @ `5–250 bps` Realistic Fees)
*(From [`paper/results/assets_all49_sota_summary.csv`](paper/results/assets_all49_sota_summary.csv))*

| Strategy | $P$ GeoMean (Median) | $1/P$ GeoMean (Median) | Mtn GeoMean (Median) | Val GeoMean (Median) | Total Liq (/196) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Buy_Hold` | 1.53x (1.85x) | 0.65x (0.54x) | 1.00x (1.00x) | 1.00x (1.00x) | 0 |
| `TSMOM_MOP12` | 2.00x (2.42x) | 1.81x (**1.85x**) | 3.77x (5.25x) | 4.28x (6.89x) | 0 |
| `Shannon_50_50` | **4.68x** (3.02x) | **3.06x** (1.83x) | **14.34x** (5.84x) | **14.33x** (5.84x) | 0 |
| `SMA200_1.5x_Lev` | 0.06x (0.45x) | 0.11x (0.50x) | 0.02x (0.29x) | 0.02x (0.42x) | **29** |
| **`BEDROCK`** | 4.12x (**3.72x**) | 2.08x (1.81x) | 9.21x (**6.71x**) | 8.83x (**7.05x**) | **0** |
| `Shannon_50_50_Au` | **5.56x** (3.65x) | **3.73x** (**2.22x**) | **14.42x** (6.07x) | **14.85x** (6.52x) | 0 |
| **`BEDROCK_Aurum`** | 4.53x (**4.54x**) | 2.09x (1.95x) | 10.09x (**8.83x**) | 8.94x (**7.14x**) | **0** |

### 3. Stress, Walk-Forward (`2022–2026`), ±20% Parameter Plateau, & 0% APY Monte Carlo
- **Execution Stress ([`latency_slippage_stress_btc5m.csv`](paper/results/latency_slippage_stress_btc5m.csv)):** `34.16x` @ `10 bps` (`0` lag), `21.25x` @ `30 bps` (`0` lag), `16.30x` (`19.60x` MX) under **`+1` day (`288` bars) lag + `30 bps` fees**.
- **±20% Joint Parameter Perturbation ([`parameter_sensitivity_btc5m.csv`](paper/results/parameter_sensitivity_btc5m.csv)):** Scrambling all 10 constants simultaneously across 20 random draws produces **`37.03x–42.40x`** (median `39.37x`) @ `2 bps` and **`30.75x–35.62x`** (median `32.54x`) @ `10 bps`.
- **Walk-Forward `2022–2026` ([`walkforward_split_audit.csv`](paper/results/walkforward_split_audit.csv)):** `BTC 5m` `1.96x` (`2.16x` MX, DD `29.1%` vs. Hold `1.28x` at DD `67.6%`), `#1` on `ETH 1D` (`1.51x` vs. Hold `0.45x`) and `DOGE 1D` (`2.82x` @ `25 bps` vs. Hold `0.33x`).
- **20-Year MC @ `0%` Cash APY ([`future_20yr_montecarlo_summary.csv`](paper/results/future_20yr_montecarlo_summary.csv)):** `ZeroDrift_RW` `1.50x` (`Shannon 2.71x`, `Hold 1.11x`), `Shuffled_Bootstrap` `99.13x` (`Shannon 58.38x`), `Lost_Decade_Bear` `0.47x` (`Cash 1.00x`), `Flat_OU_Chop` `0.08x` (`Shannon 2.04x`).

---

## Reproduction & Verification

```powershell
lean proofs/BEDROCK.lean
python verify_warm_start_continuity.py
python tests/test_bedrock_dca.py
python tests/test_grid_engine.py
python run_sota_benchmarks.py
python run_sensitivity_and_walkforward.py
python run_latency_slippage_stress.py
python run_future_20yr_mc_test.py
streamlit run bedrock_app.py
```
