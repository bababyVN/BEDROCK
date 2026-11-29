# BEDROCK: Formalized Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly Allocation

[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-Verified%20(0%20sorry)-2ea44f)](proofs/BEDROCK.lean)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](cvt_hk_engine.py)
[![SOTA Benchmarks](https://img.shields.io/badge/Benchmarks-8%20Published%20SOTA-orange)](sota_baselines.py)

**BEDROCK** is a strictly causal ($\mathcal{F}_{t-1}$), formally verified quantitative portfolio controller designed to compound wealth robustly across opposing market topologies: real history ($P$), inverted bear mirrors ($1/P$), stitched Mountain boom-busts ($P \to 1/P$), and Valley crash-recoveries ($1/P \to P$).

- **Repository:** [https://github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)
- **Paper (Markdown):** [`paper/BEDROCK_Paper.md`](paper/BEDROCK_Paper.md)
- **Paper (LaTeX Manuscript):** [`paper/BEDROCK_Paper.tex`](paper/BEDROCK_Paper.tex)
- **Formal Lean 4 Proofs:** [`proofs/BEDROCK.lean`](proofs/BEDROCK.lean) (`lean.exe proofs/BEDROCK.lean` → exit code `0`, `0 sorry`)
- **Real-Time Wealth & DCA Simulator UI:** [`bedrock_app.py`](bedrock_app.py) (`streamlit run bedrock_app.py`)

---

## Architecture Variants

| Variant | Leverage Limit | Idle Cash Reserve | Description |
| :--- | :---: | :---: | :--- |
| **`BEDROCK`** | `1.00x` (0x Spot) | USD (`4%` APY) | Pure Spot zero-liquidation-ruin architecture (`spot_zero_ruin_pos`). |
| **`BEDROCK MX`** | Up to `1.80x` | USD (`4%` APY) | Adds rate-aware Half-Kelly + `House-Cushion` Turbo with discrete jump cap ($L < 1/\delta_{\max}$). |
| **`BEDROCK Aurum`** | `1.00x` (0x Spot) | Gold (`PAXG`/`GLD`) | Routes idle cash headroom $(1 - w_t)$ into causal Spot Gold governed by BEDROCK. |
| **`BEDROCK MAX`** | Up to `1.80x` | Gold (`PAXG`/`GLD`) | Flagship full-option combining Half-Kelly House-Cushion Turbo + Gold Reserve. |

---

## Key Benchmark Results (Published SOTA Baselines Only)

All baselines (`Buy_Hold`, `GeoGrid_2pct`, `SMA200_Faber`, `TSMOM_MOP12`, `VolManaged_MM17`, `Shannon_50_50`, `EG_Universal98`, `SMA200_1.5x_Lev`) and BEDROCK execute strictly causally under identical fee (`2 bps`), borrow (`5.5%`), cash carry (`4.0%`), and 4-point liquidation checks (daily open-only rebalancing on `1D` bars to prevent phantom intra-bar wick fills).

### 1. BTC-USDT 5-Minute (2017–2026) Across All 4 Topologies
*(From [`paper/results/btc_4topologies_sota_vs_bedrock.csv`](paper/results/btc_4topologies_sota_vs_bedrock.csv))*

| Strategy | $P$ (Real) | $1/P$ (Bear Mirror) | Mountain ($P \to 1/P$) | Valley ($1/P \to P$) | Worst MaxDD% | Liq |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Buy_Hold` | 13.93x | 0.07x | 1.00x | 1.00x | 98.41% | 0 |
| `GeoGrid_2pct` | 6.33x | 0.19x | 0.90x | 3.56x | 95.47% | 0 |
| `SMA200_Faber` | 17.30x | 1.67x | 17.03x | 17.28x | 76.23% | 0 |
| `TSMOM_MOP12` | 11.24x | 3.41x | 33.73x | 48.28x | **35.69%** | 0 |
| `VolManaged_MM17` | 15.32x | 1.63x | 26.51x | 12.21x | 58.62% | 0 |
| `Shannon_50_50` | 8.51x | 0.60x | 5.07x | 5.07x | 73.86% | 0 |
| `EG_Universal98` | 8.22x | 0.60x | 4.69x | 4.69x | 74.40% | 0 |
| `SMA200_1.5x_Lev` | 18.54x | 0.90x | 7.93x | 7.20x | 91.47% | 0 |
| **`BEDROCK`** | **41.32x** | **2.95x** | **148.39x** | **116.65x** | 57.07% | 0 |
| **`BEDROCK MX`** | **52.20x** | **2.95x** | **187.49x** | **116.47x** | 57.07% | 0 |
| **`BEDROCK Aurum`** | **63.03x** | **4.08x** | **226.28x** | **161.07x** | 52.95% | 0 |
| **`BEDROCK MAX`** | **79.56x** | **4.08x** | **285.64x** | **160.81x** | 52.95% | 0 |

### 2. Aggregate Across 49 Real Assets x 4 Topologies (196 Causal Benchmarks)
*(From [`paper/results/assets_all49_sota_summary.csv`](paper/results/assets_all49_sota_summary.csv))*

| Strategy | $P$ GeoMean | $1/P$ GeoMean | Mtn GeoMean | Val GeoMean | Total Liq (/196) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Buy_Hold` | 1.53x | 0.65x | 0.97x | 1.00x | 0 |
| `SMA200_Faber` | 1.97x | 1.43x | 4.27x | 4.56x | 0 |
| `TSMOM_MOP12` | 2.90x | 2.61x | 7.83x | 8.91x | 0 |
| `VolManaged_MM17` | 2.81x | **3.82x** | 9.67x | 10.56x | 0 |
| `Shannon_50_50` | 4.82x | 3.16x | 15.20x | 15.21x | 0 |
| `EG_Universal98` | 4.78x | 3.13x | 14.22x | 14.03x | 0 |
| `SMA200_1.5x_Lev` | 0.09x | 0.20x | 0.05x | 0.05x | **28** |
| **`BEDROCK`** | **5.18x** | 2.74x | 14.64x | 14.78x | **0** |
| **`BEDROCK MX`** | **5.31x** | 2.74x | 15.06x | 15.11x | **0** |
| **`BEDROCK Aurum`** | **7.05x** | 3.40x | **20.26x** | **18.94x** | **0** |
| **`BEDROCK MAX`** | **7.22x** | 3.41x | **20.83x** | **19.36x** | **0** |

---

## Repository Structure

```
.
├── cvt_hk_engine.py                     # Core Numba BEDROCK signal & simulation engine
├── sota_baselines.py                    # Published SOTA baselines (Faber, TSMOM, VolManaged, Shannon, EG, 1.5x Lev)
├── grid_engine.py                       # Geometric Market-Making Grid baseline engine
├── market_utils.py                      # OHLCV ingestion, inversion (1/P), Mountain/Valley stitching, statistics
├── asset_universe.py                    # 49+ asset loader for interactive dashboard
├── data_loader.py                       # Binance Vision 5m downloader
├── bedrock_app.py                       # Interactive Streamlit Real-Time Wealth & DCA Simulator
├── proofs/BEDROCK.lean                  # Machine-checked Lean 4 formal theorems (0 sorry)
├── paper/
│   ├── BEDROCK_Paper.md                 # Full academic paper (Markdown + LaTeX math)
│   ├── BEDROCK_Paper.tex                 # Compile-ready LaTeX paper manuscript
│   └── results/                         # Verified CSV tables (SOTA vs BEDROCK, Stress, 20y Monte Carlo)
├── run_sota_benchmarks.py               # Reproduces BTC 5m & 49-Asset 4-Topology SOTA tables
├── run_latency_slippage_stress.py       # Execution latency (+1h/+1D/+3D) & fee (2-100 bps) stress tests
├── run_leland_band_test.py              # Leland-Whalley-Wilmott fee-band ablation
├── run_short_horizon_coldstart_audit.py # 1-3 month cold-start vs warm-start audit
├── run_future_20yr_mc_test.py           # 300-world (2026-2046) Monte Carlo future stress test
├── verify_cvt_hk.py                     # Multi-asset Spot / MX / Aurum verification
├── verify_warm_start_continuity.py      # Bit-exact warm-start continuity check (0.0e+00 delta)
└── tests/
    ├── test_bedrock_dca.py              # DCA engine & Streamlit UI smoke tests
    └── test_grid_engine.py              # Unit tests for baseline geometric grid engine
```

---

## Reproduction & Verification

```powershell
# 1. Verify Lean 4 Formal Proofs (requires Lean 4 toolchain)
lean proofs/BEDROCK.lean

# 2. Run Unit, Warm-Start, and Streamlit UI Tests
python verify_warm_start_continuity.py
python tests/test_bedrock_dca.py
python tests/test_grid_engine.py

# 3. Reproduce SOTA vs BEDROCK Benchmarks (writes paper/results/*.csv)
python run_sota_benchmarks.py
python run_latency_slippage_stress.py
python run_future_20yr_mc_test.py

# 4. Launch Real-Time Wealth & DCA Simulator UI
streamlit run bedrock_app.py
```
