"""BEDROCK Interactive Wealth Simulator & Realtime DCA Playback UI.

Visualizes daily wealth progression for Initial Deposit + Monthly Earnings DCA
across 69+ curated assets (plus live custom Yahoo ticker downloads) and 4 BEDROCK variants:
  - BEDROCK (0x Spot)
  - BEDROCK MX (Half-Kelly Cushion <= 1.80x)
  - BEDROCK Aurum (0x Spot + Gold Reserve)
  - BEDROCK MAX (Flagship: Turbo + Gold Reserve)
"""

from __future__ import annotations

import time
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from asset_universe import CURATED_CATALOG, fetch_custom_yahoo, load_asset_ohlcv
from cvt_hk_engine import BedrockConfig, run_bedrock_dca_backtest
from run_all_mirrors_unified import stitch_mirror
from run_mountain_vs_valley_all49 import make_valley_mirror
from run_symmetry_audit import invert_ohlcv

st.set_page_config(
    page_title="BEDROCK Wealth Simulator — Realtime DCA & Regime Engine",
    page_icon="🪨",
    layout="wide",
)


@st.cache_data(show_spinner="Loading market data...")
def cached_load_asset(key_or_ticker: str, is_custom: bool) -> tuple[pd.DataFrame | None, float, float, str]:
    if is_custom:
        return fetch_custom_yahoo(key_or_ticker, "10y")
    return load_asset_ohlcv(key_or_ticker, prefer_daily=True)


@st.cache_data(show_spinner="Running BEDROCK DCA simulation...")
def cached_run_dca(
    asset_key: str,
    is_custom: bool,
    reserve_key: str,
    topology: str,
    start_str: str,
    end_str: str,
    initial_cap: float,
    monthly_dep: float,
    cadence: str,
    fee_rate: float,
    cash_apy: float,
    borrow_apy: float,
    staking_apy: float,
    warm_start: bool,
    adaptive_horizon: bool,
    max_leverage: float,
    selected_variants: tuple[str, ...],
) -> tuple[dict[str, dict], pd.DataFrame | None]:
    df_raw, tdy, _, _ = cached_load_asset(asset_key, is_custom)
    df_gold, g_tdy, _, _ = cached_load_asset(reserve_key, False)
    if df_raw is None or df_raw.empty:
        return {}, None

    end_ts = pd.Timestamp(end_str, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
    df_p = df_raw[df_raw["timestamp"] <= end_ts].reset_index(drop=True)
    if len(df_p) < 10:
        return {}, None

    if topology == "1/P Mirror":
        df_p = invert_ohlcv(df_p)
    elif topology == "Mountain (P -> 1/P)":
        df_p = stitch_mirror(df_p)
    elif topology == "Valley (1/P -> P)":
        df_p = make_valley_mirror(df_p)

    # If user picked a Start Date before/after data bounds, clamp safely
    start_ts = pd.Timestamp(start_str, tz="UTC")
    if start_ts < df_p["timestamp"].iloc[0]:
        start_ts = df_p["timestamp"].iloc[0]
    if start_ts >= df_p["timestamp"].iloc[-1]:
        start_ts = df_p["timestamp"].iloc[max(0, len(df_p) - 30)]

    if not warm_start:
        df_p = df_p[df_p["timestamp"] >= start_ts].reset_index(drop=True)
        trade_start_arg = None
    else:
        trade_start_arg = start_ts

    variant_flags = {
        "BEDROCK": (False, False),
        "BEDROCK MX": (True, False),
        "BEDROCK Aurum": (False, True),
        "BEDROCK MAX": (True, True),
    }

    runs: dict[str, dict] = {}
    for vname in selected_variants:
        turbo, res_au = variant_flags[vname]
        cfg = BedrockConfig(
            enable_turbo=turbo,
            enable_reserve_gold=res_au,
            adaptive_horizon=adaptive_horizon,
            enable_1h_osc=False,
            max_leverage=max_leverage,
            staking_apy=staking_apy,
            cash_earn_apy=cash_apy,
            borrow_apy=borrow_apy,
            fee_rate=fee_rate,
            trading_days_yr=tdy,
            candles_per_day=1.0,
        )
        runs[vname] = run_bedrock_dca_backtest(
            df_p,
            cfg,
            initial_capital=initial_cap,
            monthly_deposit=monthly_dep,
            cadence=cadence,
            trade_start=trade_start_arg,
            reserve_df=df_gold if res_au else None,
            reserve_trading_days_yr=g_tdy,
        )
    return runs, df_p


def _fmt_usd(v: float) -> str:
    if abs(v) >= 1_000_000_000:
        return f"${v / 1_000_000_000:,.2f}B"
    if abs(v) >= 1_000_000:
        return f"${v / 1_000_000:,.2f}M"
    return f"${v:,.0f}"


def _render_dashboard_at_step(
    runs: dict[str, dict],
    focus_variant: str,
    step_idx: int,
    asset_label: str,
    log_scale: bool,
) -> None:
    res = runs[focus_variant]
    led: pd.DataFrame = res["ledger"]
    idx = max(0, min(step_idx, len(led) - 1))
    row = led.iloc[idx]
    sub = led.iloc[: idx + 1]

    cur_date = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d")
    regime_badge = {
        "TURBO": "🚀 TURBO (Half-Kelly)",
        "LAMINAR_BULL": "🟢 LAMINAR BULL",
        "CHOP_SHANNON": "🟡 CHOP / SHANNON",
        "BEAR": "🛡️ BEAR SHIELD (Cash/Gold)",
    }.get(str(row["regime"]), str(row["regime"]))

    st.markdown(
        f"### 📅 **{cur_date}** &nbsp;|&nbsp; **{asset_label}**: `${row['close']:,.4f}` &nbsp;|&nbsp; "
        f"Regime: **{regime_badge}** &nbsp;|&nbsp; Alloc: `{row['w_primary']*100:.0f}%` Asset · `{row['w_gold']*100:.0f}%` Aurum · `{row['w_cash']*100:.0f}%` Cash"
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    dep_now = float(row["deposited_cum"])
    eq_now = float(row["equity"])
    hold_now = float(row["hold_equity"])
    profit_now = float(row["net_profit"])
    moic_now = float(row["moic"])
    vs_init = float(row["vs_initial_x"])
    alpha_usd = eq_now - hold_now

    c1.metric(f"{focus_variant} Equity", _fmt_usd(eq_now), f"{profit_now:+,.0f} profit")
    c2.metric("Multiples", f"{vs_init:,.2f}x init", f"{moic_now:.2f}x on total cash in")
    c3.metric("Total Cash Deposited", _fmt_usd(dep_now), f"Init {_fmt_usd(res['initial_capital'])}")
    c4.metric("DCA Buy & Hold", _fmt_usd(hold_now), f"{float(row['hold_moic']):.2f}x MOIC")
    c5.metric(f"{focus_variant} vs Hold", f"{alpha_usd:+,.0f}", "Outperforming" if alpha_usd >= 0 else "Trailing")
    c6.metric("Max DD (to date)", f"{float(sub['dd_pct'].max()):.1f}%", f"Hold DD: {float(sub['hold_dd_pct'].max()):.1f}%")

    # Prepare downsampled chart data for crisp rendering
    stride = max(1, len(sub) // 600)
    idx_keep = np.unique(np.append(np.arange(0, len(sub), stride), len(sub) - 1))

    chart_frames = []
    # Base curves: Total Deposited + Hold
    ts_vals = pd.to_datetime(led["timestamp"].iloc[idx_keep]).dt.tz_localize(None)
    chart_frames.append(pd.DataFrame({"Date": ts_vals, "Series": "0. Total Deposited ($)", "Equity": led["deposited_cum"].iloc[idx_keep].to_numpy()}))
    chart_frames.append(pd.DataFrame({"Date": ts_vals, "Series": "1. DCA Buy & Hold", "Equity": led["hold_equity"].iloc[idx_keep].to_numpy()}))

    for vname, rdict in runs.items():
        vled = rdict["ledger"]
        chart_frames.append(
            pd.DataFrame(
                {
                    "Date": ts_vals,
                    "Series": vname,
                    "Equity": vled["equity"].iloc[idx_keep].to_numpy(),
                }
            )
        )
    cdf = pd.concat(chart_frames, ignore_index=True)

    y_scale = alt.Scale(type="log") if log_scale else alt.Scale(zero=False)
    eq_chart = (
        alt.Chart(cdf)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("Date:T", title="Date"),
            y=alt.Y("Equity:Q", title="Portfolio Value (USD)", scale=y_scale),
            color=alt.Color("Series:N", legend=alt.Legend(orient="top")),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Equity:Q", format="$,.0f")],
        )
        .properties(height=390)
        .interactive()
    )
    st.altair_chart(eq_chart, width="stretch")

    # Allocation + Drawdown twin charts
    col_l, col_r = st.columns(2)
    with col_l:
        alloc_df = pd.DataFrame(
            {
                "Date": ts_vals,
                "Primary Weight": np.minimum(1.8, sub["w_primary"].iloc[idx_keep].to_numpy()),
                "Aurum Gold": sub["w_gold"].iloc[idx_keep].to_numpy(),
                "Cash USD": sub["w_cash"].iloc[idx_keep].to_numpy(),
            }
        ).melt("Date", var_name="Bucket", value_name="Weight")
        alloc_chart = (
            alt.Chart(alloc_df)
            .mark_line(strokeWidth=1.8)
            .encode(
                x="Date:T",
                y=alt.Y("Weight:Q", title="Portfolio Weight (1.0 = 100%, >1.0 = Turbo)"),
                color="Bucket:N",
                tooltip=["Date:T", "Bucket:N", alt.Tooltip("Weight:Q", format=".2f")],
            )
            .properties(height=250, title=f"{focus_variant} Dynamic Capital Allocation")
        )
        st.altair_chart(alloc_chart, width="stretch")

    with col_r:
        dd_df = pd.DataFrame(
            {
                "Date": ts_vals,
                f"{focus_variant} DD%": -sub["dd_pct"].iloc[idx_keep].to_numpy(),
                "DCA Hold DD%": -sub["hold_dd_pct"].iloc[idx_keep].to_numpy(),
            }
        ).melt("Date", var_name="Curve", value_name="Drawdown%")
        dd_chart = (
            alt.Chart(dd_df)
            .mark_line(strokeWidth=1.8)
            .encode(
                x="Date:T",
                y=alt.Y("Drawdown%:Q", title="Drawdown (%)"),
                color="Curve:N",
                tooltip=["Date:T", "Curve:N", alt.Tooltip("Drawdown%:Q", format=".1f")],
            )
            .properties(height=250, title="Drawdown Shield Comparison")
        )
        st.altair_chart(dd_chart, width="stretch")


def main() -> None:
    st.title("🪨 BEDROCK Realtime DCA & Wealth Builder Simulator")
    st.caption(
        "Bayesian Equilibrium · Dynamic-Regime · Oscillation-Harvesting · Cost-Aware Kelly  |  "
        "Strict F_{t-1} causal signals · Bit-exact Warm-Start · Zero-Ruin Verified in Lean 4"
    )

    with st.sidebar:
        st.header("1. Asset Universe (69+ & Live Custom)")
        cats = ["All (69+)"] + sorted({c[3] for c in CURATED_CATALOG})
        sel_cat = st.selectbox("Category Filter", cats, index=0)
        filtered = [c for c in CURATED_CATALOG if sel_cat == "All (69+)" or c[3] == sel_cat]
        keys = [c[0] for c in filtered]
        default_ix = keys.index("BTC") if "BTC" in keys else 0
        sel_asset = st.selectbox("Select Asset", keys, index=default_ix)
        custom_ticker = st.text_input("Or Enter Custom Yahoo Ticker (optional)", value="", placeholder="e.g. ORCL, SHOP, GC=F, SUI20947-USD")
        use_custom = bool(custom_ticker.strip())
        asset_id = custom_ticker.strip().upper() if use_custom else sel_asset

        reserve_key = st.selectbox("Aurum Gold Reserve Venue", ["PAXG (Gold 24/7)", "GLD (Gold ETF)"], index=0)
        topology = st.selectbox("Market Topology", ["P (Real Market)", "1/P Mirror", "Mountain (P -> 1/P)", "Valley (1/P -> P)"], index=0)

        st.header("2. Deposit & Monthly Salary Plan")
        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if "start_d" not in st.session_state:
            st.session_state["start_d"] = date(2020, 1, 1)
        if preset_col1.button("2018"):
            st.session_state["start_d"] = date(2018, 1, 1)
        if preset_col2.button("2020"):
            st.session_state["start_d"] = date(2020, 1, 1)
        if preset_col3.button("2026-01-01"):
            st.session_state["start_d"] = date(2026, 1, 1)

        df_probe, _, def_stk, _ = cached_load_asset(asset_id, use_custom)
        if df_probe is not None and not df_probe.empty:
            min_d = pd.Timestamp(df_probe["timestamp"].min()).date()
            max_d = pd.Timestamp(df_probe["timestamp"].max()).date()
        else:
            min_d, max_d = date(2016, 1, 1), date.today()

        start_d = st.date_input("Start Deposit Date", value=max(min_d, min(st.session_state["start_d"], max_d)), min_value=min_d, max_value=max_d)
        end_d = st.date_input("End Date", value=max_d, min_value=start_d, max_value=max_d)

        initial_cap = float(st.number_input("Initial Deposit ($)", min_value=100.0, max_value=100_000_000.0, value=10_000.0, step=1_000.0))
        monthly_dep = float(st.number_input("Monthly Earning Invested ($/period)", min_value=0.0, max_value=10_000_000.0, value=10_000.0, step=1_000.0))
        cadence = st.selectbox("Deposit Cadence", ["monthly", "biweekly", "weekly", "none"], index=0)

        st.header("3. BEDROCK Modes & Mechanics")
        selected_variants = tuple(
            st.multiselect(
                "Compare Variants",
                ["BEDROCK", "BEDROCK MX", "BEDROCK Aurum", "BEDROCK MAX"],
                default=["BEDROCK", "BEDROCK Aurum", "BEDROCK MAX"],
            )
        )
        warm_start = st.checkbox("Warm-Start Trend from Prior History", value=True, help="Zero cold-start mismatch: pre-warms Kalman, BOCPD, IR & Schmitt on prior bars.")
        adaptive_horizon = st.checkbox("Adaptive Horizon {5..360d} (Short/New Listings)", value=False)
        max_leverage = float(st.slider("MX / MAX Ceiling Leverage", min_value=1.10, max_value=2.00, value=1.80, step=0.05))
        fee_bps = float(st.select_slider("Fee + Slippage per Trade (bps)", options=[2, 5, 10, 30, 50, 100, 750], value=2))
        cash_apy = float(st.slider("Idle Cash APY (%)", min_value=0.0, max_value=8.0, value=4.0, step=0.5)) / 100.0
        borrow_apy = float(st.slider("Margin Borrow APY (%)", min_value=1.0, max_value=18.0, value=5.5, step=0.5)) / 100.0
        staking_apy = float(st.slider("Asset Staking/Yield APY (%)", min_value=0.0, max_value=15.0, value=round(def_stk * 100.0, 1), step=0.5)) / 100.0
        log_scale = st.checkbox("Log Scale Chart (Y-axis)", value=False)

    if not selected_variants:
        st.warning("Select at least one BEDROCK variant in the sidebar.")
        return
    if df_probe is None or df_probe.empty:
        st.error(f"Could not fetch data for `{asset_id}`. Try another ticker.")
        return

    runs, _ = cached_run_dca(
        asset_id, use_custom, reserve_key, topology,
        start_d.isoformat(), end_d.isoformat(),
        initial_cap, monthly_dep, cadence,
        fee_bps / 10_000.0, cash_apy, borrow_apy, staking_apy,
        warm_start, adaptive_horizon, max_leverage, selected_variants,
    )
    if not runs:
        st.error("Insufficient candles in selected date window.")
        return

    focus_variant = st.selectbox("Primary Spotlight Variant", list(runs.keys()), index=len(runs) - 1)
    led_focus = runs[focus_variant]["ledger"]
    n_days = len(led_focus)

    # Full-horizon comparison table at top
    summary_rows = []
    first_res = next(iter(runs.values()))
    summary_rows.append(
        {
            "Strategy": "DCA Buy & Hold",
            "Deposited ($)": _fmt_usd(first_res["total_deposited"]),
            "Final Equity ($)": _fmt_usd(first_res["hold_final_equity"]),
            "Net Profit ($)": _fmt_usd(first_res["hold_net_profit"]),
            "MOIC (on Cash In)": f"{first_res['hold_moic']:.2f}x",
            "x Initial": f"{first_res['hold_final_equity'] / max(initial_cap, 1.0):,.2f}x",
            "MaxDD": f"{first_res['hold_max_dd_pct']:.1f}%",
            "Trades": 1,
            "Liq": 0,
        }
    )
    for vname, r in runs.items():
        summary_rows.append(
            {
                "Strategy": vname,
                "Deposited ($)": _fmt_usd(r["total_deposited"]),
                "Final Equity ($)": _fmt_usd(r["final_equity"]),
                "Net Profit ($)": _fmt_usd(r["net_profit"]),
                "MOIC (on Cash In)": f"{r['moic']:.2f}x",
                "x Initial": f"{r['vs_initial_x']:,.2f}x",
                "MaxDD": f"{r['max_dd_pct']:.1f}%",
                "Trades": r["trade_count"],
                "Liq": int(r["liquidated"]),
            }
        )
    st.subheader(f"Final Wealth Scorecard — {asset_id} ({topology}) | {start_d} -> {end_d}")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    # Realtime Playback Controls
    ctrl1, ctrl2, ctrl3 = st.columns([5, 1.5, 1.5])
    step_default = n_days - 1
    step_idx = ctrl1.slider("Time-Machine Scrubber (Day-by-Day Playback)", min_value=0, max_value=max(0, n_days - 1), value=step_default)
    play_speed = ctrl2.selectbox("Play Speed", ["Fast (30d/step)", "Medium (7d/step)", "Daily (1d/step)"], index=0)
    play_btn = ctrl3.button("▶ Play Realtime Growth", width="stretch")

    stage = st.empty()
    if play_btn and n_days > 2:
        inc = 30 if "Fast" in play_speed else (7 if "Medium" in play_speed else 1)
        frames = list(range(0, n_days - 1, inc)) + [n_days - 1]
        for k in frames:
            with stage.container():
                _render_dashboard_at_step(runs, focus_variant, k, asset_id, log_scale)
            time.sleep(0.05)
    else:
        with stage.container():
            _render_dashboard_at_step(runs, focus_variant, step_idx, asset_id, log_scale)

    with st.expander("Monthly / Daily Ledger & Download CSV"):
        show_df = led_focus.copy()
        show_df["timestamp"] = pd.to_datetime(show_df["timestamp"]).dt.strftime("%Y-%m-%d")
        st.dataframe(show_df.tail(200), width="stretch", hide_index=True)
        st.download_button(
            "Download Full Daily Ledger CSV",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name=f"bedrock_dca_{asset_id}_{start_d}_{end_d}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
