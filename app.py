"""Interactive Streamlit UI for BTC/USDT Spot & Margin Grid Backtest."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import load_or_download_klines
from grid_engine import BacktestResult, GridConfig, WalletBacktestResult, run_backtest, run_wallet_backtest

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"

st.set_page_config(
    page_title="BTC/USDT Grid Backtest & Legit Checker",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_market_data(interval: str, start_ym: str, end_ym: str, force_refresh: bool) -> pd.DataFrame:
    return load_or_download_klines(
        symbol="BTCUSDT",
        interval=interval,
        start_month=start_ym,
        end_month=end_ym,
        cache_dir=DATA_DIR,
        cache_format="parquet",
        force_refresh=force_refresh,
    )


def slice_dates(df: pd.DataFrame, start_d: date, end_d: date) -> pd.DataFrame:
    start_ts = pd.Timestamp(start_d.isoformat(), tz="UTC")
    end_ts = pd.Timestamp(end_d.isoformat(), tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    return df.loc[mask].reset_index(drop=True)


def compute_grid_levels(p_min: float, p_max: float, mode: str, step: float, base_price: float = 1000.0) -> list[float]:
    """Compute all grid price levels inside [p_min, p_max]."""
    if p_min <= 0 or p_max <= p_min:
        return []
    if mode == "arithmetic":
        k_low = int(math.ceil(p_min / step))
        k_high = int(math.floor(p_max / step))
        return [k * step for k in range(k_low, k_high + 1)]
    log_r = math.log(1.0 + step)
    k_low = int(math.ceil(math.log(p_min / base_price) / log_r))
    k_high = int(math.floor(math.log(p_max / base_price) / log_r))
    return [base_price * ((1.0 + step) ** k) for k in range(k_low, k_high + 1)]


def build_price_grid_preview_chart(
    preview_df: pd.DataFrame,
    mode: str,
    step: float,
    log_scale: bool = False,
) -> tuple[alt.Chart, int]:
    """Build interactive Altair BTC price + grid level overlay chart."""
    chart_df = preview_df[["timestamp", "open", "high", "low", "close"]].copy()
    chart_df["timestamp"] = pd.to_datetime(chart_df["timestamp"]).dt.tz_localize(None)
    if len(chart_df) > 1200:
        stride = max(1, len(chart_df) // 1200)
        chart_df = chart_df.iloc[::stride].reset_index(drop=True)

    p_min = float(chart_df["low"].min())
    p_max = float(chart_df["high"].max())
    all_levels = compute_grid_levels(p_min, p_max, mode, step)
    total_levels = len(all_levels)

    # Thin out visual grid lines if there are too many (e.g. $100 step over $100k range)
    if total_levels > 40:
        stride_lvl = math.ceil(total_levels / 40)
        vis_levels = all_levels[::stride_lvl]
    else:
        vis_levels = all_levels

    y_scale = alt.Scale(type="log", zero=False) if log_scale else alt.Scale(zero=False)

    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["timestamp"], empty=False)

    area = (
        alt.Chart(chart_df)
        .mark_area(
            line={"color": "#f7931a", "width": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(247, 147, 26, 0.35)", offset=1),
                    alt.GradientStop(color="rgba(247, 147, 26, 0.02)", offset=0),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("timestamp:T", title="Thời gian"),
            y=alt.Y("close:Q", title="Giá BTC (USDT)", scale=y_scale),
        )
    )

    # Range band (low -> high)
    band = (
        alt.Chart(chart_df)
        .mark_area(opacity=0.12, color="#f7931a")
        .encode(
            x="timestamp:T",
            y=alt.Y("low:Q", scale=y_scale),
            y2="high:Q",
        )
    )

    selectors = (
        alt.Chart(chart_df)
        .mark_point()
        .encode(x="timestamp:T", opacity=alt.value(0))
        .add_params(nearest)
    )

    points = area.mark_point(color="#f7931a", size=60).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    )

    rule = (
        alt.Chart(chart_df)
        .mark_rule(color="#888888", strokeDash=[3, 3])
        .encode(
            x="timestamp:T",
            tooltip=[
                alt.Tooltip("timestamp:T", title="Ngày", format="%Y-%m-%d"),
                alt.Tooltip("open:Q", title="Open ($)", format=",.2f"),
                alt.Tooltip("high:Q", title="High ($)", format=",.2f"),
                alt.Tooltip("low:Q", title="Low ($)", format=",.2f"),
                alt.Tooltip("close:Q", title="Close ($)", format=",.2f"),
            ],
        )
        .transform_filter(nearest)
    )

    layers: list[alt.Chart] = [band, area, selectors, points, rule]

    if vis_levels:
        grid_df = pd.DataFrame({"price": vis_levels})
        grid_rules = (
            alt.Chart(grid_df)
            .mark_rule(color="#3b82f6", opacity=0.32, strokeDash=[4, 4], strokeWidth=1)
            .encode(y=alt.Y("price:Q", scale=y_scale))
        )
        layers.insert(0, grid_rules)

    chart = (
        alt.layer(*layers)
        .properties(height=360, title="Đồ thị Giá BTC thực tế & Các vạch Lưới (Grid Levels) trong khoảng thời gian đã chọn")
        .interactive()
    )
    return chart, total_levels


def _calc_drawdown_series(eq: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(np.maximum(eq, 1e-9))
    return (eq - peak) / peak * 100.0


def build_equity_altair_chart(
    res_fixed: WalletBacktestResult,
    res_comp: WalletBacktestResult,
    target_capital: float,
) -> alt.Chart:
    ts = pd.to_datetime(res_fixed.curve_timestamps).tz_localize(None)
    wide_df = pd.DataFrame(
        {
            "timestamp": ts,
            "Grid Cố định lệnh": res_fixed.curve_equity,
            "Grid Tự tái đầu tư": res_comp.curve_equity,
            "Buy & Hold 1x": res_fixed.curve_bh_equity,
        }
    )
    long_df = wide_df.melt(id_vars=["timestamp"], var_name="Chiến lược", value_name="Tài sản ($)")

    color_scale = alt.Scale(
        domain=["Grid Cố định lệnh", "Grid Tự tái đầu tư", "Buy & Hold 1x"],
        range=["#2563eb", "#16a34a", "#64748b"],
    )

    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("timestamp:T", title="Thời gian"),
            y=alt.Y("Tài sản ($):Q", title="Tài sản ròng (USDT)", scale=alt.Scale(zero=False)),
            color=alt.Color("Chiến lược:N", scale=color_scale),
            strokeDash=alt.condition(
                alt.datum["Chiến lược"] == "Buy & Hold 1x",
                alt.value([6, 4]),
                alt.value([1, 0]),
            ),
        )
    )

    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["timestamp"], empty=False)
    hover_rule = (
        alt.Chart(wide_df)
        .mark_rule(color="#94a3b8", strokeDash=[3, 3])
        .encode(
            x="timestamp:T",
            opacity=alt.condition(nearest, alt.value(0.8), alt.value(0)),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Ngày", format="%Y-%m-%d"),
                alt.Tooltip("Grid Cố định lệnh:Q", title="Grid Cố định ($)", format=",.2f"),
                alt.Tooltip("Grid Tự tái đầu tư:Q", title="Grid Tái đầu tư ($)", format=",.2f"),
                alt.Tooltip("Buy & Hold 1x:Q", title="Buy & Hold 1x ($)", format=",.2f"),
            ],
        )
        .add_params(nearest)
    )

    target_df = pd.DataFrame({"y": [target_capital], "label": [f"Mục tiêu: ${target_capital:,.0f}"]})
    target_rule = (
        alt.Chart(target_df)
        .mark_rule(color="#dc2626", strokeDash=[5, 5], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    init_df = pd.DataFrame({"y": [res_fixed.initial_capital]})
    init_rule = alt.Chart(init_df).mark_rule(color="#9ca3af", strokeWidth=1).encode(y="y:Q")

    return (
        alt.layer(init_rule, target_rule, lines, hover_rule)
        .properties(height=400, title="Tăng trưởng Tài sản Ròng: Grid Cố định vs Tự tái đầu tư vs Buy & Hold")
        .interactive()
    )


def build_drawdown_altair_chart(res_fixed: WalletBacktestResult, res_comp: WalletBacktestResult) -> alt.Chart:
    ts = pd.to_datetime(res_fixed.curve_timestamps).tz_localize(None)
    wide_df = pd.DataFrame(
        {
            "timestamp": ts,
            "Grid Cố định lệnh": _calc_drawdown_series(res_fixed.curve_equity),
            "Grid Tự tái đầu tư": _calc_drawdown_series(res_comp.curve_equity),
            "Buy & Hold 1x": _calc_drawdown_series(res_fixed.curve_bh_equity),
        }
    )
    long_df = wide_df.melt(id_vars=["timestamp"], var_name="Chiến lược", value_name="Drawdown (%)")

    color_scale = alt.Scale(
        domain=["Grid Cố định lệnh", "Grid Tự tái đầu tư", "Buy & Hold 1x"],
        range=["#2563eb", "#16a34a", "#64748b"],
    )

    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("timestamp:T", title="Thời gian"),
            y=alt.Y("Drawdown (%):Q", title="Mức sụt giảm từ đỉnh (%)"),
            color=alt.Color("Chiến lược:N", scale=color_scale),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Ngày", format="%Y-%m-%d"),
                alt.Tooltip("Chiến lược:N"),
                alt.Tooltip("Drawdown (%):Q", format=".2f"),
            ],
        )
    )
    return lines.properties(height=360, title="So sánh mức sụt giảm từ đỉnh (Drawdown %)").interactive()


def build_cashflow_altair_chart(res_main: WalletBacktestResult) -> alt.Chart:
    ts = pd.to_datetime(res_main.curve_timestamps).tz_localize(None)
    wide_df = pd.DataFrame(
        {
            "timestamp": ts,
            "Số dư USDT": res_main.curve_usdt_balance,
            "Giá vốn BTC đang kẹt": res_main.curve_open_cost,
            "Dư nợ vay Margin": res_main.curve_borrowed_usd,
        }
    )
    long_df = wide_df.melt(id_vars=["timestamp"], var_name="Hạng mục", value_name="USD ($)")

    color_scale = alt.Scale(
        domain=["Số dư USDT", "Giá vốn BTC đang kẹt", "Dư nợ vay Margin"],
        range=["#2563eb", "#f59e0b", "#dc2626"],
    )
    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("timestamp:T", title="Thời gian"),
            y=alt.Y("USD ($):Q", title="Giá trị (USDT)"),
            color=alt.Color("Hạng mục:N", scale=color_scale),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Ngày", format="%Y-%m-%d"),
                alt.Tooltip("Hạng mục:N"),
                alt.Tooltip("USD ($):Q", format=",.2f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#6b7280").encode(y="y:Q")
    layers = [zero_rule, lines]

    if res_main.liquidated and res_main.liquidation_timestamp is not None:
        liq_dt = pd.Timestamp(res_main.liquidation_timestamp).tz_localize(None)
        liq_rule = (
            alt.Chart(pd.DataFrame({"x": [liq_dt]}))
            .mark_rule(color="#dc2626", strokeWidth=2, strokeDash=[4, 2])
            .encode(x="x:T")
        )
        layers.append(liq_rule)

    return alt.layer(*layers).properties(height=360, title="Dòng tiền USDT, Vốn kẹt BTC & Nợ vay Margin").interactive()


def build_fees_and_ordersize_charts(
    res_main: WalletBacktestResult,
    res_fixed: WalletBacktestResult,
    res_comp: WalletBacktestResult,
) -> tuple[alt.Chart, alt.Chart]:
    fee_df = pd.DataFrame(
        [
            {"Hạng mục": "Lãi gộp (trước phí)", "USD ($)": res_main.gross_profit, "Nhóm": "Lãi"},
            {"Hạng mục": "Phí Spot (mua+bán)", "USD ($)": -res_main.total_spot_fees, "Nhóm": "Phí Sàn"},
            {"Hạng mục": "Phí lãi Margin", "USD ($)": -res_main.total_margin_interest, "Nhóm": "Phí Sàn"},
            {"Hạng mục": "Lãi ròng cuối kỳ", "USD ($)": res_main.net_pnl, "Nhóm": "Kết quả"},
        ]
    )
    fee_chart = (
        alt.Chart(fee_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Hạng mục:N", sort=None, title=""),
            y=alt.Y("USD ($):Q", title="Giá trị (USDT)"),
            color=alt.Color(
                "Nhóm:N",
                scale=alt.Scale(domain=["Lãi", "Phí Sàn", "Kết quả"], range=["#3b82f6", "#ef4444", "#10b981"]),
            ),
            tooltip=[alt.Tooltip("Hạng mục:N"), alt.Tooltip("USD ($):Q", format=",.2f")],
        )
        .properties(height=320, title="Phân rã Lãi gộp vs Phí trả cho Sàn vs Lãi ròng")
    )

    ts = pd.to_datetime(res_comp.curve_timestamps).tz_localize(None)
    ord_df = pd.DataFrame(
        {
            "timestamp": ts,
            "Size Tự tái đầu tư ($)": res_comp.curve_order_size,
            "Size Cố định ($)": res_fixed.curve_order_size,
        }
    ).melt(id_vars=["timestamp"], var_name="Chế độ", value_name="Size lệnh ($)")

    ord_chart = (
        alt.Chart(ord_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("timestamp:T", title="Thời gian"),
            y=alt.Y("Size lệnh ($):Q", title="Giá trị mỗi lệnh ($)"),
            color=alt.Color(
                "Chế độ:N",
                scale=alt.Scale(domain=["Size Tự tái đầu tư ($)", "Size Cố định ($)"], range=["#16a34a", "#2563eb"]),
            ),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Ngày", format="%Y-%m-%d"),
                alt.Tooltip("Chế độ:N"),
                alt.Tooltip("Size lệnh ($):Q", format=",.2f"),
            ],
        )
        .properties(height=320, title="Biến động Size lệnh mỗi lưới qua thời gian")
        .interactive()
    )
    return fee_chart, ord_chart


def build_legit_verdict(
    initial_cap: float,
    target_cap: float,
    res_fixed: WalletBacktestResult,
    res_comp: WalletBacktestResult,
    res_uncapped: BacktestResult,
    leverage: float,
) -> tuple[str, str, list[str]]:
    """Evaluate whether the initial -> target capital story is legit using backtest data."""
    target_mult = target_cap / initial_cap if initial_cap > 0 else 0.0
    fixed_mult = res_fixed.final_equity / initial_cap
    comp_mult = res_comp.final_equity / initial_cap
    bh_mult = res_fixed.buy_hold_final_equity / initial_cap

    bullets: list[str] = []

    if res_fixed.missed_buys_capital == 0 and not res_fixed.liquidated:
        bullets.append(
            f"**Độ đủ vốn (Chế độ cố định):** Vốn `${initial_cap:,.0f}` **ĐỦ** để khớp toàn bộ lưới "
            f"(vốn Spot tối đa lưới này cần là `${res_fixed.uncapped_spot_capital_needed:,.0f}`)."
        )
    else:
        bullets.append(
            f"**Độ đủ vốn (Chế độ cố định):** Vốn `${initial_cap:,.0f}` **KHÔNG ĐỦ** nếu chạy Spot 1x "
            f"(lưới này cần tới `${res_fixed.uncapped_spot_capital_needed:,.0f}` khi BTC sập sâu). "
            f"Bot bị thiếu sức mua **bỏ lỡ {res_fixed.missed_buys_capital:,} lần khớp lệnh**."
        )

    if leverage > 1.0:
        if res_fixed.liquidated or res_comp.liquidated:
            liq_res = res_comp if res_comp.liquidated else res_fixed
            liq_dt = liq_res.liquidation_timestamp.strftime("%Y-%m-%d %H:%M") if liq_res.liquidation_timestamp else "?"
            bullets.append(
                f"**Cảnh báo cháy Margin ({leverage:.1f}x):** BỊ THANH LÝ vào ngày **{liq_dt} UTC** "
                f"vì Margin Level tụt xuống `{liq_res.min_margin_level:.2f} < 1.10`. "
                f"Tổng lãi vay Margin trước khi cháy là `${liq_res.total_margin_interest:,.2f}`."
            )
        else:
            bullets.append(
                f"**An toàn Margin ({leverage:.1f}x):** Không bị thanh lý "
                f"(Margin Level thấp nhất chạm `{min(res_fixed.min_margin_level, res_comp.min_margin_level):.2f}` > `1.10`)."
            )

    bullets.append(
        f"**Tự tái đầu tư (Auto-Compound):** Size lệnh bắt đầu từ `${res_comp.min_order_usd_used:,.1f}` "
        f"và tự mở rộng lên tối đa `${res_comp.max_order_usd_used:,.1f}`/lưới khi tài sản tăng; "
        f"lãi ròng đạt `${res_comp.net_pnl:+,.2f}` (**{comp_mult:.2f}x** vốn gốc, cuối kỳ `${res_comp.final_equity:,.2f}`)."
    )

    bullets.append(
        f"**Đối chiếu Buy & Hold 1x:** Nếu chỉ mua giữ BTC từ ngày đầu kỳ (`${res_fixed.start_price:,.0f}` -> `${res_fixed.end_price:,.0f}`), "
        f"`${initial_cap:,.0f}` thành **`${res_fixed.buy_hold_final_equity:,.2f}` ({bh_mult:.2f}x, ROI {res_fixed.buy_hold_roi_pct:+.1f}%)**, "
        f"trong khi Grid cố định đạt `${res_fixed.final_equity:,.2f}` ({fixed_mult:.2f}x) và Grid tái đầu tư đạt `${res_comp.final_equity:,.2f}` ({comp_mult:.2f}x)."
    )

    best_grid_eq = max(res_fixed.final_equity, res_comp.final_equity)
    if (res_fixed.liquidated and res_comp.liquidated) or best_grid_eq < initial_cap:
        status = "error"
        headline = f"KHÔNG LEGIT / RỦI RO CHÁY TÀI KHOẢN — Mục tiêu {target_mult:.1f}x (${target_cap:,.0f}) thất bại"
    elif best_grid_eq >= target_cap:
        if res_comp.final_equity >= target_cap and res_fixed.final_equity < target_cap:
            status = "warning"
            headline = (
                f"CHỈ ĐẠT ĐƯỢC KHI TÁI ĐẦU TƯ LIÊN TỤC (hoặc nhờ BTC tăng {bh_mult:.1f}x) — "
                f"Grid lệnh cố định chỉ đạt ${res_fixed.final_equity:,.0f}"
            )
        elif best_grid_eq < res_fixed.buy_hold_final_equity:
            status = "warning"
            headline = (
                f"ĐẠT MỤC TIÊU (${best_grid_eq:,.0f} >= ${target_cap:,.0f}) NHƯNG THUA BUY & HOLD (${res_fixed.buy_hold_final_equity:,.0f}) "
                f"— Lợi nhuận phần lớn đến từ sóng tăng BTC chứ không phải siêu lợi nhuận từ Grid"
            )
        else:
            status = "success"
            headline = f"LEGIT TRÊN DỮ LIỆU LỊCH SỬ — Đạt ${best_grid_eq:,.0f} (vượt mục tiêu ${target_cap:,.0f} và vượt Buy & Hold)"
    else:
        status = "warning"
        headline = (
            f"CHƯA ĐẠT MỤC TIÊU ${target_cap:,.0f} ({target_mult:.1f}x) — "
            f"Thực tế Grid đạt tối đa ${best_grid_eq:,.0f} ({best_grid_eq/initial_cap:.2f}x)"
        )

    return status, headline, bullets


def main() -> None:
    st.title("📊 BTC/USDT Spot & Margin Grid Backtest — Interactive Analyzer")
    st.caption("Dữ liệu thực tế Binance Vision (`BTCUSDT`) • Bản đồ Lưới trực quan theo thời gian • Mô phỏng Phí Sàn & Lãi Margin thực tế")

    with st.sidebar:
        st.header("1. Khoảng thời gian & Dữ liệu")
        preset = st.selectbox(
            "Chọn nhanh giai đoạn",
            [
                "Ví dụ: 2020-01-01 -> 2026-01-01",
                "Toàn lịch sử (2017-08-17 -> Nay)",
                "Uptrend 2020-2021 (2020-10-01 -> 2021-11-10)",
                "Downtrend 2021-2022 (2021-11-10 -> 2022-12-31)",
                "Sóng ETF & >$100k (2023-01-01 -> Nay)",
                "Tùy chỉnh",
            ],
        )

        today_d = date.today()
        preset_dates = {
            "Ví dụ: 2020-01-01 -> 2026-01-01": (date(2020, 1, 1), date(2026, 1, 1)),
            "Toàn lịch sử (2017-08-17 -> Nay)": (date(2017, 8, 17), today_d),
            "Uptrend 2020-2021 (2020-10-01 -> 2021-11-10)": (date(2020, 10, 1), date(2021, 11, 10)),
            "Downtrend 2021-2022 (2021-11-10 -> 2022-12-31)": (date(2021, 11, 10), date(2022, 12, 31)),
            "Sóng ETF & >$100k (2023-01-01 -> Nay)": (date(2023, 1, 1), today_d),
        }
        default_start, default_end = preset_dates.get(preset, (date(2020, 1, 1), date(2026, 1, 1)))

        col_d1, col_d2 = st.columns(2)
        start_d = col_d1.date_input("Từ ngày", value=default_start, min_value=date(2017, 8, 17), max_value=today_d)
        end_d = col_d2.date_input("Đến ngày", value=default_end, min_value=date(2017, 8, 17), max_value=today_d)

        interval = st.selectbox("Khung nến Backtest", ["5m", "1m", "15m", "1h"], index=0)
        force_refresh = st.checkbox("Tải lại dữ liệu mới từ Binance", value=False)

        st.header("2. Cấu hình Lưới (Grid)")
        grid_type = st.radio("Kiểu bước giá", ["Cố định theo USD ($)", "Theo tỷ lệ % (Geometric)"])
        if grid_type == "Cố định theo USD ($)":
            mode = "arithmetic"
            step = st.number_input("Độ lớn bước lưới ($)", min_value=10.0, max_value=20000.0, value=1000.0, step=50.0)
        else:
            mode = "percent"
            step_pct = st.number_input("Bước lưới (%)", min_value=0.1, max_value=50.0, value=2.0, step=0.25)
            step = step_pct / 100.0

        order_usd = st.number_input("Số tiền mỗi lệnh mua cơ bản (USDT)", min_value=5.0, max_value=100000.0, value=100.0, step=10.0)

        tp_preset = st.selectbox(
            "Chốt lời khi giá tăng bao nhiêu bước Grid?",
            ["1.0 grid (Chuẩn - lên 1 vạch bán)", "1.5 grids (Lên 1.5 vạch mới bán)", "2.0 grids (Lên 2 vạch mới bán)", "3.0 grids (Lên 3 vạch mới bán)", "Tùy chỉnh"],
            index=0,
        )
        tp_map = {
            "1.0 grid (Chuẩn - lên 1 vạch bán)": 1.0,
            "1.5 grids (Lên 1.5 vạch mới bán)": 1.5,
            "2.0 grids (Lên 2 vạch mới bán)": 2.0,
            "3.0 grids (Lên 3 vạch mới bán)": 3.0,
        }
        if tp_preset == "Tùy chỉnh":
            tp_grids = st.number_input("Số bước Grid để chốt lời (vd: 1.5, 2.5)", min_value=0.25, max_value=20.0, value=1.5, step=0.25)
        else:
            tp_grids = tp_map[tp_preset]

        if mode == "percent":
            tp_gross_pct = ((1.0 + step) ** tp_grids - 1.0) * 100.0
            st.caption(f"Mua giảm 1 bước → Bán tăng **+{tp_grids:g} grid** (Lãi gộp mỗi vòng: **+{tp_gross_pct:.2f}%**)")
        else:
            st.caption(f"Mua giảm `${step:,.0f}` → Bán tăng **+${step * tp_grids:,.0f}** (`+{tp_grids:g} grid`)")

        st.header("3. Vốn & Tái đầu tư")
        initial_capital = st.number_input("Vốn ban đầu bạn nhập (USDT)", min_value=50.0, max_value=10_000_000.0, value=1000.0, step=100.0)
        target_capital = st.number_input("Mục tiêu kiểm chứng (USDT)", min_value=100.0, max_value=100_000_000.0, value=10000.0, step=500.0)
        compound_selected = st.checkbox("Bật chế độ Tự tái đầu tư (Auto-Compound)", value=True)
        min_order_usd = st.number_input("Size lệnh tối thiểu (MIN_NOTIONAL $)", min_value=5.0, max_value=1000.0, value=10.0, step=5.0)

        st.header("4. Margin & Phí sàn thực tế Binance")
        lev_choice = st.selectbox(
            "Đòn bẩy Margin",
            ["1x (Spot - Không vay)", "2x (Margin)", "3x (Cross/Isolated 3x)", "5x (Cross 5x)", "10x (Isolated 10x)", "Tùy chỉnh"],
            index=0,
        )
        lev_map = {
            "1x (Spot - Không vay)": 1.0,
            "2x (Margin)": 2.0,
            "3x (Cross/Isolated 3x)": 3.0,
            "5x (Cross 5x)": 5.0,
            "10x (Isolated 10x)": 10.0,
        }
        if lev_choice == "Tùy chỉnh":
            leverage = st.number_input("Nhập đòn bẩy (x)", min_value=1.0, max_value=20.0, value=2.0, step=0.5)
        else:
            leverage = lev_map[lev_choice]

        fee_preset = st.selectbox(
            "Phí giao dịch Spot sàn Binance",
            ["VIP 0 Chuẩn (0.10% / chiều)", "VIP 0 + Giảm 25% BNB (0.075% / chiều)", "Tùy chỉnh"],
            index=0,
        )
        if fee_preset == "VIP 0 Chuẩn (0.10% / chiều)":
            fee_rate = 0.001
        elif fee_preset == "VIP 0 + Giảm 25% BNB (0.075% / chiều)":
            fee_rate = 0.00075
        else:
            fee_pct = st.number_input("Phí mỗi chiều (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
            fee_rate = fee_pct / 100.0

        if leverage > 1.0:
            apr_preset = st.selectbox(
                "Lãi vay Margin USDT thực tế Binance",
                [
                    "Trung bình thị trường (~10% / năm)",
                    "Thị trường trầm lắng (~5% / năm)",
                    "Bull market cao điểm (~18% / năm)",
                    "Tùy chỉnh APR",
                ],
                index=0,
            )
            apr_map = {
                "Trung bình thị trường (~10% / năm)": 10.0,
                "Thị trường trầm lắng (~5% / năm)": 5.0,
                "Bull market cao điểm (~18% / năm)": 18.0,
            }
            if apr_preset == "Tùy chỉnh APR":
                margin_apr_pct = st.number_input("Lãi suất vay Margin (%/năm)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
            else:
                margin_apr_pct = apr_map[apr_preset]

            hourly_rate = (margin_apr_pct / 100.0) / (365.0 * 24.0)
            daily_rate_pct = margin_apr_pct / 365.0
            st.caption(f"Tương đương: **{daily_rate_pct:.4f}%/ngày** ({hourly_rate*100:.6f}%/giờ)")
            maint_ml = st.number_input("Ngưỡng thanh lý Margin Level", min_value=1.02, max_value=1.50, value=1.10, step=0.02)
        else:
            margin_apr_pct = 0.0
            hourly_rate = 0.0
            maint_ml = 1.10

        run_btn = st.button("🚀 Chạy Backtest Chi tiết", type="primary", use_container_width=True)

    if start_d >= end_d:
        st.error("Ngày bắt đầu phải nhỏ hơn ngày kết thúc.")
        return

    start_ym = start_d.strftime("%Y-%m")
    end_ym = end_d.strftime("%Y-%m")

    # ── INSTANT VISUAL PREVIEW RIGHT AFTER DATE SELECTION ─────────────────────
    st.subheader(f"🗓️ Xem trước Biến động Giá BTC & Các Mức Lưới ({start_d} → {end_d})")
    with st.spinner("Đang tải dữ liệu ngày (1d) để vẽ đồ thị xem trước..."):
        daily_df = get_market_data("1d", start_ym, end_ym, force_refresh=False)
        preview_df = slice_dates(daily_df, start_d, end_d)

    if preview_df.empty:
        st.warning("Chưa có dữ liệu nến ngày cho khoảng thời gian này.")
    else:
        p_open = float(preview_df["open"].iloc[0])
        p_close = float(preview_df["close"].iloc[-1])
        p_high = float(preview_df["high"].max())
        p_low = float(preview_df["low"].min())
        p_chg_pct = (p_close / p_open - 1.0) * 100.0
        btc_max_dd = float(_calc_drawdown_series(preview_df["low"].to_numpy()).min())

        use_log = st.checkbox("Trục giá Logarit (dễ nhìn dải giá rộng 3k – 100k+)", value=False)

        preview_chart, total_levels = build_price_grid_preview_chart(preview_df, mode, float(step), log_scale=use_log)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giá BTC Đầu kỳ → Cuối kỳ", f"${p_close:,.0f}", f"Từ ${p_open:,.0f} ({p_chg_pct:+.1f}%)")
        m2.metric("Đỉnh cao nhất (ATH kỳ)", f"${p_high:,.0f}", f"Đáy thấp nhất: ${p_low:,.0f}", delta_color="off")
        m3.metric("Biên độ Đỉnh / Đáy", f"{p_high / p_low:.2f}x", f"Max Drawdown BTC: {btc_max_dd:.1f}%", delta_color="off")
        m4.metric("Số vạch Lưới trong dải giá", f"{total_levels:,} vạch", f"Ước tính gồng full dải: ~${total_levels * order_usd:,.0f}", delta_color="off")

        st.altair_chart(preview_chart, use_container_width=True)

    # ── FULL HIGH-FREQUENCY BACKTEST ───────────────────────────────────────────
    if not run_btn and "last_result" not in st.session_state:
        st.info("👆 Bạn đã thấy trực quan đường giá BTC và các vạch lưới ở trên. Hãy nhấn **🚀 Chạy Backtest Chi tiết** ở thanh bên trái để mô phỏng khớp lệnh từng cây nến 5m/1m, tính phí sàn/margin và kiểm chứng câu chuyện 1,000u → 10,000u.")
        return

    if run_btn:
        with st.spinner(f"Đang tải/đọc dữ liệu BTCUSDT ({interval}) từ {start_ym} đến {end_ym}..."):
            full_df = get_market_data(interval, start_ym, end_ym, force_refresh)
            sub_df = slice_dates(full_df, start_d, end_d)

        if sub_df.empty:
            st.error("Không có dữ liệu nến trong khoảng thời gian đã chọn.")
            return

        cfg = GridConfig(
            name="Interactive Grid",
            mode=mode,
            step=float(step),
            order_usd=float(order_usd),
            tp_grids=float(tp_grids),
            fee_rate=float(fee_rate),
            base_price=1000.0,
            leverage=float(leverage),
            hourly_margin_rate=float(hourly_rate),
            maintenance_margin_level=float(maint_ml),
        )
        cfg_spot_uncapped = GridConfig(
            name="Uncapped Spot",
            mode=mode,
            step=float(step),
            order_usd=float(order_usd),
            tp_grids=float(tp_grids),
            fee_rate=float(fee_rate),
            base_price=1000.0,
            leverage=1.0,
        )

        with st.spinner(f"Đang mô phỏng {len(sub_df):,} nến ({interval}) bằng Numba..."):
            res_fixed = run_wallet_backtest(sub_df, cfg, initial_capital=float(initial_capital), compound_mode=False, min_order_usd=float(min_order_usd))
            res_comp = run_wallet_backtest(sub_df, cfg, initial_capital=float(initial_capital), compound_mode=True, min_order_usd=float(min_order_usd))
            res_uncapped = run_backtest(sub_df, cfg_spot_uncapped, period_name="Uncapped Spot")

            # Also run quick TP sensitivity sweep for 1.0, 1.5, 2.0, 3.0 grids (+ user's custom tp if not in list)
            tp_candidates = sorted(set([1.0, 1.5, 2.0, 3.0, float(tp_grids)]))
            tp_sweep_rows = []
            for tp_val in tp_candidates:
                cfg_tp = GridConfig(
                    name=f"TP {tp_val:g}x",
                    mode=mode,
                    step=float(step),
                    order_usd=float(order_usd),
                    tp_grids=float(tp_val),
                    fee_rate=float(fee_rate),
                    base_price=1000.0,
                    leverage=float(leverage),
                    hourly_margin_rate=float(hourly_rate),
                    maintenance_margin_level=float(maint_ml),
                )
                r_tp = run_wallet_backtest(
                    sub_df,
                    cfg_tp,
                    initial_capital=float(initial_capital),
                    compound_mode=bool(compound_selected),
                    min_order_usd=float(min_order_usd),
                )
                tp_sweep_rows.append(
                    {
                        "TP (số Grid)": f"{tp_val:g} grid",
                        "tp_val": tp_val,
                        "Tài sản cuối ($)": round(r_tp.final_equity, 2),
                        "Lãi ròng ($)": round(r_tp.net_pnl, 2),
                        "Net ROI (%)": round(r_tp.net_roi_pct, 2),
                        "Số vòng chốt": r_tp.completed_trades,
                        "Lệnh hụt vốn": r_tp.missed_buys_capital,
                        "Vốn Spot cần ($)": round(r_tp.uncapped_spot_capital_needed, 2),
                        "Tổng Phí Sàn ($)": round(r_tp.total_all_fees, 2),
                        "Lãi đã chốt ($)": round(r_tp.realized_pnl, 2),
                        "Hàng đang kẹt ($)": round(r_tp.open_inventory_value, 2),
                        "Max DD (%)": round(r_tp.max_drawdown_pct, 2),
                        "Thanh lý": "CÓ" if r_tp.liquidated else "KHÔNG",
                    }
                )
            tp_sweep_df = pd.DataFrame(tp_sweep_rows)

        st.session_state["last_result"] = (sub_df, res_fixed, res_comp, res_uncapped, tp_sweep_df, start_d, end_d, interval, float(tp_grids))

    if "last_result" not in st.session_state:
        return

    sub_df, res_fixed, res_comp, res_uncapped, tp_sweep_df, run_start, run_end, run_iv, run_tp = st.session_state["last_result"]
    res_main = res_comp if compound_selected else res_fixed
    mode_label = "Tự tái đầu tư (Auto-Compound)" if compound_selected else "Size lệnh cố định"

    st.markdown("---")
    st.subheader(
        f"⚡ Kết quả Backtest chi tiết: {run_start} → {run_end} ({len(sub_df):,} nến `{run_iv}`) | "
        f"Chốt lời: **+{run_tp:g} grid** | Chế độ: **{mode_label}**"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Tổng vốn ban đầu",
        f"${res_main.initial_capital:,.2f}",
        f"Lưới Spot không giới hạn cần: ${res_main.uncapped_spot_capital_needed:,.0f}",
        delta_color="off",
    )
    c2.metric(
        "Tài sản cuối kỳ (Equity)",
        f"${res_main.final_equity:,.2f}",
        f"{res_main.final_equity / res_main.initial_capital:.2f}x vốn gốc",
    )
    c3.metric(
        "Tổng Lãi ròng (Net PnL)",
        f"${res_main.net_pnl:+,.2f}",
        f"ROI: {res_main.net_roi_pct:+.2f}% | MaxDD: -{res_main.max_drawdown_pct:.1f}%",
    )
    c4.metric(
        "Buy & Hold 1x cùng vốn",
        f"${res_main.buy_hold_final_equity:,.2f}",
        f"ROI: {res_main.buy_hold_roi_pct:+.2f}% | MaxDD: -{res_main.buy_hold_max_dd_pct:.1f}%",
    )

    f1, f2, f3, f4 = st.columns(4)
    f1.metric(
        "Phí giao dịch Sàn (Spot)",
        f"${res_main.total_spot_fees:,.2f}",
        f"{res_main.total_buys:,} mua + {res_main.total_sells:,} bán ({res_main.completed_trades:,} vòng)",
        delta_color="off",
    )
    f2.metric(
        "Phí lãi vay Margin",
        f"${res_main.total_margin_interest:,.2f}",
        f"Đỉnh vay: ${res_main.peak_borrowed_usd:,.2f}",
        delta_color="off",
    )
    fee_pct_of_gross = (res_main.total_all_fees / res_main.gross_profit * 100.0) if res_main.gross_profit > 0 else 0.0
    f3.metric(
        "TỔNG PHÍ TRẢ CHO SÀN",
        f"${res_main.total_all_fees:,.2f}",
        f"Bằng {fee_pct_of_gross:.1f}% lãi gộp vòng chốt",
        delta_color="inverse",
    )
    risk_txt = "CHÁY / THANH LÝ" if res_main.liquidated else f"Hụt vốn: {res_main.missed_buys_capital:,} lệnh"
    ml_txt = f"Min ML: {res_main.min_margin_level:.2f}" if np.isfinite(res_main.min_margin_level) else "Spot / Chưa vay"
    f4.metric("Trạng thái Vốn & Thanh lý", risk_txt, ml_txt, delta_color="off")

    # Legit Verdict
    st.subheader(f"🕵️ Kiểm chứng câu chuyện: ${initial_capital:,.0f} → ${target_capital:,.0f} có Legit không?")
    status, headline, bullets = build_legit_verdict(
        initial_capital, target_capital, res_fixed, res_comp, res_uncapped, leverage
    )
    getattr(st, status)(f"**{headline}**")
    for b in bullets:
        st.markdown(f"- {b}")

    # Interactive Altair Tabs
    st.subheader("📈 Biểu đồ Tương tác (Rê chuột xem chi tiết / Cuộn để Zoom)")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Tăng trưởng Tài sản (Equity)",
        "2. Sụt giảm từ đỉnh (Drawdown %)",
        "3. Dòng tiền & Nợ Margin",
        "4. Phí Sàn & Size lệnh Tái đầu tư",
        "5. So sánh Chốt lời 1 / 1.5 / 2 / 3 Grid",
    ])
    with tab1:
        st.altair_chart(build_equity_altair_chart(res_fixed, res_comp, float(target_capital)), use_container_width=True)
    with tab2:
        st.altair_chart(build_drawdown_altair_chart(res_fixed, res_comp), use_container_width=True)
    with tab3:
        st.altair_chart(build_cashflow_altair_chart(res_main), use_container_width=True)
    with tab4:
        fee_chart, ord_chart = build_fees_and_ordersize_charts(res_main, res_fixed, res_comp)
        col_c1, col_c2 = st.columns(2)
        col_c1.altair_chart(fee_chart, use_container_width=True)
        col_c2.altair_chart(ord_chart, use_container_width=True)
    with tab5:
        tp_bar_df = tp_sweep_df.melt(
            id_vars=["TP (số Grid)", "tp_val"],
            value_vars=["Lãi ròng ($)", "Tổng Phí Sàn ($)"],
            var_name="Chỉ số",
            value_name="USD ($)",
        )
        tp_chart = (
            alt.Chart(tp_bar_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("TP (số Grid):N", sort=alt.EncodingSortField(field="tp_val", order="ascending"), title="Mức chốt lời"),
                xOffset="Chỉ số:N",
                y=alt.Y("USD ($):Q", title="Giá trị (USDT)"),
                color=alt.Color(
                    "Chỉ số:N",
                    scale=alt.Scale(domain=["Lãi ròng ($)", "Tổng Phí Sàn ($)"], range=["#10b981", "#ef4444"]),
                ),
                tooltip=[alt.Tooltip("TP (số Grid):N"), alt.Tooltip("Chỉ số:N"), alt.Tooltip("USD ($):Q", format=",.2f")],
            )
            .properties(height=340, title="So sánh Lãi ròng vs Tổng Phí Sàn theo các mức TP (1 / 1.5 / 2 / 3 Grid)")
        )
        st.altair_chart(tp_chart, use_container_width=True)
        st.dataframe(tp_sweep_df.drop(columns=["tp_val"]), use_container_width=True, hide_index=True)

    # Detailed Comparison Table
    st.subheader("📋 Bảng đối chiếu 4 kịch bản trên cùng dữ liệu thực tế")
    comp_rows = [
        {
            "Kịch bản": "1. Grid Lệnh cố định (với vốn của bạn)",
            "Vốn ban đầu ($)": round(res_fixed.initial_capital, 2),
            "Tài sản cuối kỳ ($)": round(res_fixed.final_equity, 2),
            "Tổng Lãi ròng ($)": round(res_fixed.net_pnl, 2),
            "Net ROI (%)": round(res_fixed.net_roi_pct, 2),
            "Số vòng chốt": res_fixed.completed_trades,
            "Lệnh hụt vốn": res_fixed.missed_buys_capital,
            "Phí Sàn ($)": round(res_fixed.total_spot_fees, 2),
            "Phí Margin ($)": round(res_fixed.total_margin_interest, 2),
            "Tổng Phí ($)": round(res_fixed.total_all_fees, 2),
            "Lãi đã chốt ($)": round(res_fixed.realized_pnl, 2),
            "Lãi tạm tính ($)": round(res_fixed.unrealized_pnl, 2),
            "Max DD (%)": round(res_fixed.max_drawdown_pct, 2),
            "Thanh lý": "CÓ" if res_fixed.liquidated else "KHÔNG",
        },
        {
            "Kịch bản": "2. Grid Tự tái đầu tư (với vốn của bạn)",
            "Vốn ban đầu ($)": round(res_comp.initial_capital, 2),
            "Tài sản cuối kỳ ($)": round(res_comp.final_equity, 2),
            "Tổng Lãi ròng ($)": round(res_comp.net_pnl, 2),
            "Net ROI (%)": round(res_comp.net_roi_pct, 2),
            "Số vòng chốt": res_comp.completed_trades,
            "Lệnh hụt vốn": res_comp.missed_buys_capital,
            "Phí Sàn ($)": round(res_comp.total_spot_fees, 2),
            "Phí Margin ($)": round(res_comp.total_margin_interest, 2),
            "Tổng Phí ($)": round(res_comp.total_all_fees, 2),
            "Lãi đã chốt ($)": round(res_comp.realized_pnl, 2),
            "Lãi tạm tính ($)": round(res_comp.unrealized_pnl, 2),
            "Max DD (%)": round(res_comp.max_drawdown_pct, 2),
            "Thanh lý": "CÓ" if res_comp.liquidated else "KHÔNG",
        },
        {
            "Kịch bản": "3. Spot Grid không giới hạn vốn (tham chiếu)",
            "Vốn ban đầu ($)": round(res_uncapped.max_capital_required, 2),
            "Tài sản cuối kỳ ($)": round(res_uncapped.max_capital_required + res_uncapped.net_pnl, 2),
            "Tổng Lãi ròng ($)": round(res_uncapped.net_pnl, 2),
            "Net ROI (%)": round(res_uncapped.net_roi_pct, 2),
            "Số vòng chốt": res_uncapped.completed_trades,
            "Lệnh hụt vốn": 0,
            "Phí Sàn ($)": round(res_uncapped.total_fees, 2),
            "Phí Margin ($)": 0.0,
            "Tổng Phí ($)": round(res_uncapped.total_fees, 2),
            "Lãi đã chốt ($)": round(res_uncapped.realized_pnl, 2),
            "Lãi tạm tính ($)": round(res_uncapped.unrealized_pnl, 2),
            "Max DD (%)": round(res_uncapped.max_drawdown_pct, 2),
            "Thanh lý": "KHÔNG",
        },
        {
            "Kịch bản": "4. Buy & Hold 1x (cùng vốn của bạn)",
            "Vốn ban đầu ($)": round(res_main.initial_capital, 2),
            "Tài sản cuối kỳ ($)": round(res_main.buy_hold_final_equity, 2),
            "Tổng Lãi ròng ($)": round(res_main.buy_hold_net_pnl, 2),
            "Net ROI (%)": round(res_main.buy_hold_roi_pct, 2),
            "Số vòng chốt": 1,
            "Lệnh hụt vốn": 0,
            "Phí Sàn ($)": round(res_main.initial_capital * fee_rate, 2),
            "Phí Margin ($)": 0.0,
            "Tổng Phí ($)": round(res_main.initial_capital * fee_rate, 2),
            "Lãi đã chốt ($)": 0.0,
            "Lãi tạm tính ($)": round(res_main.buy_hold_net_pnl, 2),
            "Max DD (%)": round(res_main.buy_hold_max_dd_pct, 2),
            "Thanh lý": "KHÔNG",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
