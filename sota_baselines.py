"""Published SOTA & Well-Known Quantitative Baselines for Paper Evaluation.

Implements strictly causal (F_{t-1}) canonical literature baselines under identical
execution semantics (4-point intra-candle OHLC path, maker fee, 4% cash APY, borrow/liquidation check):
  1. Buy & Hold                          (Passive Benchmark)
  2. 200-SMA Binary Switch               (Faber, 2007)
  3. TSMOM Multi-Horizon Trend           (Moskowitz, Ooi, & Pedersen, 2012)
  4. Volatility-Managed Momentum         (Moreira & Muir, 2017)
  5. 50/50 Constant-Mix (Shannon)        (Shannon 1966 / Fernholz, 2002)
  6. Online Exponentiated Gradient (EG)  (Helmbold et al., 1998 — Cover Universal family)
  7. Fixed 1.50x Leveraged Trend         (Ungated linear margin contrast vs. BEDROCK MX)
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from numba import njit
from sklearn.mixture import GaussianMixture
import torch
import torch.nn as nn

from market_utils import full_stats


@njit(cache=True)
def _sim_weight_series(
    ts_ms: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    tw_arr: np.ndarray,
    band_arr: np.ndarray,
    max_cap: float,
    epc_cash: float,
    epc_stk: float,
    borrow_apy: float,
    fee_rate: float,
    maint_ml: float,
    cap: float,
):
    """Unified strictly causal bar-by-bar portfolio simulator for baseline strategies."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    liq = False
    last_hour = ts_ms[0] // 3600000 if n > 0 else 0

    for i in range(n):
        if liq:
            eq_c[i] = max(0.0, usdt)
            continue
        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0:
                hrs = cur_hour - last_hour
                hr_r = borrow_apy / (365.0 * 24.0)
                usdt -= (-usdt) * ((1.0 + hr_r) ** hrs - 1.0)
            last_hour = cur_hour

        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty > 0.0 and epc_stk > 0.0:
            qty += qty * epc_stk

        tw = tw_arr[i]
        eb = band_arr[i]
        oo, hh, ll, cc = o[i], h[i], l[i], c[i]

        # Rebalance strictly ONCE at causal bar open oo (prevents phantom intra-bar low->high fills on 1D bars)
        eq_o = usdt + qty * oo
        if eq_o <= 0.0 or (usdt < 0.0 and (qty * oo / (-usdt)) <= maint_ml):
            liq = True
            usdt = max(0.0, eq_o)
            qty = 0.0
            eq_c[i] = usdt
            continue

        wn = (qty * oo) / eq_o
        if wn > tw + eb:
            ex = min(qty * oo, qty * oo - tw * eq_o)
            if ex >= 25.0:
                qty -= ex / oo
                usdt += ex * (1.0 - fee_rate)
        elif wn < tw - eb:
            max_buy = max_cap * eq_o - qty * oo
            nd = min(tw * eq_o - qty * oo, max_buy)
            if max_cap <= 1.0001:
                nd = min(nd, usdt)
            if nd >= 25.0:
                qty += (nd * (1.0 - fee_rate)) / oo
                usdt -= nd

        # Conservative intra-candle liquidation check across worst-case OHLC extremum (ll / hh)
        if usdt < 0.0:
            for p_chk in (ll, hh, cc):
                eq_k = usdt + qty * p_chk
                if eq_k <= 0.0 or ((qty * p_chk) / (-usdt)) <= maint_ml:
                    liq = True
                    usdt = max(0.0, eq_k)
                    qty = 0.0
                    break

        eq_c[i] = max(0.0, usdt) if liq else max(0.0, usdt + qty * cc)

    return eq_c, liq


@njit(cache=True)
def _sim_weight_series_with_gold(
    ts_ms: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    tw_arr: np.ndarray,
    band_arr: np.ndarray,
    o_r: np.ndarray,
    c_r: np.ndarray,
    tw_r_arr: np.ndarray,
    eb_r_arr: np.ndarray,
    res_valid: np.ndarray,
    epc_cash: float,
    epc_stk: float,
    fee_rate: float,
    cap: float,
):
    """Spot causal simulator pairing a primary baseline with an idle-cash Gold reserve."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty_p = 0.0
    qty_r = 0.0

    for i in range(n):
        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty_p > 0.0 and epc_stk > 0.0:
            qty_p += qty_p * epc_stk

        oo, hh, ll, cc = o[i], h[i], l[i], c[i]
        pr_r = o_r[i]
        eq_o = usdt + qty_p * oo + (qty_r * pr_r if res_valid[i] else 0.0)
        if eq_o <= 0.0:
            eq_c[i] = 0.0
            continue

        tw = tw_arr[i]
        eb = band_arr[i]
        tw_g = (1.0 - tw) * tw_r_arr[i] if (res_valid[i] and tw < 1.0) else 0.0

        # Rebalance Gold reserve at open o_r[i]
        if res_valid[i] and pr_r > 0.0:
            wn_r = (qty_r * pr_r) / eq_o
            ebr = eb_r_arr[i]
            if wn_r > tw_g + ebr:
                ex_r = min(qty_r * pr_r, qty_r * pr_r - tw_g * eq_o)
                if ex_r >= 25.0:
                    qty_r -= ex_r / pr_r
                    usdt += ex_r * (1.0 - fee_rate)
            elif wn_r < tw_g - ebr and usdt > 25.0:
                nd_r = min(usdt, tw_g * eq_o - qty_r * pr_r)
                if nd_r >= 25.0:
                    qty_r += (nd_r * (1.0 - fee_rate)) / pr_r
                    usdt -= nd_r

        # Rebalance Primary strictly at open o[i]
        eq_o2 = usdt + qty_p * oo + (qty_r * pr_r if res_valid[i] else 0.0)
        if eq_o2 > 0.0 and oo > 0.0:
            wn_p = (qty_p * oo) / eq_o2
            if wn_p > tw + eb:
                ex_p = min(qty_p * oo, qty_p * oo - tw * eq_o2)
                if ex_p >= 25.0:
                    qty_p -= ex_p / oo
                    usdt += ex_p * (1.0 - fee_rate)
            elif wn_p < tw - eb and usdt > 25.0:
                nd_p = min(usdt, tw * eq_o2 - qty_p * oo)
                if nd_p >= 25.0:
                    qty_p += (nd_p * (1.0 - fee_rate)) / oo
                    usdt -= nd_p

        eq_c[i] = max(0.0, usdt + qty_p * cc + (qty_r * c_r[i] if res_valid[i] else 0.0))

    return eq_c, False


@njit(cache=True)
def _sim_eg_universal(
    o: np.ndarray,
    c: np.ndarray,
    epc_cash: float,
    epc_stk: float,
    fee_rate: float,
    cap: float,
    eta: float = 0.05,
    band: float = 0.015,
):
    """Helmbold et al. (1998) Online Exponentiated Gradient (EG) between Asset and Cash."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    w = 0.50
    usdt = cap
    qty = 0.0

    for i in range(n):
        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty > 0.0 and epc_stk > 0.0:
            qty += qty * epc_stk

        tot = usdt + qty * o[i]
        wn = (qty * o[i]) / max(tot, 1e-12)
        if wn > w + band:
            ex = min(qty * o[i], qty * o[i] - w * tot)
            if ex >= 25.0:
                qty -= ex / o[i]
                usdt += ex * (1.0 - fee_rate)
        elif wn < w - band and usdt > 25.0:
            nd = min(usdt, w * tot - qty * o[i])
            if nd >= 25.0:
                qty += (nd * (1.0 - fee_rate)) / o[i]
                usdt -= nd

        # Observe bar return causally AFTER open rebalance to update tomorrow's w
        if o[i] > 0.0:
            r_a = c[i] / o[i]
            r_c = 1.0 + epc_cash
            mix = max(1e-6, w * r_a + (1.0 - w) * r_c)
            grad_a = min(5.0, max(-5.0, r_a / mix))
            grad_c = min(5.0, max(-5.0, r_c / mix))
            w_a = w * math.exp(eta * grad_a)
            w_c = (1.0 - w) * math.exp(eta * grad_c)
            w = min(0.99, max(0.01, w_a / (w_a + w_c)))

        eq_c[i] = max(0.0, usdt + qty * c[i])

    return eq_c


@njit(cache=True)
def _sim_ons_olps(
    o: np.ndarray,
    c: np.ndarray,
    epc_cash: float,
    epc_stk: float,
    fee_rate: float,
    cap: float,
    beta: float = 0.25,
    band: float = 0.015,
):
    """Agarwal et al. (2006) Online Newton Step (ONS) second-order OLPS on Asset vs Cash."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    w = 0.50
    a_inv = 1.0  # cumulative squared gradient scalar in 1D
    usdt = cap
    qty = 0.0

    for i in range(n):
        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty > 0.0 and epc_stk > 0.0:
            qty += qty * epc_stk

        tot = usdt + qty * o[i]
        wn = (qty * o[i]) / max(tot, 1e-12)
        if wn > w + band:
            ex = min(qty * o[i], qty * o[i] - w * tot)
            if ex >= 25.0:
                qty -= ex / o[i]
                usdt += ex * (1.0 - fee_rate)
        elif wn < w - band and usdt > 25.0:
            nd = min(usdt, w * tot - qty * o[i])
            if nd >= 25.0:
                qty += (nd * (1.0 - fee_rate)) / o[i]
                usdt -= nd

        if o[i] > 0.0:
            r_a = c[i] / o[i]
            r_c = 1.0 + epc_cash
            mix = max(1e-6, w * r_a + (1.0 - w) * r_c)
            grad = min(10.0, max(-10.0, -(r_a - r_c) / mix))
            a_inv += grad * grad
            w = min(0.99, max(0.01, w - (grad / (beta * a_inv))))

        eq_c[i] = max(0.0, usdt + qty * c[i])

    return eq_c


def _compute_hmm_regime_weights(d_c: pd.Series, log_r: pd.Series, vol60_ann: pd.Series) -> pd.Series:
    """Strictly causal 2-State Gaussian Markov Regime-Switching filtered weights (.shift(1))."""
    lr = log_r.to_numpy(float)
    vol_s = (0.35 / vol60_ann).clip(0.0, 1.0).to_numpy(float)
    n_d = len(lr)
    probs = np.full(n_d, 0.50, dtype=float)
    warmup = min(252, max(90, n_d // 3))
    if n_d <= warmup + 10:
        return pd.Series(probs * vol_s, index=d_c.index).shift(1).fillna(0.5)

    p_stay = 0.96
    mu_b, sd_b = 0.0005, 0.02
    mu_r, sd_r = -0.0005, 0.04
    p_cur = 0.50

    for i in range(warmup, n_d):
        if (i - warmup) % 365 == 0:
            hist = lr[max(0, i - 730):i].reshape(-1, 1)
            try:
                gmm = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=1e-6, random_state=42, max_iter=30, n_init=1)
                gmm.fit(hist)
                m0, m1 = float(gmm.means_[0, 0]), float(gmm.means_[1, 0])
                s0 = math.sqrt(max(1e-7, float(gmm.covariances_[0, 0])))
                s1 = math.sqrt(max(1e-7, float(gmm.covariances_[1, 0])))
                if (m0 / s0) >= (m1 / s1):
                    mu_b, sd_b, mu_r, sd_r = m0, s0, m1, s1
                else:
                    mu_b, sd_b, mu_r, sd_r = m1, s1, m0, s0
            except Exception:
                pass
        # Causal forward Hamilton filter step observing completed return lr[i] (shifted before use on i+1)
        prior_b = p_stay * p_cur + (1.0 - p_stay) * (1.0 - p_cur)
        prior_r = 1.0 - prior_b
        ll_b = math.exp(-0.5 * ((lr[i] - mu_b) / sd_b) ** 2) / sd_b
        ll_r = math.exp(-0.5 * ((lr[i] - mu_r) / sd_r) ** 2) / sd_r
        num = prior_b * ll_b
        den = num + prior_r * ll_r
        p_cur = (num / den) if den > 1e-18 else prior_b
        probs[i] = p_cur

    return pd.Series(probs * vol_s, index=d_c.index).shift(1).fillna(0.5)


class _DMNSharpeNet(nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 10):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return torch.sigmoid(self.head(out)).squeeze(-1)


def _compute_dmn_lstm_weights(d_c: pd.Series, log_r: pd.Series, trading_days_yr: float, fee_rate: float) -> pd.Series:
    """Lim, Zohren, & Roberts (2019) Deep Momentum Network (Sharpe-loss LSTM, causal walk-forward)."""
    n_d = len(d_c)
    vol_d = log_r.ewm(span=60, min_periods=10).std().bfill().clip(lower=0.004)
    feats = []
    for k in (1, 5, 21, 63, 252):
        fk = (np.log(d_c / d_c.shift(k)) / (vol_d * math.sqrt(float(k)))).fillna(0.0).clip(-3.0, 3.0)
        feats.append(fk.to_numpy(np.float32))
    p_std = d_c.rolling(63, min_periods=10).std().bfill().clip(lower=1e-6)
    for s_f, l_f in ((8, 24), (16, 48), (32, 96)):
        q = (d_c.ewm(span=s_f, adjust=False).mean() - d_c.ewm(span=l_f, adjust=False).mean()) / p_std
        z_q = (q / q.rolling(252, min_periods=20).std().bfill().clip(lower=0.1)).fillna(0.0).clip(-3.0, 3.0)
        feats.append(z_q.to_numpy(np.float32))
    X = np.stack(feats, axis=1)  # (n_d, 8)

    r_simp = d_c.pct_change().fillna(0.0).clip(-0.8, 2.0).to_numpy(np.float32)
    w_out = np.full(n_d, 0.50, dtype=float)
    warmup = min(365, max(120, n_d // 3))
    if n_d <= warmup + 20:
        return pd.Series(w_out, index=d_c.index).shift(1).fillna(0.5)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    step_refit = 540
    sqrt_t = math.sqrt(trading_days_yr)
    for t_cut in range(warmup, n_d, step_refit):
        t_start = max(0, t_cut - 504)
        if t_cut - t_start < 90:
            continue
        x_tr = torch.from_numpy(X[t_start : t_cut - 1]).unsqueeze(0)
        r_tr = torch.from_numpy(r_simp[t_start + 1 : t_cut])
        model = _DMNSharpeNet(8, 10)
        opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
        model.train()
        for _ in range(12):
            opt.zero_grad()
            w_p = model(x_tr).squeeze(0)
            dw = torch.cat([w_p[:1] * 0.0, torch.abs(w_p[1:] - w_p[:-1])])
            pnl = w_p * r_tr - fee_rate * dw
            loss = -(pnl.mean() / (pnl.std(unbiased=False) + 1e-4)) * sqrt_t
            loss.backward()
            opt.step()

        t_end = min(n_d, t_cut + step_refit)
        model.eval()
        with torch.no_grad():
            x_ev = torch.from_numpy(X[t_start:t_end]).unsqueeze(0)
            w_ev = model(x_ev).squeeze(0).numpy()
            w_out[t_cut:t_end] = w_ev[t_cut - t_start :]

    # Strictly .shift(1) so feature snapshot at close[t-1] produces open weight for day t
    return pd.Series(w_out, index=d_c.index).shift(1).fillna(0.5)


def _compute_causal_sota_weights(df: pd.DataFrame, trading_days_yr: float) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute strictly causal (.shift(1)) daily weights for Faber, TSMOM, and VolManaged."""
    out_df = df[["timestamp", "open", "high", "low", "close"]].copy()
    out_df["timestamp"] = pd.to_datetime(out_df["timestamp"], utc=True)
    out_df = out_df.sort_values("timestamp").reset_index(drop=True)

    d_c = out_df.set_index("timestamp")["close"].resample("1D").last().dropna()
    log_r = np.log(d_c / d_c.shift(1)).fillna(0.0)
    vol60_ann = (log_r.rolling(60, min_periods=10).std().bfill().clip(lower=0.005)) * math.sqrt(trading_days_yr)
    vol20_ann = (log_r.rolling(20, min_periods=5).std().bfill().clip(lower=0.005)) * math.sqrt(trading_days_yr)

    sma200 = d_c.rolling(200, min_periods=20).mean().bfill()
    w_sma = (d_c > sma200).astype(float).shift(1).fillna(1.0)

    sigs = []
    for k in (21, 63, 126, 252):
        r_k = np.log(d_c / d_c.shift(k)).fillna(0.0)
        sigs.append(np.where(r_k > 0.0, 1.0, 0.0))
    tsmom_dir = sum(sigs) / 4.0
    vol_scale = (0.35 / vol60_ann).clip(0.0, 1.0)
    w_tsmom = pd.Series(tsmom_dir * vol_scale.to_numpy(float), index=d_c.index).shift(1).fillna(0.5)

    mom_252 = np.log(d_c / d_c.shift(252).bfill()).fillna(0.0)
    mom_21 = np.log(d_c / d_c.shift(21).bfill()).fillna(0.0)
    mom_gate = np.where((0.7 * mom_252 + 0.3 * mom_21) > 0.0, 1.0, 0.0)
    var20 = (vol20_ann ** 2).clip(lower=0.01)
    c_var = var20.rolling(252, min_periods=30).median().bfill().clip(lower=0.02)
    w_volm = pd.Series((c_var / var20).clip(0.0, 1.0).to_numpy(float) * mom_gate, index=d_c.index).shift(1).fillna(0.5)
    return out_df, w_sma, w_tsmom, w_volm, d_c, log_r, vol60_ann


_ML_WEIGHT_CACHE: dict[tuple, tuple[pd.Series, pd.Series]] = {}


def evaluate_sota_baselines(
    df: pd.DataFrame,
    trading_days_yr: float,
    candles_per_day: float = 1.0,
    staking_apy: float = 0.0,
    fee_rate: float = 0.0002,
    cash_apy: float = 0.04,
    borrow_apy: float = 0.055,
    cap: float = 1_000_000.0,
    reserve_df: pd.DataFrame | None = None,
    reserve_trading_days_yr: float = 365.0,
    include_ml_sota: bool = True,
    return_curves: bool = False,
) -> dict[str, dict]:
    """Evaluate canonical literature + modern ML/OLPS baselines strictly causally on `df`."""
    out_df, w_sma, w_tsmom, w_volm, d_c, log_r, vol60_ann = _compute_causal_sota_weights(df, trading_days_yr)

    # Align daily weights strictly to bar index
    norm_idx = out_df["timestamp"].dt.normalize()
    def _align(s: pd.Series) -> np.ndarray:
        s2 = s.copy()
        s2.index = s2.index.normalize()
        return np.ascontiguousarray(s2.reindex(norm_idx).ffill().bfill().to_numpy(float))

    ts_ms = np.ascontiguousarray(out_df["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(out_df["open"].to_numpy(float))
    h = np.ascontiguousarray(out_df["high"].to_numpy(float))
    l = np.ascontiguousarray(out_df["low"].to_numpy(float))
    c = np.ascontiguousarray(out_df["close"].to_numpy(float))
    n = len(c)

    cy = trading_days_yr * candles_per_day
    epc_cash = cash_apy / cy
    epc_stk = staking_apy / cy
    yrs = (out_df["timestamp"].iloc[-1] - out_df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

    def _pack(eq_arr: np.ndarray, lq: bool) -> dict:
        rec = {**full_stats(eq_arr, cap, yrs, cpd=candles_per_day, tdy=trading_days_yr), "Liq": bool(lq)}
        if return_curves:
            rec["Curve"] = eq_arr
        return rec

    results: dict[str, dict] = {}
    bh = ((cap * (1.0 - fee_rate)) / float(o[0])) * c
    results["Buy_Hold"] = _pack(bh, False)

    # Faber 200-SMA
    w_sma_arr = _align(w_sma)
    eq_sma, lq_sma = _sim_weight_series(ts_ms, o, h, l, c, w_sma_arr, np.full(n, 0.01), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["SMA200_Faber"] = _pack(eq_sma, lq_sma)

    # TSMOM (Moskowitz et al. 2012)
    w_ts_arr = _align(w_tsmom)
    eq_ts, lq_ts = _sim_weight_series(ts_ms, o, h, l, c, w_ts_arr, np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["TSMOM_MOP12"] = _pack(eq_ts, lq_ts)

    # Volatility-Managed Momentum (Moreira & Muir 2017)
    w_vm_arr = _align(w_volm)
    eq_vm, lq_vm = _sim_weight_series(ts_ms, o, h, l, c, w_vm_arr, np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["VolManaged_MM17"] = _pack(eq_vm, lq_vm)

    # Fernholz / Shannon 50/50 Constant-Mix
    eq_sh, lq_sh = _sim_weight_series(ts_ms, o, h, l, c, np.full(n, 0.50), np.full(n, 0.02), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["Shannon_50_50"] = _pack(eq_sh, lq_sh)

    # Helmbold et al. (1998) Exponentiated Gradient (Cover Universal family)
    eq_eg = _sim_eg_universal(o, c, epc_cash, epc_stk, fee_rate, cap, eta=0.05, band=0.015)
    results["EG_Universal98"] = _pack(eq_eg, False)

    # Agarwal et al. (2006) Second-Order Online Newton Step (ONS)
    eq_ons = _sim_ons_olps(o, c, epc_cash, epc_stk, fee_rate, cap, beta=0.25, band=0.015)
    results["ONS_OLPS06"] = _pack(eq_ons, False)

    # Ungated 1.50x Leveraged Trend (Faber 200-SMA with 1.50x Margin)
    w_sma_15 = w_sma_arr * 1.50
    eq_lev, lq_lev = _sim_weight_series(ts_ms, o, h, l, c, w_sma_15, np.full(n, 0.015), 1.50, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["SMA200_1.5x_Lev"] = _pack(eq_lev, lq_lev)

    if include_ml_sota:
        ckey = (len(d_c), round(float(d_c.iloc[0]), 8), round(float(d_c.iloc[-1]), 8), round(float(d_c.iloc[len(d_c) // 2]), 8), round(fee_rate, 6), round(trading_days_yr, 1))
        if ckey in _ML_WEIGHT_CACHE:
            w_hmm, w_dmn = _ML_WEIGHT_CACHE[ckey]
        else:
            w_hmm = _compute_hmm_regime_weights(d_c, log_r, vol60_ann)
            w_dmn = _compute_dmn_lstm_weights(d_c, log_r, trading_days_yr, fee_rate)
            _ML_WEIGHT_CACHE[ckey] = (w_hmm, w_dmn)
        eq_hmm, lq_hmm = _sim_weight_series(ts_ms, o, h, l, c, _align(w_hmm), np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
        results["HMM_Regime20"] = _pack(eq_hmm, lq_hmm)
        eq_dmn, lq_dmn = _sim_weight_series(ts_ms, o, h, l, c, _align(w_dmn), np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
        results["DMN_LSTM19"] = _pack(eq_dmn, lq_dmn)

    # Fair Gold-Reserve SOTA Overlays (identical idle-cash Gold reserve rule vs BEDROCK Aurum)
    if reserve_df is not None:
        r_df, r_sma, r_tsmom, r_volm, _, _, _ = _compute_causal_sota_weights(reserve_df, reserve_trading_days_yr)
        r_idx = r_df["timestamp"].dt.normalize()
        def _r_align(s: pd.Series) -> pd.Series:
            s2 = s.copy()
            s2.index = s2.index.normalize()
            return s2
        r_df_tab = pd.DataFrame({
            "timestamp": r_df["timestamp"],
            "o_r": r_df["open"].to_numpy(float),
            "c_r": r_df["close"].to_numpy(float),
            "r_sma": _r_align(r_sma).reindex(r_idx).ffill().bfill().to_numpy(float),
            "r_ts": _r_align(r_tsmom).reindex(r_idx).ffill().bfill().to_numpy(float),
            "r_vm": _r_align(r_volm).reindex(r_idx).ffill().bfill().to_numpy(float),
        }).set_index("timestamp")
        p_ts = out_df["timestamp"]
        r_start = r_df["timestamp"].iloc[0]
        r_df_tab = r_df_tab[~r_df_tab.index.duplicated(keep="last")].sort_index()
        aligned_r = r_df_tab.reindex(p_ts, method="ffill")
        res_valid = np.ascontiguousarray((p_ts >= r_start).to_numpy(bool) & aligned_r["c_r"].notna().to_numpy(bool))
        o_r = np.ascontiguousarray(aligned_r["o_r"].fillna(1.0).to_numpy(float))
        c_r = np.ascontiguousarray(aligned_r["c_r"].fillna(1.0).to_numpy(float))

        for kname, wp_a, eb_p, wr_col, eb_r in [
            ("SMA200_Faber_Au", w_sma_arr, 0.01, "r_sma", 0.01),
            ("TSMOM_MOP12_Au", w_ts_arr, 0.015, "r_ts", 0.015),
            ("VolManaged_MM17_Au", w_vm_arr, 0.015, "r_vm", 0.015),
        ]:
            eq_au, lq_au = _sim_weight_series_with_gold(
                ts_ms, o, h, l, c, wp_a, np.full(n, eb_p),
                o_r, c_r, np.ascontiguousarray(aligned_r[wr_col].fillna(0.0).to_numpy(float)),
                np.full(n, eb_r), res_valid, epc_cash, epc_stk, fee_rate, cap,
            )
            results[kname] = _pack(eq_au, lq_au)

        # Shannon 50% Primary / 50% Gold constant mix
        eq_sh_au, lq_sh_au = _sim_weight_series_with_gold(
            ts_ms, o, h, l, c, np.full(n, 0.50), np.full(n, 0.02),
            o_r, c_r, np.ones(n, np.float64),
            np.full(n, 0.02), res_valid, epc_cash, epc_stk, fee_rate, cap,
        )
        results["Shannon_50_50_Au"] = _pack(eq_sh_au, lq_sh_au)

    return results
