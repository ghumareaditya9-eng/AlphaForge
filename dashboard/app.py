"""AlphaForge Institutional Quantitative Research Dashboard.

Connects directly to AlphaForge's research modules (``src/``) and
processed datasets (``data/processed/``) to present Market Overview,
Alpha Research, Portfolio Analysis, Backtesting, Risk Analysis, and
Statistical Validation without duplicating calculation logic.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG
from src.backtest import (
    BacktestResult,
    BacktestSimulationConfig,
    backtest_alpha_strategy,
    compare_backtests,
)
from src.evaluation import (
    compute_rolling_ic,
    compute_signal_correlation_matrix,
    evaluate_alpha_signals,
    rank_alphas,
)
from src.features import (
    build_wide_panel,
    compute_return_correlation,
    compute_rolling_volatility,
    compute_volatility_summary,
    compute_volume_summary,
)
from src.portfolio import (
    PortfolioConfig,
    combine_alpha_signals,
    compare_alpha_portfolios,
    load_alpha_signals,
)
from src.risk_metrics import (
    build_strategy_comparison_table,
    compute_rolling_sharpe,
)
from src.validation import (
    BIAS_DOCUMENTATION,
    WalkForwardConfig,
    generate_validation_report,
    run_parameter_sensitivity,
    run_transaction_cost_sensitivity,
    run_walk_forward_validation,
    split_chronological,
)

PAGES: Tuple[str, ...] = (
    "Market Overview",
    "Alpha Research",
    "Portfolio Analysis",
    "Backtesting",
    "Risk Analysis",
    "Validation",
)

PLOTLY_TEMPLATE = "plotly_white"


def _configure_page() -> None:
    """Configure clean institutional page layout and typography."""
    st.set_page_config(
        page_title="AlphaForge | Quantitative Research Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        h1, h2, h3 { font-weight: 600; color: #1a202c; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_processed_market_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed wide Close, daily_return, and Volume panels."""
    processed_path = DEFAULT_CONFIG.paths.processed_data_dir / "combined_processed.csv"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Missing processed market data at '{processed_path}'. "
            "Run data collection and preprocessing first."
        )

    df = pd.read_csv(processed_path, parse_dates=["Date"])
    if df.empty:
        raise ValueError(f"Processed market file '{processed_path}' is empty.")

    grouped = {sym: grp.copy() for sym, grp in df.groupby("Symbol")}
    close_wide = build_wide_panel(grouped, "Close")
    returns_wide = build_wide_panel(grouped, "daily_return")
    volume_wide = build_wide_panel(grouped, "Volume")
    return close_wide, returns_wide, volume_wide


@st.cache_data(show_spinner=False)
def load_signal_panels_cached() -> Dict[str, pd.DataFrame]:
    """Load generated alpha signal panels and add equal-weight combined alpha."""
    signals_path = DEFAULT_CONFIG.paths.processed_data_dir / "alpha_signals.csv"
    panels = load_alpha_signals(signals_path)
    panels["combined_alpha"] = combine_alpha_signals(panels)
    return panels


def _filter_by_date_and_symbols(
    df: pd.DataFrame,
    symbols: List[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Filter a Date x Symbol wide panel by date bounds and selected symbols."""
    valid_cols = [c for c in symbols if c in df.columns]
    return df.loc[start_date:end_date, valid_cols]


def _download_csv_button(df: pd.DataFrame, filename: str, label: str) -> None:
    """Render a clean CSV download button for any DataFrame."""
    csv_bytes = df.to_csv(index=True).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
    )


def render_market_overview(
    close_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
) -> None:
    """Page 1: Market Overview."""
    st.header("Market Overview")
    st.caption(
        "Historical NSE equity price trajectories, daily return dispersion, "
        "rolling volatility regimes, and trading volume."
    )

    if close_wide.empty or close_wide.shape[1] == 0:
        st.warning("Select at least one stock symbol to view Market Overview.")
        return

    norm_prices = close_wide.apply(
        lambda s: (s / s.dropna().iloc[0]) * 100.0 if not s.dropna().empty else s
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_price = px.line(
            close_wide,
            title="Closing Prices (INR)",
            labels={"value": "Price (INR)", "variable": "Symbol", "Date": "Date"},
            template=PLOTLY_TEMPLATE,
        )
        fig_price.update_layout(hovermode="x unified")
        st.plotly_chart(fig_price, width="stretch")

    with col2:
        fig_norm = px.line(
            norm_prices,
            title="Normalized Price Performance (Base = 100)",
            labels={"value": "Index (Base 100)", "variable": "Symbol", "Date": "Date"},
            template=PLOTLY_TEMPLATE,
        )
        fig_norm.update_layout(hovermode="x unified")
        st.plotly_chart(fig_norm, width="stretch")

    vol_summary = compute_volatility_summary(
        returns_wide, trading_days_per_year=DEFAULT_CONFIG.market.trading_days_per_year
    )
    volume_summary = compute_volume_summary(volume_wide)
    stock_comp = vol_summary.join(volume_summary)

    st.subheader("Stock Return, Volatility & Volume Summary")
    st.dataframe(stock_comp.round(4), width="stretch")
    _download_csv_button(
        stock_comp, "market_overview_summary.csv", "Download Market Summary (CSV)"
    )

    c3, c4 = st.columns(2)
    with c3:
        rolling_vol = compute_rolling_volatility(returns_wide, windows=(20, 50))
        fig_rvol = px.line(
            rolling_vol[20] * 100.0,
            title="20-Day Rolling Annualized Volatility (%)",
            labels={"value": "Volatility (%)", "variable": "Symbol"},
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_rvol, width="stretch")

    with c4:
        roll_vol_shares = volume_wide.rolling(20, min_periods=20).mean() / 1e6
        fig_volm = px.line(
            roll_vol_shares,
            title="20-Day Rolling Average Volume (Millions)",
            labels={"value": "Volume (M Shares)", "variable": "Symbol"},
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_volm, width="stretch")

    if returns_wide.shape[1] >= 2:
        corr = compute_return_correlation(returns_wide)
        fig_corr = px.imshow(
            corr.round(3),
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title="Daily Return Correlation Matrix",
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_corr, width="stretch")


def render_alpha_research(
    close_wide: pd.DataFrame,
    signal_panels: Dict[str, pd.DataFrame],
    selected_strategy: str,
) -> None:
    """Page 2: Alpha Research."""
    st.header("Alpha Research & Factor Evaluation")
    st.caption(
        "Cross-sectional predictive power (Spearman & Pearson IC), ICIR, "
        "rolling stability, and cross-signal independence."
    )

    if close_wide.shape[1] < 3:
        st.warning(
            "Cross-sectional IC evaluation requires at least 3 selected stocks."
        )
        return

    c_ctrl1, c_ctrl2 = st.columns(2)
    with c_ctrl1:
        horizon = st.selectbox("Forward Return Horizon (days)", [1, 5, 10, 20], index=1)
    with c_ctrl2:
        split_date = st.text_input("In-Sample / Out-of-Sample Split Date", value="2024-01-01")

    core_signals = {
        k: v
        for k, v in signal_panels.items()
        if k in ("momentum_signal", "mean_reversion_signal", "low_volatility_signal")
    }

    try:
        eval_df, ic_series_dict = evaluate_alpha_signals(
            signal_panels=core_signals,
            close_wide=close_wide,
            horizon=int(horizon),
            split_date=split_date.strip() or None,
            min_assets=3,
        )
    except Exception as exc:
        st.error(f"Could not evaluate alpha signals for current selection: {exc}")
        return

    st.subheader("Information Coefficient (IC) Comparison")
    st.dataframe(eval_df.round(4), width="stretch")
    _download_csv_button(
        eval_df, "alpha_ic_evaluation.csv", "Download IC Evaluation Table (CSV)"
    )

    target_sample = "out_of_sample" if "out_of_sample" in eval_df["sample"].values else "full_sample"
    st.subheader(f"Alpha Ranking ({target_sample})")
    ranked = rank_alphas(eval_df, sample=target_sample)
    st.dataframe(ranked.round(4), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        rolling_ic_df = pd.DataFrame(
            {name: compute_rolling_ic(s, window=60) for name, s in ic_series_dict.items()}
        )
        fig_ric = px.line(
            rolling_ic_df,
            title="60-Day Rolling Mean Spearman IC",
            labels={"value": "Rolling IC", "variable": "Signal"},
            template=PLOTLY_TEMPLATE,
        )
        fig_ric.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_ric, width="stretch")

    with col2:
        sig_corr = compute_signal_correlation_matrix(core_signals, method="spearman")
        fig_scorr = px.imshow(
            sig_corr.round(3),
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title="Cross-Signal Spearman Correlation Heatmap",
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_scorr, width="stretch")

    if selected_strategy in signal_panels:
        st.subheader(f"Latest Cross-Sectional Signal Values: {selected_strategy}")
        st.dataframe(signal_panels[selected_strategy].dropna(how="all").tail(10).round(4), width="stretch")


def render_portfolio_analysis(
    signal_panels: Dict[str, pd.DataFrame],
    returns_wide: pd.DataFrame,
    portfolio_cfg: PortfolioConfig,
    selected_strategy: str,
) -> None:
    """Page 3: Portfolio Analysis."""
    st.header("Portfolio Analysis")
    st.caption(
        "Lagged top-ranked long-only portfolio allocation, equal-weight capping, "
        "rebalancing events, and strategy comparison."
    )

    summary_df, port_results = compare_alpha_portfolios(
        signal_panels=signal_panels,
        returns_wide=returns_wide,
        config=portfolio_cfg,
        include_combined=False,
    )

    st.subheader("Gross Portfolio Strategy Comparison (Before Costs)")
    st.dataframe(summary_df.round(4), width="stretch")
    _download_csv_button(
        summary_df, "portfolio_comparison.csv", "Download Portfolio Comparison (CSV)"
    )

    res = port_results[selected_strategy]
    active_weights = res.weights.loc[res.holdings_count > 0]

    col1, col2 = st.columns(2)
    with col1:
        if not active_weights.empty:
            fig_w = px.area(
                active_weights,
                title=f"Historical Portfolio Weights: {selected_strategy}",
                labels={"value": "Weight", "variable": "Symbol"},
                template=PLOTLY_TEMPLATE,
            )
            st.plotly_chart(fig_w, width="stretch")

    with col2:
        latest_w = active_weights.iloc[-1] if not active_weights.empty else res.weights.iloc[-1]
        latest_df = latest_w[latest_w > 0].reset_index()
        latest_df.columns = ["Symbol", "Weight"]
        st.subheader(f"Latest Selected Holdings ({selected_strategy})")
        if latest_df.empty:
            st.info("No active holdings on the latest date.")
        else:
            st.dataframe(latest_df.round(4), width="stretch")

    rebal_dates = res.turnover[res.turnover > 0]
    rebal_hist = res.weights.loc[rebal_dates.index].copy()
    rebal_hist["one_way_turnover"] = rebal_dates
    st.subheader(f"Recent Rebalancing History ({selected_strategy})")
    st.dataframe(rebal_hist.tail(15).round(4), width="stretch")
    _download_csv_button(
        rebal_hist,
        f"rebalance_history_{selected_strategy}.csv",
        "Download Rebalancing History (CSV)",
    )


def render_backtesting(
    bt_results: Dict[str, BacktestResult],
    selected_strategy: str,
) -> None:
    """Page 4: Backtesting."""
    st.header("Historical Backtesting")
    st.caption(
        "After-cost equity curves, benchmark comparison, cumulative returns, "
        "transaction costs, and turnover diagnostics."
    )

    summary_df = compare_backtests(bt_results)
    st.subheader("After-Cost Backtest Summary")
    st.dataframe(summary_df.round(4), width="stretch")
    _download_csv_button(
        summary_df, "backtest_summary.csv", "Download Backtest Summary (CSV)"
    )

    first_res = next(iter(bt_results.values()))
    eq_df = pd.DataFrame({name: res.equity_curve for name, res in bt_results.items()})
    eq_df["Benchmark (Equal-Weight)"] = first_res.benchmark_equity_curve

    fig_eq = px.line(
        eq_df,
        title="Net Equity Curve (INR, After Transaction Costs & Slippage)",
        labels={"value": "Portfolio Value (INR)", "variable": "Strategy"},
        template=PLOTLY_TEMPLATE,
    )
    fig_eq.update_layout(hovermode="x unified")
    st.plotly_chart(fig_eq, width="stretch")

    sel_res = bt_results[selected_strategy]
    col1, col2 = st.columns(2)
    with col1:
        cum_df = pd.DataFrame(
            {
                selected_strategy: sel_res.cumulative_returns * 100.0,
                "Benchmark": sel_res.benchmark_cumulative_returns * 100.0,
            }
        )
        fig_cum = px.line(
            cum_df,
            title=f"Cumulative Net Return (%): {selected_strategy} vs Benchmark",
            labels={"value": "Cumulative Return (%)", "variable": "Series"},
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_cum, width="stretch")

    with col2:
        cost_to_df = pd.DataFrame(
            {
                "Cumulative Cost (%)": sel_res.transaction_costs.cumsum() * 100.0,
                "Daily Turnover (%)": sel_res.turnover * 100.0,
            }
        )
        fig_cost = px.line(
            cost_to_df,
            title=f"Transaction Costs & Turnover: {selected_strategy}",
            labels={"value": "Percentage (%)", "variable": "Metric"},
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_cost, width="stretch")


def render_risk_analysis(
    bt_results: Dict[str, BacktestResult],
    selected_strategy: str,
    risk_free_rate: float,
) -> None:
    """Page 5: Risk Analysis."""
    st.header("Risk & Performance Analysis")
    st.caption(
        "Risk-adjusted return ratios, underwater drawdowns, rolling Sharpe, "
        "and benchmark-relative risk attribution."
    )

    comp_df = build_strategy_comparison_table(
        bt_results, risk_free_rate_annual=risk_free_rate
    )
    sel_row = comp_df.loc[comp_df["strategy"] == selected_strategy].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sharpe Ratio", f"{sel_row['sharpe_ratio']:.3f}")
    m2.metric("Sortino Ratio", f"{sel_row['sortino_ratio']:.3f}")
    m3.metric("Maximum Drawdown", f"{sel_row['max_drawdown'] * 100:.2f}%")
    m4.metric("Annualized Volatility", f"{sel_row['annualized_volatility'] * 100:.2f}%")

    st.subheader("Full Risk & Benchmark-Relative Comparison")
    st.dataframe(comp_df.round(4), width="stretch")
    _download_csv_button(
        comp_df, "risk_performance_summary.csv", "Download Risk Summary (CSV)"
    )

    first_res = next(iter(bt_results.values()))
    dd_df = pd.DataFrame({name: res.drawdown * 100.0 for name, res in bt_results.items()})
    dd_df["Benchmark"] = first_res.benchmark_drawdown * 100.0

    col1, col2 = st.columns(2)
    with col1:
        fig_dd = px.line(
            dd_df,
            title="Underwater Drawdown Curve (%)",
            labels={"value": "Drawdown (%)", "variable": "Strategy"},
            template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig_dd, width="stretch")

    with col2:
        rsharpe_df = pd.DataFrame(
            {
                name: compute_rolling_sharpe(
                    res.daily_net_returns, window=126, risk_free_rate_annual=risk_free_rate
                )
                for name, res in bt_results.items()
            }
        )
        fig_rs = px.line(
            rsharpe_df,
            title="126-Day Rolling Annualized Sharpe Ratio",
            labels={"value": "Rolling Sharpe", "variable": "Strategy"},
            template=PLOTLY_TEMPLATE,
        )
        fig_rs.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_rs, width="stretch")


@st.cache_data(show_spinner="Running out-of-sample & walk-forward validation...")
def _run_validation_cached(
    _signal_panels: Dict[str, pd.DataFrame],
    _returns_wide: pd.DataFrame,
    selected_strategy: str,
    top_n: int,
    max_weight: float,
    rebalance_freq: str,
    tc_bps: float,
    slip_bps: float,
    start_str: str,
    end_str: str,
    symbols_key: Tuple[str, ...],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Cached wrapper for heavy validation computations in dashboard."""
    p_cfg = PortfolioConfig(
        top_n=top_n,
        max_weight=max_weight,
        rebalance_freq=rebalance_freq,
        execution_lag=1,
    )
    b_cfg = BacktestSimulationConfig(
        initial_capital=DEFAULT_CONFIG.backtest.initial_capital,
        transaction_cost_bps=tc_bps,
        slippage_bps=slip_bps,
        risk_free_rate_annual=DEFAULT_CONFIG.backtest.risk_free_rate_annual,
    )
    wf_cfg = WalkForwardConfig(train_window=504, test_window=126, step_size=252)

    report_df = generate_validation_report(
        signal_panels=_signal_panels,
        returns_wide=_returns_wide,
        portfolio_config=p_cfg,
        backtest_config=b_cfg,
        wf_config=wf_cfg,
    )
    wf_df = run_walk_forward_validation(
        selected_strategy,
        _signal_panels[selected_strategy],
        _returns_wide,
        wf_config=wf_cfg,
        portfolio_config=p_cfg,
        backtest_config=b_cfg,
    )
    cost_sens = run_transaction_cost_sensitivity(
        selected_strategy,
        _signal_panels[selected_strategy],
        _returns_wide,
        cost_bps_grid=(0.0, 5.0, 10.0, 15.0, 25.0, 40.0),
        portfolio_config=p_cfg,
        initial_capital=b_cfg.initial_capital,
        risk_free_rate_annual=b_cfg.risk_free_rate_annual,
    )
    param_sens: Optional[pd.DataFrame] = None
    try:
        _, val_ret, _ = split_chronological(_returns_wide)
        is_end = val_ret.index.max()
        param_sens = run_parameter_sensitivity(
            selected_strategy,
            _signal_panels[selected_strategy].loc[:is_end],
            _returns_wide.loc[:is_end],
            top_n_grid=(1, 2, 3),
            rebalance_grid=("D", "W", "ME"),
            max_weight=p_cfg.max_weight,
            backtest_config=b_cfg,
        )
    except Exception:
        param_sens = None

    return report_df, wf_df, cost_sens, param_sens


def render_validation(
    signal_panels: Dict[str, pd.DataFrame],
    returns_wide: pd.DataFrame,
    portfolio_cfg: PortfolioConfig,
    backtest_cfg: BacktestSimulationConfig,
    selected_strategy: str,
) -> None:
    """Page 6: Validation."""
    st.header("Statistical Validation & Bias Audit")
    st.caption(
        "Out-of-sample generalization, walk-forward folds, bootstrap confidence "
        "intervals, cost/parameter sensitivity, and bias limitations."
    )

    if len(returns_wide) < 650:
        st.warning(
            "Selected date range is too short for default 504d/126d walk-forward "
            "validation. Widen the date filter to at least ~650 trading days."
        )
        return

    try:
        report_df, wf_df, cost_sens, param_sens = _run_validation_cached(
            signal_panels,
            returns_wide,
            selected_strategy=selected_strategy,
            top_n=portfolio_cfg.top_n,
            max_weight=portfolio_cfg.max_weight,
            rebalance_freq=portfolio_cfg.rebalance_freq,
            tc_bps=backtest_cfg.transaction_cost_bps,
            slip_bps=backtest_cfg.slippage_bps,
            start_str=str(returns_wide.index.min().date()),
            end_str=str(returns_wide.index.max().date()),
            symbols_key=tuple(returns_wide.columns),
        )
        st.subheader("Out-of-Sample & Multiple-Testing Validation Report")
        st.dataframe(report_df.round(4), width="stretch")
        _download_csv_button(
            report_df, "validation_report.csv", "Download Validation Report (CSV)"
        )

        st.subheader(f"Walk-Forward Fold Results: {selected_strategy}")
        st.dataframe(wf_df.round(4), width="stretch")
    except Exception as exc:
        st.error(f"Validation run error: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        fig_cs = px.line(
            cost_sens,
            x="total_cost_bps",
            y="net_sharpe",
            markers=True,
            title=f"Transaction Cost Sensitivity ({selected_strategy})",
            labels={"total_cost_bps": "Total One-Way Cost (bps)", "net_sharpe": "Net Sharpe"},
            template=PLOTLY_TEMPLATE,
        )
        fig_cs.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_cs, width="stretch")

    with col2:
        if param_sens is not None:
            st.subheader("Parameter Sensitivity (Training/Validation Only)")
            st.dataframe(param_sens.round(4), width="stretch")
        else:
            st.info("Parameter sensitivity unavailable for current slice.")

    st.subheader("Validation Warnings & Research Limitations")
    for bias_name, explanation in BIAS_DOCUMENTATION.items():
        st.warning(f"**{bias_name.replace('_', ' ').title()}:** {explanation}")


def main() -> None:
    """Main Streamlit application entry point."""
    _configure_page()
    st.title("AlphaForge — Quantitative Alpha Research & Backtesting")

    try:
        close_wide, returns_wide, volume_wide = load_processed_market_data()
        signal_panels_raw = load_signal_panels_cached()
    except (FileNotFoundError, ValueError, Exception) as exc:
        st.error(
            f"Unable to load processed AlphaForge research datasets: {exc}\n\n"
            "Ensure raw data is downloaded (`python main.py`), preprocessed, and "
            "alpha signals are generated in `data/processed/`."
        )
        return

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Select Module", PAGES, index=0)

        st.divider()
        st.header("Universe & Date Filters")
        all_symbols = list(close_wide.columns)
        selected_symbols = st.multiselect(
            "Stocks", all_symbols, default=all_symbols
        )

        min_dt = close_wide.index.min().date()
        max_dt = close_wide.index.max().date()
        date_range = st.date_input(
            "Date Range", value=(min_dt, max_dt), min_value=min_dt, max_value=max_dt
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_ts = pd.Timestamp(date_range[0])
            end_ts = pd.Timestamp(date_range[1])
        else:
            start_ts = pd.Timestamp(min_dt)
            end_ts = pd.Timestamp(max_dt)

        st.divider()
        st.header("Strategy & Execution")
        strategy_names = list(signal_panels_raw.keys())
        selected_strategy = st.selectbox(
            "Primary Alpha Strategy",
            strategy_names,
            index=strategy_names.index("low_volatility_signal")
            if "low_volatility_signal" in strategy_names
            else 0,
        )
        top_n = st.slider(
            "Top-N Stocks", min_value=1, max_value=max(1, len(selected_symbols)), value=min(2, max(1, len(selected_symbols)))
        )
        rebalance_freq = st.selectbox("Rebalance Frequency", ["W", "ME", "D"], index=0)
        tc_bps = st.number_input("Transaction Cost (bps)", min_value=0.0, max_value=100.0, value=float(DEFAULT_CONFIG.backtest.transaction_cost_bps), step=1.0)
        slip_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=100.0, value=float(DEFAULT_CONFIG.backtest.slippage_bps), step=1.0)

    if not selected_symbols:
        st.warning("Please select at least one stock in the sidebar.")
        return

    close_filt = _filter_by_date_and_symbols(close_wide, selected_symbols, start_ts, end_ts)
    ret_filt = _filter_by_date_and_symbols(returns_wide, selected_symbols, start_ts, end_ts)
    vol_filt = _filter_by_date_and_symbols(volume_wide, selected_symbols, start_ts, end_ts)
    sig_filt = {
        name: _filter_by_date_and_symbols(panel, selected_symbols, start_ts, end_ts)
        for name, panel in signal_panels_raw.items()
    }

    portfolio_cfg = PortfolioConfig(
        top_n=int(top_n),
        max_weight=0.50 if top_n >= 2 else 1.0,
        rebalance_freq=rebalance_freq,
        execution_lag=1,
    )
    backtest_cfg = BacktestSimulationConfig(
        initial_capital=DEFAULT_CONFIG.backtest.initial_capital,
        transaction_cost_bps=float(tc_bps),
        slippage_bps=float(slip_bps),
        risk_free_rate_annual=DEFAULT_CONFIG.backtest.risk_free_rate_annual,
    )

    if page == "Market Overview":
        render_market_overview(close_filt, ret_filt, vol_filt)
    elif page == "Alpha Research":
        render_alpha_research(close_filt, sig_filt, selected_strategy)
    elif page == "Portfolio Analysis":
        render_portfolio_analysis(sig_filt, ret_filt, portfolio_cfg, selected_strategy)
    elif page in ("Backtesting", "Risk Analysis"):
        bt_results = {
            name: backtest_alpha_strategy(
                name, panel, ret_filt, portfolio_config=portfolio_cfg, backtest_config=backtest_cfg
            )
            for name, panel in sig_filt.items()
        }
        if page == "Backtesting":
            render_backtesting(bt_results, selected_strategy)
        else:
            render_risk_analysis(
                bt_results, selected_strategy, backtest_cfg.risk_free_rate_annual
            )
    elif page == "Validation":
        render_validation(
            sig_filt, ret_filt, portfolio_cfg, backtest_cfg, selected_strategy
        )


if __name__ == "__main__":
    main()
