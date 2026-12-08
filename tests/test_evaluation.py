"""Unit tests for src.evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.evaluation import (
    EvaluationError,
    apply_multiple_testing_correction,
    compute_forward_returns,
    compute_ic_series,
    compute_rolling_ic,
    compute_signal_correlation_matrix,
    evaluate_alpha_signals,
    plot_ic_comparison,
    plot_rolling_ic,
    plot_signal_correlation_heatmap,
    rank_alphas,
    summarize_ic_series,
)


def _make_aligned_signal_and_prices(
    n_days: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic prices and a signal that ranks future returns."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    # Asset A grows fastest, B medium, C slowest, D flat.
    close_wide = pd.DataFrame(
        {
            "A": 100.0 * (1.003 ** np.arange(n_days)),
            "B": 100.0 * (1.002 ** np.arange(n_days)),
            "C": 100.0 * (1.001 ** np.arange(n_days)),
            "D": np.full(n_days, 100.0),
        },
        index=dates,
    )
    # Signal aligns monotonically with forward returns: A > B > C > D.
    perfect_signal = pd.DataFrame(
        {
            "A": np.full(n_days, 4.0),
            "B": np.full(n_days, 3.0),
            "C": np.full(n_days, 2.0),
            "D": np.full(n_days, 1.0),
        },
        index=dates,
    )
    inverse_signal = -perfect_signal
    return close_wide, perfect_signal, inverse_signal


def test_forward_returns_date_alignment() -> None:
    """Verify forward return at date t equals P_{t+h}/P_t - 1 and last h rows are NaN."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    close_wide = pd.DataFrame(
        {"A": [100.0, 105.0, 110.0, 120.0, 125.0, 130.0]},
        index=dates,
    )
    fwd_2d = compute_forward_returns(close_wide, horizon=2)

    # At t=0 (100 -> 110), forward 2-day return is 0.10.
    assert fwd_2d.iloc[0]["A"] == pytest.approx(0.10)
    # At t=1 (105 -> 120), forward 2-day return is 120/105 - 1.
    assert fwd_2d.iloc[1]["A"] == pytest.approx((120.0 / 105.0) - 1.0)
    # Last 2 rows have no future horizon and must be NaN.
    assert fwd_2d.iloc[-2:].isna().all().all()


def test_spearman_and_pearson_ic_and_summary() -> None:
    """Verify Spearman Rank IC, Pearson IC, ICIR, and t-test calculations."""
    close_wide, perfect_sig, inverse_sig = _make_aligned_signal_and_prices(60)
    fwd = compute_forward_returns(close_wide, horizon=5)

    sp_ic = compute_ic_series(perfect_sig, fwd, method="spearman", min_assets=3)
    pe_ic = compute_ic_series(perfect_sig, fwd, method="pearson", min_assets=3)
    inv_ic = compute_ic_series(inverse_sig, fwd, method="spearman", min_assets=3)

    assert sp_ic.dropna().iloc[0] == pytest.approx(1.0)
    assert pe_ic.dropna().iloc[0] > 0.9
    assert inv_ic.dropna().iloc[0] == pytest.approx(-1.0)

    # Add tiny deterministic variation to test summarize_ic_series t-test.
    noisy_ic = pd.Series(
        [0.10, 0.15, 0.08, 0.12, 0.20, 0.05, 0.14, 0.11],
        index=pd.bdate_range("2024-01-01", periods=8),
    )
    stats_dict = summarize_ic_series(noisy_ic, horizon=5)
    assert stats_dict["n_periods"] == 8
    assert stats_dict["mean_ic"] == pytest.approx(noisy_ic.mean())
    assert stats_dict["ic_std"] == pytest.approx(noisy_ic.std(ddof=1))
    assert stats_dict["icir"] == pytest.approx(noisy_ic.mean() / noisy_ic.std(ddof=1))
    assert stats_dict["p_value"] < 0.01


def test_multiple_testing_correction_and_rolling_ic() -> None:
    """Verify Benjamini-Hochberg p-value adjustment and rolling IC."""
    df = pd.DataFrame(
        {
            "signal": ["sig1", "sig2", "sig3"],
            "p_value": [0.001, 0.03, 0.40],
        }
    )
    corrected = apply_multiple_testing_correction(df, method="fdr_bh", alpha=0.05)
    assert (corrected["p_value_adjusted"] >= corrected["p_value"]).all()
    assert bool(corrected.loc[0, "is_significant"]) is True
    assert bool(corrected.loc[2, "is_significant"]) is False

    ic_series = pd.Series(
        np.linspace(-0.1, 0.2, 40),
        index=pd.bdate_range("2024-01-01", periods=40),
    )
    rolling = compute_rolling_ic(ic_series, window=15)
    assert pd.notna(rolling.iloc[-1])


def test_evaluate_signals_is_oos_split_and_plots(tmp_path: Path) -> None:
    """Verify full evaluation pipeline with IS/OOS split, ranking, and plots."""
    close_wide, perfect_sig, inverse_sig = _make_aligned_signal_and_prices(90)
    rng = np.random.default_rng(42)
    noise_sig = pd.DataFrame(
        rng.normal(size=close_wide.shape),
        index=close_wide.index,
        columns=close_wide.columns,
    )

    panels = {
        "momentum": perfect_sig + noise_sig * 0.05,
        "mean_reversion": inverse_sig + noise_sig * 0.05,
        "low_volatility": noise_sig,
    }
    split_dt = close_wide.index[45].strftime("%Y-%m-%d")

    eval_df, ic_dict = evaluate_alpha_signals(
        panels, close_wide, horizon=5, split_date=split_dt, min_assets=3
    )

    assert set(eval_df["sample"].unique()) == {"in_sample", "out_of_sample"}
    assert "p_value_adjusted" in eval_df.columns

    ranked = rank_alphas(eval_df, sample="out_of_sample")
    assert ranked.iloc[0]["rank"] == 1

    corr = compute_signal_correlation_matrix(panels)
    assert corr.shape == (3, 3)

    p1 = tmp_path / "ic_comp.png"
    p2 = tmp_path / "rolling_ic.png"
    p3 = tmp_path / "sig_corr.png"
    plot_ic_comparison(eval_df, output_path=p1)
    plot_rolling_ic(ic_dict, window=20, split_date=split_dt, output_path=p2)
    plot_signal_correlation_heatmap(corr, output_path=p3)
    assert p1.exists() and p2.exists() and p3.exists()

    with pytest.raises(EvaluationError):
        evaluate_alpha_signals({}, close_wide)
