# AlphaForge — Quantitative Alpha Research & Backtesting Report

> **Research Disclaimer:** AlphaForge is an educational historical research and simulation platform. It is **not** production-ready and is **not** suitable for live trading or capital deployment. All results below are historical simulations subject to survivorship bias, small-universe constraints, and modeling assumptions.

---

## 1. Executive Summary

This report documents the end-to-end design, mathematical formulation, empirical evaluation, backtesting, and statistical validation of three systematic equity alpha strategies—**Momentum**, **Mean Reversion**, and **Low Volatility** (plus an equal-weighted **Combined Alpha**)—tested on five large-cap Indian NSE equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`) over `2020-01-01` to `2026-12-08` (1,717 trading days).

Key empirical findings (after `10` bps one-way transaction costs + `5` bps slippage):
- **Turnover Dominated High-Frequency Signals:** `momentum_signal` (`+46.78%` gross), `mean_reversion_signal` (`+66.31%` gross), and `combined_alpha` (`+73.89%` gross) generated positive gross returns before costs, but high annualized turnover (`47.79x`–`56.70x`) produced cumulative costs of `97.67%`–`115.89%`, resulting in negative net returns (`-44.76%` to `-45.47%`).
- **Low Volatility Outperformed Full-Sample, But Failed Out-of-Sample:** `low_volatility_signal` achieved `+413.31%` total net return (`+27.13%` CAGR, `0.9840` net Sharpe, `-27.71%` max drawdown) over the full period vs. `+97.94%` for the Equal-Weight benchmark. However, in strict chronological validation (`60%` train / `20%` validation / `20%` final test), its final OOS Sharpe dropped from `+1.3087` (IS) to `-0.4639` (OOS), `95%` block-bootstrap Sharpe CI spanned `[-2.33, +1.26]`, and the OOS FDR-adjusted p-value was `0.5882` (not statistically significant).
- **Conclusion:** None of the tested strategies demonstrated statistically reliable out-of-sample alpha on this 5-stock universe after transaction costs and multiple-testing correction.

---

## 2. Research Objective

To build a modular, look-ahead-free quantitative research pipeline that:
1. Ingests and cleans historical Indian equity OHLCV data without introducing artificial price movements or future leakage.
2. Formulates distinct economic hypotheses as causal cross-sectional alpha signals.
3. Evaluates signal predictive power via Information Coefficient (IC / Rank IC) and multiple-testing correction.
4. Translates signals into constrained, lagged long-only portfolios and simulates historical execution with realistic transaction costs and slippage.
5. Audits out-of-sample robustness via chronological splits, walk-forward validation, block-bootstrap confidence intervals, and sensitivity sweeps.

---

## 3. Problem Statement

Backtests frequently appear profitable on paper due to look-ahead bias, survivorship bias, ignored transaction costs, or overfitting to a single historical regime. The core research question is:

> *Do simple Momentum, Mean-Reversion, and Low-Volatility cross-sectional signals produce statistically significant, cost-resilient out-of-sample risk-adjusted returns on large-cap Indian equities?*

---

## 4. Dataset Description

- **Source:** `yfinance` (`auto_adjust=False`, educational historical market data).
- **Universe:** 5 NSE mega-cap equities:
  - `HDFCBANK.NS` (Banking)
  - `ICICIBANK.NS` (Banking)
  - `INFY.NS` (Information Technology)
  - `RELIANCE.NS` (Energy / Conglomerate)
  - `TCS.NS` (Information Technology)
- **Date Range:** `2020-01-01` to `2026-12-08` (`1,717` aligned trading days; `1,716` daily return observations per stock).
- **Fields:** `Date`, `Open`, `High`, `Low`, `Close`, `Volume`, `Symbol`.
- **Raw Data Storage:** `data/raw/<SYMBOL>.csv`.

---

## 5. Data Preprocessing Methodology

Implemented in `src/preprocessing.py`:
- **Chronological Sorting & Deduplication:** Sorted ascending by `Date` and deduplicated `(Date, Symbol)` pairs.
- **OHLC & Price/Volume Validation:** Verified $P > 0$, $\text{Volume} \ge 0$, and structural bounds ($\text{High} \ge \max(\text{Open}, \text{Close}, \text{Low})$, $\text{Low} \le \min(\text{Open}, \text{Close}, \text{High})$). Invalid bars were nullified (`NaN`) rather than guessed.
- **Strict No-Lookahead Missing Value Policy:** Backward-fill (`bfill`) is prohibited. Price forward-fill is strictly bounded (`max_ffill_gap=2`) to avoid artificial zero-volatility plateaus; `Volume` is never forward-filled; unusual market moves are preserved intact.
- **Return Conventions:**
  - Simple daily return: $R_t = P_t / P_{t-1} - 1$ (`pct_change(fill_method=None)`)
  - Log return: $r_t = \ln(P_t / P_{t-1})$
  - Rolling returns: $R_{t,k} = P_t / P_{t-k} - 1$ for $k \in \{5, 21, 63\}$.

---

## 6. Exploratory Data Analysis

Implemented in `src/features.py` and `notebooks/01_exploratory_data_analysis.ipynb`:

| Symbol | Observations | Ann. Return | Ann. Volatility | Skewness | Excess Kurtosis | Mean Daily Volume |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ICICIBANK.NS` | 1,716 | 20.85% | 28.92% | -0.3338 | 12.8405 | 17,644,272 |
| `RELIANCE.NS` | 1,716 | 13.47% | 27.87% | +0.4914 | 11.2243 | 17,799,786 |
| `INFY.NS` | 1,716 | 11.53% | 28.37% | +0.0871 | 5.0817 | 8,250,933 |
| `HDFCBANK.NS` | 1,716 | 7.83% | 25.61% | -0.1729 | 8.2255 | 27,014,958 |
| `TCS.NS` | 1,716 | 6.20% | 25.11% | +0.0689 | 4.5800 | 2,896,949 |

- **Fat Tails:** All 5 stocks exhibit high excess kurtosis (`4.58` to `12.84`); `86` tail observations exceeded $|z| \ge 3.5$ (led by March 2020 COVID-19 volatility, e.g., `ICICIBANK.NS` `-17.85%` on `2020-03-23`).
- **Sector Clustering:** Strongest daily return correlations are intra-sector: `INFY.NS`–`TCS.NS` (`0.725`) and `HDFCBANK.NS`–`ICICIBANK.NS` (`0.624`), vs. `0.284`–`0.432` cross-sector.

![Closing Prices](figures/closing_prices.png)
![Daily Return Distributions](figures/daily_return_distributions.png)
![Return Correlation Heatmap](figures/return_correlation_heatmap.png)

---

## 7. Momentum Alpha

- **Economic Hypothesis:** Behavioral underreaction and institutional flow persistence can cause recent relative winners to continue outperforming over short-to-medium horizons.
- **Mathematical Formula:**
  $$M_{i,t}^{(k)} = \frac{P_{i,t}}{P_{i,t-k}} - 1, \quad k \in \{5, 20, 60\}$$
  Each horizon is cross-sectionally z-scored, averaged, and re-standardized into `momentum_signal`.
- **Implementation:** `compute_momentum_features` in `src/alpha_signals.py`.
- **Statistical Evaluation (5-day forward return, IS `< 2024-01-01`, OOS `>= 2024-01-01`):**
  - **In-Sample (`n=987`):** Spearman Mean IC = `-0.0466`, ICIR = `-0.0879`, FDR adj. $p = 0.0175$ (statistically negative—short-term reversal dominated).
  - **Out-of-Sample (`n=720`):** Spearman Mean IC = `-0.0218`, ICIR = `-0.0412`, FDR adj. $p = 0.4039$ (not significant).

---

## 8. Mean-Reversion Alpha

- **Economic Hypothesis:** Temporary liquidity or sentiment imbalances push prices away from their recent average before reverting toward short-term equilibrium.
- **Mathematical Formula:**
  $$Z_{i,t} = \frac{P_{i,t} - \text{MA}_{20}(P_{i,t})}{\text{SD}_{20}(P_{i,t})}, \quad MR_{i,t} = -Z_{i,t}$$
  Standardized cross-sectionally into `mean_reversion_signal`.
- **Implementation:** `compute_mean_reversion_features` in `src/alpha_signals.py`.
- **Statistical Evaluation (5-day forward return):**
  - **In-Sample (`n=973`):** Spearman Mean IC = `+0.0400`, ICIR = `+0.0765`, FDR adj. $p = 0.0259$.
  - **Out-of-Sample (`n=720`):** Spearman Mean IC = `-0.0056`, ICIR = `-0.0103`, FDR adj. $p = 0.7824$ (signal decayed completely OOS).

---

## 9. Low-Volatility Alpha

- **Economic Hypothesis:** Lower-volatility stocks historically exhibit different risk-adjusted return characteristics (empirical low-volatility / defensive effect).
- **Mathematical Formula:**
  $$\sigma_{i,t}^{(k)} = \sqrt{252}\,\text{SD}_{k}(r_{i,t}), \quad k \in \{20, 60\}$$
  $$\text{LowVol}_{i,t} = \text{Rank}_{\text{cs}}\!\left(-\sigma_{i,t}^{(60)}\right) - \overline{\text{Rank}}_{\text{cs}}$$
- **Implementation:** `compute_low_volatility_features` in `src/alpha_signals.py`.
- **Statistical Evaluation (5-day forward return):**
  - **In-Sample (`n=932`):** Spearman Mean IC = `+0.0191`, ICIR = `+0.0361`, FDR adj. $p = 0.2706$ (not significant IS).
  - **Out-of-Sample (`n=720`):** Spearman Mean IC = `+0.0938`, ICIR = `+0.1648`, Ann. ICIR = `+1.1697`, FDR adj. $p < 0.0001$ (strongest cross-sectional 5d rank IC OOS, though concentrated in specific 2024–2026 trends).

![Alpha IC Comparison](figures/alpha_ic_comparison.png)
![Alpha Rolling IC](figures/alpha_rolling_ic.png)
![Alpha Signal Correlation](figures/alpha_signal_correlation.png)

---

## 10. Portfolio Construction

Implemented in `src/portfolio.py`:
- **Execution Lag:** `execution_lag = 1` trading day (signal at $t-1$ close determines holdings on day $t$).
- **Selection & Weighting:** Long-only top `2` ranked stocks (`top_n = 2`), equal weight `0.50` (`max_weight = 0.50`), gross exposure $\le 1.0$ (no leverage).
- **Unavailable Stock Handling:** Stocks with `NaN` returns on rebalance dates are excluded.
- **Rebalancing:** Weekly (`"W"`) with natural weight drift between rebalances.

---

## 11. Backtesting Methodology

Implemented in `src/backtest.py`:
- Initial capital: `₹1,000,000`.
- Daily gross return: $R_{p,t}^{\text{gross}} = \sum_i w_{i,t} r_{i,t}$.
- Daily net return: $R_{p,t}^{\text{net}} = R_{p,t}^{\text{gross}} - \text{Cost}_t$.
- Benchmark: Equal-weight universe across the 5 NSE stocks (`+97.94%` total return, `+10.54%` CAGR, `-37.43%` max drawdown).

---

## 12. Transaction Cost Assumptions

- **Commission / Statutory Fees:** `10.0` bps one-way.
- **Slippage:** `5.0` bps one-way (`15.0` bps total).
- **Cost Formula:** $\text{Cost}_t = 0.0015 \times \sum_i |w_{i,t} - w_{i,t-1}^{\text{eod}}|$ applied strictly to actual traded weight changes.

---

## 13. Sharpe Ratio and Risk Analysis

Implemented in `src/risk_metrics.py` (`rf = 6.5%` annual, `252` trading days/year):

| Strategy | Total Net Return | Ann. Return (CAGR) | Ann. Vol | Sharpe | Sortino | Max Drawdown | Calmar | Ann. Turnover | Info Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `low_volatility_signal` | +413.31% | +27.13% | 19.79% | 0.9840 | 1.5053 | -27.71% | 0.9792 | 10.62x | +0.9307 |
| `Benchmark (Equal-Weight)` | +97.94% | +10.54% | 19.68% | 0.2778 | 0.3889 | -37.43% | 0.2816 | 0.00x | — |
| `momentum_signal` | -44.76% | -8.34% | 22.07% | -0.5787 | -0.7995 | -65.56% | -0.1272 | 47.79x | -1.4490 |
| `mean_reversion_signal` | -44.83% | -8.36% | 23.79% | -0.5205 | -0.7010 | -61.77% | -0.1353 | 53.97x | -1.4041 |
| `combined_alpha` | -45.47% | -8.52% | 21.38% | -0.6130 | -0.8220 | -58.78% | -0.1449 | 56.70x | -1.5639 |

![Equity Curves](figures/risk_equity_curves.png)
![Drawdown Chart](figures/risk_drawdown_chart.png)
![Risk Return Scatter](figures/risk_return_scatter.png)

---

## 14. Walk-Forward Validation

Implemented in `src/validation.py` (`504`-day train, `126`-day OOS test, `126`-day step, including `15` bps costs):

| Strategy | IS Net Sharpe (80%) | Final OOS Sharpe (20%) | OOS Return | Overfit Flag | WF Mean OOS Sharpe | WF Positive Folds | OOS 95% Sharpe CI | OOS FDR p-val |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `low_volatility_signal` | +1.3087 | -0.4639 | -4.45% | True | +0.1979 | 55.56% | [-2.33, +1.26] | 0.5882 |
| `momentum_signal` | -0.3102 | -1.8391 | -34.22% | True | -1.2670 | 11.11% | [-3.83, -0.20] | 0.0647 |
| `mean_reversion_signal` | -0.3924 | -1.0644 | -22.96% | True | -1.0239 | 22.22% | [-2.83, +0.48] | 0.2860 |
| `combined_alpha` | -0.3046 | -2.0774 | -36.59% | True | -0.9343 | 22.22% | [-3.81, -0.59] | 0.0629 |

---

## 15. Robustness Testing

Transaction cost sensitivity on `low_volatility_signal` (full sample) showed gradual degradation rather than an immediate cliff:
- `0` bps: Net Return `+537.87%`, Sharpe `1.1465`
- `10` bps: Net Return `+451.88%`, Sharpe `1.0382`
- `15` bps: Net Return `+413.31%`, Sharpe `0.9840`
- `25` bps: Net Return `+344.02%`, Sharpe `0.8753`
- `40` bps: Net Return `+257.12%`, Sharpe `0.7123`

However, its final 20% chronological OOS slice (`-0.4639` Sharpe) demonstrates regime sensitivity even at `15` bps.

---

## 16. Comparison of All Three Strategies

- **Momentum & Mean Reversion:** Both suffered from excessive weekly turnover (`47.79x` and `53.97x`/yr) and negative OOS IC/Sharpe. They are strongly negatively correlated (`-0.740`), so equal-weighting them (`combined_alpha`) did not create durable net alpha.
- **Low Volatility:** Nearly orthogonal to Momentum (`+0.089`) and Mean Reversion (`-0.059`), with `4.5x` lower turnover (`10.62x`/yr). While it delivered the best full-sample net Sharpe (`0.9840`), it failed OOS validation in the final `20%` window.

---

## 17. Limitations

1. **Survivorship Bias:** Backtesting 5 currently surviving NSE mega-caps back to 2020 excludes delisted or distressed companies.
2. **Tiny Cross-Sectional Breadth:** Selecting `top_n=2` from `5` stocks yields concentrated portfolios and noisy daily cross-sectional IC (`std ~0.53`).
3. **Educational Data Source:** `yfinance` data is unverified against official NSE corporate-action/tick feeds.
4. **Execution Simplifications:** Assumes fills at daily close-to-close with fixed linear slippage (`5` bps), ignoring market impact and short-sale/tax-lot mechanics.

---

## 18. Conclusion

- **What CAN be concluded:** The AlphaForge pipeline enforces strict causality, realistic cost accounting, and honest statistical validation. High-turnover signals (`momentum`, `mean_reversion`) are unviable on weekly rebalancing at `15` bps cost, and even lower-turnover `low_volatility` lacks statistically significant OOS edge (`FDR p = 0.5882`) on a 5-stock universe.
- **What CANNOT be concluded:** None of these strategies should be deployed with real capital; full-sample backtest Sharpe (`0.98`) is not sufficient evidence of future profitability.

---

## 19. Future Improvements

1. Expand universe to Nifty 50 / Nifty 200 constituents with historical point-in-time index membership (eliminating survivorship bias).
2. Add turnover-penalized portfolio optimization or signal smoothing / hysteresis buffers to reduce trading costs.
3. Incorporate sector neutralization (IT vs. Banking vs. Energy) and liquidity/market-impact slippage models.
4. Add fundamental and earnings-revision factors orthogonal to price-only technicals.

---

## Reproducibility Instructions

```powershell
cd C:\Users\adity\.gemini\antigravity\scratch\AlphaForge
.\.venv\Scripts\Activate.ps1
pytest -v
python main.py
streamlit run dashboard/app.py
```
