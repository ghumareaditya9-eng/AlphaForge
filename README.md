# AlphaForge – Quantitative Alpha Research & Backtesting Platform

> **Disclaimer:** AlphaForge is an educational **historical research and simulation platform**. It is **not** production-ready and is **not** suitable for live trading or automated order execution.

AlphaForge is a modular Python quantitative research platform for discovering, evaluating, backtesting, and statistically validating systematic equity alpha signals on historical Indian stock market (NSE) data.

---

## Technology Stack

- **Data & Numerics:** Python 3.14, NumPy, Pandas, SciPy, Statsmodels, `yfinance`
- **Visualization & UI:** Matplotlib, Seaborn, Plotly, Streamlit
- **Research & Testing:** Jupyter Notebook, Pytest

---

## Architecture

```text
AlphaForge/
├── data/
│   ├── raw/                 # Raw yfinance OHLCV CSVs per symbol
│   └── processed/           # Cleaned panels, alpha signals, portfolio outputs
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_alpha_signal_development.ipynb
│   ├── 03_alpha_evaluation.ipynb
│   ├── 04_portfolio_construction.ipynb
│   ├── 05_backtesting.ipynb
│   ├── 06_risk_performance_analysis.ipynb
│   └── 07_statistical_validation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Market data ingestion & CSV persistence
│   ├── preprocessing.py     # Validation, no-lookahead cleaning, returns
│   ├── features.py          # Volatility, volume, correlation, EDA plots
│   ├── alpha_signals.py     # Momentum, Mean Reversion, Low Volatility signals
│   ├── evaluation.py        # Spearman/Pearson IC, ICIR, rolling IC, FDR tests
│   ├── portfolio.py         # Lagged top-N equal-weight capped portfolios
│   ├── backtest.py          # Net simulation with transaction costs & slippage
│   ├── risk_metrics.py      # Sharpe, Sortino, MaxDD, Calmar, benchmark IR
│   └── validation.py        # Chronological splits, walk-forward, bootstrap, biases
├── dashboard/
│   └── app.py               # 6-page interactive Streamlit research dashboard
├── reports/
│   ├── alpha_research_report.md
│   ├── *.csv                # Evaluation, backtest, risk, validation tables
│   └── figures/             # Saved research charts (.png)
├── tests/                   # 47 Pytest unit & integration tests
├── config.py                # Relative paths, market defaults, logging
├── main.py                  # Setup verification & raw data collection entry point
└── requirements.txt
```

---

## Installation (Windows PowerShell)

```powershell
cd C:\Users\adity\.gemini\antigravity\scratch\AlphaForge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Research Workflow & Execution

1. **Collect raw NSE market data (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`):**
   ```powershell
   python main.py
   ```
2. **Explore & run the sequential research notebooks (`01` through `07`):**
   ```powershell
   jupyter notebook
   ```
3. **Read the full research report:**
   See [reports/alpha_research_report.md](reports/alpha_research_report.md).

---

## Dashboard Instructions

Launch the 6-page institutional research dashboard (`Market Overview`, `Alpha Research`, `Portfolio Analysis`, `Backtesting`, `Risk Analysis`, `Validation`):

```powershell
streamlit run dashboard/app.py
```

---

## Testing Instructions

Run the complete Pytest suite (47 tests covering data loading, preprocessing, EDA features, alpha causality, IC evaluation, portfolio constraints, backtest cost accounting, risk metrics, and validation splits):

```powershell
pytest -v
```
