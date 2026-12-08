# AlphaForge – Quantitative Alpha Research & Backtesting Platform

AlphaForge is a modular Python quantitative research platform designed to discover, test, evaluate, and compare predictive trading signals (alphas) on historical Indian equity market data.

## Project Structure

```text
AlphaForge/
├── data/
│   ├── raw/             # Unmodified market data downloads
│   └── processed/       # Cleaned, aligned, and feature-ready datasets
├── notebooks/           # Exploratory research and hypothesis notebooks
├── src/                 # Core quantitative research modules
│   ├── __init__.py
│   ├── data_loader.py   # Historical market data ingestion
│   ├── preprocessing.py # Alignment, missing data, and corporate action handling
│   ├── features.py      # Reusable price, volume, and statistical features
│   ├── alpha_signals.py # Alpha factor definitions and signal transformations
│   ├── evaluation.py    # Information Coefficient (IC), quantile spreads, decay
│   ├── portfolio.py     # Weight construction, neutralization, and constraints
│   ├── backtest.py      # Vectorized/event-driven simulation with costs
│   ├── risk_metrics.py  # Sharpe, Sortino, drawdown, turnover, tail risk
│   └── validation.py    # Out-of-sample, walk-forward, and statistical tests
├── dashboard/
│   └── app.py           # Streamlit research visualization app
├── tests/               # Pytest unit and integration test suite
├── reports/             # Generated research tearsheets and logs
├── config.py            # Centralized project paths, market defaults, and logging
├── main.py              # Entry point to verify setup and module imports
├── requirements.txt     # Python dependencies
└── README.md
```

## Setup (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Verify project initialization:**
   ```powershell
   python main.py
   pytest
   ```
