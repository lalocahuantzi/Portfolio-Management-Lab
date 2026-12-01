# Portfolio Management Lab

A personal project that applies Modern Portfolio Theory to a universe of US-listed securities, from data and return construction to portfolio optimization.

## Current scope

At this stage, the project includes:

- **Data (notebook 01):** daily adjusted prices for 15 US-listed securities over a fixed 5-year window (Nov 2021 – Oct 2026) from Yahoo Finance, VOO and QQQ as benchmarks, and the 3-month Treasury yield from FRED as the risk-free rate.
- **Returns and MPT inputs (notebook 01):** simple returns, annualized $\mu$ and $\Sigma$, the estimation uncertainty of $\mu$ (standard errors and 95% confidence intervals) and the correlation structure of $\Sigma$ (principal components and condition number).
- **Portfolio construction (notebook 02):** correlation heatmap, Global Minimum Variance (GMV) portfolio, mean-variance frontier and maximum Sharpe ratio portfolio with the Capital Market Line. All portfolios are long-only with a maximum weight of 20% per asset and are solved numerically with `scipy`.

All results are in-sample. Out-of-sample evaluation (backtesting) is planned for a next notebook.

## Repository structure

```
portfolio-management-lab/
├── notebooks/
│   ├── 01_data_and_returns.ipynb
│   └── 02_portfolio_construction.ipynb
├── src/
│   └── pm/
│       ├── data.py
│       ├── portfolio.py
│       ├── returns.py
│       └── visualization.py
├── LICENSE
├── pyproject.toml
└── README.md
```

## Usage

1. Install the project in editable mode:

   ```
   pip install -e .
   ```

2. Run the notebooks in order:

   ```
   notebooks/01_data_and_returns.ipynb        # downloads the data and saves it to data/
   notebooks/02_portfolio_construction.ipynb
   ```

Each notebook is intended to be run sequentially from top to bottom.