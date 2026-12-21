# Portfolio Management Lab

A personal project that applies Modern Portfolio Theory to a universe of US-listed securities, covering data preparation, return estimation, portfolio optimization and out-of-sample backtesting.

## Current scope

At this stage, the project includes:

- **Data (notebook 01):** daily adjusted prices for 15 US-listed securities over a fixed 5-year window (Nov 2021 – Oct 2026) from Yahoo Finance, VOO and QQQ as benchmarks, and the 3-month Treasury yield from FRED as the risk-free rate.
- **Returns and MPT inputs (notebook 01):** simple returns, annualized $\mu$ and $\Sigma$, the estimation uncertainty of $\mu$ (standard errors and 95% confidence intervals) and the correlation structure of $\Sigma$ (principal components and condition number).
- **Portfolio construction (notebook 02):** correlation heatmap, Global Minimum Variance (GMV) portfolio, mean-variance frontier and maximum Sharpe ratio portfolio with the Capital Market Line. All portfolios are long-only with a maximum weight of 20% per asset and are solved numerically with `scipy`.
- **Out-of-sample backtest (notebook 03):** GMV and maximum Sharpe portfolios are estimated using a rolling 2-year window. Both strategies and the equally weighted portfolio (1/N) are rebalanced monthly, incorporating weight drift, turnover and transaction costs of 10 bp per dollar traded. They are compared with VOO and QQQ over December 2023 – October 2026, and with the full-sample weights of notebook 02 over the same period.

Risk analysis (notebook 04) and factor analysis (notebook 05) are planned as next steps.

## Key results

Out-of-sample results (Dec 2023 – Oct 2026, annualized, net of transaction costs):

| Portfolio | Mean Return | Volatility | Sharpe Ratio |
|---|---|---|---|
| GMV (20% cap) | 25.4% | 12.4% | 1.68 |
| Max Sharpe (20% cap) | 29.3% | 18.6% | 1.33 |
| Equal Weight (1/N) | 34.3% | 18.3% | 1.63 |
| VOO | 19.8% | 14.9% | 1.03 |
| QQQ | 22.5% | 20.7% | 0.87 |

- The GMV portfolio, which only depends on $\Sigma$, has the lowest volatility and a Sharpe ratio similar to 1/N.
- The maximum Sharpe portfolio achieves the highest in-sample Sharpe ratio but underperforms 1/N out-of-sample, consistent with its sensitivity to expected return estimation errors.
- All portfolios beat VOO and QQQ, but this comparison is affected by the selection bias of the universe, since the assets were chosen in 2025–2026.

## Repository structure

```
portfolio-management-lab/
├── notebooks/
│   ├── 01_data_and_returns.ipynb
|   ├── 02_portfolio_construction.ipynb
│   └── 03_backtest.ipynb
├── src/
│   └── pm/
|       ├── backtest.py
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
   notebooks/03_backtest.ipynb                # saves the out-of-sample returns to data/
   ```

Each notebook is intended to be run sequentially from top to bottom.