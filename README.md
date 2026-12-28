# Portfolio Management Lab

A personal project that applies Modern Portfolio Theory to 15 US-listed securities, from data preparation and portfolio optimization to out-of-sample backtesting and risk analysis.

**Main question:** Does portfolio optimization add value against simple alternatives when the inputs are estimated only with past data and transaction costs are paid?

## Key results

Out-of-sample results (Dec 2023 – Oct 2026, net of transaction costs). Mean return and volatility are annualized, and Historical ES is the average 1-day loss on the worst 1% of days:

| Portfolio | Mean Return | Volatility | Sharpe Ratio | Max Drawdown | Historical ES 99% |
|---|---|---|---|---|---|
| GMV (20% cap) | 25.4% | 12.4% | 1.68 | -12.1% | 2.65% |
| Max Sharpe (20% cap) | 29.3% | 18.6% | 1.33 | -18.0% | 3.39% |
| Equal Weight (1/N) | 34.3% | 18.3% | 1.63 | -19.9% | 3.56% |
| VOO | 19.8% | 14.9% | 1.03 | -18.7% | 3.48% |
| QQQ | 22.5% | 20.7% | 0.87 | -22.8% | 4.40% |

- **GMV reduces risk out-of-sample:** By relying on the covariance matrix without requiring expected return estimates, GMV achieves 32% lower volatility than 1/N and a smaller maximum drawdown, while maintaining a similar Sharpe ratio.
- **Maximum Sharpe loses its in-sample advantage:** Over the same evaluation period, its Sharpe ratio falls from 2.03 with full-sample weights to 1.33 with rolling-window weights, below 1/N. This is consistent with its sensitivity to expected return estimation errors.
- **A weight cap is not a risk cap:** With a 20% cap per asset, a single asset contributes up to 48.8% of the volatility of the maximum Sharpe portfolio.
- **Comparison with the market:** All three portfolios have higher returns and Sharpe ratios than VOO and QQQ, but this comparison is affected by the selection bias of the universe, since the assets were chosen in 2025–2026.

## Current scope

- **Data (notebook 01):** Daily adjusted prices for 15 US-listed securities over a fixed 5-year window (Nov 2021 – Oct 2026) from Yahoo Finance, VOO and QQQ as benchmarks, and the 3-month Treasury yield from FRED as the risk-free rate.
- **Returns and MPT inputs (notebook 01):** Simple returns, annualized $\mu$ and $\Sigma$, the estimation uncertainty of $\mu$ (standard errors and 95% confidence intervals) and the correlation structure of $\Sigma$ (principal components and condition number).
- **Portfolio construction (notebook 02):** Correlation heatmap, Global Minimum Variance (GMV) portfolio, mean-variance frontier and maximum Sharpe ratio portfolio with the Capital Market Line. The main optimized portfolios are long-only with a maximum weight of 20% per asset and are solved numerically using `SciPy`. Alternative constraints are also evaluated for GMV.
- **Out-of-sample backtest (notebook 03):** GMV and maximum Sharpe portfolios are estimated using a rolling 2-year window. Both strategies and the equally weighted portfolio (1/N) are rebalanced monthly (35 rebalancing dates), incorporating weight drift, turnover and transaction costs of 10 bp per dollar traded. They are compared with VOO and QQQ over December 2023 – October 2026, and with the full-sample weights of notebook 02 over the same period.
- **Risk management (notebook 04):** Historical and normal Value at Risk (VaR) and Expected Shortfall (ES), drawdowns, a rolling VaR backtest, rolling volatility and risk contributions (Euler decomposition).

Factor analysis (notebook 05) is planned as the last step.

## Repository structure

```
portfolio-management-lab/
├── notebooks/
│   ├── 01_data_and_returns.ipynb
│   ├── 02_portfolio_construction.ipynb
│   ├── 03_backtest.ipynb
│   └── 04_risk_management.ipynb
├── src/
│   └── pm/
│       ├── __init__.py
│       ├── backtest.py
│       ├── data.py
│       ├── portfolio.py
│       ├── returns.py
│       ├── risk.py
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
   notebooks/04_risk_management.ipynb         # uses the returns saved by notebook 03
   ```

Each notebook is intended to be run sequentially from top to bottom.