import numpy as np
import pandas as pd
from scipy.optimize import minimize

def gmv_weights(cov, long_only=True, max_weight=1.0):
    '''
    Computes the Global Minimum Variance (GMV) portfolio weights (fully invested).

    Parameters
    --------------------
    cov : pd.DataFrame
        Covariance matrix of asset returns (n x n).
    long_only : bool
        If True, weights are restricted to 0 <= w_i <= max_weight (no short selling) and the problem is solved numerically.
        If False, short selling is allowed and the closed-form solution is used (max_weight is ignored).
    max_weight : float
        Maximum weight allowed in any single asset (only used when long_only=True).

    Returns
    --------------------
    pd.Series
        GMV weights indexed by asset names and weights sum to 1.
    '''
    n = cov.shape[0] # Number of assets
    cov_arr = cov.values # Covariance matrix as a numpy array (faster for the optimizer)

    if not long_only:
        # Closed form: w = cov^-1 1 / (1' cov^-1 1)
        x = np.linalg.solve(cov_arr, np.ones(n))
        w = x / x.sum()

    else:
        if n * max_weight < 1:
            raise ValueError(f"max_weight={max_weight} is too small: {n} assets cannot sum to 1")

        result = minimize(
            fun=lambda w: w @ cov_arr @ w,                               # Portfolio variance
            x0=np.full(n, 1 / n),                                        # Start from equal weights
            jac=lambda w: 2 * cov_arr @ w,                               # Gradient of the variance
            bounds=[(0.0, max_weight)] * n,                              # No short selling, max weight per asset
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],  # Fully invested portfolio
            method="SLSQP",                                              # Sequential Least Squares Programming
            options={"ftol": 1e-12, "maxiter": 1000},                    # High precision and enough iterations to converge
        )

        if not result.success: # Stop if the optimizer did not find a solution
            raise RuntimeError(f"Optimization failed: {result.message}")
        w = result.x
        w[np.abs(w) < 1e-10] = 0.0 # Remove numerical noise (e.g. 3e-18 -> 0)

    return pd.Series(w, index=cov.columns, name="w_gmv")


def portfolio_metrics(w, mu, cov, rf=0.0):
    '''
    Computes the expected return, volatility and Sharpe ratio of a portfolio.

    Parameters
    --------------------
    w : pd.Series
        Portfolio weights indexed by asset names.
    mu : pd.Series
        Expected returns (same scale as cov, e.g. annual).
    cov : pd.DataFrame
        Covariance matrix of asset returns.
    rf : float
        Risk-free rate (same scale as mu).

    Returns
    --------------------
    pd.Series
        Expected return, volatility and Sharpe ratio of the portfolio.
    '''
    # Align weights with mu and cov by asset name
    w = w.reindex(mu.index)

    port_return = w @ mu
    port_vol = np.sqrt(w @ cov @ w)

    return pd.Series({
        "Expected Return": port_return,
        "Volatility": port_vol,
        "Sharpe Ratio": (port_return - rf) / port_vol,
    }, name=w.name)

def weight_diagnostics(w, tol=1e-8):
    '''
    Summarizes the long and short positions of a portfolio.

    Parameters
    --------------------
    w : pd.Series
        Portfolio weights indexed by asset names.
    tol : float
        Weights with absolute value below tol are treated as zero.

    Returns
    --------------------
    pd.Series
        Number of short positions, min/max weight, and long, short and gross exposure.
    '''
    long_w = w[w > tol]
    short_w = w[w < -tol]

    return pd.Series({
        "Short Positions": len(short_w),
        "Min Weight": w.min(),
        "Max Weight": w.max(),
        "Long Exposure": long_w.sum(),
        "Short Exposure": short_w.abs().sum(),
        "Gross Exposure": w.abs().sum(),
    }, name=w.name)