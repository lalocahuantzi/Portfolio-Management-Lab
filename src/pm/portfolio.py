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


def max_sharpe_weights(mu, cov, rf=0.0, max_weight=1.0):
    '''
    Computes the long-only portfolio with the highest Sharpe ratio (tangency portfolio).

    Parameters
    --------------------
    mu : pd.Series
        Expected returns (same scale as cov, e.g. annual).
    cov : pd.DataFrame
        Covariance matrix of asset returns.
    rf : float
        Risk-free rate (same scale as mu).
    max_weight : float
        Maximum weight allowed in any single asset.

    Returns
    --------------------
    pd.Series
        Maximum Sharpe ratio weights indexed by asset names and weights sum to 1.
    '''
    n = cov.shape[0]
    mu_arr = mu.reindex(cov.columns).values # Expected returns in the same order as covariance
    cov_arr = cov.values

    if n * max_weight < 1:
        raise ValueError(f"max_weight={max_weight} is too small: {n} assets cannot sum to 1")

    def neg_sharpe(w):
        # We minimize the negative Sharpe ratio (same as maximizing the Sharpe ratio)
        return -(w @ mu_arr - rf) / np.sqrt(w @ cov_arr @ w)

    def neg_sharpe_grad(w):
        # Gradient of the negative Sharpe ratio
        vol = np.sqrt(w @ cov_arr @ w)
        excess = w @ mu_arr - rf
        return -(mu_arr / vol - excess * (cov_arr @ w) / vol**3)

    result = minimize(
        fun=neg_sharpe,                                              # Objective: negative Sharpe ratio
        x0=gmv_weights(cov, max_weight=max_weight).values,           # Initial guess: GMV weights (a feasible, well-diversified starting point)                            
        jac=neg_sharpe_grad,                                         # Gradient of the objective
        bounds=[(0.0, max_weight)] * n,                              # No short selling, max weight per asset
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],  # Fully invested portfolio
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    w = result.x
    w[np.abs(w) < 1e-10] = 0.0 # Remove numerical noise

    return pd.Series(w, index=cov.columns, name="w_max_sharpe")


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
        Weights with absolute value below tolerance are treated as zero.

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


def max_return_weights(mu, max_weight=1.0):
    '''
    Computes the long-only portfolio with the highest expected return, given a maximum weight per asset.

    Parameters
    --------------------
    mu : pd.Series
        Expected returns indexed by asset names.
    max_weight : float
        Maximum weight allowed in any single asset.

    Returns
    --------------------
    pd.Series
        Weights indexed by asset names and weights sum to 1.
    '''
    w = pd.Series(0.0, index=mu.index, name="w_max_return")
    remaining = 1.0

    # Fill the assets with the highest expected return first, up to max_weight each
    for asset in mu.sort_values(ascending=False).index:
        if remaining < 1e-12:   # stop when the portfolio is fully invested (avoids floating-point leftovers)
            break
        w[asset] = min(max_weight, remaining)
        remaining -= w[asset]

    return w


def efficient_frontier(mu, cov, target_returns, max_weight=1.0):
    '''
    Computes the long-only minimum-variance frontier: for each target return, the portfolio with the lowest variance.

    Parameters
    --------------------
    mu : pd.Series
        Expected returns (same scale as cov, e.g. annual).
    cov : pd.DataFrame
        Covariance matrix of asset returns.
    target_returns : array-like
        Target expected returns, between the minimum and the maximum feasible return.
    max_weight : float
        Maximum weight allowed in any single asset.

    Returns
    --------------------
    pd.DataFrame
        One row per portfolio (sorted by expected return) with its expected return, volatility and weights.
    '''
    n = cov.shape[0]
    mu_arr = mu.reindex(cov.columns).values # Expected returns in the same order as covariance
    cov_arr = cov.values

    # The frontier is traced starting from the GMV: upwards for higher targets and downwards for lower targets.
    # Each optimization starts from the previous solution, which is always close to the next one (faster and more stable)
    w_gmv = gmv_weights(cov, max_weight=max_weight).values
    r_gmv = w_gmv @ mu_arr

    targets = np.sort(np.asarray(target_returns))
    paths = [targets[targets >= r_gmv], targets[targets < r_gmv][::-1]] # Upwards from the GMV, then downwards from the GMV

    rows = []
    for path in paths:
        w_prev = w_gmv
        for target in path:
            result = minimize(
                fun=lambda w: w @ cov_arr @ w,                                    # Objective: Portfolio Variance
                x0=w_prev,                                                        # Initial guess: previous solution
                jac=lambda w: 2 * cov_arr @ w,                                    # Gradient of the variance
                bounds=[(0.0, max_weight)] * n,                                   # No short selling, max weight per asset
                constraints=[
                    {"type": "eq", "fun": lambda w: w.sum() - 1},                 # Weights must sum to 1
                    {"type": "eq", "fun": lambda w, t=target: w @ mu_arr - t},    # Portfolio return equals the target
                ],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 1000},
            )
            if not result.success:
                raise RuntimeError(f"Optimization failed for target return {target:.4f}: {result.message}")

            w = result.x
            w[np.abs(w) < 1e-10] = 0.0   # Remove numerical noise
            w_prev = w

            rows.append({"Expected Return": w @ mu_arr, "Volatility": np.sqrt(w @ cov_arr @ w), **dict(zip(cov.columns, w))})

    return pd.DataFrame(rows).sort_values("Expected Return").reset_index(drop=True)