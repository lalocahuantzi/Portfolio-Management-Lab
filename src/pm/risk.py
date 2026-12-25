import numpy as np
import pandas as pd
from scipy.stats import norm


def historical_var(returns, level=0.95):
    '''
    Computes the historical Value at Risk (VaR) of each series: the daily loss that was not exceeded on a given share of the days.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    level : float
        Confidence level (e.g. 0.95 for 95%).

    Returns
    --------------------
    pd.Series
        Historical VaR of each series, as a positive loss.
    '''
    return -returns.quantile(1 - level)


def historical_es(returns, level=0.95):
    '''
    Computes the historical Expected Shortfall (ES) of each series: the average daily loss on the days when the loss was at least the VaR.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    level : float
        Confidence level (e.g. 0.95 for 95%).

    Returns
    --------------------
    pd.Series
        Historical ES of each series, as a positive loss.
    '''
    var = historical_var(returns, level)
    tail = returns[returns.le(-var)] # Only the days with a loss at least as large as the VaR

    return -tail.mean()


def normal_var(returns, level=0.95):
    '''
    Computes the Value at Risk (VaR) of each series assuming that daily returns follow a normal distribution with the sample mean and standard deviation.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    level : float
        Confidence level (e.g. 0.95 for 95%).

    Returns
    --------------------
    pd.Series
        Normal VaR of each series, as a positive loss.
    '''
    z = norm.ppf(1 - level) # Quantile of the standard normal (e.g. -1.645 for 95%)

    return -(returns.mean() + z * returns.std())


def normal_es(returns, level=0.95):
    '''
    Computes the Expected Shortfall (ES) of each series assuming that daily returns follow a normal distribution with the sample mean and standard deviation.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    level : float
        Confidence level (e.g. 0.95 for 95%).

    Returns
    --------------------
    pd.Series
        Normal ES of each series, as a positive loss.
    '''
    z = norm.ppf(1 - level)

    return -(returns.mean() - returns.std() * norm.pdf(z) / (1 - level))


def drawdowns(returns):
    '''
    Computes the drawdown of each series on each day: the fall of the value of $1 invested from its previous maximum.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).

    Returns
    --------------------
    pd.DataFrame
        Drawdown of each series on each day (0 at a new maximum, negative below it).
    '''
    value = (1 + returns).cumprod() # Value of $1 invested at the start of the period
    peak = value.cummax().clip(lower=1.0) # Highest value reached so far, including the initial $1

    return value / peak - 1


def max_drawdown_table(returns):
    '''
    Summarizes the maximum drawdown of each series: its size, the dates of the previous peak and of the lowest point, and the date when the series recovered its previous peak.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).

    Returns
    --------------------
    pd.DataFrame
        One row per series, with columns "Max Drawdown", "Peak", "Trough" and "Recovery".
        "Peak" is None if the peak was the initial $1, and "Recovery" is None if the series had not recovered its peak by the end of the period.
        "Time to Trough" and "Time to Recovery" are measured in trading days.
        "Time to Recovery" is None if the previous peak has not been recovered.
    '''
    value = (1 + returns).cumprod() # Value of $1 invested at the start of the period
    dd = drawdowns(returns)
    rows = {}

    for name in returns.columns:
        trough = dd[name].idxmin() # Date of the lowest point
        before = value[name].loc[:trough]
        peak_value = max(before.max(), 1.0) # Highest value before the lowest point, including the initial $1
        after = value[name].loc[trough:]
        recovered = after[after >= peak_value] # Days at or above the previous peak
        # Positions in the index to measure duration in trading days
        peak_pos = before.argmax() if before.max() > 1.0 else -1
        trough_pos = returns.index.get_loc(trough)
        recovery_pos = returns.index.get_loc(recovered.index[0]) if len(recovered) > 0 else None

        rows[name] = {
            "Max Drawdown": dd[name].min(),
            "Peak": before.idxmax().date() if before.max() > 1.0 else None,
            "Trough": trough.date(),
            "Recovery": recovered.index[0].date() if len(recovered) > 0 else None,
            "Time to Trough": trough_pos - peak_pos,
            "Time to Recovery": recovery_pos - trough_pos if recovery_pos is not None else None}

    table = pd.DataFrame(rows).T
    table["Max Drawdown"] = table["Max Drawdown"].astype(float)

    return table


def var_exceedances(returns, level=0.95, window=252):
    '''
    Backtests the historical VaR: on each day, the VaR is estimated with the previous 'window' days only, and the day is an exceedance if its loss is larger than the VaR.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    level : float
        Confidence level (e.g. 0.95 for 95%).
    window : int
        Number of previous days used to estimate the VaR of each day.

    Returns
    --------------------
    pd.DataFrame
        True on the test days when the loss was larger than the VaR (exceedances). The first 'window' days are only used for estimation.
    '''
    var = -returns.rolling(window).quantile(1 - level).shift(1) # VaR of each day, estimated with the 'window' days before it
    var = var.iloc[window:] # Test days: from the first day with a full window

    return returns.loc[var.index] < -var


def risk_contributions(w, cov):
    '''
    Splits the volatility of a portfolio among its assets.

    Parameters
    --------------------
    w : pd.Series
        Portfolio weights indexed by asset names.
    cov : pd.DataFrame
        Covariance matrix of asset returns (same scale as the volatility, e.g. annual).

    Returns
    --------------------
    pd.Series
        Risk contribution of each asset. The contributions sum to the volatility of the portfolio.
    '''
    w = w.reindex(cov.columns) # Same asset order as the covariance matrix
    port_vol = np.sqrt(w @ cov @ w)

    return w * (cov @ w) / port_vol