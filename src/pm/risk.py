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