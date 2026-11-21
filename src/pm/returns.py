import pandas as pd
import numpy as np

def compute_returns(df,method="simple",dropna=None):
    '''
    Computes simple (arithmetic) or logarithmic returns using a DataFrame with closing prices of different securities.

    Parameters
    --------------------
    df : pd.DataFrame
        DataFrame of price series where each column represents a security.
    method : str
        The type of returns calculation method, the valid options are:
            - "simple"
            - "log"
    dropna : str
        Specifies how missing values should be removed after return computation, the valid options are:
            - "all"
            - "any"

    Returns
    --------------------
    pd.DataFrame
        DataFrame of simple (arithmetic) or logarithmic returns, aligned by date.
        Columns correspond to securities, index corresponds to dates.
    '''
    if method == "simple":
        ret = df.pct_change(fill_method=None)
    elif method == "log":
        ret = np.log(df/df.shift(1))
    else:
        raise ValueError("Method must be 'simple' or 'log'")

    if dropna in ["all","any"]:
        ret = ret.dropna(how=dropna)

    return ret

def mean_uncertainty(returns, periods=252):
    '''
    Annualized mean, volatility and standard error of the mean (i.i.d. assumption).

    Parameters
    --------------------
    returns : pd.DataFrame
        Periodic simple returns (columns=securities, index=dates).
    periods : int
        Number of periods per year (252 for daily data).

    Returns
    --------------------
    pd.DataFrame
        mu, sigma, standard error of mu, 95% confidence interval and t-statistic per security.
    '''
    mu = returns.mean() * periods
    sigma = returns.std() * np.sqrt(periods)
    se = sigma / np.sqrt(returns.count() / periods)

    return pd.DataFrame({
        "mu": mu,
        "sigma": sigma,
        "se_mu": se,
        "ci95_low": mu - 1.96 * se,
        "ci95_high": mu + 1.96 * se,
        "t_stat": mu / se,
    })


def correlation_structure(returns):
    '''
    Eigen-decomposition of the correlation matrix and conditioning of the covariance matrix.

    Parameters
    --------------------
    returns : pd.DataFrame
        Periodic simple returns (columns=securities, index=dates).

    Returns
    --------------------
    dict
        explained_variance per principal component, effective number of independent bets
        and condition number of the covariance matrix.
    '''
    eigvals = np.linalg.eigvalsh(returns.corr().values)[::-1]
    labels = [f"PC{i + 1}" for i in range(len(eigvals))]

    return {
        "explained_variance": pd.Series(eigvals / eigvals.sum(), index=labels),
        "effective_n_bets": eigvals.sum() ** 2 / (eigvals**2).sum(),
        "condition_number": np.linalg.cond(returns.cov().values),
    }

