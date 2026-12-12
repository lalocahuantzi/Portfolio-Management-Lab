import pandas as pd


def rebalance_dates(index, window):
    '''
    Gets the rebalancing dates: the last trading day of each month, once there is enough history to estimate the inputs.

    Parameters
    --------------------
    index : pd.DatetimeIndex
        Trading days of the return series.
    window : int
        Number of past observations used to estimate the inputs (e.g. 504 for 2 years of daily data).

    Returns
    --------------------
    pd.DatetimeIndex
        Rebalancing dates (the last day of the sample is excluded, since there are no returns after it).
    '''
    month_ends = index.to_series().groupby(index.to_period("M")).max() # Last trading day of each month
    positions = index.get_indexer(month_ends) # Position of each month end in the index

    # Keep month ends with at least 'window' past observations and at least one return after them
    valid = (positions + 1 >= window) & (positions < len(index) - 1)

    return pd.DatetimeIndex(month_ends.values[valid])


def weights_history(returns, rf_yield, dates, strategies, window, periods=252):
    '''
    Computes the target weights of each strategy at every rebalancing date, using only the last 'window' observations.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=securities, index=dates).
    rf_yield : pd.Series
        Annualized risk-free rate in decimals, indexed by date.
    dates : pd.DatetimeIndex
        Rebalancing dates.
    strategies : dict[str, callable]
        {strategy name: function(mu, cov, rf) that returns a pd.Series of weights}.
    window : int
        Number of past observations in the estimation window.
    periods : int
        Number of periods per year (252 for daily data).

    Returns
    --------------------
    dict[str, pd.DataFrame]
        {strategy name: target weights (index=rebalancing dates, columns=securities)}.
    '''
    history = {name: [] for name in strategies}

    for date in dates:
        sample = returns.loc[:date].iloc[-window:] # Only past data: last 'window' observations up to the rebalancing date

        mu = sample.mean() * periods
        cov = sample.cov() * periods
        rf = rf_yield.reindex(sample.index).mean()

        for name, strategy in strategies.items():
            history[name].append(strategy(mu, cov, rf).rename(date))

    return {name: pd.DataFrame(rows) for name, rows in history.items()}