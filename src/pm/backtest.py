import numpy as np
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


def simulate_portfolio(returns, target_weights, cost=0.001):
    '''
    Simulates the daily returns of a strategy that is rebalanced to its target weights at each rebalancing date.
    Between rebalancing dates, the weights drift with prices. At each rebalancing date, the turnover is measured and a proportional transaction cost is paid.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=securities, index=dates).
    target_weights : pd.DataFrame
        Target weights (index=rebalancing dates, columns=securities).
    cost : float
        Transaction cost per dollar bought or sold (e.g. 0.001 for 10 bp).

    Returns
    --------------------
    pd.DataFrame
        Daily gross and net returns of the strategy (columns=['Gross', 'Net']), from the day after the first rebalancing date.
    pd.Series
        Turnover at each rebalancing date. The initial purchase (first rebalancing date) is not included.
    '''
    dates = target_weights.index
    returns = returns.loc[dates[0]:, target_weights.columns].iloc[1:] # Only returns after the first rebalancing date

    w = target_weights.iloc[0].values # Initial purchase at the first rebalancing date (no cost)
    gross, net, turnover = [], [], {}

    for day, r in zip(returns.index, returns.values):
        port_ret = w @ r # Portfolio return with the weights at the start of the day
        w = w * (1 + r) / (1 + port_ret) # Weights drift with prices
        day_cost = 0.0

        if day in dates: # Rebalance at the close of the rebalancing date
            target = target_weights.loc[day].values
            turnover[day] = np.abs(target - w).sum() # Total bought and sold, as a fraction of the portfolio
            day_cost = cost * turnover[day]
            w = target

        gross.append(port_ret)
        net.append((1 + port_ret) * (1 - day_cost) - 1) # The cost is paid on the value of the portfolio at the close

    sim = pd.DataFrame({"Gross": gross, "Net": net}, index=returns.index)

    return sim, pd.Series(turnover, name="Turnover")


def performance_summary(returns, rf, periods=252):
    '''
    Computes the annualized mean return, volatility and Sharpe ratio of each strategy from its daily returns.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=strategies, index=dates).
    rf : float
        Average annual risk-free rate over the same period, in decimals.
    periods : int
        Number of periods per year (252 for daily data).

    Returns
    --------------------
    pd.DataFrame
        One row per strategy, with columns "Mean Return", "Volatility" and "Sharpe Ratio".
    '''
    summary = pd.DataFrame({
        "Mean Return": returns.mean() * periods,
        "Volatility": returns.std() * np.sqrt(periods),
    })
    summary["Sharpe Ratio"] = (summary["Mean Return"] - rf) / summary["Volatility"]

    return summary