import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import norm


def plot_corr_heatmap(
    corr,
    *,
    title="Correlation Matrix of Returns",
    figsize=(10, 8),
    annot=False,
    fmt=".2f",
    annot_size=8,
    cmap="coolwarm",
    center=0.0,
    vmin=-1.0,
    vmax=1.0,
    linewidths=0.5,
    cbar_shrink=0.85,
    xtick_rotation=45,
    ytick_rotation=0,
    ylabel="",
    cluster=True,
    lower_triangle=True,
):
    '''
    Plot a correlation matrix heatmap.

    Parameters
    --------------------
    corr : pd.DataFrame
        Correlation matrix (n x n).
    annot : bool
        If True, annotate each cell with its correlation value.
    cluster : bool
        If True, reorder the assets with hierarchical clustering so that correlated assets appear together.
    lower_triangle : bool
        If True, show only the lower triangle (the matrix is symmetric).
    '''
    if corr is None or corr.empty:
        raise ValueError("corr is empty")

    if not isinstance(corr, pd.DataFrame):
        raise TypeError("corr must be a pandas DataFrame")

    if cluster:
        # Distance between assets: 1 - correlation (0 when perfectly correlated)
        dist = squareform(1 - corr.values, checks=False)
        order = leaves_list(linkage(dist, method="average"))
        corr = corr.iloc[order, order]

    mask = None
    if lower_triangle:
        # Hide the upper triangle and the diagonal, then drop the fully hidden first row and last column
        mask = np.triu(np.ones_like(corr, dtype=bool))
        corr, mask = corr.iloc[1:, :-1], mask[1:, :-1]

    # Apply the seaborn style only inside this plot (does not change the global matplotlib style)
    with sns.axes_style("white"):
        plt.figure(figsize=figsize)

        ax = sns.heatmap(
            corr + 0.0,   # avoid showing "-0.00"
            mask=mask,
            annot=annot,
            fmt=fmt,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            linewidths=linewidths,
            cbar_kws={"shrink": cbar_shrink},
            square=True,
            annot_kws={"size": annot_size} if annot else None,
        )

        plt.title(title)
        plt.ylabel(ylabel)

        # Ticks formatting (keep consistent + readable)
        plt.xticks(rotation=xtick_rotation, ha="right")
        plt.yticks(rotation=ytick_rotation)

        plt.tight_layout()
        plt.show()


def plot_efficient_frontier(frontier, mu, cov, portfolios=None, cml=None, title="Mean-Variance Frontier (long-only)", figsize=(10, 7)):
    '''
    Plots the minimum-variance frontier together with the individual assets and selected portfolios.
    The efficient part (above the GMV) is drawn as a solid line and the inefficient part (below the GMV) as a dashed line.

    Parameters
    --------------------
    frontier : pd.DataFrame
        Output of efficient_frontier, with columns "Expected Return" and "Volatility".
    mu : pd.Series
        Expected returns of the assets.
    cov : pd.DataFrame
        Covariance matrix of asset returns.
    portfolios : dict[str, tuple[float, float]] or None
        Portfolios to highlight, as {name: (volatility, expected return)}.
    cml : tuple[float, tuple[float, float]] or None
        Capital Market Line, as (rf, (volatility, expected return) of the tangency portfolio).
    '''
    asset_vol = np.sqrt(np.diag(cov.values))
    asset_ret = mu.reindex(cov.columns).values

    # Split the frontier at the GMV (the portfolio with the lowest volatility)
    frontier = frontier.sort_values("Expected Return").reset_index(drop=True)
    i_gmv = frontier["Volatility"].idxmin()
    efficient = frontier.iloc[i_gmv:]
    inefficient = frontier.iloc[: i_gmv + 1]

    fig, ax = plt.subplots(figsize=figsize)

    # Minimum-variance frontier: efficient part (solid) and inefficient part (dashed)
    ax.plot(efficient["Volatility"], efficient["Expected Return"], color="#2a6fdb", linewidth=2, label="Efficient frontier", zorder=2)
    ax.plot(inefficient["Volatility"], inefficient["Expected Return"], color="#2a6fdb", linewidth=1.5, linestyle="--", alpha=0.6, label="Inefficient part", zorder=2)

    # Capital Market Line: from the risk-free rate (zero volatility) through the tangency portfolio
    if cml is not None:
        rf, (vol_t, ret_t) = cml
        vol_line = np.array([0.0, frontier["Volatility"].max()])
        ax.plot(vol_line, rf + (ret_t - rf) / vol_t * vol_line, color="#3c4048", linewidth=1.2, linestyle=":", label="Capital Market Line", zorder=1)

    # Individual assets, labeled with their ticker
    ax.scatter(asset_vol, asset_ret, s=40, color="#8a8f98", edgecolor="white", linewidth=1, label="Individual assets", zorder=3)
    for ticker, x, y in zip(cov.columns, asset_vol, asset_ret):
        ax.annotate(ticker, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#3c4048")

    # Selected portfolios (e.g. GMV, 1/N)
    if portfolios:
        markers = ["D", "s", "^", "P", "X"]
        colors = ["#e07b39", "#2e9e6b", "#8e5ac8", "#c94b5b", "#4a4a4a"]
        for (name, (vol, ret)), marker, color in zip(portfolios.items(), markers, colors):
            ax.scatter(vol, ret, s=90, marker=marker, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=4)

    ax.set_title(title)
    ax.set_xlabel("Annual Volatility")
    ax.set_ylabel("Annualized Mean Return")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color="#e3e5e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    plt.show()


def plot_weights_history(weights, title="Target Weights at Each Rebalancing Date", max_weight=None, figsize=(14, 5), label="Weight", cmap="Blues"):
    '''
    Plots the target weights of a strategy over time as a heatmap (assets x rebalancing dates).

    Parameters
    --------------------
    weights : pd.DataFrame
        Target weights (index=rebalancing dates, columns=securities).
    title : str
        Title of the plot.
    max_weight : float or None
        Upper limit of the color scale (e.g. the maximum weight per asset). If None, the largest weight is used.
    label : str
        Label of the color bar.
    cmap : str
        Color map of the heatmap (e.g. "Blues" for weights, "Reds" for risk shares).
    figsize : tuple
        Size of the figure.
    '''
    data = weights.T # Assets in rows, dates in columns
    data.columns = data.columns.strftime("%Y-%m")

    with sns.axes_style("white"):
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data,
            cmap=cmap,
            vmin=0.0,
            vmax=max_weight if max_weight is not None else data.values.max(),
            linewidths=0.3,
            linecolor="white",
            cbar_kws={"label": label, "format": plt.FuncFormatter(lambda v, _: f"{v:.0%}")},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Rebalancing date")
        ax.set_ylabel("")
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()


def plot_growth(returns, title="Growth of $1", dashed=None, figsize=(12, 6)):
    '''
    Plots the value over time of $1 invested in each strategy, from its daily returns.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=strategies, index=dates).
    title : str
        Title of the plot.
    dashed : list[str] or None
        Columns drawn as dashed lines (e.g. the benchmarks).
    figsize : tuple
        Size of the figure.
    '''
    growth = (1 + returns).cumprod() # Value of $1 invested at the start of the period
    colors = ["#e07b39", "#2e9e6b", "#8e5ac8", "#3c4048", "#8a8f98"] # Same order as the portfolios in notebook 02
    dashed = dashed or []

    fig, ax = plt.subplots(figsize=figsize)

    for name, color in zip(growth.columns, colors):
        ax.plot(growth.index, growth[name], color=color, linewidth=2, linestyle="--" if name in dashed else "-", label=name)

    ax.axhline(1.0, color="#8a8f98", linewidth=0.8) # Initial value of $1
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Value of $1 invested")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax.grid(color="#e3e5e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    plt.show()


def plot_return_distribution(returns, var_lines=None, title="Distribution of Daily Returns", bins=100, ncols=3, figsize=(15, 8)):
    '''
    Plots the histogram of the daily returns of each series (one panel per series), with the normal distribution that has the same mean and standard deviation.

    Parameters
    --------------------
    returns : pd.DataFrame
        Daily simple returns (columns=series, index=dates).
    var_lines : dict or None
        Vertical lines to draw at minus the VaR, as {label: pd.Series with the VaR of each series as a positive loss}.
    title : str
        Title of the figure.
    bins : int
        Number of bins of each histogram (the same bins are used in all panels).
    ncols : int
        Number of panels per row.
    figsize : tuple
        Size of the figure.
    '''
    n_series = returns.shape[1]
    nrows = int(np.ceil(n_series / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    axes = axes.flatten()

    edges = np.linspace(returns.min().min(), returns.max().max(), bins + 1) # Same bins for all panels, so they can be compared
    x = np.linspace(edges[0], edges[-1], 500)
    line_styles = ["-", "--", ":"]

    for ax, name in zip(axes, returns.columns):
        r = returns[name]
        ax.hist(r, bins=edges, density=True, color="#c9ccd1", edgecolor="white", linewidth=0.5, label="Daily returns")
        ax.plot(x, norm.pdf(x, loc=r.mean(), scale=r.std()), color="#3c4048", linewidth=1.5, label="Normal distribution")

        for (label, var), style in zip((var_lines or {}).items(), line_styles):
            ax.axvline(-var[name], color="#e07b39", linewidth=1.5, linestyle=style, label=label)

        ax.set_title(name)
        ax.tick_params(labelbottom=True) # Show the x-axis values in every panel
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.04)) # A tick every 4%
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v, 4) + 0:.0%}")) # "+ 0" avoids a "-0%" label
        ax.grid(color="#e3e5e8", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    if n_series < len(axes): # Use the first empty panel for the legend
        for ax in axes[n_series:]:
            ax.axis("off")
        axes[n_series].legend(handles, labels, frameon=False, loc="center")
    else:
        fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(labels))

    fig.suptitle(title)
    fig.supxlabel("Daily return")
    fig.supylabel("Density")
    plt.tight_layout()
    plt.show()


def plot_drawdowns(drawdowns, title="Drawdowns", figsize=(12, 10)):
    '''
    Plots the drawdown of each series over time (one panel per series, with the same axes): the fall of its value from its previous maximum.

    Parameters
    --------------------
    drawdowns : pd.DataFrame
        Drawdown of each series on each day (columns=series, index=dates), as returned by pm.risk.drawdowns.
    title : str
        Title of the figure.
    figsize : tuple
        Size of the figure.
    '''
    colors = ["#e07b39", "#2e9e6b", "#8e5ac8", "#3c4048", "#8a8f98"] # Same order as the portfolios in notebooks 02 and 03
    n_series = drawdowns.shape[1]

    fig, axes = plt.subplots(n_series, 1, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    axes = axes.flatten()

    for ax, name, color in zip(axes, drawdowns.columns, colors):
        dd = drawdowns[name]
        ax.fill_between(dd.index, dd, 0, color=color, alpha=0.25, linewidth=0)
        ax.plot(dd.index, dd, color=color, linewidth=1.2)
        ax.axhline(0.0, color="#8a8f98", linewidth=0.8)

        worst = dd.idxmin() # Mark the maximum drawdown
        ax.annotate(f"{dd.min():.1%}", xy=(worst, dd.min()), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)

        ax.set_title(name, loc="left", fontsize=10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v, 4) + 0:.0%}"))
        ax.grid(color="#e3e5e8", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    fig.suptitle(title)
    fig.supylabel("Drawdown")
    plt.tight_layout()
    plt.show()


def plot_rolling_volatility(volatility, title="Rolling Volatility", dashed=None, figsize=(12, 6)):
    '''
    Plots the rolling annualized volatility of each series over time.

    Parameters
    --------------------
    volatility : pd.DataFrame
        Rolling annualized volatility of each series (columns=series, index=dates).
    title : str
        Title of the plot.
    dashed : list[str] or None
        Columns drawn as dashed lines (e.g. the benchmarks).
    figsize : tuple
        Size of the figure.
    '''
    colors = ["#e07b39", "#2e9e6b", "#8e5ac8", "#3c4048", "#8a8f98"] # Same order as the portfolios in notebooks 02 and 03
    dashed = dashed or []

    fig, ax = plt.subplots(figsize=figsize)

    for name, color in zip(volatility.columns, colors):
        ax.plot(volatility.index, volatility[name], color=color, linewidth=1.8, linestyle="--" if name in dashed else "-", label=name)

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Annualized volatility")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color="#e3e5e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    plt.show()