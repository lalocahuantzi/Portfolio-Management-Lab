import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_corr_heatmap(
    corr,
    *,
    title = "Correlation Matrix of Returns",
    figsize=(10, 8),
    annot = False,
    fmt = ".3f",
    annot_size=8,
    cmap = "coolwarm",
    center = 0.0,
    vmin = -1.0,
    vmax = 1.0,
    linewidths = 0.5,
    cbar_shrink = 0.85,
    xtick_rotation = 45,
    ytick_rotation = 0,
    ylabel = "",
):
    '''
    Plot a correlation matrix heatmap.

    Parameters
    --------------------
    returns : pd.DataFrame
        Return series (columns=tickers, index=dates).
    annot : bool
        If True, annotate each cell with its correlation value.
    '''
    if corr is None or corr.empty:
        raise ValueError("corr is empty")

    if not isinstance(corr, pd.DataFrame):
        raise TypeError("corr must be a pandas DataFrame")

    # Apply seaborn theme locally
    sns.set_theme(style="darkgrid", context="notebook")

    plt.figure(figsize=figsize)

    ax = sns.heatmap(
        corr,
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

    # Reset matplotlib defaults (so we don't leak style outside)
    plt.rcdefaults()
