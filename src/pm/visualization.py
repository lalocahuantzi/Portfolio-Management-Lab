import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

def plot_corr_heatmap(
    corr,
    *,
    title = "Correlation Matrix of Returns",
    figsize=(10, 8),
    annot = False,
    fmt = ".2f",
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
    cluster = True,
    lower_triangle = True,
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