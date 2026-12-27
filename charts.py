import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


def chart_city_bar(tickets):

    closed = tickets.dropna(
        subset=["resolution_hours"]
    )

    metro = closed[
        closed["city"].isin(METRO_CITIES)
    ]

    city_means = metro.groupby(
        "city"
    )["resolution_hours"].mean()

    city_means = city_means.reindex(
        METRO_CITIES
    )

    highest_city = city_means.idxmax()
    highest_mean = city_means.max()

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.bar(
        city_means.index,
        city_means.values
    )

    ax.set_title(
        f"{highest_city} has the highest mean "
        f"resolution time at {highest_mean:.1f} hours"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)

    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets):

    hours = tickets[
        "resolution_hours"
    ].dropna()

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.hist(
        hours,
        bins=30,
        edgecolor="black"
    )

    ax.set_title(
        f"Resolution times are right-skewed "
        f"with skewness {hours.skew():.2f}"
    )

    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    fig.tight_layout()

    return fig


def chart_corr_heatmap(features):

    numeric = features.select_dtypes(
        include="number"
    )

    correlation = numeric.corr()

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    heatmap = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    labels = correlation.columns

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_yticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        rotation=90
    )

    ax.set_yticklabels(labels)

    for i in range(len(labels)):

        for j in range(len(labels)):

            value = correlation.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7
            )

    # Find the strongest off-diagonal correlation.

    upper_triangle = correlation.where(
        np.triu(
            np.ones(correlation.shape, dtype=bool),
            k=1
        )
    )

    pairs = upper_triangle.stack()

    strongest_pair = pairs.abs().idxmax()

    strongest_value = pairs.loc[
        strongest_pair
    ]

    ax.set_title(
        f"Strongest correlation: "
        f"{strongest_pair[0]} and "
        f"{strongest_pair[1]} "
        f"({strongest_value:.2f})"
    )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Pearson correlation"
    )

    fig.tight_layout()

    return fig