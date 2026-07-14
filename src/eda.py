"""Exploratory analysis for the Amsterdam listings data.

Produces the "Data Understanding" visual summaries for the report and saves
figures to reports/figures/. Run with: uv run src/eda.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

from viz_style import CATEGORICAL, INK, apply_matplotlib_style

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "listings.csv"
FIG_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"

apply_matplotlib_style()


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW, low_memory=False)
    df["price_clean"] = (
        df["price"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
    )
    df["is_commercial_host"] = (df["host_listings_count"] > 1).astype(int)
    return df


def summarize(df: pd.DataFrame) -> None:
    print(f"Rows x cols: {df.shape}")
    print("\nTarget balance (is_commercial_host):")
    print(df["is_commercial_host"].value_counts(normalize=True).round(3))

    print("\nMissingness (top 15 columns of interest):")
    cols_of_interest = [
        "price", "bedrooms", "bathrooms", "review_scores_rating",
        "host_is_superhost", "license", "reviews_per_month",
        "host_response_rate", "neighbourhood_cleansed", "room_type",
    ]
    missing = df[cols_of_interest].isna().mean().sort_values(ascending=False)
    print((missing * 100).round(1).astype(str) + "%")

    print("\nprice_clean describe (outliers visible in max/std):")
    print(df["price_clean"].describe().round(1))


def plot_target_balance(df: pd.DataFrame) -> None:
    counts = df["is_commercial_host"].value_counts().sort_index()
    labels = ["Single-listing host", "Multi-listing host"]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=[CATEGORICAL[0], CATEGORICAL[5]], width=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 50, f"{v:,}", ha="center",
                 color=INK["primary"], fontsize=10)
    ax.set_ylabel("Listings")
    ax.set_title("Target class balance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_balance.png", dpi=150)
    plt.close(fig)


def plot_price_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    clipped = df["price_clean"].clip(upper=df["price_clean"].quantile(0.99))
    ax.hist(clipped, bins=40, color=CATEGORICAL[0])
    ax.set_xlabel("Price per night (EUR, clipped at p99)")
    ax.set_ylabel("Listings")
    ax.set_title("Price distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "price_distribution.png", dpi=150)
    plt.close(fig)


def plot_geo_scatter(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, color, name in [(0, CATEGORICAL[0], "Single-listing"), (1, CATEGORICAL[5], "Multi-listing")]:
        sub = df[df["is_commercial_host"] == label]
        ax.scatter(sub["longitude"], sub["latitude"], s=4, alpha=0.4, color=color, label=name)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Listings by host type (geographic spread)")
    ax.legend(frameon=False, markerscale=3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "geo_scatter.png", dpi=150)
    plt.close(fig)


def plot_neighbourhood_dendrogram(df: pd.DataFrame) -> None:
    """Hierarchical plot for the taxonomy's Data Prep/Exploration stage."""
    agg = df.groupby("neighbourhood_cleansed").agg(
        mean_price=("price_clean", "mean"),
        mean_availability=("availability_365", "mean"),
        mean_review_score=("review_scores_rating", "mean"),
        pct_commercial=("is_commercial_host", "mean"),
        n_listings=("id", "count"),
    ).dropna()

    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(agg.values)
    Z = linkage(X, method="ward")

    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(Z, labels=agg.index.tolist(), leaf_rotation=90, ax=ax,
               color_threshold=0, above_threshold_color=CATEGORICAL[0])
    ax.set_title("Neighbourhood similarity (hierarchical clustering on price/availability/reviews/commercial-share)")
    ax.set_ylabel("Ward distance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "neighbourhood_dendrogram.png", dpi=150)
    plt.close(fig)


def plot_correlation(df: pd.DataFrame) -> None:
    numeric_cols = [
        "price_clean", "accommodates", "bedrooms", "beds", "minimum_nights",
        "availability_365", "number_of_reviews", "reviews_per_month",
        "review_scores_rating", "is_commercial_host",
    ]
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=90)
    ax.set_yticklabels(numeric_cols)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    summarize(df)
    plot_target_balance(df)
    plot_price_distribution(df)
    plot_geo_scatter(df)
    plot_neighbourhood_dendrogram(df)
    plot_correlation(df)
    print(f"\nFigures saved to {FIG_DIR}")
