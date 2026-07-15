"""Cleaning and feature engineering for the Amsterdam commercial-host classifier.

Target: is_commercial_host = host_listings_count > 1 (proxy for a professional /
likely-unlicensed operator, per Inside Airbnb's standard usage of this field).

Leakage note: `calculated_host_listings_count*` and `host_total_listings_count`
are Inside-Airbnb-derived restatements of the same host_listings_count the target
is built from -- they are dropped entirely rather than used as features, since
they would let the tree "predict" the label by near-tautology instead of by
genuinely predictive listing characteristics.
"""

import ast
import re

import numpy as np
import pandas as pd

LEAKY_COLUMNS = [
    "host_listings_count", "host_total_listings_count",
    "calculated_host_listings_count", "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms", "calculated_host_listings_count_shared_rooms",
]

TOP_PROPERTY_TYPES_N = 8

# Raw columns the live app (app.py) actually touches -- used both to read a
# smaller in-memory frame and to ship a physically smaller CSV to the app
# (see src/download_data.py), since the full release carries many unused
# text/URL columns (descriptions, photos, host bios) the app never reads.
APP_COLUMNS = [
    "accommodates", "amenities", "availability_30", "availability_365",
    "bathrooms", "bathrooms_text", "bedrooms", "beds", "host_is_superhost",
    "host_listings_count", "license", "maximum_nights", "minimum_nights",
    "neighbourhood_cleansed", "number_of_reviews", "price", "property_type",
    "review_scores_rating", "reviews_per_month", "room_type",
]


def _parse_price(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r"[$,]", "", regex=True).astype(float)


def _parse_bathrooms(df: pd.DataFrame) -> pd.Series:
    extracted = df["bathrooms_text"].astype(str).str.extract(r"([\d.]+)")[0]
    parsed = pd.to_numeric(extracted, errors="coerce")
    return df["bathrooms"].fillna(parsed)


def _count_amenities(series: pd.Series) -> pd.Series:
    def count(x):
        try:
            return len(ast.literal_eval(x))
        except (ValueError, SyntaxError):
            return 0
    return series.fillna("[]").apply(count)


def _bucket_property_type(series: pd.Series) -> pd.Series:
    top = series.value_counts().nlargest(TOP_PROPERTY_TYPES_N).index
    return series.where(series.isin(top), other="Other")


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Returns (X, df_with_engineered_columns, numeric_feature_names, categorical_feature_names).

    `df` must already have `is_commercial_host` set (see load_raw_with_target) --
    the target itself is left out of X here and read by the caller from df.
    """
    df = df.drop(columns=LEAKY_COLUMNS, errors="ignore").copy()

    df["price_clean"] = _parse_price(df["price"])
    price_by_group = df.groupby(["neighbourhood_cleansed", "room_type"])["price_clean"].transform("median")
    df["price_missing"] = df["price_clean"].isna().astype(int)
    df["price_clean"] = df["price_clean"].fillna(price_by_group).fillna(df["price_clean"].median())

    df["bathrooms_clean"] = _parse_bathrooms(df)
    df["bathrooms_clean"] = df["bathrooms_clean"].fillna(df["bathrooms_clean"].median())
    df["has_shared_bath"] = df["bathrooms_text"].astype(str).str.contains("shared", case=False).astype(int)

    df["amenity_count"] = _count_amenities(df["amenities"])

    df["has_reviews"] = (df["number_of_reviews"] > 0).astype(int)
    df["review_scores_rating"] = df["review_scores_rating"].fillna(df["review_scores_rating"].median())
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

    df["license_status"] = np.select(
        [df["license"].isna(), df["license"].astype(str).str.strip().eq("Exempt")],
        ["missing", "exempt"],
        default="licensed",
    )

    df["host_is_superhost"] = df["host_is_superhost"].map({"t": 1, "f": 0}).fillna(0).astype(int)
    # instant_bookable is entirely unpopulated in this Inside Airbnb release -- dropped, not engineered.

    df["property_type_bucketed"] = _bucket_property_type(df["property_type"])

    numeric_features = [
        "price_clean", "price_missing", "accommodates", "bathrooms_clean",
        "bedrooms", "beds", "amenity_count", "minimum_nights", "maximum_nights",
        "availability_30", "availability_365", "number_of_reviews",
        "reviews_per_month", "review_scores_rating", "has_reviews",
        "has_shared_bath", "host_is_superhost",
    ]
    for col in ["bedrooms", "beds", "minimum_nights", "maximum_nights"]:
        df[col] = df[col].fillna(df[col].median())
    # maximum_nights carries a small number of int32-max sentinel values ("no limit"
    # placeholders) that would dwarf every other feature's scale, even after
    # standardization -- clip at Airbnb's own default cap of 1125 nights.
    df["maximum_nights"] = df["maximum_nights"].clip(upper=1125)

    categorical_features = ["room_type", "property_type_bucketed", "neighbourhood_cleansed", "license_status"]

    X_numeric = df[numeric_features].copy()
    X_categorical = pd.get_dummies(df[categorical_features], prefix=categorical_features)
    X = pd.concat([X_numeric, X_categorical], axis=1)

    return X, df, numeric_features, categorical_features


def load_raw_with_target(raw_csv_path, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path, low_memory=False, usecols=usecols)
    df["is_commercial_host"] = (df["host_listings_count"] > 1).astype(int)
    return df
