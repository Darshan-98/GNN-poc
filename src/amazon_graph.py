from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class GraphFrames:
    customers: pd.DataFrame
    categories: pd.DataFrame
    edges: pd.DataFrame


def load_amazon_data(
    purchases_path: str,
    surveys_path: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    purchases_df = pd.read_csv(purchases_path)
    surveys_df = pd.read_csv(surveys_path)
    return purchases_df, surveys_df


def build_graph_frames(
    purchases_df: pd.DataFrame,
    surveys_df: pd.DataFrame,
) -> GraphFrames:
    df = purchases_df.copy()
    df = df.dropna(subset=["Category"])

    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Order Date"])

    max_date = df["Order Date"].max()
    df["recency_days"] = (max_date - df["Order Date"]).dt.days

    edge_df = (
        df.groupby(["Survey ResponseID", "Category"], as_index=False)
        .agg(
            purchase_count=("Order Date", "count"),
            total_quantity=("Quantity", "sum"),
            avg_price_per_unit=("Purchase Price Per Unit", "mean"),
            first_purchase_days=("Order Date", lambda x: (max_date - x.min()).days),
            last_purchase_days=("Order Date", lambda x: (max_date - x.max()).days),
            avg_recency_days=("recency_days", "mean"),
        )
        .copy()
    )

    customer_df = surveys_df.copy()
    customer_df = customer_df.rename(
        columns={
            "Q-demos-age": "age_group",
            "Q-demos-hispanic": "ethnicity_hispanic",
            "Q-demos-race": "race",
            "Q-demos-education": "education_level",
            "Q-demos-income": "income_bracket",
            "Q-demos-gender": "gender",
            "Q-demos-state": "state",
        }
    )

    categories = pd.DataFrame({"Category": sorted(df["Category"].unique())})

    return GraphFrames(customers=customer_df, categories=categories, edges=edge_df)


def normalize_edge_features(edge_df: pd.DataFrame) -> pd.DataFrame:
    normalized = edge_df.copy()
    feature_cols = [
        "purchase_count",
        "total_quantity",
        "avg_price_per_unit",
        "first_purchase_days",
        "last_purchase_days",
        "avg_recency_days",
    ]
    for col in feature_cols:
        if col in normalized.columns:
            values = normalized[col].astype(float).values
            if np.std(values) > 0:
                normalized[col] = (values - np.mean(values)) / np.std(values)
    return normalized
