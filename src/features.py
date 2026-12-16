"""
Feature engineering for Part B models.
build_features is designed to be the first step of a scikit-learn pipeline
via FunctionTransformer so that frequency counts travel with the saved model.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def get_freq_counts(train: pd.DataFrame) -> dict:
    """Compute restaurant frequency counts from training set only."""
    return train["restaurant_id"].value_counts().to_dict()


def build_features(df: pd.DataFrame, freq_counts: dict = None) -> pd.DataFrame:
    """
    Feature engineering function.
    - Joins restaurants
    - Extracts hour + peak flag
    - Cyclical encoding of hour
    - Frequency encoding of restaurant_id
    - Interaction and binned features
    """
    if freq_counts is None:
        freq_counts = {}

    df = df.copy()

    # Join restaurants
    rest = pd.read_csv(DATA / "restaurants.csv")
    df = df.merge(rest, on="restaurant_id", how="left")

    # Time features
    if not pd.api.types.is_datetime64_any_dtype(df["order_ts"]):
        df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")
    df["hour"] = df["order_ts"].dt.hour
    df["peak_hour"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(int)

    # Cyclical hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Frequency encoding
    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    # Interaction: distance * rain indicator
    df["is_rain"] = (df["weather"] == "rain").astype(int)
    df["is_heavy_rain"] = (df["weather"] == "heavy_rain").astype(int)
    df["dist_x_rain"] = df["distance_km"].fillna(0) * df["is_rain"]

    # Binned distance
    df["distance_bin"] = pd.cut(
        df["distance_km"].fillna(df["distance_km"].median()),
        bins=[-0.1, 3, 7, 20],
        labels=["short", "medium", "long"]
    ).astype(str)

    return df


def make_eta_validation_split(train: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Single 80/20 split of the training set used for all val_rmse and early stopping."""
    return train_test_split(train, test_size=test_size, random_state=random_state)


# Columns that must never be used as features (leakage register)
LEAKAGE_EXCLUDE = {
    "order_id": "identifier, not predictive",
    "cancelled": "target of Stage 2, future outcome",
    "refund_issued": "recorded after order outcome, pure leakage",
    "delivery_time_min": "target of Stage 1",
}

# Availability decisions (order-time view)
# prep_time_min and rider_load are known / estimated at order time in this synthetic setting
# and are kept for both ETA and cancellation models.
KEEP_AT_ORDER_TIME = ["prep_time_min", "rider_load"]
