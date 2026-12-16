"""
Part A cleaning utilities for the Zomato Order Intelligence Platform.
All functions are deterministic and use seed 42 where randomness is needed.
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the four required cleaning steps in order.
    Returns the cleaned DataFrame.
    Logs are written by the calling script.
    """
    df = df.copy()

    # Cleaning step 1: remove exact duplicate rows, keep first
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Cleaning step 2: standardise strings
    # strip whitespace, city to title case, map Bangalore -> Bengaluru
    # replace text "NA" in weather with true missing
    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    df["weather"] = df["weather"].replace({"NA": np.nan, "na": np.nan, "Na": np.nan})

    # Cleaning step 3: correct types
    # order_value_inr: convert text like "INR 1,240" to float
    def parse_value(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).replace("INR", "").replace(",", "").strip()
        try:
            return float(s)
        except Exception:
            return np.nan

    df["order_value_inr"] = df["order_value_inr"].apply(parse_value)

    # order_ts: parse both formats explicitly
    def parse_ts(val):
        if pd.isna(val):
            return pd.NaT
        s = str(val).strip()
        for fmt in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"):
            try:
                return pd.to_datetime(s, format=fmt)
            except Exception:
                continue
        return pd.NaT

    df["order_ts"] = df["order_ts"].apply(parse_ts)

    # Cleaning step 4: remove impossible values
    # items == 0 or distance_km < 0
    mask_ok = (df["items"] >= 1) & ((df["distance_km"].isna()) | (df["distance_km"] > 0))
    df = df.loc[mask_ok].reset_index(drop=True)

    return df


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """
    Add is_value_outlier column using IQR fences computed on train only.
    Keep flagged rows (do not remove).
    """
    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower) | (train["order_value_inr"] > upper)
    ).astype(int)
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower) | (test["order_value_inr"] > upper)
    ).astype(int)

    return train, test, lower, upper


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """
    Impute medians (numeric) and mode (weather) learned on train only.
    Apply to both. Assert zero missing afterwards.
    """
    train = train.copy()
    test = test.copy()

    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    for col in numeric_cols:
        med = train[col].median()
        train[col] = train[col].fillna(med)
        test[col] = test[col].fillna(med)

    # weather mode
    mode_weather = train["weather"].mode(dropna=True)
    fill_weather = mode_weather.iloc[0] if len(mode_weather) > 0 else "clear"
    train["weather"] = train["weather"].fillna(fill_weather)
    test["weather"] = test["weather"].fillna(fill_weather)

    # Assert
    miss_train = train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
    miss_test = test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
    assert miss_train == 0, f"Train still has {miss_train} missing cells"
    assert miss_test == 0, f"Test still has {miss_test} missing cells"

    return train, test
