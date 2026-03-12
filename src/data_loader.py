"""
data_loader.py
Load and perform initial cleaning on the King County House Sales dataset.
"""

import pandas as pd
import numpy as np


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load the King County dataset and apply initial cleaning steps.

    Steps:
        1. Drop unnecessary ID columns
        2. Convert date column to datetime
        3. Handle missing values
        4. Remove extreme outliers
        5. Correct data types

    Args:
        filepath: Path to kc_house_data.csv

    Returns:
        Cleaned pandas DataFrame
    """
    df = pd.read_csv(filepath)

    # Drop ID column — not a predictive feature
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df["sale_year"] = df["date"].dt.year
        df["sale_month"] = df["date"].dt.month
        df = df.drop(columns=["date"])

    # Handle missing values
    df = _handle_missing(df)

    # Remove extreme outliers (e.g., 33-bedroom houses are likely errors)
    df = _remove_outliers(df)

    return df


def _handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values based on column type."""
    # Numeric columns: fill with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Drop rows that still have nulls
    df = df.dropna()
    return df


def _remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with clearly erroneous values."""
    # Bedrooms: cap at 10 (homes with 33 bedrooms are data entry errors)
    if "bedrooms" in df.columns:
        df = df[df["bedrooms"] <= 10]

    # Price: remove bottom 1% and top 1% for model stability
    if "price" in df.columns:
        lower = df["price"].quantile(0.01)
        upper = df["price"].quantile(0.99)
        df = df[(df["price"] >= lower) & (df["price"] <= upper)]

    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a quick statistical summary of the dataset."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "describe": df.describe().to_dict(),
    }
