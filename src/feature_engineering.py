"""
feature_engineering.py
Feature transforms, creation, and selection for housing price prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering transformations to improve model performance.

    Transforms applied:
        - Log transform of skewed features (price, sqft_living, sqft_lot)
        - Age of home at time of sale
        - Renovation flag and years since renovation
        - Interaction terms for key features
    """
    df = df.copy()

    # Log transforms for right-skewed distributions
    for col in ["price", "sqft_living", "sqft_lot"]:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col])

    # Home age at time of sale
    if "yr_built" in df.columns and "sale_year" in df.columns:
        df["home_age"] = df["sale_year"] - df["yr_built"]

    # Renovation features
    if "yr_renovated" in df.columns:
        df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
        df["years_since_renovation"] = df.apply(
            lambda row: row["sale_year"] - row["yr_renovated"]
            if row["yr_renovated"] > 0
            else row["home_age"],
            axis=1,
        )

    # Total square footage
    if "sqft_living" in df.columns and "sqft_lot" in df.columns:
        df["living_lot_ratio"] = df["sqft_living"] / df["sqft_lot"].replace(0, 1)

    # Bathrooms per bedroom
    if "bathrooms" in df.columns and "bedrooms" in df.columns:
        df["bath_per_bed"] = df["bathrooms"] / df["bedrooms"].replace(0, 1)

    return df


def get_feature_sets() -> dict:
    """Define feature sets for different model configurations."""
    return {
        "simple": ["sqft_living"],
        "basic": [
            "sqft_living", "bedrooms", "bathrooms", "floors",
            "condition", "grade",
        ],
        "full": [
            "sqft_living", "sqft_lot", "bedrooms", "bathrooms",
            "floors", "waterfront", "view", "condition", "grade",
            "sqft_above", "sqft_basement", "lat", "long",
            "home_age", "was_renovated", "living_lot_ratio",
            "bath_per_bed",
        ],
        "log_transformed": [
            "log_sqft_living", "bedrooms", "bathrooms", "floors",
            "waterfront", "view", "condition", "grade",
            "lat", "long", "home_age", "was_renovated",
        ],
    }


def create_polynomial_features(
    X: pd.DataFrame, degree: int = 2, interaction_only: bool = False
) -> tuple[np.ndarray, list[str]]:
    """Generate polynomial and interaction features."""
    poly = PolynomialFeatures(
        degree=degree, interaction_only=interaction_only, include_bias=False
    )
    X_poly = poly.fit_transform(X)
    feature_names = poly.get_feature_names_out(X.columns)
    return X_poly, feature_names


def scale_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Standardize features using training set statistics."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
