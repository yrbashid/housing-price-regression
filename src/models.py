"""
models.py
Model training, evaluation, and comparison for housing price prediction.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def train_evaluate_models(
    df: pd.DataFrame,
    target: str = "price",
    feature_sets: dict | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train multiple regression models and return evaluation metrics.

    Args:
        df: Engineered DataFrame
        target: Target column name
        feature_sets: Dict mapping model names to feature lists.
                      If None, uses default configurations.
        test_size: Proportion of data for test set
        random_state: Random seed for reproducibility

    Returns:
        Dictionary of model_name -> metrics dict
    """
    if feature_sets is None:
        feature_sets = _default_feature_sets(df)

    results = {}

    for name, config in feature_sets.items():
        features = config["features"]
        model_class = config.get("model", LinearRegression)
        model_params = config.get("params", {})

        # Ensure all features exist in the DataFrame
        available = [f for f in features if f in df.columns]
        if not available:
            continue

        X = df[available].values
        y = df[target].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Train
        model = model_class(**model_params)
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)

        # Cross-validation R²
        cv_scores = cross_val_score(
            model_class(**model_params), X, y, cv=5, scoring="r2"
        )

        results[name] = {
            "model": model,
            "r2": r2,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "cv_r2_mean": cv_scores.mean(),
            "cv_r2_std": cv_scores.std(),
            "features": available,
            "y_test": y_test,
            "y_pred": y_pred,
        }

    return results


def _default_feature_sets(df: pd.DataFrame) -> dict:
    """Build default model configurations."""
    basic_features = [
        "sqft_living", "bedrooms", "bathrooms", "floors",
        "condition", "grade",
    ]

    full_features = [
        "sqft_living", "sqft_lot", "bedrooms", "bathrooms",
        "floors", "waterfront", "view", "condition", "grade",
        "sqft_above", "sqft_basement", "lat", "long",
    ]

    # Add engineered features if available
    engineered = ["home_age", "was_renovated", "living_lot_ratio", "bath_per_bed"]
    full_features += [f for f in engineered if f in df.columns]

    return {
        "Simple Linear (sqft_living)": {
            "features": ["sqft_living"],
            "model": LinearRegression,
        },
        "Multiple Linear": {
            "features": basic_features,
            "model": LinearRegression,
        },
        "Full Linear": {
            "features": full_features,
            "model": LinearRegression,
        },
        "Ridge Regression": {
            "features": full_features,
            "model": Ridge,
            "params": {"alpha": 1.0},
        },
        "Lasso Regression": {
            "features": full_features,
            "model": Lasso,
            "params": {"alpha": 1.0},
        },
    }


def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Extract and sort feature coefficients from a linear model."""
    coefs = model.coef_ if hasattr(model, "coef_") else []
    importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    })
    return importance.sort_values("abs_coefficient", ascending=False)


def print_results_table(results: dict) -> None:
    """Print a formatted comparison table of model results."""
    print(f"\n{'Model':<35} {'R²':>8} {'RMSE':>12} {'MAE':>12} {'CV R² (±σ)':>15}")
    print("-" * 85)
    for name, m in results.items():
        cv_str = f"{m['cv_r2_mean']:.4f} (±{m['cv_r2_std']:.4f})"
        print(
            f"{name:<35} {m['r2']:>8.4f} {m['rmse']:>12,.0f} "
            f"{m['mae']:>12,.0f} {cv_str:>15}"
        )
