"""
visualizations.py
Plotting functions for EDA and model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(df: pd.DataFrame, figsize: tuple = (14, 10), save_path: str | None = None):
    """Generate a correlation heatmap of numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, square=True, linewidths=0.5, ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_price_distribution(df: pd.DataFrame, save_path: str | None = None):
    """Plot the distribution of house prices."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw price distribution
    axes[0].hist(df["price"], bins=50, color="#2196F3", edgecolor="white", alpha=0.8)
    axes[0].set_title("Price Distribution", fontsize=14)
    axes[0].set_xlabel("Price ($)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(df["price"].median(), color="red", linestyle="--", label="Median")
    axes[0].legend()

    # Log-transformed price
    if "log_price" in df.columns:
        axes[1].hist(df["log_price"], bins=50, color="#4CAF50", edgecolor="white", alpha=0.8)
        axes[1].set_title("Log(Price) Distribution", fontsize=14)
        axes[1].set_xlabel("Log(Price)")
        axes[1].set_ylabel("Count")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_predicted_vs_actual(y_test: np.ndarray, y_pred: np.ndarray, model_name: str = "Model", save_path: str | None = None):
    """Scatter plot of predicted vs actual values with perfect-prediction line."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="#2196F3")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")

    ax.set_xlabel("Actual Price ($)", fontsize=12)
    ax.set_ylabel("Predicted Price ($)", fontsize=12)
    ax.set_title(f"{model_name}: Predicted vs Actual", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_residuals(y_test: np.ndarray, y_pred: np.ndarray, model_name: str = "Model", save_path: str | None = None):
    """Plot residuals to check for patterns."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color="#FF9800")
    axes[0].axhline(y=0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Price ($)")
    axes[0].set_ylabel("Residual ($)")
    axes[0].set_title(f"{model_name}: Residuals vs Predicted")

    # Residual distribution
    axes[1].hist(residuals, bins=50, color="#9C27B0", edgecolor="white", alpha=0.8)
    axes[1].axvline(x=0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"{model_name}: Residual Distribution")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, save_path: str | None = None):
    """Horizontal bar chart of top feature importances."""
    top = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4CAF50" if c > 0 else "#F44336" for c in top["coefficient"]]
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.set_xlabel("Coefficient Value")
    ax.set_title("Top Feature Importances (Linear Model)", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
