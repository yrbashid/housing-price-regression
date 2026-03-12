"""
main.py
Run the full housing price regression analysis pipeline.
"""

import argparse
import os

from src.data_loader import load_and_clean, get_data_summary
from src.feature_engineering import engineer_features
from src.models import train_evaluate_models, get_feature_importance, print_results_table
from src.visualizations import (
    plot_correlation_heatmap,
    plot_price_distribution,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_feature_importance,
)
from src.utils import ensure_dirs


def main():
    parser = argparse.ArgumentParser(description="Housing Price Regression Analysis")
    parser.add_argument(
        "--data", "-d",
        default="data/kc_house_data.csv",
        help="Path to the King County house sales CSV",
    )
    parser.add_argument(
        "--output", "-o",
        default="results/",
        help="Directory to save output plots and reports",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots (faster execution)",
    )
    args = parser.parse_args()

    ensure_dirs()

    # Step 1: Load and clean
    print("Loading dataset...")
    df = load_and_clean(args.data)
    summary = get_data_summary(df)
    print(f"Dataset shape: {summary['shape']}")

    # Step 2: Feature engineering
    print("Engineering features...")
    df = engineer_features(df)

    # Step 3: EDA plots
    if not args.no_plots:
        print("Generating EDA visualizations...")
        plot_correlation_heatmap(df, save_path=os.path.join(args.output, "correlation_heatmap.png"))
        plot_price_distribution(df, save_path=os.path.join(args.output, "price_distribution.png"))

    # Step 4: Train and evaluate models
    print("Training models...")
    results = train_evaluate_models(df, target="price")
    print_results_table(results)

    # Step 5: Model evaluation plots
    if not args.no_plots:
        print("Generating evaluation plots...")
        for name, metrics in results.items():
            safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            plot_predicted_vs_actual(
                metrics["y_test"], metrics["y_pred"], model_name=name,
                save_path=os.path.join(args.output, f"pred_vs_actual_{safe_name}.png"),
            )
            plot_residuals(
                metrics["y_test"], metrics["y_pred"], model_name=name,
                save_path=os.path.join(args.output, f"residuals_{safe_name}.png"),
            )

        # Feature importance for the best model
        best_name = max(results, key=lambda k: results[k]["r2"])
        best = results[best_name]
        importance = get_feature_importance(best["model"], best["features"])
        plot_feature_importance(
            importance,
            save_path=os.path.join(args.output, "feature_importance.png"),
        )

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
