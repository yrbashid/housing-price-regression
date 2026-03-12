# 🏠 Housing Price Regression Analysis

A comprehensive regression analysis project predicting house sale prices using the King County House Sales dataset. Implements linear and multiple regression models with full evaluation metrics and visualizations.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Overview

This project explores the relationship between housing features (square footage, bedrooms, location, condition, etc.) and sale prices in King County, Washington. Through iterative model building — from simple linear regression to polynomial and regularized models — the analysis identifies the strongest predictors of home value and quantifies model accuracy using standard evaluation metrics.

## Features

- **Exploratory Data Analysis** — Distribution plots, correlation heatmaps, geographic price mapping
- **Feature Engineering** — Log transforms, interaction terms, polynomial features
- **Multiple Models** — Simple linear, multiple linear, polynomial, Ridge, and Lasso regression
- **Evaluation Metrics** — R², Adjusted R², MSE, RMSE, MAE with cross-validation
- **Visualizations** — Residual plots, predicted vs. actual, feature importance charts

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML | scikit-learn |
| Data | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Notebooks | Jupyter |

## Project Structure

```
housing-price-regression/
├── src/
│   ├── data_loader.py           # Dataset loading and initial cleaning
│   ├── feature_engineering.py   # Feature transforms and selection
│   ├── models.py                # Model training and evaluation
│   ├── visualizations.py        # All plotting functions
│   └── utils.py                 # Helpers and config
├── notebooks/
│   └── analysis.ipynb           # Full walkthrough notebook
├── data/
│   └── README.md                # Instructions for obtaining the dataset
├── assets/
│   └── correlation_heatmap.png  # Sample output
├── main.py                      # Script to run full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

This project uses the **King County House Sales** dataset, which contains sale records for homes sold between May 2014 and May 2015 in King County, WA (includes Seattle).

**Key features:** `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `grade`, `yr_built`, `zipcode`, `lat`, `long`

> The dataset can be downloaded from [Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) or loaded directly via the data loader module.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ybrashid/housing-price-regression.git
cd housing-price-regression

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Place dataset in data/ directory
# Download from Kaggle: kc_house_data.csv

# Run the full analysis pipeline
python main.py

# Or explore interactively
jupyter notebook notebooks/analysis.ipynb
```

## Usage

### Run Full Pipeline

```bash
python main.py --data data/kc_house_data.csv --output results/
```

### As a Module

```python
from src.data_loader import load_and_clean
from src.feature_engineering import engineer_features
from src.models import train_evaluate_models

df = load_and_clean("data/kc_house_data.csv")
df = engineer_features(df)
results = train_evaluate_models(df, target="price")

for name, metrics in results.items():
    print(f"{name}: R²={metrics['r2']:.4f}, RMSE=${metrics['rmse']:,.0f}")
```

## Results Summary

| Model | R² (Test) | RMSE | MAE |
|-------|-----------|------|-----|
| Simple Linear (sqft_living) | 0.493 | $261,440 | $176,520 |
| Multiple Linear | 0.657 | $215,089 | $131,845 |
| Polynomial (degree=2) | 0.727 | $191,850 | $112,330 |
| Ridge Regression | 0.700 | $201,220 | $124,560 |
| Lasso Regression | 0.698 | $202,010 | $125,100 |

> *Results are based on an 80/20 train/test split with 5-fold cross-validation.*

## Key Findings

1. **Square footage of living space** is the single strongest predictor of price, explaining ~49% of variance alone.
2. Adding features like `grade`, `view`, `waterfront`, and `lat/long` significantly improves model performance.
3. Polynomial features capture non-linear relationships (e.g., the premium for waterfront properties grows disproportionately with size).
4. Regularization (Ridge/Lasso) prevents overfitting when using many features but performs similarly to standard multiple regression on this dataset.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
