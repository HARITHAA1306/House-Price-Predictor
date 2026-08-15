"""
train_model.py
---------------
Trains and compares regression models for the House Price Prediction
System, then saves the BEST model together with its full preprocessing
pipeline (imputation + one-hot encoding of `location`) as a single
scikit-learn Pipeline object using joblib.

Run this file directly (and only) whenever you want to retrain:
    python train_model.py

Flask (app.py) never retrains the model itself — it only loads the
.pkl file this script produces.

IMPORTANT: dataset/house_data.csv is a SMALL SYNTHETIC dataset created
by generate_sample_data.py purely to demonstrate the project structure.
The metrics printed below are NOT representative of real-world
house-price prediction accuracy. See README.md for real datasets.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display available on a server / headless box
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "dataset/house_data.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "house_price_pipeline.pkl")
PLOTS_DIR = "eda_plots"

NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "floors", "parking", "house_age"]
CATEGORICAL_FEATURES = ["location"]
TARGET = "price"


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV into a DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run generate_sample_data.py first, "
            "or place a real house_data.csv in the dataset/ folder."
        )
    return pd.read_csv(path)


def explore_data(df: pd.DataFrame) -> None:
    """Print a quick summary and save a few EDA plots to eda_plots/."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("\n--- Dataset shape ---")
    print(df.shape)

    print("\n--- Dataset info ---")
    print(df.info())

    print("\n--- Summary statistics ---")
    print(df.describe(include="all"))

    print("\n--- Missing values per column ---")
    print(df.isnull().sum())

    print(f"\n--- Duplicate rows: {df.duplicated().sum()} ---")

    # Correlation heatmap (numeric columns only)
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
    plt.close()

    # Price distribution
    plt.figure(figsize=(7, 5))
    sns.histplot(df[TARGET].dropna(), kde=True)
    plt.title("Price Distribution")
    plt.xlabel("Price (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "price_distribution.png"))
    plt.close()

    # Area vs Price
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="area", y=TARGET, hue="bedrooms", palette="viridis")
    plt.title("Area vs Price")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "area_vs_price.png"))
    plt.close()

    # Bedrooms vs Price
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="bedrooms", y=TARGET)
    plt.title("Bedrooms vs Price")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "bedrooms_vs_price.png"))
    plt.close()

    print(f"\nEDA plots saved to '{PLOTS_DIR}/'")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic, transparent cleaning steps done BEFORE the sklearn pipeline:
    - drop exact duplicate rows
    - drop rows with an unreasonable / impossible target value
    (Missing-value imputation and categorical encoding are handled
    INSIDE the sklearn Pipeline below, not here, so that the exact
    same logic is guaranteed to run again at prediction time.)
    """
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows.")

    # Unreasonable-value checks (domain sanity checks, not statistical outlier removal)
    before = len(df)
    df = df[(df["area"] > 0) & (df["area"] < 20000)]
    df = df[(df["bedrooms"] > 0) & (df["bedrooms"] <= 15)]
    df = df[df[TARGET] > 0]
    print(f"Removed {before - len(df)} rows with unreasonable values.")

    return df.reset_index(drop=True)


def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    ColumnTransformer that:
    - imputes missing numeric values with the median
    - imputes missing categorical values with the most frequent value,
      then one-hot encodes `location`
    This is fit ONLY on training data and reused as-is at prediction time.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def get_candidate_models() -> dict:
    """Return the regression models we want to compare."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }


def evaluate_model(y_true, y_pred) -> dict:
    """Compute regression metrics. NOTE: 'accuracy' is not used — this is regression."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def train_and_compare(X_train, X_test, y_train, y_test, preprocessor):
    """Train every candidate model inside a full Pipeline and evaluate it."""
    results = []
    fitted_pipelines = {}

    for name, model in get_candidate_models().items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate_model(y_test, predictions)
        metrics["Model"] = name
        results.append(metrics)
        fitted_pipelines[name] = pipeline

        if name == "Random Forest":
            # Actual vs Predicted plot for our typically-strongest model
            plt.figure(figsize=(6, 6))
            plt.scatter(y_test, predictions, alpha=0.5)
            lims = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
            plt.plot(lims, lims, "r--")
            plt.xlabel("Actual Price")
            plt.ylabel("Predicted Price")
            plt.title(f"Actual vs Predicted - {name}")
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"))
            plt.close()

    results_df = pd.DataFrame(results)[["Model", "MAE", "MSE", "RMSE", "R2"]]
    results_df = results_df.sort_values("R2", ascending=False).reset_index(drop=True)
    return results_df, fitted_pipelines


def main():
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - MODEL TRAINING")
    print("=" * 60)

    df = load_data(DATA_PATH)
    explore_data(df)
    df = clean_data(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessing_pipeline()
    results_df, fitted_pipelines = train_and_compare(
        X_train, X_test, y_train, y_test, preprocessor
    )

    print("\n--- Model comparison (sorted by R2, higher is better) ---")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\nBest model selected: {best_model_name}")

    if len(df) < 2000:
        print(
            "\nNOTE: This dataset is small/synthetic. The metrics above are for "
            "DEMONSTRATION of the pipeline only and do not reflect real-world "
            "predictive accuracy. Do not use this model for real financial decisions."
        )

    os.makedirs(MODEL_DIR, exist_ok=True)
    # Save the ENTIRE pipeline (preprocessing + model) as one object so
    # prediction-time code never has to re-implement preprocessing logic.
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "metrics": results_df.iloc[0].to_dict(),
        "feature_order": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "known_locations": sorted(df["location"].dropna().unique().tolist()),
    }, MODEL_PATH)
    print(f"\nSaved trained pipeline to '{MODEL_PATH}'")


if __name__ == "__main__":
    main()
