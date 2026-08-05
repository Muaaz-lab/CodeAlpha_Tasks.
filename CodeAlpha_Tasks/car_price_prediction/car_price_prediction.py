"""
CodeAlpha Data Science Internship — Task 3
Car Price Prediction with Machine Learning
--------------------------------------------
Predicts the price of a car based on its specifications (engine size, horsepower,
mileage, brand, body type, etc.) using regression models.

Dataset: CarPrice_Assignment.csv (205 cars, 26 features) — a widely used
automotive pricing dataset (Geely Auto market-entry study).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
OUT = "outputs"
import os
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("data/CarPrice_Assignment.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------
# CarName contains "brand model" - extract just the brand (goodwill proxy)
df["CarBrand"] = df["CarName"].str.split(" ").str[0].str.lower()

# Fix inconsistent brand spellings (common data-quality issue in this dataset)
brand_fixes = {
    "maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota",
    "vokswagen": "volkswagen", "vw": "volkswagen", "nissan": "nissan",
}
df["CarBrand"] = df["CarBrand"].replace(brand_fixes)

df = df.drop(columns=["car_ID", "CarName"])

# ---------------------------------------------------------------
# 3. EDA visuals
# ---------------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.histplot(df["price"], bins=30, kde=True, color="#2E86AB")
plt.title("Distribution of Car Prices")
plt.xlabel("Price (USD)")
plt.tight_layout()
plt.savefig(f"{OUT}/price_distribution.png", dpi=140)
plt.close()

num_cols = df.select_dtypes(include=np.number).columns
plt.figure(figsize=(11, 9))
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap — Numeric Features")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=140)
plt.close()

top_corr = df[num_cols].corr()["price"].drop("price").sort_values(key=abs, ascending=False)
plt.figure(figsize=(7, 6))
top_corr.head(10).plot(kind="barh", color="#2E86AB")
plt.title("Top 10 Features Correlated with Price")
plt.xlabel("Correlation with Price")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUT}/top_correlations.png", dpi=140)
plt.close()

brand_avg = df.groupby("CarBrand")["price"].mean().sort_values(ascending=False)
plt.figure(figsize=(8, 8))
brand_avg.plot(kind="barh", color="#A23B72")
plt.title("Average Price by Brand")
plt.xlabel("Average Price (USD)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUT}/avg_price_by_brand.png", dpi=140)
plt.close()

print("EDA plots saved to outputs/")
print("\nTop correlated numeric features with price:\n", top_corr.head(8))

# ---------------------------------------------------------------
# 4. Train/test split
# ---------------------------------------------------------------
X = df.drop(columns=["price"])
y = df["price"]

categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ---------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, max_depth=None),
}

results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    fitted_pipelines[name] = pipe
    print(f"\n{name}")
    print(f"  MAE : ${mae:,.2f}")
    print(f"  RMSE: ${rmse:,.2f}")
    print(f"  R2  : {r2:.4f}")

# ---------------------------------------------------------------
# 6. Comparison chart
# ---------------------------------------------------------------
results_df = pd.DataFrame(results).T
results_df.to_csv(f"{OUT}/model_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
    results_df[metric].plot(kind="bar", ax=ax, color=["#2E86AB", "#A23B72"])
    ax.set_title(metric)
    ax.set_xticklabels(results_df.index, rotation=15)
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=140)
plt.close()

# ---------------------------------------------------------------
# 7. Best model — actual vs predicted plot
# ---------------------------------------------------------------
best_name = results_df["R2"].idxmax()
best_pipe = fitted_pipelines[best_name]
best_preds = best_pipe.predict(X_test)

plt.figure(figsize=(6.5, 6.5))
plt.scatter(y_test, best_preds, alpha=0.6, color="#2E86AB", edgecolor="k")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
plt.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
plt.xlabel("Actual Price (USD)")
plt.ylabel("Predicted Price (USD)")
plt.title(f"Actual vs Predicted Price — {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/actual_vs_predicted.png", dpi=140)
plt.close()

# ---------------------------------------------------------------
# 8. Feature importance (Random Forest)
# ---------------------------------------------------------------
if "Random Forest" in fitted_pipelines:
    rf_pipe = fitted_pipelines["Random Forest"]
    feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 7))
    imp_series.plot(kind="barh", color="#F18F01")
    plt.title("Top 15 Feature Importances — Random Forest")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=140)
    plt.close()

print(f"\nBest model: {best_name} (R2 = {results_df.loc[best_name, 'R2']:.4f})")
print("\nAll outputs saved in the outputs/ folder.")
