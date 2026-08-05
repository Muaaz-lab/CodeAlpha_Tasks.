"""
CodeAlpha Data Science Internship — Task 4
Sales Prediction using Python
--------------------------------------------
Predicts product sales based on advertising spend across TV, Radio and
Newspaper channels, and analyzes which channel drives the most impact.

Dataset: Advertising.csv (200 markets) — TV, radio, newspaper ad spend (in
thousands of $) and resulting sales (in thousands of units).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load & clean data
# ---------------------------------------------------------------
df = pd.read_csv("data/Advertising.csv")
df = df.rename(columns={df.columns[0]: "id"}).drop(columns=["id"])
df.columns = [c.strip().lower() for c in df.columns]
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(df.describe())

# ---------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------
plt.figure(figsize=(6, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Ad Spend and Sales")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=140)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col in zip(axes, ["tv", "radio", "newspaper"]):
    sns.regplot(x=col, y="sales", data=df, ax=ax,
                scatter_kws={"alpha": 0.6, "color": "#2E86AB"},
                line_kws={"color": "#A23B72"})
    ax.set_title(f"{col.title()} Spend vs Sales")
plt.tight_layout()
plt.savefig(f"{OUT}/spend_vs_sales.png", dpi=140)
plt.close()

plt.figure(figsize=(6, 5))
sns.histplot(df["sales"], bins=20, kde=True, color="#2E86AB")
plt.title("Distribution of Sales")
plt.tight_layout()
plt.savefig(f"{OUT}/sales_distribution.png", dpi=140)
plt.close()

# ---------------------------------------------------------------
# 3. Train/test split
# ---------------------------------------------------------------
X = df[["tv", "radio", "newspaper"]]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------------
# 4. Models: Linear Regression, Polynomial Regression, Random Forest
# ---------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Polynomial Regression (deg=2)": make_pipeline(PolynomialFeatures(degree=2), LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

results = {}
fitted = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    fitted[name] = model
    print(f"\n{name}\n  MAE : {mae:.3f}\n  RMSE: {rmse:.3f}\n  R2  : {r2:.4f}")

results_df = pd.DataFrame(results).T
results_df.to_csv(f"{OUT}/model_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
    results_df[metric].plot(kind="bar", ax=ax, color=["#2E86AB", "#F18F01", "#A23B72"])
    ax.set_title(metric)
    ax.set_xticklabels(results_df.index, rotation=20, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=140)
plt.close()

# ---------------------------------------------------------------
# 5. Best model — actual vs predicted
# ---------------------------------------------------------------
best_name = results_df["R2"].idxmax()
best_model = fitted[best_name]
best_preds = best_model.predict(X_test)

plt.figure(figsize=(6.5, 6.5))
plt.scatter(y_test, best_preds, alpha=0.7, color="#2E86AB", edgecolor="k")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
plt.plot(lims, lims, "r--", label="Perfect Prediction")
plt.xlabel("Actual Sales (thousands of units)")
plt.ylabel("Predicted Sales (thousands of units)")
plt.title(f"Actual vs Predicted Sales — {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/actual_vs_predicted.png", dpi=140)
plt.close()

# ---------------------------------------------------------------
# 6. Linear regression coefficients — channel impact
# ---------------------------------------------------------------
lr = fitted["Linear Regression"]
coef_series = pd.Series(lr.coef_, index=X.columns).sort_values(ascending=False)
print("\nLinear regression coefficients (impact per $1000 spend):\n", coef_series)

plt.figure(figsize=(6, 4))
coef_series.plot(kind="barh", color="#2E86AB")
plt.title("Sales Impact per $1,000 of Ad Spend, by Channel")
plt.xlabel("Increase in Sales (thousands of units)")
plt.tight_layout()
plt.savefig(f"{OUT}/channel_impact.png", dpi=140)
plt.close()

print(f"\nBest model: {best_name} (R2 = {results_df.loc[best_name, 'R2']:.4f})")
print("\nAll outputs saved in the outputs/ folder.")
