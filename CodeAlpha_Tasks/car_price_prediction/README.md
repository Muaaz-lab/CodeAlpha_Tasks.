# CodeAlpha_CarPricePrediction

**Data Science Internship — Task 3: Car Price Prediction with Machine Learning**

## Overview
Predicts the selling price of a car from its specifications (engine size, horsepower,
curb weight, mileage, brand, body style, etc.) using regression models.

## Dataset
`data/CarPrice_Assignment.csv` — 205 cars, 26 features (the classic Geely Auto
US-market-entry pricing study dataset).

## Approach
1. **Feature engineering** — extracted `CarBrand` from the `CarName` field and
   fixed inconsistent brand spellings (e.g. `maxda` → `mazda`).
2. **EDA** — price distribution, correlation heatmap, top correlated features,
   and average price by brand (see `outputs/`).
3. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder`
   for categorical features, combined via a `ColumnTransformer`.
4. **Models** — Linear Regression (baseline) and Random Forest Regressor,
   compared on an 80/20 train-test split.
5. **Evaluation** — MAE, RMSE, and R² on held-out test data.

## Results

| Model              | MAE (USD) | RMSE (USD) | R²     |
|---------------------|----------:|-----------:|-------:|
| Linear Regression    | 1,807.70  | 2,794.41   | 0.9011 |
| Random Forest        | 1,246.65  | 1,812.49   | 0.9584 |

**Random Forest was the best-performing model (R² = 0.958).**

The strongest price drivers are engine size, curb weight, horsepower, and
car width (see `outputs/top_correlations.png` and `outputs/feature_importance.png`).

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python car_price_prediction.py
```
All charts and the model comparison table are written to `outputs/`.

## Files
- `car_price_prediction.py` — full pipeline (EDA → preprocessing → training → evaluation)
- `data/CarPrice_Assignment.csv` — dataset
- `outputs/` — generated charts and `model_comparison.csv`
