# CodeAlpha Data Science Internship Tasks

Repository containing the Data Science / Machine Learning projects completed during the **CodeAlpha Internship**.

**Tasks included:**
- **Task 3** — Car Price Prediction with Machine Learning  
- **Task 4** — Sales Prediction using Advertising Data  

---

## 📁 Repository Structure

---

## Task 3: Car Price Prediction with Machine Learning

**Goal:** Predict the selling price of a car from its technical specifications (engine size, horsepower, curb weight, brand, body style, etc.).

**Dataset:** `CarPrice_Assignment.csv` — 205 cars, 26 features (classic Geely Auto US-market-entry pricing study).

### Approach
1. **Feature Engineering** — Extracted `CarBrand` from `CarName` and corrected inconsistent spellings (e.g. `maxda` → `mazda`, `porcshce` → `porsche`).
2. **EDA** — Price distribution, correlation heatmap, top correlated features, and average price by brand.
3. **Preprocessing** — `StandardScaler` for numeric features + `OneHotEncoder` for categorical features via `ColumnTransformer`.
4. **Models** — Linear Regression (baseline) and Random Forest Regressor (80/20 train-test split).
5. **Evaluation** — MAE, RMSE, and R² on held-out test data.

### Results

| Model              | MAE (USD) | RMSE (USD) | R²     |
|--------------------|----------:|-----------:|-------:|
| Linear Regression  | 1,807.70  | 2,794.41   | 0.9011 |
| **Random Forest**  | **1,246.65** | **1,812.49** | **0.9584** |

**Best model:** Random Forest (R² ≈ 0.96)

**Key price drivers:** Engine size, curb weight, horsepower, and car width.

### How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python car_price_prediction.py
