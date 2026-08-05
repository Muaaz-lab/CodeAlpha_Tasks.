# CodeAlpha_SalesPrediction

**Data Science Internship — Task 4: Sales Prediction using Python**

## Overview
Predicts product sales from advertising budgets across TV, Radio, and
Newspaper channels, and identifies which channel drives the most impact —
delivering actionable insight for marketing budget allocation.

## Dataset
`data/Advertising.csv` — 200 markets, with ad spend (in $ thousands) on TV,
Radio, and Newspaper, and resulting Sales (in thousands of units).

## Approach
1. **Cleaning** — dropped the redundant index column, lowercased headers.
2. **EDA** — correlation heatmap, per-channel spend-vs-sales scatterplots with
   trend lines, and the sales distribution (see `outputs/`).
3. **Modeling** — compared three regressors on an 80/20 split:
   - Linear Regression (baseline)
   - Polynomial Regression (degree 2, captures diminishing returns / interaction effects)
   - Random Forest Regressor
4. **Evaluation** — MAE, RMSE, R² on the held-out test set.
5. **Business insight** — linear-regression coefficients quantify the sales
   lift per $1,000 of spend on each channel.

## Results

| Model                          | MAE   | RMSE  | R²     |
|--------------------------------|------:|------:|-------:|
| Linear Regression                | 1.461 | 1.782 | 0.8994 |
| Polynomial Regression (deg=2)    | 0.526 | 0.643 | **0.9869** |
| Random Forest                    | 0.613 | 0.740 | 0.9826 |

**Polynomial Regression (degree 2) was the best-performing model (R² = 0.987)**,
indicating sales respond non-linearly to ad spend (diminishing returns / channel
interaction effects).

### Channel impact (from linear model coefficients, per $1,000 spend)
- **Radio: +0.189** thousand units of sales — highest marginal impact
- **TV: +0.045** thousand units
- **Newspaper: +0.003** thousand units — negligible impact

**Recommendation:** prioritize Radio and TV spend; Newspaper advertising shows
almost no measurable effect on sales in this dataset.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python sales_prediction.py
```
All charts and the model comparison table are written to `outputs/`.

## Files
- `sales_prediction.py` — full pipeline (EDA → modeling → evaluation → insights)
- `data/Advertising.csv` — dataset
- `outputs/` — generated charts and `model_comparison.csv`
