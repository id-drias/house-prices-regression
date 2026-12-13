# House Prices – Advanced Regression

Predicting the sale price of houses in Ames, Iowa from 79 features ([Kaggle: House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)).

**Kaggle score: 0.12282** (RMSE on log prices, lower is better), with a blend of 5 models.

## Results

| Model | Cross-validation RMSE (5-fold) |
|---|---|
| Lasso | 0.1123 |
| ElasticNet | 0.1124 |
| SVR | 0.1125 |
| Ridge | 0.1140 |
| Gradient Boosting | 0.1146 |
| **Blend (average of all 5)** | **0.1093** |

The blend scores **0.12282** on the Kaggle leaderboard.

## Approach

1. **Target:** sale prices are right-skewed, and Kaggle scores the error on log prices, so the models predict `log(1 + SalePrice)`.
2. **Outliers:** 2 houses with over 4,000 sq ft of living area that sold for under $300k are removed from training (1,458 houses left).
3. **Missing values:** most gaps mean "the house doesn't have this" (no pool, no garage, no basement), so they are filled with "None" or 0. Street frontage is filled with the neighborhood median.
4. **Feature engineering:**
   - quality ratings (Poor → Excellent) converted to ordered numbers
   - new features: total square footage, total bathrooms, house age, years since remodel, porch area, quality × living area, and has-pool / garage / basement / fireplace / second-floor flags
   - building-type code, month and year sold treated as categories
   - 20 skewed features log-transformed, categories one-hot encoded (280 features in total)
5. **Models:** three regularised linear models (Lasso, ElasticNet, Ridge), support vector regression and gradient boosting, each scored with 5-fold cross-validation on the same metric as Kaggle.
6. **Blend:** the average of the five models' predictions.

## What I learned

- **Quality matters more than size.** Overall quality has the strongest correlation with price (0.79), ahead of living area (0.71) and garage size (0.64).
- **Simple models are very strong here.** Once prices and skewed features are log-transformed, Lasso (0.1123) slightly beats gradient boosting (0.1146).
- **Blending works because models make different mistakes.** No single model gets below 0.1123 in cross-validation, but their average reaches 0.1093.
- **Cross-validation drives the decisions.** The Kaggle score is higher than the CV score, partly because CV is measured on training data without the outliers. Every choice was still made from CV, not by trial and error on the leaderboard.

## Next steps

- Tune each model's settings with cross-validation
- Add LightGBM / XGBoost, and try stacking (a model that learns how much to trust each of the others)

## Repository

- `house-prices-regression.ipynb`: the full notebook with outputs and plots, committed automatically from Kaggle each time a version is saved.

## Tools

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Kaggle Notebooks
