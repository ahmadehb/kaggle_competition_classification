# Kaggle Classification Project — 2020 U.S. County Winner

**Goal:** Predict the county-level winner of the 2020 U.S. presidential election (Biden/Trump) using demographic and education features.

> **Tech stack:** R, tidymodels, ranger (Random Forest), v-fold CV, feature engineering with `recipes`

---

## Repository contents
- `classification.R` — final training + inference pipeline (preprocessing → CV tuning → finalize → predictions).
- `classification_EDA.Rmd` — exploratory analysis and model experiments (distributions, skew, correlations, recipes, CV results).
- `train_class.csv`, `test_class.csv` — competition data.

---

## Approach
- **Preprocessing (recipes):**
  - Ordinal encoding for `x2013_code` (rural ↔ urban).
  - Proportion features from population counts (e.g., `x0002e:x0089e`, `c01_*` buckets).
  - Missingness indicators + median imputation for `gdp_*` and `income_per_cap_*`.
  - Growth features: `log1p(gdp_2020) - log1p(gdp_2016)`, same for income.
  - Log transforms for skewed variables (votes, GDP, income).
  - Remove near/zero variance predictors and ID columns.
- **Model:** Random Forest (`ranger`) tuned for `mtry` and `min_n` with stratified v-fold CV.
- **Evaluation metric:** Accuracy (per competition).

---

## How to run
### RStudio
1. Add all files into one folder
2. Open `classification.R` and set working directory
3. Run the file
