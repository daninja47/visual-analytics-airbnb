# Visual Analytics for ML: Flagging Commercial Airbnb Hosts in Amsterdam

## Problem

Amsterdam's short-term rental regulators have limited capacity to inspect listings for
unlicensed commercial operators. This app predicts, from public listing features, the
probability that a listing belongs to a **multi-listing ("commercial") host**
(`host_listings_count > 1`) — a widely used proxy for likely-professional/unlicensed
operators — so inspectors can prioritize which listings to review instead of sampling
at random.

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/), Amsterdam release, 2026-06-15.
10,369 listings, 90 columns, CC0. Run `uv run src/download_data.py` to fetch it (not
committed to the repo).

## Model

Classification tree (`sklearn.tree.DecisionTreeClassifier`), chosen to follow the
course's visual-analytics taxonomy for "Classic Supervised — Classification Trees":
hierarchical/tree-network plots for training, confusion matrix / ROC / cumulative
response / profit curves for evaluation, SHAP + dependence plots for interpretation,
and a live hyperparameter-tuning log for the final stage.

## Structure

- `src/download_data.py` — fetch raw data
- `src/features.py` — cleaning + feature engineering
- `src/model.py` — training, evaluation, SHAP
- `notebooks/` — EDA
- `app.py` — Streamlit app (entry point)

## Running

```
uv sync
uv run src/download_data.py
uv run streamlit run app.py
```
