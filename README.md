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

## App

Built with **Shiny for Python** (`shiny` + `shinywidgets`) + Plotly. Six tabs:
Data Overview, Exploration of Correlation, Training & Evaluation (live
hyperparameter retrain), Decision Threshold Control (live draggable probability
threshold + linked PCA view + FP/FN/TP/TN KPI panel), Interpretation (SHAP), and
Risk Map & Drill-down.

## Structure

- `src/download_data.py` — fetch raw data
- `src/features.py` — cleaning + feature engineering
- `src/eda.py` — exploratory analysis, saves static figures to `reports/figures/`
- `src/model.py` — training, evaluation, SHAP, hyperparameter sweep
- `src/viz_style.py` — shared chart palette/style
- `app.py` — Shiny app (entry point)
- `reports/REPORT.md` / `reports/REPORT_HE.md` — full report, English + Hebrew

## Running

```
uv sync
uv run src/download_data.py
uv run shiny run app.py
```
