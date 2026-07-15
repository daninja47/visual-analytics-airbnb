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
10,369 listings, CC0. Run `uv run src/download_data.py` to fetch it (not committed to
the repo) — this writes both the full `data/raw/listings.csv` (used by `src/eda.py` for
geo/id-based figures) and a column-trimmed `data/raw/listings_app.csv` (used by `app.py`,
to keep load time and the shinylive bundle size down).

## Model

Classification tree (`sklearn.tree.DecisionTreeClassifier`), chosen to follow the
course's visual-analytics taxonomy for "Classic Supervised — Classification Trees":
hierarchical plot for exploration, tree network for training, confusion matrix for
evaluation, and classical feature importance for interpretation.

## App

Built with **Shiny for Python** (`shiny` + `shinywidgets`) + Plotly, deliberately kept to
**three** focused interactive views:

1. **Explore the Data** — dropdown-driven scatter + KDE density comparison.
2. **Train the Tree** — live hyperparameter retrain, tree diagram, confusion matrix,
   classical feature importance, session tuning log.
3. **Set the Inspection Threshold** — draggable probability cutoff, linked PCA view,
   live Precision/Recall/F1/FP/FN/TP/TN KPI panel.

## Structure

- `src/download_data.py` — fetch raw data (full + app-trimmed CSV)
- `src/features.py` — cleaning + feature engineering
- `src/eda.py` — exploratory analysis, saves static figures to `reports/figures/`
- `src/tree_model.py` — pure-sklearn `fit_tree`/`split`, used by `app.py` (kept free of
  matplotlib/shap so it stays shinylive/WASM-compatible)
- `src/model.py` — offline training script: full evaluation curves, SHAP, hyperparameter
  sweep (not exposed live in the app, but backs the report's figures)
- `src/viz_style.py` — shared chart palette/style
- `app.py` — Shiny app (entry point)
- `reports/report.tex` / `reports/report.pdf` — full report (English)

## Running locally

```
uv sync
uv run src/download_data.py
uv run shiny run app.py
```

## Sharing with others

Two ways to hand someone a runnable copy, in order of convenience:

### Option A — zero-install, static export (shinylive)

The whole app (data, model training, all three views) runs **entirely in the
recipient's browser** via Pyodide/WebAssembly — no Python install needed on their end.

To regenerate the export after changing `app.py`:

```
uv run src/download_data.py   # make sure data/raw/listings_app.csv exists
mkdir -p /tmp/shinylive_src/src /tmp/shinylive_src/data/raw
cp app.py /tmp/shinylive_src/
cp src/features.py src/tree_model.py src/viz_style.py /tmp/shinylive_src/src/
cp data/raw/listings_app.csv /tmp/shinylive_src/data/raw/
uvx shinylive export /tmp/shinylive_src /tmp/shinylive_export
```

**Important:** export from that minimal staging copy, not the project root — the
project root also contains `src/model.py` (which imports `shap`, with no WASM build)
and the full 25MB `listings.csv`; exporting from the root would bundle both
unnecessarily and bloat or break the export.

Zip `/tmp/shinylive_export` and send the zip. The recipient unzips it and runs:

```
cd shinylive_export_folder
python3 -m http.server 8000
```

then opens `http://localhost:8000` in a browser. First load takes ~10-20 seconds
(downloading and initializing the in-browser Python runtime); it's cached after that.

### Option B — clone and run (full app, requires Python/uv)

Push this repo to GitHub, share the URL, and the recipient runs:

```
git clone <repo-url>
cd visual-analytics-airbnb
uv sync
uv run src/download_data.py
uv run shiny run app.py
```

Requires them to have (or install) [uv](https://docs.astral.sh/uv/).
