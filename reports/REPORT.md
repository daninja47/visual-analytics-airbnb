# Flagging Likely Commercial Airbnb Hosts in Amsterdam
### A visual-analytics application for the "7 steps of ML" classification-tree taxonomy

---

## 1. Problem Definition

**The analytics problem.** Amsterdam's short-term-rental (STR) regulators are legally
required to license STR operators, but enforcement capacity is far smaller than the
number of active listings (10,369 in the current Inside Airbnb snapshot). Inspectors
cannot review every listing, so they need a way to prioritize.

**Target users.** City STR licensing/enforcement teams: the people who decide which
listings get a compliance check this quarter.

**Decision-support goal.** Rank listings by the probability that they belong to a
*multi-listing ("commercial") host* — `host_listings_count > 1` — a standard proxy
used in STR-policy research for professional/likely-unlicensed operators, since
individual owner-occupiers renting a spare room are the population STR licensing
regimes are generally designed to exempt, while portfolio hosts are the primary
enforcement target. Cross-referencing this risk score against `license_status`
(licensed / exempt / missing) surfaces the actionable list: high-predicted-risk
listings that carry no license record.

**How the app helps.** Rather than a static report, the app lets a regulator (or,
for this assignment, the grader) walk the actual ML pipeline live: adjust the
classification tree's hyperparameters and immediately see the tree, its confusion
matrix, ROC/cumulative-response/profit curves, and SHAP interpretation update; then
switch to a filterable, risk-colored map to drill into specific listings.

---

## 2. Data Understanding

**Source.** [Inside Airbnb](https://insideairbnb.com/get-the-data/), Amsterdam
release, 2026-06-15, CC0. 10,369 listings x 90 columns after parsing (raw file has
16,769 physical lines because several text fields contain embedded newlines).

**Target balance.** 21.5% of listings belong to multi-listing hosts (`figures/target_balance.png`).
Moderate imbalance — handled via `class_weight="balanced"` rather than resampling
(see Data Processing).

**Missingness** (key columns): `host_response_rate` 100% missing (dropped outright),
`bathrooms` 47.8% missing (recoverable from `bathrooms_text`), `price` 38.5% missing,
`review_scores_rating`/`reviews_per_month` ~9.9% missing (new/unreviewed listings),
`license` only 2.2% missing.

**Distributions and patterns**
- Price is heavily right-skewed (`figures/price_distribution.png`); a small number
  of luxury listings (up to €11,412/night) dominate the raw scale, so all
  price visualizations clip at the 99th percentile.
- Geographically, multi-listing hosts cluster densely in the city center
  (`figures/geo_scatter.png`) — consistent with commercial operators favoring
  high-tourist-traffic areas.
- A hierarchical clustering of neighbourhoods on (mean price, mean availability,
  mean review score, % commercial-host share) — the taxonomy's prescribed
  "Hierarchical Plot" for the Data Prep/Exploration stage — shows Centrum-Oost and
  Centrum-West grouping together and clearly separate from outer residential
  neighbourhoods (`figures/neighbourhood_dendrogram.png`), confirming that
  neighbourhood carries real, non-redundant structure worth encoding as a feature.
- The correlation matrix (`figures/correlation_matrix.png`) shows the target is
  only weakly linearly correlated with any single numeric feature — expected, since
  the true signal is in categorical/threshold interactions, which is exactly what a
  classification tree is suited to capture (and part of the justification for the
  model choice).

---

## 3. Data Processing

All engineering lives in `src/features.py`. Each transformation is justified below:

| Step | Why |
|---|---|
| Parse `price` (`"$150.00"` -> `150.0`) | Stored as a currency string; unusable numerically as-is. |
| Impute missing price via neighbourhood x room-type median, with a `price_missing` flag | 38.5% missing is too high to drop; imputing at the neighbourhood/room-type level preserves local price structure better than a global median, and the flag lets the tree learn if missingness itself is informative. |
| Parse `bathrooms` from `bathrooms_text` regex when `bathrooms` is null | Recovers ~48% of rows that would otherwise be dropped or globally imputed. |
| Count `amenities` from its list-string | Raw field is an unparsed JSON-like blob; amenity count is a simple, interpretable proxy for listing quality/investment. |
| `license_status` in {licensed, exempt, missing} | Collapses a high-cardinality ID-like field (license numbers) plus the literal string `"Exempt"` into an interpretable 3-level category — a raw license number would be a near-unique identifier and useless/overfit-prone as a feature. |
| **Drop `calculated_host_listings_count*` and `host_total_listings_count`** | **Leakage guard.** These are Inside-Airbnb-derived restatements of the same `host_listings_count` the target is built from. Leaving them in would let the tree "predict" the label via near-tautology (e.g. `calculated_host_listings_count > 1`) instead of learning from genuinely predictive listing characteristics — a model that looked excellent offline but would be useless for scoring a *new* listing where a host's full portfolio isn't yet established. |
| One-hot encode `room_type`, `neighbourhood_cleansed`, bucketed `property_type` (top 8 + Other), `license_status` | Tree-based models don't need scaling, but categorical splits need explicit dummy columns in scikit-learn's implementation. |
| `class_weight="balanced"` at training time, not oversampling | Keeps every training row real (no synthetic minority samples), which matters for a fully interpretable single-tree model where every leaf should trace back to actual listings. |

Final feature matrix: 56 columns, 0 remaining missing values, 10,369 rows,
75%/25% stratified train/test split (`random_state=42` throughout, for
reproducibility).

---

## 4. Visualization & Interaction Design

The course's visual-analytics taxonomy ("Classic Supervised - Classification
Trees" row) prescribes a specific chart for each ML-pipeline stage; the design
below follows it directly rather than choosing chart types freehand.

| Taxonomy stage | Prescribed chart | Where it appears |
|---|---|---|
| Data Prep / Exploration | Hierarchical Plot | Neighbourhood dendrogram (`figures/neighbourhood_dendrogram.png`) |
| Training | Tree Network + Confusion Matrix Evolution | `app.py` Training tab: live `plot_tree` render; `figures/confusion_matrix_evolution.png` shows accuracy/overfitting tradeoff across depth 1->None |
| Evaluating | Confusion Matrix (heat map), ROC (line), Cumulative response (line), Profit curve (line) | All four live in the Training & Evaluation tab, recomputed on every hyperparameter change |
| Interpretation | Predictor importance (bar/SHAP summary), predictor inter-dependence (SHAP dependence) | Interpretation tab: Gini importance bar chart, SHAP summary beeswarm, and a user-selectable SHAP dependence plot |
| Hyperparameter tuning | Capture params + KPIs per round; combine table/line/heatmap | Training tab's session-accumulated tuning log (table + AUC-per-round line chart); `src/model.py`'s offline sweep produces the full depth x leaf-size AUC heatmap (`figures/hyperparameter_sweep.png`) |

**Interaction design / user flow.** A regulator opens the app and immediately sees
the problem statement and headline metrics (Data Overview). They move to Training &
Evaluation and drag the `max_depth`/`min_samples_leaf` sliders — every chart on that
tab, plus the sidebar's live AUC/recall metrics, recomputes in place, and each
distinct combination they try is appended to a running log (directly satisfying the
taxonomy's "capture the hyperparameters and KPIs for each tuning round"). Once
satisfied with a tradeoff, they check Interpretation to sanity-check *why* the model
flags what it flags, then move to the Risk Map to filter by neighbourhood/room
type/license status and pull an actual ranked worklist of unlicensed, high-risk
listings — the concrete artifact an inspector would act on.

**Design choices justified**
- All charts share one palette (categorical hues in fixed slot order for identity;
  a single-hue blue sequential ramp for magnitude/risk; blue-vs-red for the binary
  target) so color always means the same thing across every tab (`src/viz_style.py`).
- The map uses `px.scatter_map` (MapLibre/OpenStreetMap tiles) rather than a static
  scatter plot specifically because geographic drill-down (zoom into a
  neighbourhood, hover a listing) is core to the regulator's actual workflow — a
  static image can't support that.
- Hyperparameters live in the sidebar (global, always visible) rather than per-tab,
  since they affect every downstream chart — a single control surface avoids
  inconsistent state between tabs.

---

## 5. Evaluation & Reflection

**Model performance.** Test AUC 0.835 at the chosen operating point (`max_depth=6`,
`min_samples_leaf=20`); the offline sweep (`reports/hyperparameter_sweep.csv`)
confirms this is near the plateau — AUC gains flatten past depth ~4-6 regardless of
leaf size, while unconstrained depth (`None`) overfits (test false-positive rate
rises from 0.14 to 0.22 with negligible recall gain — visible directly in
`figures/confusion_matrix_evolution.png`).

**What the model actually learned.** Per SHAP (`figures/shap_summary.png`), the
strongest signals are `room_type` (private/shared-room and hotel-style listings
skew toward the commercial-host prediction more than entire-home listings do),
`host_is_superhost`, and `license_status_exempt` — the last being a genuinely
actionable finding: exempt-status listings are disproportionately predicted
commercial, which is exactly the population a regulator would want flagged for
re-review of exemption eligibility.

**Strengths.** Fully interpretable — every prediction can be traced through an
actual decision path in the tree, which matters for a use case (regulatory
enforcement) where a black-box score is a poor basis for action. The profit-curve
analysis (`figures/profit_curve.png`) gives a directly actionable operating point:
inspecting the top ~42% of risk-ranked listings maximizes net enforcement value
under the assumed cost/benefit numbers.

**Limitations.**
- The target is a *proxy*, not ground truth — `host_listings_count > 1` correlates
  with commercial operation but isn't a legal determination of it; some multi-listing
  hosts are fully licensed and compliant.
- Single-city, single-snapshot data; the model has not been validated against a
  different city or a later Amsterdam release, so its generalization is unverified.
- The profit-curve dollar values (`value_per_catch=500`, `cost_per_inspection=50`)
  are illustrative assumptions, not sourced from actual enforcement economics —
  a real deployment would need the regulator's own cost figures.
- Self-reported fields (superhost status, response rates) may not be fully reliable.

**What AI helped with vs. human decisions.** AI (this conversation) handled dataset
research and verification, the mechanical cleaning/feature code, chart-type
scaffolding once the taxonomy row was given, and iterative bug-fixing (e.g. a
clipped SHAP plot, a raw-scale price histogram) caught by actually rendering and
inspecting each figure rather than assuming the code was correct. Human judgment
(Danielle) set: the course's taxonomy as the actual visual-design spec, the model
family (Classification Trees), the target definition and its policy framing, the
city choice, and the review/acceptance of each intermediate artifact before moving
to the next pipeline stage.

**Lessons learned / future improvements.** A natural extension: pull the
`calendar.csv` time series to add a genuine time-over-time view (seasonal
occupancy/pricing), which the current cross-sectional snapshot doesn't support.
The profit-curve cost assumptions should be replaced with real inspection-cost data
if this were used beyond a course project. A second model family (e.g. an ensemble)
could be added as a comparison baseline against the single tree's interpretability
tradeoff.

---

## 6. Deliverables

- **Report**: this document.
- **Source code**: `src/download_data.py`, `src/features.py`, `src/eda.py`,
  `src/model.py`, `src/viz_style.py`, `app.py`.
- **AI prompt appendix**: `reports/PROMPT_APPENDIX.md`.
- **Working demo**: `uv run streamlit run app.py` (see `README.md`).
