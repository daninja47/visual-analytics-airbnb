DATA VISUALIZATION -- FINAL PROJECT

# Flagging Commercial Airbnb Hosts in Amsterdam
### An Interactive Visual-Analytics System for Short-Term-Rental Enforcement
*Classification Trees x Decision-Threshold Control x SHAP Interpretation*

Danielle Blinkin

---

## Problem Definition

### The domain challenge

Amsterdam, like many European cities, licenses short-term-rental (STR) operators
to control housing-market pressure from tourism. Enforcement capacity is far
smaller than the number of active listings: the current Inside Airbnb snapshot
counts 10,369 listings in the city, and inspectors cannot review each one. The
population regulators actually care about is not "every listing" but *commercial
operators* -- hosts running rental listings as a business rather than occasionally
renting a spare room -- since licensing regimes are generally designed to exempt
individual owner-occupiers while targeting portfolio hosts.

### The proxy-label problem

There is no ground-truth "is this host commercial and unlicensed" column in the
data. What Inside Airbnb does expose is `host_listings_count`: how many listings
a host operates citywide. `host_listings_count > 1` is a standard proxy used in
STR-policy research for a professional/likely-commercial host -- imperfect (some
multi-listing hosts are fully licensed and compliant; some single-listing hosts
are still unlicensed), but the best signal available without survey data or
municipal registry access. Cross-referencing the model's *predicted* probability
of this label against the listing's actual `license_status` (licensed / exempt /
missing) surfaces the genuinely actionable list: high-predicted-risk listings
that carry no license record at all.

### Project goal

Build an interactive visual-analytics system that lets a regulator explore the
data, train and tune an interpretable classifier for commercial-host risk, and
control the operational trade-off between catching commercial hosts and
over-flagging legitimate single-listing hosts -- live, not as a one-off offline
report.

### Target audience

City short-term-rental licensing and enforcement teams -- the people deciding
which listings get a compliance check this quarter, with a fixed inspection
budget and a much longer candidate list.

### Decision-Support Goals

1. **Speed and prioritized triage:** given far more listings than inspection
   capacity, rank listings by predicted commercial-host probability so limited
   staff-hours go to the highest-value candidates first, instead of a random or
   date-ordered queue.
2. **Explainability:** an inspector or policy officer needs to understand *why*
   a listing was flagged (which features drove it) before opening a case --
   a bare risk score with no reasoning is not defensible for a regulatory action.
3. **Live operational trade-off management:** the system must let the user move
   between high-recall (catch nearly every commercial host, at the cost of
   reviewing many legitimate single-listing hosts for nothing) and high-precision
   (only review near-certain cases, missing more true commercial hosts) operating
   points, without retraining or waiting on an analyst.

### How the interactive application supports the decision

1. **Live decision-threshold control:** the Decision Threshold Control tab lets
   the user drag a probability cutoff and watch a linked 2D projection of listings
   recolor in real time between "candidate for review" and "filtered out as
   low-risk," alongside a live-updating confusion matrix (FP/FN/TP/TN,
   Precision/Recall/F1). This turns an abstract precision/recall trade-off into
   something the user can *feel* by dragging a slider, directly serving goal 3.
2. **Correlation and separability exploration:** the Exploration of Correlation
   tab lets the user pick any two features for a scatter view and any single
   feature for a class-conditional density comparison, supporting open-ended
   research into which listing characteristics actually separate commercial from
   individual hosts (goal 1 and 2).
3. **Live hyperparameter tuning with a running log:** sidebar sliders for
   `max_depth`/`min_samples_leaf` retrain the tree instantly; every distinct
   combination tried is logged with its resulting KPIs, so the user can compare
   tuning rounds rather than only seeing the current one (goal 3).
4. **Explainability via tree structure + SHAP:** the Interpretation tab exposes
   the actual tree diagram, classical Gini feature importance, a SHAP summary
   beeswarm, and a user-selectable SHAP dependence plot -- so a flagged listing's
   "why" can always be traced to specific, human-readable feature thresholds
   (goal 2).
5. **Geographic drill-down:** the Risk Map & Drill-down tab turns the abstract
   model output into an actual filterable worklist (by neighbourhood, room type,
   license status) an inspector could act on this week (goal 1).

---

## Dataset Description

### Data source

[Inside Airbnb](https://insideairbnb.com/get-the-data/), Amsterdam release,
2026-06-15, CC0 license, no registration required.

### Data structure

10,369 listings x 90 raw columns (the raw CSV file has 16,769 physical lines
because several text fields, like descriptions, contain embedded newlines --
pandas' CSV parser handles this correctly, `wc -l` does not). After feature
engineering (see Data Processing), the model-ready feature matrix has 55 columns.

Each row is one Airbnb listing candidate for regulatory review, with fields
spanning: host attributes (`host_listings_count`, `host_is_superhost`,
`host_response_rate`), listing attributes (`price`, `room_type`, `property_type`,
`accommodates`, `bathrooms`, `bedrooms`, `amenities`), booking behavior
(`minimum_nights`, `availability_365`, `number_of_reviews`, `reviews_per_month`,
`review_scores_rating`), geography (`latitude`, `longitude`,
`neighbourhood_cleansed`), and regulatory status (`license`).

### Target variable

`is_commercial_host` = `host_listings_count > 1`, a binary label: 0 (single-listing
host, the majority, 78.5%) vs. 1 (multi-listing / likely-commercial host, 21.5%).

---

## Exploratory Data Analysis (EDA)

### Class balance

21.5% of listings belong to multi-listing hosts (`figures/target_balance.png`).
A moderate imbalance -- handled at training time via `class_weight="balanced"`
rather than resampling (see Data Processing), so every training row stays real.

### Missingness

`host_response_rate` is 100% missing in this release (dropped entirely).
`bathrooms` is 47.8% missing but recoverable from the `bathrooms_text` field.
`price` is 38.5% missing. `review_scores_rating`/`reviews_per_month` are ~9.9%
missing (new/unreviewed listings). `license` is only 2.2% missing, making it a
reliable feature.

### Price distribution

Heavily right-skewed (`figures/price_distribution.png`): a small number of
luxury listings run up to EUR 11,412/night, so every price visualization in the
app and this report clips at the 99th percentile to stay readable.

### Geographic clustering

Multi-listing hosts cluster densely in the city center
(`figures/geo_scatter.png`), consistent with commercial operators favoring
high-tourist-traffic neighbourhoods over residential outskirts.

### Neighbourhood structure (hierarchical clustering)

A hierarchical clustering of neighbourhoods on (mean price, mean availability,
mean review score, % commercial-host share) -- `figures/neighbourhood_dendrogram.png`
-- shows Centrum-Oost and Centrum-West grouping tightly together and clearly
apart from outer residential neighbourhoods, confirming that neighbourhood
carries real, non-redundant structure worth encoding as a categorical feature
rather than dropping as noise.

### Correlation matrix

`figures/correlation_matrix.png` shows the target is only weakly linearly
correlated with any single numeric feature. This is expected and informative:
the true signal lives in categorical/threshold interactions (e.g. "entire-home
listing AND not superhost AND exempt license status"), which is exactly what a
classification tree is built to capture -- direct supporting evidence for the
model-family choice, not just a taxonomy-driven default.

### EDA conclusions

**Data quality:** no fully unusable columns beyond the two dropped for
100%/constant missingness; every other gap is recoverable via targeted
imputation or a missingness flag, not row deletion.

**Class imbalance:** real but moderate (21.5%); resolved via class weighting so
Precision/Recall/F1 remain the metrics of record, not raw accuracy.

**Feature separability:** categorical/threshold effects dominate over linear
correlation, which is the direct empirical justification for choosing an
interpretable tree over a linear model.

**Geography and license status carry real signal** and are not redundant with
the numeric features already in the model -- both earned their place as
first-class features rather than being engineered away.

**Scale:** at least one raw numeric column (`maximum_nights`) turned out to
carry an extreme placeholder sentinel value (see Data Processing) -- a reminder
that EDA on *ranges*, not just distributions shapes, matters before any
distance-based computation (PCA, KNN) touches the data.

---

## Data Processing

### Cleaning

All engineering lives in `src/features.py`.

| Step | Why |
|---|---|
| Parse `price` (`"$150.00"` -> `150.0`) | Stored as a currency string; unusable numerically as-is. |
| Impute missing price via neighbourhood x room-type median, with a `price_missing` flag | 38.5% missing is too high to drop; imputing at the neighbourhood/room-type level preserves local price structure better than a global median, and the flag lets the tree learn if missingness itself is informative. |
| Parse `bathrooms` from `bathrooms_text` regex when `bathrooms` is null | Recovers ~48% of rows that would otherwise be dropped or globally imputed. |
| Count `amenities` from its list-string | Raw field is an unparsed JSON-like blob; amenity count is a simple, interpretable proxy for listing quality/investment. |
| `license_status` in {licensed, exempt, missing} | Collapses a high-cardinality ID-like field (license numbers) plus the literal string `"Exempt"` into an interpretable 3-level category -- a raw license number would be a near-unique identifier and useless/overfit-prone as a feature. |
| **Clip `maximum_nights` at 1125** | A small number of listings carry a `2,147,483,647` sentinel ("no limit," the int32 max) that would dwarf every other feature's scale even after standardization, collapsing any distance-based view (PCA, the Decision Threshold tab's 2D projection) into one dominant outlier and a meaningless cluster of everything else. Clipped at Airbnb's own real-world default cap of 1125 nights -- a domain-meaningful bound, not an arbitrary percentile. |
| **Drop `instant_bookable`** | Entirely unpopulated (100% missing) in this Inside Airbnb release; kept as a live column it would silently become a constant zero, wasting a feature slot on zero signal. |
| **Drop `calculated_host_listings_count*` and `host_total_listings_count`** | **Leakage guard.** These are Inside-Airbnb-derived restatements of the same `host_listings_count` the target is built from. Leaving them in would let the tree "predict" the label via near-tautology instead of learning from genuinely predictive listing characteristics -- a model that looked excellent offline but would be useless for scoring a *new* listing where a host's full portfolio isn't yet established. |
| One-hot encode `room_type`, `neighbourhood_cleansed`, bucketed `property_type` (top 8 + Other), `license_status` | Tree-based models don't need scaling, but categorical splits need explicit dummy columns in scikit-learn's implementation. |

### Transformations for the interactive views specifically

**Standardization (Z-score) before PCA:** the Decision Threshold Control tab's
linked 2D projection needs every feature on a comparable scale before
dimensionality reduction, or a single wide-range column (price, or -- before the
fix above -- `maximum_nights`) would dominate both principal components and
make the projection meaningless. `StandardScaler` is fit once on the training
set and reused everywhere.

**PCA to 2 components, computed once at process start:** the 2D projection used
for the threshold-control view never depends on the chosen hyperparameters or
threshold (those only change point *color*, not point *position*), so it is
computed a single time when the app loads rather than recomputed on every slider
tick -- a deliberate performance design, not an accident (see Visualization
design decisions below).

### Class imbalance handling

`class_weight="balanced"` at training time, not oversampling or SMOTE. This
keeps every training row a real listing (no synthetic minority samples), which
matters specifically because the model must stay fully interpretable down to
individual tree leaves -- a leaf that traces back to synthetic rows would be
harder to defend to a regulator asking "show me the actual listings behind this
rule."

Final feature matrix: 55 columns, 0 remaining missing values, 10,369 rows,
75%/25% stratified train/test split (`random_state=42` throughout, for
reproducibility).

---

## Visualizations

### Design layout

The dashboard is built on **Shiny for Python** (`shiny` + `shinywidgets`) with
**Plotly** for all interactive charts, matching the course's reference
visual-analytics taxonomy for "Classic Supervised -- Classification Trees,"
which prescribes a specific chart type for each stage of the ML pipeline. The
design below follows that taxonomy directly rather than choosing chart types
freehand, and is organized into six tabs under a persistent sidebar (the
hyperparameter controls, since they affect every downstream tab):

| Taxonomy stage | Prescribed chart | Where it appears |
|---|---|---|
| Data Prep / Exploration | Hierarchical Plot | Neighbourhood dendrogram (`figures/neighbourhood_dendrogram.png`) |
| Training | Tree Network + Confusion Matrix Evolution | Training & Evaluation tab: live tree render; `figures/confusion_matrix_evolution.png` shows the accuracy/overfitting trade-off across depth 1 -> unlimited |
| Evaluating | Confusion Matrix (heat map), ROC (line), Cumulative response (line), Profit curve (line) | Training & Evaluation tab, recomputed on every hyperparameter change |
| Interpretation | Predictor importance (bar / SHAP summary), predictor inter-dependence (SHAP dependence) | Interpretation tab |
| Hyperparameter tuning | Capture params + KPIs per round; combine table/line/heatmap | Training tab's session tuning log (table + AUC-per-round line); `src/model.py`'s offline sweep (`figures/hyperparameter_sweep.png`) |

### Part 1 -- Data Overview

Headline metrics (listing count, class balance, neighbourhood count), the
clipped price histogram, and the target-balance bar chart -- the orienting
view before any interactivity.

### Part 2 -- Exploration of Correlation

Two dropdowns (X/Y numeric feature) drive a live scatter colored by host type;
a third dropdown drives a class-conditional KDE density comparison for a single
feature. This is open-ended research support: the user can test their own
hypotheses about which features separate commercial from individual hosts,
rather than only seeing the features the model ended up using.

### Part 3 -- Training & Evaluation

The live tree diagram, confusion matrix, ROC curve, and cumulative response
curve, all recomputed the instant the sidebar's `max_depth`/`min_samples_leaf`
sliders move. Below them, a session-scoped table logs every distinct
hyperparameter combination tried, with its resulting accuracy / precision /
recall / F1 / AUC, plus a line chart of AUC across tuning rounds.

### Part 4 -- Decision Threshold Control

The centerpiece interactive view, directly serving Decision-Support Goal 3:

1. **Control graph:** a density plot of the model's predicted probability,
   split by true class (single- vs. multi-listing host), with a **draggable
   vertical threshold line**.
2. **Result graph (linked view):** a 2D PCA projection of the test set,
   recoloring in real time as the threshold moves -- red for "candidate for
   review" (probability >= threshold), gray for "filtered out as low-risk."
3. **KPI panel:** live value boxes for Precision, Recall, F1, and the raw
   FP/FN/TP/TN counts and percentages, plus the total number of listings
   flagged for review -- so the operational cost of a chosen threshold (how
   many inspections that implies) is always visible next to its statistical
   quality.

### Part 5 -- Interpretation

Classical Gini feature importance, a SHAP summary beeswarm, and a
user-selectable SHAP dependence plot -- so any flagged listing's risk score can
be traced back to specific, human-readable feature thresholds rather than taken
on faith.

### Part 6 -- Risk Map & Drill-down

A filterable (neighbourhood / room type / license status) map of all listings
colored by predicted risk, using MapLibre/OpenStreetMap tiles via
`px.scatter_map` -- and below it, an actual ranked table of the highest-risk
listings matching the current filters, the concrete worklist artifact an
inspector would act on.

### User flow and interactivity

The dashboard is designed for a two-stage flow. First, the user **learns** --
exploring the data through the Correlation dropdowns and comparing feature
distributions by class -- to build intuition before touching any model
control. Then, after reaching the "operational decision" section (Training &
Evaluation, then Decision Threshold Control), the user **decides**: hyperparameters
in the sidebar pick which model to trust, and the threshold slider picks the
operating point on that model's ROC curve. As a concrete example: at
`max_depth=6`, `min_samples_leaf=20` (the default), moving the decision
threshold from 0.50 to 0.71 shifts Precision from 56.9% to 64.4% and Recall
from 70.2% to 62.3%, with candidates-flagged-for-review dropping from 26.5% to
20.8% of all listings -- the exact trade-off a regulator negotiates when
deciding how aggressive an enforcement sweep to run.

### Design decisions justified

1. **Managing the trade-off via an interactive threshold, not a fixed 0.5
   cutoff:** the biological/operational reality is that "commercial host" isn't
   a fact the model can state with certainty at one universal cutoff -- it's a
   policy choice about how much false-positive review cost the regulator will
   tolerate to catch more true commercial hosts. The interactive threshold
   makes that choice explicit and immediate rather than buried in a fixed
   `.predict()` default.
2. **Research transparency via configurable hyperparameters:** exposing
   `max_depth`/`min_samples_leaf` as live sliders (rather than a single
   pre-tuned model) lets the user see the bias/variance trade-off directly --
   the hyperparameter-sweep heatmap shows AUC plateauing past depth ~4-6
   regardless of leaf size, while unconstrained depth measurably overfits.
3. **Explainability via tree structure + SHAP, with PCA reserved for
   visualization only:** the model itself is never PCA-transformed or
   otherwise obscured -- every prediction traces to actual, named feature
   thresholds. PCA is used exclusively to give the Decision Threshold tab's
   linked view a 2D home to live in; it plays no role in scoring.
4. **Engineering for a responsive UI:** the PCA projection is computed once at
   process start (it doesn't depend on hyperparameters or threshold, only
   point *color* does), and the tree itself is retrained via a cached reactive
   calculation keyed on the sidebar's exact hyperparameter values -- so
   dragging the threshold slider recolors ~2,600 points instantly without
   ever refitting a model, and moving a hyperparameter slider only refits
   once per distinct combination tried.

---

## AI Usage Documentation

### Tools used

This project used **Claude** (Anthropic's Claude Code) as a single continuous
AI pair-programmer across the full pipeline -- unlike a workflow split across
several specialized tools, one agent handled research, coding, debugging, and
iterative refinement in one ongoing session. Web search was used within that
session specifically to verify the Inside Airbnb dataset's current
availability and release date before committing to it, rather than relying on
possibly-stale training knowledge.

### AI capabilities used

- **Code Generation:** writing the feature-engineering pipeline, the model
  training/evaluation code, and the full Shiny dashboard from a functional
  specification built up interactively.
- **Debugging:** diagnosing and fixing concrete defects caught by actually
  running the code and inspecting its output -- e.g. a SHAP summary plot
  clipped at its right edge (fixed via explicit figure sizing), a price
  histogram unreadable due to outliers (fixed via p99 clipping), and a
  collapsed PCA projection traced to an int32-max sentinel value in
  `maximum_nights` (fixed via a domain-meaningful clip).
- **Idea Generation / Research:** proposing candidate public datasets with
  verified freshness and licensing before dataset selection, and translating
  the course's visual-analytics taxonomy image into a concrete chart-by-stage
  implementation plan.
- **UI Design:** iterating the dashboard's layout and interaction pattern
  (in particular, adapting the reference example's KNN-distance threshold
  pattern into an analogous predicted-probability threshold control suited to
  a supervised classifier rather than an unsupervised anomaly detector).

### Validation and correction of AI output

Two channels, matching how the reference example validated its own AI usage:

**Technical validation:** every script was actually executed, not just
read -- `uv run src/eda.py`/`src/model.py` were run and their printed stats
checked; every generated chart was opened and visually inspected (not assumed
correct from the code alone), which is how the SHAP-clipping and
price-histogram-outlier bugs were caught; the Shiny app was driven headlessly
with Playwright across every tab, including simulated slider drags, checking
for both browser console errors and correct numeric behavior (precision rising
and recall falling as the threshold increased, in the expected direction).

**Domain/theoretical validation:** the target variable's real-world meaning
(multi-listing host as an STR-enforcement proxy, not an arbitrary numeric
split) and the dataset/city choice were grounded in how Inside Airbnb data is
actually used in STR-policy analysis, not invented for numerical convenience.

---

## Reflection

### Strengths and limitations of the system

**Strengths.** The system is fully interpretable end to end: every prediction
traces through an actual decision path in the tree, and the live threshold
control turns an abstract statistical trade-off (precision vs. recall) into
something a non-technical user can feel by dragging a slider and watching the
KPI panel and map respond together. Test AUC is 0.837 at the default operating
point, and the hyperparameter sweep confirms this is near the achievable
plateau for this feature set, not an artifact of one lucky configuration.

**Limitations.** The target is a *proxy*, not ground truth -- some multi-listing
hosts are fully licensed, and some single-listing hosts are still unlicensed,
so the model's "commercial" label is a correlate of enforcement risk, not a
legal determination. The data is single-city and a single snapshot in time;
generalization to another city or a later Amsterdam release is unverified. The
model space explored is deliberately narrow -- one model family (classification
trees) with two tunable hyperparameters -- a conscious scope choice to match
the assignment's taxonomy row, not an oversight, but a real limitation if this
were pushed toward production use.

### AI's contribution vs. human decision-making

AI was a genuine force multiplier for implementation: dataset research and
verification, cleaning/feature code, the full dashboard build, and a fast
debug loop once each defect was actually observed (not just theorized). None of
that work required guessing at the assignment's intent, because the human
decisions were made first and stayed fixed throughout: the course's taxonomy
image was the actual visual-design specification (not a suggestion the AI
generated), the model family (Classification Trees) and target definition
(multi-listing host as an enforcement proxy) were chosen deliberately by the
student, the city/dataset was selected and verified before any code was
written, and every intermediate artifact -- each chart, each tab -- was
reviewed and accepted (or sent back for a fix) before the next stage began.
The AI never had latitude to redefine the problem; it had latitude to solve
the problem exactly as scoped, faster.

### Lessons learned and future directions

The most concrete lesson: EDA on a new dataset must include checking *ranges*
and known placeholder-sentinel conventions (like Airbnb's int32-max
"no limit"), not only distribution shapes -- a value that looks unremarkable
in a table can silently dominate any distance-based computation once PCA or
KNN touches it. Looking forward, the dashboard's model space is the clearest
next expansion: adding a second model family (e.g. logistic regression or a
small ensemble) alongside the classification tree, with a comparable
live-tunable hyperparameter (analogous to the tree's `max_depth`, or an
ensemble's `contamination`/regularization parameter), would let a researcher
compare not just hyperparameter settings within one model but *model choices*
against each other on the same live threshold-control view. A second, more
domain-specific extension: pulling Inside Airbnb's `calendar.csv` to add a
genuine time-over-time seasonal-occupancy view, which the current
cross-sectional snapshot cannot support; and replacing the profit-curve's
illustrative cost assumptions with a real regulator's actual inspection-cost
figures if this were extended beyond a course project.

---

## Appendix Section

This project was built through one continuous conversation with Claude
(Anthropic's Claude Code), rather than separate handoffs between specialized
tools. The excerpts below are the actual turning-point prompts from that
conversation, in order.

**Prompt A (initial framing):**
> "let's attend my visualization project, i uploaded the instructions, please
> read them through and do a research for the dataset for us to work on and
> suggest a plan"

*Response, summarized:* read the assignment rubric from the uploaded images,
asked clarifying questions (course context, domain preference, tech stack),
then ran a research pass that used live web search to find currently-available
public datasets, verifying real URLs and release freshness rather than
guessing from training knowledge, and proposed Inside Airbnb (one city) as the
strongest candidate with a concrete decision-support framing.

**Prompt B (reframing toward an ML pipeline):**
> "the subject should relate to the 7 steps of machine learning"

*Response, summarized:* recognized this shifted the assignment from a
descriptive dashboard toward an ML-pipeline-centric app, and asked which
"7 steps" framework applied and how much live interactivity was wanted, rather
than assuming a generic framework.

**Prompt C (the actual design specification):**
> "can you read this slide of taxonomy?" [course taxonomy image] ... "Let's go
> with Classification Trees on the Airbnb dataset"

*Response, summarized:* transcribed the taxonomy table exactly (model family x
pipeline stage -> prescribed visualization type) and proposed using it as the
literal chart-selection specification for the app -- this single exchange, not
any AI-generated suggestion, is what actually fixed the project's entire
visualization plan (Tree Network, Confusion Matrix Evolution, ROC/cumulative-
response/profit curves, SHAP, hyperparameter-sweep heatmap all trace directly
back to this table).

**Prompt D (build execution and course-correction):**
> "sounds good go ahead let's pick amsterdam if there's good data, if not go
> after nyc" ... [later, after reviewing a reference example report] "a few
> notes after investigating on the task definition: the app should be done by
> shiny r or shiny, and here i am attaching an example of a report... it is
> going to be our working example as to what counts as a good project."

*Response, summarized:* verified Amsterdam's Inside Airbnb release was current
and adequately sized before committing (rather than assuming), then built the
full pipeline incrementally, verifying each stage before moving to the next.
After the reference example was shared, replatformed the app from Streamlit to
Shiny for Python, added the Decision Threshold Control and Exploration of
Correlation views modeled on the example's structure, found and fixed a real
data bug (the `maximum_nights` sentinel value) that the example's more
thorough EDA-before-visualization discipline surfaced, and rewrote this report
to match the example's section structure.

---

## Deliverables

- **Report**: this document, in English and Hebrew (`REPORT.md` / `REPORT_HE.md`).
- **Source code**: `src/download_data.py`, `src/features.py`, `src/eda.py`,
  `src/model.py`, `src/viz_style.py`, `app.py`.
- **AI prompt appendix**: the Appendix Section above.
- **Working demo**: `uv run shiny run app.py` (see `README.md`).
