"""Shiny for Python app: flagging likely commercial Airbnb hosts in Amsterdam.

Three interactive views: explore which features separate commercial from
individual hosts, train a classification tree live and watch it learn, then
drag a decision threshold to manage the precision/recall trade-off.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.tree import plot_tree

from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_widget

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from features import build_feature_frame, load_raw_with_target  # noqa: E402
from model import fit_tree, split  # noqa: E402
from viz_style import CATEGORICAL, INK, SEQUENTIAL_BLUE, apply_matplotlib_style  # noqa: E402

RAW = Path(__file__).resolve().parent / "data" / "raw" / "listings.csv"
apply_matplotlib_style()

PLOTLY_SEQUENTIAL = [[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)]

NUMERIC_FEATURES = [
    "price_clean", "accommodates", "bathrooms_clean", "bedrooms", "beds",
    "amenity_count", "minimum_nights", "maximum_nights", "availability_30",
    "availability_365", "number_of_reviews", "reviews_per_month", "review_scores_rating",
]

# Only the columns app.py/features.py actually touch -- keeps load time and the
# shinylive-exported bundle size down (the raw file carries many unused text/
# URL columns, e.g. descriptions and photos, that aren't part of this app).
NEEDED_RAW_COLUMNS = [
    "accommodates", "amenities", "availability_30", "availability_365",
    "bathrooms", "bathrooms_text", "bedrooms", "beds", "host_is_superhost",
    "host_listings_count", "license", "maximum_nights", "minimum_nights",
    "neighbourhood_cleansed", "number_of_reviews", "price", "property_type",
    "review_scores_rating", "reviews_per_month", "room_type",
]

# ---------------- Static, computed once at process start ----------------
_df = load_raw_with_target(RAW, usecols=NEEDED_RAW_COLUMNS)
X, DF_FULL, _num_feats, _cat_feats = build_feature_frame(_df)
Y = DF_FULL["is_commercial_host"]
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = split(X, Y)

_scaler = StandardScaler().fit(X_TRAIN)
_pca = PCA(n_components=2, random_state=42).fit(_scaler.transform(X_TRAIN))
TEST_PCA = _pca.transform(_scaler.transform(X_TEST))  # computed ONCE -- never depends on hyperparameters/threshold

# ---------------- UI ----------------
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h4("Tree settings"),
        ui.p("Live retrain -- the tree, its accuracy, and the threshold view all update immediately.",
             class_="text-muted small"),
        ui.input_slider("max_depth", "max_depth (0 = unlimited)", 0, 15, 6),
        ui.input_slider("min_samples_leaf", "min_samples_leaf", 5, 100, 20, step=5),
        ui.hr(),
        ui.output_ui("sidebar_metrics"),
        width=300,
    ),
    ui.h2("Which Amsterdam Airbnb hosts are likely running a business?"),
    ui.markdown(
        "City STR regulators can't inspect every listing. This tool ranks listings by "
        "the odds they belong to a **multi-listing host** (`host_listings_count > 1`) -- "
        "a standard proxy for a commercial operator -- so inspection time goes to the "
        "highest-value candidates first."
    ),
    ui.navset_tab(
        ui.nav_panel(
            "1. Explore the Data",
            ui.h4("What separates commercial hosts from individual hosts?"),
            ui.layout_columns(
                ui.value_box("Listings", f"{len(DF_FULL):,}"),
                ui.value_box("Multi-listing hosts", f"{Y.mean():.1%}"),
                ui.value_box("Neighbourhoods", DF_FULL["neighbourhood_cleansed"].nunique()),
            ),
            ui.markdown("**Pick two features to compare.** Points are colored by host type."),
            ui.layout_columns(
                ui.input_selectize("x_feature", "X-axis feature", NUMERIC_FEATURES, selected="reviews_per_month"),
                ui.input_selectize("y_feature", "Y-axis feature", NUMERIC_FEATURES, selected="maximum_nights"),
            ),
            output_widget("correlation_scatter"),
            ui.hr(),
            ui.markdown("**Pick one feature** to compare its distribution across host types."),
            ui.input_selectize("kde_feature", "Feature", NUMERIC_FEATURES, selected="availability_365"),
            output_widget("kde_plot"),
        ),
        ui.nav_panel(
            "2. Train the Tree",
            ui.h4("Tune the tree in the sidebar and watch it learn"),
            ui.markdown(
                "`max_depth` and `min_samples_leaf` control how complex the tree is allowed to "
                "get. Too shallow underfits; too deep memorizes the training data instead of "
                "generalizing -- watch the confusion matrix below to see the difference."
            ),
            ui.output_plot("tree_network", height="450px"),
            ui.layout_columns(
                output_widget("confusion_matrix_plot"),
                output_widget("feature_importance_plot"),
            ),
            ui.h4("Every combination you try is logged here"),
            ui.output_data_frame("tuning_log_table"),
        ),
        ui.nav_panel(
            "3. Set the Inspection Threshold",
            ui.h4("How aggressive should enforcement be?"),
            ui.markdown(
                "The tree scores every listing with a probability. The **threshold** below is "
                "the operational decision: listings at or above it become inspection candidates. "
                "Drag it to trade off catching more commercial hosts against reviewing more "
                "single-listing hosts for nothing."
            ),
            ui.input_slider("threshold", "Decision threshold", 0.0, 1.0, 0.5, step=0.01),
            ui.layout_columns(
                output_widget("threshold_density_plot"),
                ui.div(
                    ui.h5("Result at this threshold"),
                    ui.output_ui("threshold_kpis"),
                ),
                col_widths=[7, 5],
            ),
            output_widget("threshold_pca_plot"),
        ),
    ),
    title="Amsterdam Airbnb: Commercial Host Risk",
    fillable=True,
)


# ---------------- Server ----------------
def server(input, output, session):
    tuning_log = reactive.value([])

    @reactive.calc
    def clf():
        depth = None if input.max_depth() == 0 else input.max_depth()
        return fit_tree(X_TRAIN, Y_TRAIN, max_depth=depth, min_samples_leaf=input.min_samples_leaf())

    @reactive.calc
    def proba_test():
        return clf().predict_proba(X_TEST)[:, 1]

    @reactive.calc
    def pred_test_default():
        return clf().predict(X_TEST)

    @reactive.calc
    def current_metrics():
        pred, proba = pred_test_default(), proba_test()
        return {
            "max_depth": input.max_depth() if input.max_depth() != 0 else "None",
            "min_samples_leaf": input.min_samples_leaf(),
            "accuracy": accuracy_score(Y_TEST, pred),
            "precision": precision_score(Y_TEST, pred, zero_division=0),
            "recall": recall_score(Y_TEST, pred, zero_division=0),
            "f1": f1_score(Y_TEST, pred, zero_division=0),
            "auc": roc_auc_score(Y_TEST, proba),
        }

    @reactive.effect
    def _log_tuning_round():
        m = current_metrics()
        key = (m["max_depth"], m["min_samples_leaf"])
        log = tuning_log.get()
        if key not in {(r["max_depth"], r["min_samples_leaf"]) for r in log}:
            tuning_log.set(log + [m])

    @render.ui
    def sidebar_metrics():
        m = current_metrics()
        return ui.div(
            ui.value_box("Test AUC", f"{m['auc']:.3f}"),
            ui.value_box("Test Recall (catch rate)", f"{m['recall']:.3f}"),
        )

    # ---------- 1. Explore the Data ----------
    @render_widget
    def correlation_scatter():
        xf, yf = input.x_feature(), input.y_feature()
        fig = px.scatter(
            DF_FULL, x=xf, y=yf, color=Y.map({0: "Single-listing", 1: "Multi-listing"}),
            color_discrete_map={"Single-listing": CATEGORICAL[0], "Multi-listing": CATEGORICAL[5]},
            category_orders={"color": ["Single-listing", "Multi-listing"]},
            opacity=0.5, title=f"{xf} vs {yf}", labels={"color": "Host type"},
        )
        return fig

    @render_widget
    def kde_plot():
        feat = input.kde_feature()
        g0 = DF_FULL.loc[Y == 0, feat].dropna()
        g1 = DF_FULL.loc[Y == 1, feat].dropna()
        fig = ff.create_distplot(
            [g0, g1], group_labels=["Single-listing", "Multi-listing"],
            colors=[CATEGORICAL[0], CATEGORICAL[5]], show_hist=False, show_rug=False,
        )
        fig.update_layout(title=f"Density comparison: {feat}", xaxis_title=feat, yaxis_title="Density")
        return fig

    # ---------- 2. Train the Tree ----------
    @render.plot
    def tree_network():
        fig, ax = plt.subplots(figsize=(16, 7))
        plot_tree(clf(), feature_names=X.columns.tolist(), class_names=["Single", "Multi"],
                  filled=True, rounded=True, fontsize=7, max_depth=3, ax=ax)
        return fig

    @render_widget
    def confusion_matrix_plot():
        cm = confusion_matrix(Y_TEST, pred_test_default())
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale=PLOTLY_SEQUENTIAL,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Single", "Multi"], y=["Single", "Multi"], title="Confusion Matrix",
        )
        return fig

    @render_widget
    def feature_importance_plot():
        importances = pd.Series(clf().feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
        fig = px.bar(
            x=importances.values[::-1], y=importances.index[::-1], orientation="h",
            color_discrete_sequence=[CATEGORICAL[0]], title="What the tree relies on most (top 8)",
        )
        fig.update_layout(xaxis_title="Importance", yaxis_title="")
        return fig

    @render.data_frame
    def tuning_log_table():
        return render.DataGrid(pd.DataFrame(tuning_log.get()))

    # ---------- 3. Set the Inspection Threshold ----------
    @render_widget
    def threshold_density_plot():
        proba = proba_test()
        g0 = proba[Y_TEST.values == 0]
        g1 = proba[Y_TEST.values == 1]
        fig = ff.create_distplot(
            [g0, g1], group_labels=["Single-listing", "Multi-listing"],
            colors=[CATEGORICAL[0], CATEGORICAL[5]], show_hist=False, show_rug=False,
        )
        fig.add_vline(x=input.threshold(), line_dash="dash", line_color=INK["primary"],
                      annotation_text=f"Threshold: {input.threshold():.2f}")
        fig.update_layout(title="Predicted probability by true class", xaxis_title="P(multi-listing host)",
                            yaxis_title="Density")
        return fig

    @reactive.calc
    def threshold_confusion():
        flagged = (proba_test() >= input.threshold()).astype(int)
        actual = Y_TEST.values
        tp = int(((flagged == 1) & (actual == 1)).sum())
        fp = int(((flagged == 1) & (actual == 0)).sum())
        tn = int(((flagged == 0) & (actual == 0)).sum())
        fn = int(((flagged == 0) & (actual == 1)).sum())
        return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "flagged": flagged}

    @render.ui
    def threshold_kpis():
        c = threshold_confusion()
        n = len(Y_TEST)
        precision = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        recall = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        total_flagged = c["tp"] + c["fp"]
        return ui.div(
            ui.layout_columns(
                ui.value_box("Precision", f"{precision:.1%}"),
                ui.value_box("Recall", f"{recall:.1%}"),
                ui.value_box("F1", f"{f1:.3f}"),
            ),
            ui.layout_columns(
                ui.value_box("FP", f"{c['fp']} ({c['fp']/n:.1%})"),
                ui.value_box("FN", f"{c['fn']} ({c['fn']/n:.1%})"),
            ),
            ui.layout_columns(
                ui.value_box("TP", f"{c['tp']} ({c['tp']/n:.1%})"),
                ui.value_box("TN", f"{c['tn']} ({c['tn']/n:.1%})"),
            ),
            ui.value_box("Candidates flagged for review", f"{total_flagged} ({total_flagged/n:.1%})"),
        )

    @render_widget
    def threshold_pca_plot():
        state = threshold_confusion()["flagged"]
        labels = np.where(state == 1, "Candidate for review", "Filtered out as low-risk")
        fig = px.scatter(
            x=TEST_PCA[:, 0], y=TEST_PCA[:, 1], color=labels,
            color_discrete_map={"Candidate for review": CATEGORICAL[5], "Filtered out as low-risk": INK["muted"]},
            title="2D view of listings, colored by threshold decision (test set)",
            labels={"x": "PC1", "y": "PC2", "color": "Threshold state"}, opacity=0.6,
        )
        return fig


app = App(app_ui, server)
