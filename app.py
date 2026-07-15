"""Shiny for Python app: flagging likely commercial Airbnb hosts in Amsterdam.

Walks a city STR regulator through the ML pipeline live: explore correlations,
pick hyperparameters and watch the tree retrain, drag a decision threshold to
manage the precision/recall trade-off, inspect interpretation plots, then
drill into a risk-ranked, filterable map of actual listings.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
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

# ---------------- Static, computed once at process start ----------------
_df = load_raw_with_target(RAW)
X, DF_FULL, _num_feats, _cat_feats = build_feature_frame(_df)
Y = DF_FULL["is_commercial_host"]
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = split(X, Y)

_scaler = StandardScaler().fit(X_TRAIN)
_pca = PCA(n_components=2, random_state=42).fit(_scaler.transform(X_TRAIN))
TEST_PCA = _pca.transform(_scaler.transform(X_TEST))  # computed ONCE -- never depends on hyperparameters/threshold

# ---------------- UI ----------------
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h4("Model hyperparameters"),
        ui.p("Live retrain -- every chart below updates immediately.", class_="text-muted small"),
        ui.input_slider("max_depth", "max_depth (0 = unlimited)", 0, 15, 6),
        ui.input_slider("min_samples_leaf", "min_samples_leaf", 5, 100, 20, step=5),
        ui.hr(),
        ui.output_ui("sidebar_metrics"),
        width=300,
    ),
    ui.h2("Flagging likely commercial Airbnb hosts in Amsterdam"),
    ui.markdown(
        "**Target users:** city short-term-rental regulators / inspection teams. "
        "**Decision supported:** which listings to prioritize for licensing review, out of far "
        "more listings than inspectors can cover. **Target variable:** `host_listings_count > 1` "
        "(multi-listing / likely-professional host) -- a standard Inside Airbnb proxy for "
        "commercial operators, the main enforcement concern in STR policy."
    ),
    ui.navset_tab(
        ui.nav_panel(
            "Data Overview",
            ui.h4("Data Understanding"),
            ui.layout_columns(
                ui.value_box("Listings", f"{len(DF_FULL):,}"),
                ui.value_box("Multi-listing hosts", f"{Y.mean():.1%}"),
                ui.value_box("Neighbourhoods", DF_FULL["neighbourhood_cleansed"].nunique()),
            ),
            ui.layout_columns(
                output_widget("price_hist"),
                output_widget("target_balance_bar"),
            ),
            ui.markdown(
                "*Cleaning notes: price/bathrooms parsed from text fields with neighbourhood-level "
                "median imputation; amenities parsed from list-strings into a count; "
                "`calculated_host_listings_count*` / `host_total_listings_count` dropped as target "
                "restatements to avoid leakage.*"
            ),
        ),
        ui.nav_panel(
            "Exploration of Correlation",
            ui.h4("Exploring correlations and feature separability"),
            ui.markdown("Exploring the relationship between two features and the target class."),
            ui.layout_columns(
                ui.input_selectize("x_feature", "X-axis feature", NUMERIC_FEATURES, selected="reviews_per_month"),
                ui.input_selectize("y_feature", "Y-axis feature", NUMERIC_FEATURES, selected="maximum_nights"),
            ),
            output_widget("correlation_scatter"),
            ui.hr(),
            ui.markdown("Comparing the distribution of a single feature for single- vs multi-listing hosts."),
            ui.input_selectize("kde_feature", "Feature", NUMERIC_FEATURES, selected="availability_365"),
            output_widget("kde_plot"),
        ),
        ui.nav_panel(
            "Training & Evaluation",
            ui.h4("Training: Tree Network"),
            ui.output_plot("tree_network", height="450px"),
            ui.h4("Evaluating"),
            ui.layout_columns(
                output_widget("confusion_matrix_plot"),
                output_widget("roc_plot"),
                output_widget("cumulative_response_plot"),
            ),
            ui.h4("Hyperparameter tuning log (this session)"),
            ui.output_data_frame("tuning_log_table"),
            output_widget("tuning_log_plot"),
            ui.markdown("*Adjust the sidebar sliders to add more rounds to this log.*"),
        ),
        ui.nav_panel(
            "Decision Threshold Control",
            ui.h4("Managing the precision/recall trade-off live"),
            ui.markdown(
                "The tree outputs a probability per listing. The **threshold** below is the "
                "operational decision: listings scored at or above it become inspection candidates. "
                "Moving it trades off how many commercial hosts are caught against how many "
                "single-listing hosts get reviewed for nothing."
            ),
            ui.input_slider("threshold", "Decision threshold", 0.0, 1.0, 0.5, step=0.01),
            ui.layout_columns(
                output_widget("threshold_density_plot"),
                ui.div(
                    ui.h5("Threshold Confusion Matrix"),
                    ui.output_ui("threshold_kpis"),
                ),
                col_widths=[7, 5],
            ),
            output_widget("threshold_pca_plot"),
        ),
        ui.nav_panel(
            "Interpretation",
            ui.h4("Predictor importance (classical)"),
            output_widget("feature_importance_plot"),
            ui.h4("SHAP summary"),
            ui.output_plot("shap_summary_plot", height="500px"),
            ui.h4("SHAP dependence"),
            ui.input_selectize("shap_feature", "Feature", NUMERIC_FEATURES, selected="price_clean"),
            ui.output_plot("shap_dependence_plot", height="400px"),
        ),
        ui.nav_panel(
            "Risk Map & Drill-down",
            ui.h4("Filters"),
            ui.layout_columns(
                ui.input_selectize(
                    "neighbourhood_filter", "Neighbourhood",
                    sorted(DF_FULL["neighbourhood_cleansed"].unique().tolist()), multiple=True,
                ),
                ui.input_selectize(
                    "room_type_filter", "Room type",
                    sorted(DF_FULL["room_type"].unique().tolist()), multiple=True,
                ),
                ui.input_selectize(
                    "license_filter", "License status", ["licensed", "exempt", "missing"], multiple=True,
                ),
            ),
            ui.output_ui("map_caption"),
            output_widget("risk_map"),
            ui.h4("Drill-down: highest-risk unreviewed listings"),
            ui.output_data_frame("top_risk_table"),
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

    # ---------- Data Overview ----------
    @render_widget
    def price_hist():
        p99 = DF_FULL["price_clean"].quantile(0.99)
        fig = px.histogram(
            DF_FULL[DF_FULL["price_clean"] <= p99], x="price_clean", nbins=40,
            title="Price distribution (clipped at p99)", color_discrete_sequence=[CATEGORICAL[0]],
        )
        fig.update_layout(xaxis_title="Price per night (EUR)", yaxis_title="Listings")
        return fig

    @render_widget
    def target_balance_bar():
        counts = Y.value_counts().rename({0: "Single-listing", 1: "Multi-listing"})
        fig = px.bar(
            x=counts.index, y=counts.values, title="Target class balance",
            color=counts.index, color_discrete_sequence=[CATEGORICAL[0], CATEGORICAL[5]],
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Listings")
        return fig

    # ---------- Exploration of Correlation ----------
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

    # ---------- Training & Evaluation ----------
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
    def roc_plot():
        m = current_metrics()
        fpr, tpr, _ = roc_curve(Y_TEST, proba_test())
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Tree (AUC={m['auc']:.2f})",
                                   line=dict(color=CATEGORICAL[0], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                   line=dict(color=INK["muted"], dash="dash")))
        fig.update_layout(title="ROC Curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        return fig

    @render_widget
    def cumulative_response_plot():
        proba = proba_test()
        order = np.argsort(-proba)
        y_sorted = Y_TEST.values[order]
        cum_positives = np.cumsum(y_sorted) / y_sorted.sum()
        pct_population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pct_population, y=cum_positives, mode="lines", name="Model",
                                   line=dict(color=CATEGORICAL[0], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                   line=dict(color=INK["muted"], dash="dash")))
        fig.update_layout(title="Cumulative Response Curve", xaxis_title="% inspected", yaxis_title="% caught")
        return fig

    @render.data_frame
    def tuning_log_table():
        return render.DataGrid(pd.DataFrame(tuning_log.get()))

    @render_widget
    def tuning_log_plot():
        log_df = pd.DataFrame(tuning_log.get())
        fig = go.Figure()
        if len(log_df) > 1:
            fig.add_trace(go.Scatter(
                x=list(log_df.index), y=log_df["auc"], mode="lines+markers",
                line=dict(color=CATEGORICAL[0], width=2),
            ))
        else:
            fig.add_annotation(text="Adjust a slider to log a second round and see the trend.",
                                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        fig.update_layout(title="AUC across tuning rounds this session",
                            xaxis_title="Tuning round", yaxis_title="Test AUC",
                            yaxis_range=[0, 1])
        return fig

    # ---------- Decision Threshold Control ----------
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
            title="2D PCA view with threshold-based review state (test set)",
            labels={"x": "PC1", "y": "PC2", "color": "Threshold state"}, opacity=0.6,
        )
        return fig

    # ---------- Interpretation ----------
    @render_widget
    def feature_importance_plot():
        importances = pd.Series(clf().feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
        fig = px.bar(
            x=importances.values[::-1], y=importances.index[::-1], orientation="h",
            color_discrete_sequence=[CATEGORICAL[0]], title="Gini importance (top 12)",
        )
        fig.update_layout(xaxis_title="Importance", yaxis_title="")
        return fig

    @render.plot
    def shap_summary_plot():
        explainer = shap.TreeExplainer(clf())
        shap_values = explainer.shap_values(X_TEST)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
        shap.summary_plot(sv, X_TEST, show=False, plot_size=(9, 6))
        return plt.gcf()

    @render.plot
    def shap_dependence_plot():
        explainer = shap.TreeExplainer(clf())
        shap_values = explainer.shap_values(X_TEST)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        shap.dependence_plot(input.shap_feature(), sv, X_TEST, ax=ax, show=False, interaction_index=None)
        return fig

    # ---------- Risk Map & Drill-down ----------
    @reactive.calc
    def filtered_view():
        all_proba = clf().predict_proba(X)[:, 1]
        view = DF_FULL.copy()
        view["predicted_risk"] = all_proba
        if input.neighbourhood_filter():
            view = view[view["neighbourhood_cleansed"].isin(input.neighbourhood_filter())]
        if input.room_type_filter():
            view = view[view["room_type"].isin(input.room_type_filter())]
        if input.license_filter():
            license_status = np.select(
                [view["license"].isna(), view["license"].astype(str).str.strip().eq("Exempt")],
                ["missing", "exempt"], default="licensed",
            )
            view = view[pd.Series(license_status, index=view.index).isin(input.license_filter())]
        return view

    @render.ui
    def map_caption():
        return ui.p(f"{len(filtered_view()):,} listings match current filters", class_="text-muted")

    @render_widget
    def risk_map():
        view = filtered_view()
        fig = px.scatter_map(
            view, lat="latitude", lon="longitude", color="predicted_risk",
            color_continuous_scale=PLOTLY_SEQUENTIAL, range_color=(0, 1),
            hover_data=["name", "neighbourhood_cleansed", "room_type", "price_clean"],
            zoom=10.5, height=550, title="Predicted commercial-host risk",
        )
        fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=40, b=0))
        return fig

    @render.data_frame
    def top_risk_table():
        top_risk = filtered_view().sort_values("predicted_risk", ascending=False).head(25)[
            ["name", "neighbourhood_cleansed", "room_type", "price_clean", "license", "predicted_risk"]
        ]
        return render.DataGrid(top_risk)


app = App(app_ui, server)
