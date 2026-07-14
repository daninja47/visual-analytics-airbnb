"""Streamlit app: flagging likely commercial Airbnb hosts in Amsterdam.

Walks a city STR regulator through the ML pipeline live: pick hyperparameters
in the sidebar, watch the tree retrain, inspect evaluation/interpretation
plots, then drill into a risk-ranked, filterable map of actual listings.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from features import build_feature_frame, load_raw_with_target  # noqa: E402
from model import RANDOM_STATE, fit_tree, split  # noqa: E402
from viz_style import CATEGORICAL, INK, SEQUENTIAL_BLUE, apply_matplotlib_style  # noqa: E402

RAW = Path(__file__).resolve().parent / "data" / "raw" / "listings.csv"

st.set_page_config(page_title="Amsterdam Airbnb: Commercial Host Risk", layout="wide")
apply_matplotlib_style()

PLOTLY_SEQUENTIAL = [[i / (len(SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUE)]


@st.cache_data
def load_data():
    df = load_raw_with_target(RAW)
    X, df_full, num_feats, cat_feats = build_feature_frame(df)
    return X, df_full


@st.cache_resource
def train_model(_X_train, _y_train, max_depth, min_samples_leaf):
    depth = None if max_depth == 0 else max_depth
    return fit_tree(_X_train, _y_train, max_depth=depth, min_samples_leaf=min_samples_leaf)


X, df_full = load_data()
y = df_full["is_commercial_host"]
X_train, X_test, y_train, y_test = split(X, y)
idx_train, idx_test = X_train.index, X_test.index

st.title("Flagging likely commercial Airbnb hosts in Amsterdam")
st.markdown(
    """
**Target users:** city short-term-rental regulators / inspection teams.
**Decision supported:** which listings to prioritize for licensing review, out of far
more listings than inspectors can cover. **Target variable:** `host_listings_count > 1`
(multi-listing / likely-professional host) — a standard Inside Airbnb proxy for
commercial operators, who are the main enforcement concern in STR policy.
"""
)

# ---------------- Sidebar: live hyperparameter tuning ----------------
st.sidebar.header("Model hyperparameters (live retrain)")
max_depth = st.sidebar.slider("max_depth (0 = unlimited)", 0, 15, 6)
min_samples_leaf = st.sidebar.slider("min_samples_leaf", 5, 100, 20, step=5)

clf = train_model(X_train, y_train, max_depth, min_samples_leaf)
proba_test = clf.predict_proba(X_test)[:, 1]
pred_test = clf.predict(X_test)

metrics = {
    "max_depth": max_depth if max_depth != 0 else "None",
    "min_samples_leaf": min_samples_leaf,
    "accuracy": accuracy_score(y_test, pred_test),
    "precision": precision_score(y_test, pred_test, zero_division=0),
    "recall": recall_score(y_test, pred_test, zero_division=0),
    "f1": f1_score(y_test, pred_test, zero_division=0),
    "auc": roc_auc_score(y_test, proba_test),
}

if "tuning_log" not in st.session_state:
    st.session_state.tuning_log = []
key = (metrics["max_depth"], metrics["min_samples_leaf"])
if key not in {(r["max_depth"], r["min_samples_leaf"]) for r in st.session_state.tuning_log}:
    st.session_state.tuning_log.append(metrics)

st.sidebar.metric("Test AUC", f"{metrics['auc']:.3f}")
st.sidebar.metric("Test Recall (catch rate)", f"{metrics['recall']:.3f}")

tab_overview, tab_train, tab_interpret, tab_map = st.tabs(
    ["Data Overview", "Training & Evaluation", "Interpretation", "Risk Map & Drill-down"]
)

# ---------------- Tab: Data Overview ----------------
with tab_overview:
    st.subheader("Data Understanding")
    c1, c2, c3 = st.columns(3)
    c1.metric("Listings", f"{len(df_full):,}")
    c2.metric("Multi-listing hosts", f"{y.mean():.1%}")
    c3.metric("Neighbourhoods", df_full["neighbourhood_cleansed"].nunique())

    col1, col2 = st.columns(2)
    with col1:
        price_p99 = df_full["price_clean"].quantile(0.99)
        fig = px.histogram(
            df_full[df_full["price_clean"] <= price_p99], x="price_clean", nbins=40,
            title="Price distribution (clipped at p99)",
            color_discrete_sequence=[CATEGORICAL[0]],
        )
        fig.update_layout(xaxis_title="Price per night (EUR)", yaxis_title="Listings")
        st.plotly_chart(fig, width="stretch")
    with col2:
        counts = y.value_counts().rename({0: "Single-listing", 1: "Multi-listing"})
        fig = px.bar(
            x=counts.index, y=counts.values, title="Target class balance",
            color=counts.index, color_discrete_sequence=[CATEGORICAL[0], CATEGORICAL[5]],
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Listings")
        st.plotly_chart(fig, width="stretch")

    st.caption(
        "Cleaning notes: price/bathrooms parsed from text fields with neighbourhood-level "
        "median imputation; amenities parsed from list-strings into a count; "
        "calculated_host_listings_count* / host_total_listings_count dropped as target "
        "restatements to avoid leakage."
    )

# ---------------- Tab: Training & Evaluation ----------------
with tab_train:
    st.subheader("Training: Tree Network")
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(clf, feature_names=X.columns.tolist(), class_names=["Single", "Multi"],
              filled=True, rounded=True, fontsize=7, max_depth=3, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Evaluating")
    e1, e2, e3 = st.columns(3)
    with e1:
        cm = confusion_matrix(y_test, pred_test)
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale=PLOTLY_SEQUENTIAL,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Single", "Multi"], y=["Single", "Multi"], title="Confusion Matrix",
        )
        st.plotly_chart(fig, width="stretch")
    with e2:
        fpr, tpr, _ = roc_curve(y_test, proba_test)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Tree (AUC={metrics['auc']:.2f})",
                                   line=dict(color=CATEGORICAL[0], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                   line=dict(color=INK["muted"], dash="dash")))
        fig.update_layout(title="ROC Curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, width="stretch")
    with e3:
        order = np.argsort(-proba_test)
        y_sorted = y_test.values[order]
        cum_positives = np.cumsum(y_sorted) / y_sorted.sum()
        pct_population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pct_population, y=cum_positives, mode="lines", name="Model",
                                   line=dict(color=CATEGORICAL[0], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                   line=dict(color=INK["muted"], dash="dash")))
        fig.update_layout(title="Cumulative Response Curve", xaxis_title="% inspected", yaxis_title="% caught")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Hyperparameter tuning log (this session)")
    log_df = pd.DataFrame(st.session_state.tuning_log)
    st.dataframe(log_df, width="stretch")
    if len(log_df) > 1:
        fig = px.line(
            log_df.sort_values("max_depth" if log_df["max_depth"].dtype != object else log_df.columns[0]),
            x=log_df.index, y="auc", markers=True, title="AUC across tuning rounds this session",
            color_discrete_sequence=[CATEGORICAL[0]],
        )
        fig.update_layout(xaxis_title="Tuning round", yaxis_title="Test AUC")
        st.plotly_chart(fig, width="stretch")
    st.caption("Adjust the sidebar sliders to add more rounds to this log.")

# ---------------- Tab: Interpretation ----------------
with tab_interpret:
    st.subheader("Predictor importance (classical)")
    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
    fig = px.bar(
        x=importances.values[::-1], y=importances.index[::-1], orientation="h",
        color_discrete_sequence=[CATEGORICAL[0]], title="Gini importance (top 12)",
    )
    fig.update_layout(xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    st.subheader("SHAP summary")
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
    fig = plt.figure()
    shap.summary_plot(sv, X_test, show=False, plot_size=(9, 6))
    st.pyplot(plt.gcf(), bbox_inches="tight")
    plt.close("all")

    st.subheader("SHAP dependence")
    top_features = importances.index.tolist()
    chosen = st.selectbox("Feature", top_features)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    shap.dependence_plot(chosen, sv, X_test, ax=ax, show=False, interaction_index=None)
    st.pyplot(fig)
    plt.close(fig)

# ---------------- Tab: Risk Map & Drill-down ----------------
with tab_map:
    st.subheader("Filters")
    f1, f2, f3 = st.columns(3)
    neighbourhoods = f1.multiselect(
        "Neighbourhood", sorted(df_full["neighbourhood_cleansed"].unique()), default=[]
    )
    room_types = f2.multiselect(
        "Room type", sorted(df_full["room_type"].unique()), default=[]
    )
    license_filter = f3.multiselect(
        "License status", ["licensed", "exempt", "missing"], default=[]
    )

    all_proba = clf.predict_proba(X)[:, 1]
    view = df_full.copy()
    view["predicted_risk"] = all_proba
    if neighbourhoods:
        view = view[view["neighbourhood_cleansed"].isin(neighbourhoods)]
    if room_types:
        view = view[view["room_type"].isin(room_types)]
    if license_filter:
        license_status = np.select(
            [view["license"].isna(), view["license"].astype(str).str.strip().eq("Exempt")],
            ["missing", "exempt"], default="licensed",
        )
        view = view[pd.Series(license_status, index=view.index).isin(license_filter)]

    st.caption(f"{len(view):,} listings match current filters")
    fig = px.scatter_map(
        view, lat="latitude", lon="longitude", color="predicted_risk",
        color_continuous_scale=PLOTLY_SEQUENTIAL, range_color=(0, 1),
        hover_data=["name", "neighbourhood_cleansed", "room_type", "price_clean"],
        zoom=10.5, height=550, title="Predicted commercial-host risk",
    )
    fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Drill-down: highest-risk unreviewed listings")
    top_risk = view.sort_values("predicted_risk", ascending=False).head(25)[
        ["name", "neighbourhood_cleansed", "room_type", "price_clean", "license", "predicted_risk"]
    ]
    st.dataframe(top_risk, width="stretch")
