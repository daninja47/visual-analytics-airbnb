"""Classification tree model + the taxonomy's Training/Evaluating/Interpretation/
Hyperparameter-tuning visualizations for "Classic Supervised - Classification Trees".

Run with: uv run src/model.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from features import build_feature_frame, load_raw_with_target
from viz_style import CATEGORICAL, INK, SEQUENTIAL_BLUE, apply_matplotlib_style

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "listings.csv"
FIG_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"
RANDOM_STATE = 42

apply_matplotlib_style()


def get_data():
    df = load_raw_with_target(RAW)
    X, df_full, num_feats, cat_feats = build_feature_frame(df)
    y = df_full["is_commercial_host"]
    return X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)


def fit_tree(X_train, y_train, max_depth=5, min_samples_leaf=20):
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",  # imbalance handled via reweighting, not resampling --
        random_state=RANDOM_STATE,  # keeps the tree fully interpretable (no synthetic rows)
    )
    clf.fit(X_train, y_train)
    return clf


# ---------- Training stage: Tree Network + Confusion Matrix Evolution ----------

def plot_tree_network(clf, feature_names):
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        clf, feature_names=feature_names, class_names=["Single-listing", "Multi-listing"],
        filled=True, rounded=True, fontsize=8, max_depth=3, ax=ax,
    )
    ax.set_title("Classification tree structure (Tree Network, depth<=3 shown)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tree_network.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix_evolution(X_train, y_train, X_test, y_test):
    depths = [1, 2, 4, 8, None]
    fig, axes = plt.subplots(1, len(depths), figsize=(4 * len(depths), 4))
    for ax, depth in zip(axes, depths):
        clf = fit_tree(X_train, y_train, max_depth=depth)
        cm = confusion_matrix(y_test, clf.predict(X_test), normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                         color=INK["primary"] if cm[i, j] < 0.6 else "white")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Single", "Multi"]); ax.set_yticklabels(["Single", "Multi"])
        ax.set_title(f"max_depth={depth}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrix Evolution across tree depth")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix_evolution.png", dpi=150)
    plt.close(fig)


# ---------- Evaluating stage ----------

def plot_evaluation_curves(clf, X_test, y_test):
    proba = clf.predict_proba(X_test)[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    cm = confusion_matrix(y_test, clf.predict(X_test))
    ConfusionMatrixDisplay(cm, display_labels=["Single", "Multi"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Confusion Matrix")

    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[1].plot(fpr, tpr, color=CATEGORICAL[0], linewidth=2, label=f"Tree (AUC={auc:.2f})")
    axes[1].plot([0, 1], [0, 1], color=INK["muted"], linestyle="--", linewidth=1, label="Chance")
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curve"); axes[1].legend(frameon=False)

    order = np.argsort(-proba)
    y_sorted = y_test.values[order]
    cum_positives = np.cumsum(y_sorted) / y_sorted.sum()
    pct_population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    axes[2].plot(pct_population, cum_positives, color=CATEGORICAL[0], linewidth=2, label="Model")
    axes[2].plot([0, 1], [0, 1], color=INK["muted"], linestyle="--", linewidth=1, label="Random")
    axes[2].set_xlabel("% of listings inspected (ranked by risk)")
    axes[2].set_ylabel("% of commercial hosts caught")
    axes[2].set_title("Cumulative response curve"); axes[2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "evaluation_curves.png", dpi=150)
    plt.close(fig)
    return {"auc": auc}


def plot_profit_curve(clf, X_test, y_test, value_per_catch=500, cost_per_inspection=50):
    """Net benefit of inspecting the top-k% riskiest listings, at a range of thresholds."""
    proba = clf.predict_proba(X_test)[:, 1]
    order = np.argsort(-proba)
    y_sorted = y_test.values[order]
    n = len(y_sorted)
    pct_population = np.arange(1, n + 1) / n
    cum_catches = np.cumsum(y_sorted)
    profit = cum_catches * value_per_catch - np.arange(1, n + 1) * cost_per_inspection

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(pct_population, profit, color=CATEGORICAL[0], linewidth=2)
    best_idx = np.argmax(profit)
    ax.scatter([pct_population[best_idx]], [profit[best_idx]], color=CATEGORICAL[5], zorder=5,
               label=f"Best: inspect top {pct_population[best_idx]:.0%}")
    ax.axhline(0, color=INK["baseline"], linewidth=0.8)
    ax.set_xlabel("% of listings inspected (ranked by risk)")
    ax.set_ylabel(f"Net value (catch=+{value_per_catch}, inspect=-{cost_per_inspection})")
    ax.set_title("Profit curve")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "profit_curve.png", dpi=150)
    plt.close(fig)


# ---------- Interpretation stage ----------

def plot_feature_importance(clf, feature_names):
    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importances.index[::-1], importances.values[::-1], color=CATEGORICAL[0])
    ax.set_xlabel("Gini importance")
    ax.set_title("Predictor importance (classical)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def plot_shap_summary(clf, X_test):
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
    shap.summary_plot(sv, X_test, show=False, plot_size=(11, 7))
    fig = plt.gcf()
    fig.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return explainer, sv


# ---------- Hyperparameter tuning stage ----------

def hyperparameter_sweep(X_train, y_train, X_test, y_test):
    depths = [2, 3, 4, 5, 6, 8, 10, None]
    leaves = [5, 10, 20, 40, 80]
    rows = []
    for depth in depths:
        for leaf in leaves:
            clf = fit_tree(X_train, y_train, max_depth=depth, min_samples_leaf=leaf)
            proba = clf.predict_proba(X_test)[:, 1]
            pred = clf.predict(X_test)
            rows.append({
                "max_depth": depth if depth is not None else 99,
                "min_samples_leaf": leaf,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "auc": roc_auc_score(y_test, proba),
            })
    results = pd.DataFrame(rows)
    results.to_csv(FIG_DIR.parent / "hyperparameter_sweep.csv", index=False)

    pivot = results.pivot(index="min_samples_leaf", columns="max_depth", values="auc")
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot.values, cmap="Blues", vmin=0.5, vmax=pivot.values.max())
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(
        [str(c) if c != 99 else "None" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color=INK["primary"] if pivot.values[i, j] < (0.5 + pivot.values.max()) / 2 else "white")
    ax.set_xlabel("max_depth"); ax.set_ylabel("min_samples_leaf")
    ax.set_title("Hyperparameter sweep: AUC by (max_depth, min_samples_leaf)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="AUC")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hyperparameter_sweep.png", dpi=150)
    plt.close(fig)
    return results


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = get_data()
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    clf = fit_tree(X_train, y_train)
    plot_tree_network(clf, X.columns.tolist())
    plot_confusion_matrix_evolution(X_train, y_train, X_test, y_test)
    metrics = plot_evaluation_curves(clf, X_test, y_test)
    print("AUC:", metrics["auc"])
    plot_profit_curve(clf, X_test, y_test)
    plot_feature_importance(clf, X.columns.tolist())
    plot_shap_summary(clf, X_test)

    sweep = hyperparameter_sweep(X_train, y_train, X_test, y_test)
    best = sweep.loc[sweep["auc"].idxmax()]
    print("Best hyperparameters by AUC:\n", best)

    print(f"\nFigures saved to {FIG_DIR}")
