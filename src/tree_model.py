"""Pure-sklearn tree training/splitting, kept free of matplotlib/shap imports.

Split out of model.py so app.py (and the shinylive-exported bundle) can use
fit_tree/split without pulling in shap, which has no WASM/Pyodide build.
"""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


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
