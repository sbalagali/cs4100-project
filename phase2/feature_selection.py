"""
Scope item 1: feature selection (1 point).

Idea: rank the 43 features by how useful they are, keep only the top k, and
see if the phase 1 models do better with fewer, more relevant features.

Two ways to rank features:
- mutual information: a statistical score for how much knowing a feature
  tells you about at_risk. it looks at each feature on its own
- random forest importance: how much each feature lowers Gini impurity
  across all the splits in our from-scratch forest. it sees features in
  combination, the way the model actually uses them

The ranking is redone inside every training fold. ranking on all the data
first would let the validation rows influence which features get picked,
which is another form of leakage.
"""

import matplotlib

# draw to files only, no pop-up windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from phase2.evaluation import SEED, make_preprocessor, score_predictions
from student_project.student_project import RandomForest, _gini

K_VALUES = [3, 5, 8, 10, 15, 20, 25, 30, 43]


# -------------------------
# rankers
# -------------------------
# a ranker takes the preprocessed training data and returns a Series of
# scores, one per feature, sorted from most to least useful

def mutual_info_ranking(X, y):
    """Rank features by mutual information with the label."""
    # tell it which columns are 0/1 so it treats them as categories, not numbers
    discrete = np.array([X[c].nunique() <= 2 for c in X.columns])
    scores = mutual_info_classif(X, y, discrete_features=discrete, random_state=SEED)
    return pd.Series(scores, index=X.columns).sort_values(ascending=False)


def _add_tree_importances(node, X, y, importances):
    """
    Walk one tree and add up how much each feature lowered Gini impurity.

    At every split: decrease = n * gini(parent) - n_left * gini(left) - n_right * gini(right),
    using the rows that actually reach that node. That decrease gets credited
    to the feature the node splits on.
    """
    if node["leaf"] or len(y) == 0:
        return
    mask = X[:, node["feature"]] <= node["threshold"]
    n, n_left, n_right = len(y), mask.sum(), (~mask).sum()
    decrease = (
        n * _gini(np.bincount(y, minlength=2))
        - n_left * _gini(np.bincount(y[mask], minlength=2))
        - n_right * _gini(np.bincount(y[~mask], minlength=2))
    )
    importances[node["feature"]] += decrease
    _add_tree_importances(node["left"], X[mask], y[mask], importances)
    _add_tree_importances(node["right"], X[~mask], y[~mask], importances)


def forest_importances(rf, X, y):
    """
    Impurity-based feature importance for a fitted from-scratch RandomForest.

    Same idea as sklearn's feature_importances_: each tree's importances are
    scaled to add up to 1, then averaged over all the trees. The training rows
    are sent back through each tree to measure the decreases, since our trees
    don't store sample counts.
    """
    X = np.asarray(X, dtype=float)
    total = np.zeros(X.shape[1])
    for tree in rf.trees:
        imp = np.zeros(X.shape[1])
        _add_tree_importances(tree.tree, X, y, imp)
        if imp.sum() > 0:
            total += imp / imp.sum()
    return total / len(rf.trees)


def rf_importance_ranking(X, y):
    """Rank features by impurity importance from a 100-tree from-scratch forest."""
    rf = RandomForest(n_estimators=100, random_state=SEED).fit(X.to_numpy(dtype=float), y)
    scores = forest_importances(rf, X, y)
    return pd.Series(scores, index=X.columns).sort_values(ascending=False)


RANKERS = {
    "mutual_info": mutual_info_ranking,
    "rf_importance": rf_importance_ranking,
}


# -------------------------
# cross-validation over k
# -------------------------
def _preprocess(X_raw, train_idx, val_idx):
    """Fit the preprocessor on the training rows and transform both sides."""
    pre = make_preprocessor()
    return pre.fit_transform(X_raw.iloc[train_idx]), pre.transform(X_raw.iloc[val_idx])


def _score_top_k(X_train, y_train, X_val, y_val, ranking, k_values, models):
    """
    Fit and score every model using only the top k features of ranking, for every k.

    Returns a list of dicts with "k", "model" and all the metrics.
    """
    rows = []
    for k in k_values:
        cols = list(ranking.index[:k])
        for model_name, make_model in models.items():
            model = make_model().fit(X_train[cols], y_train)
            y_pred = model.predict(X_val[cols])
            y_score = model.predict_proba(X_val[cols])[:, 1]
            rows.append({"k": k, "model": model_name, **score_predictions(y_val, y_pred, y_score)})
    return rows


def _run_fold(fold, train_idx, val_idx, X_raw, y, models, rankers, k_values):
    """
    For one fold: rank features on the training rows, then score every model
    with the top k features for every k.

    Ranking once per fold and reusing it for every k and model saves a lot of
    time, since the forest ranker is the slow part.
    """
    rows, rankings = [], []
    with threadpool_limits(limits=1):
        X_train, X_val = _preprocess(X_raw, train_idx, val_idx)
        y_train, y_val = y[train_idx], y[val_idx]

        for ranker_name, ranker in rankers.items():
            ranking = ranker(X_train, y_train)
            rankings.append(pd.DataFrame({
                "fold": fold,
                "ranker": ranker_name,
                "feature": ranking.index,
                "rank": np.arange(1, len(ranking) + 1),
                "score": ranking.values,
            }))
            for row in _score_top_k(X_train, y_train, X_val, y_val, ranking, k_values, models):
                rows.append({"fold": fold, "ranker": ranker_name, **row})
    return rows, pd.concat(rankings)


def feature_selection_cv(X_raw, y, splits, models, rankers=RANKERS, k_values=K_VALUES, n_jobs=-1):
    """
    Score every (ranker, k, model) combination on every fold.

    Returns two DataFrames:
        scores: one row per fold / ranker / k / model, with all the metrics
        rankings: each feature's rank in each fold, for checking which
            features get picked consistently
    """
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(fold, train_idx, val_idx, X_raw, y, models, rankers, k_values)
        for fold, (train_idx, val_idx) in enumerate(splits)
    )
    scores = pd.DataFrame([row for fold_rows, _ in results for row in fold_rows])
    rankings = pd.concat([r for _, r in results], ignore_index=True)
    return scores, rankings


# -------------------------
# nested selection: choosing k without peeking
# -------------------------
NESTED_K_VALUES = [3, 5, 8, 10, 15, 20, 43]


def _run_nested_fold(fold, train_idx, val_idx, X_raw, y, models, ranker, k_values, n_inner, select_by):
    """
    One outer fold of nested selection.

    1. split the outer training rows into n_inner inner folds
    2. on each inner fold, rank features and score every k
    3. for each model, pick the k with the best average inner score
    4. rank features on the full outer training rows, keep that model's
       chosen k, and score once on the outer validation rows

    The outer validation rows are never used to pick k, so the final score
    is an honest estimate of how the whole procedure would do on new students.
    """
    inner_rows = []
    results = []
    with threadpool_limits(limits=1):
        y_outer = y[train_idx]
        inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=SEED)
        X_outer_raw = X_raw.iloc[train_idx]
        for in_train, in_val in inner_cv.split(np.zeros(len(y_outer)), y_outer):
            X_tr, X_va = _preprocess(X_outer_raw, in_train, in_val)
            ranking = ranker(X_tr, y_outer[in_train])
            inner_rows += _score_top_k(X_tr, y_outer[in_train], X_va, y_outer[in_val], ranking, k_values, models)

        inner = pd.DataFrame(inner_rows).groupby(["model", "k"])[select_by].mean()

        X_train, X_val = _preprocess(X_raw, train_idx, val_idx)
        ranking = ranker(X_train, y_outer)
        for model_name, make_model in models.items():
            best_k = int(inner.loc[model_name].idxmax())
            row = _score_top_k(X_train, y_outer, X_val, y[val_idx], ranking, [best_k], {model_name: make_model})[0]
            results.append({"fold": fold, "chosen_k": best_k, **row})
    return results


def nested_selection_cv(X_raw, y, splits, models, ranker=rf_importance_ranking, k_values=NESTED_K_VALUES,
                        n_inner=3, select_by="roc_auc", n_jobs=-1):
    """
    Score "feature selection with k chosen automatically" on every outer fold.

    k is picked inside each training fold by an inner cross-validation, using
    select_by as the score (roc_auc by default, so k is chosen for ranking
    students well, not just for flagging more of them).

    Returns one DataFrame per model, in the same format as cross_validate
    (plus a chosen_k column), so it can be compared fold by fold to the baseline.
    """
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_nested_fold)(fold, tr, va, X_raw, y, models, ranker, k_values, n_inner, select_by)
        for fold, (tr, va) in enumerate(splits)
    )
    df = pd.DataFrame([row for fold_rows in results for row in fold_rows])
    # "k" is the same as "chosen_k" here, so drop it along with the model name
    return {name: g.drop(columns=["model", "k"]).reset_index(drop=True) for name, g in df.groupby("model")}


def summarize_by_k(scores):
    """Mean and standard deviation of F1 and ROC-AUC for each ranker / model / k."""
    return (
        scores.groupby(["ranker", "model", "k"])[["f1", "roc_auc", "precision", "recall"]]
        .agg(["mean", "std"])
        .reset_index()
    )


RANKER_STYLE = {
    "mutual_info": {"color": "#257de0", "label": "mutual information"},
    "rf_importance": {"color": "#f47230", "label": "RF importance"},
}
MODEL_LABELS = {"gradient_boosting": "Gradient Boosting", "random_forest": "Random Forest"}


def plot_by_k(summary, path):
    """
    Save a 2x2 chart: F1 and ROC-AUC (rows) vs number of features k, for each
    model (columns). One line per ranker. The rightmost point (all features)
    is the no-selection baseline for that ranker's line.
    """
    metrics = [("f1", "F1"), ("roc_auc", "ROC-AUC")]
    models = [m for m in MODEL_LABELS if m in set(summary["model"])]
    fig, axes = plt.subplots(len(metrics), len(models), figsize=(10, 7), sharex=True, squeeze=False)

    for col, model in enumerate(models):
        for row, (metric, metric_label) in enumerate(metrics):
            ax = axes[row][col]
            sub = summary[summary["model"] == model]
            for ranker, style in RANKER_STYLE.items():
                line = sub[sub["ranker"] == ranker].sort_values("k")
                if line.empty:
                    continue
                ax.plot(line["k"], line[(metric, "mean")], color=style["color"], linewidth=2,
                        marker="o", markersize=5, label=style["label"])

            ax.set_title(f"{MODEL_LABELS[model]}: {metric_label}", fontsize=11, color="#191919")
            ax.set_ylabel(f"mean {metric_label} (25 folds)", fontsize=9, color="#666666")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
            ax.tick_params(colors="#666666", labelsize=8)
        axes[-1][col].set_xlabel("number of features kept (k)", fontsize=9, color="#666666")
        ks = sorted(summary["k"].unique())
        # the last point uses every feature, so it's the no-selection baseline
        axes[-1][col].set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{ks[-1]}\n(all)"])

    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle("Feature selection: score vs number of features", fontsize=13, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_stability(rankings, top_n=10):
    """
    For each ranker and feature: its average rank, and how often it made the
    top_n across folds. A feature that's in the top 10 in every fold is
    clearly important, not a fluke of one split.
    """
    rankings = rankings.assign(in_top=rankings["rank"] <= top_n)
    return (
        rankings.groupby(["ranker", "feature"])
        .agg(mean_rank=("rank", "mean"), top_frac=("in_top", "mean"))
        .reset_index()
        .sort_values(["ranker", "mean_rank"])
    )
