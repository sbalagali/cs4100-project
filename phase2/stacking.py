"""
Scope item 2: stacking (1 point, textbook section 19.8.3).

Idea: instead of picking one model, train several different "base" models
and then train a small "meta" model that learns how much to trust each one.

How it works here:
1. base models: the phase 1 Gradient Boosting and from-scratch Random Forest,
   plus logistic regression and k-nearest neighbors (simple models that make
   different kinds of mistakes, which is what makes stacking useful)
2. the meta model (logistic regression) is trained on out-of-fold base
   predictions: each training row's base predictions come from base models
   that never saw that row. training the meta model on in-sample predictions
   would teach it to trust whichever base model overfits the most
3. the decision cutoff is tuned on training data instead of assuming 50%,
   which fixes the "flags too few students" problem from the baseline

To keep the comparison honest, the same out-of-fold predictions are also used
to tune each base model's cutoff on its own and to build a plain average of
the base models. that separates how much comes from stacking itself vs from
threshold tuning vs from simple averaging.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from phase2.evaluation import (
    SEED,
    GradientBoostingModel,
    RandomForestModel,
    make_preprocessor,
    score_predictions,
)
from phase2.feature_selection import rf_importance_ranking

THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)


# -------------------------
# base models
# -------------------------
class RandomForestTopK:
    """
    The from-scratch RandomForest using only its top k features (step 1's feature selection).

    The ranking is redone on whatever data fit() gets, so it never sees
    validation rows. k=3 was the most common choice in the nested selection.
    """

    def __init__(self, k=3, **rf_kwargs):
        self.k = k
        self.rf_kwargs = rf_kwargs

    def fit(self, X, y):
        self.cols_ = list(rf_importance_ranking(X, y).index[:self.k])
        self.model_ = RandomForestModel(**self.rf_kwargs).fit(X[self.cols_], y)
        return self

    def predict(self, X):
        return self.model_.predict(X[self.cols_])

    def predict_proba(self, X):
        return self.model_.predict_proba(X[self.cols_])


BASE_MODELS = {
    "gradient_boosting": lambda: GradientBoostingModel(),
    "random_forest": lambda: RandomForestModel(n_estimators=100, random_state=SEED),
    "random_forest_top3": lambda: RandomForestTopK(k=3, n_estimators=100, random_state=SEED),
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "knn": lambda: KNeighborsClassifier(n_neighbors=15),
}

# which base models go into each stack. "stack_fs" swaps in the
# feature-selected forest to see if step 1 carries over into stacking
STACKS = {
    "stack": ["gradient_boosting", "random_forest", "logistic_regression", "knn"],
    "stack_fs": ["gradient_boosting", "random_forest_top3", "logistic_regression", "knn"],
}


# -------------------------
# helpers
# -------------------------
def best_threshold(y_true, scores):
    """
    Return the cutoff in THRESHOLDS that gives the highest F1.

    Only ever called on training data (out-of-fold predictions), never on
    the validation fold being scored.
    """
    f1s = [f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(f1s))])


def out_of_fold_scores(make_model, X, y, n_inner=5):
    """
    At-risk probabilities for every row of X, each from a model that didn't train on that row.

    Splits X into n_inner folds, trains on all but one fold, predicts the
    held-out fold, and repeats so every row gets exactly one prediction.
    """
    scores = np.zeros(len(y))
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=SEED)
    for tr, va in inner_cv.split(np.zeros(len(y)), y):
        model = make_model().fit(X.iloc[tr], y[tr])
        scores[va] = model.predict_proba(X.iloc[va])[:, 1]
    return scores


# -------------------------
# one outer fold
# -------------------------
def _run_fold(fold, train_idx, val_idx, X_raw, y, base_models, stacks):
    """
    Build every base model, average and stack for one outer fold and score them.

    Returns (rows, weights): rows has one entry per method with all the
    metrics, weights has the meta model's coefficient for each base model.
    """
    rows, weights = [], []

    def record(name, y_score, threshold):
        y_pred = (y_score >= threshold).astype(int)
        rows.append({"fold": fold, "method": name, "threshold": threshold,
                     **score_predictions(y[val_idx], y_pred, y_score)})

    with threadpool_limits(limits=1):
        pre = make_preprocessor()
        X_train = pre.fit_transform(X_raw.iloc[train_idx])
        X_val = pre.transform(X_raw.iloc[val_idx])
        y_train = y[train_idx]

        # base model predictions: out-of-fold on the training rows (for the meta model
        # and cutoff tuning), and from a model fit on all training rows for validation
        oof, val = {}, {}
        for name, make_model in base_models.items():
            oof[name] = out_of_fold_scores(make_model, X_train, y_train)
            val[name] = make_model().fit(X_train, y_train).predict_proba(X_val)[:, 1]

            record(f"{name}@0.5", val[name], 0.5)
            record(f"{name}@tuned", val[name], best_threshold(y_train, oof[name]))

        for stack_name, members in stacks.items():
            oof_matrix = np.column_stack([oof[m] for m in members])
            val_matrix = np.column_stack([val[m] for m in members])

            # simple average: no learning, every base model gets an equal say
            avg_name = stack_name.replace("stack", "average")
            avg_oof, avg_val = oof_matrix.mean(axis=1), val_matrix.mean(axis=1)
            record(f"{avg_name}@0.5", avg_val, 0.5)
            record(f"{avg_name}@tuned", avg_val, best_threshold(y_train, avg_oof))

            # stacking: the meta model learns how much to trust each base model
            meta = LogisticRegression(max_iter=1000).fit(oof_matrix, y_train)
            stack_val = meta.predict_proba(val_matrix)[:, 1]
            # tune the cutoff on out-of-fold meta predictions so the meta model's
            # own fit doesn't make the training scores look better than they are
            meta_oof = cross_val_predict(
                LogisticRegression(max_iter=1000), oof_matrix, y_train,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), method="predict_proba",
            )[:, 1]
            record(f"{stack_name}@0.5", stack_val, 0.5)
            record(f"{stack_name}@tuned", stack_val, best_threshold(y_train, meta_oof))

            weights.append({"fold": fold, "stack": stack_name, "intercept": meta.intercept_[0],
                            **dict(zip(members, meta.coef_[0]))})
    return rows, weights


def stacking_cv(X_raw, y, splits, base_models=BASE_MODELS, stacks=STACKS, n_jobs=-1):
    """
    Run stacking on every outer fold.

    Returns:
        fold_results: dict of {method name: per-fold DataFrame}, in the same
            format as cross_validate, so it works with summarize and
            paired_comparison. method names look like "stack@tuned" or
            "random_forest@0.5" (the part after @ is how the cutoff was set)
        weights: DataFrame of meta model coefficients per fold
    """
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(fold, tr, va, X_raw, y, base_models, stacks)
        for fold, (tr, va) in enumerate(splits)
    )
    rows = pd.DataFrame([r for fold_rows, _ in results for r in fold_rows])
    weights = pd.DataFrame([w for _, fold_weights in results for w in fold_weights])
    # keep methods in the order they were first recorded, so tables read base -> average -> stack
    order = list(dict.fromkeys(rows["method"]))
    fold_results = {
        m: rows[rows["method"] == m].drop(columns="method").reset_index(drop=True) for m in order
    }
    return fold_results, weights
