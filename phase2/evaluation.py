"""
Shared evaluation setup for every phase 2 experiment.

The idea: every model gets scored the exact same way so we can tell whether
an extension actually helps.

- Always the full dataset (student-mat.csv), as phase 2 requires
- Repeated stratified k-fold cross-validation (5 folds x 5 repeats by default),
  which gives a mean and spread instead of one noisy split
- Preprocessing is fit on the training folds only, so nothing about the
  validation rows leaks into training (phase 1's preprocess_data scaled
  using every row)
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from threadpoolctl import threadpool_limits

from student_project.student_project import (
    GRADE_COLS,
    ROOT_DIR,
    RandomForest,
    load_data,
    train_gb_pipeline,
)

FULL_DATA_PATH = ROOT_DIR / "datasets" / "student-mat.csv"
RESULTS_DIR = ROOT_DIR / "results"
SEED = 42

# the encoder is set to handle_unknown="ignore" on purpose: a category never seen in training
# (e.g. the MS school in the online drift stream) becomes all zeros. no need to warn every time
warnings.filterwarnings("ignore", message="Found unknown categories")


# -------------------------
# data
# -------------------------
def load_full_data():
    """Load the full UCI dataset (395 students)."""
    return load_data(FULL_DATA_PATH)


def split_features_target(df):
    """
    Split raw data into features X and label y, without any scaling or encoding.

    y is at_risk = 1 if G3 < 10, else 0 (same rule as phase 1). The grade
    columns G1, G2, G3 are dropped from X so they can't leak the answer.
    """
    y = (df["G3"] < 10).astype(int).to_numpy()
    X = df.drop(columns=[c for c in GRADE_COLS + ["at_risk"] if c in df.columns])
    return X, y


def make_preprocessor():
    """
    Build an unfitted preprocessor: fill missing values, one-hot encode text
    columns and scale numbers to [0, 1].

    Call fit_transform on training rows and transform on validation rows.
    The output is a DataFrame with readable column names (e.g. "sex_M"),
    which feature selection needs later.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # yes/no columns become a single 0/1 column, like drop_first did in phase 1
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        # keep names like "sex_M" instead of "cat__sex_M"
        verbose_feature_names_out=False,
    )
    return pre.set_output(transform="pandas")


# -------------------------
# models
# -------------------------
# every model here has the same small interface: fit(X, y), predict(X) and
# predict_proba(X), where X is a preprocessed DataFrame. that way the
# cross-validation code doesn't care which model it's running

class MajorityClass:
    """Dummy baseline: always predicts the most common class from training."""

    def fit(self, X, y):
        self.majority_ = int(np.bincount(y).argmax())
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)

    def predict_proba(self, X):
        # same score for every row, so it can't rank anyone (auc is 0.5)
        p1 = float(self.majority_)
        return np.column_stack([np.full(len(X), 1 - p1), np.full(len(X), p1)])


class FlagEveryone:
    """
    Dummy baseline: flags every student as at risk.

    This scores a surprisingly high F1 (about 0.49 here) because recall is
    perfect, which is a reminder not to judge a model by F1 alone.
    """

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.ones(len(X), dtype=int)

    def predict_proba(self, X):
        # same score for every row, so it can't rank anyone (auc is 0.5)
        return np.column_stack([np.zeros(len(X)), np.ones(len(X))])


class GradientBoostingModel:
    """The phase 1 Gradient Boosting pipeline (train_gb_pipeline)."""

    def fit(self, X, y):
        self.model_ = train_gb_pipeline(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class RandomForestModel:
    """The phase 1 from-scratch RandomForest. Extra keyword args go to RandomForest."""

    def __init__(self, **rf_kwargs):
        self.rf_kwargs = rf_kwargs

    def fit(self, X, y):
        self.model_ = RandomForest(**self.rf_kwargs)
        self.model_.fit(np.asarray(X, dtype=float), y)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))


# -------------------------
# cross-validation
# -------------------------
def score_predictions(y_true, y_pred, y_score):
    """Return a dict of metrics. y_score is the predicted at-risk probability."""
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def cv_splits(y, n_splits=5, n_repeats=5, seed=SEED):
    """
    Return a list of (train_idx, val_idx) pairs from repeated stratified k-fold.

    Building the list once and reusing it means every model is scored on
    exactly the same folds, which makes comparisons fair.
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(rskf.split(np.zeros(len(y)), y))


def _run_fold(fold, train_idx, val_idx, make_model, X_raw, y):
    """Fit and score one fold. Returns a dict of metrics."""
    # each fold runs in its own process, so stop numpy from also starting its own
    # threads. otherwise the processes fight over cores and parallel ends up slower than serial
    with threadpool_limits(limits=1):
        # fit preprocessing on the training rows only
        pre = make_preprocessor()
        X_train = pre.fit_transform(X_raw.iloc[train_idx])
        X_val = pre.transform(X_raw.iloc[val_idx])

        model = make_model().fit(X_train, y[train_idx])
        y_pred = model.predict(X_val)
        y_score = model.predict_proba(X_val)[:, 1]
    return {"fold": fold, **score_predictions(y[val_idx], y_pred, y_score)}


def cross_validate(make_model, X_raw, y, splits, n_jobs=-1):
    """
    Score a model on every fold and return one row of metrics per fold.

    Args:
        make_model: function that returns a fresh, unfitted model, e.g.
            lambda: RandomForestModel(n_estimators=100). a new model is
            made for each fold so nothing carries over between folds.
        X_raw: raw features from split_features_target.
        y: labels as a numpy array.
        splits: list of (train_idx, val_idx) from cv_splits.
        n_jobs: how many folds to run at once. -1 means use every CPU core.
            results are the same either way, it's only faster.
    """
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(fold, train_idx, val_idx, make_model, X_raw, y)
        for fold, (train_idx, val_idx) in enumerate(splits)
    )
    return pd.DataFrame(rows)


def summarize(fold_results):
    """
    Turn per-fold results into a summary table: one row per model, mean and
    standard deviation for each metric.

    fold_results is a dict like {"model name": DataFrame from cross_validate}.
    """
    rows = []
    for name, df in fold_results.items():
        row = {"model": name}
        for metric in ["f1", "roc_auc", "precision", "recall", "accuracy"]:
            row[f"{metric}_mean"] = df[metric].mean()
            row[f"{metric}_std"] = df[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(new, old, metrics=("f1", "roc_auc", "precision", "recall")):
    """
    Compare two models fold by fold. Both must have been scored on the same splits.

    Comparing on the same folds is fairer than comparing averages: some folds
    are just harder than others, and pairing cancels that out. For each metric
    this reports the average difference (new - old), how many folds improved,
    and a Wilcoxon signed-rank p-value (small means the difference is unlikely
    to be luck).

    The p-value is only a rough guide, because repeated cross-validation
    reuses the same students across folds, so the folds aren't fully independent.
    """
    rows = []
    for metric in metrics:
        diff = new[metric].to_numpy() - old[metric].to_numpy()
        # wilcoxon fails if every difference is exactly 0
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append({
            "metric": metric,
            "old_mean": old[metric].mean(),
            "new_mean": new[metric].mean(),
            "mean_diff": diff.mean(),
            "folds_improved": f"{int((diff > 0).sum())}/{len(diff)}",
            "p_value": p,
        })
    return pd.DataFrame(rows)


def comparison_to_markdown(comparison):
    """Format paired_comparison output as a markdown table."""
    lines = [
        "| metric | before | after | change | folds improved | p-value |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in comparison.iterrows():
        lines.append(
            f"| {r['metric']} | {r['old_mean']:.3f} | {r['new_mean']:.3f} | {r['mean_diff']:+.3f} "
            f"| {r['folds_improved']} | {r['p_value']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def to_markdown(summary):
    """Format a summary table as markdown with "mean ± std" cells, ready to paste into the report."""
    metrics = ["f1", "roc_auc", "precision", "recall", "accuracy"]
    header = "| model | " + " | ".join(metrics) + " |"
    divider = "|---" * (len(metrics) + 1) + "|"
    lines = [header, divider]
    for _, row in summary.iterrows():
        cells = [f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}" for m in metrics]
        lines.append(f"| {row['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
