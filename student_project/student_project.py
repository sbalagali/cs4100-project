# student_project/student_project.py
"""
Phase 1: predict which students are at risk of failing (final grade G3 < 10).

What's in here:
- Loading the student dataset
- Quick stats and preprocessing
- A Gradient Boosting model wrapped in a sklearn Pipeline
- A Random Forest written from scratch (no sklearn trees)
- evaluate_models(), which scores both models with F1 and ROC-AUC

Nothing heavy runs on import, so it's safe to import this module anywhere.
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]
TARGET = "at_risk"


# -------------------------
# section A: data loading
# -------------------------
def _read_csv_any_sep(path):
    """Read a CSV that uses either ',' or ';' as the separator (the full UCI file uses ';')."""
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    # guess the separator by whichever shows up more in the header
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(path, sep=sep)


def load_data(path=None):
    """
    Load the student dataset as a DataFrame.

    If you pass a path, that file is loaded. Otherwise it looks for these files,
    in order, in both the current folder and the repo root:
        student-mat-mini.csv
        datasets/student-mat-mini.csv
        datasets/student-mat.csv
        student-mat.csv

    Works with both comma and semicolon separated files.
    """
    if path is not None:
        return _read_csv_any_sep(Path(path))

    candidates = [
        "student-mat-mini.csv",
        os.path.join("datasets", "student-mat-mini.csv"),
        os.path.join("datasets", "student-mat.csv"),
        "student-mat.csv",
    ]
    for rel in candidates:
        for base in (Path.cwd(), ROOT_DIR):
            full = base / rel
            if full.is_file():
                return _read_csv_any_sep(full)
    raise FileNotFoundError(
        "Could not find student-mat-mini.csv or student-mat.csv in the repo root or datasets/."
    )


# -------------------------
# section A: stats and preprocessing
# -------------------------
def summary_stats():
    """Return the mean final grade and median absences as {"mean_G3": ..., "median_absences": ...}."""
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """Return a correlation table for all the numeric columns."""
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Turn the raw data into an all-numeric DataFrame that's ready for modeling.

    Steps:
    1. Make the label: at_risk = 1 if G3 < 10, else 0. This happens first,
       on the raw data, so nothing later can change it.
    2. Drop the grade columns (G1, G2, G3). They give away the answer, so
       keeping them would be cheating (data leakage).
    3. Fill in missing values instead of dropping rows, so every row still
       lines up with its label. Numbers get the median, text gets the most
       common value.
    4. One-hot encode text columns. A yes/no column becomes a single 0/1 column.
    5. Scale every feature to the range [0, 1].

    The returned DataFrame has all the features plus the at_risk column.
    The input df is not changed.
    """
    df = df.copy()

    # 1) make the label from raw G3 before anything else touches the data
    y = (df["G3"] < 10).astype(int)

    # 2) drop the grade columns (and any old at_risk column) so they can't leak into the features
    X = df.drop(columns=[c for c in GRADE_COLS + [TARGET] if c in df.columns])

    # 3) fill in missing values
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in num_cols:
        if X[c].isnull().any():
            median = X[c].median()
            # fall back to 0 if the whole column is empty
            X[c] = X[c].fillna(0 if pd.isna(median) else median)
    for c in cat_cols:
        if X[c].isnull().any():
            mode = X[c].mode(dropna=True)
            X[c] = X[c].fillna(mode.iloc[0] if len(mode) else "missing")

    # 4) one-hot encode text columns. drop_first keeps one column per yes/no feature
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)

    # 5) min-max scale to [0, 1]
    X = X.astype(float)
    mins, maxs = X.min(), X.max()
    # a column with one value has range 0, so divide by 1 instead and it ends up all 0s
    ranges = (maxs - mins).replace(0, 1.0)
    X = ((X - mins) / ranges).clip(0.0, 1.0)

    X[TARGET] = y.values
    return X


# -------------------------
# section B: gradient boosting pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Train a Gradient Boosting model and return the fitted sklearn Pipeline.

    The pipeline has two steps:
        "preprocessor": fills missing values, scales numbers to [0, 1],
                        and one-hot encodes any text columns
        "classifier":   GradientBoostingClassifier

    Because it does its own preprocessing, you can pass in raw data or data
    that already went through preprocess_data. It only learns from the
    training data you give it, so call predict / predict_proba on new data
    to evaluate.
    """
    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline requires X_train and y_train")

    X_train = pd.DataFrame(X_train)
    y_train = np.asarray(y_train).ravel()

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # ignore categories that show up in new data but weren't seen during training
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    # pick columns by dtype so this works whether or not text columns are present
    preprocessor = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        )),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# section C: random forest (from scratch)
# -------------------------
def _gini(counts):
    """
    Gini impurity: how mixed the classes are, given a count per class.

    0 means every sample is the same class. Higher means more mixed.
    """
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


class DecisionTree:
    """
    A binary decision tree for classification, built from scratch.

    At each node it picks the feature and threshold that best separate the
    classes (lowest Gini impurity), then splits again on each side until it
    hits a stopping rule.
    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=None,
                 class_weight=None):
        """
        Args:
            max_depth: how deep the tree can grow. None means no limit.
            min_samples_split: a node needs at least this many samples to split.
            max_features: how many randomly chosen features to try at each split.
                None means try them all. RandomForest sets this to add randomness.
            random_state: seed for picking features, so results are repeatable.
            class_weight: how much each class counts.
                None: every class counts the same.
                "balanced": rarer classes count more, so the tree doesn't just
                    ignore the small at-risk group.
                dict like {0: 1.0, 1: 3.0}: set the weights yourself.

        After fitting, self.tree holds the tree as nested dicts:
            leaf:  {"leaf": True, "value": label, "proba": class probabilities}
            split: {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}
        A row goes left if row[feature] <= threshold, otherwise right.
        """
        self.class_weight = class_weight
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None

    # ----- training -----
    def fit(self, X, y):
        """Build the tree from features X and labels y. Returns self."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        # work with labels as 0..k-1 internally and map back with self.classes_
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_ = X.shape[1]
        self._w = self._class_weights(y_idx)
        self._rng = np.random.default_rng(self.random_state)
        self.tree = self._build(X, y_idx, depth=0)
        return self

    def _class_weights(self, y_idx):
        """Return one weight per class, based on self.class_weight."""
        n_classes = len(self.classes_)
        if self.class_weight is None:
            return np.ones(n_classes)
        if self.class_weight == "balanced":
            counts = np.bincount(y_idx, minlength=n_classes).astype(float)
            # same formula sklearn uses: n_samples / (n_classes * count of that class)
            return len(y_idx) / (n_classes * np.maximum(counts, 1.0))
        return np.array([float(self.class_weight.get(c, 1.0)) for c in self.classes_])

    def _leaf(self, y_idx):
        """Make a leaf that predicts the class with the highest weighted count."""
        counts = np.bincount(y_idx, minlength=len(self.classes_)) * self._w
        return {
            "leaf": True,
            "value": self.classes_[int(np.argmax(counts))],
            "proba": counts / counts.sum(),
        }

    def _best_split(self, X, y_idx):
        """
        Find the best (feature, threshold) to split on.

        Tries every possible threshold for each candidate feature and keeps
        the one that lowers Gini impurity the most. Returns (None, None) if
        no split is possible (e.g. every feature has a single value).
        """
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        parent_counts = np.bincount(y_idx, minlength=n_classes) * self._w
        parent_gini = _gini(parent_counts)
        # start at -inf so any valid split is accepted, even one with zero gain (same as sklearn)
        best_gain, best_feat, best_thr = -np.inf, None, None

        # pick which features to try. a random subset if max_features is set
        if self.max_features is None or self.max_features >= n_features:
            features = np.arange(n_features)
        else:
            features = self._rng.choice(n_features, size=self.max_features, replace=False)

        total_w = parent_counts.sum()
        for j in features:
            # sort by this feature so each split point is just "first k rows go left"
            order = np.argsort(X[:, j], kind="mergesort")
            xs, ys = X[order, j], y_idx[order]

            # you can only split between two different values
            valid = xs[1:] > xs[:-1]
            if not np.any(valid):
                continue

            # running class counts give the left side's counts at every split point at once
            onehot = np.zeros((n_samples, n_classes))
            onehot[np.arange(n_samples), ys] = self._w[ys]
            left_counts = np.cumsum(onehot, axis=0)[:-1]
            right_counts = parent_counts - left_counts
            n_left = left_counts.sum(axis=1)
            n_right = right_counts.sum(axis=1)

            gini_left = 1.0 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            gini_right = 1.0 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
            # impurity after the split, weighted by how big each side is
            weighted = (n_left * gini_left + n_right * gini_right) / total_w
            gains = np.where(valid, parent_gini - weighted, -np.inf)

            k = int(np.argmax(gains))
            if gains[k] > best_gain:
                best_gain = gains[k]
                best_feat = int(j)
                # put the threshold halfway between the two values
                best_thr = (xs[k] + xs[k + 1]) / 2.0

        return best_feat, best_thr

    def _build(self, X, y_idx, depth):
        """Recursively grow the tree and return the root node."""
        # stop and make a leaf if the node is pure, too small, or too deep
        if (
            len(np.unique(y_idx)) == 1
            or len(y_idx) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return self._leaf(y_idx)

        feat, thr = self._best_split(X, y_idx)
        if feat is None:  # no way to split this node
            return self._leaf(y_idx)

        mask = X[:, feat] <= thr
        return {
            "leaf": False,
            "feature": feat,
            "threshold": thr,
            "left": self._build(X[mask], y_idx[mask], depth + 1),  # recursive split
            "right": self._build(X[~mask], y_idx[~mask], depth + 1),
        }

    # ----- inference -----
    def _traverse(self, x):
        """Walk one row down the tree and return the leaf it lands in."""
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict(self, X):
        """Return a predicted label for each row of X."""
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predict")
        X = np.asarray(X, dtype=float)
        return np.array([self._traverse(x)["value"] for x in X])

    def predict_proba(self, X):
        """Return class probabilities for each row of X (columns follow self.classes_)."""
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predict_proba")
        X = np.asarray(X, dtype=float)
        return np.vstack([self._traverse(x)["proba"] for x in X])


class RandomForest:
    """
    A Random Forest built from our DecisionTree class.

    Each tree trains on a random sample of rows (drawn with replacement) and
    only looks at a random subset of features at each split. To predict, every
    tree votes and the most common answer wins.
    """

    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features="sqrt", class_weight="balanced"):
        """
        Args:
            n_estimators: number of trees.
            max_depth: max depth of each tree. None means no limit.
            sample_size: rows in each tree's bootstrap sample. None means len(X).
            random_state: seed so results are repeatable.
            max_features: features to try at each split.
                "sqrt" or "log2": that function of the feature count.
                float like 0.5: that fraction of the features.
                int: exactly that many.
                None: all of them.
            class_weight: passed to each tree. "balanced" by default since
                at-risk students are the smaller group.

        After fit, self.trees holds the trained trees.
        """
        self.class_weight = class_weight
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.trees = []

    def _n_features_per_split(self, n_features):
        """Turn the max_features setting into an actual number (always at least 1)."""
        mf = self.max_features
        if mf is None:
            return None
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        return max(1, min(int(mf), n_features))

    def fit(self, X, y):
        """Train n_estimators trees, each on its own bootstrap sample. Returns self."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        n = len(X)
        size = n if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)
        k = self._n_features_per_split(X.shape[1])

        self.classes_ = np.unique(y)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=size)  # bootstrap: sample rows with replacement
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=k,
                class_weight=self.class_weight,
                # give each tree its own seed so they pick different features
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Return one label per row of X, picked by majority vote across the trees."""
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predict")
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])  # shape (n_trees, n_samples)
        # majority vote for each row
        return np.array(
            [Counter(all_preds[:, i]).most_common(1)[0][0] for i in range(X.shape[0])]
        )

    def predict_proba(self, X):
        """
        Return the share of trees that voted for each class, for each row of X.

        Columns follow self.classes_, so [:, 1] is the at-risk probability.
        Needed for ROC-AUC.
        """
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predict_proba")
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.column_stack([(all_preds == c).mean(axis=0) for c in self.classes_])


# -------------------------
# section D: evaluation
# -------------------------
def evaluate_models(df=None, test_size=0.3, random_state=42, n_trees=100):
    """
    Score both models on a validation split and return their F1 and ROC-AUC.

    It preprocesses the data, then makes a stratified train/validation split
    (same class balance on both sides). Each model trains on the train part
    and is scored on the validation part only, so these are not training scores.

    A dummy baseline that always guesses the most common class is included
    too. A useful model should clearly beat it.

    Args:
        df: raw data to use. None means load the default dataset.
        test_size: fraction of rows held out for validation.
        random_state: seed for the split and the models.
        n_trees: number of trees in the Random Forest.

    Returns a dict like:
        {"dummy": {"f1": ..., "roc_auc": ...},
         "gradient_boosting": {"f1": ..., "roc_auc": ...},
         "random_forest": {"f1": ..., "roc_auc": ...}}
    """
    if df is None:
        df = load_data()
    processed = preprocess_data(df)
    X = processed.drop(columns=[TARGET])
    y = processed[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    results = {}

    # dummy baseline: always guess the most common class from the training data
    majority = int(y_train.mode().iloc[0])
    dummy_preds = np.full(len(y_val), majority)
    # every row gets the same score, so it can't rank anyone and its auc is 0.5
    dummy_scores = np.full(len(y_val), float(majority))
    results["dummy"] = {
        "f1": float(f1_score(y_val, dummy_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, dummy_scores)),
    }

    gb = train_gb_pipeline(X_train, y_train)
    results["gradient_boosting"] = {
        "f1": float(f1_score(y_val, gb.predict(X_val), zero_division=0)),
        # auc needs the at-risk probability, not just the 0/1 prediction
        "roc_auc": float(roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1])),
    }

    rf = RandomForest(n_estimators=n_trees, random_state=random_state)
    rf.fit(X_train.values, y_train.values)
    results["random_forest"] = {
        "f1": float(f1_score(y_val, rf.predict(X_val.values), zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, rf.predict_proba(X_val.values)[:, 1])),
    }

    return results


if __name__ == "__main__":
    # run with: python student_project/student_project.py
    for name, path in [("mini", "datasets/student-mat-mini.csv"), ("full", "datasets/student-mat.csv")]:
        print(f"{name} dataset:")
        for model, scores in evaluate_models(load_data(ROOT_DIR / path)).items():
            print(f"  {model:<18} F1 = {scores['f1']:.3f}   ROC-AUC = {scores['roc_auc']:.3f}")
