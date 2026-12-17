"""
Scope item 3: online learning (2 points, textbook section 19.8.6).

In the real world students don't arrive all at once. A school would train a
model on past students, then keep getting new students over time. Online
learning is about updating as new data comes in instead of training once.

The simulation:
- the students are put in some order (a "stream")
- the first 30% are the starting data every model trains on
- the rest arrive in batches of 20. for each batch every method predicts
  first, then sees the true labels and gets to update (test-then-train),
  so every prediction is on a student the method hasn't seen yet

Two stream orders:
- random: students in shuffled order. tests whether more data over time helps
- school drift: all GP students first, then the MS students. the starting
  data has no MS students at all, so this tests adapting to a new group

Methods:
- static: trained on the starting data, then frozen (phase 1 as deployed)
- retrain: retrained from scratch on everything seen so far, after each batch
- online logistic regression: a true online learner that takes one small
  gradient step pass per batch instead of retraining
- weighted majority (the textbook algorithm): treats every model above as an
  "expert". each expert starts with weight 1, and every time an expert gets a
  student wrong its weight is multiplied by beta (0.5). the prediction is the
  weighted vote. the textbook guarantees it never makes many more mistakes
  than the best expert, without knowing in advance which expert that is
"""

import math

import matplotlib

# draw to files only, no pop-up windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from phase2.evaluation import (
    SEED,
    GradientBoostingModel,
    RandomForestModel,
    make_preprocessor,
    score_predictions,
)
from phase2.stacking import best_threshold, out_of_fold_scores

BASE_FRAC = 0.3
BATCH_SIZE = 20
BETA = 0.5
N_STREAMS = 10


# -------------------------
# streams
# -------------------------
def make_stream(df, order, seed):
    """
    Return the row indices of df in the order students arrive.

    order is "random" (shuffled) or "school_drift" (GP students first, then
    MS students, each group shuffled).
    """
    rng = np.random.default_rng(seed)
    if order == "random":
        return rng.permutation(len(df))
    if order == "school_drift":
        gp = np.flatnonzero(df["school"].to_numpy() == "GP")
        ms = np.flatnonzero(df["school"].to_numpy() == "MS")
        return np.concatenate([rng.permutation(gp), rng.permutation(ms)])
    raise ValueError(f"unknown order: {order}")


# -------------------------
# experts
# -------------------------
# every expert has the same interface:
#   fit(X_raw, y): train on the starting data and pick a decision cutoff
#   scores(X_raw): at-risk probabilities for new students
#   update(X_seen, y_seen, X_batch, y_batch): learn from a batch once its labels are known

class OnlineLogistic:
    """
    Logistic regression trained by stochastic gradient descent, so it can
    keep learning one batch at a time with partial_fit.
    """

    def __init__(self, epochs=20):
        self.epochs = epochs

    def fit(self, X, y):
        # alpha is a small penalty on large weights so a single batch can't swing the model too far
        self.model_ = SGDClassifier(loss="log_loss", alpha=1e-3, random_state=SEED)
        for _ in range(self.epochs):
            self.model_.partial_fit(X, y, classes=[0, 1])
        return self

    def partial_fit(self, X, y):
        self.model_.partial_fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class Expert:
    """
    Wraps a model with its own preprocessing and decision cutoff.

    mode decides what happens when a new batch is revealed:
        "static":  nothing, the model stays as it was trained on the starting data
        "retrain": refit preprocessing, model and cutoff on every student seen so far
        "online":  one partial_fit pass on just the new batch (preprocessing and cutoff stay fixed)
    """

    def __init__(self, make_model, mode):
        self.make_model = make_model
        self.mode = mode

    def _fit_all(self, X_raw, y):
        self.pre_ = make_preprocessor()
        X = self.pre_.fit_transform(X_raw)
        self.model_ = self.make_model().fit(X, y)
        return X

    def _pick_threshold(self, X, y):
        self.threshold_ = best_threshold(y, out_of_fold_scores(self.make_model, X, y))

    def fit(self, X_raw, y):
        self._pick_threshold(self._fit_all(X_raw, y), y)
        return self

    def scores(self, X_raw):
        return self.model_.predict_proba(self.pre_.transform(X_raw))[:, 1]

    def predict(self, X_raw):
        return (self.scores(X_raw) >= self.threshold_).astype(int)

    def update(self, X_seen, y_seen, X_batch, y_batch):
        if self.mode == "retrain":
            # re-pick the cutoff too. a model trained on more students gives differently
            # scaled probabilities, so the old cutoff would slowly go stale
            self._pick_threshold(self._fit_all(X_seen, y_seen), y_seen)
        elif self.mode == "online":
            self.model_.partial_fit(self.pre_.transform(X_batch), y_batch)


EXPERTS = {
    "static_gb": lambda: Expert(lambda: GradientBoostingModel(), "static"),
    "static_rf": lambda: Expert(lambda: RandomForestModel(n_estimators=100, random_state=SEED), "static"),
    "static_lr": lambda: Expert(lambda: LogisticRegression(max_iter=1000), "static"),
    "retrain_gb": lambda: Expert(lambda: GradientBoostingModel(), "retrain"),
    "retrain_rf": lambda: Expert(lambda: RandomForestModel(n_estimators=100, random_state=SEED), "retrain"),
    "retrain_lr": lambda: Expert(lambda: LogisticRegression(max_iter=1000), "retrain"),
    "online_lr": lambda: Expert(lambda: OnlineLogistic(), "online"),
}


# -------------------------
# weighted majority
# -------------------------
class WeightedMajority:
    """
    The weighted majority algorithm over a fixed set of experts.

    Predicts "at risk" if the experts voting yes hold more total weight than
    the ones voting no. After the labels come in, every expert that was wrong
    on a student has its weight multiplied by beta, once per mistake.
    The score used for ROC-AUC is the weight-averaged expert probability.

    miss_cost: how many mistakes a missed at-risk student counts as.
        1 is the textbook algorithm. with 1, the cheapest way to make few
        mistakes is to flag almost nobody (only 33% are at risk), so it ends
        up trusting the most cautious expert. 2 makes "flag everyone" and
        "flag no one" cost about the same, so neither trivial strategy wins
        by default
    """

    def __init__(self, names, beta=BETA, miss_cost=1):
        self.names = list(names)
        self.beta = beta
        self.miss_cost = miss_cost
        self.weights = np.ones(len(self.names))

    def predict(self, expert_preds, expert_scores):
        """expert_preds and expert_scores are (n_experts, n_students) arrays."""
        w = self.weights / self.weights.sum()
        votes_yes = w @ expert_preds
        return (votes_yes > 0.5).astype(int), w @ expert_scores

    def update(self, expert_preds, y_true):
        false_alarms = ((expert_preds == 1) & (y_true == 0)).sum(axis=1)
        misses = ((expert_preds == 0) & (y_true == 1)).sum(axis=1)
        self.weights = self.weights * self.beta ** (false_alarms + self.miss_cost * misses)
        # rescale so the weights don't shrink toward zero over a long stream (only ratios matter)
        self.weights = self.weights / self.weights.max()


def mistake_bound(best_expert_mistakes, n_experts, beta=BETA):
    """
    The textbook's worst-case limit on weighted majority's mistakes:
        M <= (m * ln(1/beta) + ln(n)) / ln(2 / (1 + beta))
    where m is the best expert's mistakes and n is the number of experts.
    With beta = 0.5 that's about 2.41 * (m + log2(n)).
    """
    return (best_expert_mistakes * math.log(1 / beta) + math.log(n_experts)) / math.log(2 / (1 + beta))


# -------------------------
# running one stream
# -------------------------
def run_stream(X_raw, y, stream, experts=EXPERTS, base_frac=BASE_FRAC, batch_size=BATCH_SIZE, beta=BETA):
    """
    Play one stream through every method.

    Returns a dict with, for every method, the predictions it made on each
    streamed student (in arrival order), plus the weighted majority weights
    after every batch.
    """
    n_base = int(round(base_frac * len(stream)))
    base, rest = stream[:n_base], stream[n_base:]

    fitted = {name: make().fit(X_raw.iloc[base], y[base]) for name, make in experts.items()}
    names = list(fitted)
    wms = {
        "weighted_majority": WeightedMajority(names, beta=beta),
        "weighted_majority_cost": WeightedMajority(names, beta=beta, miss_cost=2),
    }

    preds = {name: [] for name in names + list(wms)}
    scores = {name: [] for name in preds}
    weight_history = []

    def log_weights(batch_no):
        for wm_name, wm in wms.items():
            weight_history.append({"variant": wm_name, "batch": batch_no,
                                   **dict(zip(names, wm.weights / wm.weights.sum()))})

    log_weights(0)

    for start in range(0, len(rest), batch_size):
        batch = rest[start:start + batch_size]
        X_batch, y_batch = X_raw.iloc[batch], y[batch]

        # 1) everyone predicts before seeing the labels
        e_scores = np.array([fitted[n].scores(X_batch) for n in names])
        e_preds = np.array([(s >= fitted[n].threshold_).astype(int) for n, s in zip(names, e_scores)])
        for i, n in enumerate(names):
            preds[n].append(e_preds[i])
            scores[n].append(e_scores[i])
        for wm_name, wm in wms.items():
            wm_pred, wm_score = wm.predict(e_preds, e_scores)
            preds[wm_name].append(wm_pred)
            scores[wm_name].append(wm_score)

        # 2) labels are revealed and everyone learns from them
        for wm in wms.values():
            wm.update(e_preds, y_batch)
        seen = stream[:n_base + start + len(batch)]
        for model in fitted.values():
            model.update(X_raw.iloc[seen], y[seen], X_batch, y_batch)
        log_weights(start // batch_size + 1)

    return {
        "streamed": rest,
        "preds": {n: np.concatenate(v) for n, v in preds.items()},
        "scores": {n: np.concatenate(v) for n, v in scores.items()},
        "weights": pd.DataFrame(weight_history),
    }


def _summarize_stream(order, seed, X_raw, y, df):
    """Run one stream and turn it into metric rows, a mistake curve and weight history."""
    with threadpool_limits(limits=1):
        stream = make_stream(df, order, seed)
        out = run_stream(X_raw, y, stream)

    y_true = y[out["streamed"]]
    is_ms = df["school"].to_numpy()[out["streamed"]] == "MS"
    rows, curves = [], []
    for name in out["preds"]:
        p, s = out["preds"][name], out["scores"][name]
        mistakes = (p != y_true).astype(int)
        row = {"order": order, "stream": seed, "method": name, "mistakes": int(mistakes.sum()),
               **score_predictions(y_true, p, s)}
        # in the drift order, how each method does on the never-before-seen school
        if order == "school_drift":
            row["ms_f1"] = score_predictions(y_true[is_ms], p[is_ms], s[is_ms])["f1"]
            row["ms_roc_auc"] = score_predictions(y_true[is_ms], p[is_ms], s[is_ms])["roc_auc"]
        rows.append(row)
        n_seen = np.arange(1, len(mistakes) + 1)
        curves.append(pd.DataFrame({
            "order": order, "stream": seed, "method": name, "n_seen": n_seen,
            "cum_error_rate": np.cumsum(mistakes) / n_seen,
            "cum_roc_auc": [_auc_or_nan(y_true[:n], s[:n]) for n in n_seen],
        }))
    weights = out["weights"].assign(order=order, stream=seed)
    return rows, pd.concat(curves), weights


def _auc_or_nan(y_true, scores):
    """ROC-AUC, or nan if only one class has shown up so far (auc needs both)."""
    return roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else np.nan


def online_experiments(X_raw, y, df, orders=("random", "school_drift"), n_streams=N_STREAMS, n_jobs=-1):
    """
    Run n_streams streams for each order (each with a different shuffle).

    Returns (results, curves, weights):
        results: one row per order / stream / method with all the metrics
        curves: cumulative error rate after each streamed student
        weights: weighted majority's expert weights after each batch
    """
    jobs = [(order, SEED + i) for order in orders for i in range(n_streams)]
    out = Parallel(n_jobs=n_jobs)(delayed(_summarize_stream)(o, s, X_raw, y, df) for o, s in jobs)
    results = pd.DataFrame([r for rows, _, _ in out for r in rows])
    curves = pd.concat([c for _, c, _ in out], ignore_index=True)
    weights = pd.concat([w for _, _, w in out], ignore_index=True)
    return results, curves, weights


def regret_table(results):
    """
    For every stream: weighted majority's mistakes, the best expert's mistakes
    (in hindsight), the difference (regret), and the textbook bound.
    """
    rows = []
    experts = [m for m in results["method"].unique() if not m.startswith("weighted_majority")]
    for (order, stream), g in results.groupby(["order", "stream"]):
        g = g.set_index("method")
        best = g.loc[experts, "mistakes"].idxmin()
        m_best = int(g.loc[best, "mistakes"])
        m_wm = int(g.loc["weighted_majority", "mistakes"])
        rows.append({"order": order, "stream": stream, "best_expert": best, "best_mistakes": m_best,
                     "wm_mistakes": m_wm, "regret": m_wm - m_best,
                     "bound": mistake_bound(m_best, len(experts))})
    return pd.DataFrame(rows)


# -------------------------
# plots
# -------------------------
PLOT_METHODS = {
    "static_gb": {"color": "#257de0", "label": "static GB (phase 1, frozen)"},
    "retrain_gb": {"color": "#f47230", "label": "retrained GB"},
    "online_lr": {"color": "#00b894", "label": "online logistic regression"},
    "weighted_majority": {"color": "#f2a600", "label": "weighted majority"},
    "weighted_majority_cost": {"color": "#ee7fac", "label": "weighted majority (miss = 2)"},
}
CURVE_LABELS = {"cum_error_rate": "cumulative error rate", "cum_roc_auc": "cumulative ROC-AUC"}
ORDER_LABELS = {"random": "Random order", "school_drift": "School drift (GP first, then MS)"}


def plot_curves(curves, metric, path, drift_start=None, skip_first=40):
    """
    Save a cumulative metric ("cum_error_rate" or "cum_roc_auc") vs students
    seen, one panel per stream order, averaged over the streams. The first
    few students are skipped because a score over a handful of students is just noise.

    drift_start: how many streamed students arrive before the first MS
    student in the drift order. a dotted line marks it if given.
    """
    orders = [o for o in ORDER_LABELS if o in set(curves["order"])]
    fig, axes = plt.subplots(1, len(orders), figsize=(11, 4.6), sharey=True, squeeze=False)
    for ax, order in zip(axes[0], orders):
        sub = curves[(curves["order"] == order) & (curves["n_seen"] > skip_first)]
        for method, style in PLOT_METHODS.items():
            line = sub[sub["method"] == method].groupby("n_seen")[metric].mean()
            ax.plot(line.index, line.values, color=style["color"], linewidth=2, label=style["label"])
        if order == "school_drift" and drift_start is not None:
            # mark where the ms students start arriving (same point in every drift stream)
            ax.axvline(drift_start, color="#999999", linestyle=":", linewidth=1)
            ax.annotate("MS students start", (drift_start, 0.98), xycoords=("data", "axes fraction"),
                        xytext=(-4, 0), textcoords="offset points", ha="right", va="top",
                        fontsize=8, color="#666666")
        ax.set_title(ORDER_LABELS[order], fontsize=11, color="#191919")
        ax.set_xlabel("streamed students seen", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0][0].set_ylabel(f"{CURVE_LABELS[metric]} (mean of {curves['stream'].nunique()} streams)",
                          fontsize=9, color="#666666")
    # one shared legend under both panels so it never covers a line
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.suptitle(f"Online learning: {CURVE_LABELS[metric]} over the stream", fontsize=13, color="#191919")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
