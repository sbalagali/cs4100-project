"""
Run the phase 2 experiments and save the results to results/.

Usage (from the repo root):
    python -m phase2.run_experiments                      # run everything
    python -m phase2.run_experiments feature_selection    # run just one experiment

Every number in the report should come from this script, so anyone can
rerun it from the git commit and get the same results.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd

from phase2.evaluation import (
    RESULTS_DIR,
    SEED,
    FlagEveryone,
    GradientBoostingModel,
    MajorityClass,
    RandomForestModel,
    comparison_to_markdown,
    cross_validate,
    cv_splits,
    load_full_data,
    paired_comparison,
    split_features_target,
    summarize,
    to_markdown,
)
from phase2.feature_selection import (
    feature_selection_cv,
    feature_stability,
    nested_selection_cv,
    plot_by_k,
    summarize_by_k,
)
from phase2.online import BASE_FRAC, online_experiments, plot_curves, regret_table
from phase2.stacking import stacking_cv

# the phase 1 models, set up the same way in every experiment
PHASE1_MODELS = {
    "gradient_boosting": lambda: GradientBoostingModel(),
    "random_forest": lambda: RandomForestModel(n_estimators=100, random_state=SEED),
}


def save_results(name, fold_results):
    """
    Save one experiment's results to results/<name>/.

    Writes per-fold scores (for later comparisons), a summary CSV, and a
    markdown table for the report. Returns the summary table.
    """
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for model_name, df in fold_results.items():
        df.to_csv(out_dir / f"folds_{model_name}.csv", index=False)
    summary = summarize(fold_results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def run_baseline(X_raw, y, splits):
    """Score the phase 1 models (plus a dummy) with the phase 2 evaluation setup."""
    models = {
        "dummy": lambda: MajorityClass(),
        "flag_everyone": lambda: FlagEveryone(),
        **PHASE1_MODELS,
    }
    fold_results = {name: cross_validate(make, X_raw, y, splits) for name, make in models.items()}
    summary = save_results("baseline", fold_results)
    print("baseline (phase 1 models):")
    print(to_markdown(summary))


def run_feature_selection(X_raw, y, splits):
    """Score both phase 1 models with the top k features, for each ranker and k."""
    out_dir = RESULTS_DIR / "feature_selection"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores, rankings = feature_selection_cv(X_raw, y, splits, PHASE1_MODELS)
    scores.to_csv(out_dir / "scores_by_fold.csv", index=False)
    rankings.to_csv(out_dir / "rankings_by_fold.csv", index=False)

    summary = summarize_by_k(scores)
    # flatten ("f1", "mean") style columns to "f1_mean" for the csv
    flat = summary.copy()
    flat.columns = ["_".join(c).rstrip("_") for c in flat.columns]
    flat.to_csv(out_dir / "summary_by_k.csv", index=False)
    plot_by_k(summary, out_dir / "score_vs_k.png")

    stability = feature_stability(rankings)
    stability.to_csv(out_dir / "feature_stability.csv", index=False)

    print("feature selection (mean over folds):")
    print(flat[["ranker", "model", "k", "f1_mean", "roc_auc_mean", "recall_mean"]].round(3).to_string(index=False))
    print("\ntop 10 features by average rank:")
    for ranker, group in stability.groupby("ranker"):
        top = group.head(10)
        print(f"  {ranker}: " + ", ".join(f"{f} ({t:.0%})" for f, t in zip(top["feature"], top["top_frac"])))


def load_baseline_folds(model_name):
    """Load the baseline per-fold scores for one model (run the baseline experiment first)."""
    path = RESULTS_DIR / "baseline" / f"folds_{model_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. run: python -m phase2.run_experiments baseline")
    return pd.read_csv(path)


def run_feature_selection_nested(X_raw, y, splits):
    """
    Feature selection with k picked by inner cross-validation (no peeking at
    the validation folds), compared fold by fold against the baseline.
    """
    fold_results = nested_selection_cv(X_raw, y, splits, PHASE1_MODELS)
    summary = save_results("feature_selection_nested", fold_results)
    out_dir = RESULTS_DIR / "feature_selection_nested"
    print("nested feature selection (RF importance, k chosen by inner ROC-AUC):")
    print(to_markdown(summary))

    report = []
    for model_name, folds in fold_results.items():
        comparison = paired_comparison(folds, load_baseline_folds(model_name))
        comparison.to_csv(out_dir / f"vs_baseline_{model_name}.csv", index=False)
        chosen = folds["chosen_k"].value_counts().sort_index()
        chosen_text = ", ".join(f"k={k}: {n}" for k, n in chosen.items())
        report.append(f"### {model_name}\n\nvs all features (baseline):\n\n{comparison_to_markdown(comparison)}"
                      f"\nchosen k across the 25 folds: {chosen_text}\n")
    text = "\n".join(report)
    (out_dir / "vs_baseline.md").write_text(text, encoding="utf-8")
    print(text)


def _stacking_comparisons(fold_results):
    """
    The fold-by-fold comparisons for the stacking report, as (new, old name, old folds, question).

    The key test for any ensemble is whether it beats its best member, so the
    stacks are compared to the strongest tuned base model in them (logistic
    regression for the main stack, the top-3 forest for the fs stack).
    """
    f = fold_results
    return [
        ("stack@tuned", "phase 1 gradient boosting", load_baseline_folds("gradient_boosting"),
         "overall: phase 2 stack vs the best phase 1 model"),
        ("stack@tuned", "phase 1 random forest", load_baseline_folds("random_forest"),
         "overall: phase 2 stack vs the phase 1 forest"),
        ("stack@tuned", "gradient_boosting@tuned", f["gradient_boosting@tuned"],
         "what stacking adds beyond threshold tuning for the phase 1 model"),
        ("stack@tuned", "logistic_regression@tuned", f["logistic_regression@tuned"],
         "does the stack beat its best member?"),
        ("stack@tuned", "average@tuned", f["average@tuned"],
         "does learning the weights beat a plain average?"),
        ("stack_fs@tuned", "stack@tuned", f["stack@tuned"],
         "does feature selection (RF top 3) help inside the stack?"),
        ("stack_fs@tuned", "random_forest_top3@tuned", f["random_forest_top3@tuned"],
         "does the fs stack beat its best member?"),
        ("average_fs@tuned", "random_forest_top3@tuned", f["random_forest_top3@tuned"],
         "does the fs average beat its best member?"),
        ("average_fs@tuned", "logistic_regression@tuned", f["logistic_regression@tuned"],
         "does the fs average beat the best single model overall?"),
        ("average_fs@tuned", "stack@tuned", f["stack@tuned"],
         "fs average vs the main stack"),
        ("stack@tuned", "flag everyone", load_baseline_folds("flag_everyone"),
         "does the stack beat flagging every student?"),
    ]


def run_stacking(X_raw, y, splits):
    """
    Stacking vs the base models, the plain average, and the phase 1 baseline.

    The comparisons are picked so each one answers a single question, e.g.
    stack@tuned vs gradient_boosting@tuned isolates what stacking adds on top
    of threshold tuning.
    """
    fold_results, weights = stacking_cv(X_raw, y, splits)
    summary = save_results("stacking", fold_results)
    out_dir = RESULTS_DIR / "stacking"
    weights.to_csv(out_dir / "meta_weights_by_fold.csv", index=False)
    print("stacking (method@cutoff, where tuned = cutoff picked on training data):")
    print(to_markdown(summary))

    # sanity check: base models should rank students exactly like the baseline (same roc_auc)
    # rf f1 can differ slightly: the baseline uses majority vote, which breaks exact 50/50
    # ties differently from "vote share >= 0.5"
    for name in ["gradient_boosting", "random_forest"]:
        same = np.allclose(fold_results[f"{name}@0.5"]["roc_auc"], load_baseline_folds(name)["roc_auc"])
        print(f"{name}@0.5 roc_auc matches baseline: {same}")

    thresholds = {m: df["threshold"].mean() for m, df in fold_results.items() if m.endswith("@tuned")}
    print("\naverage tuned cutoff: " + ", ".join(f"{m} {t:.2f}" for m, t in thresholds.items()))

    report = []
    for new_name, old_name, old_folds, question in _stacking_comparisons(fold_results):
        comparison = paired_comparison(fold_results[new_name], old_folds)
        report.append(f"### {new_name} vs {old_name}\n\n{question}\n\n{comparison_to_markdown(comparison)}")

    mean_w = weights.drop(columns="fold").groupby("stack").mean()
    report.append("### average meta model weights (bigger = trusted more)\n\n" + mean_w.round(3).to_string() + "\n")
    text = "\n".join(report)
    (out_dir / "comparisons.md").write_text(text, encoding="utf-8")
    print("\n" + text)


def run_online(X_raw, y, splits):
    """
    Online learning simulation. Uses its own streams instead of the cv splits,
    since the point is learning over time, not k-fold scoring.
    """
    df = load_full_data()
    out_dir = RESULTS_DIR / "online"
    out_dir.mkdir(parents=True, exist_ok=True)

    results, curves, weights = online_experiments(X_raw, y, df)
    results.to_csv(out_dir / "results_by_stream.csv", index=False)
    curves.to_csv(out_dir / "error_curves.csv", index=False)
    weights.to_csv(out_dir / "wm_weights.csv", index=False)

    n_streamed = len(df) - int(round(BASE_FRAC * len(df)))
    drift_start = n_streamed - int((df["school"] == "MS").sum())
    plot_curves(curves, "cum_error_rate", out_dir / "error_curves.png", drift_start=drift_start)
    plot_curves(curves, "cum_roc_auc", out_dir / "auc_curves.png", drift_start=drift_start)

    metrics = ["f1", "roc_auc", "precision", "recall", "mistakes"]
    report = []
    for order, g in results.groupby("order", sort=False):
        cols = metrics + (["ms_f1", "ms_roc_auc"] if order == "school_drift" else [])
        table = g.groupby("method", sort=False)[cols].mean()
        report.append(f"### {order}: mean over {g['stream'].nunique()} streams\n\n```\n{table.round(3).to_string()}\n```\n")

        by = {m: d.reset_index(drop=True) for m, d in g.groupby("method")}
        for new, old, question in [
            ("retrain_gb", "static_gb", "does updating help the phase 1 model?"),
            ("retrain_rf", "static_rf", "does updating help the phase 1 forest?"),
            ("retrain_lr", "static_lr", "does updating help logistic regression?"),
            ("online_lr", "static_lr", "does the online learner beat a frozen logistic regression?"),
            ("weighted_majority", "static_gb", "weighted majority vs the frozen phase 1 model"),
            ("weighted_majority_cost", "static_gb", "cost-weighted majority vs the frozen phase 1 model"),
            ("weighted_majority_cost", "weighted_majority", "does counting misses double help?"),
        ]:
            extra = ("ms_f1", "ms_roc_auc") if order == "school_drift" else ()
            comparison = paired_comparison(by[new], by[old], metrics=("f1", "roc_auc", *extra))
            report.append(f"{new} vs {old} ({question}), paired over streams:\n\n{comparison_to_markdown(comparison)}")

    regret = regret_table(results)
    regret.to_csv(out_dir / "regret.csv", index=False)
    reg_summary = regret.groupby("order")[["best_mistakes", "wm_mistakes", "regret", "bound"]].mean().round(1)
    report.append("### weighted majority regret (textbook version: mistakes vs best expert in hindsight)\n\n```\n"
                  + reg_summary.to_string() + "\n```\n\nbest expert per stream: "
                  + ", ".join(f"{k} {v}" for k, v in regret["best_expert"].value_counts().items()) + "\n")

    final_w = (weights.groupby(["order", "stream", "variant"]).tail(1)
               .drop(columns=["stream", "batch"]).groupby(["order", "variant"]).mean())
    report.append("### weighted majority: average final expert weights\n\n```\n" + final_w.round(3).to_string() + "\n```\n")

    text = "\n".join(report)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)


EXPERIMENTS = {
    "baseline": run_baseline,
    "feature_selection": run_feature_selection,
    "feature_selection_nested": run_feature_selection_nested,
    "stacking": run_stacking,
    "online": run_online,
}


def main():
    # the windows console can't print "±" by default
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run phase 2 experiments.")
    parser.add_argument("experiments", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS),
                        help="which experiments to run (default: all)")
    args = parser.parse_args()

    df = load_full_data()
    X_raw, y = split_features_target(df)
    splits = cv_splits(y)
    print(f"{len(df)} students, {y.mean():.1%} at risk, {len(splits)} folds\n")

    for name in args.experiments:
        start = time.time()
        EXPERIMENTS[name](X_raw, y, splits)
        print(f"\n[{name}] done in {time.time() - start:.0f}s, saved to {RESULTS_DIR / name}\n")


if __name__ == "__main__":
    main()
