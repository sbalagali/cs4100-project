# Phase 2

Extensions on top of the phase 1 models. Every number in the report comes from
`phase2/run_experiments.py`, and its output is saved in `results/`.

## How to rerun everything

From the repo root:

```bash
python -m phase2.run_experiments                      # all experiments, in order
python -m phase2.run_experiments stacking             # or just one (or a few)
```

Experiment names: `baseline`, `feature_selection`, `feature_selection_nested`,
`stacking`, `online`. Run `baseline` before the others, since the nested
feature selection and stacking comparisons read its per-fold results.

Besides `requirements.txt`, phase 2 needs `matplotlib` for the charts.
`scipy`, `joblib` and `threadpoolctl` are installed along with scikit-learn.

Everything uses a fixed seed (42), so reruns give the same numbers. Experiments
run folds in parallel on every CPU core. Rough run times on a 12-core machine:

| experiment | time |
|---|---|
| baseline | ~40s |
| feature_selection | ~6 min |
| feature_selection_nested | ~6 min |
| stacking | ~6 min |
| online | ~40 min |

## How everything is evaluated

Shared setup in `phase2/evaluation.py`:

- the full dataset (`datasets/student-mat.csv`, 395 students, 32.9% at risk)
- label: `at_risk = 1 if G3 < 10`, with G1, G2 and G3 removed from the features
- 5-fold stratified cross-validation repeated 5 times (25 folds). every model
  is scored on the same folds, so they can be compared fold by fold
- preprocessing (fill missing values, one-hot encode, scale to [0, 1]) is fit
  on the training folds only
- metrics: F1, ROC-AUC, precision, recall, accuracy (mean ± std over folds)
- fold-by-fold comparisons use a Wilcoxon signed-rank test (`paired_comparison`)

Online learning uses its own simulated streams instead of the folds (see below).

## Code

| file | what's in it |
|---|---|
| `evaluation.py` | data loading, preprocessing, cross-validation, baseline models, paired comparisons |
| `feature_selection.py` | scope item 1: mutual information and RF importance rankings, top-k sweep, nested selection of k |
| `stacking.py` | scope item 2: base models, out-of-fold stacking, plain average, threshold tuning |
| `online.py` | scope item 3: stream simulation, static / retrain / online experts, weighted majority |
| `run_experiments.py` | runs the experiments and writes everything to `results/` |

`student_project/student_project.py` (phase 1) is unchanged. Phase 2 imports
its `GradientBoosting` pipeline and from-scratch `RandomForest`.

## Results

### `results/baseline/`
The phase 1 models scored with the phase 2 setup, plus two trivial baselines
(always "not at risk" and flag every student).
- `summary.md`: the table
- `folds_<model>.csv`: per-fold scores, used by later comparisons

### `results/feature_selection/` (scope item 1)
Both models with only the top k features, for k = 3 to 43 and both rankers.
- `score_vs_k.png`: F1 and ROC-AUC vs k
- `summary_by_k.csv`: the numbers behind the chart
- `feature_stability.csv`: each feature's average rank and how often it made the top 10
- `scores_by_fold.csv`, `rankings_by_fold.csv`: raw per-fold data

### `results/feature_selection_nested/` (scope item 1, honest estimate)
k chosen by inner cross-validation inside each training fold, so the
validation folds never influence the choice.
- `vs_baseline.md`: fold-by-fold comparison with all features, plus which k was chosen
- `summary.md`, `folds_<model>.csv`: scores

### `results/stacking/` (scope item 2)
Method names look like `stack@tuned`: the part after `@` is the decision
cutoff (`0.5`, or `tuned` = picked on the training data).
- `summary.md`: every base model, average and stack
- `comparisons.md`: the fold-by-fold comparisons (stack vs phase 1, vs its best member, vs a plain average, etc.)
- `meta_weights_by_fold.csv`: how much the meta model trusted each base model

### `results/online/` (scope item 3)
20 simulated streams (10 random order, 10 school drift: GP students first,
then MS students).
- `summary.md`: all tables, paired comparisons, weighted majority regret and final weights
- `auc_curves.png`, `error_curves.png`: cumulative ROC-AUC and error rate over the stream
- `results_by_stream.csv`, `regret.csv`, `wm_weights.csv`, `error_curves.csv`: raw data
