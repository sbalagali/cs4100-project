### random: mean over 10 streams

```
                           f1  roc_auc  precision  recall  mistakes
method                                                             
static_gb               0.489    0.618      0.387   0.710     133.8
static_rf               0.505    0.633      0.378   0.808     144.9
static_lr               0.495    0.620      0.377   0.759     138.9
retrain_gb              0.511    0.647      0.385   0.771     133.9
retrain_rf              0.519    0.662      0.399   0.749     126.2
retrain_lr              0.516    0.658      0.391   0.768     130.9
online_lr               0.472    0.621      0.430   0.550     109.9
weighted_majority       0.498    0.633      0.426   0.618     112.1
weighted_majority_cost  0.505    0.647      0.408   0.690     121.3
```

retrain_gb vs static_gb (does updating help the phase 1 model?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.489 | 0.511 | +0.022 | 7/10 | 0.160 |
| roc_auc | 0.618 | 0.647 | +0.029 | 7/10 | 0.064 |

retrain_rf vs static_rf (does updating help the phase 1 forest?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.505 | 0.519 | +0.014 | 7/10 | 0.037 |
| roc_auc | 0.633 | 0.662 | +0.029 | 9/10 | 0.027 |

retrain_lr vs static_lr (does updating help logistic regression?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.495 | 0.516 | +0.021 | 7/10 | 0.232 |
| roc_auc | 0.620 | 0.658 | +0.038 | 9/10 | 0.004 |

online_lr vs static_lr (does the online learner beat a frozen logistic regression?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.495 | 0.472 | -0.023 | 5/10 | 0.375 |
| roc_auc | 0.620 | 0.621 | +0.001 | 5/10 | 1.000 |

weighted_majority vs static_gb (weighted majority vs the frozen phase 1 model), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.489 | 0.498 | +0.009 | 6/10 | 0.322 |
| roc_auc | 0.618 | 0.633 | +0.015 | 8/10 | 0.160 |

weighted_majority_cost vs static_gb (cost-weighted majority vs the frozen phase 1 model), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.489 | 0.505 | +0.016 | 6/10 | 0.432 |
| roc_auc | 0.618 | 0.647 | +0.029 | 9/10 | 0.014 |

weighted_majority_cost vs weighted_majority (does counting misses double help?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.498 | 0.505 | +0.007 | 6/10 | 0.570 |
| roc_auc | 0.633 | 0.647 | +0.014 | 6/10 | 0.232 |

### school_drift: mean over 10 streams

```
                           f1  roc_auc  precision  recall  mistakes  ms_f1  ms_roc_auc
method                                                                                
static_gb               0.512    0.636      0.396   0.762     133.8  0.537       0.599
static_rf               0.499    0.635      0.383   0.798     145.7  0.515       0.579
static_lr               0.494    0.620      0.387   0.725     134.7  0.558       0.678
retrain_gb              0.520    0.645      0.394   0.775     132.5  0.533       0.574
retrain_rf              0.518    0.662      0.390   0.785     135.5  0.561       0.654
retrain_lr              0.524    0.653      0.391   0.806     135.6  0.570       0.712
online_lr               0.467    0.593      0.385   0.607     127.2  0.529       0.643
weighted_majority       0.496    0.614      0.398   0.686     128.2  0.503       0.611
weighted_majority_cost  0.506    0.637      0.387   0.742     133.7  0.537       0.629
```

retrain_gb vs static_gb (does updating help the phase 1 model?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.512 | 0.520 | +0.008 | 6/10 | 0.492 |
| roc_auc | 0.636 | 0.645 | +0.009 | 6/10 | 0.625 |
| ms_f1 | 0.537 | 0.533 | -0.005 | 4/10 | 0.820 |
| ms_roc_auc | 0.599 | 0.574 | -0.025 | 5/10 | 0.508 |

retrain_rf vs static_rf (does updating help the phase 1 forest?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.499 | 0.518 | +0.019 | 7/10 | 0.232 |
| roc_auc | 0.635 | 0.662 | +0.027 | 8/10 | 0.049 |
| ms_f1 | 0.515 | 0.561 | +0.046 | 6/10 | 0.160 |
| ms_roc_auc | 0.579 | 0.654 | +0.075 | 9/10 | 0.014 |

retrain_lr vs static_lr (does updating help logistic regression?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.494 | 0.524 | +0.030 | 7/10 | 0.193 |
| roc_auc | 0.620 | 0.653 | +0.033 | 7/10 | 0.027 |
| ms_f1 | 0.558 | 0.570 | +0.012 | 6/10 | 0.432 |
| ms_roc_auc | 0.678 | 0.712 | +0.034 | 7/10 | 0.131 |

online_lr vs static_lr (does the online learner beat a frozen logistic regression?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.494 | 0.467 | -0.028 | 3/10 | 0.275 |
| roc_auc | 0.620 | 0.593 | -0.028 | 3/10 | 0.232 |
| ms_f1 | 0.558 | 0.529 | -0.029 | 6/10 | 0.922 |
| ms_roc_auc | 0.678 | 0.643 | -0.035 | 4/10 | 0.309 |

weighted_majority vs static_gb (weighted majority vs the frozen phase 1 model), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.512 | 0.496 | -0.016 | 4/10 | 0.131 |
| roc_auc | 0.636 | 0.614 | -0.022 | 1/10 | 0.004 |
| ms_f1 | 0.537 | 0.503 | -0.035 | 5/10 | 0.820 |
| ms_roc_auc | 0.599 | 0.611 | +0.012 | 5/10 | 0.922 |

weighted_majority_cost vs static_gb (cost-weighted majority vs the frozen phase 1 model), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.512 | 0.506 | -0.006 | 5/10 | 0.695 |
| roc_auc | 0.636 | 0.637 | +0.001 | 5/10 | 1.000 |
| ms_f1 | 0.537 | 0.537 | -0.000 | 6/10 | 0.770 |
| ms_roc_auc | 0.599 | 0.629 | +0.030 | 6/10 | 0.322 |

weighted_majority_cost vs weighted_majority (does counting misses double help?), paired over streams:

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.496 | 0.506 | +0.010 | 6/10 | 0.275 |
| roc_auc | 0.614 | 0.637 | +0.023 | 8/10 | 0.027 |
| ms_f1 | 0.503 | 0.537 | +0.034 | 4/10 | 0.312 |
| ms_roc_auc | 0.611 | 0.629 | +0.017 | 6/10 | 0.359 |

### weighted majority regret (textbook version: mistakes vs best expert in hindsight)

```
              best_mistakes  wm_mistakes  regret  bound
order                                                  
random                105.6        112.1     6.5  261.2
school_drift          119.1        128.2     9.1  293.7
```

best expert per stream: online_lr 10, static_rf 4, static_gb 2, static_lr 2, retrain_gb 2

### weighted majority: average final expert weights

```
                                     static_gb  static_rf  static_lr  retrain_gb  retrain_rf  retrain_lr  online_lr
order        variant                                                                                               
random       weighted_majority           0.131      0.065      0.002       0.000       0.001       0.009      0.792
             weighted_majority_cost      0.035      0.168      0.052       0.052       0.270       0.172      0.251
school_drift weighted_majority           0.106      0.224      0.224       0.177       0.008       0.005      0.255
             weighted_majority_cost      0.194      0.089      0.207       0.290       0.092       0.039      0.090
```
