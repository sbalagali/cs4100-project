### stack@tuned vs phase 1 gradient boosting

overall: phase 2 stack vs the best phase 1 model

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.423 | 0.515 | +0.092 | 21/25 | 0.000 |
| roc_auc | 0.664 | 0.676 | +0.012 | 19/25 | 0.013 |
| precision | 0.517 | 0.412 | -0.106 | 4/25 | 0.000 |
| recall | 0.363 | 0.711 | +0.348 | 25/25 | 0.000 |

### stack@tuned vs phase 1 random forest

overall: phase 2 stack vs the phase 1 forest

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.319 | 0.515 | +0.196 | 25/25 | 0.000 |
| roc_auc | 0.666 | 0.676 | +0.010 | 16/25 | 0.098 |
| precision | 0.629 | 0.412 | -0.218 | 3/25 | 0.000 |
| recall | 0.218 | 0.711 | +0.492 | 25/25 | 0.000 |

### stack@tuned vs gradient_boosting@tuned

what stacking adds beyond threshold tuning for the phase 1 model

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.506 | 0.515 | +0.009 | 13/25 | 0.304 |
| roc_auc | 0.664 | 0.676 | +0.012 | 19/25 | 0.013 |
| precision | 0.391 | 0.412 | +0.021 | 16/25 | 0.110 |
| recall | 0.769 | 0.711 | -0.058 | 9/25 | 0.077 |

### stack@tuned vs logistic_regression@tuned

does the stack beat its best member?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.525 | 0.515 | -0.010 | 11/25 | 0.367 |
| roc_auc | 0.677 | 0.676 | -0.000 | 15/25 | 0.581 |
| precision | 0.391 | 0.412 | +0.020 | 15/25 | 0.101 |
| recall | 0.817 | 0.711 | -0.106 | 5/25 | 0.004 |

### stack@tuned vs average@tuned

does learning the weights beat a plain average?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.516 | 0.515 | -0.001 | 12/25 | 0.523 |
| roc_auc | 0.676 | 0.676 | +0.001 | 12/25 | 0.989 |
| precision | 0.409 | 0.412 | +0.003 | 8/25 | 0.549 |
| recall | 0.737 | 0.711 | -0.026 | 11/25 | 0.554 |

### stack_fs@tuned vs stack@tuned

does feature selection (RF top 3) help inside the stack?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.515 | 0.505 | -0.010 | 14/25 | 0.833 |
| roc_auc | 0.676 | 0.689 | +0.013 | 14/25 | 0.085 |
| precision | 0.412 | 0.458 | +0.046 | 20/25 | 0.000 |
| recall | 0.711 | 0.605 | -0.106 | 9/25 | 0.011 |

### stack_fs@tuned vs random_forest_top3@tuned

does the fs stack beat its best member?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.491 | 0.505 | +0.014 | 16/25 | 0.024 |
| roc_auc | 0.688 | 0.689 | +0.001 | 12/25 | 0.851 |
| precision | 0.428 | 0.458 | +0.030 | 13/25 | 0.063 |
| recall | 0.638 | 0.605 | -0.034 | 12/25 | 0.714 |

### average_fs@tuned vs random_forest_top3@tuned

does the fs average beat its best member?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.491 | 0.526 | +0.035 | 16/25 | 0.005 |
| roc_auc | 0.688 | 0.698 | +0.010 | 14/25 | 0.275 |
| precision | 0.428 | 0.419 | -0.009 | 12/25 | 0.506 |
| recall | 0.638 | 0.738 | +0.100 | 18/25 | 0.007 |

### average_fs@tuned vs logistic_regression@tuned

does the fs average beat the best single model overall?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.525 | 0.526 | +0.001 | 13/25 | 0.791 |
| roc_auc | 0.677 | 0.698 | +0.022 | 18/25 | 0.005 |
| precision | 0.391 | 0.419 | +0.027 | 17/25 | 0.039 |
| recall | 0.817 | 0.738 | -0.078 | 6/25 | 0.042 |

### average_fs@tuned vs stack@tuned

fs average vs the main stack

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.515 | 0.526 | +0.011 | 15/25 | 0.278 |
| roc_auc | 0.676 | 0.698 | +0.022 | 20/25 | 0.001 |
| precision | 0.412 | 0.419 | +0.007 | 17/25 | 0.297 |
| recall | 0.711 | 0.738 | +0.028 | 13/25 | 0.402 |

### stack@tuned vs flag everyone

does the stack beat flagging every student?

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.495 | 0.515 | +0.020 | 18/25 | 0.055 |
| roc_auc | 0.500 | 0.676 | +0.176 | 25/25 | 0.000 |
| precision | 0.329 | 0.412 | +0.082 | 24/25 | 0.000 |
| recall | 1.000 | 0.711 | -0.289 | 0/25 | 0.000 |

### average meta model weights (bigger = trusted more)

          intercept  gradient_boosting  random_forest  logistic_regression    knn  random_forest_top3
stack                                                                                                
stack        -1.644              0.992          1.135                1.019 -0.440                 NaN
stack_fs     -1.687              0.539            NaN                0.896 -0.236               1.615
