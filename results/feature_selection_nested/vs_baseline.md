### gradient_boosting

vs all features (baseline):

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.423 | 0.418 | -0.005 | 10/25 | 0.809 |
| roc_auc | 0.664 | 0.643 | -0.021 | 7/25 | 0.033 |
| precision | 0.517 | 0.531 | +0.014 | 9/25 | 0.500 |
| recall | 0.363 | 0.354 | -0.009 | 11/25 | 0.856 |

chosen k across the 25 folds: k=3: 5, k=5: 2, k=8: 2, k=10: 2, k=15: 1, k=20: 3, k=43: 10

### random_forest

vs all features (baseline):

| metric | before | after | change | folds improved | p-value |
|---|---|---|---|---|---|
| f1 | 0.319 | 0.446 | +0.128 | 20/25 | 0.000 |
| roc_auc | 0.666 | 0.671 | +0.005 | 14/25 | 0.578 |
| precision | 0.629 | 0.588 | -0.042 | 7/25 | 0.161 |
| recall | 0.218 | 0.377 | +0.158 | 23/25 | 0.000 |

chosen k across the 25 folds: k=3: 14, k=5: 2, k=8: 1, k=15: 2, k=20: 3, k=43: 3
