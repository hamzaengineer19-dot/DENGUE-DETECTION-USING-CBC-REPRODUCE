# Results summary

All numbers come from `logs/colab_run_output.txt` (Colab run of 26 Nov 2026, seed 42, 64 test patients).

## Stacking classifier, tuned (paper Table 4, Fig. 9, Fig. 10)

| Metric | Paper | This reproduction |
|---|---|---|
| Accuracy | 96.88% | 85.94% |
| Macro F1 | 0.9646 | 0.8512 |
| Macro precision | 97.73% | 84.33% |
| Macro recall | 95.45% | 87.12% |
| ROC AUC | 0.9919 | 0.9643 |
| Confusion matrix | [[20, 2], [0, 42]] | [[20, 2], [7, 35]] |

## Models without tuning (paper Table 2), test accuracy %

| Model | This reproduction | Paper |
|---|---|---|
| Logistic Regression | 90.62 | 90.62 |
| SVM | 90.62 | 90.62 |
| Naive Bayes (var_smoothing 0.1) | 84.38 | 81.25 |
| Random Forest | 90.62 | 90.62 |
| AdaBoost | 90.62 | 88.54 |
| XGBoost | 92.19 | 92.71 |
| MLP | 87.50 | 83.33 |
| LightGBM | 89.06 | 92.19 |
| Stacking Classifier | 85.94 | 93.75 |
| ANN | 87.50 | 79.17 |
| CNN | 84.38 | 81.25 |
| GRU | 90.62 | 81.25 |
| Bi-LSTM | 87.50 | 81.25 |
| TabPFN (**fallback: HistGradientBoosting**) | 90.62 | 94.79 |
| TabTransformer | 89.06 | 89.58 |

## Variation and honest accuracy

| Experiment | Result |
|---|---|
| 20 random stratified 80/20 splits, tuned stacking | mean 85.39%, std 4.00, min 78.12%, max 92.19%, 0 of 20 reach 96.88% |
| Repeated stratified 5-fold x 3 CV, stacking (no leakage) | 84.90 +- 4.71 |
| 95% Wilson interval of the paper's 62/64 | 89.3% to 99.1% |

## Figures

All figures are in `figures/`: `fig2` to `fig13` (paper figures), `n2_seed_variation`, `n3_n4_cv`, `n5_importance_calibration`, `n5c_shap` (novelty), and the deep-learning learning curves.
