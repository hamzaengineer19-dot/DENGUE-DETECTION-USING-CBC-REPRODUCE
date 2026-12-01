# Reproduction of "AI-Based Early Detection of Dengue Using CBC Data"

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/notebooks/Dengue_CBC_Reproduction.ipynb)

Course project for **CS877 Artificial Intelligence & Machine Learning** (NUST), Project Deliverable 2.
Author: **Muhammad Hamza Javaid** (Reg # 624380). Instructor: Dr. Fahd Sikandar Khan.

This repository reproduces the main experiments of:

> N. J. Riya, M. Chakraborty and R. Khan, "Artificial Intelligence-Based Early Detection of Dengue Using CBC Data,"
> *IEEE Access*, vol. 12, pp. 112355-112367, 2024. DOI: [10.1109/ACCESS.2024.3443299](https://doi.org/10.1109/ACCESS.2024.3443299)

The paper's authors published the dataset and their code here: <https://github.com/mritunjoychk17/Dengue-Prediction-in-Bangladesh-Using-Machine-Learning>.
This repository is an independent reproduction, written from scratch in one Colab notebook, and is **not** the authors' code.

## Status: partially reproduced

The whole pipeline runs and every table and figure of the paper was recreated, but the headline accuracy was **not** matched.

| Metric (stacking classifier, 64 test patients) | Paper | This reproduction | Gap |
|---|---|---|---|
| Accuracy | 96.88% | **85.94%** | 10.94 pp (11.3%) |
| Macro F1 | 0.9646 | 0.8512 | 0.1134 |
| Macro precision | 97.73% | 84.33% | 13.40 pp |
| Macro recall | 95.45% | 87.12% | 8.33 pp |
| ROC AUC | 0.9919 | 0.9643 | 0.0276 |
| Confusion matrix (TN, FP, FN, TP) | 20, 2, 0, 42 | 20, 2, 7, 35 | 7 more missed dengue patients |

Same dataset, same 80/20 stratified split (seed 42), same 64 test patients (22 negative, 42 positive).
The full log of the run (26 Nov 2026, 15:46 PKT) is in [`logs/colab_run_output.txt`](logs/colab_run_output.txt).

### Why the numbers differ

* **One test set of 64 patients is very noisy.** The paper's 62/64 correct has a 95% Wilson interval of 89.3% to 99.1%. One patient is worth about 1.6 pp.
* **Different splits give very different scores.** On 20 random stratified 80/20 splits the tuned stacking model scored a mean of 85.39% (std 4.00, min 78.12%, max 92.19%). None reached 96.88%.
* **Leakage-free repeated cross-validation** (5-fold x 3 repeats, with imputation, scaling and SMOTE done inside each fold) gives 84.90% for stacking.
* **The paper mixes split sizes.** Many accuracies in its Tables 2 and 3 can only come from a 96-patient test set (70/30 split), while its confusion matrix (Fig. 9) has 64 patients (80/20). The notebook's section N1 checks this with simple arithmetic.
* **Unreported details had to be chosen:** random seed, tuning grids (only best values are given), number of Keras Tuner trials, and the number of selected features.

These are possible explanations, not proven causes.

## What the notebook does

`notebooks/Dengue_CBC_Reproduction.ipynb`

| Part | Content | Paper item |
|---|---|---|
| 1 | Data loading, summary statistics, class / gender / age plots | Table 1, Fig. 2-4 |
| 2 | Missing values, pair plot, correlation heat map, violin plots (outliers) | Fig. 5-7 |
| 3 | 15 models without tuning (ML, deep learning, TabPFN, TabTransformer) | Table 2, Fig. 8 |
| 4 | Five feature-selection methods | Table 3 |
| 5 | GridSearchCV and Keras Tuner | Table 4, Table 5 |
| 6 | Best model: confusion matrix, ROC, LIME, radar chart | Fig. 9-13 |
| 7 | Comparison with other studies | Table 6 |
| 8 | Novelty and extra analysis (N1 to N6) | new |

Pipeline: drop `Serial` and `Date`, median imputation, encode gender, stratified 80/20 split, `StandardScaler` fitted on the training part, SMOTE on the training part only.
Stacking classifier: XGBoost + Logistic Regression + MLP as base learners, LightGBM as meta-classifier (out-of-fold probabilities, 5-fold).

## Deviations from the paper (please read)

1. **TabPFN did not run.** On Colab (Python 3.13) the old TabPFN package failed with an `ImportError`. The notebook automatically used a clearly labelled **HistGradientBoosting fallback**. The TabPFN row in Table 2 and the flat curves in Fig. 8 therefore come from this fallback, not from real TabPFN.
2. **Outliers.** A z-score limit of 3 (the paper text says 2 sigma) is used only to draw the violin plots of Fig. 7 (320 rows become 310 there). All models are trained and tested on all 320 patients, because the paper's confusion matrix has 64 test patients = 20% of 320.
3. **Naive Bayes** uses `var_smoothing = 0.1` instead of the default 1e-9. Basophil is non-zero in only 2 of 320 patients, which breaks the default.
4. **Tuning grids** are my own and contain the best values reported in the paper. Keras Tuner uses 6 random-search trials x 15 epochs, then the best setting is trained for 50 epochs.
5. **Imputation** in the main experiment is done once before the split (as the paper describes). Only the cross-validation experiments (N3/N4) impute inside each fold.
6. **Validation curves** of the deep-learning models use the test patients as `validation_data` (as in the authors' style). They are used only to draw curves, never to choose settings.

## Novelty and extra analysis (Part 8)

| ID | Question | Result |
|---|---|---|
| N1 | Which test-set size can each accuracy in the paper come from? | Table 2 and 3 values fit 96-patient (70/30) or 64-patient (80/20) tests, i.e. mixed splits. 95% CI of 62/64 is 89.3% to 99.1%. |
| N2 | How lucky is one split? | 20 splits: mean 85.39%, std 4.00%, 0 of 20 reach 96.88%. |
| N3 | Honest accuracy without leakage? | Repeated 5-fold x 3 CV: stacking 84.90 +- 4.71. |
| N4 | Do clinical ratio features help? | See table below. |
| N5 | Which features matter? Is the model calibrated? | Permutation importance, SHAP, calibration curve, sensitivity 0.833, specificity 0.909, Brier 0.0932. Top features: Platelets, Lymphocyte, RBC, Neutrophil, Basophil. |
| N6 | Does a feature-token transformer beat the paper's one-token TabTransformer? | One split: FT-Transformer 89.06%, TabTransformer 89.06%. Single run, no conclusion. |

**N4: clinical ratio features** (NLR, PLR, Platelet/WBC, log Platelets added to the 12 original features), CV accuracy % (mean +- std over 15 folds):

| Model | 12 original features | + ratio features | Change (pp) |
|---|---|---|---|
| Logistic Regression | 86.56 +- 3.28 | 86.35 +- 3.94 | -0.21 |
| Random Forest | 87.08 +- 3.80 | 86.46 +- 3.05 | -0.62 |
| XGBoost | 85.83 +- 4.40 | 87.19 +- 3.84 | +1.35 |
| LightGBM | 85.83 +- 4.15 | 87.71 +- 3.44 | +1.88 |
| MLP | 86.46 +- 3.53 | 86.15 +- 4.04 | -0.31 |
| Stacking | 84.90 +- 4.71 | 85.00 +- 4.53 | +0.10 |

All changes are smaller than the fold-to-fold spread, so the result is **preliminary and not statistically significant**. A paired statistical test is planned.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Dengue_CBC_Reproduction.ipynb   # the full reproduction, with saved outputs
├── data/
│   └── README.md                       # how to get CBC_Report.csv (file not included)
├── results/
│   ├── RESULTS_SUMMARY.md              # key numbers in one page
│   └── figures/                        # all figures produced by the notebook (PNG)
├── logs/
│   └── colab_run_output.txt            # text output of every cell from the saved run
└── docs/
    ├── Deliverable1_Report.pdf         # first deliverable (28 Oct 2026)
    └── Deliverable2_Presentation.pptx  # slides for deliverable 2
```

## How to run

### Option A: Google Colab (recommended)

1. Open the notebook in Colab (badge above, after you replace `YOUR-USERNAME/YOUR-REPO`).
2. Download `CBC_Report.csv` from the authors' repository (see [`data/README.md`](data/README.md)).
3. Click **Runtime -> Run all**. When a **Choose files** button appears, upload `CBC_Report.csv`.
4. The full run takes about 25 to 45 minutes on a free CPU runtime. Set `FAST_MODE = True` in the settings cell for a quick test (about 10 minutes).

The saved run used Python 3.13 and TensorFlow 2.21.0 on Colab.

### Option B: local

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put CBC_Report.csv next to the notebook, then:
jupyter notebook notebooks/Dengue_CBC_Reproduction.ipynb
```

The notebook's first cell installs packages with `pip` and uses `google.colab` for the upload dialog. Locally, place the CSV in the working folder and the notebook finds it automatically.
Deep-learning cells are skipped automatically if TensorFlow is not installed.

## Deliverable history

| | Deliverable 1 (28 Oct 2026) | Deliverable 2 (26 Nov 2026) |
|---|---|---|
| Scope | One quick stacking run, default settings | Full pipeline: 15 models, 5 feature-selection methods, GridSearchCV, Keras Tuner, LIME, novelty |
| Stacking accuracy | 89.06% (57 of 64), AUC 0.9610, 5 positives missed | 85.94% (55 of 64), AUC 0.9643, 7 positives missed |

Both used the same dataset and the same 64 test patients, so the difference is 2 patients (3.1 pp), which is smaller than the split-to-split spread (about 4 pp).

## Next steps

1. Re-run with 5 different seeds and save every log.
2. Paired statistical test (5x3 CV) for the ratio features; side-by-side paper-vs-mine comparison of Tables 2 to 5 in the report.
3. Ablation: remove each stacking component and measure the drop.
4. Compare the feature-token transformer with the paper's TabTransformer over several seeds.
5. Final report.

## Data notes

* The dataset (320 patients, 14 columns) belongs to the paper's authors and is **not** copied here. Check the licence in their repository before redistributing it.
* Class counts: 211 positive, 109 negative. Gender: 200 male, 120 female. Missing values: ESR 49, Basophil 2, Neutrophil / Lymphocyte / Monocyte / Eosinophil / RBC 1 each.
* When the `Date` column of the provided CSV is parsed day-first, it spans 2023-08-02 to 2023-09-08 (17 unique dates), while the paper states May to October 2023.

## Licence

Code and documents in this repository are released under the MIT licence (see [LICENSE](LICENSE)). The dataset and the paper remain the property of their authors (the paper is published under CC BY-NC-ND 4.0).

## Acknowledgements

Riya, Chakraborty and Khan for the paper and the public dataset. Libraries: scikit-learn, XGBoost, LightGBM, imbalanced-learn, TensorFlow/Keras, Keras Tuner, LIME, SHAP.
