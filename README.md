# Is a stacking ensemble needed? Leakage-free re-evaluation of dengue detection from CBC data

Code, audited data and every raw result for the CS877 (NUST SEECS) project and the manuscript
*"Is a stacking ensemble needed? A leakage-free re-evaluation of machine-learning dengue detection from complete blood count data"*
(target journal: *Medical & Biological Engineering & Computing*, Springer).

Base paper: N. J. Riya, M. Chakraborty and R. Khan, "Artificial Intelligence-Based Early Detection of Dengue Using CBC Data",
*IEEE Access* 12 (2024) 112355-112367, doi:10.1109/ACCESS.2024.3443299.

## Main findings

| Result | Value | Where |
|---|---|---|
| Accuracy reported by the base paper (one 64-patient split) | 96.88 % | — |
| Original stacking ensemble, same kind of split, this repo | 85.94 % | Table 2 |
| Original stacking ensemble, 75 leakage-free folds | 84.29 % (AUC 0.926) | Table 3, Fig. 2 |
| Best 12-feature model, 75 folds (random forest) | 87.42 % | Table 3 |
| One learned platelet cut-off (~135 ×10³/µL) | 89.21 % | Table 3, Fig. 5 |
| Logistic regression on platelets only | 88.75 %, **AUC 0.957 (best of all)**, 2 parameters | Tables 3, 5 |
| Re-implemented Haque et al. 2025 (GA-DT) / Das et al. 2025 (BSA-GB) | 85.02 % / 85.85 % | Table 3 |
| Proposed ratio features (NLR, PLR, PLT/WBC, ln PLT) | −1.06 to +0.81 pp, all Holm p = 1.0 | Table 4, Fig. 3 |
| Records flagged in the public data | 11 duplicates, 2 corrupted | Table 1 |

## Repository layout

```
data/                 CBC_Report.csv (original, from the base paper), CBC_Report_updated.csv, CBC_Report_clean.csv
src/dengue_cbc/       package: data + QC flags, ratio features, models (incl. re-implementations), CV engine, statistics
scripts/              one script per table/figure (see the table below); run_all.sh runs them in order
notebooks/            01_reproduction_and_final_steps.ipynb  (full reproduction of the base paper, executed, with outputs)
results/raw/          every fold result and every out-of-fold prediction (raw result files)
results/tables/       every table as CSV
results/figures/      every figure as PNG (600 dpi) and PDF
paper/                LaTeX source of the manuscript and of the CS877 report, generated tables, figures
```

## Installation

```bash
git clone https://github.com/hamzaengineer19-dot/DENGUE-DETECTION-USING-CBC-REPRODUCE.git
cd DENGUE-DETECTION-USING-CBC-REPRODUCE
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.13 was used. On machines with few cores set `export OMP_NUM_THREADS=1` (the scripts do this themselves).

## Regenerating every table and figure

`bash run_all.sh` regenerates everything (about 60–90 min on 2 CPU cores). Individual commands:

| Item in the report | Command | Output | Time (2 cores) |
|---|---|---|---|
| Table 1 (data audit, univariate AUC); updated + clean datasets | `python scripts/01_data_audit.py` | `results/tables/T1a_data_audit.csv`, `T1b_univariate.csv`, `data/CBC_Report_updated.csv`, `data/CBC_Report_clean.csv` | <1 min |
| Table 2 (reproduction of the base paper, seed-42 split, 20 random splits, Tables 2–5 of the paper) | `jupyter nbconvert --to notebook --execute notebooks/01_reproduction_and_final_steps.ipynb` | notebook outputs; `results/tables/T2_notebook_*.csv` | ~35 min |
| Raw folds for Tables 3–5 (8 models × 3 feature sets × 75 folds) | `python scripts/03_main_cv.py` | `results/raw/cv_main_folds.csv`, `oof_predictions_main.csv.gz` | ~12 min |
| Raw folds of the two recent methods | `python scripts/04_recent_methods.py --part haque` and `python scripts/04_recent_methods.py --part das` | `results/raw/cv_recent_*.csv`, `oof_predictions_*.csv.gz` | ~4 min / ~25 min |
| Table 3 (main comparison), Table 4 (ratio features), comparison with the platelets-only LR | `python scripts/05_tables_main.py` | `T3_main_cv_all_models.csv`, `T4_ratio_feature_tests.csv`, `T5_vs_platelet_lr.csv` | <1 min |
| Table 5 and Fig. 4 data (cost: time, latency, parameters, size) | `python scripts/06_cost.py` | `T6_cost.csv` | ~2 min |
| Table 6 (stacking ablation) | `python scripts/07_ablation.py` | `T7_ablation.csv`, `results/raw/cv_ablation_folds.csv` | ~6 min |
| Table 7 (TabTransformer vs FT-Transformer) | `python scripts/08_transformers.py` | `T8_transformers.csv`, `results/raw/cv_transformers_folds.csv` | ~10 min |
| Table 10 (clean data, 307 records) | `python scripts/09_clean_data.py` | `T9_clean_vs_all.csv`, `T9b_clean_ratio_tests.csv` | ~5 min |
| Table 8 (SMOTE), Fig. 5 data (cut-off sweep, probability threshold), meta-learner grid | `python scripts/10_sensitivity.py` | `T10a`–`T10d_*.csv`, `results/raw/learned_cutoffs.csv` | ~12 min |
| Fig. 7 (subgroups), Table 9 (error analysis) | `python scripts/11_subgroups_errors.py` | `T11_subgroups.csv`, `T12_hard_cases.csv`, `T12a_error_summary.csv` | <1 min |
| Fig. 6 data (training-set size) | `python scripts/12_learning_curve.py` | `T13_learning_curve.csv`, `results/raw/learning_curve_folds.csv` | ~6 min |
| Figs. 1–7 and the graphical abstract | `python scripts/13_figures.py` | `results/figures/Fig*.png/.pdf`, `Graphical_Abstract.*` | <1 min |
| LaTeX tables of the paper | `python scripts/14_latex_tables.py` | `paper/tables/*.tex` | <1 min |
| PDFs | `cd paper && python wordcount.py && latexmk -pdf manuscript.tex CS877_report.tex` | `paper/manuscript.pdf`, `paper/CS877_report.pdf` | <1 min |

Table and figure numbers refer to the manuscript (`paper/manuscript.pdf`). The CS877 report uses the same tables and figures in the same order, without Fig. 1.

The scripts are deterministic for the scikit-learn, XGBoost and LightGBM models (same numbers on every run with the pinned versions).
TensorFlow on CPU is not bit-reproducible, so the transformer numbers (Table 7) can move by about 2 pp between runs; the conclusion does not change.

## Evaluation protocol in one paragraph

Repeated stratified 5-fold cross-validation with 3 repeats and 5 seeds (42, 1, 7, 123, 2024) gives 75 paired test folds per method.
Median imputation, the ratio features, standard scaling and SMOTE are fitted on the training part of each fold only.
Platelet-only baselines see the raw platelet count without SMOTE.
Significance: corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004) with Holm adjustment.

## Data

`data/CBC_Report.csv` is the dataset released by Riya et al. (2024) at
<https://github.com/mritunjoychk17/Dengue-Prediction-in-Bangladesh-Using-Machine-Learning> "for research and analysis purposes";
cite their paper if you use it. `CBC_Report_updated.csv` adds ANC, ALC, NLR, PLR, PLT_WBC, log_Platelets, Diff_sum_%,
`QC_duplicate` and `QC_corrupt`. `CBC_Report_clean.csv` drops the 13 flagged records (307 remain).

## Citation

See `CITATION.cff`. Code: MIT licence (`LICENSE`).
