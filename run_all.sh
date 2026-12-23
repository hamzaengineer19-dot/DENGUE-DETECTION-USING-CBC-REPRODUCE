#!/usr/bin/env bash
# Regenerates every table and figure of the report (about 60-90 min on 2 CPU cores).
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
python scripts/01_data_audit.py            # Table 1, data/CBC_Report_updated.csv, data/CBC_Report_clean.csv
python scripts/03_main_cv.py               # raw folds + out-of-fold predictions for Tables 3-5
python scripts/04_recent_methods.py --part haque
python scripts/04_recent_methods.py --part das
python scripts/05_tables_main.py           # Tables 3, 4, 5
python scripts/06_cost.py                  # Table 6
python scripts/07_ablation.py              # Table 7
python scripts/08_transformers.py          # Table 8
python scripts/09_clean_data.py            # Table 9
python scripts/10_sensitivity.py           # Table 10, data for Fig. 4
python scripts/11_subgroups_errors.py      # Tables 11-12
python scripts/12_learning_curve.py        # Table 13, data for Fig. 5
python scripts/13_figures.py               # Figs. 1-7 and the graphical abstract
echo "All tables in results/tables, figures in results/figures"
