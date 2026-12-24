# Skill Lab ML Project — Shock Front Classification

Automated Machine Learning pipeline for detecting shock-wave regions in 1D and
2D compressible fluid-flow simulations while separating true shocks from contact
discontinuities, slip lines, and rarefaction/expansion fans.

The full project lives inside [`Shock_Front_Classification/`](Shock_Front_Classification/).

## Team Roles & Progress

| Member | Role | Status |
|---|---|---|
| Hruthik | 1D Sod Shock Tube & 2D Riemann simulations (PyClaw) | Completed |
| Jayateertha | Data validation, feature extraction, reference-based shock labelling & front images | Completed |
| Jayashree | ML classifiers (`models/`: Decision Tree, LDA, Naive Bayes, Random Forest) | Pending |
| Ini | Evaluation metrics (`evaluation/`: Precision, Recall, F1, Confusion Matrix) | Pending |
| Jahnavi | Streamlit dashboard (`dashboard/`) | Pending |

## What's Inside `Shock_Front_Classification/`

- `simulation/`: PyClaw (`euler_with_efix_1D`, `euler_4wave_2D`) + pure-NumPy MUSCL-HLLC fallback + Toro exact 1D Riemann solver (`9` 1D cases, `6` 2D Lax-Liu cases with exact 2× high-resolution reference grids).
- `preprocessing/`: Data validation, leak-free physical & dimensionless shock features, exact-analytical 1D labelling, high-resolution reference 2D labelling (outer-strip exact-1D `P = 1.000`, `contact FPR = 0.000`), and front image generation.
- `data/`: Raw PyClaw outputs, processed features, labelled datasets, aligned 2D masks, schema contract (`dataset_schema.json`), and `450` labelled shock/non-shock PNG patch images (`160` 1D + `290` 2D).
- `results/plots/`: Annotated 1D & 2D simulation plots, shock/non-shock galleries, and `validation_summary.png`.
- `models/`, `evaluation/`, `dashboard/`: Reserved folders for remaining team stages.

> **Note on large CSVs (>100 MB):** `riemann2d_labelled.csv` (104.5 MB) and
> `riemann2d_features.csv` (101.9 MB) are excluded by `.gitignore` to stay under
> GitHub's 100 MB per-file limit. Use the lossless committed file
> `Shock_Front_Classification/data/labelled/riemann2d_labelled.parquet` (18.4 MB),
> or regenerate both CSVs locally from the committed raw PyClaw data in seconds:
> ```powershell
> cd Shock_Front_Classification
> python -m scripts.run_pipeline --skip-sim
> ```

## Quick Start

See [`Shock_Front_Classification/README.md`](Shock_Front_Classification/README.md)
and [`Shock_Front_Classification/simulation/README.md`](Shock_Front_Classification/simulation/README.md)
for full setup (`pip` or `conda` via `environment.yml`), Windows `gfortran`/PyClaw
notes, and reproduction commands.
