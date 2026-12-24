# Shock Front Classification

Automated Machine Learning pipeline for identifying shock-wave regions in 1D
and 2D compressible fluid-flow simulations while distinguishing true shocks from
contact discontinuities, slip lines, and rarefaction/expansion fans.

## Completed Stages

- **Environment Setup**: Isolated Python 3.12 virtual environment (`.venv`) with `requirements.txt`, plus **Clawpack 5.15.0 (PyClaw)**, MSYS2 **GNU Fortran (`gfortran`) 16.2.0**, **Miniconda3 (`conda` 26.10.0)**, and reproducible [environment.yml](environment.yml).
- **Stage 1 — Fluid Flow Simulations (`simulation/`)**:
  - 9 **1D Sod / Riemann** simulation cases (6 `train`, 3 held-out unseen `test` cases across varying pressure ratios, initial velocities, a colliding two-shock case, and resolutions `nx = 300, 400, 600`), validated against Toro's exact analytical Riemann solver.
  - 6 **2D four-quadrant Riemann** cases (Lax-Liu Configs 3, 4, 6, 12 for `train`, plus unseen Config 15 and rotated/scaled Config 3 on `100x100` for `test`), each generated on both a standard grid and an exact 2× high-resolution reference grid.
  - Active default backend: **Clawpack 5.15.0 / PyClaw** (`--backend auto` → `pyclaw`, using compiled Fortran Riemann solvers `euler_with_efix_1D` and `euler_4wave_2D`). Pure-NumPy MUSCL-HLLC fallback remains available via `--backend numpy_hllc`.
- **Stage 2 — Preprocessing, Shock Labelling & Front Images (`preprocessing/`)**:
  - Strict numerical validation (`data_validation.py`): finiteness, positivity ($\rho, P > 0$), shape, and monotonic coordinates.
  - Leak-free feature extraction (`feature_extraction.py`): primitive state, Mach number, temperature/entropy proxies, spatial gradients, velocity divergence, vorticity, Ducros dilatation sensor, normalized compression, neighbor pressure/density ratios, Jameson shock sensor, and $\cos(\nabla P, \nabla \rho)$.
  - Reference-validated shock labelling (`shock_labelling.py`):
    - **1D**: exact analytical Riemann shock positions ($\pm 2.5\,\Delta x$, $P^*/P \ge 1.05$).
    - **2D**: evaluated strictly on the 2× high-resolution reference grid (compression + pressure jump + gradient alignment + Ducros contact/shear rejection), exact block-projected onto the standard grid, and cross-validated against exact 1D Riemann solutions on the four far-field outer boundary strips.
  - Annotated full-field plots & ML-ready shock/non-shock front image datasets (`generate_images.py`).

## Project Structure

```text
Shock_Front_Classification/
├── data/
│   ├── raw/
│   │   ├── sod_1d/              # Raw .npz snapshots, CSVs, metadata.json per case
│   │   └── riemann_2d/          # Standard + 2x reference .npz snapshots, CSVs, metadata.json
│   ├── processed/
│   │   ├── lesson1_synthetic_features.csv
│   │   ├── sod_features.csv
│   │   └── riemann2d_features.csv
│   └── labelled/
│       ├── sod_labelled.csv / .parquet
│       ├── riemann2d_labelled.csv / .parquet
│       ├── sod_labelled_summary.json
│       ├── riemann2d_labelled_summary.json
│       ├── dataset_schema.json  # Feature / meta / target contract for ML models
│       ├── masks_2d/            # Aligned coarse + fine shock masks & wave regions
│       └── images/
│           ├── sod_1d/{shock,non_shock}/*.png + image_manifest.csv
│           └── riemann_2d/{shock,non_shock}/*.png + image_manifest.csv
├── simulation/                  # Euler solvers, exact 1D solver, 1D & 2D generators
├── preprocessing/               # Validation, features, labelling, image generation
├── scripts/
│   └── run_pipeline.py          # One-command end-to-end runner
├── results/
│   └── plots/                   # Annotated 1D/2D figures, galleries, validation summary
├── models/                      # Reserved for Decision Tree, LDA, Naive Bayes, Random Forest
├── evaluation/                  # Reserved for Precision, Recall, F1, Confusion Matrix
└── dashboard/                   # Reserved for Streamlit dashboard
```

## Quick Start

Activate `.venv` in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the entire simulation + preprocessing + labelling + image pipeline:

```powershell
python -m scripts.run_pipeline
# Or choose backend explicitly:
python -m scripts.run_pipeline --backend pyclaw
python -m scripts.run_pipeline --backend numpy_hllc
```

Verify Conda and `gfortran` (installed outside `.venv` for future use):

```powershell
gfortran --version
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" --version
```

Optional Conda environment creation:

```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" env create -f environment.yml
```

Re-run only preprocessing, shock labelling, and image generation (reusing raw simulation outputs):

```powershell
python -m scripts.run_pipeline --skip-sim
```

## Notes for Downstream ML (`models/`, `evaluation/`, `dashboard/`)

See `data/labelled/dataset_schema.json` for exact column contracts:
- Use `feature_columns_1d` / `feature_columns_2d` as model inputs.
- **Do not** pass `wave_region`, `ref_shock_fraction`, or `simulation_id` as features.
- Split strictly using the `split` column (`train` vs `test`) so entire unseen simulation settings and grid resolutions are held out (avoid random cell-level splits).

## Next Planned Team Stages

- `models/`: Train Decision Tree (`DecisionTreeClassifier`), LDA, Naive Bayes, and Random Forest.
- `evaluation/`: Compare Precision, Recall, F1-score, and Confusion Matrices on held-out `test` cases.
- `dashboard/`: Build the interactive Streamlit dashboard.
