# Simulation Module (`simulation/`)

Generates reproducible 1D Sod Shock Tube and 2D four-quadrant Riemann problem
fluid-flow simulations for the **Shock Front Classification** project.

## Solver Backend

- **`pyclaw` (active default via `--backend auto`)**: Uses **Clawpack 5.15.0 / PyClaw**
  compiled natively on Windows Python 3.12 with MSYS2 **GNU Fortran (`gfortran`) 16.2.0**:
  - 1D: `riemann.euler_with_efix_1D` (2nd-order Roe solver with entropy fix & van Leer TVD limiter).
  - 2D: `riemann.euler_4wave_2D` (2nd-order wave-propagation solver with transverse waves & van Leer TVD limiter).
  - `pyclaw_env.py` automatically registers MinGW/MSYS2/Conda Fortran runtime DLL paths on Windows via `os.add_dll_directory`.
- **`numpy_hllc` (fallback)**: Pure vectorized NumPy 2nd-order MUSCL-HLLC finite-volume solver in `euler_solver.py` (selectable with `--backend numpy_hllc`).

Both backends write the exact same standardized `.npz`, CSV, and `metadata.json`
schema in dimensionless ideal-gas Euler units ($\gamma = 1.4$).

## Files

| File | Purpose |
|---|---|
| `pyclaw_env.py` | Registers Windows Fortran runtime DLL directories (`gfortran` / MSYS2 / Conda) and detects PyClaw availability |
| `euler_solver.py` | Fallback vectorized 1D & 2D MUSCL-HLLC compressible Euler finite-volume solvers |
| `exact_riemann.py` | Exact analytical 1D Riemann solver (Toro, Ch. 4) for validation & 1D ground-truth labelling |
| `sod_shock_tube.py` | 9-case 1D Sod/Riemann suite (6 train, 3 held-out unseen test cases including two-shock collision and different grid resolutions) |
| `riemann_2d.py` | 6-case 2D Lax-Liu four-quadrant Riemann suite (4 train, 2 held-out unseen test cases), each with a standard grid and an exact 2× high-resolution reference grid |
| `run_all.py` | Runs both 1D and 2D simulation suites and writes `data/raw/manifest.json` |

## Commands

```powershell
# Run both 1D and 2D suites (auto-selects installed PyClaw backend)
python -m simulation.run_all

# Run only 1D Sod Shock Tube suite
python -m simulation.sod_shock_tube

# Run only 2D Riemann suite
python -m simulation.riemann_2d

# Force PyClaw or pure-NumPy MUSCL-HLLC fallback backend
python -m simulation.run_all --backend pyclaw
python -m simulation.run_all --backend numpy_hllc
```
