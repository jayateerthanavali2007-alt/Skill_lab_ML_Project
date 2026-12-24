"""2D four-quadrant Riemann problem simulation generator.

Implements classic Lax & Liu (1998) / Schulz-Rinne 2D compressible Euler
configurations, including:
  - Config 3 (4 interacting shocks with Mach stems and slip lines)
  - Config 4 (4 shocks)
  - Config 6 (4 contact discontinuities / vortex sheets -- hard negative control)
  - Config 12 (2 shocks + 2 contact discontinuities)
  - Config 15 (held-out test: 2 contacts + 1 shock + 1 rarefaction)
  - Config 3 rotated/scaled (held-out test on a different grid resolution)

For EVERY configuration, the script produces:
  1. Standard-grid simulation (e.g., 128x128 or 100x100) for ML feature extraction.
  2. High-resolution reference simulation (exact 2x refinement: 256x256 or 200x200)
     used exclusively during preprocessing for validated reference shock labelling.

Backends:
  - numpy_hllc (default on Windows without Clawpack): vectorized 2nd-order
    MUSCL-HLLC finite-volume solver in simulation/euler_solver.py.
  - pyclaw: optional Clawpack PyClaw backend when clawpack is installed.
"""

from __future__ import annotations

import argparse
import json
import time as pytime
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from simulation.euler_solver import solve_euler_2d
from simulation.pyclaw_env import ensure_pyclaw_dll_paths, has_pyclaw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_2D_DIR = PROJECT_ROOT / "data" / "raw" / "riemann_2d"


@dataclass(frozen=True)
class QuadrantState:
    rho: float
    p: float
    u: float
    v: float


@dataclass(frozen=True)
class Riemann2DConfig:
    simulation_id: str
    description: str
    split: str  # "train" or "test"
    q1_ne: QuadrantState  # x >= x0, y >= y0
    q2_nw: QuadrantState  # x <  x0, y >= y0
    q3_sw: QuadrantState  # x <  x0, y <  y0
    q4_se: QuadrantState  # x >= x0, y <  y0
    nx: int
    ny: int
    ref_scale: int  # High-resolution reference multiplier (exact integer, e.g. 2)
    output_times: Sequence[float]
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    x0: float = 0.5
    y0: float = 0.5
    gamma: float = 1.4
    cfl: float = 0.42
    limiter: str = "vanleer"


DEFAULT_RIEMANN_2D_CASES: List[Riemann2DConfig] = [
    Riemann2DConfig(
        simulation_id="riemann2d_cfg3_train",
        description="Lax-Liu Config 3: 4 interacting shocks with Mach stems and roll-up slip lines",
        split="train",
        q1_ne=QuadrantState(rho=1.5, p=1.5, u=0.0, v=0.0),
        q2_nw=QuadrantState(rho=0.5323, p=0.3, u=1.206, v=0.0),
        q3_sw=QuadrantState(rho=0.138, p=0.029, u=1.206, v=1.206),
        q4_se=QuadrantState(rho=0.5323, p=0.3, u=0.0, v=1.206),
        nx=128,
        ny=128,
        ref_scale=2,
        output_times=(0.12, 0.20, 0.26),
    ),
    Riemann2DConfig(
        simulation_id="riemann2d_cfg4_train",
        description="Lax-Liu Config 4: 4 strong oblique shocks",
        split="train",
        q1_ne=QuadrantState(rho=1.1, p=1.1, u=0.0, v=0.0),
        q2_nw=QuadrantState(rho=0.5065, p=0.35, u=0.8939, v=0.0),
        q3_sw=QuadrantState(rho=1.1, p=1.1, u=0.8939, v=0.8939),
        q4_se=QuadrantState(rho=0.5065, p=0.35, u=0.0, v=0.8939),
        nx=128,
        ny=128,
        ref_scale=2,
        output_times=(0.12, 0.20),
    ),
    Riemann2DConfig(
        simulation_id="riemann2d_cfg6_train",
        description="Lax-Liu Config 6: 4 contact discontinuities / vortex sheets (hard negative control)",
        split="train",
        q1_ne=QuadrantState(rho=1.0, p=1.0, u=0.75, v=-0.5),
        q2_nw=QuadrantState(rho=2.0, p=1.0, u=0.75, v=0.5),
        q3_sw=QuadrantState(rho=1.0, p=1.0, u=-0.75, v=0.5),
        q4_se=QuadrantState(rho=3.0, p=1.0, u=-0.75, v=-0.5),
        nx=128,
        ny=128,
        ref_scale=2,
        output_times=(0.12, 0.20),
    ),
    Riemann2DConfig(
        simulation_id="riemann2d_cfg12_train",
        description="Lax-Liu Config 12: 2 shocks and 2 contact discontinuities",
        split="train",
        q1_ne=QuadrantState(rho=0.5313, p=0.4, u=0.0, v=0.0),
        q2_nw=QuadrantState(rho=1.0, p=1.0, u=0.7276, v=0.0),
        q3_sw=QuadrantState(rho=0.8, p=1.0, u=0.0, v=0.0),
        q4_se=QuadrantState(rho=1.0, p=1.0, u=0.0, v=0.7276),
        nx=128,
        ny=128,
        ref_scale=2,
        output_times=(0.12, 0.20),
    ),
    # Held-out unseen 2D configurations for generalization testing
    Riemann2DConfig(
        simulation_id="riemann2d_cfg15_test",
        description="Unseen Lax-Liu Config 15: 2 contact discontinuities, 1 shock, 1 rarefaction",
        split="test",
        q1_ne=QuadrantState(rho=1.0, p=1.0, u=0.1, v=-0.3),
        q2_nw=QuadrantState(rho=0.5197, p=0.4, u=-0.6259, v=-0.3),
        q3_sw=QuadrantState(rho=0.8, p=0.4, u=0.1, v=-0.3),
        q4_se=QuadrantState(rho=0.5313, p=0.4, u=0.1, v=0.4276),
        nx=128,
        ny=128,
        ref_scale=2,
        output_times=(0.12, 0.20),
    ),
    Riemann2DConfig(
        simulation_id="riemann2d_cfg3_rot_test",
        description="Unseen rotated/scaled 4-shock configuration on coarser grid (100x100, ref 200x200)",
        split="test",
        q1_ne=QuadrantState(rho=0.16, p=0.04, u=-1.1, v=-1.1),
        q2_nw=QuadrantState(rho=0.58, p=0.35, u=0.0, v=-1.1),
        q3_sw=QuadrantState(rho=1.8, p=1.8, u=0.0, v=0.0),
        q4_se=QuadrantState(rho=0.58, p=0.35, u=-1.1, v=0.0),
        nx=100,
        ny=100,
        ref_scale=2,
        output_times=(0.12, 0.20),
    ),
]


def _has_pyclaw() -> bool:
    return has_pyclaw()


def _build_initial_fields(
    cfg: Riemann2DConfig, nx: int, ny: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    dx = (cfg.x_max - cfg.x_min) / nx
    dy = (cfg.y_max - cfg.y_min) / ny
    x = cfg.x_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y = cfg.y_min + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    xx, yy = np.meshgrid(x, y)

    m_ne = (xx >= cfg.x0) & (yy >= cfg.y0)
    m_nw = (xx < cfg.x0) & (yy >= cfg.y0)
    m_sw = (xx < cfg.x0) & (yy < cfg.y0)
    m_se = (xx >= cfg.x0) & (yy < cfg.y0)

    rho = np.empty((ny, nx), dtype=np.float64)
    p = np.empty((ny, nx), dtype=np.float64)
    u = np.empty((ny, nx), dtype=np.float64)
    v = np.empty((ny, nx), dtype=np.float64)

    for mask, st in (
        (m_ne, cfg.q1_ne),
        (m_nw, cfg.q2_nw),
        (m_sw, cfg.q3_sw),
        (m_se, cfg.q4_se),
    ):
        rho[mask] = st.rho
        p[mask] = st.p
        u[mask] = st.u
        v[mask] = st.v

    return x, y, rho, u, v, p, dx, dy


def _run_pyclaw_2d(
    cfg: Riemann2DConfig, nx: int, ny: int
) -> Tuple[List[dict], np.ndarray, np.ndarray, float, float, int]:
    """Run 2D Euler simulation using Clawpack PyClaw (Fortran 4-wave Riemann solver)."""
    ensure_pyclaw_dll_paths()
    from clawpack import pyclaw, riemann

    solver = pyclaw.ClawSolver2D(riemann.euler_4wave_2D)
    solver.order = 2
    solver.limiters = pyclaw.limiters.tvd.vanleer
    solver.transverse_waves = 2
    solver.all_bcs = pyclaw.BC.extrap
    solver.cfl_max = 0.9
    solver.cfl_desired = cfg.cfl

    x_dim = pyclaw.Dimension(cfg.x_min, cfg.x_max, nx, name="x")
    y_dim = pyclaw.Dimension(cfg.y_min, cfg.y_max, ny, name="y")
    domain = pyclaw.Domain([x_dim, y_dim])
    state = pyclaw.State(domain, num_eqn=4)
    state.problem_data["gamma"] = cfg.gamma

    x, y, rho0, u0, v0, p0, dx, dy = _build_initial_fields(cfg, nx, ny)
    # PyClaw stores (num_eqn, nx, ny); transpose to our (ny, nx) convention
    state.q[0, :, :] = rho0.T
    state.q[1, :, :] = (rho0 * u0).T
    state.q[2, :, :] = (rho0 * v0).T
    state.q[3, :, :] = (p0 / (cfg.gamma - 1.0) + 0.5 * rho0 * (u0 * u0 + v0 * v0)).T

    target_times = sorted(float(t) for t in cfg.output_times)
    solution = pyclaw.Solution(state, domain)
    solver.setup(solution)

    snapshots: List[dict] = []
    for t_target in target_times:
        solver.evolve_to_time(solution, t_target)
        q = solution.state.q
        r = q[0, :, :].T.copy()
        vel_x = (q[1, :, :].T / r).copy()
        vel_y = (q[2, :, :].T / r).copy()
        pres = ((cfg.gamma - 1.0) * (q[3, :, :].T - 0.5 * r * (vel_x**2 + vel_y**2))).copy()
        snapshots.append(
            {
                "time": float(solution.t),
                "density": r,
                "velocity_x": vel_x,
                "velocity_y": vel_y,
                "pressure": pres,
            }
        )
    return snapshots, x, y, dx, dy, -1


def _run_grid(
    cfg: Riemann2DConfig, nx: int, ny: int, backend: str, label: str
) -> Tuple[List[dict], np.ndarray, np.ndarray, float, float, int, float]:
    t0 = pytime.perf_counter()
    if backend == "pyclaw":
        snaps, x, y, dx, dy, steps = _run_pyclaw_2d(cfg, nx, ny)
    else:
        x, y, rho0, u0, v0, p0, dx, dy = _build_initial_fields(cfg, nx, ny)
        snaps, steps = solve_euler_2d(
            x=x,
            y=y,
            rho0=rho0,
            u0=u0,
            v0=v0,
            p0=p0,
            output_times=cfg.output_times,
            gamma=cfg.gamma,
            cfl=cfg.cfl,
            limiter=cfg.limiter,
        )
    elapsed = pytime.perf_counter() - t0
    print(f"    [{label}] {nx}x{ny} done in {elapsed:.1f}s ({steps} steps)")
    return snaps, x, y, dx, dy, steps, elapsed


def run_riemann_2d_case(
    cfg: Riemann2DConfig,
    output_dir: Path = RAW_2D_DIR,
    backend: str = "auto",
) -> Dict:
    """Run standard and high-resolution reference 2D Riemann simulations."""
    if backend == "auto":
        chosen_backend = "pyclaw" if _has_pyclaw() else "numpy_hllc"
    elif backend == "pyclaw":
        if not _has_pyclaw():
            raise RuntimeError(
                "PyClaw (clawpack) is not installed in this environment. "
                "Use --backend numpy_hllc or install clawpack (typically via Conda or WSL)."
            )
        chosen_backend = "pyclaw"
    elif backend == "numpy_hllc":
        chosen_backend = "numpy_hllc"
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    print(f"[2D] {cfg.simulation_id} ({cfg.split}) | {cfg.description}")
    case_dir = output_dir / cfg.simulation_id
    std_dir = case_dir / "standard"
    ref_dir = case_dir / "reference"
    std_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    std_snaps, x_s, y_s, dx_s, dy_s, std_steps, std_sec = _run_grid(
        cfg, cfg.nx, cfg.ny, chosen_backend, "std"
    )
    ref_nx, ref_ny = cfg.nx * cfg.ref_scale, cfg.ny * cfg.ref_scale
    ref_snaps, x_r, y_r, dx_r, dy_r, ref_steps, ref_sec = _run_grid(
        cfg, ref_nx, ref_ny, chosen_backend, "ref"
    )

    xx_s, yy_s = np.meshgrid(x_s, y_s)
    snap_meta = []
    csv_chunks = []
    for idx, (s_snap, r_snap) in enumerate(zip(std_snaps, ref_snaps), start=1):
        t = s_snap["time"]
        std_path = std_dir / f"timestep_{idx:02d}.npz"
        ref_path = ref_dir / f"timestep_{idx:02d}.npz"

        np.savez_compressed(
            std_path,
            simulation_id=cfg.simulation_id,
            x=x_s,
            y=y_s,
            time=np.float64(t),
            dx=np.float64(dx_s),
            dy=np.float64(dy_s),
            gamma=np.float64(cfg.gamma),
            density=s_snap["density"],
            pressure=s_snap["pressure"],
            velocity_x=s_snap["velocity_x"],
            velocity_y=s_snap["velocity_y"],
        )
        np.savez_compressed(
            ref_path,
            simulation_id=cfg.simulation_id,
            x=x_r,
            y=y_r,
            time=np.float64(t),
            dx=np.float64(dx_r),
            dy=np.float64(dy_r),
            gamma=np.float64(cfg.gamma),
            density=r_snap["density"],
            pressure=r_snap["pressure"],
            velocity_x=r_snap["velocity_x"],
            velocity_y=r_snap["velocity_y"],
        )

        # Compute coarse-vs-block-averaged-fine L1 difference for refinement verification
        k = cfg.ref_scale
        rho_r_avg = r_snap["density"].reshape(cfg.ny, k, cfg.nx, k).mean(axis=(1, 3))
        p_r_avg = r_snap["pressure"].reshape(cfg.ny, k, cfg.nx, k).mean(axis=(1, 3))
        l1_rho = float(np.mean(np.abs(s_snap["density"] - rho_r_avg)))
        l1_p = float(np.mean(np.abs(s_snap["pressure"] - p_r_avg)))

        snap_meta.append(
            {
                "time": t,
                "standard_file": f"standard/{std_path.name}",
                "reference_file": f"reference/{ref_path.name}",
                "coarse_vs_ref_l1_density": l1_rho,
                "coarse_vs_ref_l1_pressure": l1_p,
                "pressure_min": float(np.min(s_snap["pressure"])),
                "pressure_max": float(np.max(s_snap["pressure"])),
                "density_min": float(np.min(s_snap["density"])),
                "density_max": float(np.max(s_snap["density"])),
            }
        )

        csv_chunks.append(
            pd.DataFrame(
                {
                    "simulation_id": cfg.simulation_id,
                    "split": cfg.split,
                    "time": t,
                    "x": xx_s.ravel(),
                    "y": yy_s.ravel(),
                    "dx": dx_s,
                    "dy": dy_s,
                    "pressure": s_snap["pressure"].ravel(),
                    "density": s_snap["density"].ravel(),
                    "velocity_x": s_snap["velocity_x"].ravel(),
                    "velocity_y": s_snap["velocity_y"].ravel(),
                }
            )
        )

    raw_csv_path = case_dir / f"{cfg.simulation_id}_raw.csv"
    pd.concat(csv_chunks, ignore_index=True).to_csv(raw_csv_path, index=False)

    metadata = {
        "config": asdict(cfg),
        "backend": chosen_backend,
        "standard_grid": {"nx": cfg.nx, "ny": cfg.ny, "dx": dx_s, "dy": dy_s, "steps": std_steps, "seconds": std_sec},
        "reference_grid": {"nx": ref_nx, "ny": ref_ny, "dx": dx_r, "dy": dy_r, "steps": ref_steps, "seconds": ref_sec},
        "units": "dimensionless ideal-gas Euler units",
        "snapshots": snap_meta,
        "raw_csv": raw_csv_path.name,
    }
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def run_all_riemann_2d_cases(
    output_dir: Path = RAW_2D_DIR, backend: str = "auto"
) -> List[dict]:
    """Generate all configured 2D Riemann simulations and reference grids."""
    results = []
    for cfg in DEFAULT_RIEMANN_2D_CASES:
        results.append(run_riemann_2d_case(cfg, output_dir=output_dir, backend=backend))

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2D Riemann simulations.")
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy_hllc", "pyclaw"),
        default="auto",
        help="Simulation backend (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_2D_DIR,
        help="Directory to write raw 2D simulation outputs.",
    )
    args = parser.parse_args()
    run_all_riemann_2d_cases(output_dir=args.output_dir, backend=args.backend)


if __name__ == "__main__":
    main()
