"""1D Sod Shock Tube and generalized Riemann simulation generator.

Generates multiple 1D compressible Euler simulation cases (standard Sod, strong
Sod, reversed Sod, moving-shock, Lax shock tube, and unseen test cases including
a two-shock collision and different grid resolutions) with an explicit
simulation-level train/test split to prevent spatial data leakage.

Backends:
  - numpy_hllc (default on Windows without Clawpack): vectorized 2nd-order
    MUSCL-HLLC finite-volume solver in simulation/euler_solver.py.
  - pyclaw: optional Clawpack PyClaw backend when clawpack is installed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

from simulation.euler_solver import solve_euler_1d
from simulation.exact_riemann import sample_exact_riemann, solve_exact_riemann
from simulation.pyclaw_env import ensure_pyclaw_dll_paths, has_pyclaw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SOD_DIR = PROJECT_ROOT / "data" / "raw" / "sod_1d"


@dataclass(frozen=True)
class SodCaseConfig:
    simulation_id: str
    description: str
    split: str  # "train" or "test"
    rho_l: float
    p_l: float
    u_l: float
    rho_r: float
    p_r: float
    u_r: float
    nx: int
    output_times: Sequence[float]
    x_min: float = 0.0
    x_max: float = 1.0
    x0: float = 0.5
    gamma: float = 1.4
    cfl: float = 0.45
    limiter: str = "vanleer"


DEFAULT_SOD_CASES: List[SodCaseConfig] = [
    SodCaseConfig(
        simulation_id="sod_classic_train",
        description="Classic Sod shock tube (left rarefaction, contact, right shock)",
        split="train",
        rho_l=1.0,
        p_l=1.0,
        u_l=0.0,
        rho_r=0.125,
        p_r=0.1,
        u_r=0.0,
        nx=400,
        output_times=(0.08, 0.12, 0.16, 0.20),
    ),
    SodCaseConfig(
        simulation_id="sod_moderate_train",
        description="Moderate pressure-ratio Sod tube",
        split="train",
        rho_l=1.0,
        p_l=1.0,
        u_l=0.0,
        rho_r=0.25,
        p_r=0.2,
        u_r=0.0,
        nx=400,
        output_times=(0.08, 0.12, 0.16, 0.20),
    ),
    SodCaseConfig(
        simulation_id="sod_strong_train",
        description="Strong shock-tube case (50:1 pressure ratio)",
        split="train",
        rho_l=2.0,
        p_l=5.0,
        u_l=0.0,
        rho_r=0.2,
        p_r=0.1,
        u_r=0.0,
        nx=400,
        output_times=(0.04, 0.06, 0.08, 0.10),
    ),
    SodCaseConfig(
        simulation_id="sod_reversed_train",
        description="Reversed Sod shock tube (left-moving shock, right rarefaction)",
        split="train",
        rho_l=0.125,
        p_l=0.1,
        u_l=0.0,
        rho_r=1.0,
        p_r=1.0,
        u_r=0.0,
        nx=400,
        output_times=(0.08, 0.12, 0.16, 0.20),
    ),
    SodCaseConfig(
        simulation_id="sod_moving_train",
        description="Non-zero initial velocity Sod-like Riemann problem",
        split="train",
        rho_l=1.0,
        p_l=2.0,
        u_l=0.5,
        rho_r=0.3,
        p_r=0.2,
        u_r=-0.2,
        nx=400,
        output_times=(0.06, 0.10, 0.14),
    ),
    SodCaseConfig(
        simulation_id="sod_lax_train",
        description="Classic Lax shock tube (strong contact discontinuity and right shock)",
        split="train",
        rho_l=0.445,
        p_l=3.528,
        u_l=0.698,
        rho_r=0.5,
        p_r=0.571,
        u_r=0.0,
        nx=400,
        output_times=(0.05, 0.08, 0.11, 0.14),
    ),
    # Held-out simulation settings for generalization testing (no cell-level leakage)
    SodCaseConfig(
        simulation_id="sod_unseen_coarse_test",
        description="Unseen initial state on coarser grid (nx=300)",
        split="test",
        rho_l=1.5,
        p_l=2.5,
        u_l=0.0,
        rho_r=0.15,
        p_r=0.15,
        u_r=0.0,
        nx=300,
        output_times=(0.06, 0.10, 0.14),
    ),
    SodCaseConfig(
        simulation_id="sod_unseen_two_shock_test",
        description="Unseen colliding-flow Riemann problem generating TWO shocks and a contact",
        split="test",
        rho_l=1.0,
        p_l=1.0,
        u_l=1.2,
        rho_r=0.8,
        p_r=0.6,
        u_r=-1.0,
        nx=400,
        output_times=(0.06, 0.10, 0.14),
    ),
    SodCaseConfig(
        simulation_id="sod_unseen_fine_test",
        description="Unseen initial state on finer grid (nx=600) for resolution invariance",
        split="test",
        rho_l=1.2,
        p_l=1.4,
        u_l=0.2,
        rho_r=0.2,
        p_r=0.12,
        u_r=0.0,
        nx=600,
        output_times=(0.08, 0.12, 0.16),
    ),
]


def _has_pyclaw() -> bool:
    return has_pyclaw()


def _run_pyclaw_1d(cfg: SodCaseConfig, x: np.ndarray) -> tuple[list[dict], int]:
    """Run 1D Euler simulation using Clawpack PyClaw (Fortran Roe solver with entropy fix)."""
    ensure_pyclaw_dll_paths()
    from clawpack import pyclaw, riemann

    solver = pyclaw.ClawSolver1D(riemann.euler_with_efix_1D)
    solver.order = 2
    solver.limiters = pyclaw.limiters.tvd.vanleer
    solver.bc_lower[0] = pyclaw.BC.extrap
    solver.bc_upper[0] = pyclaw.BC.extrap
    solver.cfl_max = 0.9
    solver.cfl_desired = cfg.cfl

    x_dim = pyclaw.Dimension(cfg.x_min, cfg.x_max, cfg.nx, name="x")
    domain = pyclaw.Domain([x_dim])
    state = pyclaw.State(domain, num_eqn=3)
    state.problem_data["gamma"] = cfg.gamma

    xc = state.grid.x.centers
    rho = np.where(xc < cfg.x0, cfg.rho_l, cfg.rho_r)
    u = np.where(xc < cfg.x0, cfg.u_l, cfg.u_r)
    p = np.where(xc < cfg.x0, cfg.p_l, cfg.p_r)

    state.q[0, :] = rho
    state.q[1, :] = rho * u
    state.q[2, :] = p / (cfg.gamma - 1.0) + 0.5 * rho * u * u

    target_times = sorted(float(t) for t in cfg.output_times)
    solution = pyclaw.Solution(state, domain)
    solver.setup(solution)

    snapshots: list[dict] = []
    for t_target in target_times:
        solver.evolve_to_time(solution, t_target)
        q = solution.state.q
        r = q[0, :].copy()
        vel = q[1, :] / r
        pres = (cfg.gamma - 1.0) * (q[2, :] - 0.5 * r * vel * vel)
        snapshots.append(
            {
                "time": float(solution.t),
                "density": r,
                "velocity": vel,
                "pressure": pres,
            }
        )
    return snapshots, -1


def run_sod_case(
    cfg: SodCaseConfig,
    output_dir: Path = RAW_SOD_DIR,
    backend: str = "auto",
) -> dict:
    """Run one 1D Sod/Riemann case, validate against exact solution, and save raw outputs."""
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

    dx = (cfg.x_max - cfg.x_min) / cfg.nx
    x = cfg.x_min + (np.arange(cfg.nx, dtype=np.float64) + 0.5) * dx
    rho0 = np.where(x < cfg.x0, cfg.rho_l, cfg.rho_r)
    u0 = np.where(x < cfg.x0, cfg.u_l, cfg.u_r)
    p0 = np.where(x < cfg.x0, cfg.p_l, cfg.p_r)

    exact_sol = solve_exact_riemann(
        rho_l=cfg.rho_l,
        u_l=cfg.u_l,
        p_l=cfg.p_l,
        rho_r=cfg.rho_r,
        u_r=cfg.u_r,
        p_r=cfg.p_r,
        gamma=cfg.gamma,
    )

    # Confirm all waves remain well inside the computational domain
    t_final = float(max(cfg.output_times))
    final_waves = exact_sol.wave_positions(cfg.x0, t_final)
    wave_xs = [final_waves["contact_x"]]
    for sh in final_waves["shocks"]:
        wave_xs.append(sh["x"])
    for rf in final_waves["rarefactions"]:
        wave_xs.extend([rf["x_head"], rf["x_tail"]])
    if min(wave_xs) <= cfg.x_min + 0.02 or max(wave_xs) >= cfg.x_max - 0.02:
        raise ValueError(
            f"Case {cfg.simulation_id}: waves reach domain boundary at t={t_final} "
            f"(min_x={min(wave_xs):.3f}, max_x={max(wave_xs):.3f}). Shorten output_times."
        )

    if chosen_backend == "pyclaw":
        snapshots, total_steps = _run_pyclaw_1d(cfg, x)
    else:
        snapshots, total_steps = solve_euler_1d(
            x=x,
            rho0=rho0,
            u0=u0,
            p0=p0,
            output_times=cfg.output_times,
            gamma=cfg.gamma,
            cfl=cfg.cfl,
            limiter=cfg.limiter,
        )

    case_dir = output_dir / cfg.simulation_id
    case_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    snapshot_meta = []
    for idx, snap in enumerate(snapshots, start=1):
        t = snap["time"]
        rho_ex, u_ex, p_ex = sample_exact_riemann(exact_sol, x, cfg.x0, t)
        waves = exact_sol.wave_positions(cfg.x0, t)

        l1_rho = float(np.mean(np.abs(snap["density"] - rho_ex)))
        l1_p = float(np.mean(np.abs(snap["pressure"] - p_ex)))
        l1_u = float(np.mean(np.abs(snap["velocity"] - u_ex)))

        npz_path = case_dir / f"timestep_{idx:02d}.npz"
        np.savez_compressed(
            npz_path,
            simulation_id=cfg.simulation_id,
            x=x,
            time=np.float64(t),
            dx=np.float64(dx),
            gamma=np.float64(cfg.gamma),
            density=snap["density"],
            pressure=snap["pressure"],
            velocity=snap["velocity"],
            exact_density=rho_ex,
            exact_pressure=p_ex,
            exact_velocity=u_ex,
        )

        snapshot_meta.append(
            {
                "file": npz_path.name,
                "time": t,
                "l1_error_density": l1_rho,
                "l1_error_pressure": l1_p,
                "l1_error_velocity": l1_u,
                "waves": waves,
            }
        )

        for cell_idx in range(cfg.nx):
            rows.append(
                {
                    "simulation_id": cfg.simulation_id,
                    "split": cfg.split,
                    "cell_id": cell_idx,
                    "time": t,
                    "x": float(x[cell_idx]),
                    "y": 0.0,
                    "dx": float(dx),
                    "pressure": float(snap["pressure"][cell_idx]),
                    "density": float(snap["density"][cell_idx]),
                    "velocity_x": float(snap["velocity"][cell_idx]),
                    "velocity_y": 0.0,
                    "exact_pressure": float(p_ex[cell_idx]),
                    "exact_density": float(rho_ex[cell_idx]),
                    "exact_velocity_x": float(u_ex[cell_idx]),
                }
            )

    raw_csv_path = case_dir / f"{cfg.simulation_id}_raw.csv"
    pd.DataFrame(rows).to_csv(raw_csv_path, index=False)

    metadata = {
        "config": asdict(cfg),
        "backend": chosen_backend,
        "dx": dx,
        "total_steps": total_steps,
        "units": "dimensionless ideal-gas Euler units",
        "exact_solution": {
            "p_star": exact_sol.p_star,
            "u_star": exact_sol.u_star,
            "rho_star_left": exact_sol.rho_star_l,
            "rho_star_right": exact_sol.rho_star_r,
            "left_wave": exact_sol.left_wave,
            "right_wave": exact_sol.right_wave,
            "left_speeds": list(exact_sol.left_speeds),
            "right_speeds": list(exact_sol.right_speeds),
            "contact_speed": exact_sol.contact_speed,
            "left_shock_pressure_ratio": exact_sol.left_shock_ratio,
            "right_shock_pressure_ratio": exact_sol.right_shock_ratio,
        },
        "snapshots": snapshot_meta,
        "raw_csv": raw_csv_path.name,
    }
    meta_path = case_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def run_all_sod_cases(
    output_dir: Path = RAW_SOD_DIR, backend: str = "auto"
) -> list[dict]:
    """Generate all configured 1D Sod/Riemann simulations."""
    results = []
    for cfg in DEFAULT_SOD_CASES:
        meta = run_sod_case(cfg, output_dir=output_dir, backend=backend)
        last = meta["snapshots"][-1]
        print(
            f"[1D] {cfg.simulation_id:26s} ({cfg.split:5s}) | "
            f"backend={meta['backend']} | waves={meta['exact_solution']['left_wave']}/"
            f"{meta['exact_solution']['right_wave']} | "
            f"L1(rho)={last['l1_error_density']:.4e} | L1(p)={last['l1_error_pressure']:.4e}"
        )
        results.append(meta)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "manifest.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1D Sod Shock Tube simulations.")
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy_hllc", "pyclaw"),
        default="auto",
        help="Simulation backend (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_SOD_DIR,
        help="Directory to write raw 1D simulation outputs.",
    )
    args = parser.parse_args()
    run_all_sod_cases(output_dir=args.output_dir, backend=args.backend)


if __name__ == "__main__":
    main()
