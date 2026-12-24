"""Run both 1D Sod Shock Tube and 2D Riemann simulation suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulation.riemann_2d import RAW_2D_DIR, run_all_riemann_2d_cases
from simulation.sod_shock_tube import RAW_SOD_DIR, run_all_sod_cases

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all 1D and 2D fluid simulations for Shock Front Classification."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy_hllc", "pyclaw"),
        default="auto",
        help="Simulation backend (default: auto).",
    )
    parser.add_argument(
        "--skip-2d", action="store_true", help="Run only 1D Sod simulations."
    )
    args = parser.parse_args()

    sod_meta = run_all_sod_cases(output_dir=RAW_SOD_DIR, backend=args.backend)
    r2d_meta = [] if args.skip_2d else run_all_riemann_2d_cases(
        output_dir=RAW_2D_DIR, backend=args.backend
    )

    manifest = {
        "sod_1d_cases": len(sod_meta),
        "riemann_2d_cases": len(r2d_meta),
        "sod_1d_ids": [m["config"]["simulation_id"] for m in sod_meta],
        "riemann_2d_ids": [m["config"]["simulation_id"] for m in r2d_meta],
    }
    raw_manifest = PROJECT_ROOT / "data" / "raw" / "manifest.json"
    raw_manifest.parent.mkdir(parents=True, exist_ok=True)
    raw_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved raw simulation manifest to {raw_manifest}")


if __name__ == "__main__":
    main()
