"""End-to-end runner for simulations, preprocessing, shock labelling, and images."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from preprocessing.generate_images import (
    generate_2d_plots_and_images,
    generate_patch_galleries,
    generate_sod_plots_and_images,
    generate_validation_summary,
)
from preprocessing.shock_labelling import (
    LABELLED_DIR,
    process_all_riemann_2d,
    process_all_sod_1d,
    write_dataset_schema,
)
from simulation.riemann_2d import RAW_2D_DIR, run_all_riemann_2d_cases
from simulation.sod_shock_tube import RAW_SOD_DIR, run_all_sod_cases

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full simulation + preprocessing + shock labelling + image pipeline."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy_hllc", "pyclaw"),
        default="auto",
        help="Fluid solver backend (default: auto).",
    )
    parser.add_argument(
        "--skip-sim",
        action="store_true",
        help="Skip simulations and re-run only preprocessing, labelling, and images.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    if not args.skip_sim:
        print("=== Stage 1: Running 1D Sod Shock Tube simulations ===")
        sod_meta = run_all_sod_cases(output_dir=RAW_SOD_DIR, backend=args.backend)
        print("\n=== Stage 2: Running 2D Riemann simulations (standard + 2x reference) ===")
        r2d_meta = run_all_riemann_2d_cases(output_dir=RAW_2D_DIR, backend=args.backend)
        raw_manifest = {
            "sod_1d_cases": len(sod_meta),
            "riemann_2d_cases": len(r2d_meta),
            "sod_1d_ids": [m["config"]["simulation_id"] for m in sod_meta],
            "riemann_2d_ids": [m["config"]["simulation_id"] for m in r2d_meta],
        }
        (PROJECT_ROOT / "data" / "raw" / "manifest.json").write_text(
            json.dumps(raw_manifest, indent=2), encoding="utf-8"
        )

    print("\n=== Stage 3: Extracting features and generating validated shock labels ===")
    process_all_sod_1d()
    process_all_riemann_2d()
    schema_path = write_dataset_schema(LABELLED_DIR)
    print(f"Schema saved: {schema_path}")

    print("\n=== Stage 4: Generating annotated plots and labelled front images ===")
    rows_1d = generate_sod_plots_and_images()
    rows_2d = generate_2d_plots_and_images()
    generate_patch_galleries(rows_2d, rows_1d)
    generate_validation_summary()

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Pipeline completed cleanly in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()
