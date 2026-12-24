"""Physics-based, reference-validated shock labelling for 1D and 2D simulations.

1D Sod / Riemann labelling:
  - Uses the exact analytical Riemann solver (simulation/exact_riemann.py) to
    locate true compressive shock fronts, contact discontinuities, and
    rarefaction fans.
  - Labels a cell shock_label=1 iff it lies within +/- half_width_cells * dx of
    an exact shock location whose pressure ratio exceeds min_shock_pressure_ratio.
  - Contact discontinuities and rarefactions are explicitly tagged in the
    diagnostic column `wave_region` and receive shock_label=0.

2D Riemann labelling:
  - Computes physical shock-detection criteria STRICTLY on the 2x higher-resolution
    reference simulation (NOT on the coarse ML grid):
      1. Compressive flow: velocity divergence < 0 and normalized compression
         (-div_u * h_ref / a_ref) >= min_norm_compression.
      2. Significant pressure jump: max neighbor pressure ratio >= min_p_ratio.
      3. Shock thermo-alignment: cos(grad_p, grad_rho) >= min_grad_alignment
         (shocks compress and raise pressure & density together).
      4. Contact / slip-line rejection: Ducros dilatation sensor >= min_ducros
         (rejects shear layers / vortex sheets dominated by vorticity).
  - Projects the validated reference shock mask onto the standard grid by exact
    block aggregation (any shock cell in the k x k fine block marks the coarse
    cell as shock_label=1).
  - Validates the 2D physical shock labeler against EXACT 1D analytical Riemann
    solutions along the four outer boundary strips (far from the central 4-way
    wave interaction zone)!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from preprocessing.feature_extraction import (
    FEATURE_COLUMNS_1D,
    FEATURE_COLUMNS_2D,
    META_COLUMNS,
    TARGET_COLUMN,
    compute_2d_field_diagnostics,
    extract_1d_features,
    extract_2d_features,
)
from simulation.exact_riemann import solve_exact_riemann

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SOD_DIR = PROJECT_ROOT / "data" / "raw" / "sod_1d"
RAW_2D_DIR = PROJECT_ROOT / "data" / "raw" / "riemann_2d"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LABELLED_DIR = PROJECT_ROOT / "data" / "labelled"


# ---------------------------------------------------------------------------
# 1D Exact-Reference Shock Labelling
# ---------------------------------------------------------------------------

def label_1d_snapshot(
    x: np.ndarray,
    dx: float,
    time_value: float,
    cfg: dict,
    *,
    half_width_cells: float = 2.5,
    contact_half_width_cells: float = 2.5,
    min_shock_pressure_ratio: float = 1.05,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Label 1D cells using the exact analytical Riemann solution."""
    sol = solve_exact_riemann(
        rho_l=cfg["rho_l"],
        u_l=cfg["u_l"],
        p_l=cfg["p_l"],
        rho_r=cfg["rho_r"],
        u_r=cfg["u_r"],
        p_r=cfg["p_r"],
        gamma=cfg["gamma"],
    )
    waves = sol.wave_positions(cfg["x0"], time_value)

    labels = np.zeros(len(x), dtype=np.int64)
    region = np.full(len(x), "smooth", dtype=object)

    # Tag rarefaction fan(s) (non-shock)
    for rf in waves["rarefactions"]:
        lo = min(rf["x_head"], rf["x_tail"]) - 0.5 * dx
        hi = max(rf["x_head"], rf["x_tail"]) + 0.5 * dx
        mask_rf = (x >= lo) & (x <= hi)
        region[mask_rf] = "rarefaction"

    # Tag contact discontinuity (non-shock!)
    c_tol = contact_half_width_cells * dx
    mask_c = np.abs(x - waves["contact_x"]) <= c_tol
    region[mask_c] = "contact"

    # Tag true shock wave(s)
    s_tol = half_width_cells * dx
    for sh in waves["shocks"]:
        if sh["pressure_ratio"] >= min_shock_pressure_ratio:
            mask_s = np.abs(x - sh["x"]) <= s_tol
            labels[mask_s] = 1
            region[mask_s] = "shock"

    return labels, region, waves


def process_all_sod_1d(
    raw_dir: Path = RAW_SOD_DIR,
    processed_dir: Path = PROCESSED_DIR,
    labelled_dir: Path = LABELLED_DIR,
) -> dict:
    """Process and label all 1D Sod Shock Tube simulations."""
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"1D raw manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    processed_dir.mkdir(parents=True, exist_ok=True)
    labelled_dir.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    case_summaries: List[dict] = []

    for meta in manifest:
        cfg = meta["config"]
        sim_id = cfg["simulation_id"]
        case_dir = raw_dir / sim_id

        sim_shock = 0
        sim_total = 0
        for snap_info in meta["snapshots"]:
            data = np.load(case_dir / snap_info["file"])
            x = data["x"]
            dx = float(data["dx"])
            t = float(data["time"])
            gamma = float(data["gamma"])

            feat_df = extract_1d_features(
                x=x,
                pressure=data["pressure"],
                density=data["density"],
                velocity_x=data["velocity"],
                simulation_id=sim_id,
                split=cfg["split"],
                time_value=t,
                gamma=gamma,
            )

            labels, region, _ = label_1d_snapshot(x, dx, t, cfg)
            feat_df["wave_region"] = region
            feat_df[TARGET_COLUMN] = labels
            frames.append(feat_df)

            sim_shock += int(labels.sum())
            sim_total += int(len(labels))

        case_summaries.append(
            {
                "simulation_id": sim_id,
                "split": cfg["split"],
                "nx": cfg["nx"],
                "num_snapshots": len(meta["snapshots"]),
                "total_cells": sim_total,
                "shock_cells": sim_shock,
                "non_shock_cells": sim_total - sim_shock,
                "shock_fraction": sim_shock / max(sim_total, 1),
                "left_wave": meta["exact_solution"]["left_wave"],
                "right_wave": meta["exact_solution"]["right_wave"],
            }
        )

    full_df = pd.concat(frames, ignore_index=True)

    # Processed (unlabelled features only)
    proc_cols = META_COLUMNS + FEATURE_COLUMNS_1D
    full_df[proc_cols].to_csv(processed_dir / "sod_features.csv", index=False)

    # Labelled dataset (features + diagnostic wave_region + shock_label)
    lbl_cols = META_COLUMNS + FEATURE_COLUMNS_1D + ["wave_region", TARGET_COLUMN]
    full_df[lbl_cols].to_csv(labelled_dir / "sod_labelled.csv", index=False)
    full_df[lbl_cols].to_parquet(labelled_dir / "sod_labelled.parquet", index=False)

    summary = {
        "dimension": "1d",
        "total_rows": int(len(full_df)),
        "shock_rows": int(full_df[TARGET_COLUMN].sum()),
        "non_shock_rows": int((full_df[TARGET_COLUMN] == 0).sum()),
        "train_rows": int((full_df["split"] == "train").sum()),
        "test_rows": int((full_df["split"] == "test").sum()),
        "wave_region_counts": {
            k: int(v) for k, v in full_df["wave_region"].value_counts().items()
        },
        "labelling_method": "Exact analytical 1D Riemann solver (Toro Ch. 4), +/-2.5 dx around exact shock with p_star/p_side >= 1.05",
        "cases": case_summaries,
    }
    (labelled_dir / "sod_labelled_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Label 1D] {summary['total_rows']} rows | shock={summary['shock_rows']} "
        f"({100 * summary['shock_rows'] / summary['total_rows']:.2f}%) | "
        f"regions={summary['wave_region_counts']}"
    )
    return summary


# ---------------------------------------------------------------------------
# 2D High-Resolution Reference Shock Labelling + Far-Field Analytical Check
# ---------------------------------------------------------------------------

def label_2d_reference_field(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    pressure_ref: np.ndarray,
    density_ref: np.ndarray,
    velocity_x_ref: np.ndarray,
    velocity_y_ref: np.ndarray,
    gamma: float = 1.4,
    *,
    min_norm_compression: float = 0.035,
    min_p_ratio: float = 1.08,
    min_grad_alignment: float = 0.45,
    min_ducros: float = 0.35,
    contact_rho_ratio: float = 1.06,
) -> Tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Classify every fine-reference 2D cell using physical shock-detection criteria."""
    diag = compute_2d_field_diagnostics(
        x_ref, y_ref, pressure_ref, density_ref, velocity_x_ref, velocity_y_ref, gamma=gamma
    )

    # Physical shock criteria:
    # 1. Strong compression (excludes rarefactions where div_u > 0)
    is_compressive = diag["normalized_compression"] >= min_norm_compression
    # 2. Meaningful local pressure jump (excludes pure contacts where p is continuous)
    has_p_jump = diag["pressure_ratio_max"] >= min_p_ratio
    # 3. Pressure & density gradients aligned in the same direction
    is_aligned = diag["grad_p_dot_grad_rho_cos"] >= min_grad_alignment
    # 4. Dilatation dominates vorticity (Ducros criterion excludes slip lines / vortex sheets)
    is_dilatational = diag["ducros_sensor"] >= min_ducros

    shock_mask_ref = (is_compressive & has_p_jump & is_aligned & is_dilatational).astype(
        np.int64
    )

    region_ref = np.full(pressure_ref.shape, "smooth", dtype=object)
    # Expansion / rarefaction fan
    expansion_mask = (diag["normalized_compression"] <= -0.025) & (shock_mask_ref == 0)
    region_ref[expansion_mask] = "expansion"
    # Contact discontinuity / slip line: sharp density jump or vorticity with weak/no shock
    contact_mask = (shock_mask_ref == 0) & (
        (diag["density_ratio_max"] >= contact_rho_ratio) & (diag["pressure_ratio_max"] < min_p_ratio)
        | ((diag["ducros_sensor"] < min_ducros) & (diag["vorticity_mag"] * float(diag["dx"][0, 0]) / (diag["sound_speed"] + 1e-12) >= 0.04))
    )
    region_ref[contact_mask] = "contact_or_shear"
    region_ref[shock_mask_ref == 1] = "shock"

    return shock_mask_ref, region_ref, diag


def _validate_2d_boundaries_against_exact(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    shock_mask_ref: np.ndarray,
    cfg: dict,
    t: float,
) -> dict:
    """Validate 2D reference shock mask on outer strips using exact 1D Riemann solutions.

    Far from the central quadrant intersection (x0, y0), each of the four outer
    interfaces behaves as a pure 1D Riemann problem with exact shock / contact /
    rarefaction positions.
    """
    dx_ref = float(x_ref[1] - x_ref[0])
    dy_ref = float(y_ref[1] - y_ref[0])
    gamma = float(cfg["gamma"])
    x0, y0 = float(cfg["x0"]), float(cfg["y0"])

    # Four outer strips: (name, left_state, right_state, coord_array, d_coord, origin, strip_mask_vals)
    q1, q2, q3, q4 = cfg["q1_ne"], cfg["q2_nw"], cfg["q3_sw"], cfg["q4_se"]
    strips = [
        # North interface (Q2 left, Q1 right) near top edge y in [0.88, 0.96]
        ("north_Q2_Q1", q2["rho"], q2["u"], q2["p"], q1["rho"], q1["u"], q1["p"], x_ref, dx_ref, x0, "row", (y_ref >= 0.88) & (y_ref <= 0.96)),
        # South interface (Q3 left, Q4 right) near bottom edge y in [0.04, 0.12]
        ("south_Q3_Q4", q3["rho"], q3["u"], q3["p"], q4["rho"], q4["u"], q4["p"], x_ref, dx_ref, x0, "row", (y_ref >= 0.04) & (y_ref <= 0.12)),
        # West interface (Q3 bottom, Q2 top) near left edge x in [0.04, 0.12]
        ("west_Q3_Q2", q3["rho"], q3["v"], q3["p"], q2["rho"], q2["v"], q2["p"], y_ref, dy_ref, y0, "col", (x_ref >= 0.04) & (x_ref <= 0.12)),
        # East interface (Q4 bottom, Q1 top) near right edge x in [0.88, 0.96]
        ("east_Q4_Q1", q4["rho"], q4["v"], q4["p"], q1["rho"], q1["v"], q1["p"], y_ref, dy_ref, y0, "col", (x_ref >= 0.88) & (x_ref <= 0.96)),
    ]

    tp = fp = fn = tn = 0
    contact_fp = 0
    contact_total = 0
    per_strip = []

    for name, rl, ul, pl, rr, ur, pr, coord, dc, c0, orient, idx_mask in strips:
        if not np.any(idx_mask):
            continue
        sol = solve_exact_riemann(rl, ul, pl, rr, ur, pr, gamma=gamma)
        waves = sol.wave_positions(c0, t)

        # Ground-truth shock zone (+/- 3.0 fine cells covers TVD profile cleanly)
        gt = np.zeros(len(coord), dtype=np.int64)
        for sh in waves["shocks"]:
            if sh["pressure_ratio"] >= 1.05:
                gt[np.abs(coord - sh["x"]) <= 3.0 * dc] = 1
        contact_zone = (np.abs(coord - waves["contact_x"]) <= 3.0 * dc) & (gt == 0)

        # Observed reference mask along strip
        if orient == "row":
            obs_strip = shock_mask_ref[idx_mask, :]
        else:
            obs_strip = shock_mask_ref[:, idx_mask].T

        gt_2d = np.broadcast_to(gt, obs_strip.shape)
        c_2d = np.broadcast_to(contact_zone, obs_strip.shape)

        stp = int(np.sum((obs_strip == 1) & (gt_2d == 1)))
        sfp = int(np.sum((obs_strip == 1) & (gt_2d == 0)))
        sfn = int(np.sum((obs_strip == 0) & (gt_2d == 1)))
        stn = int(np.sum((obs_strip == 0) & (gt_2d == 0)))

        tp += stp
        fp += sfp
        fn += sfn
        tn += stn
        contact_fp += int(np.sum((obs_strip == 1) & c_2d))
        contact_total += int(np.sum(c_2d))

        per_strip.append(
            {
                "strip": name,
                "waves": f"{sol.left_wave}/{sol.right_wave}",
                "tp": stp,
                "fp": sfp,
                "fn": sfn,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    contact_fpr = contact_fp / contact_total if contact_total > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "contact_false_positive_rate": contact_fpr,
        "contact_cells_checked": contact_total,
        "strips": per_strip,
    }


def _aggregate_region_block(region_ref: np.ndarray, k: int) -> np.ndarray:
    """Reduce (ny*k, nx*k) fine wave-region tags to (ny, nx) by physical priority."""
    ny_c = region_ref.shape[0] // k
    nx_c = region_ref.shape[1] // k
    blocks = region_ref.reshape(ny_c, k, nx_c, k).transpose(0, 2, 1, 3).reshape(ny_c, nx_c, k * k)

    out = np.full((ny_c, nx_c), "smooth", dtype=object)
    out[np.any(blocks == "expansion", axis=2)] = "expansion"
    out[np.any(blocks == "contact_or_shear", axis=2)] = "contact_or_shear"
    out[np.any(blocks == "shock", axis=2)] = "shock"
    return out


def process_all_riemann_2d(
    raw_dir: Path = RAW_2D_DIR,
    processed_dir: Path = PROCESSED_DIR,
    labelled_dir: Path = LABELLED_DIR,
) -> dict:
    """Process and label all 2D Riemann simulations using 2x high-res reference grids."""
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"2D raw manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    processed_dir.mkdir(parents=True, exist_ok=True)
    labelled_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = labelled_dir / "masks_2d"
    masks_dir.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    case_summaries: List[dict] = []

    for meta in manifest:
        cfg = meta["config"]
        sim_id = cfg["simulation_id"]
        k = int(cfg["ref_scale"])
        case_dir = raw_dir / sim_id

        sim_shock = 0
        sim_total = 0
        boundary_checks = []

        for idx, snap_info in enumerate(meta["snapshots"], start=1):
            std = np.load(case_dir / snap_info["standard_file"])
            ref = np.load(case_dir / snap_info["reference_file"])
            t = float(std["time"])
            gamma = float(std["gamma"])

            # 1. Extract leak-free features strictly on the standard grid
            feat_df = extract_2d_features(
                x=std["x"],
                y=std["y"],
                pressure=std["pressure"],
                density=std["density"],
                velocity_x=std["velocity_x"],
                velocity_y=std["velocity_y"],
                simulation_id=sim_id,
                split=cfg["split"],
                time_value=t,
                gamma=gamma,
            )

            # 2. Label strictly on the 2x high-resolution reference grid
            shock_ref, region_ref, _ = label_2d_reference_field(
                x_ref=ref["x"],
                y_ref=ref["y"],
                pressure_ref=ref["pressure"],
                density_ref=ref["density"],
                velocity_x_ref=ref["velocity_x"],
                velocity_y_ref=ref["velocity_y"],
                gamma=gamma,
            )

            # 3. Validate 2D reference detector along far-field edges vs exact 1D Riemann
            b_check = _validate_2d_boundaries_against_exact(
                ref["x"], ref["y"], shock_ref, cfg, t
            )
            b_check["time"] = t
            boundary_checks.append(b_check)

            # 4. Exact k x k block projection from reference grid to standard grid
            ny_c, nx_c = std["pressure"].shape
            ref_frac = shock_ref.reshape(ny_c, k, nx_c, k).mean(axis=(1, 3))
            labels_coarse = (ref_frac > 0.0).astype(np.int64)
            region_coarse = _aggregate_region_block(region_ref, k)

            feat_df["ref_shock_fraction"] = ref_frac.ravel()
            feat_df["wave_region"] = region_coarse.ravel()
            feat_df[TARGET_COLUMN] = labels_coarse.ravel()
            frames.append(feat_df)

            # Save aligned masks for visualization and image patch generation
            np.savez_compressed(
                masks_dir / f"{sim_id}_t{idx:02d}.npz",
                simulation_id=sim_id,
                split=cfg["split"],
                time=np.float64(t),
                x=std["x"],
                y=std["y"],
                shock_mask=labels_coarse,
                ref_shock_fraction=ref_frac,
                wave_region=region_coarse.astype(str),
                x_ref=ref["x"],
                y_ref=ref["y"],
                shock_mask_ref=shock_ref,
                wave_region_ref=region_ref.astype(str),
            )

            sim_shock += int(labels_coarse.sum())
            sim_total += int(labels_coarse.size)

        last_bc = boundary_checks[-1]
        print(
            f"[Label 2D] {sim_id:24s} ({cfg['split']:5s}) | shock={sim_shock:5d}/{sim_total} "
            f"({100 * sim_shock / sim_total:5.2f}%) | boundary exact-1D F1={last_bc['f1']:.3f} "
            f"(P={last_bc['precision']:.3f}, R={last_bc['recall']:.3f}, "
            f"contact_FPR={last_bc['contact_false_positive_rate']:.3f})"
        )
        case_summaries.append(
            {
                "simulation_id": sim_id,
                "split": cfg["split"],
                "grid": f"{cfg['nx']}x{cfg['ny']}",
                "ref_grid": f"{cfg['nx']*k}x{cfg['ny']*k}",
                "num_snapshots": len(meta["snapshots"]),
                "total_cells": sim_total,
                "shock_cells": sim_shock,
                "non_shock_cells": sim_total - sim_shock,
                "shock_fraction": sim_shock / max(sim_total, 1),
                "boundary_validation": boundary_checks,
            }
        )

    full_df = pd.concat(frames, ignore_index=True)

    # Processed (unlabelled features only)
    proc_cols = META_COLUMNS + FEATURE_COLUMNS_2D
    full_df[proc_cols].to_csv(processed_dir / "riemann2d_features.csv", index=False)

    # Labelled dataset
    lbl_cols = META_COLUMNS + FEATURE_COLUMNS_2D + ["ref_shock_fraction", "wave_region", TARGET_COLUMN]
    full_df[lbl_cols].to_csv(labelled_dir / "riemann2d_labelled.csv", index=False)
    full_df[lbl_cols].to_parquet(labelled_dir / "riemann2d_labelled.parquet", index=False)

    summary = {
        "dimension": "2d",
        "total_rows": int(len(full_df)),
        "shock_rows": int(full_df[TARGET_COLUMN].sum()),
        "non_shock_rows": int((full_df[TARGET_COLUMN] == 0).sum()),
        "train_rows": int((full_df["split"] == "train").sum()),
        "test_rows": int((full_df["split"] == "test").sum()),
        "wave_region_counts": {
            k: int(v) for k, v in full_df["wave_region"].value_counts().items()
        },
        "labelling_method": (
            "2x high-resolution reference simulation + physical criteria "
            "(normalized_compression >= 0.035, pressure_ratio_max >= 1.08, "
            "grad_p_dot_grad_rho_cos >= 0.45, ducros_sensor >= 0.35), "
            "exact block-projected to standard grid"
        ),
        "cases": case_summaries,
    }
    (labelled_dir / "riemann2d_labelled_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def write_dataset_schema(labelled_dir: Path = LABELLED_DIR) -> Path:
    """Write common schema contract for downstream ML models, evaluation, and dashboard."""
    schema = {
        "meta_columns": META_COLUMNS,
        "feature_columns_1d": FEATURE_COLUMNS_1D,
        "feature_columns_2d": FEATURE_COLUMNS_2D,
        "diagnostic_columns_do_not_use_as_features": ["wave_region", "ref_shock_fraction"],
        "target_column": TARGET_COLUMN,
        "target_mapping": {"0": "non_shock", "1": "shock"},
        "split_strategy": "Simulation-level holdout (entire unseen configs/resolutions in test split to prevent spatial cell leakage).",
        "files": {
            "sod_1d_csv": "data/labelled/sod_labelled.csv",
            "sod_1d_parquet": "data/labelled/sod_labelled.parquet",
            "riemann_2d_csv": "data/labelled/riemann2d_labelled.csv",
            "riemann_2d_parquet": "data/labelled/riemann2d_labelled.parquet",
            "sod_1d_images_manifest": "data/labelled/images/sod_1d/image_manifest.csv",
            "riemann_2d_images_manifest": "data/labelled/images/riemann_2d/image_manifest.csv",
        },
    }
    path = labelled_dir / "dataset_schema.json"
    path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return path


def main() -> None:
    process_all_sod_1d()
    process_all_riemann_2d()
    schema_path = write_dataset_schema()
    print(f"Saved dataset schema contract to {schema_path}")


if __name__ == "__main__":
    main()
