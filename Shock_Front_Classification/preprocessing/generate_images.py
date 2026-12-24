"""Generate annotated scientific plots and labelled shock/non-shock front images.

Outputs:
  1. Annotated full-field figures in results/plots/:
       - sod_1d_<sim_id>.png
       - riemann2d_<sim_id>.png
       - validation_summary.png
       - labelled_shock_gallery.png
       - labelled_non_shock_gallery.png
  2. ML-ready labelled image datasets in data/labelled/images/:
       - riemann_2d/{shock,non_shock}/*.png  (64x64 RGB: R=P, G=rho, B=compression)
       - riemann_2d/image_manifest.csv
       - sod_1d/{shock,non_shock}/*.png      (128x128 RGB: local P/rho/u profile window)
       - sod_1d/image_manifest.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
from PIL import Image

from preprocessing.feature_extraction import compute_2d_field_diagnostics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SOD_DIR = PROJECT_ROOT / "data" / "raw" / "sod_1d"
RAW_2D_DIR = PROJECT_ROOT / "data" / "raw" / "riemann_2d"
LABELLED_DIR = PROJECT_ROOT / "data" / "labelled"
MASKS_2D_DIR = LABELLED_DIR / "masks_2d"
IMAGES_DIR = LABELLED_DIR / "images"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

EPS = 1e-12


def _select_spaced_indices_1d(
    mask: np.ndarray, max_count: int, min_sep: int, margin: int
) -> List[int]:
    """Select well-spaced 1D cell indices inside [margin, n - margin)."""
    valid = np.where(mask)[0]
    valid = valid[(valid >= margin) & (valid < len(mask) - margin)]
    if len(valid) == 0 or max_count <= 0:
        return []
    # Spread evenly along the candidate list while enforcing min_sep
    chosen: List[int] = []
    # Shuffle deterministically by taking evenly spaced anchors first
    order = np.linspace(0, len(valid) - 1, num=len(valid), dtype=int)
    for idx in valid[order]:
        if all(abs(int(idx) - c) >= min_sep for c in chosen):
            chosen.append(int(idx))
            if len(chosen) >= max_count:
                break
    return chosen


def _select_spaced_indices_2d(
    mask: np.ndarray,
    max_count: int,
    min_sep: int,
    margin: int,
    rng: np.random.Generator,
    priority: np.ndarray | None = None,
) -> List[Tuple[int, int]]:
    """Select well-spaced (row, col) centers inside interior margin."""
    ny, nx = mask.shape
    work = mask.copy()
    work[:margin, :] = False
    work[ny - margin :, :] = False
    work[:, :margin] = False
    work[:, nx - margin :] = False
    rr, cc = np.where(work)
    if len(rr) == 0 or max_count <= 0:
        return []

    if priority is not None:
        scores = priority[rr, cc]
        # Prefer strong examples but inject deterministic tie jitter
        order = np.argsort(-(scores + rng.uniform(0, 1e-6, size=len(scores))))
    else:
        order = rng.permutation(len(rr))

    chosen: List[Tuple[int, int]] = []
    for k in order:
        r, c = int(rr[k]), int(cc[k])
        if all((r - cr) ** 2 + (c - cc_) ** 2 >= min_sep * min_sep for cr, cc_ in chosen):
            chosen.append((r, c))
            if len(chosen) >= max_count:
                break
    return chosen


def _clear_old_pngs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.png"):
        f.unlink()


def generate_sod_plots_and_images() -> List[dict]:
    """Create annotated 1D Sod plots and local-window shock/non-shock PNG patches."""
    manifest = json.loads((RAW_SOD_DIR / "manifest.json").read_text(encoding="utf-8"))
    sod_df = pd.read_csv(LABELLED_DIR / "sod_labelled.csv")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    out_shock = IMAGES_DIR / "sod_1d" / "shock"
    out_nonshock = IMAGES_DIR / "sod_1d" / "non_shock"
    _clear_old_pngs(out_shock)
    _clear_old_pngs(out_nonshock)

    half_win = 18
    manifest_rows: List[dict] = []

    for meta in manifest:
        cfg = meta["config"]
        sim_id = cfg["simulation_id"]
        split = cfg["split"]
        case_dir = RAW_SOD_DIR / sim_id

        # 1. Full annotated figure for the final snapshot
        snap_info = meta["snapshots"][-1]
        t_final = float(snap_info["time"])
        data = np.load(case_dir / snap_info["file"])
        x = data["x"]
        rho, p, u = data["density"], data["pressure"], data["velocity"]
        rho_ex, p_ex, u_ex = (
            data["exact_density"],
            data["exact_pressure"],
            data["exact_velocity"],
        )
        waves = snap_info["waves"]

        sub_df = sod_df[
            (sod_df["simulation_id"] == sim_id)
            & (np.isclose(sod_df["time"], t_final))
        ].sort_values("x")
        shock_mask = sub_df["shock_label"].to_numpy() == 1

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        fig.suptitle(
            f"{sim_id} ({split.upper()}, nx={cfg['nx']}, t={t_final:.2f}) | "
            f"Waves: {meta['exact_solution']['left_wave']} / {meta['exact_solution']['right_wave']} | "
            f"Shock cells: {int(shock_mask.sum())}/{len(shock_mask)}",
            fontsize=11,
            fontweight="bold",
        )

        series = [
            (axes[0], rho, rho_ex, "Density (ρ)"),
            (axes[1], p, p_ex, "Pressure (P)"),
            (axes[2], u, u_ex, "Velocity (u)"),
        ]
        for ax, num_vals, ex_vals, ylabel in series:
            # Shade rarefaction fans
            for rf in waves["rarefactions"]:
                lo = min(rf["x_head"], rf["x_tail"])
                hi = max(rf["x_head"], rf["x_tail"])
                ax.axvspan(lo, hi, color="#f4c542", alpha=0.18, label="Rarefaction (non-shock)")
            # Contact line
            ax.axvline(
                waves["contact_x"],
                color="#00a6d6",
                linestyle="--",
                linewidth=1.5,
                label="Contact discontinuity (non-shock)",
            )
            # Shock line(s)
            for sh in waves["shocks"]:
                ax.axvline(
                    sh["x"],
                    color="#d62728",
                    linestyle=":",
                    linewidth=1.8,
                    label="Exact shock location",
                )
            backend_label = (
                "PyClaw (Fortran Roe)" if meta.get("backend") == "pyclaw" else "MUSCL-HLLC numerical"
            )
            ax.plot(x, num_vals, color="#1f4e79", linewidth=1.8, label=backend_label)
            ax.plot(x, ex_vals, color="black", linestyle="--", linewidth=1.0, alpha=0.85, label="Exact Riemann")
            ax.scatter(
                x[shock_mask],
                num_vals[shock_mask],
                color="#d62728",
                s=24,
                zorder=5,
                label="Labelled shock (label=1)",
            )
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

        handles, labels_leg = axes[0].get_legend_handles_labels()
        by_label = dict(zip(labels_leg, handles))
        axes[0].legend(by_label.values(), by_label.keys(), loc="best", fontsize=8, ncol=2)
        axes[2].set_xlabel("Position x")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(PLOTS_DIR / f"sod_1d_{sim_id}.png", dpi=140)
        plt.close(fig)

        # 2. Local-window 1D patch PNGs across snapshots
        def _save_1d_patch(
            idx_c: int,
            arr_rho: np.ndarray,
            arr_p: np.ndarray,
            arr_u: np.ndarray,
            rho_bounds: tuple[float, float],
            p_bounds: tuple[float, float],
            u_bounds: tuple[float, float],
            label: int,
            sub_class: str,
            snap_t: float,
            patch_num: int,
        ) -> None:
            sl = slice(idx_c - half_win, idx_c + half_win + 1)
            r_loc = (arr_rho[sl] - rho_bounds[0]) / max(rho_bounds[1] - rho_bounds[0], EPS)
            p_loc = (arr_p[sl] - p_bounds[0]) / max(p_bounds[1] - p_bounds[0], EPS)
            u_loc = (arr_u[sl] - u_bounds[0]) / max(u_bounds[1] - u_bounds[0], EPS)

            pf = plt.figure(figsize=(1.28, 1.28), dpi=100)
            axp = pf.add_axes([0, 0, 1, 1])
            axp.set_facecolor("#111418")
            tx = np.linspace(0, 1, len(r_loc))
            axp.plot(tx, p_loc, color="#ff4b4b", linewidth=2.0)
            axp.plot(tx, r_loc, color="#3fa9f5", linewidth=2.0)
            axp.plot(tx, u_loc, color="#4cd964", linewidth=1.6)
            axp.set_xlim(0, 1)
            axp.set_ylim(-0.08, 1.08)
            axp.axis("off")

            target_dir = out_shock if label == 1 else out_nonshock
            fname = f"1d_{sim_id}_t{snap_t:.2f}_{sub_class}_{patch_num:02d}.png"
            fpath = target_dir / fname
            pf.savefig(fpath, dpi=100, facecolor="#111418")
            plt.close(pf)

            manifest_rows.append(
                {
                    "filename": fname,
                    "rel_path": f"{'shock' if label == 1 else 'non_shock'}/{fname}",
                    "dimension": "1d",
                    "simulation_id": sim_id,
                    "split": split,
                    "time": snap_t,
                    "center_x": float(x[idx_c]),
                    "center_y": 0.0,
                    "label": label,
                    "label_name": "shock" if label == 1 else "non_shock",
                    "sub_class": sub_class,
                }
            )

        # Sample from earliest & latest snapshots for variety
        sample_snaps = [meta["snapshots"][0], meta["snapshots"][-1]]
        for s_info in sample_snaps:
            st = float(s_info["time"])
            sd = np.load(case_dir / s_info["file"])
            sdf = sod_df[
                (sod_df["simulation_id"] == sim_id) & (np.isclose(sod_df["time"], st))
            ].sort_values("x")
            regs = sdf["wave_region"].to_numpy()
            lbls = sdf["shock_label"].to_numpy()

            rb = (float(sd["density"].min()), float(sd["density"].max()))
            pb = (float(sd["pressure"].min()), float(sd["pressure"].max()))
            ub = (float(sd["velocity"].min()), float(sd["velocity"].max()))

            # Shock windows (center on exact peak compression inside shock region)
            s_idxs = _select_spaced_indices_1d(lbls == 1, max_count=4, min_sep=2, margin=half_win)
            for j, ci in enumerate(s_idxs):
                _save_1d_patch(ci, sd["density"], sd["pressure"], sd["velocity"], rb, pb, ub, 1, "shock", st, j)

            # Hard negatives: contact discontinuity, rarefaction, smooth
            for sub_name, count, sep in (
                ("contact", 2, 3),
                ("rarefaction", 2, 12),
                ("smooth", 2, 30),
            ):
                n_idxs = _select_spaced_indices_1d(
                    (regs == sub_name) & (lbls == 0), max_count=count, min_sep=sep, margin=half_win
                )
                for j, ci in enumerate(n_idxs):
                    _save_1d_patch(ci, sd["density"], sd["pressure"], sd["velocity"], rb, pb, ub, 0, sub_name, st, j)

    pd.DataFrame(manifest_rows).to_csv(IMAGES_DIR / "sod_1d" / "image_manifest.csv", index=False)
    n_s = sum(1 for r in manifest_rows if r["label"] == 1)
    print(f"[Images 1D] Generated {len(manifest_rows)} patch images (shock={n_s}, non_shock={len(manifest_rows)-n_s})")
    return manifest_rows


def _build_2d_patch_rgb(
    p: np.ndarray,
    rho: np.ndarray,
    norm_comp: np.ndarray,
    p_bounds: tuple[float, float],
    rho_bounds: tuple[float, float],
    r: int,
    c: int,
    half_win: int,
    out_size: int = 64,
) -> np.ndarray:
    """Encode a local 2D window into a 64x64 RGB image: R=pressure, G=density, B=compression."""
    p_crop = p[r - half_win : r + half_win + 1, c - half_win : c + half_win + 1]
    rho_crop = rho[r - half_win : r + half_win + 1, c - half_win : c + half_win + 1]
    comp_crop = norm_comp[r - half_win : r + half_win + 1, c - half_win : c + half_win + 1]

    r_ch = np.clip((p_crop - p_bounds[0]) / max(p_bounds[1] - p_bounds[0], EPS), 0.0, 1.0)
    g_ch = np.clip((rho_crop - rho_bounds[0]) / max(rho_bounds[1] - rho_bounds[0], EPS), 0.0, 1.0)
    b_ch = np.tanh(np.maximum(comp_crop, 0.0) / 0.10)

    # Flip vertically so image top matches +y axis
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)[::-1, :, :]
    img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    img = img.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(img)


def generate_2d_plots_and_images() -> List[dict]:
    """Create annotated 2D Riemann figures and 64x64 RGB shock/non-shock patch images."""
    manifest = json.loads((RAW_2D_DIR / "manifest.json").read_text(encoding="utf-8"))
    summary_2d = json.loads((LABELLED_DIR / "riemann2d_labelled_summary.json").read_text(encoding="utf-8"))
    bval_lookup = {c["simulation_id"]: c["boundary_validation"][-1] for c in summary_2d["cases"]}

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_shock = IMAGES_DIR / "riemann_2d" / "shock"
    out_nonshock = IMAGES_DIR / "riemann_2d" / "non_shock"
    _clear_old_pngs(out_shock)
    _clear_old_pngs(out_nonshock)

    region_cmap = ListedColormap(["#e8edf2", "#f4c542", "#00a6d6", "#d62728"])
    region_map_int = {"smooth": 0, "expansion": 1, "contact_or_shear": 2, "shock": 3}

    rng = np.random.default_rng(42)
    half_win = 6  # 13x13 cells on standard grid (focused tightly on local wave front)
    manifest_rows: List[dict] = []

    for meta in manifest:
        cfg = meta["config"]
        sim_id = cfg["simulation_id"]
        split = cfg["split"]
        case_dir = RAW_2D_DIR / sim_id

        # 1. Full 2x3 diagnostic plot for the final snapshot
        idx_last = len(meta["snapshots"])
        s_info = meta["snapshots"][-1]
        t_final = float(s_info["time"])
        std = np.load(case_dir / s_info["standard_file"])
        ref = np.load(case_dir / s_info["reference_file"])
        masks = np.load(MASKS_2D_DIR / f"{sim_id}_t{idx_last:02d}.npz")

        diag_s = compute_2d_field_diagnostics(
            std["x"], std["y"], std["pressure"], std["density"], std["velocity_x"], std["velocity_y"], gamma=float(std["gamma"])
        )
        grad_rho = diag_s["density_gradient_mag"]
        scale_g = float(np.percentile(grad_rho, 99.0)) + EPS
        schlieren = np.exp(-6.0 * grad_rho / scale_g)

        reg_ref_int = np.vectorize(region_map_int.get)(masks["wave_region_ref"])
        shock_coarse = masks["shock_mask"]
        bc = bval_lookup[sim_id]

        extent = [cfg["x_min"], cfg["x_max"], cfg["y_min"], cfg["y_max"]]
        fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
        fig.suptitle(
            f"{sim_id} ({split.upper()}, {cfg['nx']}x{cfg['ny']} / ref {cfg['nx']*cfg['ref_scale']}x{cfg['ny']*cfg['ref_scale']}, t={t_final:.2f})\n"
            f"Shock cells: {int(shock_coarse.sum())}/{shock_coarse.size} ({100*shock_coarse.mean():.2f}%) | "
            f"Boundary exact-1D F1={bc['f1']:.3f} (P={bc['precision']:.3f}, R={bc['recall']:.3f}, contact FPR={bc['contact_false_positive_rate']:.3f})",
            fontsize=11,
            fontweight="bold",
        )

        im0 = axes[0, 0].imshow(std["density"], origin="lower", extent=extent, cmap="viridis")
        axes[0, 0].set_title("Density (ρ)")
        fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

        im1 = axes[0, 1].imshow(std["pressure"], origin="lower", extent=extent, cmap="inferno")
        axes[0, 1].set_title("Pressure (P)")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

        im2 = axes[0, 2].imshow(schlieren, origin="lower", extent=extent, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, 2].set_title("Numerical Schlieren (|∇ρ|)")
        fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

        div_u = diag_s["velocity_divergence"]
        vlim = max(float(np.percentile(np.abs(div_u), 99.0)), 1e-3)
        im3 = axes[1, 0].imshow(div_u, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        axes[1, 0].set_title("Velocity Divergence (∇·u < 0 compressive)")
        fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

        axes[1, 1].imshow(reg_ref_int, origin="lower", extent=extent, cmap=region_cmap, vmin=0, vmax=3, interpolation="nearest")
        axes[1, 1].set_title(f"High-Res Reference Regions ({ref['pressure'].shape[1]}x{ref['pressure'].shape[0]})")
        legend_items = [
            Patch(facecolor="#e8edf2", edgecolor="gray", label="Smooth"),
            Patch(facecolor="#f4c542", label="Expansion"),
            Patch(facecolor="#00a6d6", label="Contact / Shear"),
            Patch(facecolor="#d62728", label="Shock"),
        ]
        axes[1, 1].legend(handles=legend_items, loc="lower left", fontsize=7.5, framealpha=0.92)

        axes[1, 2].imshow(schlieren, origin="lower", extent=extent, cmap="gray", vmin=0.0, vmax=1.0)
        overlay = np.zeros((*shock_coarse.shape, 4), dtype=np.float32)
        overlay[shock_coarse == 1] = [0.92, 0.14, 0.14, 0.78]
        axes[1, 2].imshow(overlay, origin="lower", extent=extent, interpolation="nearest")
        axes[1, 2].set_title("Coarse Grid Final Shock Labels (red)")

        for ax in axes.ravel():
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(PLOTS_DIR / f"riemann2d_{sim_id}.png", dpi=140)
        plt.close(fig)

        # 2. Extract 64x64 RGB patch images across all snapshots of this case
        for s_idx, s_i in enumerate(meta["snapshots"], start=1):
            st = float(s_i["time"])
            sd = np.load(case_dir / s_i["standard_file"])
            mk = np.load(MASKS_2D_DIR / f"{sim_id}_t{s_idx:02d}.npz")
            diag = compute_2d_field_diagnostics(
                sd["x"], sd["y"], sd["pressure"], sd["density"], sd["velocity_x"], sd["velocity_y"], gamma=float(sd["gamma"])
            )
            p_b = (float(sd["pressure"].min()), float(sd["pressure"].max()))
            r_b = (float(sd["density"].min()), float(sd["density"].max()))
            lbl = mk["shock_mask"]
            reg = mk["wave_region"]

            # Shock patches (prioritize strongest compressive fronts)
            s_pts = _select_spaced_indices_2d(
                lbl == 1,
                max_count=14,
                min_sep=8,
                margin=half_win,
                rng=rng,
                priority=diag["normalized_compression"],
            )
            for j, (rr, cc) in enumerate(s_pts):
                rgb = _build_2d_patch_rgb(
                    sd["pressure"], sd["density"], diag["normalized_compression"], p_b, r_b, rr, cc, half_win
                )
                fname = f"2d_{sim_id}_t{st:.2f}_shock_{j:02d}.png"
                Image.fromarray(rgb, mode="RGB").save(out_shock / fname)
                manifest_rows.append(
                    {
                        "filename": fname,
                        "rel_path": f"shock/{fname}",
                        "dimension": "2d",
                        "simulation_id": sim_id,
                        "split": split,
                        "time": st,
                        "center_x": float(sd["x"][cc]),
                        "center_y": float(sd["y"][rr]),
                        "label": 1,
                        "label_name": "shock",
                        "sub_class": "shock",
                    }
                )

            # Keep non-shock patch windows cleanly free of shocks (and smooth free of contacts)
            near_shock = binary_dilation(lbl == 1, iterations=half_win)
            near_wave = binary_dilation(reg != "smooth", iterations=half_win)

            # Stratified non-shock patches (hard negatives: contacts/shear, expansion, smooth)
            neg_specs = [
                ("contact_or_shear", 14 if sim_id == "riemann2d_cfg6_train" else 7, 6, diag["density_gradient_mag"], near_shock),
                ("expansion", 4, 6, -diag["normalized_compression"], near_shock),
                ("smooth", 5, 14, None, near_wave),
            ]
            for sub_name, cnt, sep, prio, excl in neg_specs:
                cand = (reg == sub_name) & (lbl == 0) & (~excl)
                if not np.any(cand) and sub_name != "smooth":
                    # Fall back to slightly tighter shock exclusion if no far-field examples exist
                    cand = (reg == sub_name) & (lbl == 0) & (~binary_dilation(lbl == 1, iterations=2))
                n_pts = _select_spaced_indices_2d(
                    cand,
                    max_count=cnt,
                    min_sep=sep,
                    margin=half_win,
                    rng=rng,
                    priority=prio,
                )
                for j, (rr, cc) in enumerate(n_pts):
                    rgb = _build_2d_patch_rgb(
                        sd["pressure"], sd["density"], diag["normalized_compression"], p_b, r_b, rr, cc, half_win
                    )
                    fname = f"2d_{sim_id}_t{st:.2f}_{sub_name}_{j:02d}.png"
                    Image.fromarray(rgb, mode="RGB").save(out_nonshock / fname)
                    manifest_rows.append(
                        {
                            "filename": fname,
                            "rel_path": f"non_shock/{fname}",
                            "dimension": "2d",
                            "simulation_id": sim_id,
                            "split": split,
                            "time": st,
                            "center_x": float(sd["x"][cc]),
                            "center_y": float(sd["y"][rr]),
                            "label": 0,
                            "label_name": "non_shock",
                            "sub_class": sub_name,
                        }
                    )

    pd.DataFrame(manifest_rows).to_csv(IMAGES_DIR / "riemann_2d" / "image_manifest.csv", index=False)
    n_s = sum(1 for r in manifest_rows if r["label"] == 1)
    print(f"[Images 2D] Generated {len(manifest_rows)} patch images (shock={n_s}, non_shock={len(manifest_rows)-n_s})")
    return manifest_rows


def generate_patch_galleries(rows_2d: List[dict], rows_1d: List[dict]) -> None:
    """Create human-readable 4x4 visual galleries of shock vs non-shock front images."""
    def _save_gallery(rows: List[dict], base_dir: Path, title: str, out_name: str) -> None:
        selected = rows[:16]
        if not selected:
            return
        fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.8))
        fig.suptitle(title, fontsize=13, fontweight="bold")
        for ax, row in zip(axes.ravel(), selected):
            img = Image.open(base_dir / row["rel_path"])
            ax.imshow(img)
            ax.set_title(
                f"{row['simulation_id'].replace('riemann2d_', '').replace('sod_', '')}\n"
                f"{row['sub_class']} | {row['split']} | t={row['time']:.2f}",
                fontsize=7.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(selected) :]:
            ax.axis("off")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(PLOTS_DIR / out_name, dpi=140)
        plt.close(fig)

    rng = np.random.default_rng(7)

    shock_2d = [r for r in rows_2d if r["label"] == 1 and r["simulation_id"] != "riemann2d_cfg6_train"]
    rng.shuffle(shock_2d)
    nonshock_2d_contacts = [r for r in rows_2d if r["sub_class"] == "contact_or_shear"]
    nonshock_2d_exp = [r for r in rows_2d if r["sub_class"] == "expansion"]
    nonshock_2d_smooth = [r for r in rows_2d if r["sub_class"] == "smooth"]
    rng.shuffle(nonshock_2d_contacts)
    rng.shuffle(nonshock_2d_exp)
    rng.shuffle(nonshock_2d_smooth)
    nonshock_2d = nonshock_2d_contacts[:8] + nonshock_2d_exp[:4] + nonshock_2d_smooth[:4]

    _save_gallery(
        shock_2d,
        IMAGES_DIR / "riemann_2d",
        "Labelled 2D Shock Front Patches (R=Pressure, G=Density, B=Compression)",
        "labelled_2d_shock_gallery.png",
    )
    _save_gallery(
        nonshock_2d,
        IMAGES_DIR / "riemann_2d",
        "Labelled 2D Non-Shock Patches (Contacts/Shear, Expansion, Smooth)",
        "labelled_2d_non_shock_gallery.png",
    )

    shock_1d = [r for r in rows_1d if r["label"] == 1]
    c_1d = [r for r in rows_1d if r["sub_class"] == "contact"]
    r_1d = [r for r in rows_1d if r["sub_class"] == "rarefaction"]
    s_1d = [r for r in rows_1d if r["sub_class"] == "smooth"]
    rng.shuffle(shock_1d)
    rng.shuffle(c_1d)
    rng.shuffle(r_1d)
    rng.shuffle(s_1d)
    nonshock_1d = c_1d[:6] + r_1d[:5] + s_1d[:5]
    _save_gallery(
        shock_1d,
        IMAGES_DIR / "sod_1d",
        "Labelled 1D Shock Front Windows (Red=P, Blue=ρ, Green=u)",
        "labelled_1d_shock_gallery.png",
    )
    _save_gallery(
        nonshock_1d,
        IMAGES_DIR / "sod_1d",
        "Labelled 1D Non-Shock Windows (Contact, Rarefaction, Smooth)",
        "labelled_1d_non_shock_gallery.png",
    )


def generate_validation_summary() -> None:
    """Plot dataset class balance, feature separability, and 2D exact-boundary F1."""
    s1 = json.loads((LABELLED_DIR / "sod_labelled_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((LABELLED_DIR / "riemann2d_labelled_summary.json").read_text(encoding="utf-8"))
    df2 = pd.read_csv(LABELLED_DIR / "riemann2d_labelled.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle(
        "Shock Front Classification — Dataset & Reference Validation Summary",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Shock percentage per case
    names, pcts, colors = [], [], []
    for c in s1["cases"]:
        names.append(f"1D: {c['simulation_id'].replace('sod_', '')}")
        pcts.append(100.0 * c["shock_fraction"])
        colors.append("#2b6cb0" if c["split"] == "train" else "#dd6b20")
    for c in s2["cases"]:
        names.append(f"2D: {c['simulation_id'].replace('riemann2d_', '')}")
        pcts.append(100.0 * c["shock_fraction"])
        colors.append("#2b6cb0" if c["split"] == "train" else "#dd6b20")

    y_pos = np.arange(len(names))
    axes[0].barh(y_pos, pcts, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Shock Cells (%)")
    axes[0].set_title("Shock Fraction by Case (Train=Blue, Test=Orange)")
    axes[0].grid(axis="x", alpha=0.25)

    # Panel 2: 2D physical feature separability across wave regions
    sample_df = df2.sample(n=min(len(df2), 40000), random_state=42)
    region_order = ["smooth", "expansion", "contact_or_shear", "shock"]
    region_colors = ["#8d99ae", "#e9c46a", "#00a6d6", "#d62728"]
    feats = ["pressure_ratio_max", "normalized_compression", "ducros_sensor", "grad_p_dot_grad_rho_cos"]
    medians = np.zeros((len(region_order), len(feats)))
    for i, reg in enumerate(region_order):
        sub = sample_df[sample_df["wave_region"] == reg]
        if len(sub) > 0:
            for j, ft in enumerate(feats):
                val = float(sub[ft].median())
                if ft == "pressure_ratio_max":
                    val = val - 1.0  # excess ratio over 1.0
                medians[i, j] = val
    # Scale each feature column to max abs for compact comparison
    col_scale = np.maximum(np.max(np.abs(medians), axis=0), EPS)
    norm_med = medians / col_scale

    x_f = np.arange(len(feats))
    width = 0.19
    for i, (reg, col) in enumerate(zip(region_order, region_colors)):
        axes[1].bar(x_f + (i - 1.5) * width, norm_med[i], width=width, color=col, label=reg)
    axes[1].set_xticks(x_f)
    axes[1].set_xticklabels(["P-ratio - 1", "Norm.\nComp.", "Ducros\nSensor", "cos(∇P,∇ρ)"], fontsize=8.5)
    axes[1].set_ylabel("Scaled Median Value")
    axes[1].set_title("2D Feature Separation by Wave Region")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: 2D boundary exact-1D validation F1 & contact FPR
    c2_names = [c["simulation_id"].replace("riemann2d_", "") for c in s2["cases"]]
    f1_vals = [c["boundary_validation"][-1]["f1"] for c in s2["cases"]]
    fpr_vals = [c["boundary_validation"][-1]["contact_false_positive_rate"] for c in s2["cases"]]
    x_c = np.arange(len(c2_names))
    axes[2].bar(x_c - 0.18, f1_vals, width=0.35, color="#2f855a", label="Exact-1D Boundary F1")
    axes[2].bar(x_c + 0.18, fpr_vals, width=0.35, color="#c53030", label="Contact False-Pos. Rate")
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels(c2_names, rotation=22, ha="right", fontsize=8)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_ylabel("Score")
    axes[2].set_title("2D Reference Label Validation (Outer 1D Strips)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS_DIR / "validation_summary.png", dpi=140)
    plt.close(fig)


def main() -> None:
    rows_1d = generate_sod_plots_and_images()
    rows_2d = generate_2d_plots_and_images()
    generate_patch_galleries(rows_2d, rows_1d)
    generate_validation_summary()
    print(f"All plots saved to {PLOTS_DIR}")
    print(f"All labelled image patches saved to {IMAGES_DIR}")


if __name__ == "__main__":
    main()
