"""Feature extraction for 1D Sod Shock Tube and 2D Riemann simulations.

All ML feature columns are computed STRICTLY from the numerical simulation
state (pressure, density, velocity, grid spacing, gamma) -- never from exact
analytical solutions or high-resolution reference simulations -- to prevent
any target leakage.

Includes dimensionless, resolution-invariant shock indicators (relative jumps,
neighbor ratios, Jameson second-difference sensor, normalized compression,
Ducros dilatation/vorticity sensor, and pressure-density gradient alignment)
alongside primitive variables and physical spatial gradients so classifiers can
distinguish compressive shocks from contact discontinuities, slip lines, and
rarefaction fans across unseen grid resolutions.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from preprocessing.data_validation import validate_1d_field, validate_2d_field

EPS = 1e-12

# Clean column contracts shared across preprocessing, models, evaluation, and dashboard
META_COLUMNS: List[str] = [
    "simulation_id",
    "dimension",
    "split",
    "time",
    "x",
    "y",
    "dx",
    "dy",
    "gamma",
]

FEATURE_COLUMNS_1D: List[str] = [
    "pressure",
    "density",
    "velocity_x",
    "speed",
    "sound_speed",
    "mach_number",
    "temperature_proxy",
    "entropy_proxy",
    "pressure_gradient_x",
    "abs_pressure_gradient_x",
    "density_gradient_x",
    "abs_density_gradient_x",
    "velocity_divergence",
    "normalized_compression",
    "pressure_jump_rel",
    "density_jump_rel",
    "pressure_ratio_max",
    "density_ratio_max",
    "pressure_sensor_jameson",
    "grad_p_dot_grad_rho_cos",
    "cell_delta_p_max",
    "cell_delta_rho_max",
]

FEATURE_COLUMNS_2D: List[str] = [
    "pressure",
    "density",
    "velocity_x",
    "velocity_y",
    "speed",
    "sound_speed",
    "mach_number",
    "temperature_proxy",
    "entropy_proxy",
    "pressure_gradient_x",
    "pressure_gradient_y",
    "pressure_gradient_mag",
    "density_gradient_x",
    "density_gradient_y",
    "density_gradient_mag",
    "velocity_divergence",
    "vorticity_mag",
    "ducros_sensor",
    "normalized_compression",
    "pressure_jump_rel",
    "density_jump_rel",
    "pressure_ratio_max",
    "density_ratio_max",
    "pressure_sensor_jameson",
    "grad_p_dot_grad_rho_cos",
    "cell_delta_p_max",
    "cell_delta_rho_max",
]

TARGET_COLUMN = "shock_label"


def build_1d_features(
    x: np.ndarray, pressure: np.ndarray, density: np.ndarray
) -> pd.DataFrame:
    """Basic 1D gradient feature builder (kept compatible with Lesson 1)."""
    x = np.asarray(x, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64)
    density = np.asarray(density, dtype=np.float64)
    validate_1d_field(x, pressure, density)

    dp_dx = np.gradient(pressure, x)
    drho_dx = np.gradient(density, x)

    return pd.DataFrame(
        {
            "x": x,
            "pressure": pressure,
            "density": density,
            "pressure_gradient": dp_dx,
            "density_gradient": drho_dx,
            "abs_pressure_gradient": np.abs(dp_dx),
            "abs_density_gradient": np.abs(drho_dx),
        }
    )


def extract_1d_features(
    x: np.ndarray,
    pressure: np.ndarray,
    density: np.ndarray,
    velocity_x: np.ndarray,
    *,
    simulation_id: str,
    split: str,
    time_value: float,
    gamma: float = 1.4,
) -> pd.DataFrame:
    """Extract full leak-free physical and dimensionless shock features for a 1D snapshot."""
    x = np.asarray(x, dtype=np.float64)
    p = np.asarray(pressure, dtype=np.float64)
    rho = np.asarray(density, dtype=np.float64)
    u = np.asarray(velocity_x, dtype=np.float64)
    validate_1d_field(x, p, rho, u)

    dx = float(np.median(np.diff(x)))
    a = np.sqrt(gamma * p / rho)
    speed = np.abs(u)
    mach = speed / (a + EPS)
    temp_proxy = p / rho
    entropy_proxy = p / (rho**gamma)

    dp_dx = np.gradient(p, x)
    drho_dx = np.gradient(rho, x)
    du_dx = np.gradient(u, x)

    # Neighbor jumps (padded with edge replication to avoid artificial boundary spikes)
    p_pad = np.pad(p, 1, mode="edge")
    rho_pad = np.pad(rho, 1, mode="edge")
    p_left, p_right = p_pad[:-2], p_pad[2:]
    rho_left, rho_right = rho_pad[:-2], rho_pad[2:]

    dp_nb = np.maximum(np.abs(p - p_left), np.abs(p_right - p))
    drho_nb = np.maximum(np.abs(rho - rho_left), np.abs(rho_right - rho))

    p_ratio = np.maximum(
        np.maximum(p_left, p) / (np.minimum(p_left, p) + EPS),
        np.maximum(p_right, p) / (np.minimum(p_right, p) + EPS),
    )
    rho_ratio = np.maximum(
        np.maximum(rho_left, rho) / (np.minimum(rho_left, rho) + EPS),
        np.maximum(rho_right, rho) / (np.minimum(rho_right, rho) + EPS),
    )

    p_jump_rel = dp_nb / (p + EPS)
    rho_jump_rel = drho_nb / (rho + EPS)

    # Scale-invariant Jameson second-difference shock sensor
    jameson = np.abs(p_right - 2.0 * p + p_left) / (p_right + 2.0 * p + p_left + EPS)

    # Gradient alignment (+1 across compressive shocks, ~0 across contacts/noise)
    grad_cos = np.sign(dp_dx * drho_dx) * np.where(
        (np.abs(dp_dx) > EPS) & (np.abs(drho_dx) > EPS), 1.0, 0.0
    )

    # Dimensionless compression rate (positive under compression, negative in expansion)
    norm_comp = -du_dx * dx / (a + EPS)

    n = len(x)
    return pd.DataFrame(
        {
            "simulation_id": [simulation_id] * n,
            "dimension": ["1d"] * n,
            "split": [split] * n,
            "time": np.full(n, float(time_value)),
            "x": x,
            "y": np.zeros(n),
            "dx": np.full(n, dx),
            "dy": np.zeros(n),
            "gamma": np.full(n, float(gamma)),
            "pressure": p,
            "density": rho,
            "velocity_x": u,
            "speed": speed,
            "sound_speed": a,
            "mach_number": mach,
            "temperature_proxy": temp_proxy,
            "entropy_proxy": entropy_proxy,
            "pressure_gradient_x": dp_dx,
            "abs_pressure_gradient_x": np.abs(dp_dx),
            "density_gradient_x": drho_dx,
            "abs_density_gradient_x": np.abs(drho_dx),
            "velocity_divergence": du_dx,
            "normalized_compression": norm_comp,
            "pressure_jump_rel": p_jump_rel,
            "density_jump_rel": rho_jump_rel,
            "pressure_ratio_max": p_ratio,
            "density_ratio_max": rho_ratio,
            "pressure_sensor_jameson": jameson,
            "grad_p_dot_grad_rho_cos": grad_cos,
            "cell_delta_p_max": dp_nb,
            "cell_delta_rho_max": drho_nb,
        }
    )


def compute_2d_field_diagnostics(
    x: np.ndarray,
    y: np.ndarray,
    pressure: np.ndarray,
    density: np.ndarray,
    velocity_x: np.ndarray,
    velocity_y: np.ndarray,
    gamma: float = 1.4,
) -> dict[str, np.ndarray]:
    """Compute 2D physical gradient, compression, vorticity, and shock-sensor fields."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pressure, dtype=np.float64)
    rho = np.asarray(density, dtype=np.float64)
    u = np.asarray(velocity_x, dtype=np.float64)
    v = np.asarray(velocity_y, dtype=np.float64)
    validate_2d_field(x, y, p, rho, u, v)

    dx = float(np.median(np.diff(x)))
    dy = float(np.median(np.diff(y)))
    h = 0.5 * (dx + dy)

    a = np.sqrt(gamma * p / rho)
    speed = np.sqrt(u * u + v * v)
    mach = speed / (a + EPS)
    temp_proxy = p / rho
    entropy_proxy = p / (rho**gamma)

    # Array layout is (ny, nx): axis 0 is y, axis 1 is x
    dp_dy, dp_dx = np.gradient(p, y, x)
    drho_dy, drho_dx = np.gradient(rho, y, x)
    du_dy, du_dx = np.gradient(u, y, x)
    dv_dy, dv_dx = np.gradient(v, y, x)

    dp_mag = np.sqrt(dp_dx * dp_dx + dp_dy * dp_dy)
    drho_mag = np.sqrt(drho_dx * drho_dx + drho_dy * drho_dy)

    div_u = du_dx + dv_dy
    vort = np.abs(dv_dx - du_dy)
    # Ducros dilatation sensor with a small floor based on acoustic scale to avoid 0/0 noise
    eps_d = (1e-4 * float(np.mean(a)) / h) ** 2 + EPS
    ducros = (div_u * div_u) / (div_u * div_u + vort * vort + eps_d)

    grad_cos = (dp_dx * drho_dx + dp_dy * drho_dy) / (dp_mag * drho_mag + EPS)
    norm_comp = -div_u * h / (a + EPS)

    # 4-neighbor pressure and density jumps (edge-padded)
    p_pad = np.pad(p, 1, mode="edge")
    rho_pad = np.pad(rho, 1, mode="edge")
    p_nbs = (p_pad[1:-1, :-2], p_pad[1:-1, 2:], p_pad[:-2, 1:-1], p_pad[2:, 1:-1])
    rho_nbs = (
        rho_pad[1:-1, :-2],
        rho_pad[1:-1, 2:],
        rho_pad[:-2, 1:-1],
        rho_pad[2:, 1:-1],
    )

    dp_nb = np.maximum.reduce([np.abs(nb - p) for nb in p_nbs])
    drho_nb = np.maximum.reduce([np.abs(nb - rho) for nb in rho_nbs])

    p_ratio = np.maximum.reduce(
        [np.maximum(nb, p) / (np.minimum(nb, p) + EPS) for nb in p_nbs]
    )
    rho_ratio = np.maximum.reduce(
        [np.maximum(nb, rho) / (np.minimum(nb, rho) + EPS) for nb in rho_nbs]
    )

    jx = np.abs(p_pad[1:-1, 2:] - 2.0 * p + p_pad[1:-1, :-2]) / (
        p_pad[1:-1, 2:] + 2.0 * p + p_pad[1:-1, :-2] + EPS
    )
    jy = np.abs(p_pad[2:, 1:-1] - 2.0 * p + p_pad[:-2, 1:-1]) / (
        p_pad[2:, 1:-1] + 2.0 * p + p_pad[:-2, 1:-1] + EPS
    )
    jameson = np.maximum(jx, jy)

    return {
        "dx": np.full_like(p, dx),
        "dy": np.full_like(p, dy),
        "pressure": p,
        "density": rho,
        "velocity_x": u,
        "velocity_y": v,
        "speed": speed,
        "sound_speed": a,
        "mach_number": mach,
        "temperature_proxy": temp_proxy,
        "entropy_proxy": entropy_proxy,
        "pressure_gradient_x": dp_dx,
        "pressure_gradient_y": dp_dy,
        "pressure_gradient_mag": dp_mag,
        "density_gradient_x": drho_dx,
        "density_gradient_y": drho_dy,
        "density_gradient_mag": drho_mag,
        "velocity_divergence": div_u,
        "vorticity_mag": vort,
        "ducros_sensor": ducros,
        "normalized_compression": norm_comp,
        "pressure_jump_rel": dp_nb / (p + EPS),
        "density_jump_rel": drho_nb / (rho + EPS),
        "pressure_ratio_max": p_ratio,
        "density_ratio_max": rho_ratio,
        "pressure_sensor_jameson": jameson,
        "grad_p_dot_grad_rho_cos": grad_cos,
        "cell_delta_p_max": dp_nb,
        "cell_delta_rho_max": drho_nb,
    }


def extract_2d_features(
    x: np.ndarray,
    y: np.ndarray,
    pressure: np.ndarray,
    density: np.ndarray,
    velocity_x: np.ndarray,
    velocity_y: np.ndarray,
    *,
    simulation_id: str,
    split: str,
    time_value: float,
    gamma: float = 1.4,
) -> pd.DataFrame:
    """Flatten a 2D snapshot into a cell-level leak-free feature DataFrame."""
    diag = compute_2d_field_diagnostics(
        x, y, pressure, density, velocity_x, velocity_y, gamma=gamma
    )
    xx, yy = np.meshgrid(x, y)
    n = xx.size

    data = {
        "simulation_id": [simulation_id] * n,
        "dimension": ["2d"] * n,
        "split": [split] * n,
        "time": np.full(n, float(time_value)),
        "x": xx.ravel(),
        "y": yy.ravel(),
        "dx": diag["dx"].ravel(),
        "dy": diag["dy"].ravel(),
        "gamma": np.full(n, float(gamma)),
    }
    for col in FEATURE_COLUMNS_2D:
        data[col] = diag[col].ravel()
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Lesson 1 synthetic verification smoke test
    x_demo = np.arange(6, dtype=float)
    p_demo = np.array([1.0, 1.1, 1.2, 3.5, 3.8, 3.9])
    rho_demo = np.array([1.0, 1.1, 1.2, 2.8, 3.0, 3.1])
    demo_df = build_1d_features(x_demo, p_demo, rho_demo)
    out = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "lesson1_synthetic_features.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    demo_df.to_csv(out, index=False)
    print(demo_df)
    print("\nSaved synthetic smoke-test CSV to:", out)
