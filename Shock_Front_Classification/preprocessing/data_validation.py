"""Strict numerical and schema validation helpers for simulation fields."""

from __future__ import annotations

import numpy as np


def validate_1d_field(
    x: np.ndarray,
    pressure: np.ndarray,
    density: np.ndarray,
    velocity_x: np.ndarray | None = None,
) -> None:
    """Validate 1D cell arrays before feature extraction or labelling."""
    x = np.asarray(x, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64)
    density = np.asarray(density, dtype=np.float64)

    if not (x.ndim == pressure.ndim == density.ndim == 1):
        raise ValueError("x, pressure, and density must all be 1D arrays.")
    if not (len(x) == len(pressure) == len(density)):
        raise ValueError("x, pressure, and density must have equal length.")
    if len(x) < 3:
        raise ValueError("At least 3 cells are required for gradient and sensor calculations.")
    if not (np.isfinite(x).all() and np.isfinite(pressure).all() and np.isfinite(density).all()):
        raise ValueError("1D input contains NaN or Inf values.")
    if np.any(pressure <= 0.0) or np.any(density <= 0.0):
        raise ValueError("Pressure and density must be strictly positive.")
    dx = np.diff(x)
    if not np.all(dx > 0.0):
        raise ValueError("Coordinate array x must be strictly increasing.")

    if velocity_x is not None:
        vx = np.asarray(velocity_x, dtype=np.float64)
        if vx.ndim != 1 or len(vx) != len(x):
            raise ValueError("velocity_x must be a 1D array matching x length.")
        if not np.isfinite(vx).all():
            raise ValueError("velocity_x contains NaN or Inf values.")


def validate_2d_field(
    x: np.ndarray,
    y: np.ndarray,
    pressure: np.ndarray,
    density: np.ndarray,
    velocity_x: np.ndarray,
    velocity_y: np.ndarray,
) -> None:
    """Validate 2D simulation grid arrays of shape (ny, nx)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64)
    density = np.asarray(density, dtype=np.float64)
    velocity_x = np.asarray(velocity_x, dtype=np.float64)
    velocity_y = np.asarray(velocity_y, dtype=np.float64)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y coordinate vectors must be 1D.")
    expected = (len(y), len(x))
    for name, arr in (
        ("pressure", pressure),
        ("density", density),
        ("velocity_x", velocity_x),
        ("velocity_y", velocity_y),
    ):
        if arr.shape != expected:
            raise ValueError(f"{name} shape {arr.shape} does not match expected {expected}.")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or Inf values.")

    if len(x) < 3 or len(y) < 3:
        raise ValueError("At least a 3x3 grid is required for 2D feature extraction.")
    if not (np.all(np.diff(x) > 0.0) and np.all(np.diff(y) > 0.0)):
        raise ValueError("x and y coordinates must be strictly increasing.")
    if np.any(pressure <= 0.0) or np.any(density <= 0.0):
        raise ValueError("Pressure and density must be strictly positive.")
