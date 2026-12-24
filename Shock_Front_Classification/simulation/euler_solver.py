"""Vectorized 1D and 2D compressible Euler finite-volume solvers.

Uses a second-order MUSCL reconstruction on primitive variables with a TVD
van Leer / minmod slope limiter, the HLLC approximate Riemann solver, and
2-stage strong-stability-preserving Runge-Kutta (SSPRK2) time integration.

This solver implements the same Godunov-type finite-volume Riemann-solver
methodology used by PyClaw/Clawpack, in pure vectorized NumPy so it runs
out-of-the-box on Windows Python 3.12 without a Fortran compiler.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Tuple

import numpy as np

EPS = 1e-12


def _slope_limiter(a: np.ndarray, b: np.ndarray, limiter: str = "vanleer") -> np.ndarray:
    """Apply a TVD slope limiter element-wise to left/right differences."""
    if limiter == "minmod":
        same_sign = (a * b) > 0.0
        out = np.zeros_like(a)
        out[same_sign] = np.sign(a[same_sign]) * np.minimum(
            np.abs(a[same_sign]), np.abs(b[same_sign])
        )
        return out
    if limiter == "vanleer":
        prod = a * b
        denom = a + b
        valid = (prod > 0.0) & (np.abs(denom) > EPS)
        out = np.zeros_like(a)
        out[valid] = 2.0 * prod[valid] / denom[valid]
        return out
    if limiter == "mc":
        same_sign = (a * b) > 0.0
        out = np.zeros_like(a)
        c = 0.5 * (a[same_sign] + b[same_sign])
        mag = np.minimum(
            np.minimum(2.0 * np.abs(a[same_sign]), 2.0 * np.abs(b[same_sign])),
            np.abs(c),
        )
        out[same_sign] = np.sign(a[same_sign]) * mag
        return out
    if limiter == "none":
        return np.zeros_like(a)
    raise ValueError(f"Unsupported limiter: {limiter!r}")


# ---------------------------------------------------------------------------
# 1D Compressible Euler Equations
# ---------------------------------------------------------------------------

def prim_to_cons_1d(
    rho: np.ndarray, u: np.ndarray, p: np.ndarray, gamma: float
) -> np.ndarray:
    """Convert 1D primitive variables (rho, u, p) to conservative (rho, rho*u, E)."""
    e_total = p / (gamma - 1.0) + 0.5 * rho * u * u
    return np.stack([rho, rho * u, e_total], axis=0)


def cons_to_prim_1d(
    q: np.ndarray, gamma: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 1D conservative variables to primitive (rho, u, p)."""
    rho = np.maximum(q[0], EPS)
    u = q[1] / rho
    internal = q[2] - 0.5 * rho * u * u
    p = np.maximum((gamma - 1.0) * internal, EPS)
    return rho, u, p


def _hllc_flux_1d(
    rho_l: np.ndarray,
    u_l: np.ndarray,
    p_l: np.ndarray,
    rho_r: np.ndarray,
    u_r: np.ndarray,
    p_r: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute HLLC numerical flux for 1D Euler equations at cell interfaces."""
    rho_l = np.maximum(rho_l, EPS)
    rho_r = np.maximum(rho_r, EPS)
    p_l = np.maximum(p_l, EPS)
    p_r = np.maximum(p_r, EPS)

    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)

    rho_bar = 0.5 * (rho_l + rho_r)
    a_bar = 0.5 * (a_l + a_r)
    p_pvrs = 0.5 * (p_l + p_r) - 0.5 * (u_r - u_l) * rho_bar * a_bar
    p_star = np.maximum(0.0, p_pvrs)

    coeff = (gamma + 1.0) / (2.0 * gamma)
    q_l = np.where(
        p_star <= p_l, 1.0, np.sqrt(1.0 + coeff * (p_star / p_l - 1.0))
    )
    q_r = np.where(
        p_star <= p_r, 1.0, np.sqrt(1.0 + coeff * (p_star / p_r - 1.0))
    )

    s_l = u_l - a_l * q_l
    s_r = u_r + a_r * q_r

    denom = rho_l * (s_l - u_l) - rho_r * (s_r - u_r)
    denom = np.where(np.abs(denom) < EPS, np.copysign(EPS, denom), denom)
    s_star = (
        p_r - p_l + rho_l * u_l * (s_l - u_l) - rho_r * u_r * (s_r - u_r)
    ) / denom

    e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * u_l * u_l
    e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * u_r * u_r

    f_l = np.stack([rho_l * u_l, rho_l * u_l * u_l + p_l, u_l * (e_l + p_l)], axis=0)
    f_r = np.stack([rho_r * u_r, rho_r * u_r * u_r + p_r, u_r * (e_r + p_r)], axis=0)

    u_l_cons = np.stack([rho_l, rho_l * u_l, e_l], axis=0)
    u_r_cons = np.stack([rho_r, rho_r * u_r, e_r], axis=0)

    d_l = np.where(np.abs(s_l - s_star) < EPS, np.copysign(EPS, s_l - s_star), s_l - s_star)
    d_r = np.where(np.abs(s_r - s_star) < EPS, np.copysign(EPS, s_r - s_star), s_r - s_star)
    fac_l = rho_l * (s_l - u_l) / d_l
    fac_r = rho_r * (s_r - u_r) / d_r

    u_star_l = np.stack(
        [
            fac_l,
            fac_l * s_star,
            fac_l * (e_l / rho_l + (s_star - u_l) * (s_star + p_l / (rho_l * (s_l - u_l) + EPS))),
        ],
        axis=0,
    )
    u_star_r = np.stack(
        [
            fac_r,
            fac_r * s_star,
            fac_r * (e_r / rho_r + (s_star - u_r) * (s_star + p_r / (rho_r * (s_r - u_r) + EPS))),
        ],
        axis=0,
    )

    f_star_l = f_l + s_l * (u_star_l - u_l_cons)
    f_star_r = f_r + s_r * (u_star_r - u_r_cons)

    flux = np.where(
        s_l >= 0.0,
        f_l,
        np.where(s_star >= 0.0, f_star_l, np.where(s_r >= 0.0, f_star_r, f_r)),
    )
    return flux


def _rhs_1d(
    q: np.ndarray, dx: float, gamma: float, limiter: str = "vanleer"
) -> np.ndarray:
    """Compute semi-discrete finite-volume residual -dF/dx with transmissive BCs."""
    # Pad 2 ghost cells on each side (zero-gradient outflow)
    q_pad = np.pad(q, ((0, 0), (2, 2)), mode="edge")
    rho, u, p = cons_to_prim_1d(q_pad, gamma)
    w = np.stack([rho, u, p], axis=0)

    # Slopes on cells 1 .. N+2 (length N+2)
    dw_left = w[:, 1:-1] - w[:, :-2]
    dw_right = w[:, 2:] - w[:, 1:-1]
    slopes = _slope_limiter(dw_left, dw_right, limiter=limiter)

    # Interfaces i+1/2 for i = 0 .. N (length N+1)
    w_l = w[:, 1:-2] + 0.5 * slopes[:, :-1]
    w_r = w[:, 2:-1] - 0.5 * slopes[:, 1:]

    # Positivity fallback to first order where MUSCL triggers non-positive rho or p
    bad = (w_l[0] <= EPS) | (w_l[2] <= EPS) | (w_r[0] <= EPS) | (w_r[2] <= EPS)
    if np.any(bad):
        w_l = np.where(bad, w[:, 1:-2], w_l)
        w_r = np.where(bad, w[:, 2:-1], w_r)

    flux = _hllc_flux_1d(w_l[0], w_l[1], w_l[2], w_r[0], w_r[1], w_r[2], gamma)
    return -(flux[:, 1:] - flux[:, :-1]) / dx


def solve_euler_1d(
    x: np.ndarray,
    rho0: np.ndarray,
    u0: np.ndarray,
    p0: np.ndarray,
    output_times: Iterable[float],
    gamma: float = 1.4,
    cfl: float = 0.45,
    limiter: str = "vanleer",
) -> Tuple[List[dict], int]:
    """Integrate the 1D Euler equations and return snapshots at exact output_times.

    Returns (snapshots, total_steps). Each snapshot dict holds:
    time, density, velocity, pressure.
    """
    times = sorted(float(t) for t in output_times)
    if not times or times[0] < 0.0:
        raise ValueError("output_times must be a non-empty list of non-negative times.")

    dx = float(x[1] - x[0])
    if not np.allclose(np.diff(x), dx, rtol=1e-6, atol=1e-12):
        raise ValueError("1D Euler solver requires a uniform grid.")

    q = prim_to_cons_1d(
        np.asarray(rho0, dtype=np.float64),
        np.asarray(u0, dtype=np.float64),
        np.asarray(p0, dtype=np.float64),
        gamma,
    )

    t = 0.0
    total_steps = 0
    snapshots: List[dict] = []

    for t_target in times:
        while t < t_target - 1e-12:
            rho, u, p = cons_to_prim_1d(q, gamma)
            a = np.sqrt(gamma * p / rho)
            s_max = float(np.max(np.abs(u) + a))
            if not math.isfinite(s_max) or s_max <= 0.0:
                raise RuntimeError("Invalid maximum wave speed encountered in 1D solver.")
            dt = cfl * dx / s_max
            if t + dt > t_target:
                dt = t_target - t

            # SSPRK2 (Heun's method)
            k1 = _rhs_1d(q, dx, gamma, limiter=limiter)
            q1 = q + dt * k1
            k2 = _rhs_1d(q1, dx, gamma, limiter=limiter)
            q = 0.5 * q + 0.5 * (q1 + dt * k2)
            t += dt
            total_steps += 1

        rho, u, p = cons_to_prim_1d(q, gamma)
        snapshots.append(
            {
                "time": float(t_target),
                "density": rho.copy(),
                "velocity": u.copy(),
                "pressure": p.copy(),
            }
        )

    return snapshots, total_steps


# ---------------------------------------------------------------------------
# 2D Compressible Euler Equations
# ---------------------------------------------------------------------------

def prim_to_cons_2d(
    rho: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Convert 2D primitive (rho, u, v, p) arrays of shape (ny, nx) to conservative."""
    e_total = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack([rho, rho * u, rho * v, e_total], axis=0)


def cons_to_prim_2d(
    q: np.ndarray, gamma: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert 2D conservative array (4, ny, nx) to primitive (rho, u, v, p)."""
    rho = np.maximum(q[0], EPS)
    u = q[1] / rho
    v = q[2] / rho
    internal = q[3] - 0.5 * rho * (u * u + v * v)
    p = np.maximum((gamma - 1.0) * internal, EPS)
    return rho, u, v, p


def _hllc_flux_2d_normal(
    rho_l: np.ndarray,
    un_l: np.ndarray,
    ut_l: np.ndarray,
    p_l: np.ndarray,
    rho_r: np.ndarray,
    un_r: np.ndarray,
    ut_r: np.ndarray,
    p_r: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute HLLC flux along normal direction (un normal, ut tangential)."""
    rho_l = np.maximum(rho_l, EPS)
    rho_r = np.maximum(rho_r, EPS)
    p_l = np.maximum(p_l, EPS)
    p_r = np.maximum(p_r, EPS)

    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)

    rho_bar = 0.5 * (rho_l + rho_r)
    a_bar = 0.5 * (a_l + a_r)
    p_pvrs = 0.5 * (p_l + p_r) - 0.5 * (un_r - un_l) * rho_bar * a_bar
    p_star = np.maximum(0.0, p_pvrs)

    coeff = (gamma + 1.0) / (2.0 * gamma)
    q_l = np.where(
        p_star <= p_l, 1.0, np.sqrt(1.0 + coeff * (p_star / p_l - 1.0))
    )
    q_r = np.where(
        p_star <= p_r, 1.0, np.sqrt(1.0 + coeff * (p_star / p_r - 1.0))
    )

    s_l = un_l - a_l * q_l
    s_r = un_r + a_r * q_r

    denom = rho_l * (s_l - un_l) - rho_r * (s_r - un_r)
    denom = np.where(np.abs(denom) < EPS, np.copysign(EPS, denom), denom)
    s_star = (
        p_r - p_l + rho_l * un_l * (s_l - un_l) - rho_r * un_r * (s_r - un_r)
    ) / denom

    e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * (un_l * un_l + ut_l * ut_l)
    e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * (un_r * un_r + ut_r * ut_r)

    f_l = np.stack(
        [
            rho_l * un_l,
            rho_l * un_l * un_l + p_l,
            rho_l * un_l * ut_l,
            un_l * (e_l + p_l),
        ],
        axis=0,
    )
    f_r = np.stack(
        [
            rho_r * un_r,
            rho_r * un_r * un_r + p_r,
            rho_r * un_r * ut_r,
            un_r * (e_r + p_r),
        ],
        axis=0,
    )

    u_l_cons = np.stack([rho_l, rho_l * un_l, rho_l * ut_l, e_l], axis=0)
    u_r_cons = np.stack([rho_r, rho_r * un_r, rho_r * ut_r, e_r], axis=0)

    d_l = np.where(np.abs(s_l - s_star) < EPS, np.copysign(EPS, s_l - s_star), s_l - s_star)
    d_r = np.where(np.abs(s_r - s_star) < EPS, np.copysign(EPS, s_r - s_star), s_r - s_star)
    sl_ul = rho_l * (s_l - un_l)
    sr_ur = rho_r * (s_r - un_r)
    sl_ul_safe = np.where(np.abs(sl_ul) < EPS, np.copysign(EPS, sl_ul), sl_ul)
    sr_ur_safe = np.where(np.abs(sr_ur) < EPS, np.copysign(EPS, sr_ur), sr_ur)
    fac_l = sl_ul / d_l
    fac_r = sr_ur / d_r

    u_star_l = np.stack(
        [
            fac_l,
            fac_l * s_star,
            fac_l * ut_l,
            fac_l * (e_l / rho_l + (s_star - un_l) * (s_star + p_l / sl_ul_safe)),
        ],
        axis=0,
    )
    u_star_r = np.stack(
        [
            fac_r,
            fac_r * s_star,
            fac_r * ut_r,
            fac_r * (e_r / rho_r + (s_star - un_r) * (s_star + p_r / sr_ur_safe)),
        ],
        axis=0,
    )

    f_star_l = f_l + s_l * (u_star_l - u_l_cons)
    f_star_r = f_r + s_r * (u_star_r - u_r_cons)

    return np.where(
        s_l >= 0.0,
        f_l,
        np.where(s_star >= 0.0, f_star_l, np.where(s_r >= 0.0, f_star_r, f_r)),
    )


def _flux_diff_axis_x(
    w: np.ndarray, dx: float, gamma: float, limiter: str
) -> np.ndarray:
    """Compute dF/dx on primitive array w=(rho, u, v, p) of shape (4, ny, nx)."""
    w_pad = np.pad(w, ((0, 0), (0, 0), (2, 2)), mode="edge")
    dw_l = w_pad[:, :, 1:-1] - w_pad[:, :, :-2]
    dw_r = w_pad[:, :, 2:] - w_pad[:, :, 1:-1]
    slopes = _slope_limiter(dw_l, dw_r, limiter=limiter)

    w_l = w_pad[:, :, 1:-2] + 0.5 * slopes[:, :, :-1]
    w_r = w_pad[:, :, 2:-1] - 0.5 * slopes[:, :, 1:]

    bad = (w_l[0] <= EPS) | (w_l[3] <= EPS) | (w_r[0] <= EPS) | (w_r[3] <= EPS)
    if np.any(bad):
        w_l = np.where(bad, w_pad[:, :, 1:-2], w_l)
        w_r = np.where(bad, w_pad[:, :, 2:-1], w_r)

    flux = _hllc_flux_2d_normal(
        w_l[0], w_l[1], w_l[2], w_l[3], w_r[0], w_r[1], w_r[2], w_r[3], gamma
    )
    return (flux[:, :, 1:] - flux[:, :, :-1]) / dx


def _flux_diff_axis_y(
    w: np.ndarray, dy: float, gamma: float, limiter: str
) -> np.ndarray:
    """Compute dG/dy on primitive array w=(rho, u, v, p) of shape (4, ny, nx)."""
    w_pad = np.pad(w, ((0, 0), (2, 2), (0, 0)), mode="edge")
    dw_l = w_pad[:, 1:-1, :] - w_pad[:, :-2, :]
    dw_r = w_pad[:, 2:, :] - w_pad[:, 1:-1, :]
    slopes = _slope_limiter(dw_l, dw_r, limiter=limiter)

    w_l = w_pad[:, 1:-2, :] + 0.5 * slopes[:, :-1, :]
    w_r = w_pad[:, 2:-1, :] - 0.5 * slopes[:, 1:, :]

    bad = (w_l[0] <= EPS) | (w_l[3] <= EPS) | (w_r[0] <= EPS) | (w_r[3] <= EPS)
    if np.any(bad):
        w_l = np.where(bad, w_pad[:, 1:-2, :], w_l)
        w_r = np.where(bad, w_pad[:, 2:-1, :], w_r)

    # Normal velocity is v (index 2), tangential velocity is u (index 1)
    flux_n = _hllc_flux_2d_normal(
        w_l[0], w_l[2], w_l[1], w_l[3], w_r[0], w_r[2], w_r[1], w_r[3], gamma
    )
    # Swap normal/tangential momentum components back to (rho, rho*u, rho*v, E)
    flux = flux_n[[0, 2, 1, 3], :, :]
    return (flux[:, 1:, :] - flux[:, :-1, :]) / dy


def _rhs_2d(
    q: np.ndarray, dx: float, dy: float, gamma: float, limiter: str = "vanleer"
) -> np.ndarray:
    """Compute unsplit 2D semi-discrete finite-volume residual -(dF/dx + dG/dy)."""
    rho, u, v, p = cons_to_prim_2d(q, gamma)
    w = np.stack([rho, u, v, p], axis=0)
    df_dx = _flux_diff_axis_x(w, dx, gamma, limiter=limiter)
    dg_dy = _flux_diff_axis_y(w, dy, gamma, limiter=limiter)
    return -(df_dx + dg_dy)


def solve_euler_2d(
    x: np.ndarray,
    y: np.ndarray,
    rho0: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    p0: np.ndarray,
    output_times: Iterable[float],
    gamma: float = 1.4,
    cfl: float = 0.42,
    limiter: str = "vanleer",
    progress_callback: Callable[[float, float, int], None] | None = None,
) -> Tuple[List[dict], int]:
    """Integrate the 2D Euler equations on a uniform grid (ny, nx).

    Returns (snapshots, total_steps). Each snapshot dict holds:
    time, density, velocity_x, velocity_y, pressure.
    """
    times = sorted(float(t) for t in output_times)
    if not times or times[0] < 0.0:
        raise ValueError("output_times must be a non-empty list of non-negative times.")

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    if not (
        np.allclose(np.diff(x), dx, rtol=1e-6, atol=1e-12)
        and np.allclose(np.diff(y), dy, rtol=1e-6, atol=1e-12)
    ):
        raise ValueError("2D Euler solver requires uniform x and y grids.")

    q = prim_to_cons_2d(
        np.asarray(rho0, dtype=np.float64),
        np.asarray(u0, dtype=np.float64),
        np.asarray(v0, dtype=np.float64),
        np.asarray(p0, dtype=np.float64),
        gamma,
    )

    t = 0.0
    total_steps = 0
    t_end = times[-1]
    snapshots: List[dict] = []

    for t_target in times:
        while t < t_target - 1e-12:
            rho, u, v, p = cons_to_prim_2d(q, gamma)
            a = np.sqrt(gamma * p / rho)
            rate = float(np.max(np.abs(u) + a) / dx + np.max(np.abs(v) + a) / dy)
            if not math.isfinite(rate) or rate <= 0.0:
                raise RuntimeError("Invalid CFL rate encountered in 2D solver.")
            dt = cfl / rate
            if t + dt > t_target:
                dt = t_target - t

            k1 = _rhs_2d(q, dx, dy, gamma, limiter=limiter)
            q1 = q + dt * k1
            k2 = _rhs_2d(q1, dx, dy, gamma, limiter=limiter)
            q = 0.5 * q + 0.5 * (q1 + dt * k2)
            t += dt
            total_steps += 1

            if progress_callback and total_steps % 50 == 0:
                progress_callback(t, t_end, total_steps)

        rho, u, v, p = cons_to_prim_2d(q, gamma)
        snapshots.append(
            {
                "time": float(t_target),
                "density": rho.copy(),
                "velocity_x": u.copy(),
                "velocity_y": v.copy(),
                "pressure": p.copy(),
            }
        )

    return snapshots, total_steps
