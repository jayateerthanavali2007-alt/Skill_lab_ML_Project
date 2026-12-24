"""Windows runtime helpers for Clawpack/PyClaw compiled Fortran extensions."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import List

_DLL_HANDLES: List[object] = []
_INITIALIZED = False


def ensure_pyclaw_dll_paths() -> List[str]:
    """Ensure MinGW/MSYS2/Conda Fortran runtime DLL directories are registered on Windows.

    Compiled Clawpack Riemann-solver `.pyd` extensions depend on `libgfortran`,
    `libgcc_s_seh`, and `libquadmath`. Python 3.8+ on Windows does not search
    `PATH` automatically for extension DLL dependencies, so we register them
    explicitly via `os.add_dll_directory`.
    """
    global _INITIALIZED
    added: List[str] = []
    if _INITIALIZED or os.name != "nt":
        return added
    _INITIALIZED = True

    candidates: List[Path] = []
    gf = shutil.which("gfortran")
    if gf:
        candidates.append(Path(gf).resolve().parent)

    # Common MSYS2 and Conda runtime bin directories
    candidates.extend(
        [
            Path(r"C:\msys64\ucrt64\bin"),
            Path(r"C:\msys64\mingw64\bin"),
            Path(sys.prefix) / "Library" / "bin",
            Path(sys.prefix) / "Library" / "mingw-w64" / "bin",
        ]
    )

    seen = set()
    for path in candidates:
        norm = str(path).lower()
        if norm in seen or not path.is_dir():
            continue
        seen.add(norm)
        try:
            handle = os.add_dll_directory(str(path))
            _DLL_HANDLES.append(handle)
            added.append(str(path))
        except OSError:
            pass
    return added


def has_pyclaw() -> bool:
    """Return True if Clawpack PyClaw and compiled Riemann solvers import cleanly."""
    ensure_pyclaw_dll_paths()
    try:
        import clawpack.pyclaw  # noqa: F401
        import clawpack.riemann as riemann

        return hasattr(riemann, "euler_with_efix_1D") and hasattr(
            riemann, "euler_4wave_2D"
        )
    except ImportError:
        return False
