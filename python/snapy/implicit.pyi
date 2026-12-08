"""
Stub file for snapy.implicit module
"""

from typing import Callable, Dict, List, Optional, Tuple, overload
import torch


# Implicit Solver
class ImplicitOptions:
    """
    Implicit solver configuration options.

    This class manages implicit time integration parameters.
    """

    def __init__(self) -> None:
        """Initialize ImplicitOptions with default values."""
        ...

    @staticmethod
    def from_yaml(filename: str, verbose: bool = False) -> Optional["ImplicitOptions"]:
        """
        Load ImplicitOptions from a YAML file.

        Args:
            filename: Path to YAML file
            verbose: Enable verbose output

        Returns:
            ImplicitOptions loaded from file, or None when the file sets no
            implicit scheme
        """
        ...

    @overload
    def precision(self) -> str: ...

    @overload
    def precision(self, value: str) -> "ImplicitOptions": ...

    @overload
    def fallback_fp64(self) -> bool: ...

    @overload
    def fallback_fp64(self, value: bool) -> "ImplicitOptions": ...

    def __repr__(self) -> str: ...

    def type(self) -> str:
        """Get the implicit solver type (read-only)."""
        ...

    @overload
    def scheme(self) -> int:
        """Get the scheme type."""
        ...

    @overload
    def scheme(self, value: int) -> "ImplicitOptions":
        """Set the scheme type."""
        ...

    @overload
    def advection_cfl(self) -> float:
        """CFL bound on |v| in an implicit direction (default 1.0). Requires an
        implicit direction; setting it without one is a hard error."""
        ...

    @overload
    def advection_cfl(self, value: float) -> "ImplicitOptions": ...

    @overload
    def shear_cfl(self) -> float:
        """Bound dt at every x1 face whose horizontal wind jumps by at least the
        face sound speed. 0 (the default) turns it off; requires an implicit
        direction."""
        ...

    @overload
    def shear_cfl(self, value: float) -> "ImplicitOptions": ...

    @overload
    def directions(self) -> list[int]:
        """Directions of the line correction (integration/implicit-directions),
        x1 first: [1] (default), [1, 2], [1, 3] or [1, 2, 3]; applied in every
        RK3 stage."""
        ...

    @overload
    def directions(self, value: list[int]) -> "ImplicitOptions": ...

    @overload
    def theta(self) -> float:
        """Theta of the x2/x3 line corrections (integration/implicit-theta, in
        (0, 1], default 0.55): each stage solves (I + theta w2 dt J) x = du.
        Horizontal acoustic Courant number C <= 4 is the validated range for 0.55
        (Skamarock-Klemp: <= 45 deg phase, >= 0.5 amplitude per buoyancy period
        vs explicit RK3 at cfl 0.9); not enforced by max_time_step."""
        ...

    @overload
    def theta(self, value: float) -> "ImplicitOptions": ...

    @overload
    def theta_x1(self) -> float:
        """Theta of the vertical correction (integration/implicit-theta-x1, in
        (0, 1], default 1.0, the correction as before)."""
        ...

    @overload
    def theta_x1(self, value: float) -> "ImplicitOptions": ...

class ImplicitHydro:
    """
    Implicit hydrodynamics solver.

    This module handles implicit time integration for hydrodynamics.
    """

    @overload
    def __init__(self) -> None:
        """Construct a new default module."""
        ...

    @overload
    def __init__(self, options: ImplicitOptions, hydro = None) -> None:
        """
        Construct an ImplicitHydro module.

        Args:
            options: Implicit solver configuration options
            hydro: Parent hydro module (optional)
        """
        ...

    def __repr__(self) -> str: ...

    options: ImplicitOptions

    def forward(self, *args) -> torch.Tensor:
        """Forward pass through the module."""
        ...

    def module(self, name: str) -> torch.nn.Module:
        """Get a named sub-module."""
        ...

    def buffer(self, name: str) -> torch.Tensor:
        """Get a named buffer."""
        ...
