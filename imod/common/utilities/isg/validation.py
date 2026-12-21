"""
Input validation for the ISG rasterizer.

This module validates the ``target_grid``, ``times``, and ``resolution``
arguments shared by the public ISG rasterization interfaces. Validation is
strict: inputs are rejected with a clear :class:`ValueError` rather than
silently coerced, snapped, or repaired.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

#: Relative and absolute tolerance used when checking that coordinates are
#: regularly spaced or that cells are square. Coordinates are typically
#: stored as (single or double precision) floats, so a tight but
#: floating-point-safe tolerance is used.
_RTOL = 1.0e-5
_ATOL = 1.0e-8


class GridSpec(NamedTuple):
    """
    Geometric specification of a validated, regular, square-celled target
    grid.

    Parameters
    ----------
    xmin: float
        Left edge of the grid (not snapped to any global reference).
    xmax: float
        Right edge of the grid.
    ymin: float
        Bottom edge of the grid.
    ymax: float
        Top edge of the grid.
    cellsize: float
        Positive, uniform cell size along both x and y.
    nrow: int
        Number of rows (size along y).
    ncol: int
        Number of columns (size along x).
    y_descending: bool
        ``True`` if the y coordinate decreases with increasing index, as is
        conventional for iMOD grids.
    x_descending: bool
        ``True`` if the x coordinate decreases with increasing index.
    """

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    cellsize: float
    nrow: int
    ncol: int
    y_descending: bool
    x_descending: bool


def _validate_axis(
    target_grid: xr.DataArray, dim: str
) -> tuple[np.ndarray, float, bool]:
    """
    Validate a single coordinate axis of ``target_grid``.

    Returns
    -------
    values: np.ndarray
        The coordinate values as float64.
    cellsize: float
        The positive, uniform cell size along this axis.
    descending: bool
        Whether the coordinate decreases with increasing index.
    """
    values = target_grid[dim].to_numpy().astype(np.float64)
    if values.size < 2:
        raise ValueError(
            f"target_grid coordinate '{dim}' must have at least two cells to "
            f"determine a cell size, got size {values.size}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"target_grid coordinate '{dim}' must contain only finite values."
        )

    diffs = np.diff(values)
    if np.all(diffs > 0):
        descending = False
    elif np.all(diffs < 0):
        descending = True
    else:
        raise ValueError(
            f"target_grid coordinate '{dim}' must be monotonically "
            "increasing or decreasing."
        )

    cellsize = float(abs(diffs[0]))
    if not np.allclose(np.abs(diffs), cellsize, rtol=_RTOL, atol=_ATOL):
        raise ValueError(
            f"target_grid coordinate '{dim}' must be regularly spaced "
            "(constant cell size); non-uniform spacing was found."
        )
    if cellsize <= 0:
        raise ValueError(
            f"target_grid coordinate '{dim}' must have a positive cell size."
        )
    return values, cellsize, descending


def validate_target_grid(target_grid: xr.DataArray) -> GridSpec:
    """
    Validate a 2-D (y, x) target grid and derive its geometric specification.

    The grid must have finite, monotonic, regularly spaced cell-centre
    coordinates along both ``x`` and ``y``, with an equal (square) cell size
    along both axes. Extent edges are derived from the centre coordinates and
    cell size, i.e. ``edge = centre +/- 0.5 * cellsize``; they are not
    snapped to any global reference grid.

    Parameters
    ----------
    target_grid: xr.DataArray
        2-D spatial template with ``x`` and ``y`` cell-centre coordinates.
        Its values do not define the active domain.

    Returns
    -------
    GridSpec
        The validated grid geometry.

    Raises
    ------
    ValueError
        If ``target_grid`` is not 2-D with dimensions ``x`` and ``y``, if its
        coordinates are non-finite, non-monotonic, irregularly spaced, or if
        the cell size is not square (equal along x and y).
    """
    if target_grid.ndim != 2 or set(target_grid.dims) != {"x", "y"}:
        raise ValueError(
            "target_grid must be 2-D with dimensions 'x' and 'y', got dims "
            f"{target_grid.dims!r}."
        )

    x, dx, x_descending = _validate_axis(target_grid, "x")
    y, dy, y_descending = _validate_axis(target_grid, "y")

    if not np.isclose(dx, dy, rtol=_RTOL, atol=_ATOL):
        raise ValueError(
            "target_grid cells must be square (equal cell size along x and "
            f"y), got dx={dx} and dy={dy}."
        )

    return GridSpec(
        xmin=float(x.min() - 0.5 * dx),
        xmax=float(x.max() + 0.5 * dx),
        ymin=float(y.min() - 0.5 * dy),
        ymax=float(y.max() + 0.5 * dy),
        cellsize=dx,
        nrow=y.size,
        ncol=x.size,
        y_descending=y_descending,
        x_descending=x_descending,
    )


def validate_times(times: Sequence[datetime]) -> np.ndarray:
    """
    Validate time edges and convert them to ``datetime64[ns]``.

    ``times`` must contain at least two strictly increasing, finite,
    timezone-naive datetimes. Calendars that cannot be represented by
    ``numpy.datetime64[ns]`` (e.g. ``cftime`` objects, or dates outside the
    year 1678-2261 range) are rejected rather than coerced.

    Parameters
    ----------
    times: Sequence[datetime]
        Time edges. Output coordinate ``time`` represents half-open periods
        ``[times[i], times[i + 1])``; the final edge in ``times`` bounds the
        last period and is not itself a period start.

    Returns
    -------
    np.ndarray
        1-D array of dtype ``datetime64[ns]``.

    Raises
    ------
    ValueError
        If fewer than two times are given, if they are not strictly
        increasing, if any value is missing (``NaT``), timezone-aware, or
        cannot be represented as ``datetime64[ns]``.
    """
    n = len(times)
    if n < 2:
        raise ValueError(f"times must contain at least two edges, got {n}.")

    timestamps = []
    for time in times:
        if not isinstance(time, datetime):
            raise ValueError(
                "times must be datetime.datetime instances representable by "
                f"numpy datetime64[ns]; got {time!r} of type {type(time)!r}."
            )
        if pd.isna(time):
            raise ValueError("times must not contain NaT (not-a-time) values.")
        if time.tzinfo is not None:
            raise ValueError(
                f"times must be timezone-naive; got a timezone-aware datetime {time!r}."
            )
        try:
            timestamp = pd.Timestamp(time)
        except (pd.errors.OutOfBoundsDatetime, OverflowError, ValueError) as e:
            raise ValueError(
                "times must be representable by numpy datetime64[ns] "
                f"(years 1678-2261); {time!r} is not: {e}"
            ) from e
        timestamps.append(timestamp)

    array = np.array(timestamps, dtype="datetime64[ns]")
    if np.any(np.isnat(array)):
        raise ValueError("times must not contain NaT (not-a-time) values.")

    diffs = np.diff(array)
    if not np.all(diffs > np.timedelta64(0, "ns")):
        raise ValueError("times must be strictly increasing.")

    return array


def validate_resolution(resolution: float) -> float:
    """
    Validate the horizontal sample spacing used for 1-D profile sampling.

    Parameters
    ----------
    resolution: float
        Positive, finite horizontal sample spacing in model length units.

    Returns
    -------
    float
        The validated resolution.

    Raises
    ------
    ValueError
        If ``resolution`` is not positive and finite.
    """
    value = float(resolution)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"resolution must be a positive, finite number, got {resolution!r}."
        )
    return value
