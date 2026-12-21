"""Tests for :mod:`imod.common.utilities.isg.validation`."""

from datetime import datetime, timezone

import numpy as np
import pytest
import xarray as xr

from imod.common.utilities.isg.validation import (
    GridSpec,
    validate_resolution,
    validate_target_grid,
    validate_times,
)


def _grid(x: np.ndarray, y: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        np.zeros((y.size, x.size)),
        coords={"y": y, "x": x},
        dims=("y", "x"),
    )


def test_valid_grid_descending_y() -> None:
    x = np.array([0.5, 1.5, 2.5])
    y = np.array([2.5, 1.5, 0.5])
    grid = _grid(x, y)

    spec = validate_target_grid(grid)

    assert spec == GridSpec(
        xmin=0.0,
        xmax=3.0,
        ymin=0.0,
        ymax=3.0,
        cellsize=1.0,
        nrow=3,
        ncol=3,
        y_descending=True,
        x_descending=False,
    )


def test_grid_direction_consistent() -> None:
    # Both axes ascending, which is unusual for iMOD grids but must still be
    # handled consistently.
    x = np.array([2.5, 1.5, 0.5])
    y = np.array([0.5, 1.5, 2.5])
    grid = _grid(x, y)

    spec = validate_target_grid(grid)

    assert spec.x_descending is True
    assert spec.y_descending is False
    assert spec.xmin == 0.0
    assert spec.xmax == 3.0
    assert spec.ymin == 0.0
    assert spec.ymax == 3.0


def test_rectangular_cells_raise() -> None:
    x = np.array([0.5, 1.5, 2.5])
    y = np.array([1.0, 3.0, 5.0])
    grid = _grid(x, y)

    with pytest.raises(ValueError, match="square"):
        validate_target_grid(grid)


def test_nonuniform_raises() -> None:
    x = np.array([0.5, 1.5, 3.5])
    y = np.array([2.5, 1.5, 0.5])
    grid = _grid(x, y)

    with pytest.raises(ValueError, match="regular"):
        validate_target_grid(grid)


def test_nonfinite_coords_raise() -> None:
    x = np.array([0.5, 1.5, np.nan])
    y = np.array([2.5, 1.5, 0.5])
    grid = _grid(x, y)

    with pytest.raises(ValueError, match="finite"):
        validate_target_grid(grid)


def test_times_requires_two() -> None:
    with pytest.raises(ValueError, match="at least two"):
        validate_times([datetime(2020, 1, 1)])


def test_times_not_increasing_raises() -> None:
    times = [datetime(2020, 1, 2), datetime(2020, 1, 1), datetime(2020, 1, 3)]
    with pytest.raises(ValueError, match="increasing"):
        validate_times(times)


def test_times_tzaware_raises() -> None:
    times = [
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
    ]
    with pytest.raises(ValueError, match="timezone-naive"):
        validate_times(times)


def test_resolution_nonpositive_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        validate_resolution(0.0)


def test_valid_times_returns_datetime64_ns() -> None:
    times = [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3)]

    result = validate_times(times)

    assert result.dtype == np.dtype("datetime64[ns]")
    assert result.size == 3


def test_times_nat_raises() -> None:
    import pandas as pd

    times = [datetime(2020, 1, 1), pd.NaT, datetime(2020, 1, 3)]
    with pytest.raises(ValueError, match="NaT"):
        validate_times(times)


def test_times_unrepresentable_calendar_raises() -> None:
    cftime = pytest.importorskip("cftime")
    times = [
        cftime.DatetimeProlepticGregorian(2020, 1, 1),
        cftime.DatetimeProlepticGregorian(2020, 1, 2),
    ]
    with pytest.raises(ValueError):
        validate_times(times)


def test_valid_resolution_returns_float() -> None:
    assert validate_resolution(0.5) == 0.5
