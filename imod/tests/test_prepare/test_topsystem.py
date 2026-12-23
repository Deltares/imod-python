import numpy as np
import pytest
import xarray as xr
from pytest_cases import parametrize_with_cases

from imod.prepare.topsystem import (
    ALLOCATION_OPTION,
    DISTRIBUTING_OPTION,
    allocate_drn_cells,
    allocate_ghb_cells,
    allocate_rch_cells,
    allocate_riv_cells,
    c_leakage,
    c_radial,
    distribute_drn_conductance,
    distribute_ghb_conductance,
    distribute_riv_conductance,
)
from imod.typing import GridDataArray
from imod.typing.grid import is_unstructured, zeros_like
from imod.util.dims import enforce_dim_order


def take_nth_layer_column(grid: GridDataArray, n: int) -> GridDataArray:
    """
    Parameters
    ----------
    grid: DataArray | UgridDataArray
        grid to take values from. Must have dimensions (layer,y,x) for
        structured and (layer,{face_dim}) for unstructured grids.
    n: int
        index number in the xy plane where layer column is taken.

    Returns
    -------
    DataArray | UgridDataArray
        Column along the layer dimension at the nth cell in the xy plane.
    """
    if "time" in grid.dims:
        grid = grid.isel(time=-1)

    if is_unstructured(grid):
        return grid.values[:, n]
    else:
        return grid.values[:, n, n]


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,expected_riv,expected_drn", prefix="allocation_", has_tag="riv"
)
def test_riv_allocation(
    active, top, bottom, stage, bottom_elevation, option, expected_riv, expected_drn
):
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, bottom_elevation, drop_empty_layers=False
    )

    actual_riv = take_nth_layer_column(actual_riv_da, 0)
    empty_riv = take_nth_layer_column(actual_riv_da, 1)

    if actual_drn_da is None:
        actual_drn = None
        empty_drn = None
    else:
        actual_drn = take_nth_layer_column(actual_drn_da, 0)
        empty_drn = take_nth_layer_column(actual_drn_da, 1)

    np.testing.assert_equal(actual_riv, expected_riv)
    np.testing.assert_equal(actual_drn, expected_drn)
    assert np.all(~empty_riv)
    if empty_drn is not None:
        assert np.all(~empty_drn)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, bottom_elevation, drop_empty_layers=True
    )
    expected_riv_layers = np.nonzero(expected_riv)[0] + 1
    np.testing.assert_array_equal(
        actual_riv_da.coords["layer"].values, expected_riv_layers
    )
    if actual_drn_da is not None:
        expected_drn_layers = np.nonzero(expected_drn)[0] + 1
        np.testing.assert_array_equal(
            actual_drn_da.coords["layer"].values, expected_drn_layers
        )


@parametrize_with_cases(
    argnames="active,top,bottom,drn_elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="drn"
)
def test_drn_allocation(active, top, bottom, drn_elevation, option, expected, _):
    actual_da = allocate_drn_cells(
        option, active, top, bottom, drn_elevation, drop_empty_layers=False
    )

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_drn_cells(
        option, active, top, bottom, drn_elevation, drop_empty_layers=True
    )
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,top,bottom,head",
    prefix="ghb_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="ghb"
)
def test_ghb_allocation(active, top, bottom, head, option, expected, _):
    actual_da = allocate_ghb_cells(
        option, active, top, bottom, head, drop_empty_layers=False
    )

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_ghb_cells(
        option, active, top, bottom, head, drop_empty_layers=True
    )
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,rate",
    prefix="rch_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="rch"
)
def test_rch_allocation(active, rate, option, expected, _):
    actual_da = allocate_rch_cells(option, active, rate, drop_empty_layers=False)

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_rch_cells(option, active, rate, drop_empty_layers=True)
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,expected", prefix="distribution_", has_tag="riv"
)
def test_distribute_riv_conductance(
    active, top, bottom, stage, bottom_elevation, option, allocated_layer, expected
):
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(bottom_elevation) + 1.0

    actual_da = distribute_riv_conductance(
        option, allocated, conductance, top, bottom, k, stage, bottom_elevation
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,expected", prefix="distribution_", has_tag="drn"
)
def test_distribute_drn_conductance(
    active, top, bottom, elevation, option, allocated_layer, expected
):
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(elevation) + 1.0

    actual_da = distribute_drn_conductance(
        option, allocated, conductance, top, bottom, k, elevation
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="ghb_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,expected", prefix="distribution_", has_tag="ghb"
)
def test_distribute_ghb_conductance(
    active, top, bottom, elevation, option, allocated_layer, expected
):
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(elevation) + 1.0

    actual_da = distribute_ghb_conductance(
        option, allocated, conductance, top, bottom, k
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,expected_riv,expected_drn", prefix="allocation_", has_tag="riv"
)
def test_riv_allocation__elevation_above_surface_level(
    active, top, bottom, stage, bottom_elevation, option, expected_riv, expected_drn
):
    # Put elevations a lot above surface level. Need to be allocated to first
    # layer.
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option,
        active,
        top,
        bottom,
        stage + 100.0,
        bottom_elevation + 100.0,
        drop_empty_layers=False,
    )

    # Override expected values
    expected_riv = [True, False, False, False]
    if expected_drn:
        expected_drn = [False, False, False, False]

    actual_riv = take_nth_layer_column(actual_riv_da, 0)
    empty_riv = take_nth_layer_column(actual_riv_da, 1)

    if actual_drn_da is None:
        actual_drn = None
        empty_drn = None
    else:
        actual_drn = take_nth_layer_column(actual_drn_da, 0)
        empty_drn = take_nth_layer_column(actual_drn_da, 1)

    np.testing.assert_equal(actual_riv, expected_riv)
    np.testing.assert_equal(actual_drn, expected_drn)
    assert np.all(~empty_riv)
    if empty_drn is not None:
        assert np.all(~empty_drn)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option,
        active,
        top,
        bottom,
        stage + 100.0,
        bottom_elevation + 100.0,
        drop_empty_layers=True,
    )

    expected_riv_layers = np.nonzero(expected_riv)[0] + 1
    expected_riv_layers = (
        expected_riv_layers
        if expected_riv_layers.size > 0
        else np.arange(1, len(expected_riv) + 1)
    )
    np.testing.assert_array_equal(
        actual_riv_da.coords["layer"].values, expected_riv_layers
    )
    if actual_drn_da is not None:
        expected_drn_layers = np.nonzero(expected_drn)[0] + 1
        expected_drn_layers = (
            expected_drn_layers
            if expected_drn_layers.size > 0
            else np.arange(1, len(expected_drn) + 1)
        )
        np.testing.assert_array_equal(
            actual_drn_da.coords["layer"].values,
            expected_drn_layers,
        )


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,expected_riv,expected_drn", prefix="allocation_", has_tag="riv"
)
def test_riv_allocation__stage_equals_bottom_elevation(
    active, top, bottom, stage, bottom_elevation, option, expected_riv, expected_drn
):
    # Bottom elevation equals stage here.
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, stage, drop_empty_layers=False
    )

    # Override expected values
    if option is ALLOCATION_OPTION.first_active_to_elevation:
        expected_riv = [True, True, False, False]
    elif option is not ALLOCATION_OPTION.at_first_active:
        expected_riv = [False, True, False, False]
    if expected_drn:
        expected_drn = [True, False, False, False]

    actual_riv = take_nth_layer_column(actual_riv_da, 0)
    empty_riv = take_nth_layer_column(actual_riv_da, 1)

    if actual_drn_da is None:
        actual_drn = None
        empty_drn = None
    else:
        actual_drn = take_nth_layer_column(actual_drn_da, 0)
        empty_drn = take_nth_layer_column(actual_drn_da, 1)

    np.testing.assert_equal(actual_riv, expected_riv)
    np.testing.assert_equal(actual_drn, expected_drn)
    assert np.all(~empty_riv)
    if empty_drn is not None:
        assert np.all(~empty_drn)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, stage, drop_empty_layers=True
    )
    expected_riv_layers = np.nonzero(expected_riv)[0] + 1
    np.testing.assert_array_equal(
        actual_riv_da.coords["layer"].values, expected_riv_layers
    )
    if actual_drn_da is not None:
        expected_drn_layers = np.nonzero(expected_drn)[0] + 1
        np.testing.assert_array_equal(
            actual_drn_da.coords["layer"].values, expected_drn_layers
        )


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,expected_riv,expected_drn", prefix="allocation_", has_tag="riv"
)
def test_riv_allocation__stage_equals_bottom_elevation_equals_bottom(
    active, top, bottom, stage, bottom_elevation, option, expected_riv, expected_drn
):
    # Set bottom in layer 2 to stage, take first value (stage is equal everywhere.)
    bottom.loc[bottom.coords["layer"] == 2] = stage.values.ravel()[0]

    # Bottom elevation equals stage here.
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, stage, drop_empty_layers=False
    )

    # Override expected values
    if option is ALLOCATION_OPTION.first_active_to_elevation:
        expected_riv = [True, True, False, False]
    elif option is not ALLOCATION_OPTION.at_first_active:
        expected_riv = [False, True, False, False]
    if expected_drn:
        expected_drn = [True, False, False, False]

    actual_riv = take_nth_layer_column(actual_riv_da, 0)
    empty_riv = take_nth_layer_column(actual_riv_da, 1)

    if actual_drn_da is None:
        actual_drn = None
        empty_drn = None
    else:
        actual_drn = take_nth_layer_column(actual_drn_da, 0)
        empty_drn = take_nth_layer_column(actual_drn_da, 1)

    np.testing.assert_equal(actual_riv, expected_riv)
    np.testing.assert_equal(actual_drn, expected_drn)
    assert np.all(~empty_riv)
    if empty_drn is not None:
        assert np.all(~empty_drn)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_riv_da, actual_drn_da = allocate_riv_cells(
        option, active, top, bottom, stage, stage, drop_empty_layers=True
    )
    expected_riv_layers = np.nonzero(expected_riv)[0] + 1
    np.testing.assert_array_equal(
        actual_riv_da.coords["layer"].values, expected_riv_layers
    )
    if actual_drn_da is not None:
        expected_drn_layers = np.nonzero(expected_drn)[0] + 1
        np.testing.assert_array_equal(
            actual_drn_da.coords["layer"].values, expected_drn_layers
        )


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="drn"
)
def test_drn_allocation__elevation_above_surface_level(
    active, top, bottom, elevation, option, expected, _
):
    # Put elevations a lot above surface level. Need to be allocated to first
    # layer.
    actual_da = allocate_drn_cells(
        option,
        active,
        top,
        bottom,
        elevation + 100.0,
        drop_empty_layers=False,
    )

    # Override expected
    expected = [True, False, False, False]

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)
    if empty is not None:
        assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_drn_cells(
        option,
        active,
        top,
        bottom,
        elevation + 100.0,
        drop_empty_layers=True,
    )
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,top,bottom,drn_elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="drn"
)
def test_drn_allocation__elevation_equal_to_bottom(
    active, top, bottom, drn_elevation, option, expected, _
):
    # Set bottom in layer 3 to drain elevation, take first value (drain
    # elevation is equal everywhere.)
    bottom.loc[bottom.coords["layer"] == 3] = drn_elevation.values.ravel()[0]

    actual_da = allocate_drn_cells(
        option, active, top, bottom, drn_elevation, drop_empty_layers=False
    )

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_drn_cells(
        option, active, top, bottom, drn_elevation, drop_empty_layers=True
    )
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,top,bottom,head",
    prefix="ghb_",
)
@parametrize_with_cases(
    argnames="option,expected,_", prefix="allocation_", has_tag="ghb"
)
def test_ghb_allocation__elevation_above_surface_level(
    active, top, bottom, head, option, expected, _
):
    # Put elevations a lot above surface level. Need to be allocated to first
    # layer.
    actual_da = allocate_ghb_cells(
        option,
        active,
        top,
        bottom,
        head + 100.0,
        drop_empty_layers=False,
    )

    # Override expected
    expected = [True, False, False, False]

    actual = take_nth_layer_column(actual_da, 0)
    empty = take_nth_layer_column(actual_da, 1)

    np.testing.assert_equal(actual, expected)
    assert np.all(~empty)
    if empty is not None:
        assert np.all(~empty)

    # drop_empty_layers=True should keep only the layers with allocated cells
    actual_da = allocate_ghb_cells(
        option,
        active,
        top,
        bottom,
        head + 100.0,
        drop_empty_layers=True,
    )
    expected_layers = np.nonzero(expected)[0] + 1
    np.testing.assert_array_equal(actual_da.coords["layer"].values, expected_layers)


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="drn"
)
def test_distribute_drn_conductance__above_surface_level(
    active, top, bottom, elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([True, False, False, False])
    expected = [1.0, np.nan, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(elevation) + 1.0

    actual_da = distribute_drn_conductance(
        option, allocated, conductance, top, bottom, k, elevation + 100.0
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="drn_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="drn"
)
def test_distribute_drn_conductance__equal_to_surface_level(
    active, top, bottom, elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([True, False, False, False])
    expected = [1.0, np.nan, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(elevation) + 1.0
    elevation = zeros_like(elevation) + top

    actual_da = distribute_drn_conductance(
        option, allocated, conductance, top, bottom, k, elevation
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="riv"
)
def test_distribute_riv_conductance__above_surface_level(
    active, top, bottom, stage, bottom_elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([True, False, False, False])
    expected = [1.0, np.nan, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(bottom_elevation) + 1.0

    actual_da = distribute_riv_conductance(
        option,
        allocated,
        conductance,
        top,
        bottom,
        k,
        stage + 100.0,
        bottom_elevation + 100.0,
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="riv"
)
def test_distribute_riv_conductance__equal_to_surface_level(
    active, top, bottom, stage, bottom_elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([True, False, False, False])
    expected = [1.0, np.nan, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(bottom_elevation) + 1.0
    elevation = zeros_like(bottom_elevation) + top

    actual_da = distribute_riv_conductance(
        option,
        allocated,
        conductance,
        top,
        bottom,
        k,
        elevation,
        elevation,
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="riv"
)
def test_distribute_riv_conductance__stage_equal_to_bottom_elevation(
    active, top, bottom, stage, bottom_elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([False, True, False, False])
    expected = [np.nan, 1.0, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(bottom_elevation) + 1.0

    actual_da = distribute_riv_conductance(
        option,
        allocated,
        conductance,
        top,
        bottom,
        k,
        stage,
        stage,
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@parametrize_with_cases(
    argnames="active,top,bottom,stage,bottom_elevation",
    prefix="riv_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="riv"
)
def test_distribute_riv_conductance__stage_equal_to_bottom_elevation_equal_to_bottom(
    active, top, bottom, stage, bottom_elevation, option, allocated_layer, _
):
    # Set bottom in layer 2 to stage, take first value (stage is equal everywhere.)
    bottom.loc[bottom.coords["layer"] == 2] = stage.values.ravel()[0]

    allocated_layer.data = np.array([False, True, False, False])
    expected = [np.nan, 1.0, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(bottom_elevation) + 1.0

    actual_da = distribute_riv_conductance(
        option,
        allocated,
        conductance,
        top,
        bottom,
        k,
        stage,
        stage,
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize(
    "option, expected",
    [
        (DISTRIBUTING_OPTION.by_crosscut_thickness, [2 / 3, 1 / 3]),
        (DISTRIBUTING_OPTION.by_corrected_thickness, [0.8, 0.2]),
    ],
)
def test_distribute_riv_conductance__stage_above_model_top(option, expected):
    """
    Only the part of the river inside the model is crosscut, as in iMOD5. The
    stage is 1.0 above the model top: layer 1 (2.0 to 1.0) is fully crosscut,
    layer 2 (1.0 to 0.0) half.
    """
    coords = {"layer": [1, 2], "y": [1.5, 0.5], "x": [0.5, 1.5]}
    layered = xr.DataArray(np.ones((2, 2, 2)), coords=coords, dims=("layer", "y", "x"))
    planar = layered.sel(layer=1, drop=True)
    layer_bottom = xr.DataArray([1.0, 0.0], coords={"layer": [1, 2]}, dims="layer")

    actual = distribute_riv_conductance(
        option,
        layered.astype(bool),
        planar,
        planar * 2.0,
        layer_bottom * layered,
        layered,
        planar * 3.0,
        planar * 0.5,
    )

    np.testing.assert_allclose(take_nth_layer_column(actual, 0), expected)


@parametrize_with_cases(
    argnames="active,top,bottom,elevation",
    prefix="ghb_",
)
@parametrize_with_cases(
    argnames="option,allocated_layer,_", prefix="distribution_", has_tag="ghb"
)
def test_distribute_ghb_conductance__above_surface_level(
    active, top, bottom, elevation, option, allocated_layer, _
):
    allocated_layer.data = np.array([True, False, False, False])
    expected = [1.0, np.nan, np.nan, np.nan]
    allocated = enforce_dim_order(active & allocated_layer)
    k = xr.DataArray(
        [2.0, 2.0, 1.0, 1.0], coords={"layer": [1, 2, 3, 4]}, dims=("layer",)
    )

    conductance = zeros_like(elevation) + 1.0

    actual_da = distribute_ghb_conductance(
        option, allocated, conductance, top, bottom, k
    )
    actual = take_nth_layer_column(actual_da, 0)

    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("kh, kv", [(10.0, 1.0), (5.0, 5.0)])
def test_c_leakage(kh, kv):
    D = 5.0
    c0 = 2.0
    c1 = 100.0
    B = 2.0
    length = 50.0
    dx = 100.0
    dy = -100.0

    # Compute the expected value by hand.
    def f(x):
        return x / np.tanh(x)

    cell_area = abs(dx * dy)
    fraction_wetted = length * B / cell_area
    L = (cell_area - length * B) / length
    c1_prime = c1 + D / kv
    labda_B = np.sqrt((kh * D * c1_prime * c0) / (c1_prime + c0))
    labda_L = np.sqrt(c1_prime * kh * D)
    x_B = B / (2.0 * labda_B)
    x_L = L / (2.0 * labda_L)
    c_rad = (
        L
        / (np.pi * np.sqrt(kh * kv))
        * np.log((4.0 * D) / (np.pi * B) * np.sqrt(kh / kv))
    )
    c_L = (c0 + c1_prime) * f(x_L) + (c0 * L / B) * f(x_B)
    c_B = (c1_prime + c0) / (c_L - c0 * L / B) * c_L
    c_total = 1.0 / (fraction_wetted / c_B + (1.0 - fraction_wetted) / c_L) + c_rad
    expected = c_total - c1_prime

    def da(value):
        return xr.DataArray([[value]], coords={"y": [0.5], "x": [0.5]}, dims=("y", "x"))

    actual = c_leakage(
        da(kh), da(kv), da(D), da(c0), da(c1), da(B), da(length), da(dx), da(dy)
    )
    np.testing.assert_allclose(actual.values, [[expected]])

    # Check the radial resistance separately as well.
    actual_rad = c_radial(da(L), da(kh), da(kv), da(B), da(D))
    np.testing.assert_allclose(actual_rad.values, [[c_rad]])


def _da(value):
    return xr.DataArray([[value]], coords={"y": [0.5], "x": [0.5]}, dims=("y", "x"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_c_leakage__large_argument(dtype):
    kh, kv, D, c0, c1, B, length, dx, dy = (
        _da(value).astype(dtype)
        for value in (0.1, 0.1, 1.0, 1.0, 1.0, 2.0, 5.0, 100.0, -100.0)
    )
    # Ditch distance L is 1998 m, so that x_L is about 950. For such large
    # arguments x * coth(x) equals x.
    L = 1998.0
    c1_prime = 11.0
    x_L = L / (2.0 * np.sqrt(c1_prime * 0.1))
    x_B = 1.0 / np.sqrt(0.1 * c1_prime / (c1_prime + 1.0))
    c_L = (1.0 + c1_prime) * x_L + (L / 2.0) * x_B / np.tanh(x_B)
    c_B = (c1_prime + 1.0) / (c_L - L / 2.0) * c_L
    # The radial resistance is zero for these values.
    expected = 1.0 / (0.001 / c_B + 0.999 / c_L) - c1_prime

    with np.errstate(over="raise", invalid="raise"):
        actual = c_leakage(kh, kv, D, c0, c1, B, length, dx, dy)

    np.testing.assert_allclose(actual.values, [[expected]], rtol=1e-5)


@pytest.mark.parametrize(
    "c0, length",
    [
        (0.0, 50.0),  # No bed resistance: x_B is infinite
        (2.0, 5000.0),  # Cell fully covered by water: x_L is zero
    ],
)
def test_c_leakage__limits(c0, length):
    actual = c_leakage(
        *(
            _da(value)
            for value in (10.0, 1.0, 5.0, c0, 100.0, 2.0, length, 100.0, -100.0)
        )
    )

    assert np.isfinite(actual.values).all()
