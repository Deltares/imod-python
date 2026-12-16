"""Tests for the public :func:`imod.prepare.rasterize_isg`."""

from datetime import datetime
from pathlib import Path
from typing import Any

import dask.array
import numpy as np
import pytest
import xarray as xr

import imod
from imod.prepare import isg as isg_module
from imod.prepare import rasterize_isg
from imod.tests.fixtures.isg_fixtures import (
    make_single_segment_2d_isg,
    make_single_segment_isg,
)
from imod.tests.test_formats.test_isg import write_riv

TIMES = [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)]
TIME_VARYING = ("conductance", "stage", "infiltration_factor")


def make_target(
    xmin: float, xmax: float, ymin: float, ymax: float, cellsize: float
) -> xr.DataArray:
    x = np.arange(xmin + 0.5 * cellsize, xmax, cellsize)
    y = np.arange(ymax - 0.5 * cellsize, ymin, -cellsize)
    return xr.DataArray(
        np.ones((y.size, x.size)),
        coords={"y": y, "x": x, "dx": cellsize, "dy": -cellsize},
        dims=("y", "x"),
    )


def oblique_1d_isg() -> Any:
    """A bent, oblique segment with walls, a weir and varying forcing."""
    return make_single_segment_isg(
        x=(3.0, 47.0, 95.0),
        y=(-12.0, 4.0, 13.0),
        calc_dist=(0.0, 90.0),
        wlvl=(10.0, 10.6, 9.9, 10.4),
        btml=(8.0, 8.2, 7.9, 8.1),
        resis=(1.0, 2.0, 1.5, 3.0),
        inff=(0.2, 0.4, 0.6, 0.8),
        section_n=(4,),
        section_a=(-6.0, -6.0, 4.0, 4.0),
        section_b=(2.0, 0.3, 0.0, 2.0),
        section_c=(0.03, 0.03, 0.03, 0.03),
        nstw=1,
        istw=1,
        ist1_n=(2,),
        ist1_iref=(1,),
        ist1_dist=(50.0,),
        ist1_cname=("Weir 1",),
        ist2_idate=(20200101, 20200201),
        ist2_wlvl_up=(10.2, 10.7),
        ist2_wlvl_dwn=(9.6, 10.1),
    )


def assert_datasets_close(actual: xr.Dataset, expected: xr.Dataset) -> None:
    assert set(actual.data_vars) == set(expected.data_vars)
    for name in expected.data_vars:
        assert actual[name].dims == expected[name].dims
        np.testing.assert_allclose(
            actual[name].values, expected[name].values, rtol=1e-12, atol=0.0
        )
    for name in expected.coords:
        np.testing.assert_array_equal(actual[name].values, expected[name].values)


def test_dataset_fields_dims_dtype(isg_1d_straight):
    target = make_target(0.0, 100.0, -20.0, 20.0, 10.0)
    ds = rasterize_isg(isg_1d_straight, target, TIMES)

    assert isinstance(ds, xr.Dataset)
    assert set(ds.data_vars) == {*TIME_VARYING, "bottom_elevation"}
    for name in TIME_VARYING:
        assert ds[name].dims == ("time", "y", "x")
        assert ds[name].dtype == np.float64
    assert ds["bottom_elevation"].dims == ("y", "x")
    assert ds["bottom_elevation"].dtype == np.float64
    np.testing.assert_array_equal(
        ds["time"].values, np.array(TIMES[:-1], dtype="datetime64[ns]")
    )

    # The 10 m half-width channel covers the two central rows only.
    wet_rows = np.isfinite(ds["conductance"].values).all(axis=(0, 2))
    np.testing.assert_array_equal(wet_rows, [False, True, True, False])
    np.testing.assert_allclose(ds["stage"].values[:, 1:3, :][0], 10.0)
    np.testing.assert_allclose(ds["stage"].values[:, 1:3, :][1], 10.5)
    np.testing.assert_allclose(ds["infiltration_factor"].values[:, 1:3, :], 0.5)
    bottom = ds["bottom_elevation"].values
    assert np.isnan(bottom[[0, 3]]).all()
    assert ((bottom[1:3] >= 8.0) & (bottom[1:3] < 8.1)).all()
    assert (ds["conductance"].values[:, 1:3, :] > 0.0).all()
    # Fully wet V profile: 100 m x 20 m, slope 1/5, resistance 1.
    np.testing.assert_allclose(
        ds["conductance"].sum(("y", "x")).values, 2000.0 * np.sqrt(1.04)
    )


def test_lazy_output_on_footprint_cells(isg_1d_straight, monkeypatch):
    target = make_target(0.0, 1000.0, -500.0, 500.0, 10.0)
    sizes: list[int] = []
    empty_sums = isg_module.empty_sums

    def spy(n_period: int, n_cell: int) -> Any:
        sizes.append(n_cell)
        return empty_sums(n_period, n_cell)

    monkeypatch.setattr(isg_module, "empty_sums", spy)
    ds = rasterize_isg(isg_1d_straight, target, TIMES)

    # Sums are only allocated for the 20 wet cells, never for the full grid.
    assert sizes
    assert max(sizes) == 20
    for name in TIME_VARYING:
        assert isinstance(ds[name].data, dask.array.Array)
        assert ds[name].chunks == ((1, 1), (target.sizes["y"],), (target.sizes["x"],))
    assert isinstance(ds["bottom_elevation"].data, np.ndarray)
    assert int(np.isfinite(ds["conductance"].values[0]).sum()) == 20


def test_footprint_and_walls_summed():
    # Box profile 10 m wide with 2 m high walls, wet height 2 (and 2.5).
    network = make_single_segment_isg(
        section_n=(4,),
        section_a=(-5.0, -5.0, 5.0, 5.0),
        section_b=(2.0, 0.0, 0.0, 2.0),
        section_c=(0.03, 0.03, 0.03, 0.03),
    )
    target = make_target(0.0, 100.0, -20.0, 20.0, 10.0)
    ds = rasterize_isg(network, target, TIMES)

    # Footprint 100 * 10, plus two walls of 100 m times wet height 2.
    np.testing.assert_allclose(ds["conductance"].sum(("y", "x")).values, 1400.0)
    np.testing.assert_allclose(ds["bottom_elevation"].min().item(), 8.0)


def test_dry_masks_nan():
    # January: stage equal to BTML, so the whole profile is dry.
    network = make_single_segment_isg(wlvl=(8.0, 10.0, 8.0, 10.0))
    target = make_target(0.0, 100.0, -20.0, 20.0, 10.0)
    ds = rasterize_isg(network, target, TIMES)

    for name in TIME_VARYING:
        assert np.isnan(ds[name].values[0]).all()
    wet = np.isfinite(ds["conductance"].values[1])
    assert wet.any()
    for name in TIME_VARYING:
        np.testing.assert_array_equal(np.isfinite(ds[name].values[1]), wet)
    np.testing.assert_array_equal(np.isfinite(ds["bottom_elevation"].values), wet)


def test_path_and_object_equal(tmp_path: Path):
    path = write_riv(tmp_path / "riv", np.float32)
    target = make_target(-25.0, 225.0, -50.0, 100.0, 12.5)
    times = [datetime(1980, 1, 1), datetime(1980, 2, 1), datetime(1980, 3, 1)]

    from_path = rasterize_isg(path, target, times)
    from_str = rasterize_isg(str(path), target, times)
    from_object = rasterize_isg(imod.formats.isg.read(path), target, times)

    assert np.isfinite(from_object["conductance"].values).any()
    xr.testing.assert_identical(from_path, from_object)
    xr.testing.assert_identical(from_str, from_object)


@pytest.mark.parametrize(
    "network, extent, cellsize",
    [
        (oblique_1d_isg(), (0.0, 105.0, -21.0, 21.0), 7.0),
        (make_single_segment_2d_isg(), (-5.0, 15.0, -5.0, 5.0), 2.5),
    ],
    ids=["1d", "2d"],
)
@pytest.mark.parametrize("max_cells, period_chunk", [(1, 1), (4, 2)])
def test_chunking_invariant(
    monkeypatch, network, extent, cellsize, max_cells, period_chunk
):
    target = make_target(*extent, cellsize)
    times = [
        datetime(2020, 1, 1),
        datetime(2020, 1, 20),
        datetime(2020, 2, 10),
        datetime(2020, 3, 1),
    ]
    single = rasterize_isg(network, target, times)
    assert np.isfinite(single["conductance"].values).any()

    monkeypatch.setattr(isg_module, "_MAX_CHUNK_CELLS", max_cells)
    monkeypatch.setattr(isg_module, "_MAX_CHUNK_SAMPLES", 1)
    monkeypatch.setattr(isg_module, "_PERIOD_CHUNK", period_chunk)
    spatial = isg_module._spatial_chunks(
        isg_module.validate_target_grid(target), 1, "1d"
    )
    assert len(spatial) > 1
    chunked = rasterize_isg(network, target, times)

    assert_datasets_close(chunked, single)


def test_coords_preserved(isg_1d_bend):
    target = make_target(0.0, 120.0, -20.0, 110.0, 10.0)
    reference = rasterize_isg(isg_1d_bend, target, TIMES)

    # Ascending y, (x, y) dimension order and extra non-dimension coords.
    flipped = target.isel(y=slice(None, None, -1)).transpose("x", "y")
    flipped = flipped.assign_coords(
        dy=10.0, layer=3, xlabel=("x", np.arange(flipped["x"].size))
    )
    ds = rasterize_isg(isg_1d_bend, flipped, TIMES)

    for name in TIME_VARYING:
        assert ds[name].dims == ("time", "x", "y")
    assert ds["bottom_elevation"].dims == ("x", "y")
    for name, coord in flipped.coords.items():
        xr.testing.assert_identical(ds[name], coord)
    expected = reference.isel(y=slice(None, None, -1)).transpose("time", "x", "y")
    for name in ds.data_vars:
        np.testing.assert_allclose(ds[name].values, expected[name].values, rtol=1e-12)
    assert np.isfinite(ds["bottom_elevation"].values).any()


@pytest.mark.parametrize("offgrid", [False, True])
def test_all_dry(offgrid):
    if offgrid:
        network = make_single_segment_isg()
        target = make_target(500.0, 600.0, 500.0, 540.0, 10.0)
    else:
        network = make_single_segment_isg(wlvl=(8.0, 7.0, 8.0, 7.0))
        target = make_target(0.0, 100.0, -20.0, 20.0, 10.0)
    ds = rasterize_isg(network, target, TIMES)

    assert ds["conductance"].shape == (2, 4, 10)
    for name in ds.data_vars:
        assert np.isnan(ds[name].values).all()
