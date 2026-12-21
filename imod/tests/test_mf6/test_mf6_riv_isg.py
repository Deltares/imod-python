"""Tests for :meth:`imod.mf6.River.from_imod5_isg`."""

from datetime import datetime
from typing import Any

import numpy as np
import pytest
import xarray as xr
import xugrid as xu

import imod
from imod.mf6.dis import StructuredDiscretization
from imod.mf6.disv import VerticesDiscretization
from imod.mf6.npf import NodePropertyFlow
from imod.prepare import rasterize_isg
from imod.prepare.topsystem.allocation import ALLOCATION_OPTION
from imod.prepare.topsystem.conductance import DISTRIBUTING_OPTION
from imod.tests.fixtures.isg_fixtures import make_single_segment_isg

TIMES = [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)]
ALLOCATION = ALLOCATION_OPTION.stage_to_riv_bot
DISTRIBUTING = DISTRIBUTING_OPTION.by_corrected_transmissivity


def make_idomain() -> xr.DataArray:
    # 3 layers, 4 rows (y from 20 to -20) and 10 columns (x from 0 to 100).
    cellsize = 10.0
    x = np.arange(5.0, 100.0, cellsize)
    y = np.arange(15.0, -20.0, -cellsize)
    layer = np.array([1, 2, 3])
    return xr.DataArray(
        np.ones((layer.size, y.size, x.size), dtype=np.int32),
        coords={"layer": layer, "y": y, "x": x, "dx": cellsize, "dy": -cellsize},
        dims=("layer", "y", "x"),
    )


def make_dis(idomain: xr.DataArray | None = None) -> StructuredDiscretization:
    if idomain is None:
        idomain = make_idomain()
    # The river stage (10.0 - 10.5) lies in layer 2, its bottom (8.0) in
    # layer 3.
    bottom = xr.DataArray([12.0, 9.0, -10.0], coords={"layer": [1, 2, 3]})
    bottom = (bottom * xr.ones_like(idomain, dtype=float)).transpose(*idomain.dims)
    top = xr.full_like(idomain.isel(layer=0, drop=True), 20.0, dtype=float)
    return StructuredDiscretization(top=top, bottom=bottom, idomain=idomain)


def make_npf(dis: StructuredDiscretization) -> NodePropertyFlow:
    idomain = dis["idomain"]
    return NodePropertyFlow(
        icelltype=xr.zeros_like(idomain),
        k=xr.ones_like(idomain, dtype=float),
        k33=xr.ones_like(idomain, dtype=float),
    )


def network(inff: float = 0.5, **kwargs: Any) -> Any:
    return make_single_segment_isg(inff=(inff,) * 4, **kwargs)


def total_conductance(isg: Any, dis: StructuredDiscretization) -> np.ndarray:
    template = dis["idomain"].isel(layer=0, drop=True)
    ds = rasterize_isg(isg, template, TIMES)
    return ds["conductance"].sum(("y", "x")).to_numpy()


def summed(package: Any, name: str) -> np.ndarray:
    return package[name].sum(("layer", "y", "x")).to_numpy()


def from_isg(
    isg: Any,
    dis: StructuredDiscretization | VerticesDiscretization,
    distributing: DISTRIBUTING_OPTION = DISTRIBUTING,
    allocation_option: ALLOCATION_OPTION = ALLOCATION,
    **kwargs: Any,
) -> tuple[Any, Any]:
    npf = make_npf(make_dis())
    return imod.mf6.River.from_imod5_isg(
        isg, dis, npf, TIMES, allocation_option, distributing, **kwargs
    )


def test_factor_one_only_riv():
    dis = make_dis()
    isg = network(inff=1.0)
    riv, drn = from_isg(isg, dis)

    assert isinstance(riv, imod.mf6.River)
    assert drn is None
    np.testing.assert_array_equal(
        riv["time"].to_numpy(), np.array(TIMES[:-1], dtype="datetime64[ns]")
    )
    np.testing.assert_allclose(
        summed(riv, "conductance"), total_conductance(isg, dis), rtol=1e-12
    )
    # Identical NaN mask for stage, conductance and bottom per cell-period.
    wet = riv["conductance"].notnull()
    assert wet.any()
    xr.testing.assert_equal(riv["stage"].notnull(), wet)
    xr.testing.assert_equal(riv["bottom_elevation"].notnull(), wet)
    # Default allocation over the layers containing stage to bottom.
    assert set(riv["layer"].to_numpy()) == {2, 3}


def test_factor_zero_only_drn():
    dis = make_dis()
    isg = network(inff=0.0)
    riv, drn = from_isg(isg, dis)

    assert riv is None
    assert isinstance(drn, imod.mf6.Drainage)
    np.testing.assert_allclose(
        summed(drn, "conductance"), total_conductance(isg, dis), rtol=1e-12
    )
    # Drainage elevation is the river stage.
    elevation = drn["elevation"].max(("layer", "y", "x")).to_numpy()
    np.testing.assert_allclose(elevation, [10.0, 10.5])


def test_intermediate_split_sums_to_total():
    dis = make_dis()
    isg = network(inff=0.3)
    riv, drn = from_isg(isg, dis)

    total = total_conductance(isg, dis)
    riv_cond = summed(riv, "conductance")
    drn_cond = summed(drn, "conductance")
    np.testing.assert_allclose(riv_cond, 0.3 * total, rtol=1e-6)
    np.testing.assert_allclose(drn_cond, 0.7 * total, rtol=1e-6)
    np.testing.assert_allclose(riv_cond + drn_cond, total, rtol=1e-12)
    # Both packages pass the write validation.
    idomain = dis["idomain"]
    for package in (riv, drn):
        errors = package._validate(
            package._write_schemata,
            idomain=idomain,
            bottom=dis["bottom"],
            icelltype=xr.zeros_like(idomain),
        )
        assert not errors
    # Drainage cells coincide with river cells, at river stage.
    xr.testing.assert_equal(
        drn["elevation"].where(drn["conductance"].notnull()),
        riv["stage"].where(riv["conductance"].notnull()),
    )


def test_layer_positive_explicit():
    dis = make_dis()
    # Stage (15.0 - 15.5) and bottom (13.0) both lie in layer 1 (12 - 20).
    isg = network(inff=1.0, wlvl=(15.0, 15.5, 15.0, 15.5), btml=(13.0,) * 4)
    riv, drn = from_isg(isg, dis, layer=1)

    assert drn is None
    np.testing.assert_array_equal(riv["layer"].to_numpy(), [1])
    # No distribution over layers: all conductance in the explicit layer.
    np.testing.assert_allclose(
        summed(riv, "conductance"), total_conductance(isg, dis), rtol=1e-12
    )
    assert (
        (riv["stage"] >= riv["bottom_elevation"])
        .where(riv["conductance"].notnull(), True)
        .all()
    )
    idomain = dis["idomain"]
    errors = riv._validate(
        riv._write_schemata,
        idomain=idomain,
        bottom=dis["bottom"],
        icelltype=xr.zeros_like(idomain),
    )
    assert not errors


def test_drn_above_with_intermediate_factor():
    # Allocation drainage above the stage (layer 1) combined with the
    # infiltration drainage of the river layers (2 and 3).
    dis = make_dis()
    isg = network(inff=0.3)
    riv, drn = from_isg(
        isg, dis, allocation_option=ALLOCATION_OPTION.stage_to_riv_bot_drn_above
    )

    total = total_conductance(isg, dis)
    riv_cond = summed(riv, "conductance")
    drn_cond = summed(drn, "conductance")
    np.testing.assert_allclose(riv_cond + drn_cond, total, rtol=1e-12)
    assert set(riv["layer"].to_numpy()) == {2, 3}
    assert set(drn["layer"].to_numpy()) == {1, 2, 3}
    above = drn["conductance"].sel(layer=1).sum(("y", "x")).to_numpy()
    assert (above > 0.0).all()
    river_layers = drn["conductance"].sel(layer=[2, 3]).sum(("layer", "y", "x"))
    np.testing.assert_allclose(riv_cond, 0.3 * (total - above), rtol=1e-6)
    np.testing.assert_allclose(
        river_layers.to_numpy(), 0.7 * (total - above), rtol=1e-6
    )


def test_layer_negative_first_active():
    idomain = make_idomain()
    # Layer 1 is inactive in the first column, so the first active layer
    # there is layer 2.
    idomain[0, :, 0] = 0
    dis = make_dis(idomain)
    isg = network(inff=1.0)
    # The stage lies below layer 1, so distribute by layer transmissivity
    # rather than by the wetted part of the layer.
    riv, _ = from_isg(isg, dis, DISTRIBUTING_OPTION.by_layer_transmissivity, layer=-1)

    np.testing.assert_allclose(
        summed(riv, "conductance"), total_conductance(isg, dis), rtol=1e-12
    )
    wet = riv["conductance"].notnull().any("time")
    assert wet.sel(layer=1).isel(x=slice(1, None)).any()
    assert not wet.sel(layer=1).isel(x=0).any()
    assert wet.sel(layer=2).isel(x=0).any()
    assert not wet.sel(layer=2).isel(x=slice(1, None)).any()
    assert 3 not in riv["layer"].to_numpy()


@pytest.mark.parametrize("layer", [4, 1.5])
def test_invalid_layer_raises(layer):
    with pytest.raises(ValueError, match="layer"):
        from_isg(network(), make_dis(), layer=layer)


@pytest.mark.parametrize("layer", [0, 2])
def test_inactive_cells_masked(layer):
    idomain = make_idomain()
    # Fully inactive first column, and layer 2 inactive in the last column.
    idomain[:, :, 0] = 0
    idomain[1, :, -1] = -1
    dis = make_dis(idomain)
    isg = network(inff=0.5)
    riv, drn = from_isg(isg, dis, layer=layer)

    for package in (riv, drn):
        wet = package["conductance"].notnull().any("time")
        assert wet.any()
        assert not (wet & (idomain.sel(layer=wet["layer"]) <= 0)).any()
        assert not wet.isel(x=0).any()
        assert not wet.sel(layer=2).isel(x=-1).any()


def test_all_dry_returns_none_none():
    isg = network(wlvl=(8.0, 8.0, 8.0, 8.0))
    riv, drn = from_isg(isg, make_dis())
    assert riv is None
    assert drn is None


def test_disv_raises():
    dis = make_dis()
    disv = VerticesDiscretization(
        top=xu.UgridDataArray.from_structured2d(dis["top"]),
        bottom=xu.UgridDataArray.from_structured2d(dis["bottom"]),
        idomain=xu.UgridDataArray.from_structured2d(dis["idomain"]),
    )
    with pytest.raises(TypeError, match="StructuredDiscretization"):
        from_isg(network(), disv)
