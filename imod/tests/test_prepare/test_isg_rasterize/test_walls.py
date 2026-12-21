"""Tests for the analytic vertical walls in
:mod:`imod.common.utilities.isg.profile1d`."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import xarray as xr

from imod.common.utilities.isg import aggregate
from imod.common.utilities.isg.aggregate import (
    aggregate_periods,
    finalize,
    merge,
)
from imod.common.utilities.isg.forcing import (
    SIDE_DOWNSTREAM,
    SIDE_UPSTREAM,
    Forcing,
    interpolate_forcing,
)
from imod.common.utilities.isg.profile1d import (
    sample_1d_footprint,
    wall_contributions,
)
from imod.common.utilities.isg.validation import validate_target_grid
from imod.tests.test_prepare.test_isg_rasterize.test_profile1d import (
    EVERYWHERE,
    make_grid,
    make_network,
)

# Rectangular channel: two walls from 0 to 3 above the section minimum.
BOX = ([-5.0, -5.0, 5.0, 5.0], [3.0, 0.0, 0.0, 3.0])


def constant_forcing(
    stage: Sequence[float],
    bottom: float = 8.0,
    resistance: float = 2.0,
    factor: float = 0.5,
) -> Forcing:
    nperiod = len(stage)
    return Forcing(
        chainage=np.array([0.0]),
        stage=np.asarray(stage, dtype=np.float64).reshape(nperiod, 1),
        bottom=np.full((nperiod, 1), bottom),
        resistance=np.full((nperiod, 1), resistance),
        factor=np.full((nperiod, 1), factor),
        seg_offsets=np.array([0, 1]),
    )


def box_network() -> Any:
    # Starts outside the grid (x < 0): that part is clipped, not clamped.
    return make_network([[(-5.0, 5.0), (35.0, 5.0)]], [(0, 0.0, *BOX)])


def test_wall_partial_wet() -> None:
    grid = make_grid()  # 2 x 4 cells of 10 m, y descending
    sums = wall_contributions(box_network(), constant_forcing([9.5]), grid)

    # Two walls wet over 1.5 m: cond = L * 2 * 1.5 / 2 per cell.
    expected = np.array([[15.0, 15.0, 15.0, 7.5, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(sums.cond, expected)
    np.testing.assert_allclose(sums.stage_w, 9.5 * expected)
    np.testing.assert_allclose(sums.factor_w, 0.5 * expected)
    np.testing.assert_array_equal(sums.bottom, np.inf)
    np.testing.assert_array_equal(sums.fallback_bottom, [8.0] * 4 + [np.inf] * 4)


def test_wall_fully_wet_capped() -> None:
    grid = make_grid()
    sums = wall_contributions(box_network(), constant_forcing([9.5, 20.0]), grid)

    # Period 1: wet height capped at the wall height 3.
    np.testing.assert_allclose(sums.cond[1, :4], [30.0, 30.0, 30.0, 15.0])
    np.testing.assert_allclose(sums.stage_w[1, :4], [600.0, 600.0, 600.0, 300.0])
    np.testing.assert_allclose(sums.cond[0, :4], [15.0, 15.0, 15.0, 7.5])


def test_wall_dry_zero() -> None:
    grid = make_grid()
    # Stage at the wall foot (equality) and below it.
    sums = wall_contributions(box_network(), constant_forcing([8.0, 7.0]), grid)

    np.testing.assert_array_equal(sums.cond, 0.0)
    np.testing.assert_array_equal(sums.stage_w, 0.0)
    np.testing.assert_array_equal(sums.factor_w, 0.0)
    np.testing.assert_array_equal(sums.fallback_bottom, np.inf)


@pytest.mark.parametrize("x_descending", [False, True])
@pytest.mark.parametrize("y_descending", [True, False])
def test_wall_split_at_cell_edge(x_descending: bool, y_descending: bool) -> None:
    grid = make_grid(x_descending=x_descending, y_descending=y_descending)
    # Oblique line crossing x = 10 (t = 0.25), y = 0 (t = 0.5) and x = 20
    # (t = 0.75). One wall of height 2 up to chainage L/2 (forward filled
    # from the segment start, although the section is at L/4), then height 1.
    length = float(np.hypot(20.0, 10.0))
    wall_2 = ([-5.0, 0.0, 0.0, 5.0], [0.0, 0.0, 2.0, 2.0])
    wall_1 = ([-5.0, 0.0, 0.0, 5.0], [1.0, 1.0, 0.0, 0.0])
    net = make_network(
        [[(5.0, 5.0), (25.0, -5.0)]],
        [(0, 0.5 * length, *wall_1), (0, 0.25 * length, *wall_2)],
    )
    forcing = constant_forcing([20.0], resistance=1.0)
    sums = wall_contributions(net, forcing, grid)

    quarter = 0.25 * length
    expected = np.zeros((2, 4))  # geographic (row from north, col from west)
    expected[0, 0] = 2.0 * quarter
    expected[0, 1] = 2.0 * quarter
    expected[1, 1] = 1.0 * quarter
    expected[1, 2] = 1.0 * quarter
    if x_descending:
        expected = expected[:, ::-1]
    if not y_descending:
        expected = expected[::-1, :]
    np.testing.assert_allclose(sums.cond[0], expected.ravel())

    # Pieces are assigned by midpoint to half-open boxes: chunks partition.
    west = wall_contributions(net, forcing, grid, (0.0, -10.0, 15.0, 10.0))
    east = wall_contributions(net, forcing, grid, (15.0, -10.0, 40.0, 10.0))
    assert west.cond.sum() > 0.0
    assert east.cond.sum() > 0.0
    for got, whole in zip(merge(west, east), sums):
        np.testing.assert_allclose(got, whole)


def test_wall_no_area_or_bottom(monkeypatch: pytest.MonkeyPatch) -> None:
    template = xr.DataArray(
        np.zeros((2, 4)),
        coords={"y": [5.0, -5.0], "x": [5.0, 15.0, 25.0, 35.0]},
        dims=("y", "x"),
    )
    grid = validate_target_grid(template)
    time = np.array(["2020-01-01"], dtype="datetime64[ns]")
    forcing = constant_forcing([9.0])
    messages: list[str] = []

    def capture(message: str, *args: Any, **kwargs: Any) -> None:
        messages.append(message)

    monkeypatch.setattr(aggregate.logger, "info", capture)

    # A profile of only a wall has no horizontal footprint.
    net = make_network([[(0.0, 2.5), (20.0, 2.5)]], [(0, 0.0, [0.0, 0.0], [0.0, 2.0])])
    samples = sample_1d_footprint(net, grid, 2.5, EVERYWHERE)
    assert samples.cell.size == 0
    walls = wall_contributions(net, forcing, grid)
    np.testing.assert_array_equal(walls.bottom, np.inf)
    np.testing.assert_allclose(walls.cond[0], [5.0, 5.0, 0, 0, 0, 0, 0, 0])
    sums = merge(aggregate_periods(samples, forcing, 8), walls)
    ds = finalize(sums, grid, template, time)
    # Wall-only cells take the wall foot (BTML + low) as bottom.
    np.testing.assert_allclose(
        ds["bottom_elevation"].values[0], [8.0, 8.0, np.nan, np.nan]
    )
    np.testing.assert_allclose(ds["stage"].values[0, 0], [9.0, 9.0, np.nan, np.nan])
    assert any("2 wet cell(s)" in m for m in messages)

    # With a wet footprint the footprint bottom stays authoritative, even
    # though the wall feet (BTML + 1) are higher than the floor.
    messages.clear()
    profile = ([-5.0, -5.0, 0.0, 5.0, 5.0], [3.0, 1.0, 0.0, 1.0, 3.0])
    net = make_network([[(0.0, 2.5), (20.0, 2.5)]], [(0, 0.0, *profile)])
    forcing = constant_forcing([10.0])
    walls = wall_contributions(net, forcing, grid)
    np.testing.assert_allclose(walls.cond[0, :2], [10.0, 10.0])
    np.testing.assert_array_equal(walls.fallback_bottom[:2], [9.0, 9.0])
    footprint = aggregate_periods(
        sample_1d_footprint(net, grid, 2.5, EVERYWHERE), forcing, 8
    )
    # Nearest samples at |n| = 1.25: level 8 + 0.25.
    np.testing.assert_allclose(footprint.bottom[:2], [8.25, 8.25])
    ds = finalize(merge(footprint, walls), grid, template, time)
    np.testing.assert_allclose(ds["bottom_elevation"].values[0, :2], [8.25, 8.25])
    assert not any("wall" in m for m in messages)


def test_wall_midpoint_vs_refined() -> None:
    """
    Midpoint rule against a 1000-subdivision reference.

    Stage, BTML, resistance and factor vary linearly along the chainage, and
    a structure at chainage 13 lies inside the piece ``[10, 20)``. The
    midpoint (15) sees only the downstream stage, while 30 % of the piece is
    upstream: with a stage jump of 0.6 m, the observed relative errors in that
    cell are 0.139 (conductance), 0.028 (weighted stage) and 0.025 (weighted
    factor). The other cells only see the curvature of
    ``h / resistance`` with resistance varying up to a factor 3 per 27 m:
    observed relative errors 0.017 (conductance), 5e-4 (stage) and 0.017
    (factor). Tolerances: 0.15 in the structure cell and 0.02 elsewhere.
    """
    grid = make_grid()
    net = make_network([[(0.0, 5.0), (40.0, 5.0)]], [(0, 0.0, *BOX)])
    forcing = Forcing(
        chainage=np.array([0.0, 13.0, 13.0, 40.0]),
        stage=np.array([[10.0, 9.8, 9.2, 9.0], [10.5, 10.3, 9.7, 9.6]]),
        bottom=np.array([[8.0, 7.9, 7.9, 7.6], [8.1, 8.0, 8.0, 7.7]]),
        resistance=np.array([[1.0, 1.5, 1.5, 3.0], [2.0, 2.5, 2.5, 1.0]]),
        factor=np.array([[0.2, 0.4, 0.4, 1.0], [0.5, 0.5, 0.5, 0.5]]),
        seg_offsets=np.array([0, 4]),
    )
    sums = wall_contributions(net, forcing, grid)

    nsub = 1000
    edges = np.linspace(0.0, 40.0, 4 * nsub + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    side = np.where(mid < 13.0, SIDE_UPSTREAM, SIDE_DOWNSTREAM)
    stage, bottom, resistance, factor = interpolate_forcing(
        forcing, np.zeros(mid.size, dtype=np.int64), mid, side
    )
    cond = 2.0 * np.diff(edges) * np.clip(stage - bottom, 0.0, 3.0) / resistance
    cell = (mid // 10.0).astype(np.int64)
    ref_cond = np.stack([np.bincount(cell, c, 4) for c in cond])
    ref_stage = np.stack([np.bincount(cell, c * s, 4) for c, s in zip(cond, stage)])
    ref_factor = np.stack([np.bincount(cell, c * f, 4) for c, f in zip(cond, factor)])

    for got, ref in (
        (sums.cond[:, :4], ref_cond),
        (sums.stage_w[:, :4] / sums.cond[:, :4], ref_stage / ref_cond),
        (sums.factor_w[:, :4] / sums.cond[:, :4], ref_factor / ref_cond),
    ):
        error = np.abs(got / ref - 1.0)
        assert np.all(error[:, 1] < 0.15)
        assert np.all(error[:, [0, 2, 3]] < 0.02)
    assert np.abs(sums.cond[:, 1] / ref_cond[:, 1] - 1.0).max() > 0.01
    np.testing.assert_array_equal(sums.cond[:, 4:], 0.0)
