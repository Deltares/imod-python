"""Tests for :mod:`imod.common.utilities.isg.aggregate`."""

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pytest
import xarray as xr

from imod.common.utilities.isg import aggregate
from imod.common.utilities.isg.aggregate import (
    Contributions,
    PartialSums,
    RowForcing,
    aggregate_contributions,
    aggregate_periods,
    finalize,
    merge,
)
from imod.common.utilities.isg.forcing import (
    SIDE_DOWNSTREAM,
    Forcing,
    build_forcing,
    interpolate_forcing,
)
from imod.common.utilities.isg.network import pack_network
from imod.common.utilities.isg.profile1d import Samples, sample_1d_footprint
from imod.common.utilities.isg.validation import validate_target_grid
from imod.tests.fixtures.isg_fixtures import make_single_segment_isg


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


def make_samples(
    cell: Sequence[int],
    level_rel: Sequence[float],
    area: Sequence[float],
    seg: Sequence[int] | None = None,
    chainage: Sequence[float] | None = None,
) -> Samples:
    n = len(cell)
    return Samples(
        cell=np.asarray(cell, dtype=np.int64),
        section=np.zeros(n, dtype=np.int64),
        level_rel=np.asarray(level_rel, dtype=np.float64),
        area=np.asarray(area, dtype=np.float64),
        seg=np.zeros(n, dtype=np.int64) if seg is None else np.asarray(seg),
        chainage=np.zeros(n) if chainage is None else np.asarray(chainage),
    )


def test_equality_is_dry() -> None:
    samples = make_samples(cell=[0, 0], level_rel=[0.0, 1.0], area=[2.0, 3.0])
    # Levels 8 and 9; stage equal to a level is dry.
    sums = aggregate_periods(samples, constant_forcing([9.0, 8.0, 9.5]), n_cell=2)

    np.testing.assert_allclose(sums.cond, [[1.0, 0.0], [0.0, 0.0], [2.5, 0.0]])
    np.testing.assert_allclose(sums.stage_w, [[9.0, 0.0], [0.0, 0.0], [23.75, 0.0]])
    np.testing.assert_allclose(sums.factor_w, [[0.5, 0.0], [0.0, 0.0], [1.25, 0.0]])
    np.testing.assert_array_equal(sums.bottom, [8.0, np.inf])


def test_bottom_min_across_chunks() -> None:
    forcing = constant_forcing([8.5, 10.0])
    # Level 8.6 is only wet in period 1; level 11 (cell 1) is never wet.
    chunk_a = make_samples(cell=[0, 1], level_rel=[0.6, 3.0], area=[1.0, 1.0])
    chunk_b = make_samples(cell=[0, 0], level_rel=[1.5, 0.4], area=[1.0, 1.0])
    a = aggregate_periods(chunk_a, forcing, n_cell=2)
    b = aggregate_periods(chunk_b, forcing, n_cell=2)

    np.testing.assert_array_equal(a.bottom, [8.6, np.inf])
    np.testing.assert_array_equal(b.bottom, [8.4, np.inf])
    merged = merge(a, b)
    np.testing.assert_array_equal(merged.bottom, [8.4, np.inf])

    whole = aggregate_periods(
        Samples(*(np.concatenate(f) for f in zip(chunk_a, chunk_b))), forcing, 2
    )
    for got, expected in zip(merged, whole):
        np.testing.assert_allclose(got, expected)
    np.testing.assert_allclose(merged.cond, [[0.5, 0.0], [1.5, 0.0]])


def test_matches_reference_with_varying_forcing() -> None:
    # Forcing varies linearly along chainage; samples share some chainages.
    rng = np.random.default_rng(0)
    nperiod, nsample, ncell = 3, 400, 5
    forcing = Forcing(
        chainage=np.array([0.0, 100.0, 0.0, 50.0]),
        stage=rng.uniform(9.0, 11.0, (nperiod, 4)),
        bottom=rng.uniform(7.0, 8.0, (nperiod, 4)),
        resistance=rng.uniform(1.0, 3.0, (nperiod, 4)),
        factor=rng.uniform(0.0, 1.0, (nperiod, 4)),
        seg_offsets=np.array([0, 2, 4]),
    )
    seg = rng.integers(0, 2, nsample)
    chainage = rng.choice(np.linspace(0.0, 50.0, 11), nsample)
    samples = make_samples(
        cell=rng.integers(0, ncell, nsample),
        level_rel=rng.uniform(0.0, 4.0, nsample),
        area=rng.uniform(0.5, 1.5, nsample),
        seg=seg,
        chainage=chainage,
    )
    sums = aggregate_periods(samples, forcing, ncell)

    stage, bottom, resistance, factor = interpolate_forcing(
        forcing, seg, chainage, np.full(nsample, SIDE_DOWNSTREAM)
    )
    wet = samples.level_rel < stage - bottom
    cond = np.where(wet, samples.area / resistance, 0.0)
    expected_cond = np.zeros((nperiod, ncell))
    expected_stage = np.zeros((nperiod, ncell))
    expected_factor = np.zeros((nperiod, ncell))
    for p in range(nperiod):
        expected_cond[p] = np.bincount(samples.cell, cond[p], ncell)
        expected_stage[p] = np.bincount(samples.cell, cond[p] * stage[p], ncell)
        expected_factor[p] = np.bincount(samples.cell, cond[p] * factor[p], ncell)
    level = np.where(wet, bottom + samples.level_rel, np.inf).min(axis=0)
    expected_bottom = np.full(ncell, np.inf)
    np.minimum.at(expected_bottom, samples.cell, level)

    np.testing.assert_allclose(sums.cond, expected_cond)
    np.testing.assert_allclose(sums.stage_w, expected_stage)
    np.testing.assert_allclose(sums.factor_w, expected_factor)
    np.testing.assert_allclose(sums.bottom, expected_bottom)


def test_grouped_prefix_sums_match_per_sample() -> None:
    # Constant forcing per segment: the sorted-group core must give the
    # same result as the per-sample evaluation, including level ties.
    rng = np.random.default_rng(1)
    nperiod, nsample, ncell = 4, 300, 3
    forcing = Forcing(
        chainage=np.array([0.0, 0.0]),
        stage=rng.uniform(9.0, 11.0, (nperiod, 2)),
        bottom=rng.uniform(7.0, 8.0, (nperiod, 2)),
        resistance=rng.uniform(1.0, 3.0, (nperiod, 2)),
        factor=rng.uniform(0.0, 1.0, (nperiod, 2)),
        seg_offsets=np.array([0, 1, 2]),
    )
    seg = rng.integers(0, 2, nsample)
    samples = make_samples(
        cell=rng.integers(0, ncell, nsample),
        level_rel=rng.choice(np.linspace(0.0, 4.0, 17), nsample),
        area=rng.uniform(0.5, 1.5, nsample),
        seg=seg,
    )
    contributions = Contributions(
        cell=samples.cell,
        row=seg,
        level=samples.level_rel,
        coef=samples.area,
        gate=np.full(nsample, -np.inf),
    )
    rows = RowForcing(forcing.bottom, forcing.stage, forcing.resistance, forcing.factor)
    grouped = aggregate_contributions(contributions, rows, ncell)
    per_sample = aggregate_periods(samples, forcing, ncell)
    for got, expected in zip(grouped, per_sample):
        np.testing.assert_allclose(got, expected)


def test_gate_requires_stage_above() -> None:
    # Task 6 hook: a group is only active while stage > gate.
    contributions = Contributions(
        cell=np.array([0, 1]),
        row=np.array([0, 0]),
        level=np.array([5.0, 5.0]),
        coef=np.array([1.0, 1.0]),
        gate=np.array([-np.inf, 9.0]),
    )
    rows = RowForcing(
        base=np.zeros((2, 1)),
        stage=np.array([[9.0], [9.5]]),
        resistance=np.ones((2, 1)),
        factor=np.ones((2, 1)),
    )
    sums = aggregate_contributions(contributions, rows, n_cell=2)
    np.testing.assert_allclose(sums.cond, [[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_array_equal(sums.bottom, [5.0, 5.0])


def test_end_to_end_straight_channel() -> None:
    # Default fixture: V profile rel = 0.2 |n| for |n| <= 10, BTML 8,
    # stage 10 in January, resistance 1, factor 0.5.
    template = xr.DataArray(
        np.zeros((2, 10)),
        coords={"y": [5.0, -5.0], "x": np.arange(5.0, 100.0, 10.0)},
        dims=("y", "x"),
    )
    grid = validate_target_grid(template)
    net = pack_network(make_single_segment_isg())
    edges = np.array([datetime(2020, 1, 1), datetime(2020, 2, 1)], "datetime64[ns]")
    samples = sample_1d_footprint(net, grid, 1.0, (0.0, -10.0, 100.0, 10.0))
    sums = aggregate_periods(samples, build_forcing(net, edges), 20)
    ds = finalize(sums, grid, template, edges[:-1])

    np.testing.assert_allclose(ds["conductance"], 100.0 * np.sqrt(1.04))
    np.testing.assert_allclose(ds["stage"], 10.0)
    np.testing.assert_allclose(ds["infiltration_factor"], 0.5)
    np.testing.assert_allclose(ds["bottom_elevation"], 8.1)


def make_template() -> xr.DataArray:
    return xr.DataArray(
        np.zeros((2, 3)),
        coords={"y": [15.0, 5.0], "x": [5.0, 15.0, 25.0], "dx": 10.0, "dy": -10.0},
        dims=("y", "x"),
    )


def test_finalize(monkeypatch: pytest.MonkeyPatch) -> None:
    template = make_template()
    grid = validate_target_grid(template)
    time = np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[ns]")
    inf = np.inf
    sums = PartialSums(
        cond=np.array([[2.0, 1.0, 0, 0, 0, 0], [0.0, 1.0, 0, 0, 0, 0]]),
        stage_w=np.array([[20.0, 5.0, 0, 0, 0, 0], [0.0, 7.0, 0, 0, 0, 0]]),
        factor_w=np.array([[1.0, 0.5, 0, 0, 0, 0], [0.0, 1.0, 0, 0, 0, 0]]),
        bottom=np.array([9.0, 6.0, inf, inf, inf, inf]),
    )
    messages: list[str] = []

    def capture(message: str, *args: Any, **kwargs: Any) -> None:
        messages.append(message)

    monkeypatch.setattr(aggregate.logger, "info", capture)
    ds = finalize(sums, grid, template, time)

    assert ds["conductance"].dims == ("time", "y", "x")
    assert ds["bottom_elevation"].dims == ("y", "x")
    np.testing.assert_array_equal(ds["time"].values, time)
    np.testing.assert_array_equal(ds["x"].values, template["x"].values)
    assert float(ds["dx"]) == 10.0
    nan = np.nan
    # Cell 1 is (y=15, x=15); its stage 5 is clipped up to bottom 6.
    np.testing.assert_allclose(
        ds["conductance"].values,
        [[[2.0, 1.0, nan], [nan] * 3], [[nan, 1.0, nan], [nan] * 3]],
    )
    np.testing.assert_allclose(
        ds["stage"].values,
        [[[10.0, 6.0, nan], [nan] * 3], [[nan, 7.0, nan], [nan] * 3]],
    )
    np.testing.assert_allclose(
        ds["infiltration_factor"].values,
        [[[0.5, 0.5, nan], [nan] * 3], [[nan, 1.0, nan], [nan] * 3]],
    )
    np.testing.assert_allclose(
        ds["bottom_elevation"].values, [[9.0, 6.0, nan], [nan] * 3]
    )
    assert any("1 wet cell-period" in m for m in messages)


def test_finalize_wet_without_bottom_raises() -> None:
    template = make_template()
    grid = validate_target_grid(template)
    sums = PartialSums(
        cond=np.array([[1.0, 0, 0, 0, 0, 0]]),
        stage_w=np.array([[1.0, 0, 0, 0, 0, 0]]),
        factor_w=np.zeros((1, 6)),
        bottom=np.full(6, np.inf),
    )
    time = np.array(["2020-01-01"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="bottom"):
        finalize(sums, grid, template, time)
