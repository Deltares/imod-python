"""Tests for :mod:`imod.common.utilities.isg.profile1d`."""

from collections.abc import Sequence

import numpy as np
import pytest

from imod.common.utilities.isg import profile1d
from imod.common.utilities.isg.network import (
    CalcPointSeries,
    PackedNetwork,
    SectionData,
    SegmentGeometry,
    StructureSeries,
)
from imod.common.utilities.isg.profile1d import Samples, sample_1d_footprint
from imod.common.utilities.isg.validation import GridSpec

Line = Sequence[tuple[float, float]]
# (segment, chainage, distances, levels)
Section = tuple[int, float, Sequence[float], Sequence[float]]

EVERYWHERE = (-1.0e9, -1.0e9, 1.0e9, 1.0e9)


def _empty_f() -> np.ndarray:
    return np.zeros(0, dtype=np.float64)


def _empty_i() -> np.ndarray:
    return np.zeros(0, dtype=np.int64)


def make_network(lines: Sequence[Line], sections: Sequence[Section]) -> PackedNetwork:
    xy = np.concatenate([np.asarray(line, dtype=np.float64) for line in lines])
    counts = [len(line) for line in lines]
    seg_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    chainage = []
    lengths = []
    for line in lines:
        v = np.asarray(line, dtype=np.float64)
        c = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(v, axis=0).T))))
        chainage.append(c)
        lengths.append(c[-1])
    geometry = SegmentGeometry(
        xy=xy,
        seg_offsets=seg_offsets,
        seg_length=np.asarray(lengths),
        vertex_chainage=np.concatenate(chainage),
    )
    npoint = [len(s[2]) for s in sections]
    nsection = len(sections)
    sec = SectionData(
        profile_kind="1d",
        segment=np.asarray([s[0] for s in sections], dtype=np.int64),
        chainage=np.asarray([s[1] for s in sections], dtype=np.float64),
        offsets=np.concatenate(([0], np.cumsum(npoint))).astype(np.int64),
        distance=np.concatenate([np.asarray(s[2], dtype=np.float64) for s in sections]),
        level=np.concatenate([np.asarray(s[3], dtype=np.float64) for s in sections]),
        pixel_x=_empty_f(),
        pixel_y=_empty_f(),
        pixel_z=_empty_f(),
        pixel_zp=_empty_f(),
        cell_dx=np.zeros(nsection),
        cell_dy=np.zeros(nsection),
        href=np.zeros(nsection),
    )
    calc = CalcPointSeries(
        segment=_empty_i(),
        chainage=_empty_f(),
        offsets=np.zeros(1, dtype=np.int64),
        time=np.zeros(0, dtype="datetime64[ns]"),
        stage=_empty_f(),
        bottom=_empty_f(),
        resistance=_empty_f(),
        factor=_empty_f(),
    )
    structures = StructureSeries(
        segment=_empty_i(),
        chainage=_empty_f(),
        offsets=np.zeros(1, dtype=np.int64),
        time=np.zeros(0, dtype="datetime64[ns]"),
        stage_up=_empty_f(),
        stage_down=_empty_f(),
    )
    return PackedNetwork(geometry, sec, calc, structures)


def make_grid(
    xmin: float = 0.0,
    xmax: float = 40.0,
    ymin: float = -10.0,
    ymax: float = 10.0,
    cellsize: float = 10.0,
    y_descending: bool = True,
    x_descending: bool = False,
) -> GridSpec:
    return GridSpec(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        cellsize=cellsize,
        nrow=int(round((ymax - ymin) / cellsize)),
        ncol=int(round((xmax - xmin) / cellsize)),
        y_descending=y_descending,
        x_descending=x_descending,
    )


def flat(halfwidth: float) -> tuple[list[float], list[float]]:
    return [-halfwidth, halfwidth], [5.0, 5.0]


def cell_area(samples: Samples, grid: GridSpec) -> np.ndarray:
    return np.bincount(
        samples.cell, samples.area, minlength=grid.nrow * grid.ncol
    ).reshape(grid.nrow, grid.ncol)


def test_forward_fill_sections() -> None:
    # Sections in raw (unsorted) order: chainage 20 first, then chainage 10.
    # Section 1 (chainage 10, halfwidth 2) also extends back to the start.
    net = make_network(
        [[(0.0, 0.0), (40.0, 0.0)]],
        [(0, 20.0, *flat(1.0)), (0, 10.0, *flat(2.0))],
    )
    samples = sample_1d_footprint(net, make_grid(), 1.0, EVERYWHERE)

    before = samples.chainage < 20.0
    assert np.all(samples.section[before] == 1)
    assert np.all(samples.section[~before] == 0)
    # 20 columns x 4 rows (|n| = 0.5, 1.5) before; 20 x 2 rows after.
    assert before.sum() == 80
    assert (~before).sum() == 40
    np.testing.assert_allclose(samples.level_rel, 0.0)
    np.testing.assert_allclose(samples.area, 1.0)
    assert np.all(samples.seg == 0)


def test_sloping_wall_area_factor() -> None:
    # Flat bottom for |n| < 2, 45 degree slopes from |n| = 2 to 4.
    net = make_network(
        [[(0.0, 0.0), (40.0, 0.0)]],
        [(0, 0.0, [-4.0, -2.0, 2.0, 4.0], [3.0, 1.0, 1.0, 3.0])],
    )
    samples = sample_1d_footprint(net, make_grid(), 1.0, EVERYWHERE)

    offset = np.abs(samples.level_rel)
    on_slope = samples.level_rel > 0.0
    assert samples.cell.size == 40 * 8
    np.testing.assert_allclose(samples.area[~on_slope], 1.0)
    np.testing.assert_allclose(samples.area[on_slope], np.sqrt(2.0))
    np.testing.assert_allclose(np.unique(offset[on_slope]), [0.5, 1.5])


def test_flat_ends() -> None:
    net = make_network([[(10.0, 0.0), (30.0, 0.0)]], [(0, 0.0, *flat(2.5))])
    samples = sample_1d_footprint(net, make_grid(), 1.0, EVERYWHERE)

    # No round caps: only samples between x = 10 and 30, 20 x 6 of them.
    assert samples.cell.size == 120
    np.testing.assert_allclose(samples.chainage.min(), 0.5)
    np.testing.assert_allclose(samples.chainage.max(), 19.5)


def test_sharp_bend_outer_side() -> None:
    # East, then sharply back to the north-west: a left turn > 90 degrees.
    # The outer side of the bend is the right side (positive n), where the
    # profile is high; the left side is low.
    net = make_network(
        [[(0.0, 0.0), (20.0, 0.0), (0.0, 10.0)]],
        [(0, 0.0, [-5.0, 5.0], [0.0, 4.0])],
    )
    grid = make_grid(xmin=0.0, xmax=30.0, ymin=-10.0, ymax=20.0)
    samples = sample_1d_footprint(net, grid, 1.0, EVERYWHERE)

    # Samples east of the bend vertex project onto it from both edges.
    i = samples.cell % grid.ncol
    beyond = (samples.chainage == 20.0) & (i == 2)
    assert beyond.sum() > 0
    # Reconstruct positions from the outer-side rule: rel = 0.4 * (5 + d)
    # with d the distance to the vertex; all must lie on the outer side.
    assert np.all(samples.level_rel[beyond] > 2.0)


def test_overlapping_segments_both_count() -> None:
    line = [(0.0, 0.0), (40.0, 0.0)]
    single = sample_1d_footprint(
        make_network([line], [(0, 0.0, *flat(2.0))]), make_grid(), 1.0, EVERYWHERE
    )
    double = sample_1d_footprint(
        make_network([line, line], [(0, 0.0, *flat(2.0)), (1, 0.0, *flat(2.0))]),
        make_grid(),
        1.0,
        EVERYWHERE,
    )
    assert double.cell.size == 2 * single.cell.size
    np.testing.assert_array_equal(np.bincount(double.seg), [160, 160])
    grid = make_grid()
    np.testing.assert_allclose(cell_area(double, grid), 2.0 * cell_area(single, grid))


@pytest.mark.parametrize("y_descending", [True, False])
@pytest.mark.parametrize("x_descending", [True, False])
def test_grid_edge_split(y_descending: bool, x_descending: bool) -> None:
    # Centerline on the row edge y = 0, ending at x = 15 inside column 1.
    net = make_network([[(0.0, 0.0), (15.0, 0.0)]], [(0, 0.0, *flat(2.0))])
    grid = make_grid(y_descending=y_descending, x_descending=x_descending)
    samples = sample_1d_footprint(net, grid, 1.0, EVERYWHERE)

    # Geographic layout: row 0 is north, column 0 is west.
    expected = np.array([[20.0, 10.0, 0.0, 0.0], [20.0, 10.0, 0.0, 0.0]])
    if not y_descending:
        expected = expected[::-1, :]
    if x_descending:
        expected = expected[:, ::-1]
    np.testing.assert_allclose(cell_area(samples, grid), expected)


def test_clip_outside_geometry() -> None:
    # Geometry extends 20 beyond the grid on both sides: no clamping into
    # the edge cells.
    net = make_network([[(-20.0, 0.0), (60.0, 0.0)]], [(0, 0.0, *flat(2.0))])
    grid = make_grid()
    samples = sample_1d_footprint(net, grid, 1.0, EVERYWHERE)
    np.testing.assert_allclose(cell_area(samples, grid), 20.0)

    # Half-open bboxes partition the samples exactly.
    west = sample_1d_footprint(net, grid, 1.0, (-100.0, -100.0, 20.0, 0.0))
    east = sample_1d_footprint(net, grid, 1.0, (20.0, -100.0, 100.0, 0.0))
    north = sample_1d_footprint(net, grid, 1.0, (-100.0, 0.0, 100.0, 100.0))
    assert west.cell.size + east.cell.size + north.cell.size == samples.cell.size
    np.testing.assert_allclose(
        cell_area(west, grid) + cell_area(east, grid) + cell_area(north, grid),
        cell_area(samples, grid),
    )


def test_buffer_overflow_not_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    line = [(0.0, 0.0), (40.0, 0.0)]
    net = make_network([line, line, line], [(k, 0.0, *flat(2.0)) for k in range(3)])
    monkeypatch.setattr(profile1d, "_INITIAL_MAX_HITS", 1)
    samples = sample_1d_footprint(net, make_grid(), 1.0, EVERYWHERE)
    np.testing.assert_array_equal(np.bincount(samples.seg), [160, 160, 160])


def test_resolution_not_dividing_cellsize() -> None:
    # Spacing becomes cellsize / ceil(cellsize / resolution) = 10 / 3.
    net = make_network([[(0.0, 0.0), (40.0, 0.0)]], [(0, 0.0, *flat(10.0))])
    samples = sample_1d_footprint(net, make_grid(), 4.0, EVERYWHERE)
    np.testing.assert_allclose(samples.area, (10.0 / 3.0) ** 2)
    np.testing.assert_allclose(cell_area(samples, make_grid()), 100.0)
