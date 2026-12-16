"""Tests for :mod:`imod.common.utilities.isg.profile2d`."""

from collections.abc import Sequence

import numpy as np
import pytest

from imod.common.utilities.isg.aggregate import (
    PartialSums,
    aggregate_contributions,
    merge,
)
from imod.common.utilities.isg.forcing import Forcing, build_forcing
from imod.common.utilities.isg.network import (
    PackedNetwork,
    Sections2D,
    pack_network,
)
from imod.common.utilities.isg.profile2d import (
    PixelPieces,
    centerline_forcing_2d,
    pixel_contributions,
    pixel_pieces,
    prepare_pixels,
)
from imod.common.utilities.isg.validation import GridSpec
from imod.tests.fixtures.isg_fixtures import make_single_segment_2d_isg
from imod.tests.test_prepare.test_isg_rasterize.test_profile1d import (
    EVERYWHERE,
    make_grid,
    make_network,
)

Line = Sequence[tuple[float, float]]
# (segment, chainage, cellsize dx, cellsize dy, href, pixels); pixel is
# (x, y, z, zp).
Section2D = tuple[int, float, float, float, float, Sequence[tuple[float, ...]]]


def make_2d_network(
    lines: Sequence[Line], sections: Sequence[Section2D]
) -> PackedNetwork:
    base = make_network(lines, [(0, 0.0, [0.0], [0.0])])
    pixels = [np.asarray(s[5], dtype=np.float64).reshape(-1, 4) for s in sections]
    counts = [p.shape[0] for p in pixels]
    allpx = np.concatenate(pixels)
    sec = Sections2D(
        segment=np.asarray([s[0] for s in sections], dtype=np.int64),
        chainage=np.asarray([s[1] for s in sections], dtype=np.float64),
        offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        pixel_x=allpx[:, 0].copy(),
        pixel_y=allpx[:, 1].copy(),
        pixel_z=allpx[:, 2].copy(),
        pixel_zp=allpx[:, 3].copy(),
        cell_dx=np.asarray([s[2] for s in sections], dtype=np.float64),
        cell_dy=np.asarray([s[3] for s in sections], dtype=np.float64),
        href=np.asarray([s[4] for s in sections], dtype=np.float64),
    )
    return base._replace(sections=sec)


def linear_forcing(
    stage: Sequence[Sequence[float]],
    chainage: Sequence[float] = (0.0,),
    resistance: Sequence[Sequence[float]] | float = 5.0,
    factor: float = 0.5,
    nseg: int = 1,
) -> Forcing:
    """Stations at ``chainage`` (repeated for every segment); ``stage`` is
    ``(n_period, n_station)``."""
    stage_arr = np.tile(np.asarray(stage, dtype=np.float64), nseg)
    shape = stage_arr.shape
    if isinstance(resistance, float):
        res = np.full(shape, resistance)
    else:
        res = np.tile(np.asarray(resistance, dtype=np.float64), nseg)
    nstation = len(chainage)
    return Forcing(
        chainage=np.tile(np.asarray(chainage, dtype=np.float64), nseg),
        stage=stage_arr,
        bottom=np.zeros(shape),
        resistance=res,
        factor=np.full(shape, factor),
        seg_offsets=np.arange(nseg + 1, dtype=np.int64) * nstation,
    )


def aggregate_2d(net: PackedNetwork, forcing: Forcing, grid: GridSpec) -> PartialSums:
    rows = centerline_forcing_2d(net, forcing, grid)
    pieces = pixel_pieces(net, grid, EVERYWHERE)
    return aggregate_contributions(
        pixel_contributions(pieces), rows, grid.nrow * grid.ncol
    )


def square_grid() -> GridSpec:
    # 2 x 2 cells of 10 m: cell 0 = (x 0..10, y 10..20), cell 1 = (10..20,
    # 10..20), cell 2 = (0..10, 0..10), cell 3 = (10..20, 0..10).
    return make_grid(xmin=0.0, xmax=20.0, ymin=0.0, ymax=20.0)


# Centerline along the middle of the top row.
TOP_ROW = [(0.0, 15.0), (20.0, 15.0)]


def test_exact_pixel_overlap() -> None:
    grid = square_grid()
    net = make_2d_network(
        [TOP_ROW],
        [
            # One 10 x 10 pixel centred on the grid's central vertex.
            (0, 0.0, 10.0, 10.0, 0.0, [(10.0, 10.0, 1.0, 0.0)]),
            # 4 x 6 pixel crossing the grid edge x = 20 (x 17..21, y 0..6),
            # and a pixel fully outside the grid.
            (
                0,
                5.0,
                4.0,
                6.0,
                0.0,
                [(19.0, 3.0, 2.0, 0.0), (30.0, 3.0, 2.0, 0.0)],
            ),
        ],
    )
    pieces = pixel_pieces(net, grid, EVERYWHERE)
    assert isinstance(pieces, PixelPieces)
    order = np.lexsort((pieces.section, pieces.cell))
    np.testing.assert_array_equal(pieces.cell[order], [0, 1, 2, 3, 3])
    np.testing.assert_array_equal(pieces.section[order], [0, 0, 0, 0, 1])
    # Clipped to the grid, not clamped: 3 x 6 = 18 of the 4 x 6 pixel.
    np.testing.assert_allclose(pieces.area[order], [25.0, 25.0, 25.0, 25.0, 18.0])
    np.testing.assert_allclose(pieces.level[order], [1.0, 1.0, 1.0, 1.0, 2.0])

    # Half-open boxes split at a non-aligned x partition the pieces.
    left = pixel_pieces(net, grid, (-1e9, -1e9, 9.0, 1e9))
    right = pixel_pieces(net, grid, (9.0, -1e9, 1e9, 1e9))
    assert left.cell.size + right.cell.size == pieces.cell.size
    np.testing.assert_allclose(
        np.sort(np.concatenate((left.area, right.area))), np.sort(pieces.area)
    )
    np.testing.assert_array_equal(np.sort(left.cell), [0, 2])

    # Ascending y and descending x reorder the flat cell index.
    flipped = make_grid(
        xmin=0.0, xmax=20.0, ymin=0.0, ymax=20.0, y_descending=False, x_descending=True
    )
    pieces_f = pixel_pieces(net, flipped, EVERYWHERE)
    small = pieces_f.section == 1
    np.testing.assert_array_equal(pieces_f.cell[small], [0])


def single_cell_network(
    pixels: Sequence[tuple[float, float, float, float]], href: float = 4.0
) -> PackedNetwork:
    # 5 x 5 pixels; all of them inside cell 0 (x 0..10, y 10..20).
    return make_2d_network([TOP_ROW], [(0, 5.0, 5.0, 5.0, href, pixels)])


def test_pixel_pieces_rejects_1d_network_with_cached_pixels() -> None:
    grid = square_grid()
    network_1d = make_network([TOP_ROW], [(0, 0.0, [0.0], [0.0])])
    pixels = prepare_pixels(single_cell_network([(5.0, 15.0, 1.0, 0.0)]), grid)

    with pytest.raises(ValueError, match="network has no 2-D cross-sections"):
        pixel_pieces(network_1d, grid, EVERYWHERE, pixels=pixels)


def test_zp_positive() -> None:
    grid = square_grid()
    net = single_cell_network([(2.5, 17.5, 1.0, 2.0), (7.5, 17.5, 2.0, 1.0)])
    sums = aggregate_2d(net, linear_forcing([[1.5], [3.0], [1.0]]), grid)

    # area 25, resistance 5: 25 / (5 * 2) = 2.5 and 25 / (5 * 1) = 5.
    # Period 2: stage equals the lowest pixel level -> dry.
    np.testing.assert_allclose(sums.cond[:, 0], [2.5, 7.5, 0.0])
    np.testing.assert_allclose(sums.stage_w[:, 0], [2.5 * 1.5, 7.5 * 3.0, 0.0])
    np.testing.assert_allclose(sums.factor_w[:, 0], [1.25, 3.75, 0.0])
    np.testing.assert_array_equal(sums.cond[:, 1:], 0.0)
    assert sums.bottom[0] == 1.0
    np.testing.assert_array_equal(sums.bottom[1:], np.inf)


def test_zp_negative_requires_href() -> None:
    grid = square_grid()
    net = single_cell_network(
        [(2.5, 17.5, 1.0, -1.0), (7.5, 17.5, 1.0, -3.0), (2.5, 12.5, 2.0, 1.0)],
        href=4.0,
    )
    sums = aggregate_2d(net, linear_forcing([[3.0], [5.0]]), grid)

    # Period 0: stage 3 <= HREF 4: only the Zp = 1 pixel, 25 / 5 = 5.
    # Period 1: flood pixels too: 25 / 5 + 25 / 15 + 5.
    np.testing.assert_allclose(sums.cond[:, 0], [5.0, 5.0 + 5.0 / 3.0 + 5.0])
    # Bottom is the lowest level wet in any period.
    assert sums.bottom[0] == 1.0

    # Low stage only: the flood pixels never wet, bottom from the Zp > 0 one.
    sums_low = aggregate_2d(net, linear_forcing([[3.0]]), grid)
    assert sums_low.bottom[0] == 2.0


def test_href_equality_dry() -> None:
    grid = square_grid()
    net = single_cell_network([(2.5, 17.5, 1.0, -1.0), (7.5, 17.5, 1.0, 1.0)], href=4.0)
    sums = aggregate_2d(net, linear_forcing([[4.0], [4.0 + 1e-9]]), grid)

    np.testing.assert_allclose(sums.cond[:, 0], [5.0, 10.0])


def test_zp_zero_uses_one() -> None:
    grid = square_grid()
    # Plain 2-D section (no reference height): Zp packed as 0, any HREF
    # value is ignored.
    net = single_cell_network([(2.5, 17.5, 1.0, 0.0)], href=100.0)
    sums = aggregate_2d(net, linear_forcing([[3.0]]), grid)

    np.testing.assert_allclose(sums.cond[:, 0], [5.0])
    contributions = pixel_contributions(pixel_pieces(net, grid, EVERYWHERE))
    np.testing.assert_allclose(contributions.coef, [25.0])
    np.testing.assert_array_equal(contributions.gate, [-np.inf])


def test_section_forcing_conductance_weighted() -> None:
    grid = square_grid()
    # Centerline of 25 m starting outside the grid at x = -5 (x = s - 5):
    # spacing 5, samples at s = 2.5, 7.5, ..., 22.5.
    net = make_2d_network(
        [[(-5.0, 15.0), (20.0, 15.0)]],
        [(0, 15.0, 10.0, 10.0, 0.0, [(5.0, 15.0, 0.0, 0.0)])],
    )
    forcing = linear_forcing(
        [[10.0, 20.0]], chainage=(0.0, 25.0), resistance=[[1.0, 2.0]]
    )
    rows = centerline_forcing_2d(net, forcing, grid)

    # The section at s = 15 (x = 10) lies in cell 1: samples s = 17.5 and
    # 22.5 with stage 17, 19 and resistance 1.7, 1.9.
    c = np.array([5.0 / 1.7, 5.0 / 1.9])
    np.testing.assert_allclose(rows.stage[0, 0], (c * [17.0, 19.0]).sum() / c.sum())
    np.testing.assert_allclose(rows.resistance[0, 0], 10.0 / c.sum())
    np.testing.assert_allclose(rows.factor[0, 0], 0.5)
    np.testing.assert_array_equal(rows.base, 0.0)


def test_nearest_centerline_fallback() -> None:
    grid = square_grid()
    # The section at s = 2 lies at x = -3, outside the grid. Its nearest
    # populated centerline cell is cell 0 (samples s = 7.5, 12.5; stage 13,
    # 15), not cell 1 (s = 17.5, 22.5) where its pixel lies.
    net = make_2d_network(
        [[(-5.0, 15.0), (20.0, 15.0)]],
        [(0, 2.0, 10.0, 10.0, 0.0, [(15.0, 15.0, 0.0, 0.0)])],
    )
    forcing = linear_forcing([[10.0, 20.0]], chainage=(0.0, 25.0))
    rows = centerline_forcing_2d(net, forcing, grid)
    np.testing.assert_allclose(rows.stage[0, 0], 14.0)

    sums = aggregate_2d(net, forcing, grid)
    np.testing.assert_allclose(sums.cond[0, 1], 100.0 / 5.0)
    np.testing.assert_allclose(sums.stage_w[0, 1] / sums.cond[0, 1], 14.0)


def test_no_centerline_raises() -> None:
    grid = square_grid()
    # No segment centerline has a sample on the grid; the pixel lies inside.
    net = make_2d_network(
        [[(100.0, 15.0), (120.0, 15.0)]],
        [(0, 5.0, 10.0, 10.0, 0.0, [(5.0, 15.0, 0.0, 0.0)])],
    )
    forcing = linear_forcing([[3.0]])
    with pytest.raises(ValueError, match="section 0 .*no segment centerline"):
        centerline_forcing_2d(net, forcing, grid)

    # A section without any pixel on the grid needs no forcing.
    outside = make_2d_network(
        [TOP_ROW, [(100.0, 15.0), (120.0, 15.0)]],
        [
            (0, 5.0, 10.0, 10.0, 0.0, [(5.0, 15.0, 0.0, 0.0)]),
            (1, 5.0, 10.0, 10.0, 0.0, [(105.0, 15.0, 0.0, 0.0)]),
        ],
    )
    rows = centerline_forcing_2d(outside, linear_forcing([[3.0]], nseg=2), grid)
    assert np.isnan(rows.stage[0, 1])
    np.testing.assert_allclose(rows.stage[0, 0], 3.0)


def test_other_segment_centerline_used() -> None:
    grid = square_grid()
    # Segment 1's centerline lies entirely outside the grid, its section's
    # pixel inside: the nearest cell populated by segment 0 (cell 1, nearest
    # to x = 105) gives the forcing, as in the spike.
    net = make_2d_network(
        [TOP_ROW, [(100.0, 15.0), (120.0, 15.0)]],
        [
            (0, 5.0, 10.0, 10.0, 0.0, [(5.0, 15.0, 0.0, 0.0)]),
            (1, 5.0, 10.0, 10.0, 0.0, [(5.0, 5.0, 0.0, 0.0)]),
        ],
    )
    forcing = linear_forcing([[3.0, 13.0]], chainage=(0.0, 20.0), nseg=2)
    forcing = forcing._replace(stage=np.array([[3.0, 13.0, 50.0, 50.0]]))
    rows = centerline_forcing_2d(net, forcing, grid)
    # Cell 1 holds segment 0 samples s = 12.5, 17.5: stage 9.25 and 11.75.
    np.testing.assert_allclose(rows.stage[0, 1], 10.5)
    np.testing.assert_allclose(rows.stage[0, 0], 5.5)


def test_segments_pooled_per_cell() -> None:
    grid = square_grid()
    # Segment 1 runs through cell 0 only; cell 0 pools the samples of both
    # segments (equal lengths and resistances): stage (3 + 7) / 2.
    net = make_2d_network(
        [TOP_ROW, [(0.0, 15.0), (10.0, 15.0)]],
        [(0, 5.0, 10.0, 10.0, 0.0, [(5.0, 15.0, 0.0, 0.0)])],
    )
    forcing = linear_forcing([[3.0]], nseg=2)
    forcing = forcing._replace(stage=np.array([[3.0, 7.0]]))
    rows = centerline_forcing_2d(net, forcing, grid)
    np.testing.assert_allclose(rows.stage[0, 0], 5.0)
    # Total length 20 over total conductance 4 * 5 / 5.
    np.testing.assert_allclose(rows.resistance[0, 0], 5.0)


def test_packed_fixture_end_to_end() -> None:
    # Fixture: centerline y = 0 from x = 0 to 100, section at s = 50 (off
    # grid -> nearest populated cell), 5 m pixels at (0, 0) with Z = 3.88,
    # Zp = 15 and at (5, 0) with Z = -2.5, Zp = -1; HREF 10. January stage
    # 10 (= HREF: flood pixel dry), February 10.5.
    net = pack_network(make_single_segment_2d_isg())
    edges = np.array(["2020-01-01", "2020-02-01", "2020-03-01"], dtype="datetime64[ns]")
    forcing = build_forcing(net, edges)
    grid = make_grid(xmin=-5.0, xmax=15.0, ymin=-5.0, ymax=5.0)

    sums = aggregate_2d(net, forcing, grid)
    first = 25.0 / 15.0
    np.testing.assert_allclose(sums.cond[0], [first, 0.0])
    np.testing.assert_allclose(sums.cond[1], [first + 12.5, 12.5])
    np.testing.assert_allclose(sums.stage_w[1], [10.5 * (first + 12.5), 10.5 * 12.5])
    np.testing.assert_allclose(sums.bottom, [-2.5, -2.5])

    # Chunks along a cell edge merge to the same sums.
    rows = centerline_forcing_2d(net, forcing, grid)
    parts = [
        aggregate_contributions(
            pixel_contributions(pixel_pieces(net, grid, bbox)), rows, 2
        )
        for bbox in ((-1e9, -1e9, 5.0, 1e9), (5.0, -1e9, 1e9, 1e9))
    ]
    merged = merge(*parts)
    np.testing.assert_allclose(merged.cond, sums.cond)
    np.testing.assert_array_equal(merged.bottom, sums.bottom)
