"""
2-D pixel cross-sections for the ISG rasterizer.

A 2-D cross-section (ISC1 ``N < 0``) is a set of rectangular "pixels" of
``|DX|`` by ``|DY|`` with an absolute bottom elevation ``Z`` each. Sections
with a reference height HREF (``DX < 0`` and ``DY < 0``) also carry a signed
pointer ``Zp`` per pixel; plain sections are packed with ``Zp = 0``.

Following iMOD5's ISGGRID and the spike (``spike_isg_wetted.py``):

* Every pixel is intersected exactly with the target grid cells
  (:func:`pixel_pieces`). The pieces are clipped to the grid, never clamped
  into edge cells.
* A piece's wetting *level* is its pixel's bottom ``Z`` (absolute, not
  relative to BTML). It is wet in a period iff ``Z < stage`` (strictly).
  A piece of a pixel with ``Zp < 0`` ("flood" pixel, typically floodplain)
  additionally requires ``stage > HREF`` (strictly; equality is dry).
* A wet piece adds conductance ``area / (resistance * |Zp|)``; ``|Zp|`` is
  replaced by 1 for ``Zp == 0``, which includes sections without HREF.
* The stage, resistance and infiltration factor are constant per section and
  period (:func:`centerline_forcing_2d`): the conductance-weighted forcing of
  all segment centerlines (as in the spike) in the cell holding the
  section's centerline location, falling back to the nearest populated
  centerline cell.

Pieces become :class:`~imod.common.utilities.isg.aggregate.Contributions`
(:func:`pixel_contributions`) with one forcing row per section, ``base = 0``
and ``gate = HREF`` for flood pieces; grouping by ``(cell, row, gate)`` in
:func:`~imod.common.utilities.isg.aggregate.aggregate_contributions` is then
grouping by ``(cell, section, flood)``, and the cell bottom is the lowest
``Z`` wet in any period.
"""

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from imod.common.utilities.isg.aggregate import Contributions, RowForcing
from imod.common.utilities.isg.forcing import (
    SIDE_DOWNSTREAM,
    Forcing,
    station_weights,
)
from imod.common.utilities.isg.network import PackedNetwork, Sections2D
from imod.common.utilities.isg.validation import GridSpec

#: Overlaps narrower than this fraction of the cell size are floating-point
#: slivers of pixels that only touch a cell edge, and are dropped.
_TOLERANCE = 1.0e-9


class PixelPieces(NamedTuple):
    """
    Exact intersections of 2-D pixels with target grid cells.

    Parameters
    ----------
    cell: np.ndarray
        Shape ``(npiece,)``, int64. Flat row-major cell index
        ``row * ncol + col``, with ``row``/``col`` following the order of the
        target grid's ``y``/``x`` coordinates (see
        :class:`~imod.common.utilities.isg.profile1d.Samples`).
    section: np.ndarray
        Shape ``(npiece,)``, int64. Index into
        :class:`~imod.common.utilities.isg.network.Sections2D`.
    level: np.ndarray
        Shape ``(npiece,)``. Absolute bottom elevation ``Z`` of the pixel.
    area: np.ndarray
        Shape ``(npiece,)``. Overlap area of the pixel and the cell.
    zp: np.ndarray
        Shape ``(npiece,)``. Signed ``Zp`` of the pixel (0 if none).
    flood: np.ndarray
        Shape ``(npiece,)``, bool. ``Zp < 0``: only wet above HREF.
    href: np.ndarray
        Shape ``(npiece,)``. HREF of the pixel's section.
    """

    cell: NDArray[np.int64]
    section: NDArray[np.int64]
    level: NDArray[np.float64]
    area: NDArray[np.float64]
    zp: NDArray[np.float64]
    flood: NDArray[np.bool_]
    href: NDArray[np.float64]


class _Rectangles(NamedTuple):
    """Pixel rectangles with their section."""

    x0: NDArray[np.float64]
    x1: NDArray[np.float64]
    y0: NDArray[np.float64]
    y1: NDArray[np.float64]
    section: NDArray[np.int64]


def _rectangles(net: PackedNetwork) -> _Rectangles:
    """
    Pixel rectangles from their centres and their section's cell size::

        y1  +-----------+
            |           |
            |     x     |  |DY|     x = (pixel_x, pixel_y)
            |           |
        y0  +-----------+
            x0          x1
            |<-- |DX| ->|
    """
    sections = net.sections
    if not isinstance(sections, Sections2D):
        raise ValueError("The network has no 2-D cross-sections.")
    section = np.repeat(
        np.arange(sections.segment.size, dtype=np.int64), np.diff(sections.offsets)
    )
    hx = 0.5 * sections.cell_dx[section]
    hy = 0.5 * sections.cell_dy[section]
    return _Rectangles(
        x0=sections.pixel_x - hx,
        x1=sections.pixel_x + hx,
        y0=sections.pixel_y - hy,
        y1=sections.pixel_y + hy,
        section=section,
    )


def _grid_edges(grid: GridSpec) -> tuple[float, float, float, float]:
    """Grid extent ``(xmin, xmax, ymin, ymax)`` from origin and cell count."""
    c = grid.cellsize
    return grid.xmin, grid.xmin + grid.ncol * c, grid.ymax - grid.nrow * c, grid.ymax


def _overlaps_grid(rect: _Rectangles, grid: GridSpec) -> NDArray[np.bool_]:
    """
    Whether each rectangle overlaps the grid by more than a sliver::

             grid edge (xmin)
                         |    grid
        +---------+      |
        |    A    |      |          A: no overlap
        +---------+      |
               +---------+
               |    C    |          C: touches the edge, wx <= tol
               +---------+
                    +----+----+
                    |    | B  |     B: wx > tol and wy > tol
                    +----+----+
                         |<-->| wx
    """
    xmin, xmax, ymin, ymax = _grid_edges(grid)
    tol = _TOLERANCE * grid.cellsize
    wx = np.minimum(rect.x1, xmax) - np.maximum(rect.x0, xmin)
    wy = np.minimum(rect.y1, ymax) - np.maximum(rect.y0, ymin)
    return (wx > tol) & (wy > tol)


def _flat_cell(
    i: NDArray[np.int64], j: NDArray[np.int64], grid: GridSpec
) -> NDArray[np.int64]:
    """
    Flat cell index from geographic indices (``i`` east, ``j`` south).

    Geographic indices start at the north-west grid corner; the flat index
    follows the storage order of the grid's ``x``/``y`` coordinates::

        (xmin, ymax)
            o---> i (east)
            |
            v
            j (south)

        col = i                if x ascending,  ncol - 1 - i if descending
        row = nrow - 1 - j     if y ascending,  j            if descending
    """
    col = grid.ncol - 1 - i if grid.x_descending else i
    row = j if grid.y_descending else grid.nrow - 1 - j
    return (row * grid.ncol + col).astype(np.int64)


class GridPixels(NamedTuple):
    """Pixel rectangles overlapping the grid, and their pixel index."""

    rect: _Rectangles
    pixel: NDArray[np.int64]


def prepare_pixels(net: PackedNetwork, grid: GridSpec) -> GridPixels:
    """
    Select the pixels overlapping the grid by more than a sliver once, for
    reuse by :func:`pixel_pieces` in every spatial chunk.
    """
    rect = _rectangles(net)
    pixel = np.flatnonzero(_overlaps_grid(rect, grid)).astype(np.int64)
    return GridPixels(
        rect=_Rectangles._make(field[pixel] for field in rect), pixel=pixel
    )


def pixel_pieces(
    net: PackedNetwork,
    grid: GridSpec,
    bbox: tuple[float, float, float, float],
    pixels: GridPixels | None = None,
) -> PixelPieces:
    """
    Intersect every 2-D pixel exactly with the target grid cells.

    Each pixel rectangle is split at the cell edges; a piece is the
    rectangle's intersection with one cell, so its area is exact. Pieces
    outside the grid are dropped (clipped, not clamped). Overlaps narrower
    than ``1e-9 * cellsize`` in x or y are floating-point slivers of pixels
    touching a cell edge and are dropped too.

    Below, a pixel is cut by the cell edges into the pieces ``p0`` to
    ``p3``, one per cell it overlaps; each piece's area is the exact
    overlap area::

        +----------+----------+
        |          |          |
        |    +-----+-----+    |
        |    | p0  | p1  |    |
        +----+-----+-----+----+
        |    | p2  | p3  |    |
        |    +-----+-----+    |
        |          |          |
        +----------+----------+

    A piece is emitted only if its own centre lies in ``bbox``.

    Parameters
    ----------
    net: PackedNetwork
        Packed network with 2-D cross-sections.
    grid: GridSpec
        Validated target grid.
    bbox: tuple of float
        ``(xmin, ymin, xmax, ymax)``. Only pieces with centre ``(x, y)``
        with ``xmin <= x < xmax`` and ``ymin <= y < ymax`` are emitted, so
        adjacent boxes partition the pieces without double counting.
    pixels: GridPixels, optional
        Result of :func:`prepare_pixels` for the same ``net`` and ``grid``,
        to avoid selecting them for every chunk. Built if omitted.

    Returns
    -------
    PixelPieces
    """
    sections = net.sections
    if not isinstance(sections, Sections2D):
        raise ValueError("The network has no 2-D cross-sections.")
    if pixels is None:
        pixels = prepare_pixels(net, grid)
    rect = pixels.rect
    bxmin, bymin, bxmax, bymax = bbox
    keep = (
        (rect.x1 >= bxmin)
        & (rect.x0 <= bxmax)
        & (rect.y1 >= bymin)
        & (rect.y0 <= bymax)
    )
    pixel = np.flatnonzero(keep)
    x0, x1, y0, y1 = rect.x0[pixel], rect.x1[pixel], rect.y0[pixel], rect.y1[pixel]

    c = grid.cellsize
    # Geographic cell ranges [i0, i1) east of xmin and [j0, j1) south of ymax.
    i0 = np.maximum(np.floor((x0 - grid.xmin) / c), 0).astype(np.int64)
    i1 = np.minimum(np.ceil((x1 - grid.xmin) / c), grid.ncol).astype(np.int64)
    j0 = np.maximum(np.floor((grid.ymax - y1) / c), 0).astype(np.int64)
    j1 = np.minimum(np.ceil((grid.ymax - y0) / c), grid.nrow).astype(np.int64)
    nx = np.maximum(i1 - i0, 0)
    ny = np.maximum(j1 - j0, 0)
    count = nx * ny
    owner = np.repeat(np.arange(pixel.size, dtype=np.int64), count)
    local = np.arange(owner.size, dtype=np.int64) - np.repeat(
        np.cumsum(count) - count, count
    )
    i = i0[owner] + local % nx[owner]
    j = j0[owner] + local // nx[owner]

    cx0 = grid.xmin + i * c
    cx1 = grid.xmin + (i + 1) * c
    cy1 = grid.ymax - j * c
    cy0 = grid.ymax - (j + 1) * c
    px0 = np.maximum(x0[owner], cx0)
    px1 = np.minimum(x1[owner], cx1)
    py0 = np.maximum(y0[owner], cy0)
    py1 = np.minimum(y1[owner], cy1)
    xc = 0.5 * (px0 + px1)
    yc = 0.5 * (py0 + py1)
    tol = _TOLERANCE * c
    valid = (
        (px1 - px0 > tol)
        & (py1 - py0 > tol)
        & (xc >= bxmin)
        & (xc < bxmax)
        & (yc >= bymin)
        & (yc < bymax)
    )
    selected = pixel[owner[valid]]
    source = pixels.pixel[selected]
    section = rect.section[selected]
    zp = sections.pixel_zp[source].astype(np.float64)
    return PixelPieces(
        cell=_flat_cell(i[valid], j[valid], grid),
        section=section,
        level=sections.pixel_z[source].astype(np.float64),
        area=(px1 - px0)[valid] * (py1 - py0)[valid],
        zp=zp,
        flood=zp < 0.0,
        href=sections.href[section].astype(np.float64),
    )


def pixel_contributions(pieces: PixelPieces) -> Contributions:
    """
    Convert pixel pieces to contributions for
    :func:`~imod.common.utilities.isg.aggregate.aggregate_contributions`.

    ``row`` is the section (rows of :func:`centerline_forcing_2d`),
    ``level`` the pixel bottom ``Z``, ``coef = area / |Zp|`` (``area`` for
    ``Zp == 0``) and ``gate = HREF`` for flood pieces (``-inf`` otherwise).

    Raises
    ------
    ValueError
        If a flood piece has a non-finite HREF.
    """
    bad = pieces.flood & ~np.isfinite(pieces.href)
    if bad.any():
        raise ValueError(
            f"2-D section {int(pieces.section[bad][0])} has pixels with Zp < 0 "
            "but a non-finite reference height HREF."
        )
    factor = np.where(pieces.zp != 0.0, np.abs(pieces.zp), 1.0)
    return Contributions(
        cell=pieces.cell,
        row=pieces.section,
        level=pieces.level,
        coef=pieces.area / factor,
        gate=np.where(pieces.flood, pieces.href, -np.inf),
    )


def _point_at(
    net: PackedNetwork, segment: int, chainage: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coordinates at ``chainage`` (clipped to the segment) along a segment."""
    geometry = net.geometry
    a, b = geometry.seg_offsets[segment], geometry.seg_offsets[segment + 1]
    xy = geometry.xy[a:b]
    vertex_s = geometry.vertex_chainage[a:b]
    s = np.clip(chainage, 0.0, geometry.seg_length[segment])
    return np.interp(s, vertex_s, xy[:, 0]), np.interp(s, vertex_s, xy[:, 1])


def _geo_index(
    x: NDArray[np.float64], y: NDArray[np.float64], grid: GridSpec
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Geographic cell indices of points, and whether they are on the grid."""
    i = np.floor((x - grid.xmin) / grid.cellsize).astype(np.int64)
    j = np.floor((grid.ymax - y) / grid.cellsize).astype(np.int64)
    inside = (i >= 0) & (i < grid.ncol) & (j >= 0) & (j < grid.nrow)
    return i, j, inside


def _lerp(
    values: NDArray[np.float64],
    lower: NDArray[np.int64],
    upper: NDArray[np.int64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate ``(n_period, n_station)`` station values at sample points."""
    return (1.0 - t) * values[:, lower] + t * values[:, upper]


#: Maximum number of entries of a (sections x populated cells) distance block
#: in the nearest-cell fallback; bounds its memory to ~8 MB.
_DISTANCE_BLOCK = 1_000_000
#: Maximum number of entries of a (periods x centerline samples) block.
_SAMPLE_BLOCK = 1 << 22


def centerline_forcing_2d(
    net: PackedNetwork, forcing: Forcing, grid: GridSpec
) -> RowForcing:
    """
    Per-section forcing of 2-D cross-sections from the segment centerlines.

    As in the spike, every segment centerline (with forcing stations) is
    sampled at equal chainage intervals of at most half a cell (sample
    centres ``(k + 0.5) * spacing``); forcing is interpolated at every sample
    (downstream stage at a structure). Per target cell, the samples of *all*
    segments give conductance ``spacing / resistance`` weights: stage and
    infiltration factor are conductance-weighted means and resistance is
    total length over total conductance. A section takes the forcing of the
    cell holding its centerline location (its chainage, clipped to the
    segment); if that cell holds no sample (e.g. it lies outside the grid),
    the populated centerline cell with the nearest cell centre is used::

        +------------+------------+------------+
        |            |            |            |
        o---x-----x--|---x--S--x--|---x-----x--o   segment centerline
        |            |            |            |
        +------------+------------+------------+

        x: centerline samples at (k + 0.5) * spacing, spacing <= cellsize / 2
        S: centerline location of a section; it takes the forcing of the
           samples (of all segments) in its cell

    Parameters
    ----------
    net: PackedNetwork
        Packed network with 2-D cross-sections.
    forcing: Forcing
        Time-averaged forcing stations.
    grid: GridSpec
        Validated target grid.

    Returns
    -------
    RowForcing
        Shape ``(n_period, n_section)``, one row per section in the order of
        :class:`~imod.common.utilities.isg.network.Sections2D`; ``base`` is
        zero. Sections without any pixel on the grid are not needed and get
        NaN.

    Raises
    ------
    ValueError
        If sections have pixels on the grid, but no centerline sample of any
        segment lies on the grid.
    """
    sections = net.sections
    nsection = sections.segment.size
    n_period = forcing.stage.shape[0]
    stage = np.full((n_period, nsection), np.nan)
    resistance = np.full((n_period, nsection), np.nan)
    factor = np.full((n_period, nsection), np.nan)

    rect = _rectangles(net)
    needed = np.zeros(nsection, dtype=np.bool_)
    needed[rect.section[_overlaps_grid(rect, grid)]] = True
    if not needed.any():
        return RowForcing(
            base=np.zeros((n_period, nsection)),
            stage=stage,
            resistance=resistance,
            factor=factor,
        )

    # Sample all segment centerlines with forcing stations.
    c = grid.cellsize
    spacing = 0.5 * c
    nseg = forcing.seg_offsets.size - 1
    seg_parts: list[NDArray[np.int64]] = []
    s_parts: list[NDArray[np.float64]] = []
    h_parts: list[NDArray[np.float64]] = []
    key_parts: list[NDArray[np.int64]] = []
    for segment in range(nseg):
        if forcing.seg_offsets[segment] == forcing.seg_offsets[segment + 1]:
            continue
        length = float(net.geometry.seg_length[segment])
        count = max(1, math.ceil(length / spacing))
        h = length / count
        s = np.asarray((np.arange(count) + 0.5) * h, dtype=np.float64)
        i, j, inside = _geo_index(*_point_at(net, segment, s), grid)
        n_inside = int(inside.sum())
        seg_parts.append(np.full(n_inside, segment, dtype=np.int64))
        s_parts.append(s[inside])
        h_parts.append(np.full(n_inside, h))
        key_parts.append(j[inside] * grid.ncol + i[inside])

    key = np.concatenate(key_parts) if key_parts else np.zeros(0, dtype=np.int64)
    if key.size == 0:
        first = int(np.flatnonzero(needed)[0])
        raise ValueError(
            f"2-D section {first} has pixels on the target grid, but no "
            "segment centerline has a sample on the target grid, so no "
            "stage, resistance and infiltration factor can be assigned."
        )
    order = np.argsort(key, kind="stable")
    sample_seg = np.concatenate(seg_parts)[order]
    sample_s = np.concatenate(s_parts)[order]
    sample_h = np.concatenate(h_parts)[order]
    cells, start = np.unique(key[order], return_index=True)

    lower, upper, t = station_weights(
        forcing,
        sample_seg,
        sample_s,
        np.full(sample_s.size, SIDE_DOWNSTREAM, dtype=np.int64),
    )
    length_sum = np.add.reduceat(sample_h, start)

    # Section centerline locations, grouped by segment once.
    section_idx = np.flatnonzero(needed)
    by_segment = section_idx[np.argsort(sections.segment[section_idx], kind="stable")]
    segments, first_idx = np.unique(sections.segment[by_segment], return_index=True)
    bounds = np.append(first_idx, by_segment.size)
    sx = np.empty(by_segment.size)
    sy = np.empty(by_segment.size)
    for seg, a, b in zip(segments, bounds[:-1], bounds[1:]):
        sx[a:b], sy[a:b] = _point_at(net, int(seg), sections.chainage[by_segment[a:b]])

    # Own cell if populated, else nearest populated cell (in bounded blocks).
    si, sj, sinside = _geo_index(sx, sy, grid)
    skey = sj * grid.ncol + si
    pos = np.clip(np.searchsorted(cells, skey), 0, cells.size - 1)
    chosen = pos.copy()
    missing = np.flatnonzero(~(sinside & (cells[pos] == skey)))
    if missing.size > 0:
        centre_x = grid.xmin + (cells % grid.ncol + 0.5) * c
        centre_y = grid.ymax - (cells // grid.ncol + 0.5) * c
        block = max(1, _DISTANCE_BLOCK // cells.size)
        for a in range(0, missing.size, block):
            m = missing[a : a + block]
            distance2 = (sx[m, np.newaxis] - centre_x) ** 2 + (
                sy[m, np.newaxis] - centre_y
            ) ** 2
            chosen[m] = np.argmin(distance2, axis=1)

    # Samples are sorted by cell: sum per cell, in blocks of periods to
    # bound the memory of the (period, sample) temporaries.
    period_block = max(1, _SAMPLE_BLOCK // max(sample_h.size, 1))
    for p0 in range(0, n_period, period_block):
        periods = slice(p0, min(p0 + period_block, n_period))
        cond = sample_h / _lerp(forcing.resistance[periods], lower, upper, t)
        cond_sum = np.add.reduceat(cond, start, axis=1)[:, chosen]
        stage_sum = np.add.reduceat(
            cond * _lerp(forcing.stage[periods], lower, upper, t), start, axis=1
        )[:, chosen]
        factor_sum = np.add.reduceat(
            cond * _lerp(forcing.factor[periods], lower, upper, t), start, axis=1
        )[:, chosen]
        stage[periods, by_segment] = stage_sum / cond_sum
        factor[periods, by_segment] = factor_sum / cond_sum
        resistance[periods, by_segment] = length_sum[chosen] / cond_sum

    return RowForcing(
        base=np.zeros((n_period, nsection)),
        stage=stage,
        resistance=resistance,
        factor=factor,
    )
