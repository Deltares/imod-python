"""Rasterize ISG river networks onto a structured grid."""

import math
from collections.abc import Sequence
from datetime import datetime
from os import PathLike
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from imod.common.utilities.isg.aggregate import (
    Contributions,
    PartialSums,
    RowForcing,
    aggregate_contributions,
    aggregate_periods,
    empty_sums,
    finalize,
    sample_weights,
)
from imod.common.utilities.isg.forcing import Forcing, build_forcing
from imod.common.utilities.isg.network import (
    PackedNetwork,
    Sections2D,
    load_isg,
    pack_network,
)
from imod.common.utilities.isg.profile1d import (
    Samples,
    _build_edges,
    _build_profiles,
    prepare_1d_footprint,
    prepare_walls,
    sample_1d_footprint,
    wall_sums,
)
from imod.common.utilities.isg.profile2d import (
    centerline_forcing_2d,
    pixel_contributions,
    pixel_pieces,
    prepare_pixels,
)
from imod.common.utilities.isg.validation import (
    GridSpec,
    validate_resolution,
    validate_target_grid,
    validate_times,
)

if TYPE_CHECKING:
    from imod.formats.isg import ISG

#: Maximum number of target cells in a spatial chunk.
_MAX_CHUNK_CELLS = 2**18
#: Maximum number of 1-D footprint sample positions in a spatial chunk.
_MAX_CHUNK_SAMPLES = 2**24
#: Maximum number of periods aggregated at once.
_PERIOD_CHUNK = 12

BBox = tuple[float, float, float, float]


def _spatial_chunks(
    grid: GridSpec, samples_per_cell: int, kind: Literal["1d", "2d"]
) -> list[BBox]:
    """
    Cell-aligned bounding boxes that partition the grid.

    The boxes are half-open (``xmin <= x < xmax``, ``ymin <= y < ymax``) and
    adjacent boxes share the exact same boundary value. Boxes at the edge of
    the grid extend one cell beyond it; the sources clip to the grid
    themselves.
    """
    max_cells = _MAX_CHUNK_CELLS
    if kind == "1d":
        max_cells = min(max_cells, _MAX_CHUNK_SAMPLES // samples_per_cell**2)
    side = max(1, math.isqrt(max(max_cells, 1)))
    c = grid.cellsize

    def bounds(n: int) -> list[int]:
        return list(range(0, n, side)) + [n]

    icuts = bounds(grid.ncol)
    jcuts = bounds(grid.nrow)
    xs = [grid.xmin + i * c for i in icuts]
    # Geographic rows j count southwards from ymax.
    ys = [grid.ymax - j * c for j in jcuts]
    xs[0] -= c
    xs[-1] += c
    ys[0] += c
    ys[-1] -= c
    return [
        (xs[a], ys[b + 1], xs[a + 1], ys[b])
        for b in range(len(ys) - 1)
        for a in range(len(xs) - 1)
    ]


def _slice_forcing(forcing: Forcing, periods: slice) -> Forcing:
    return forcing._replace(
        stage=forcing.stage[periods],
        bottom=forcing.bottom[periods],
        resistance=forcing.resistance[periods],
        factor=forcing.factor[periods],
    )


def _slice_rows(rows: RowForcing, periods: slice) -> RowForcing:
    return RowForcing(*(field[periods] for field in rows))


def _scatter(
    total: PartialSums, periods: slice, cells: NDArray[np.int64], part: PartialSums
) -> None:
    """Add partial sums for unique (local) ``cells`` of ``total``."""
    if cells.size == 0:
        return
    total.cond[periods, cells] += part.cond
    total.stage_w[periods, cells] += part.stage_w
    total.factor_w[periods, cells] += part.factor_w
    total.bottom[cells] = np.minimum(total.bottom[cells], part.bottom)
    total.fallback_bottom[cells] = np.minimum(
        total.fallback_bottom[cells],
        np.broadcast_to(part.fallback_bottom, cells.shape),
    )


#: Partial sums of all periods for a set of unique global cells.
Part = tuple[NDArray[np.int64], PartialSums]


def _collect(parts: list[Part], n_period: int) -> Part:
    """
    Merge parts on the sorted union of their cells; overlapping cells (e.g.
    walls and footprint samples) are combined.
    """
    if not parts:
        return np.empty(0, dtype=np.int64), empty_sums(n_period, 0)
    cells, inverse = np.unique(
        np.concatenate([part_cells for part_cells, _ in parts]), return_inverse=True
    )
    total = empty_sums(n_period, cells.size)
    offset = 0
    for part_cells, part in parts:
        local = inverse[offset : offset + part_cells.size].astype(np.int64)
        _scatter(total, slice(None), local, part)
        offset += part_cells.size
    return cells.astype(np.int64), total


def _compact(cell: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Sorted unique global cells and the compact index of every entry."""
    cells, local = np.unique(cell, return_inverse=True)
    return cells.astype(np.int64), local.reshape(-1).astype(np.int64)


def _rasterize_1d(
    net: PackedNetwork,
    forcing: Forcing,
    grid: GridSpec,
    resolution: float,
) -> list[Part]:
    n_period = forcing.stage.shape[0]
    # The static geometry is built once per network; spatial chunks only
    # select from it.
    edges = _build_edges(net)
    profiles = _build_profiles(net)
    geometry = prepare_1d_footprint(net, grid, resolution, edges, profiles)
    walls = prepare_walls(net, forcing, grid, edges=edges, profiles=profiles)
    parts: list[Part] = []
    if walls.cells.size > 0:
        wall_total = empty_sums(n_period, walls.cells.size)
        local = np.arange(walls.cells.size)
        for p0 in range(0, n_period, _PERIOD_CHUNK):
            periods = slice(p0, min(p0 + _PERIOD_CHUNK, n_period))
            wall_part = wall_sums(walls, _slice_forcing(forcing, periods))
            _scatter(wall_total, periods, local, wall_part)
        parts.append((walls.cells, wall_total))
    for bbox in _spatial_chunks(grid, geometry.n, "1d"):
        samples = sample_1d_footprint(net, grid, resolution, bbox, geometry)
        if samples.cell.size == 0:
            continue
        cells, local = _compact(samples.cell)
        samples = Samples._make((local, *samples[1:]))
        weights = sample_weights(samples, forcing)
        chunk_total = empty_sums(n_period, cells.size)
        all_cells = np.arange(cells.size)
        for p0 in range(0, n_period, _PERIOD_CHUNK):
            periods = slice(p0, min(p0 + _PERIOD_CHUNK, n_period))
            part = aggregate_periods(
                samples, _slice_forcing(forcing, periods), cells.size, weights
            )
            _scatter(chunk_total, periods, all_cells, part)
        parts.append((cells, chunk_total))
    return parts


def _rasterize_2d(
    net: PackedNetwork,
    forcing: Forcing,
    grid: GridSpec,
) -> list[Part]:
    n_period = forcing.stage.shape[0]
    # Section forcing needs the centerlines on the whole grid.
    rows = centerline_forcing_2d(net, forcing, grid)
    pixels = prepare_pixels(net, grid)
    parts: list[Part] = []
    for bbox in _spatial_chunks(grid, 1, "2d"):
        contributions = pixel_contributions(pixel_pieces(net, grid, bbox, pixels))
        if contributions.cell.size == 0:
            continue
        cells, local = _compact(contributions.cell)
        contributions = Contributions._make((local, *contributions[1:]))
        chunk_total = empty_sums(n_period, cells.size)
        all_cells = np.arange(cells.size)
        for p0 in range(0, n_period, _PERIOD_CHUNK):
            periods = slice(p0, min(p0 + _PERIOD_CHUNK, n_period))
            part = aggregate_contributions(
                contributions, _slice_rows(rows, periods), cells.size
            )
            _scatter(chunk_total, periods, all_cells, part)
        parts.append((cells, chunk_total))
    return parts


def rasterize_isg(
    isg: "ISG[Any] | str | PathLike[str]",
    target_grid: xr.DataArray,
    times: Sequence[datetime],
    *,
    resolution: float = 0.5,
) -> xr.Dataset:
    """
    Rasterize the wetted river cross-sections of an ISG onto a structured
    grid, per time period.

    The time-varying calculation point data (water level, bottom level,
    resistance and infiltration factor) and structure water levels are
    averaged over every half-open period ``[times[i], times[i + 1])``,
    weighted by duration, and interpolated along the segments. In every
    period, the wetted part of each cross-section contributes to the cells it
    covers:

    * 1-D cross-sections are sampled on a regular raster of points with a
      spacing of at most ``resolution``; each wet sample adds its (sloped)
      area divided by the resistance. Vertical walls in the profile add their
      wetted height times their length along the centerline, divided by the
      resistance.
    * 2-D cross-sections are intersected exactly with the grid cells; each
      wet pixel adds its overlap area divided by the resistance (and divided
      by ``|Zp|`` for sections with a reference height).

    A sample or pixel is wet if its bottom is strictly below the water level.
    The output stage and infiltration factor are conductance-weighted means
    over all wet contributions in a cell. The bottom elevation is the lowest
    wet bottom over all periods; a cell that is only wet through vertical
    walls takes the lowest wet wall foot instead. A weighted stage below the
    bottom elevation is clipped up to the bottom elevation.

    Parameters
    ----------
    isg: imod.formats.isg.ISG, str or PathLike
        A RIV ISG network, or the path of an ISG file, which is read with
        :func:`imod.formats.isg.read`. The network must not mix 1-D and 2-D
        cross-sections.
    target_grid: xr.DataArray
        Two-dimensional template with ``x`` and ``y`` cell-centre
        coordinates, in the same coordinate reference system as the ISG; its
        values are not used. Coordinates must be finite, monotonic and
        regularly spaced, ascending or descending, with square cells and at
        least two rows and two columns (to determine the cell size). All
        coordinates (e.g. ``dx`` and ``dy``) and the dimension order are
        preserved in the output.
    times: sequence of datetime
        At least two strictly increasing, timezone-naive period edges. The
        output has ``len(times) - 1`` periods; the last edge only closes the
        last period.
    resolution: float, optional
        Maximum horizontal sample spacing for 1-D cross-sections, in model
        length units. The actual spacing divides the cell size exactly. A
        finer resolution is more accurate but the cost grows with the
        inverse square of the resolution. The default of 0.5 assumes model
        units of metres. It does not affect vertical walls or 2-D
        cross-sections, which are computed exactly.

    Returns
    -------
    xr.Dataset
        With the variables:

        * ``conductance`` (time, y, x): total conductance, in L2/T.
        * ``stage`` (time, y, x): conductance-weighted water level, in L.
        * ``infiltration_factor`` (time, y, x): conductance-weighted
          infiltration factor, dimensionless.
        * ``bottom_elevation`` (y, x): lowest wet bottom over all periods,
          in L.

        The ``time`` coordinate holds the period starts ``times[:-1]``. At
        dry cell-periods, the three time-varying variables are NaN
        (including the conductance); cells that are never wet have a NaN
        bottom.

        The three time-varying variables are lazy dask arrays with one chunk
        per period: only the values of the wet cells are kept in memory, and
        a period is expanded to the full grid when it is computed (e.g. with
        ``.compute()``, ``.values`` or when writing). The bottom elevation is
        a NumPy array. Compute the time-varying variables before indexing
        with a boolean mask derived from them, e.g.
        ``where(..., drop=True)``.

    Raises
    ------
    ValueError
        If the grid, times or resolution are invalid, if the ISG is not a
        valid RIV network (e.g. a segment without cross-sections or
        calculation points, invalid forcing values, or mixed 1-D and 2-D
        cross-sections), or if a 2-D cross-section on the grid has no
        segment centerline on the grid to take its forcing from.

    Notes
    -----
    The result is numerically close to, but deliberately not identical with,
    iMOD5's ``ISGGRID``:

    * 1-D conductance is distributed by footprint sampling rather than
      iMOD5's centerline-and-brush distribution. The analytic wall
      contribution is assigned to the cell holding the centerline.
    * Cells may become dry; no minimum water depth is enforced.
    * The bottom elevation is the lowest elevation wet in any requested
      period, rather than iMOD5's period-specific conductance-weighted
      bottom. Overlapping 2-D pixels and 1-D segments all contribute
      conductance; the lowest wet elevation determines the bottom instead of
      averaging overlapping bottoms.
    * Time averaging integrates the piecewise-constant series over half-open
      periods; iMOD5's ``IAVERAGE=1`` also includes the record at the end
      date.
    * The target grid extent is explicit: geometry outside the grid is
      clipped, not assigned to the edge cells.

    In representative comparisons with iMOD5 on 25 m grids, the total
    conductance was 0.3-3.8% lower for a 1-D network and 0.08-0.7% lower for
    a 2-D network.

    Examples
    --------
    Rasterize a river network on the grid of ``like``, a template
    DataArray with ``x`` and ``y`` coordinates, for January and February:

    >>> from datetime import datetime
    >>> times = [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)]
    >>> river = imod.prepare.rasterize_isg("rivers.isg", like, times)
    """
    grid = validate_target_grid(target_grid)
    edges = validate_times(times)
    resolution = validate_resolution(resolution)
    net = pack_network(load_isg(isg))

    forcing = build_forcing(net, edges)
    n_period = edges.size - 1
    if isinstance(net.sections, Sections2D):
        parts = _rasterize_2d(net, forcing, grid)
    else:
        parts = _rasterize_1d(net, forcing, grid, resolution)
    cells, total = _collect(parts, n_period)
    del parts

    ds = finalize(total, grid, target_grid, edges[:-1], cells=cells)
    spatial_dims = tuple(str(dim) for dim in target_grid.dims)
    return ds.transpose("time", *spatial_dims)
