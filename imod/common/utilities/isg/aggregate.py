"""
Per-period aggregation of footprint contributions onto grid cells.

Every contribution (a 1-D footprint sample, or in future a 2-D pixel piece)
has a static *wetting level* relative to a per-period *base* level, a
conductance coefficient and a forcing *row* holding its per-period base,
stage, resistance and infiltration factor. A contribution is wet in a period
if and only if ``level < stage - base`` (strictly; equality is dry) and
``stage > gate``. A wet contribution adds conductance ``coef / resistance``
to its cell, and the cell accumulates conductance-weighted stage and factor.
The static cell bottom is the lowest ``base + level`` that is wet in any
period.

Contributions with constant forcing per group are grouped by
``(cell, row, gate)`` and sorted by level (:func:`aggregate_contributions`).
Within a group the forcing is identical, so per period one binary search over
the sorted levels and a prefix sum of the coefficients give the group's wet
conductance exactly; the lowest wet level is the group's first level.

Plugging in sources:

* 1-D footprint (:func:`aggregate_periods`): forcing (BTML, stage,
  resistance, factor) varies linearly along the chainage, so samples rarely
  share forcing and sorted groups would not be exact. Each sample is
  therefore evaluated per period with forcing interpolated exactly at its
  chainage from static station weights
  (:func:`~imod.common.utilities.isg.forcing.station_weights`), in a Numba
  kernel; ``base`` = interpolated BTML, ``level`` = profile height above the
  section minimum, ``coef`` = sloped sample area.
* 2-D pixels (:mod:`~imod.common.utilities.isg.profile2d`):
  :func:`~imod.common.utilities.isg.profile2d.pixel_contributions` builds
  :class:`Contributions` with one forcing row per section (``base = 0``,
  ``stage``/``resistance``/``factor`` the section's conductance-weighted
  centerline forcing from
  :func:`~imod.common.utilities.isg.profile2d.centerline_forcing_2d`), ``level`` = pixel bottom,
  ``coef = area / |Zp|`` (``area`` for ``Zp == 0``), and ``gate = HREF`` for
  negative-Zp flood pieces (``-inf`` otherwise). The ``(cell, row, gate)``
  grouping then equals ``(cell, section, flood)``. Call
  :func:`aggregate_contributions`.
* Vertical walls
  (:func:`~imod.common.utilities.isg.profile1d.wall_contributions`) build
  :class:`PartialSums` directly with ``bottom = +inf`` and a
  ``fallback_bottom`` (the lowest wet wall foot), and are combined with
  :func:`merge`. Walls have no horizontal area, so they never set the
  bottom of a cell with a wet footprint.

Spatial chunks are combined with :func:`merge` and converted to the output
dataset with :func:`finalize`.
"""

import uuid
from typing import TYPE_CHECKING, NamedTuple

import dask.array
import numba
import numpy as np
import xarray as xr
from numpy.typing import NDArray

from imod.common.utilities.isg.forcing import (
    SIDE_DOWNSTREAM,
    Forcing,
    station_weights,
)
from imod.common.utilities.isg.validation import GridSpec
from imod.logging import logger

if TYPE_CHECKING:
    # profile1d imports this module at runtime.
    from imod.common.utilities.isg.profile1d import Samples


def _readonly_inf() -> NDArray[np.float64]:
    value = np.array(np.inf)
    value.flags.writeable = False
    return value


class PartialSums(NamedTuple):
    """
    Additive per-cell sums for a set of periods.

    Cells use the flat row-major index ``row * ncol + col`` into the target
    grid, with ``row``/``col`` following the order of the target grid's
    ``y``/``x`` coordinates.

    Parameters
    ----------
    cond: np.ndarray
        Shape ``(n_period, n_cell)``. Sum of wet conductance.
    stage_w: np.ndarray
        Shape ``(n_period, n_cell)``. Sum of conductance times stage.
    factor_w: np.ndarray
        Shape ``(n_period, n_cell)``. Sum of conductance times infiltration
        factor.
    bottom: np.ndarray
        Shape ``(n_cell,)``. Lowest level wet in any period; ``+inf`` if
        none.
    fallback_bottom: np.ndarray
        Shape ``(n_cell,)``, or a scalar array broadcast to it. Bottom used
        by :func:`finalize` only where ``bottom`` is not finite: the lowest
        wet wall foot. Defaults to ``+inf`` (none).
    """

    cond: NDArray[np.float64]
    stage_w: NDArray[np.float64]
    factor_w: NDArray[np.float64]
    bottom: NDArray[np.float64]
    fallback_bottom: NDArray[np.float64] = _readonly_inf()


class RowForcing(NamedTuple):
    """
    Per-period forcing rows referenced by :class:`Contributions`.

    Parameters
    ----------
    base: np.ndarray
        Shape ``(n_period, n_row)``. Level added to a contribution's level
        to obtain its absolute wetting level.
    stage: np.ndarray
        Shape ``(n_period, n_row)``.
    resistance: np.ndarray
        Shape ``(n_period, n_row)``. Strictly positive.
    factor: np.ndarray
        Shape ``(n_period, n_row)``. Infiltration factor.
    """

    base: NDArray[np.float64]
    stage: NDArray[np.float64]
    resistance: NDArray[np.float64]
    factor: NDArray[np.float64]


class Contributions(NamedTuple):
    """
    Static contributions to cells, each referencing a forcing row.

    Parameters
    ----------
    cell: np.ndarray
        Shape ``(n,)``, int64. Flat cell index, see :class:`PartialSums`.
    row: np.ndarray
        Shape ``(n,)``, int64. Index into the :class:`RowForcing` rows.
    level: np.ndarray
        Shape ``(n,)``. Wetting level relative to the row's ``base``.
    coef: np.ndarray
        Shape ``(n,)``. Conductance coefficient; a wet contribution adds
        ``coef / resistance``.
    gate: np.ndarray
        Shape ``(n,)``. The contribution can only be wet while
        ``stage > gate``; ``-inf`` for no gate. Must not be NaN.
    """

    cell: NDArray[np.int64]
    row: NDArray[np.int64]
    level: NDArray[np.float64]
    coef: NDArray[np.float64]
    gate: NDArray[np.float64]


def empty_sums(n_period: int, n_cell: int) -> PartialSums:
    """Partial sums without any contribution."""
    return PartialSums(
        cond=np.zeros((n_period, n_cell)),
        stage_w=np.zeros((n_period, n_cell)),
        factor_w=np.zeros((n_period, n_cell)),
        bottom=np.full(n_cell, np.inf),
        fallback_bottom=np.full(n_cell, np.inf),
    )


@numba.njit(cache=True)
def _group_prefix(
    ptr: NDArray[np.int64], coef: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Prefix sums restarting per group: ``out[i] = sum(coef[ptr[g]:i])``."""
    out = np.empty(coef.size + ptr.size - 1, dtype=np.float64)
    for g in range(ptr.size - 1):
        total = 0.0
        offset = g
        for i in range(ptr[g], ptr[g + 1]):
            out[i + offset] = total
            total += coef[i]
        out[ptr[g + 1] + offset] = total
    return out


@numba.njit(parallel=True, cache=True)
def _evaluate_groups(
    ptr: NDArray[np.int64],
    cell: NDArray[np.int64],
    row: NDArray[np.int64],
    gate: NDArray[np.float64],
    level: NDArray[np.float64],
    prefix: NDArray[np.float64],
    base: NDArray[np.float64],
    stage: NDArray[np.float64],
    resistance: NDArray[np.float64],
    factor: NDArray[np.float64],
    n_cell: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """
    Wet conductance, weighted stage/factor and lowest wet level per period.

    Group ``g`` owns sorted levels ``level[ptr[g]:ptr[g + 1]]`` and prefix
    sums ``prefix[ptr[g] + g : ptr[g + 1] + g + 1]``; ``cell``, ``row`` and
    ``gate`` are per group. For one group and period, the strict gate test
    ``stage > gate`` must pass before the wet threshold is applied. Sorted
    levels below ``stage - base`` form a prefix; the prefix sum gives their
    total coefficient in constant time after the binary search::

        sorted level:  z0      z1      z2      z3
                       |       |       |       |
        wet (< s-base): yes     yes     no      no
                                      ^
                                 threshold

        prefix:        P0------P1------P2------P3------P4
                       |<-- wet coefficients -->|
        conductance = (P2 - P0) / resistance
        bottom       = base + z0
    """
    n_period = stage.shape[0]
    n_group = ptr.size - 1
    cond = np.zeros((n_period, n_cell))
    stage_w = np.zeros((n_period, n_cell))
    factor_w = np.zeros((n_period, n_cell))
    bottom = np.full((n_period, n_cell), np.inf)
    for p in numba.prange(n_period):
        for g in range(n_group):
            r = row[g]
            s = stage[p, r]
            if not s > gate[g]:
                continue
            threshold = s - base[p, r]
            # Binary search: count of levels strictly below threshold.
            lo = ptr[g]
            hi = ptr[g + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if level[mid] < threshold:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == ptr[g]:
                continue
            c = (prefix[lo + g] - prefix[ptr[g] + g]) / resistance[p, r]
            k = cell[g]
            cond[p, k] += c
            stage_w[p, k] += c * s
            factor_w[p, k] += c * factor[p, r]
            z = base[p, r] + level[ptr[g]]
            if z < bottom[p, k]:
                bottom[p, k] = z
    return cond, stage_w, factor_w, bottom


def aggregate_contributions(
    contributions: Contributions, rows: RowForcing, n_cell: int
) -> PartialSums:
    """
    Aggregate contributions per cell and period.

    Parameters
    ----------
    contributions: Contributions
        Static contributions referencing rows of ``rows``.
    rows: RowForcing
        Per-period forcing rows, shape ``(n_period, n_row)``.
    n_cell: int
        Number of cells in the (flat) target grid.

    Returns
    -------
    PartialSums
    """
    n_period = rows.stage.shape[0]
    if contributions.cell.size == 0:
        return empty_sums(n_period, n_cell)
    order = np.lexsort(
        (contributions.level, contributions.gate, contributions.row, contributions.cell)
    )
    cell = contributions.cell[order]
    row = contributions.row[order]
    gate = contributions.gate[order]
    level = np.ascontiguousarray(contributions.level[order], dtype=np.float64)
    coef = np.ascontiguousarray(contributions.coef[order], dtype=np.float64)

    new = np.ones(cell.size, dtype=np.bool_)
    new[1:] = (cell[1:] != cell[:-1]) | (row[1:] != row[:-1]) | (gate[1:] != gate[:-1])
    start = np.flatnonzero(new)
    ptr = np.concatenate((start, [cell.size])).astype(np.int64)
    prefix = _group_prefix(ptr, coef)
    cond, stage_w, factor_w, bottom = _evaluate_groups(
        ptr,
        cell[start].astype(np.int64),
        row[start].astype(np.int64),
        gate[start].astype(np.float64),
        level,
        prefix,
        np.ascontiguousarray(rows.base, dtype=np.float64),
        np.ascontiguousarray(rows.stage, dtype=np.float64),
        np.ascontiguousarray(rows.resistance, dtype=np.float64),
        np.ascontiguousarray(rows.factor, dtype=np.float64),
        n_cell,
    )
    return PartialSums(
        cond=cond,
        stage_w=stage_w,
        factor_w=factor_w,
        bottom=bottom.min(axis=0, initial=np.inf),
        fallback_bottom=np.full(n_cell, np.inf),
    )


@numba.njit(parallel=True, cache=True)
def _evaluate_samples(
    cell: NDArray[np.int64],
    level: NDArray[np.float64],
    coef: NDArray[np.float64],
    lower: NDArray[np.int64],
    upper: NDArray[np.int64],
    t: NDArray[np.float64],
    base: NDArray[np.float64],
    stage: NDArray[np.float64],
    resistance: NDArray[np.float64],
    factor: NDArray[np.float64],
    n_cell: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """
    As :func:`_evaluate_groups`, but per sample with forcing interpolated
    between stations ``lower`` and ``upper`` with weight ``t``.

    The sample's position between its two forcing stations determines the
    linear interpolation weight ``t``. Its relative level is compared with
    the interpolated stage above the interpolated base::

        chainage:  station a        sample i                 station b
                   o----------------x--------------------------o
                   |<-- 1 - t ---->|<----------- t ---------->|

        stage_i = (1 - t) * stage_a + t * stage_b
        base_i  = (1 - t) * base_a  + t * base_b
        wet iff level_i < stage_i - base_i
        conductance = coef_i / interpolated_resistance
    """
    n_period = stage.shape[0]
    cond = np.zeros((n_period, n_cell))
    stage_w = np.zeros((n_period, n_cell))
    factor_w = np.zeros((n_period, n_cell))
    bottom = np.full((n_period, n_cell), np.inf)
    for p in numba.prange(n_period):
        for i in range(cell.size):
            a = lower[i]
            b = upper[i]
            w = t[i]
            s = (1.0 - w) * stage[p, a] + w * stage[p, b]
            z0 = (1.0 - w) * base[p, a] + w * base[p, b]
            if not level[i] < s - z0:
                continue
            r = (1.0 - w) * resistance[p, a] + w * resistance[p, b]
            c = coef[i] / r
            k = cell[i]
            cond[p, k] += c
            stage_w[p, k] += c * s
            factor_w[p, k] += c * ((1.0 - w) * factor[p, a] + w * factor[p, b])
            z = z0 + level[i]
            if z < bottom[p, k]:
                bottom[p, k] = z
    return cond, stage_w, factor_w, bottom


def sample_weights(
    samples: "Samples", forcing: Forcing
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Static station weights of footprint samples (downstream side)."""
    return station_weights(
        forcing,
        samples.seg,
        samples.chainage,
        np.full(samples.seg.size, SIDE_DOWNSTREAM, dtype=np.int64),
    )


def aggregate_periods(
    samples: "Samples",
    forcing: Forcing,
    n_cell: int,
    weights: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]
    | None = None,
) -> PartialSums:
    """
    Aggregate 1-D footprint samples per cell and period.

    Forcing is interpolated exactly at each sample's ``(segment, chainage)``;
    a sample exactly at a structure's chainage uses the downstream stage. A
    sample's wetting level is its interpolated BTML plus
    ``samples.level_rel``; it is wet if ``level_rel < stage - BTML``
    (strictly). Because forcing varies along the chainage, samples generally
    do not share forcing, so they are evaluated individually per period
    rather than through sorted groups and prefix sums.

    Parameters
    ----------
    samples: Samples
        Footprint samples from
        :func:`~imod.common.utilities.isg.profile1d.sample_1d_footprint`.
    forcing: Forcing
        Time-averaged forcing stations.
    n_cell: int
        Number of cells in the (flat) target grid.
    weights: tuple of np.ndarray, optional
        ``station_weights(forcing, samples.seg, samples.chainage, downstream)``
        for the samples, to reuse them over period chunks. Computed if
        omitted.

    Returns
    -------
    PartialSums
    """
    n_period = forcing.stage.shape[0]
    n = samples.cell.size
    if n == 0:
        return empty_sums(n_period, n_cell)
    if weights is None:
        weights = sample_weights(samples, forcing)
    lower, upper, t = weights
    cond, stage_w, factor_w, bottom = _evaluate_samples(
        np.ascontiguousarray(samples.cell, dtype=np.int64),
        np.ascontiguousarray(samples.level_rel, dtype=np.float64),
        np.ascontiguousarray(samples.area, dtype=np.float64),
        lower,
        upper,
        t,
        np.ascontiguousarray(forcing.bottom, dtype=np.float64),
        np.ascontiguousarray(forcing.stage, dtype=np.float64),
        np.ascontiguousarray(forcing.resistance, dtype=np.float64),
        np.ascontiguousarray(forcing.factor, dtype=np.float64),
        n_cell,
    )
    return PartialSums(
        cond=cond,
        stage_w=stage_w,
        factor_w=factor_w,
        bottom=bottom.min(axis=0, initial=np.inf),
        fallback_bottom=np.full(n_cell, np.inf),
    )


def merge(a: PartialSums, b: PartialSums) -> PartialSums:
    """
    Combine partial sums of the same periods and cells.

    Conductance and weighted sums add; the bottoms and fallback bottoms are
    elementwise minima.
    """
    return PartialSums(
        cond=a.cond + b.cond,
        stage_w=a.stage_w + b.stage_w,
        factor_w=a.factor_w + b.factor_w,
        bottom=np.minimum(a.bottom, b.bottom),
        fallback_bottom=np.minimum(a.fallback_bottom, b.fallback_bottom),
    )


@numba.njit(parallel=True, cache=True)
def _finalize_in_place(
    cond: NDArray[np.float64],
    stage: NDArray[np.float64],
    factor: NDArray[np.float64],
    bottom: NDArray[np.float64],
) -> int:
    """
    Turn weighted sums into means in place, NaN at dry cell-periods, and clip
    the stage up to ``bottom``. Returns the number of clipped cell-periods.
    """
    n_period, n_cell = cond.shape
    nclipped = 0
    for p in range(n_period):
        for k in numba.prange(n_cell):
            c = cond[p, k]
            if c > 0.0:
                s = stage[p, k] / c
                factor[p, k] = factor[p, k] / c
                if s < bottom[k]:
                    s = bottom[k]
                    nclipped += 1
                stage[p, k] = s
            else:
                cond[p, k] = np.nan
                stage[p, k] = np.nan
                factor[p, k] = np.nan
    return nclipped


def _lazy_grid(
    values: NDArray[np.float64],
    cells: NDArray[np.int64],
    grid: GridSpec,
    name: str,
) -> "dask.array.Array":
    """
    Lazy ``(n_period, nrow, ncol)`` array with ``values[p]`` at the flat
    ``cells`` and NaN elsewhere; one chunk (one grid) per period.
    """
    n_period = values.shape[0]
    n_grid = grid.nrow * grid.ncol

    def block(block_id: tuple[int, int, int]) -> NDArray[np.float64]:
        out = np.full(n_grid, np.nan)
        out[cells] = values[block_id[0]]
        return out.reshape(1, grid.nrow, grid.ncol)

    # An explicit unique name avoids tokenizing the arrays in the closure.
    return dask.array.map_blocks(
        block,
        dtype=np.float64,
        chunks=((1,) * n_period, (grid.nrow,), (grid.ncol,)),
        meta=np.empty((0, 0, 0), dtype=np.float64),
        name=f"rasterize_isg-{name}-{uuid.uuid4().hex}",
    )


def finalize(
    sums: PartialSums,
    grid: GridSpec,
    template: xr.DataArray,
    time: NDArray[np.datetime64],
    cells: NDArray[np.int64] | None = None,
) -> xr.Dataset:
    """
    Convert partial sums into the rasterized dataset.

    Stage and infiltration factor are the conductance-weighted means.
    Dry cell-periods (zero conductance) are NaN in all time-varying fields;
    cells never wet have a NaN bottom. A wet cell without a finite bottom
    (wet only through vertical walls) takes ``sums.fallback_bottom``; the
    number of such cells is logged. A weighted stage below the static
    bottom is clipped up to the bottom and the number of clipped wet
    cell-periods is logged.

    The ``cond``, ``stage_w`` and ``factor_w`` arrays of ``sums`` are
    converted in place into the output conductance, stage and infiltration
    factor; ``sums`` must not be used afterwards. The time-varying output
    variables are lazy dask arrays with one chunk per period, which expand
    these (compact) arrays to the full grid only when computed. The memory
    use of the dataset is therefore proportional to the number of cells in
    ``sums``, not to the number of grid cells times the number of periods.

    Parameters
    ----------
    sums: PartialSums
        Sums for all periods, for the cells ``cells`` (or all cells of
        ``grid`` if ``cells`` is None). ``cond``, ``stage_w`` and
        ``factor_w`` must be writable C-contiguous float64 arrays.
    grid: GridSpec
        Validated geometry of ``template``.
    template: xr.DataArray
        Target grid; its ``x``/``y`` coordinates and scalar coordinates (e.g.
        ``dx``, ``dy``) are preserved.
    time: np.ndarray
        Shape ``(n_period,)``. Period start times.
    cells: np.ndarray, optional
        Shape ``(n,)``, int64. Unique flat cell indices of the columns of
        ``sums``. Defaults to all cells of ``grid``.

    Returns
    -------
    xr.Dataset
        ``conductance``, ``stage`` and ``infiltration_factor`` with dims
        ``(time, y, x)``, backed by dask arrays; ``bottom_elevation`` with
        dims ``(y, x)``, backed by a NumPy array.

    Raises
    ------
    ValueError
        If a wet cell has neither a finite bottom nor a finite fallback
        bottom.
    """
    n_period, n_cell = sums.cond.shape
    if cells is None:
        cells = np.arange(n_cell, dtype=np.int64)
    cond = sums.cond
    stage = sums.stage_w
    factor = sums.factor_w
    wet_any = np.zeros(n_cell, dtype=np.bool_)
    for p in range(n_period):
        wet_any |= cond[p] > 0.0
    footprint = np.isfinite(sums.bottom)
    bottom = np.where(footprint, sums.bottom, sums.fallback_bottom)
    missing = wet_any & ~np.isfinite(bottom)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} wet cell(s) have no finite bottom elevation; "
            f"first flat cell index: {int(cells[np.flatnonzero(missing)[0]])}."
        )
    nfallback = int((wet_any & ~footprint).sum())
    if nfallback > 0:
        logger.info(
            f"Used the lowest wet wall foot as bottom elevation at {nfallback} "
            "wet cell(s) without a wet footprint."
        )
    bottom = np.where(wet_any, bottom, np.nan)
    nclipped = _finalize_in_place(cond, stage, factor, bottom)
    if nclipped > 0:
        logger.info(
            f"Clipped stage up to bottom elevation at {nclipped} wet cell-period(s)."
        )

    bottom_grid = np.full(grid.nrow * grid.ncol, np.nan)
    bottom_grid[cells] = bottom
    coords = {
        name: coord
        for name, coord in template.coords.items()
        if set(coord.dims) <= {"y", "x"}
    }
    dims3d = ("time", "y", "x")
    return xr.Dataset(
        {
            "conductance": (dims3d, _lazy_grid(cond, cells, grid, "conductance")),
            "stage": (dims3d, _lazy_grid(stage, cells, grid, "stage")),
            "infiltration_factor": (
                dims3d,
                _lazy_grid(factor, cells, grid, "infiltration_factor"),
            ),
            "bottom_elevation": (("y", "x"), bottom_grid.reshape(grid.nrow, grid.ncol)),
        },
        coords={**coords, "time": np.asarray(time, dtype="datetime64[ns]")},
    )
