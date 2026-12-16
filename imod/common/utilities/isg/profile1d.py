"""
1-D profile footprint sampling for the ISG rasterizer.

:func:`sample_1d_footprint` places square samples on a regular raster inside
every target grid cell and, for every segment whose 1-D cross-section covers a
sample, emits one *hit* with the sample's cell, forward-filled section, height
above the section minimum and slope-corrected area. The result feeds
:func:`imod.common.utilities.isg.aggregate.aggregate_periods`.

* The raster spacing is ``h = cellsize / ceil(cellsize / resolution)``, so
  that every cell holds ``n x n`` samples at sub-cell centres and no sample
  lies on a cell edge. The geometry is clipped to the grid: samples are only
  generated inside the grid, never clamped into edge cells.
* A sample is projected on the nearest edge of each segment. Segment ends are
  flat: a sample beyond the first or last vertex is not covered. A sample that
  projects onto an interior vertex lies on the outer side of that bend
  ("sharp-bend outer-side rule"); this keeps the side consistent for bends
  sharper than 90 degrees.
* Sections are forward-filled along a segment: a sample at chainage ``s``
  uses the last section at chainage ``<= s``, or the first section before
  any section. Profile height is linearly interpolated in across-profile
  distance and held constant beyond the outer profile points; the profile
  covers ``min(distance, 0) <= n <= max(distance, 0)``.
* Every covering segment contributes independently, including overlaps.

Vertical profile walls have no horizontal area, so sampling cannot represent
them. :func:`wall_contributions` adds their conductance analytically, like
iMOD5's ``ISG2GRIDGETPARAM``, to the cells the centerline runs through.
"""

import math
from typing import NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from imod.common.utilities.isg.aggregate import PartialSums
from imod.common.utilities.isg.forcing import (
    SIDE_DOWNSTREAM,
    Forcing,
    station_weights,
)
from imod.common.utilities.isg.network import PackedNetwork, Sections1D
from imod.common.utilities.isg.validation import GridSpec

#: Initial number of segment hits stored per sample. Samples covered by more
#: segments trigger a rerun of the chunk with a larger capacity; hits are
#: never truncated.
_INITIAL_MAX_HITS = 4
#: Candidate-search block size, in samples along each axis.
_BLOCK = 8
#: Approximate maximum number of samples processed per kernel call.
_CHUNK = 1_000_000
_TOLERANCE = 1.0e-9


class Samples(NamedTuple):
    """
    Covered footprint samples, one row per (sample, covering segment) hit.

    Parameters
    ----------
    cell: np.ndarray
        Shape ``(nhit,)``, int64. Flat row-major cell index
        ``row * ncol + col`` into the target grid, where ``row``/``col``
        follow the order of the target grid's ``y``/``x`` coordinates (row 0
        is the first ``y`` coordinate, whether ascending or descending).
    section: np.ndarray
        Shape ``(nhit,)``, int64. Index of the forward-filled section in
        :class:`~imod.common.utilities.isg.network.Sections1D`.
    level_rel: np.ndarray
        Shape ``(nhit,)``. Profile height above the section minimum.
    area: np.ndarray
        Shape ``(nhit,)``. Horizontal sample area times
        ``sqrt(1 + slope**2)``, with ``slope`` the cross-profile slope.
    seg: np.ndarray
        Shape ``(nhit,)``, int64. Segment index.
    chainage: np.ndarray
        Shape ``(nhit,)``. Distance along the segment of the projection.
    """

    cell: NDArray[np.int64]
    section: NDArray[np.int64]
    level_rel: NDArray[np.float64]
    area: NDArray[np.float64]
    seg: NDArray[np.int64]
    chainage: NDArray[np.float64]


class _Edges(NamedTuple):
    """Straight centerline edges with flat-end and bend-side flags."""

    x0: NDArray[np.float64]
    y0: NDArray[np.float64]
    dx: NDArray[np.float64]
    dy: NDArray[np.float64]
    length: NDArray[np.float64]
    s0: NDArray[np.float64]
    seg: NDArray[np.int64]
    first: NDArray[np.bool_]
    last: NDArray[np.bool_]
    # Outer side of the bend at the start/end vertex: +1 right, -1 left,
    # 0 for a segment end or a straight continuation.
    side_start: NDArray[np.float64]
    side_end: NDArray[np.float64]


class _Profiles(NamedTuple):
    """Sections sorted by (segment, chainage) with sorted profile points."""

    cs_ptr: NDArray[np.int64]  # (nseg + 1,)
    cs_index: NDArray[np.int64]  # (nsection,) original section index
    cs_s: NDArray[np.float64]  # (nsection,)
    cs_lo: NDArray[np.float64]  # (nsection,) min(distance, 0)
    cs_hi: NDArray[np.float64]  # (nsection,) max(distance, 0)
    pt_ptr: NDArray[np.int64]  # (nsection + 1,)
    distance: NDArray[np.float64]  # (npoint,)
    rel: NDArray[np.float64]  # (npoint,)
    wmax: NDArray[np.float64]  # (nseg,) maximum half-width


class _Window(NamedTuple):
    """Global sample index window, ``i`` eastwards and ``j`` southwards."""

    i0: int
    i1: int
    j0: int
    j1: int


def _build_edges(net: PackedNetwork) -> _Edges:
    """
    Split the segment centerlines into straight, non-degenerate edges.

    ``first``/``last`` mark the edges at the flat segment ends. At an interior
    vertex, the sign of the cross product of the two edge directions gives
    the outer side of the bend, stored as ``side_end`` of the incoming and
    ``side_start`` of the outgoing edge::

                            ^ edge 1
                           /
                          /         cross(d0, d1) > 0: left turn,
                         /          outer side on the right (+1)
        o-------------->o
        first   edge 0      outer side

    A right turn gives -1 and a straight continuation or a segment end 0.
    """
    geometry = net.geometry
    xy = geometry.xy
    nvertex = xy.shape[0]
    seg_of_vertex = np.repeat(
        np.arange(geometry.seg_offsets.size - 1, dtype=np.int64),
        np.diff(geometry.seg_offsets),
    )
    start = np.arange(nvertex - 1)
    keep = seg_of_vertex[start] == seg_of_vertex[start + 1]
    d = xy[start + 1] - xy[start]
    length = np.hypot(d[:, 0], d[:, 1])
    keep &= length > 0.0
    start = start[keep]
    d = d[keep]
    length = length[keep]
    seg = seg_of_vertex[start]

    first = np.ones(seg.size, dtype=np.bool_)
    last = np.ones(seg.size, dtype=np.bool_)
    first[1:] = seg[1:] != seg[:-1]
    last[:-1] = seg[1:] != seg[:-1]
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    # A left turn (cross > 0) has its outer side on the right (+1).
    side = np.where(seg[:-1] == seg[1:], np.sign(cross), 0.0)
    return _Edges(
        x0=np.ascontiguousarray(xy[start, 0]),
        y0=np.ascontiguousarray(xy[start, 1]),
        dx=np.ascontiguousarray(d[:, 0]),
        dy=np.ascontiguousarray(d[:, 1]),
        length=length,
        s0=geometry.vertex_chainage[start].astype(np.float64),
        seg=seg,
        first=first,
        last=last,
        side_start=np.concatenate(([0.0], side)),
        side_end=np.concatenate((side, [0.0])),
    )


def _build_profiles(net: PackedNetwork) -> _Profiles:
    r"""
    Sort the sections by ``(segment, chainage)`` and their profile points by
    distance. Levels become heights ``rel`` above the section minimum. The
    covered across-profile range ``[lo, hi]`` always includes the
    centerline ``n = 0``::

        rel
         ^
         |        o              o
         |         \            /
         |          o----------o
         +--+-----+--------------+---> distance
            0     d_0            d_last
            lo = 0               hi = d_last

    ``wmax`` is the largest half-width ``max(-lo, hi)`` of a segment's
    sections.
    """
    sections = net.sections
    if not isinstance(sections, Sections1D):
        raise ValueError("sample_1d_footprint requires 1-D cross-sections.")
    nseg = net.geometry.seg_offsets.size - 1
    nsection = sections.segment.size
    order = np.lexsort((sections.chainage, sections.segment)).astype(np.int64)
    rank = np.empty(nsection, dtype=np.int64)
    rank[order] = np.arange(nsection)

    counts = np.diff(sections.offsets)
    if np.any(counts == 0):
        raise ValueError("Every 1-D cross-section must have profile points.")
    owner = np.repeat(np.arange(nsection), counts)
    # lexsort is stable: equal distances (vertical walls) keep their order.
    point_order = np.lexsort((sections.distance, rank[owner]))
    distance = sections.distance[point_order]
    level = sections.level[point_order]
    pt_ptr = np.concatenate(([0], np.cumsum(counts[order]))).astype(np.int64)
    starts = pt_ptr[:-1]
    rel = level - np.repeat(np.minimum.reduceat(level, starts), counts[order])
    cs_lo = np.minimum(np.minimum.reduceat(distance, starts), 0.0)
    cs_hi = np.maximum(np.maximum.reduceat(distance, starts), 0.0)

    cs_seg = sections.segment[order]
    cs_ptr = np.searchsorted(cs_seg, np.arange(nseg + 1)).astype(np.int64)
    halfwidth = np.maximum(-cs_lo, cs_hi)
    wmax = np.zeros(nseg, dtype=np.float64)
    np.maximum.at(wmax, cs_seg, halfwidth)
    return _Profiles(
        cs_ptr=cs_ptr,
        cs_index=order,
        cs_s=sections.chainage[order].astype(np.float64),
        cs_lo=cs_lo,
        cs_hi=cs_hi,
        pt_ptr=pt_ptr,
        distance=distance,
        rel=rel,
        wmax=wmax,
    )


def _samples_per_cell(cellsize: float, resolution: float) -> int:
    """
    Number of samples ``n`` per cell along each axis: the smallest ``n`` with
    ``cellsize / n <= resolution``, tolerant to round-off. The samples sit at
    sub-cell centres with spacing ``h = cellsize / n``, so none lies on a
    cell edge; for ``n = 3``::

        +-----------------------+
        |   x       x       x   |
        |                       |
        |   x       x       x   |
        |                       |
        |   x       x       x   |
        +-----------------------+
        |h/2|<- h ->|
    """
    ratio = cellsize / resolution
    nearest = round(ratio)
    if nearest >= 1 and abs(ratio - nearest) <= 1.0e-9 * ratio:
        return int(nearest)
    return int(math.ceil(ratio))


def _window(grid: GridSpec, n: int, bbox: tuple[float, float, float, float]) -> _Window:
    """
    Sample index window of the half-open ``bbox`` clipped to the grid.

    Sample ``(i, j)`` lies at ``x = xmin + (i + 0.5) h`` and
    ``y = ymax - (j + 0.5) h``; the window ``[i0, i1) x [j0, j1)`` holds the
    samples with ``bxmin <= x < bxmax`` and ``bymin <= y < bymax``::

        (xmin, ymax)
          o---> i
          |   x     x     x     x     x
          v            +-----------+ bymax
          j   x     x  |  x     x  |  x
                       |           |
              x     x  |  x     x  |  x
                       +-----------+ bymin
              x     x     x     x     x
                     bxmin       bxmax

    Here ``i0 = 2`` and ``i1 = 4``.
    """
    bxmin, bymin, bxmax, bymax = bbox
    h = grid.cellsize / n
    ni = grid.ncol * n
    nj = grid.nrow * n
    # x = xmin + (i + 0.5) h in [bxmin, bxmax); y = ymax - (j + 0.5) h in
    # [bymin, bymax).
    i0 = math.ceil((bxmin - grid.xmin) / h - 0.5)
    i1 = math.ceil((bxmax - grid.xmin) / h - 0.5)
    j0 = math.floor((grid.ymax - bymax) / h - 0.5) + 1
    j1 = math.floor((grid.ymax - bymin) / h - 0.5) + 1
    return _Window(
        i0=min(max(i0, 0), ni),
        i1=min(max(i1, 0), ni),
        j0=min(max(j0, 0), nj),
        j1=min(max(j1, 0), nj),
    )


class FootprintGeometry(NamedTuple):
    """
    Static 1-D footprint geometry of a network on a grid, independent of the
    spatial chunk; see :func:`prepare_1d_footprint`.
    """

    edges: _Edges
    profiles: _Profiles
    n: int  # samples per cell along each axis
    h: float  # sample spacing
    # Conservative sample index range of every edge's reach box (one extra
    # sample on each side), ``i`` eastwards and ``j`` southwards.
    ilo: NDArray[np.float64]
    ihi: NDArray[np.float64]
    jlo: NDArray[np.float64]
    jhi: NDArray[np.float64]


def prepare_1d_footprint(
    net: PackedNetwork,
    grid: GridSpec,
    resolution: float,
    edges: _Edges | None = None,
    profiles: _Profiles | None = None,
) -> FootprintGeometry:
    """
    Build the chunk-independent footprint geometry once per network, for
    reuse by :func:`sample_1d_footprint` in every spatial chunk.

    Every edge gets a reach box: its bounding box grown by the maximum
    half-width ``wmax`` of its segment, converted to a sample index range
    with one extra sample on each side. No sample outside it can be
    covered by the edge::

        +----------------------------------+  -+-
        |                                  |   | wmax
        |     o======================o     |  -+-
        |                                  |   | wmax
        +----------------------------------+  -+-
        |<--->| wmax
    """
    if edges is None:
        edges = _build_edges(net)
    if profiles is None:
        profiles = _build_profiles(net)
    n = _samples_per_cell(grid.cellsize, resolution)
    h = grid.cellsize / n
    reach = profiles.wmax[edges.seg]
    x1 = edges.x0 + edges.dx
    y1 = edges.y0 + edges.dy
    xlo = np.minimum(edges.x0, x1) - reach
    xhi = np.maximum(edges.x0, x1) + reach
    ylo = np.minimum(edges.y0, y1) - reach
    yhi = np.maximum(edges.y0, y1) + reach
    return FootprintGeometry(
        edges=edges,
        profiles=profiles,
        n=n,
        h=h,
        ilo=np.floor((xlo - grid.xmin) / h - 0.5) - 1,
        ihi=np.ceil((xhi - grid.xmin) / h - 0.5) + 1,
        jlo=np.floor((grid.ymax - yhi) / h - 0.5) - 1,
        jhi=np.ceil((grid.ymax - ylo) / h - 0.5) + 1,
    )


def _candidate_blocks(
    geometry: FootprintGeometry,
    window: _Window,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """
    Blocks of ``_BLOCK x _BLOCK`` samples touched by an edge's reach box.

    Returns ``(block_i0, block_j0, e_ptr, e_idx)``: each block's first sample
    index and the CSR candidate edges per block, sorted by segment.

    The window is tiled by blocks of ``_BLOCK x _BLOCK`` samples. Below, the
    edge ``o==o`` with its reach box (dots) is a candidate of blocks ``B``
    and ``C`` only; blocks without any candidate edge are not returned::

        +--------+--------+--------+
        |        |  ......|....    |
        |   A    |B :  o==|==o:  C |
        |        |  :.....|...:    |
        +--------+--------+--------+
        |   D    |   E    |   F    |
        +--------+--------+--------+
    """
    edges = geometry.edges
    empty = np.zeros(0, dtype=np.int64)
    nbi = -(-(window.i1 - window.i0) // _BLOCK)
    nbj = -(-(window.j1 - window.j0) // _BLOCK)
    if nbi == 0 or nbj == 0 or edges.seg.size == 0:
        return empty, empty, np.zeros(1, dtype=np.int64), empty

    ilo, ihi = geometry.ilo, geometry.ihi
    jlo, jhi = geometry.jlo, geometry.jhi
    inside = (ihi >= window.i0) & (ilo < window.i1)
    inside &= (jhi >= window.j0) & (jlo < window.j1)
    candidate = np.flatnonzero(inside)
    if candidate.size == 0:
        return empty, empty, np.zeros(1, dtype=np.int64), empty
    ilo, ihi = ilo[candidate], ihi[candidate]
    jlo, jhi = jlo[candidate], jhi[candidate]
    bilo = np.clip((ilo - window.i0) // _BLOCK, 0, nbi - 1).astype(np.int64)
    bihi = np.clip((ihi - window.i0) // _BLOCK, -1, nbi - 1).astype(np.int64)
    bjlo = np.clip((jlo - window.j0) // _BLOCK, 0, nbj - 1).astype(np.int64)
    bjhi = np.clip((jhi - window.j0) // _BLOCK, -1, nbj - 1).astype(np.int64)
    ni = np.maximum(bihi - bilo + 1, 0)
    nj = np.maximum(bjhi - bjlo + 1, 0)
    count = ni * nj
    total = int(count.sum())
    if total == 0:
        return empty, empty, np.zeros(1, dtype=np.int64), empty

    owner = np.repeat(np.arange(candidate.size, dtype=np.int64), count)
    local = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(count) - count, count
    )
    bi = bilo[owner] + local % ni[owner]
    bj = bjlo[owner] + local // ni[owner]
    block = bj * nbi + bi
    edge = candidate[owner].astype(np.int64)
    order = np.lexsort((edges.seg[edge], block))
    block = block[order]
    e_idx = edge[order]
    used, start = np.unique(block, return_index=True)
    e_ptr = np.concatenate((start, [block.size])).astype(np.int64)
    block_i0 = window.i0 + (used % nbi) * _BLOCK
    block_j0 = window.j0 + (used // nbi) * _BLOCK
    return block_i0.astype(np.int64), block_j0.astype(np.int64), e_ptr, e_idx


@numba.njit(inline="always")
def _project(
    px: float, py: float, e: int, edges: _Edges
) -> tuple[float, float, float, bool]:
    r"""
    Project a point on edge ``e``: ``(distance, chainage, signed n, beyond)``.

    ``n`` is positive right of the centerline. ``beyond`` flags a projection
    clamped past a flat segment end. A projection clamped onto an interior
    vertex takes the outer side of the bend::

                     x P1  n < 0 (left)
                     :
        (x0, y0) o---+------------------>o (x0 + dx, y0 + dy)     x P2
                     :   travel direction
                     x P0  n > 0 (right)

    The position ``t`` along the edge (0 at the start, 1 at the end) is
    clamped to ``[0, 1]``. ``P2`` has ``t > 1``: it projects on the end
    vertex and, on the last edge of a segment, is beyond the flat end.

    For a bend sharper than 90 degrees the raw side differs between the two
    edges. Below, ``P`` lies outside the left turn at ``V``, but left of the
    line of edge ``e - 1``. Both edges clamp it onto ``V``, and the
    outer-side rule gives it ``n = +d`` on both::

          ^
           \  edge e
            \
             \        x P
        ------>V
        edge e-1
    """
    dx = edges.dx[e]
    dy = edges.dy[e]
    length = edges.length[e]
    t = ((px - edges.x0[e]) * dx + (py - edges.y0[e]) * dy) / (length * length)
    before = t < -_TOLERANCE
    after = t > 1.0 + _TOLERANCE
    beyond = (edges.first[e] and before) or (edges.last[e] and after)
    t = min(max(t, 0.0), 1.0)
    rx = px - (edges.x0[e] + t * dx)
    ry = py - (edges.y0[e] + t * dy)
    d = math.sqrt(rx * rx + ry * ry)
    s = edges.s0[e] + t * length
    n = -d if rx * dy - ry * dx < 0.0 else d
    if before and edges.side_start[e] != 0.0:
        n = edges.side_start[e] * d
    elif after and edges.side_end[e] != 0.0:
        n = edges.side_end[e] * d
    return d, s, n, beyond


@numba.njit(inline="always")
def _profile_at(
    k: int, s: float, n: float, profiles: _Profiles
) -> tuple[int, float, float]:
    r"""
    Forward-filled section of segment ``k`` at chainage ``s``, and the
    profile height and slope at signed distance ``n``.

    Returns ``(cs, rel, slope)`` with ``cs`` the sorted section position, or
    ``-1`` if ``n`` is not covered by the profile.

    Along the segment, the last section at chainage ``<= s`` applies, and
    the first section before any section::

        s:  0            s_a              s_b                  length
            o-------------+----------------+---------------------o
            |<--- a ----->|<----- a ------>|<-------- b -------->|

    Across the segment, the height is linearly interpolated between the
    profile points and held constant between them and ``n = 0`` (dots).
    ``n`` outside ``[lo, hi]`` is not covered. The slope is zero where the
    height is held constant::

        rel
         ^
         | ......o                       o
         |        \                     /
         |         x (n, rel)          /
         |          \                 /
         |           o---------------o
         +-+-----+-----------------------+---> n
           0     d_0                     d_last

        lo = min(d_0, 0) = 0, hi = max(d_last, 0) = d_last
    """
    a = profiles.cs_ptr[k]
    b = profiles.cs_ptr[k + 1]
    i = a
    for j in range(a + 1, b):
        if profiles.cs_s[j] <= s:
            i = j
        else:
            break
    lo = profiles.cs_lo[i]
    hi = profiles.cs_hi[i]
    tol = _TOLERANCE * (hi - lo) + _TOLERANCE
    if n < lo - tol or n > hi + tol:
        return -1, 0.0, 0.0
    p0 = profiles.pt_ptr[i]
    p1 = profiles.pt_ptr[i + 1]
    xp = profiles.distance
    fp = profiles.rel
    if n <= xp[p0]:
        return i, fp[p0], 0.0
    if n >= xp[p1 - 1]:
        return i, fp[p1 - 1], 0.0
    # Invariant: xp[lo] <= n < xp[hi], so the bracket has positive width.
    left = p0
    right = p1 - 1
    while right - left > 1:
        mid = (left + right) // 2
        if xp[mid] <= n:
            left = mid
        else:
            right = mid
    slope = (fp[right] - fp[left]) / (xp[right] - xp[left])
    return i, fp[left] + (n - xp[left]) * slope, slope


@numba.njit(parallel=True, cache=True)
def _sample_blocks(
    block_i0: NDArray[np.int64],
    block_j0: NDArray[np.int64],
    e_ptr: NDArray[np.int64],
    e_idx: NDArray[np.int64],
    edges: _Edges,
    profiles: _Profiles,
    i1: int,
    j1: int,
    xmin: float,
    ymax: float,
    h: float,
    maxhit: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """
    Collect up to ``maxhit`` covering-segment hits per sample.

    Sample ``p`` of block ``g`` is ``p = g * B * B + jj * B + ii`` with
    ``B = _BLOCK``. ``nhit`` holds the true hit count, which may exceed
    ``maxhit``; the caller must then rerun with a larger capacity.

    For every sample ``P`` and every segment among the block's candidate
    edges, only the nearest edge within the segment's ``wmax`` is
    projected (:func:`_project`); its profile (:func:`_profile_at`) decides
    whether the segment covers ``P``. Each covering segment adds one hit::

                        segment 1
            o--------------o--------------o
                           :
                           : d1
                           x P         P is hit by segments 1 and 2;
                           : d2        per segment, only the nearest
            o======o=======o======o    edge counts
                        segment 2
    """
    nblock = block_i0.size
    npb = _BLOCK * _BLOCK
    npoint = nblock * npb
    hcs = np.full((npoint, maxhit), -1, dtype=np.int64)
    hs = np.zeros((npoint, maxhit), dtype=np.float64)
    hrel = np.zeros((npoint, maxhit), dtype=np.float64)
    hslope = np.zeros((npoint, maxhit), dtype=np.float64)
    hseg = np.zeros((npoint, maxhit), dtype=np.int64)
    nhit = np.zeros(npoint, dtype=np.int64)
    for g in numba.prange(nblock):
        e_start = e_ptr[g]
        e_end = e_ptr[g + 1]
        for local in range(npb):
            i = block_i0[g] + local % _BLOCK
            j = block_j0[g] + local // _BLOCK
            if i >= i1 or j >= j1:
                continue
            p = g * npb + local
            px = xmin + (i + 0.5) * h
            py = ymax - (j + 0.5) * h
            m = 0
            current = -1
            bd = np.inf
            bs = 0.0
            bn = 0.0
            bbeyond = False
            for q in range(e_start, e_end + 1):
                # Sentinel -2 flushes the last segment after the final edge.
                k = edges.seg[e_idx[q]] if q < e_end else -2
                if k != current:
                    if current >= 0 and bd < np.inf and not bbeyond:
                        cs, rel, slope = _profile_at(current, bs, bn, profiles)
                        if cs >= 0:
                            if m < maxhit:
                                hcs[p, m] = cs
                                hs[p, m] = bs
                                hrel[p, m] = rel
                                hslope[p, m] = slope
                                hseg[p, m] = current
                            m += 1
                    current = k
                    bd = np.inf
                    bbeyond = False
                if q == e_end:
                    break
                e = e_idx[q]
                d, s, n, beyond = _project(px, py, e, edges)
                if d <= profiles.wmax[k] and d < bd:
                    bd = d
                    bs = s
                    bn = n
                    bbeyond = beyond
            nhit[p] = m
    return hcs, hs, hrel, hslope, hseg, nhit


def _empty_samples() -> Samples:
    return Samples(
        cell=np.zeros(0, dtype=np.int64),
        section=np.zeros(0, dtype=np.int64),
        level_rel=np.zeros(0, dtype=np.float64),
        area=np.zeros(0, dtype=np.float64),
        seg=np.zeros(0, dtype=np.int64),
        chainage=np.zeros(0, dtype=np.float64),
    )


def sample_1d_footprint(
    net: PackedNetwork,
    grid: GridSpec,
    resolution: float,
    bbox: tuple[float, float, float, float],
    geometry: FootprintGeometry | None = None,
) -> Samples:
    """
    Sample the 1-D profile footprint of every segment on the target grid.

    The area of a hit is the horizontal sample area ``h * h`` scaled to the
    area of the sloping profile surface above the sample, with ``slope`` the
    cross-profile slope at the sample::

                    /|
          surface /  |  slope * dn
                /    |
               +-----+
                 dn

        area = h * h * sqrt(1 + slope**2)

    Parameters
    ----------
    net: PackedNetwork
        Packed network with 1-D cross-sections.
    grid: GridSpec
        Validated target grid.
    resolution: float
        Maximum sample spacing. The actual spacing is
        ``cellsize / ceil(cellsize / resolution)`` so that samples tile every
        cell exactly.
    bbox: tuple of float
        ``(xmin, ymin, xmax, ymax)``. Only samples at positions ``(x, y)``
        with ``xmin <= x < xmax`` and ``ymin <= y < ymax`` are emitted, so
        adjacent boxes partition the samples without double counting.
    geometry: FootprintGeometry, optional
        Result of :func:`prepare_1d_footprint` for the same ``net``, ``grid``
        and ``resolution``, to avoid rebuilding it for every chunk. Built if
        omitted.

    Returns
    -------
    Samples
        One row per (sample, covering segment) hit. Samples are clipped to
        the grid; the cell index convention is described in
        :class:`Samples`.
    """
    if geometry is None:
        geometry = prepare_1d_footprint(net, grid, resolution)
    edges = geometry.edges
    profiles = geometry.profiles
    n = geometry.n
    h = geometry.h
    window = _window(grid, n, bbox)
    block_i0, block_j0, e_ptr, e_idx = _candidate_blocks(geometry, window)
    nblock = block_i0.size
    if nblock == 0:
        return _empty_samples()

    area = h * h
    per_chunk = max(1, _CHUNK // (_BLOCK * _BLOCK))
    maxhit = _INITIAL_MAX_HITS
    parts: list[Samples] = []
    for start in range(0, nblock, per_chunk):
        stop = min(start + per_chunk, nblock)
        chunk_e_ptr = e_ptr[start : stop + 1] - e_ptr[start]
        chunk_e_idx = e_idx[e_ptr[start] : e_ptr[stop]]
        while True:
            hcs, hs, hrel, hslope, hseg, nhit = _sample_blocks(
                block_i0[start:stop],
                block_j0[start:stop],
                chunk_e_ptr,
                chunk_e_idx,
                edges,
                profiles,
                window.i1,
                window.j1,
                grid.xmin,
                grid.ymax,
                h,
                maxhit,
            )
            most = int(nhit.max())
            if most <= maxhit:
                break
            # Grow the hit buffer and redo this chunk rather than truncate.
            maxhit = most

        valid = hcs >= 0
        point = np.broadcast_to(
            np.arange(hcs.shape[0], dtype=np.int64)[:, np.newaxis], valid.shape
        )[valid]
        block = start + point // (_BLOCK * _BLOCK)
        local = point % (_BLOCK * _BLOCK)
        i = block_i0[block] + local % _BLOCK
        j = block_j0[block] + local // _BLOCK
        col = i // n
        row = j // n
        if grid.x_descending:
            col = grid.ncol - 1 - col
        if not grid.y_descending:
            row = grid.nrow - 1 - row
        parts.append(
            Samples(
                cell=(row * grid.ncol + col).astype(np.int64),
                section=profiles.cs_index[hcs[valid]],
                level_rel=hrel[valid],
                area=area * np.sqrt(1.0 + hslope[valid] ** 2),
                seg=hseg[valid],
                chainage=hs[valid],
            )
        )
    return Samples(*(np.concatenate(field) for field in zip(*parts)))


class _Walls(NamedTuple):
    """Vertical profile walls in CSR per sorted section, and section spans."""

    ptr: NDArray[np.int64]  # (nsection + 1,)
    low: NDArray[np.float64]  # (nwall,) foot above the section minimum
    high: NDArray[np.float64]  # (nwall,) top above the section minimum
    span_start: NDArray[np.float64]  # (nsection,) forward-fill span
    span_end: NDArray[np.float64]  # (nsection,)
    has_wall: NDArray[np.bool_]  # (nseg,)


def _build_walls(net: PackedNetwork, profiles: _Profiles) -> _Walls:
    r"""
    Find walls: consecutive (sorted) profile points of one section with equal
    distance and different levels. A section holds from its chainage (the
    segment start for the first section) to the next section's chainage (the
    segment end for the last), as the footprint's forward fill::

        rel
         ^
         |  o                       o  high
         |   \                      |
         |    \                     |        wall: two consecutive points
         |     \                    o  low   with equal distance and
         |      \                  /         different levels
         |       o----------------o
         +-----------------------------------> distance

        chainage:  0          s_0           s_1                 length
                   o-----------+-------------+--------------------o
        span:      |<------ section 0 ------>|<--- section 1 ---->|
    """
    nsection = profiles.cs_s.size
    nseg = profiles.cs_ptr.size - 1
    owner = np.repeat(np.arange(nsection, dtype=np.int64), np.diff(profiles.pt_ptr))
    a = np.arange(profiles.distance.size - 1)
    b = a + 1
    is_wall = (
        (owner[a] == owner[b])
        & (profiles.distance[a] == profiles.distance[b])
        & (profiles.rel[a] != profiles.rel[b])
    )
    a = a[is_wall]
    b = b[is_wall]
    section = owner[a]
    ptr = np.searchsorted(section, np.arange(nsection + 1)).astype(np.int64)

    cs_seg = np.repeat(np.arange(nseg, dtype=np.int64), np.diff(profiles.cs_ptr))
    length = net.geometry.seg_length[cs_seg].astype(np.float64)
    first = np.zeros(nsection, dtype=np.bool_)
    last = np.zeros(nsection, dtype=np.bool_)
    first[profiles.cs_ptr[:-1][np.diff(profiles.cs_ptr) > 0]] = True
    last[profiles.cs_ptr[1:][np.diff(profiles.cs_ptr) > 0] - 1] = True
    s = np.clip(profiles.cs_s, 0.0, length)
    following = np.append(s[1:], 0.0)
    has_wall = np.zeros(nseg, dtype=np.bool_)
    has_wall[cs_seg[section]] = True
    return _Walls(
        ptr=ptr,
        low=np.minimum(profiles.rel[a], profiles.rel[b]),
        high=np.maximum(profiles.rel[a], profiles.rel[b]),
        span_start=np.where(first, 0.0, s),
        span_end=np.where(last, length, following),
        has_wall=has_wall,
    )


def _split_centerline(
    edges: _Edges, grid: GridSpec
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Cut edges at the grid lines: ``(edge, t0, t1)`` per piece, with ``t`` the
    position along the edge in ``[0, 1]``. Pieces of an edge are ordered and
    cover it entirely::

                   |            |            |
              -----+------------+------------+-----
                   |            |            |
              o====x============x=====o      |
            t = 0  |  t1        |  t2   t = 1
                   |            |            |
              -----+------------+------------+-----

        pieces: [0, t1], [t1, t2], [t2, 1]

    Cuts at both the vertical and the horizontal grid lines are collected,
    sorted along the edge, and zero-length pieces (e.g. at a cell corner)
    are dropped.
    """
    c = grid.cellsize
    x1 = edges.x0 + edges.dx
    y1 = edges.y0 + edges.dy
    nedge = edges.seg.size
    edge_ids = [np.arange(nedge, dtype=np.int64)] * 2
    ts = [np.zeros(nedge), np.ones(nedge)]
    for origin, sign, nline, lo, hi, p0, dp in (
        (
            grid.xmin,
            1.0,
            grid.ncol,
            np.minimum(edges.x0, x1),
            np.maximum(edges.x0, x1),
            edges.x0,
            edges.dx,
        ),
        (
            grid.ymax,
            -1.0,
            grid.nrow,
            np.minimum(edges.y0, y1),
            np.maximum(edges.y0, y1),
            edges.y0,
            edges.dy,
        ),
    ):
        # Grid line k lies at origin + sign * k * c, for k in [0, nline].
        if sign > 0:
            klo = np.ceil((lo - origin) / c)
            khi = np.floor((hi - origin) / c)
        else:
            klo = np.ceil((origin - hi) / c)
            khi = np.floor((origin - lo) / c)
        klo = np.maximum(klo, 0.0).astype(np.int64)
        khi = np.minimum(khi, nline).astype(np.int64)
        count = np.where(dp != 0.0, np.maximum(khi - klo + 1, 0), 0)
        edge = np.repeat(np.arange(nedge, dtype=np.int64), count)
        local = np.arange(edge.size, dtype=np.int64) - np.repeat(
            np.cumsum(count) - count, count
        )
        k = klo[edge] + local
        position = origin + sign * k * c
        edge_ids.append(edge)
        ts.append(np.clip((position - p0[edge]) / dp[edge], 0.0, 1.0))
    edge = np.concatenate(edge_ids)
    t = np.concatenate(ts)
    order = np.lexsort((t, edge))
    edge = edge[order]
    t = t[order]
    keep = (edge[1:] == edge[:-1]) & (t[1:] > t[:-1])
    return edge[:-1][keep], t[:-1][keep], t[1:][keep]


@numba.njit(cache=True)
def _wall_overlaps(
    piece_seg: NDArray[np.int64],
    piece_a: NDArray[np.float64],
    piece_b: NDArray[np.float64],
    cs_ptr: NDArray[np.int64],
    span_start: NDArray[np.float64],
    span_end: NDArray[np.float64],
    wall_ptr: NDArray[np.int64],
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]
]:
    """
    Overlaps of centerline pieces ``[a, b)`` with the spans of their
    segment's walls: ``(piece, wall, lo, hi)`` per overlap::

        chainage  ------------------------------------------------->
        piece           a========================b
        span 0    |--------------------|
        span 1                         |--------------------------|
        overlap         lo==========hi
        overlap                        lo=========hi

    Every overlap is repeated for each wall of the span's section.
    """
    count = 0
    for i in range(piece_seg.size):
        k = piece_seg[i]
        for j in range(cs_ptr[k], cs_ptr[k + 1]):
            if span_start[j] < piece_b[i] and span_end[j] > piece_a[i]:
                count += wall_ptr[j + 1] - wall_ptr[j]
    piece = np.empty(count, dtype=np.int64)
    wall = np.empty(count, dtype=np.int64)
    lo = np.empty(count, dtype=np.float64)
    hi = np.empty(count, dtype=np.float64)
    m = 0
    for i in range(piece_seg.size):
        k = piece_seg[i]
        for j in range(cs_ptr[k], cs_ptr[k + 1]):
            if span_start[j] < piece_b[i] and span_end[j] > piece_a[i]:
                start = max(span_start[j], piece_a[i])
                end = min(span_end[j], piece_b[i])
                for w in range(wall_ptr[j], wall_ptr[j + 1]):
                    piece[m] = i
                    wall[m] = w
                    lo[m] = start
                    hi[m] = end
                    m += 1
    return piece, wall, lo, hi


def wall_contributions(
    net: PackedNetwork,
    forcing: Forcing,
    grid: GridSpec,
    bbox: tuple[float, float, float, float] | None = None,
) -> PartialSums:
    """
    Conductance of the vertical walls of 1-D profiles, on centerline cells.

    A wall is a pair of consecutive profile points (sorted by distance, as
    for the footprint) with exactly equal distance and different levels;
    ``low``/``high`` are its foot and top above the section minimum. Walls
    are forward-filled along the segment like sections. The centerline is
    cut at grid cell edges and clipped to the grid. For every overlap of a
    wall's span with a centerline piece of length ``L``, the forcing is
    taken at the overlap's midpoint chainage (downstream side at a
    structure) and the overlap adds::

        h = clip(stage - BTML - low, 0, high - low)
        conductance = L * h / resistance

    to the cell holding the piece, with the conductance-weighted stage and
    infiltration factor. ``h`` is zero at ``stage == BTML + low`` (strict
    wetness, as the footprint)::

                              o  BTML + high
                              |
                stage ~~~~~~~~|~~~~~~~~~~  -+-
                              |             | h
                              o  BTML + low -+-

    A wall fully below the stage has ``h = high - low``, one above it
    ``h = 0``.

    Walls have no horizontal area and do not set ``bottom`` (all ``+inf``).
    ``fallback_bottom`` is the lowest ``BTML + low`` of a wall overlap wet in
    any period; :func:`~imod.common.utilities.isg.aggregate.finalize` uses it
    only for cells without a wet footprint.

    Parameters
    ----------
    net: PackedNetwork
        Packed network with 1-D cross-sections.
    forcing: Forcing
        Time-averaged forcing stations.
    grid: GridSpec
        Validated target grid.
    bbox: tuple of float, optional
        ``(xmin, ymin, xmax, ymax)``. Only pieces with midpoint ``(x, y)``
        with ``xmin <= x < xmax`` and ``ymin <= y < ymax`` contribute, so
        adjacent boxes partition the pieces. Default: the whole grid.

    Returns
    -------
    PartialSums
        For all ``grid.nrow * grid.ncol`` cells and the periods of
        ``forcing``.
    """
    n_period = forcing.stage.shape[0]
    n_cell = grid.nrow * grid.ncol
    cells, compact = wall_sums_compact(net, forcing, grid, bbox)
    sums = PartialSums(
        cond=np.zeros((n_period, n_cell)),
        stage_w=np.zeros((n_period, n_cell)),
        factor_w=np.zeros((n_period, n_cell)),
        bottom=np.full(n_cell, np.inf),
        fallback_bottom=np.full(n_cell, np.inf),
    )
    sums.cond[:, cells] = compact.cond
    sums.stage_w[:, cells] = compact.stage_w
    sums.factor_w[:, cells] = compact.factor_w
    sums.fallback_bottom[cells] = compact.fallback_bottom
    return sums


class WallPieces(NamedTuple):
    """
    Static wall overlaps of a network on a grid, see :func:`prepare_walls`.
    """

    cells: NDArray[np.int64]  # (ncell,) sorted unique flat cell indices
    cell: NDArray[np.int64]  # (noverlap,) index into ``cells``
    length: NDArray[np.float64]  # (noverlap,) overlap length
    low: NDArray[np.float64]  # (noverlap,) wall foot above section minimum
    height: NDArray[np.float64]  # (noverlap,) wall height
    lower: NDArray[np.int64]  # (noverlap,) station weights at the midpoint
    upper: NDArray[np.int64]
    t: NDArray[np.float64]


def prepare_walls(
    net: PackedNetwork,
    forcing: Forcing,
    grid: GridSpec,
    bbox: tuple[float, float, float, float] | None = None,
    edges: _Edges | None = None,
    profiles: _Profiles | None = None,
) -> WallPieces:
    """
    Find the wall overlaps of :func:`wall_contributions` and their station
    weights once; they do not depend on the period.

    Only the chainage stations of ``forcing`` are used, so any period slice
    of the same forcing gives the same result. ``edges`` and ``profiles``
    may be passed to reuse them.
    """
    no_int = np.zeros(0, dtype=np.int64)
    no_float = np.zeros(0, dtype=np.float64)
    empty = WallPieces(
        no_int, no_int, no_float, no_float, no_float, no_int, no_int, no_float
    )
    if profiles is None:
        profiles = _build_profiles(net)
    walls = _build_walls(net, profiles)
    if edges is None:
        edges = _build_edges(net)
    edges = _Edges._make(field[walls.has_wall[edges.seg]] for field in edges)
    if edges.seg.size == 0:
        return empty

    edge, t0, t1 = _split_centerline(edges, grid)
    tm = 0.5 * (t0 + t1)
    xm = edges.x0[edge] + tm * edges.dx[edge]
    ym = edges.y0[edge] + tm * edges.dy[edge]
    col = np.floor((xm - grid.xmin) / grid.cellsize).astype(np.int64)
    row = np.floor((grid.ymax - ym) / grid.cellsize).astype(np.int64)
    inside = (col >= 0) & (col < grid.ncol) & (row >= 0) & (row < grid.nrow)
    if bbox is not None:
        bxmin, bymin, bxmax, bymax = bbox
        inside &= (xm >= bxmin) & (xm < bxmax) & (ym >= bymin) & (ym < bymax)
    edge = edge[inside]
    col = col[inside]
    row = row[inside]
    if grid.x_descending:
        col = grid.ncol - 1 - col
    if not grid.y_descending:
        row = grid.nrow - 1 - row
    piece_seg = edges.seg[edge]
    piece_a = edges.s0[edge] + t0[inside] * edges.length[edge]
    piece_b = edges.s0[edge] + t1[inside] * edges.length[edge]

    piece, wall, lo, hi = _wall_overlaps(
        piece_seg,
        piece_a,
        piece_b,
        profiles.cs_ptr,
        walls.span_start,
        walls.span_end,
        walls.ptr,
    )
    if piece.size == 0:
        return empty
    cells, cell = np.unique((row * grid.ncol + col)[piece], return_inverse=True)
    low = walls.low[wall]
    lower, upper, t = station_weights(
        forcing,
        piece_seg[piece],
        0.5 * (lo + hi),
        np.full(piece.size, SIDE_DOWNSTREAM, dtype=np.int64),
    )
    return WallPieces(
        cells=cells.astype(np.int64),
        cell=cell.reshape(-1).astype(np.int64),
        length=hi - lo,
        low=low,
        height=walls.high[wall] - low,
        lower=lower,
        upper=upper,
        t=t,
    )


def wall_sums(pieces: WallPieces, forcing: Forcing) -> PartialSums:
    """
    Wall sums for the cells ``pieces.cells`` and the periods of ``forcing``.
    """
    n_period = forcing.stage.shape[0]
    n_cell = pieces.cells.size
    sums = PartialSums(
        cond=np.zeros((n_period, n_cell)),
        stage_w=np.zeros((n_period, n_cell)),
        factor_w=np.zeros((n_period, n_cell)),
        bottom=np.full(n_cell, np.inf),
        fallback_bottom=np.full(n_cell, np.inf),
    )
    if n_cell == 0:
        return sums
    cell = pieces.cell
    lower = pieces.lower
    upper = pieces.upper
    t = pieces.t
    w0 = 1.0 - t
    low = pieces.low
    foot = np.full(cell.size, np.inf)
    # One pass per period keeps memory proportional to the number of overlaps.
    for p in range(n_period):
        stage = w0 * forcing.stage[p, lower] + t * forcing.stage[p, upper]
        btml = w0 * forcing.bottom[p, lower] + t * forcing.bottom[p, upper]
        resistance = (
            w0 * forcing.resistance[p, lower] + t * forcing.resistance[p, upper]
        )
        factor = w0 * forcing.factor[p, lower] + t * forcing.factor[p, upper]
        wet_height = np.clip(stage - btml - low, 0.0, pieces.height)
        cond = pieces.length * wet_height / resistance
        sums.cond[p] = np.bincount(cell, cond, n_cell)
        sums.stage_w[p] = np.bincount(cell, cond * stage, n_cell)
        sums.factor_w[p] = np.bincount(cell, cond * factor, n_cell)
        foot = np.where(wet_height > 0.0, np.minimum(foot, btml + low), foot)
    np.minimum.at(sums.fallback_bottom, cell, foot)
    return sums


def wall_sums_compact(
    net: PackedNetwork,
    forcing: Forcing,
    grid: GridSpec,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[NDArray[np.int64], PartialSums]:
    """
    As :func:`wall_contributions`, but only for the cells with a wall piece.

    Returns
    -------
    cells: np.ndarray
        Sorted unique flat cell indices, shape ``(n,)``.
    sums: PartialSums
        Sums for these ``n`` cells, in the order of ``cells``.
    """
    pieces = prepare_walls(net, forcing, grid, bbox)
    return pieces.cells, wall_sums(pieces, forcing)
