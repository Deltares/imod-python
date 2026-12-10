"""
1-D profile footprint sampling for the ISG rasterizer.

:func:`sample_1d_footprint` places square samples on a regular raster inside
every target grid cell and, for every segment whose 1-D cross-section covers a
sample, emits one *hit* with the sample's cell, forward-filled section, height
above the section minimum and slope-corrected area. The result feeds
:func:`imod.common.utilities.isg.aggregate.aggregate_periods`.

Sampling rules (following the spike in ``spike_isg_wetted.py``):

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
"""

import math
from typing import NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from imod.common.utilities.isg.network import PackedNetwork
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
        :class:`~imod.common.utilities.isg.network.SectionData`.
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
    sections = net.sections
    if sections.profile_kind != "1d":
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
    ratio = cellsize / resolution
    nearest = round(ratio)
    if nearest >= 1 and abs(ratio - nearest) <= 1.0e-9 * ratio:
        return int(nearest)
    return int(math.ceil(ratio))


def _window(grid: GridSpec, n: int, bbox: tuple[float, float, float, float]) -> _Window:
    """Sample index window of the half-open ``bbox`` clipped to the grid."""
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


def _candidate_blocks(
    edges: _Edges,
    wmax: NDArray[np.float64],
    grid: GridSpec,
    h: float,
    window: _Window,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """
    Blocks of ``_BLOCK x _BLOCK`` samples touched by an edge's reach box.

    Returns ``(block_i0, block_j0, e_ptr, e_idx)``: each block's first sample
    index and the CSR candidate edges per block, sorted by segment.
    """
    empty = np.zeros(0, dtype=np.int64)
    nbi = -(-(window.i1 - window.i0) // _BLOCK)
    nbj = -(-(window.j1 - window.j0) // _BLOCK)
    if nbi == 0 or nbj == 0 or edges.seg.size == 0:
        return empty, empty, np.zeros(1, dtype=np.int64), empty

    reach = wmax[edges.seg]
    x1 = edges.x0 + edges.dx
    y1 = edges.y0 + edges.dy
    xlo = np.minimum(edges.x0, x1) - reach
    xhi = np.maximum(edges.x0, x1) + reach
    ylo = np.minimum(edges.y0, y1) - reach
    yhi = np.maximum(edges.y0, y1) + reach
    # Conservative sample index ranges (one extra sample on each side).
    ilo = np.floor((xlo - grid.xmin) / h - 0.5) - 1
    ihi = np.ceil((xhi - grid.xmin) / h - 0.5) + 1
    jlo = np.floor((grid.ymax - yhi) / h - 0.5) - 1
    jhi = np.ceil((grid.ymax - ylo) / h - 0.5) + 1
    bilo = np.clip((ilo - window.i0) // _BLOCK, 0, nbi - 1).astype(np.int64)
    bihi = np.clip((ihi - window.i0) // _BLOCK, -1, nbi - 1).astype(np.int64)
    bjlo = np.clip((jlo - window.j0) // _BLOCK, 0, nbj - 1).astype(np.int64)
    bjhi = np.clip((jhi - window.j0) // _BLOCK, -1, nbj - 1).astype(np.int64)
    inside = (ihi >= window.i0) & (ilo < window.i1)
    inside &= (jhi >= window.j0) & (jlo < window.j1)
    ni = np.where(inside, np.maximum(bihi - bilo + 1, 0), 0)
    nj = np.where(inside, np.maximum(bjhi - bjlo + 1, 0), 0)
    count = ni * nj
    total = int(count.sum())
    if total == 0:
        return empty, empty, np.zeros(1, dtype=np.int64), empty

    edge = np.repeat(np.arange(edges.seg.size, dtype=np.int64), count)
    local = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(count) - count, count
    )
    bi = bilo[edge] + local % ni[edge]
    bj = bjlo[edge] + local // ni[edge]
    block = bj * nbi + bi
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
    """
    Project a point on edge ``e``: ``(distance, chainage, signed n, beyond)``.

    ``n`` is positive right of the centerline. ``beyond`` flags a projection
    clamped past a flat segment end. A projection clamped onto an interior
    vertex takes the outer side of the bend.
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
    """
    Forward-filled section of segment ``k`` at chainage ``s``, and the
    profile height and slope at signed distance ``n``.

    Returns ``(cs, rel, slope)`` with ``cs`` the sorted section position, or
    ``-1`` if ``n`` is not covered by the profile.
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
) -> Samples:
    """
    Sample the 1-D profile footprint of every segment on the target grid.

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

    Returns
    -------
    Samples
        One row per (sample, covering segment) hit. Samples are clipped to
        the grid; the cell index convention is described in
        :class:`Samples`.
    """
    edges = _build_edges(net)
    profiles = _build_profiles(net)
    n = _samples_per_cell(grid.cellsize, resolution)
    h = grid.cellsize / n
    window = _window(grid, n, bbox)
    block_i0, block_j0, e_ptr, e_idx = _candidate_blocks(
        edges, profiles.wmax, grid, h, window
    )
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
