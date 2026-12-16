"""
Time-averaging and chainage interpolation for ISG river forcing.

:func:`time_average_stepwise` collapses a calculation point's or structure's
stepwise (piecewise-constant) ``ISD2``/``IST2`` series into a duration-weighted
mean per requested period. :func:`build_forcing` applies this to every
calculation point and structure in a :class:`~imod.common.utilities.isg.network.PackedNetwork`
and assembles the per-segment chainage stations used for linear interpolation.
:func:`interpolate_forcing` evaluates stage, bottom, resistance and
infiltration factor at arbitrary ``(segment, chainage)`` sample points,
vectorized over the sample points.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from imod.common.utilities.isg.network import PackedNetwork

#: ``side`` value selecting the upstream (before) station at a structure's
#: duplicated chainage.
SIDE_UPSTREAM = 0
#: ``side`` value selecting the downstream (after) station at a structure's
#: duplicated chainage.
SIDE_DOWNSTREAM = 1


def time_average_stepwise(
    series_times: NDArray[np.datetime64],
    values: NDArray[np.float64],
    edges: NDArray[np.datetime64],
) -> NDArray[np.float64]:
    """
    Duration-weighted mean of a stepwise series over half-open periods.

    ``series_times[i]`` is the time of record ``i``; ``values[i]`` is held
    constant from ``series_times[i]`` until ``series_times[i + 1]`` (or
    indefinitely, for the last record). The first record is extended
    backwards before ``series_times[0]``. ``edges`` are the period
    boundaries; period ``i`` is the half-open interval
    ``[edges[i], edges[i + 1])``.

    Each period mean weights every step by the duration that overlaps the
    period. Here the period starts during record 0's step and ends during
    record 1's step::

        time --->  s0          e0          s1          e1          s2
        value:     |--- v0 ----|----------- v1 --------|--- v2 ---->
                               |<-- period i -->|
                               [e0, e1)

        mean_i = sum(value_j * overlap_duration_j) / (e1 - e0)

    The first step extends left of ``s0`` and the last extends right of
    ``s2`` when a period reaches beyond the recorded times.

    Parameters
    ----------
    series_times: np.ndarray
        Shape ``(nrecord,)``, dtype datetime64. Strictly increasing record
        times.
    values: np.ndarray
        Shape ``(nrecord,)``. Value held from each record time onward.
    edges: np.ndarray
        Shape ``(nperiod + 1,)``, dtype datetime64. Strictly increasing
        period boundaries.

    Returns
    -------
    np.ndarray
        Shape ``(nperiod,)``. Duration-weighted mean value per period.
    """
    series_times = np.asarray(series_times, dtype="datetime64[ns]")
    edges = np.asarray(edges, dtype="datetime64[ns]")
    values = np.asarray(values, dtype=np.float64)

    # Work in float seconds relative to the first edge: datetime64[ns] as
    # raw int64 nanoseconds since the epoch loses precision in float64.
    reference = edges[0]
    t = (series_times - reference) / np.timedelta64(1, "s")
    e = (edges - reference) / np.timedelta64(1, "s")

    dt = np.diff(t)
    # Cumulative integral of the stepwise function at each record time.
    cumulative = np.concatenate(([0.0], np.cumsum(values[:-1] * dt)))
    integral = np.interp(e, t, cumulative)

    before = e < t[0]
    after = e > t[-1]
    integral[before] = values[0] * (e[before] - t[0])
    integral[after] = cumulative[-1] + values[-1] * (e[after] - t[-1])

    durations = np.diff(e)
    return np.diff(integral) / durations


class Forcing(NamedTuple):
    """
    Time-averaged forcing stations, interpolable along each segment's
    chainage.

    A structure contributes two stations at the same chainage: an upstream
    (``side=0``) and a downstream (``side=1``) station, preserving the stage
    discontinuity there. Bottom, resistance and factor at a structure are
    interpolated from calculation points and are identical on both stations.
    A calculation point at a structure's chainage gives no station of its
    own: the structure's stations take its bottom, resistance and factor
    (the interpolation at its chainage) and replace its stage.

    Parameters
    ----------
    chainage: np.ndarray
        Shape ``(nstation,)``. Distance along the owning segment, segments
        concatenated in order and stations sorted by chainage within a
        segment.
    stage: np.ndarray
        Shape ``(nperiod, nstation)``. Time-averaged water level.
    bottom: np.ndarray
        Shape ``(nperiod, nstation)``. Time-averaged bottom level.
    resistance: np.ndarray
        Shape ``(nperiod, nstation)``. Time-averaged riverbed resistance.
    factor: np.ndarray
        Shape ``(nperiod, nstation)``. Time-averaged infiltration factor.
    seg_offsets: np.ndarray
        Shape ``(nseg + 1,)``, dtype int64. Segment ``k`` owns stations
        ``chainage[seg_offsets[k]:seg_offsets[k + 1]]`` (and the matching
        columns of ``stage``, ``bottom``, ``resistance`` and ``factor``).
    """

    chainage: NDArray[np.float64]
    stage: NDArray[np.float64]
    bottom: NDArray[np.float64]
    resistance: NDArray[np.float64]
    factor: NDArray[np.float64]
    seg_offsets: NDArray[np.int64]


def _average_all(
    time: NDArray[np.datetime64],
    offsets: NDArray[np.int64],
    values: NDArray[np.float64],
    edges: NDArray[np.datetime64],
) -> NDArray[np.float64]:
    """Time-average one property for every point delimited by ``offsets``."""
    n = offsets.size - 1
    nperiod = edges.size - 1
    out = np.empty((nperiod, n), dtype=np.float64)
    for i in range(n):
        start, stop = offsets[i], offsets[i + 1]
        out[:, i] = time_average_stepwise(time[start:stop], values[start:stop], edges)
    return out


def _interp_rows(
    x: NDArray[np.float64], xp: NDArray[np.float64], fp: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Linear interpolation of multi-row ``fp`` at query points ``x``.

    ``xp`` must be strictly increasing (no duplicates). Holds the first or
    last station's value constant for queries outside ``[xp[0], xp[-1]]``.

    For each query, interpolate between its bracketing stations. Queries
    outside the station range use the nearest endpoint value::

        station:    xp0             xp1             xp2
        value:      fp0-------------fp1-------------fp2
        query:   x_left           x_inside              x_right
        result:  fp0              interpolate           fp2

    Parameters
    ----------
    x: np.ndarray
        Shape ``(npoint,)``. Query chainages.
    xp: np.ndarray
        Shape ``(nstation,)``. Station chainages, strictly increasing.
    fp: np.ndarray
        Shape ``(nperiod, nstation)``. Station values per period.

    Returns
    -------
    np.ndarray
        Shape ``(nperiod, npoint)``.

    """
    if xp.size == 1:
        return np.broadcast_to(fp[:, [0]], (fp.shape[0], x.size))

    x_clipped = np.clip(x, xp[0], xp[-1])
    idx = np.searchsorted(xp, x_clipped, side="right") - 1
    idx = np.clip(idx, 0, xp.size - 2)
    x0 = xp[idx]
    x1 = xp[idx + 1]
    span = x1 - x0
    t = np.where(span > 0, (x_clipped - x0) / np.where(span > 0, span, 1.0), 0.0)
    f0 = fp[:, idx]
    f1 = fp[:, idx + 1]
    return f0 + t[np.newaxis, :] * (f1 - f0)


def build_forcing(net: PackedNetwork, edges: NDArray[np.datetime64]) -> Forcing:
    """
    Time-average and assemble per-segment chainage stations.

    Ordinary calculation points each produce one station. A structure
    produces two stations at the same chainage; its non-stage properties
    come from interpolating the calculation points and are shared by both
    sides. If the structure coincides with a calculation point, that point's
    stage is replaced by the two structure stages::

        chainage --->  CP0         CP1 / structure          CP2
        stations:      CP0         S_up  S_down             CP2
        stage:         ...         H_up  H_down             ...
        other fields:  ...         interpolated, shared     ...

    Parameters
    ----------
    net: PackedNetwork
        Validated, packed ISG network.
    edges: np.ndarray
        Shape ``(nperiod + 1,)``, dtype datetime64. Strictly increasing
        period boundaries, e.g. from :func:`~imod.common.utilities.isg.validation.validate_times`.

    Returns
    -------
    Forcing

    Raises
    ------
    ValueError
        If a structure's segment has no calculation points to interpolate
        its bottom, resistance and infiltration factor from.
    """
    edges = np.asarray(edges, dtype="datetime64[ns]")
    cp = net.calc_points
    st = net.structures
    nseg = net.geometry.seg_offsets.size - 1

    cp_stage = _average_all(cp.time, cp.offsets, cp.stage, edges)
    cp_bottom = _average_all(cp.time, cp.offsets, cp.bottom, edges)
    cp_resistance = _average_all(cp.time, cp.offsets, cp.resistance, edges)
    cp_factor = _average_all(cp.time, cp.offsets, cp.factor, edges)

    st_stage_up = _average_all(st.time, st.offsets, st.stage_up, edges)
    st_stage_down = _average_all(st.time, st.offsets, st.stage_down, edges)

    station_chainage: list[float] = []
    station_stage: list[NDArray[np.float64]] = []
    station_bottom: list[NDArray[np.float64]] = []
    station_resistance: list[NDArray[np.float64]] = []
    station_factor: list[NDArray[np.float64]] = []
    seg_offsets = np.zeros(nseg + 1, dtype=np.int64)

    # CSR of calculation points and structures per segment, calculation
    # points sorted by chainage within their segment.
    cp_sorted = np.lexsort((cp.chainage, cp.segment))
    cp_ptr = np.searchsorted(cp.segment[cp_sorted], np.arange(nseg + 1))
    st_sorted = np.argsort(st.segment, kind="stable")
    st_ptr = np.searchsorted(st.segment[st_sorted], np.arange(nseg + 1))

    count = 0
    for segment in range(nseg):
        rows: list[
            tuple[
                float,
                int,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ] = []
        cp_order = cp_sorted[cp_ptr[segment] : cp_ptr[segment + 1]]
        struct_idx = st_sorted[st_ptr[segment] : st_ptr[segment + 1]]
        # A structure at a calculation point's chainage replaces that
        # point's stage by its upstream/downstream stages; the structure
        # stations carry the point's other properties.
        at_structure = np.isin(cp.chainage[cp_order], st.chainage[struct_idx])
        for i in cp_order[~at_structure]:
            rows.append(
                (
                    float(cp.chainage[i]),
                    SIDE_UPSTREAM,
                    cp_stage[:, i],
                    cp_bottom[:, i],
                    cp_resistance[:, i],
                    cp_factor[:, i],
                )
            )

        if struct_idx.size > 0 and cp_order.size == 0:
            raise ValueError(
                f"Structure on segment {segment} has no calculation points "
                "to interpolate bottom, resistance and infiltration factor "
                "from."
            )
        cp_distance = cp.chainage[cp_order]
        if struct_idx.size > 0:
            # Vectorized over every structure on this segment and every
            # period at once, reusing the same linear-interpolation
            # primitive as interpolate_forcing (no per-period Python loop).
            struct_distance = st.chainage[struct_idx]
            bottom_cols = _interp_rows(
                struct_distance, cp_distance, cp_bottom[:, cp_order]
            )
            resistance_cols = _interp_rows(
                struct_distance, cp_distance, cp_resistance[:, cp_order]
            )
            factor_cols = _interp_rows(
                struct_distance, cp_distance, cp_factor[:, cp_order]
            )
            for j, i in enumerate(struct_idx):
                dist = float(st.chainage[i])
                bottom_i = bottom_cols[:, j]
                resistance_i = resistance_cols[:, j]
                factor_i = factor_cols[:, j]
                rows.append(
                    (
                        dist,
                        SIDE_UPSTREAM,
                        st_stage_up[:, i],
                        bottom_i,
                        resistance_i,
                        factor_i,
                    )
                )
                rows.append(
                    (
                        dist,
                        SIDE_DOWNSTREAM,
                        st_stage_down[:, i],
                        bottom_i,
                        resistance_i,
                        factor_i,
                    )
                )

        rows.sort(key=lambda row: (row[0], row[1]))
        for dist, _, stage_col, bottom_col, resistance_col, factor_col in rows:
            station_chainage.append(dist)
            station_stage.append(stage_col)
            station_bottom.append(bottom_col)
            station_resistance.append(resistance_col)
            station_factor.append(factor_col)
        count += len(rows)
        seg_offsets[segment + 1] = count

    return Forcing(
        chainage=np.asarray(station_chainage, dtype=np.float64),
        stage=np.asarray(station_stage, dtype=np.float64).T,
        bottom=np.asarray(station_bottom, dtype=np.float64).T,
        resistance=np.asarray(station_resistance, dtype=np.float64).T,
        factor=np.asarray(station_factor, dtype=np.float64).T,
        seg_offsets=seg_offsets,
    )


def _station_weights(
    x: NDArray[np.float64], side: NDArray[np.int64], xp: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """
    Bracketing station index and linear weight for each query point.

    ``xp`` is non-decreasing; equal consecutive values are the upstream and
    downstream stations of a structure. A query strictly between two
    stations uses the downstream station of the interval start and the
    upstream station of the interval end; ``side`` only matters exactly at
    a structure's chainage. Beyond the first/last station the nearest
    station's value is held.

    Returns ``(idx, t)``: value = ``(1 - t) * fp[idx] + t * fp[idx + 1]``.

    Along increasing chainage, a duplicated structure station separates
    interpolation on either side. An exact-chainage query selects one of
    the two stations according to ``side``; outside the endpoints, the
    nearest station is held::

        x0               structure                         x1
        o--------------------|-----------------------------o
                            ^   ^
                       side=up  side=down
                 
        x < x0: hold x0       x > x1: hold x1
    """
    if xp.size == 1:
        return np.zeros(x.size, dtype=np.int64), np.zeros(x.size, dtype=np.float64)
    upstream = side == SIDE_UPSTREAM
    idx = np.where(
        upstream,
        np.searchsorted(xp, x, side="left"),
        np.searchsorted(xp, x, side="right"),
    ).astype(np.int64)
    idx = np.clip(idx - 1, 0, xp.size - 2)
    x0 = xp[idx]
    span = xp[idx + 1] - x0
    positive = span > 0
    t = np.clip((x - x0) / np.where(positive, span, 1.0), 0.0, 1.0)
    # Zero span: a structure's station pair; pick the side of the query.
    at_or_after = (x > x0) | ((x == x0) & ~upstream)
    t = np.where(positive, t, at_or_after.astype(np.float64))
    return idx, t


def station_weights(
    forcing: Forcing,
    seg: NDArray[np.int64],
    chainage: NDArray[np.float64],
    side: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """
    Global bracketing stations and linear weights for sample points.

    A property at point ``i`` and period ``p`` is
    ``(1 - t[i]) * values[p, lower[i]] + t[i] * values[p, upper[i]]``, for
    any of the station arrays of ``forcing``. The weights are static, so
    they can be computed once and reused for every period. See
    :func:`interpolate_forcing` for the interpolation rules and parameters.

    Returns
    -------
    lower: np.ndarray
        Shape ``(npoint,)``, int64. Global station index.
    upper: np.ndarray
        Shape ``(npoint,)``, int64. Global station index.
    t: np.ndarray
        Shape ``(npoint,)``. Weight of ``upper``, in ``[0, 1]``.
    """
    seg = np.asarray(seg, dtype=np.int64)
    chainage = np.asarray(chainage, dtype=np.float64)
    side = np.asarray(side, dtype=np.int64)
    lower = np.empty(seg.size, dtype=np.int64)
    upper = np.empty(seg.size, dtype=np.int64)
    t = np.empty(seg.size, dtype=np.float64)

    order = np.argsort(seg, kind="stable")
    segments, first = np.unique(seg[order], return_index=True)
    bounds = np.append(first, seg.size)
    for segment, a, b in zip(segments, bounds[:-1], bounds[1:]):
        points = order[a:b]
        start, stop = forcing.seg_offsets[segment], forcing.seg_offsets[segment + 1]
        idx, weight = _station_weights(
            chainage[points], side[points], forcing.chainage[start:stop]
        )
        lower[points] = start + idx
        upper[points] = start + np.minimum(idx + 1, stop - start - 1)
        t[points] = weight
    return lower, upper, t


def interpolate_forcing(
    forcing: Forcing,
    seg: NDArray[np.int64],
    chainage: NDArray[np.float64],
    side: NDArray[np.int64],
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """
    Interpolate stage, bottom, resistance and infiltration factor at sample
    points, vectorized over the sample points.

    Interpolation along a segment is linear in chainage between stations;
    outside the first/last station on a segment, the value is held constant
    (nearest station). At a structure, two stations share the same chainage:
    ``side`` selects which applies to a sample exactly at that chainage
    (``0``: upstream/before; ``1``: downstream/after, see
    :data:`SIDE_UPSTREAM`/:data:`SIDE_DOWNSTREAM`). Samples strictly before
    or after the structure's chainage are unaffected by ``side`` and
    interpolate using the matching station.

    Every property uses the same station weights for a sample. For one
    property and sample ``i``::

        chainage:  lower[i]          sample i          upper[i]
                   o------------------x---------------------o
                   |<-- 1 - t[i] ---->|<------ t[i] -------->|
        value:     v0                                      v1
                   result = (1 - t[i]) * v0 + t[i] * v1

    The same interpolation is applied independently to stage, bottom,
    resistance and factor.

    Parameters
    ----------
    forcing: Forcing
        Time-averaged forcing stations, from :func:`build_forcing`.
    seg: np.ndarray
        Shape ``(npoint,)``, dtype int64. Owning segment index (0-based) of
        each sample.
    chainage: np.ndarray
        Shape ``(npoint,)``. Distance along the owning segment.
    side: np.ndarray
        Shape ``(npoint,)``. ``0`` (upstream/before) or ``1``
        (downstream/after); selects the stage at a structure's chainage.

    Returns
    -------
    stage: np.ndarray
        Shape ``(nperiod, npoint)``.
    bottom: np.ndarray
        Shape ``(nperiod, npoint)``.
    resistance: np.ndarray
        Shape ``(nperiod, npoint)``.
    factor: np.ndarray
        Shape ``(nperiod, npoint)``.
    """
    lower, upper, t = station_weights(forcing, seg, chainage, side)
    w0 = 1.0 - t
    return (
        w0 * forcing.stage[:, lower] + t * forcing.stage[:, upper],
        w0 * forcing.bottom[:, lower] + t * forcing.bottom[:, upper],
        w0 * forcing.resistance[:, lower] + t * forcing.resistance[:, upper],
        w0 * forcing.factor[:, lower] + t * forcing.factor[:, upper],
    )
