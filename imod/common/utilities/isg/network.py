"""
Packing and validation of ISG river networks into typed arrays.

:func:`pack_network` validates an :class:`~imod.formats.isg.ISG` network and
packs its segment geometries, cross-sections, calculation-point series and
structures into flat, typed NumPy arrays grouped in a :class:`PackedNetwork`.
Validation is strict: missing data, malformed geometry, ambiguous duplicate
timestamps and invalid or out-of-range values are rejected with a
:class:`ValueError` naming the source file and the offending segment, rather
than silently skipped.
"""

from os import PathLike
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from imod.formats.isg.isg import ISG, RivISD2, read
from imod.formats.isg.utils import record_index
from imod.formats.isg.views import BaseCrossSection2D, CrossSection1D


class SegmentGeometry(NamedTuple):
    """
    Flattened segment polylines.

    Parameters
    ----------
    xy: np.ndarray
        Shape ``(nvertex, 2)``. Vertex x, y coordinates of all segments,
        concatenated in segment order.
    seg_offsets: np.ndarray
        Shape ``(nseg + 1,)``, dtype int64. Segment ``k`` owns vertices
        ``xy[seg_offsets[k]:seg_offsets[k + 1]]``.
    seg_length: np.ndarray
        Shape ``(nseg,)``. Total length of each segment.
    vertex_chainage: np.ndarray
        Shape ``(nvertex,)``. Cumulative distance along the segment from its
        first vertex (0.0 at each segment's first vertex).
    """

    xy: NDArray[np.float64]
    seg_offsets: NDArray[np.int64]
    seg_length: NDArray[np.float64]
    vertex_chainage: NDArray[np.float64]


class SectionData(NamedTuple):
    """
    Flattened cross-sections: 1-D profiles or 2-D pixel grids, never both.

    Parameters
    ----------
    profile_kind: {"1d", "2d"}
        Whether sections are 1-D profiles or 2-D pixel grids.
    segment: np.ndarray
        Shape ``(nsection,)``, dtype int64. Owning segment index (0-based)
        of each section.
    chainage: np.ndarray
        Shape ``(nsection,)``. Distance along the owning segment.
    offsets: np.ndarray
        Shape ``(nsection + 1,)``, dtype int64. Section ``j`` owns points
        (1-D) or pixels (2-D) in ``offsets[j]:offsets[j + 1]``.
    distance: np.ndarray
        1-D only; shape ``(npoint,)``. Across-profile distance, left negative.
    level: np.ndarray
        1-D only; shape ``(npoint,)``. Bottom level of the profile.
    pixel_x: np.ndarray
        2-D only; shape ``(npixel,)``. Pixel centre x-coordinate.
    pixel_y: np.ndarray
        2-D only; shape ``(npixel,)``. Pixel centre y-coordinate.
    pixel_z: np.ndarray
        2-D only; shape ``(npixel,)``. Pixel bottom elevation.
    pixel_zp: np.ndarray
        2-D only; shape ``(npixel,)``. Signed Zp: 0 if unavailable (a
        :class:`~imod.formats.isg.CrossSection2D` without packed levels).
    cell_dx: np.ndarray
        2-D only; shape ``(nsection,)``. Pixel width ``|DX|`` of the section.
    cell_dy: np.ndarray
        2-D only; shape ``(nsection,)``. Pixel height ``|DY|`` of the
        section.
    href: np.ndarray
        2-D only; shape ``(nsection,)``. Reference height HREF of the
        section.
    """

    profile_kind: Literal["1d", "2d"]
    segment: NDArray[np.int64]
    chainage: NDArray[np.float64]
    offsets: NDArray[np.int64]
    distance: NDArray[np.float64]
    level: NDArray[np.float64]
    pixel_x: NDArray[np.float64]
    pixel_y: NDArray[np.float64]
    pixel_z: NDArray[np.float64]
    pixel_zp: NDArray[np.float64]
    cell_dx: NDArray[np.float64]
    cell_dy: NDArray[np.float64]
    href: NDArray[np.float64]


class CalcPointSeries(NamedTuple):
    """
    Flattened, validated, time-sorted calculation-point series.

    Parameters
    ----------
    segment: np.ndarray
        Shape ``(ncalc,)``, dtype int64. Owning segment index (0-based).
    chainage: np.ndarray
        Shape ``(ncalc,)``. Distance along the owning segment.
    offsets: np.ndarray
        Shape ``(ncalc + 1,)``, dtype int64. Calculation point ``i`` owns
        records ``offsets[i]:offsets[i + 1]``, sorted by time.
    time: np.ndarray
        Shape ``(nrecord,)``, dtype datetime64[ns].
    stage: np.ndarray
        Shape ``(nrecord,)``. Water level (WLVL).
    bottom: np.ndarray
        Shape ``(nrecord,)``. Bottom level (BTML).
    resistance: np.ndarray
        Shape ``(nrecord,)``. Riverbed resistance (RESIS), strictly positive.
    factor: np.ndarray
        Shape ``(nrecord,)``. Infiltration factor (INFF), in ``[0, 1]``.
    """

    segment: NDArray[np.int64]
    chainage: NDArray[np.float64]
    offsets: NDArray[np.int64]
    time: NDArray[np.datetime64]
    stage: NDArray[np.float64]
    bottom: NDArray[np.float64]
    resistance: NDArray[np.float64]
    factor: NDArray[np.float64]


class StructureSeries(NamedTuple):
    """
    Flattened, validated, time-sorted structure (weir) series.

    Parameters
    ----------
    segment: np.ndarray
        Shape ``(nstructure,)``, dtype int64. Owning segment index
        (0-based).
    chainage: np.ndarray
        Shape ``(nstructure,)``. Distance along the owning segment.
    offsets: np.ndarray
        Shape ``(nstructure + 1,)``, dtype int64. Structure ``i`` owns
        records ``offsets[i]:offsets[i + 1]``, sorted by time.
    time: np.ndarray
        Shape ``(nrecord,)``, dtype datetime64[ns].
    stage_up: np.ndarray
        Shape ``(nrecord,)``. Upstream water level (WLVL_UP).
    stage_down: np.ndarray
        Shape ``(nrecord,)``. Downstream water level (WLVL_DWN).
    """

    segment: NDArray[np.int64]
    chainage: NDArray[np.float64]
    offsets: NDArray[np.int64]
    time: NDArray[np.datetime64]
    stage_up: NDArray[np.float64]
    stage_down: NDArray[np.float64]


class PackedNetwork(NamedTuple):
    """
    A validated, packed ISG river network, ready for time-averaging and
    sampling by later processing steps.

    Parameters
    ----------
    geometry: SegmentGeometry
        Segment polylines, lengths and vertex chainage.
    sections: SectionData
        1-D profiles or 2-D pixel grids.
    calc_points: CalcPointSeries
        Calculation-point stage, bottom, resistance and infiltration-factor
        series.
    structures: StructureSeries
        Structure (weir) upstream/downstream stage series.
    """

    geometry: SegmentGeometry
    sections: SectionData
    calc_points: CalcPointSeries
    structures: StructureSeries


def load_isg(isg: "ISG[Any] | str | PathLike[str]") -> "ISG[Any]":
    """
    Return ``isg`` as a loaded :class:`~imod.formats.isg.ISG`.

    Parameters
    ----------
    isg: ISG, str, or PathLike[str]
        An already loaded ISG, or a path read with
        :func:`imod.formats.isg.read`. An already loaded ISG is returned
        unchanged, avoiding rereading projectfile data.

    Returns
    -------
    ISG
    """
    if isinstance(isg, (str, PathLike)):
        return read(isg)
    return isg


def _source(isg: "ISG[Any]") -> str:
    """A human-readable identifier of the ISG's source, for error messages."""
    return str(isg.filepath) if isg.filepath is not None else "<in-memory ISG>"


def _segment_label(isg: "ISG[Any]", k: int) -> str:
    """A human-readable identifier of segment ``k``, for error messages."""
    return f"segment {k} ({str(isg.label[k])!r})"


def _validate_series(
    source: str,
    label: str,
    kind: str,
    times: NDArray[np.datetime64],
    **values: NDArray[np.float64],
) -> NDArray[np.intp]:
    """
    Validate a calculation-point or structure series and return the order
    that sorts it by time.

    Rejects missing/NaT timestamps, ambiguous duplicate timestamps,
    non-finite values, non-positive ``resistance`` and ``factor`` values
    outside ``[0, 1]``.
    """
    if times.size == 0 or np.any(pd.isna(times)):
        raise ValueError(
            f"{source}: {label} has a missing or invalid {kind} timestamp."
        )
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    if sorted_times.size > 1 and np.any(
        np.diff(sorted_times) == np.timedelta64(0, "ns")
    ):
        raise ValueError(
            f"{source}: {label} has ambiguous duplicate timestamps in its "
            f"{kind} series."
        )
    for name, value in values.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(
                f"{source}: {label} has non-finite {name!r} values in its "
                f"{kind} series."
            )
    if "resistance" in values and np.any(values["resistance"] <= 0.0):
        raise ValueError(
            f"{source}: {label} has non-positive resistance values in its "
            f"{kind} series."
        )
    if "factor" in values and np.any(
        (values["factor"] < 0.0) | (values["factor"] > 1.0)
    ):
        raise ValueError(
            f"{source}: {label} has infiltration factor values outside "
            f"[0, 1] in its {kind} series."
        )
    return order


def _pack_geometry(isg: "ISG[Any]") -> SegmentGeometry:
    """Pack and validate segment polylines; see :class:`SegmentGeometry`."""
    source = _source(isg)
    nseg_count = len(isg)
    index = record_index(isg.iseg, isg.nseg)
    xy = np.stack(
        [
            np.asarray(isg.isp.x[index], dtype=np.float64),
            np.asarray(isg.isp.y[index], dtype=np.float64),
        ],
        axis=1,
    )
    seg_offsets = np.concatenate(
        ([0], np.cumsum(np.asarray(isg.nseg, dtype=np.int64)))
    ).astype(np.int64)
    seg_length = np.empty(nseg_count, dtype=np.float64)
    vertex_chainage = np.empty(xy.shape[0], dtype=np.float64)
    for k in range(nseg_count):
        start, stop = int(seg_offsets[k]), int(seg_offsets[k + 1])
        vertices = xy[start:stop]
        if vertices.shape[0] < 2:
            raise ValueError(
                f"{source}: {_segment_label(isg, k)} has fewer than two "
                f"vertices ({vertices.shape[0]}); malformed geometry."
            )
        if not np.all(np.isfinite(vertices)):
            raise ValueError(
                f"{source}: {_segment_label(isg, k)} has non-finite "
                "coordinates; malformed geometry."
            )
        segment_dxy = np.diff(vertices, axis=0)
        segment_steps = np.hypot(segment_dxy[:, 0], segment_dxy[:, 1])
        cumulative = np.concatenate(([0.0], np.cumsum(segment_steps)))
        vertex_chainage[start:stop] = cumulative
        length = float(cumulative[-1])
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError(
                f"{source}: {_segment_label(isg, k)} has zero length; "
                "malformed geometry."
            )
        seg_length[k] = length
    return SegmentGeometry(
        xy=xy,
        seg_offsets=seg_offsets,
        seg_length=seg_length,
        vertex_chainage=vertex_chainage,
    )


def _pack_sections(isg: "ISG[Any]") -> SectionData:
    """Pack and validate cross-sections; see :class:`SectionData`."""
    source = _source(isg)
    nseg_count = len(isg)
    n = np.asarray(isg.isc1.n, dtype=np.int64)
    is_1d = n > 0
    is_2d = n < 0
    if is_1d.any() and is_2d.any():
        raise ValueError(
            f"{source}: network mixes 1-D and 2-D cross-section profiles; "
            "a network must use only one profile kind."
        )

    segment = isg.segment("isc1") - 1
    counts = np.bincount(segment, minlength=nseg_count)
    missing = np.flatnonzero(counts == 0)
    if missing.size:
        names = ", ".join(_segment_label(isg, int(k)) for k in missing)
        raise ValueError(f"{source}: missing cross-sections for {names}.")

    profile_kind: Literal["1d", "2d"] = "2d" if is_2d.any() else "1d"
    cross_sections = isg.cross_sections()
    chainage = np.asarray(isg.isc1.dist, dtype=np.float64)
    empty = np.empty(0, dtype=np.float64)

    if profile_kind == "1d":
        distances, levels, counts_per_section = [], [], []
        for i, section in enumerate(cross_sections):
            if not isinstance(section, CrossSection1D):
                raise ValueError(
                    f"{source}: {_segment_label(isg, int(segment[i]))} is "
                    "not a 1-D cross-section, despite profile_kind='1d'."
                )
            d = np.asarray(section.distance, dtype=np.float64)
            b = np.asarray(section.bottom, dtype=np.float64)
            if d.size < 1 or not np.all(np.isfinite(d)) or not np.all(np.isfinite(b)):
                raise ValueError(
                    f"{source}: {_segment_label(isg, int(segment[i]))} has "
                    "invalid or non-finite 1-D profile data."
                )
            distances.append(d)
            levels.append(b)
            counts_per_section.append(d.size)
        offsets = np.concatenate(([0], np.cumsum(counts_per_section))).astype(np.int64)
        return SectionData(
            profile_kind="1d",
            segment=segment,
            chainage=chainage,
            offsets=offsets,
            distance=np.concatenate(distances),
            level=np.concatenate(levels),
            pixel_x=empty,
            pixel_y=empty,
            pixel_z=empty,
            pixel_zp=empty,
            cell_dx=empty,
            cell_dy=empty,
            href=empty,
        )

    pixel_x_parts, pixel_y_parts, pixel_z_parts, pixel_zp_parts = [], [], [], []
    cell_dx = np.empty(len(cross_sections), dtype=np.float64)
    cell_dy = np.empty(len(cross_sections), dtype=np.float64)
    href = np.empty(len(cross_sections), dtype=np.float64)
    counts_per_section = []
    for i, section in enumerate(cross_sections):
        if not isinstance(section, BaseCrossSection2D):
            raise ValueError(
                f"{source}: {_segment_label(isg, int(segment[i]))} is not a "
                "2-D cross-section, despite profile_kind='2d'."
            )
        x = np.asarray(section.x, dtype=np.float64)
        y = np.asarray(section.y, dtype=np.float64)
        z = np.asarray(section.bottom(), dtype=np.float64)
        zp = np.asarray(getattr(section, "zp", np.zeros_like(x)), dtype=np.float64)
        dx, dy = abs(float(section.dx)), abs(float(section.dy))
        if (
            x.size < 1
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y))
            or not np.all(np.isfinite(z))
            or not np.isfinite(dx)
            or not np.isfinite(dy)
            or dx <= 0.0
            or dy <= 0.0
        ):
            raise ValueError(
                f"{source}: {_segment_label(isg, int(segment[i]))} has "
                "invalid or non-finite 2-D pixel data."
            )
        pixel_x_parts.append(x)
        pixel_y_parts.append(y)
        pixel_z_parts.append(z)
        pixel_zp_parts.append(zp)
        cell_dx[i] = dx
        cell_dy[i] = dy
        href[i] = float(section.href)
        counts_per_section.append(x.size)
    offsets = np.concatenate(([0], np.cumsum(counts_per_section))).astype(np.int64)
    return SectionData(
        profile_kind="2d",
        segment=segment,
        chainage=chainage,
        offsets=offsets,
        distance=empty,
        level=empty,
        pixel_x=np.concatenate(pixel_x_parts),
        pixel_y=np.concatenate(pixel_y_parts),
        pixel_z=np.concatenate(pixel_z_parts),
        pixel_zp=np.concatenate(pixel_zp_parts),
        cell_dx=cell_dx,
        cell_dy=cell_dy,
        href=href,
    )


def _pack_calc_points(isg: "ISG[Any]") -> CalcPointSeries:
    """Pack and validate calculation-point series; see :class:`CalcPointSeries`."""
    source = _source(isg)
    nseg_count = len(isg)
    if not isinstance(isg.isd2, RivISD2):
        raise ValueError(
            f"{source}: pack_network only supports RIV-style ISGs (ASFR=0); "
            f"got ASFR={int(isg.asfr)} (SFR)."
        )

    segment = isg.segment("isd1") - 1
    counts = np.bincount(segment, minlength=nseg_count)
    missing = np.flatnonzero(counts == 0)
    if missing.size:
        names = ", ".join(_segment_label(isg, int(k)) for k in missing)
        raise ValueError(f"{source}: missing calculation points for {names}.")

    chainage = np.asarray(isg.isd1.dist, dtype=np.float64)
    all_times = isg.isd2.time().to_numpy()
    stage_all = np.asarray(isg.isd2.wlvl, dtype=np.float64)
    bottom_all = np.asarray(isg.isd2.btml, dtype=np.float64)
    resistance_all = np.asarray(isg.isd2.resis, dtype=np.float64)
    factor_all = np.asarray(isg.isd2.inff, dtype=np.float64)
    first = np.asarray(isg.isd1.iref, dtype=np.int64) - 1
    count = np.asarray(isg.isd1.n, dtype=np.int64)

    times_parts, stage_parts, bottom_parts, resis_parts, factor_parts = (
        [],
        [],
        [],
        [],
        [],
    )
    offsets = [0]
    for i in range(len(isg.isd1)):
        start, stop = int(first[i]), int(first[i] + count[i])
        label = _segment_label(isg, int(segment[i]))
        t = all_times[start:stop]
        stage = stage_all[start:stop]
        bottom = bottom_all[start:stop]
        resistance = resistance_all[start:stop]
        factor = factor_all[start:stop]
        order = _validate_series(
            source,
            label,
            "calculation point",
            t,
            stage=stage,
            bottom=bottom,
            resistance=resistance,
            factor=factor,
        )
        times_parts.append(t[order])
        stage_parts.append(stage[order])
        bottom_parts.append(bottom[order])
        resis_parts.append(resistance[order])
        factor_parts.append(factor[order])
        offsets.append(offsets[-1] + t.size)

    return CalcPointSeries(
        segment=segment,
        chainage=chainage,
        offsets=np.asarray(offsets, dtype=np.int64),
        time=np.concatenate(times_parts),
        stage=np.concatenate(stage_parts),
        bottom=np.concatenate(bottom_parts),
        resistance=np.concatenate(resis_parts),
        factor=np.concatenate(factor_parts),
    )


def _pack_structures(isg: "ISG[Any]") -> StructureSeries:
    """Pack and validate structure series; see :class:`StructureSeries`."""
    source = _source(isg)
    nstructures = len(isg.ist1)
    segment = isg.segment("ist1") - 1
    chainage = np.asarray(isg.ist1.dist, dtype=np.float64)
    all_times = isg.ist2.time().to_numpy()
    up_all = np.asarray(isg.ist2.wlvl_up, dtype=np.float64)
    down_all = np.asarray(isg.ist2.wlvl_dwn, dtype=np.float64)
    first = np.asarray(isg.ist1.iref, dtype=np.int64) - 1
    count = np.asarray(isg.ist1.n, dtype=np.int64)

    times_parts, up_parts, down_parts = [], [], []
    offsets = [0]
    for i in range(nstructures):
        start, stop = int(first[i]), int(first[i] + count[i])
        label = _segment_label(isg, int(segment[i]))
        t = all_times[start:stop]
        up = up_all[start:stop]
        down = down_all[start:stop]
        order = _validate_series(
            source, label, "structure", t, stage_up=up, stage_down=down
        )
        times_parts.append(t[order])
        up_parts.append(up[order])
        down_parts.append(down[order])
        offsets.append(offsets[-1] + t.size)

    empty_time = np.empty(0, dtype="datetime64[ns]")
    empty = np.empty(0, dtype=np.float64)
    return StructureSeries(
        segment=segment,
        chainage=chainage,
        offsets=np.asarray(offsets, dtype=np.int64),
        time=np.concatenate(times_parts) if times_parts else empty_time,
        stage_up=np.concatenate(up_parts) if up_parts else empty,
        stage_down=np.concatenate(down_parts) if down_parts else empty,
    )


def _validate_chainage_uniqueness(
    isg: "ISG[Any]", calc_points: CalcPointSeries, structures: StructureSeries
) -> None:
    """
    Reject a structure sharing its chainage with another structure, or with
    a calculation point, on the same segment.

    :func:`~imod.common.utilities.isg.forcing.interpolate_forcing` resolves a
    structure's duplicated upstream/downstream stage stations by
    deduplicating on chainage per segment; that scheme silently mis-assigns
    stage if more than one structure (or a structure and a calculation
    point) ever shared an exact chainage, so the precondition is enforced
    here instead of left undocumented.
    """
    source = _source(isg)
    nseg = len(isg)
    for segment in range(nseg):
        struct_chainage = structures.chainage[structures.segment == segment]
        if struct_chainage.size == 0:
            continue
        sorted_struct = np.sort(struct_chainage)
        if sorted_struct.size > 1 and np.any(np.diff(sorted_struct) == 0.0):
            raise ValueError(
                f"{source}: {_segment_label(isg, segment)} has more than "
                "one structure at the same chainage."
            )
        calc_chainage = calc_points.chainage[calc_points.segment == segment]
        if np.any(np.isin(struct_chainage, calc_chainage)):
            raise ValueError(
                f"{source}: {_segment_label(isg, segment)} has a structure "
                "at the same chainage as a calculation point."
            )


def pack_network(isg: "ISG[Any]") -> PackedNetwork:
    """
    Validate an ISG river network and pack it into typed arrays.

    Every segment must have at least one cross-section and one calculation
    point. Calculation-point and structure series are sorted by time and
    validated: timestamps must be finite and unambiguous (no duplicates),
    values must be finite, resistance must be strictly positive and the
    infiltration factor must lie in ``[0, 1]``. A network mixing 1-D and 2-D
    cross-section profiles, or malformed segment geometry (fewer than two
    vertices, non-finite coordinates, or zero length), is rejected. A
    structure sharing its chainage with another structure, or with a
    calculation point, on the same segment is rejected, since forcing
    interpolation (see :mod:`imod.common.utilities.isg.forcing`) relies on a
    structure's chainage being unique on its segment.

    Parameters
    ----------
    isg: ISG
        The ISG network to validate and pack, as returned by
        :func:`load_isg`.

    Returns
    -------
    PackedNetwork

    Raises
    ------
    ValueError
        If the network fails any of the validation rules above. Messages
        name the source file (if known) and the offending segment.
    """
    geometry = _pack_geometry(isg)
    sections = _pack_sections(isg)
    calc_points = _pack_calc_points(isg)
    structures = _pack_structures(isg)
    _validate_chainage_uniqueness(isg, calc_points, structures)
    return PackedNetwork(
        geometry=geometry,
        sections=sections,
        calc_points=calc_points,
        structures=structures,
    )
