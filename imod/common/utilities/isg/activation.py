"""
Activation of ISG entries of an iMOD5 project file system.

An ISG system in a project file consists of parallel lists of ISG files,
activation times and layers. :func:`resolve_activation` turns the activation
times into a chronological list of activation events, and
:func:`active_intervals` determines which entry is active in which periods.
"""

from collections.abc import Sequence
from datetime import datetime

import numpy as np

# Year that :func:`imod.formats.prj.open_projectfile_data` assigns to the dates
# of repeating periods, e.g. "summer" and "winter".
REPEAT_YEAR = 1899
# Activation time of a static (undated) entry: before any dated entry.
STATIC_TIME = datetime.min


def _annual_occurrences(
    alias: datetime, sim_start: datetime, sim_end: datetime
) -> list[datetime]:
    """
    Occurrences of a repeating date from the year before ``sim_start`` up to
    ``sim_end`` (exclusive).
    """
    years = range(sim_start.year - 1, sim_end.year + 1)
    return [t for t in (alias.replace(year=year) for year in years) if t < sim_end]


def resolve_activation(
    system: str,
    entry_times: Sequence[datetime | None],
    sim_start: datetime,
    sim_end: datetime,
) -> list[tuple[datetime, int]]:
    """
    Resolve the activation times of the entries of an ISG system.

    Parameters
    ----------
    system: str
        Name of the system, used in error messages.
    entry_times: sequence of datetime or None
        Activation time per entry. None marks a static initial entry. Dates
        in year 1899 are repeating dates (e.g. "summer"), see
        :func:`imod.formats.prj.open_projectfile_data`; these are expanded
        annually from the latest occurrence at or before ``sim_start`` up to
        ``sim_end``. A repeating February 29 cannot occur in every year; the
        project file parser rejects it.
    sim_start: datetime
        Start of the simulation.
    sim_end: datetime
        End of the simulation.

    Returns
    -------
    list of (datetime, int)
        Chronologically sorted activation events: (activation time, entry
        index). Every event replaces the preceding selection. The first event
        is the one active at ``sim_start``; earlier events and events at or
        after ``sim_end`` are omitted. A static entry is activated at
        ``datetime.min``.

    Raises
    ------
    ValueError
        If there are multiple static entries, duplicate activation times or
        no active entry at ``sim_start``.
    """
    events: list[tuple[datetime, int]] = []
    static = [i for i, time in enumerate(entry_times) if time is None]
    if len(static) > 1:
        raise ValueError(
            f"ISG system {system}: multiple static (undated) entries {static}; "
            "at most one static entry is supported"
        )
    events.extend((STATIC_TIME, i) for i in static)
    for i, time in enumerate(entry_times):
        if time is None:
            continue
        if time.year == REPEAT_YEAR:
            events.extend((t, i) for t in _annual_occurrences(time, sim_start, sim_end))
        else:
            events.append((time, i))

    events.sort()
    times = [time for time, _ in events]
    for previous, current in zip(times[:-1], times[1:]):
        if previous == current:
            raise ValueError(
                f"ISG system {system}: multiple entries are activated at {current}"
            )
    if not events or events[0][0] > sim_start:
        raise ValueError(
            f"ISG system {system}: no entry is active at the simulation start "
            f"{sim_start}"
        )
    # Keep the event active at the start, and later events before the end.
    first = max(i for i, time in enumerate(times) if time <= sim_start)
    return [event for event in events[first:] if event[0] < sim_end]


def active_intervals(
    system: str, events: Sequence[tuple[datetime, int]], edges: np.ndarray
) -> list[tuple[int, int, int]]:
    """
    Determine the active entry per period.

    Parameters
    ----------
    system: str
        Name of the system, used in error messages.
    events: sequence of (datetime, int)
        Chronologically sorted activation events, see
        :func:`resolve_activation`.
    edges: np.ndarray of datetime64
        Period edges; period ``i`` is ``[edges[i], edges[i + 1])``.

    Returns
    -------
    list of (int, int, int)
        Per contiguous interval of the same active entry: entry index, first
        period and end period (exclusive).

    Raises
    ------
    ValueError
        If no entry is active at the first edge, or if another entry is
        activated inside a period rather than at a period edge.
    """
    edges = np.asarray(edges).astype("datetime64[us]")
    event_times = np.array([time for time, _ in events], dtype="datetime64[us]")
    event_entries = [entry for _, entry in events]
    # Active entry at the start of every period.
    index = np.searchsorted(event_times, edges[:-1], side="right") - 1
    if index[0] < 0:
        raise ValueError(
            f"ISG system {system}: no entry is active at {edges[0].item()}"
        )
    active = [event_entries[i] for i in index]

    # Every activation changing the selection must coincide with an edge.
    current = event_entries[0]
    for time, entry in zip(event_times, event_entries):
        if entry == current:
            continue
        current = entry
        period = np.searchsorted(edges, time, side="right") - 1
        if 0 <= period < edges.size - 1 and time != edges[period]:
            raise ValueError(
                f"ISG system {system}: entry {entry} is activated at "
                f"{time.item()}, inside period [{edges[period].item()}, "
                f"{edges[period + 1].item()}); activation times must coincide "
                "with period edges"
            )

    intervals: list[tuple[int, int, int]] = []
    first = 0
    for period in range(1, len(active) + 1):
        if period == len(active) or active[period] != active[first]:
            intervals.append((active[first], first, period))
            first = period
    return intervals
