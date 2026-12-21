"""
Conversion of the ISG river systems of an iMOD5 project file to MODFLOW 6
River and Drainage packages.
"""

from collections.abc import MutableMapping, Sequence
from datetime import datetime
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import xarray as xr

from imod.common.utilities.isg.activation import active_intervals, resolve_activation
from imod.common.utilities.isg.validation import validate_target_grid, validate_times
from imod.logging import logger
from imod.mf6.dis import StructuredDiscretization
from imod.mf6.drn import Drainage
from imod.mf6.npf import NodePropertyFlow
from imod.mf6.riv import River
from imod.mf6.topsystem import TopSystemBoundaryCondition
from imod.prepare.isg import rasterize_isg
from imod.prepare.topsystem.allocation import ALLOCATION_OPTION
from imod.prepare.topsystem.conductance import DISTRIBUTING_OPTION

TopSystemT = TypeVar("TopSystemT", bound=TopSystemBoundaryCondition)

_TIME_VARYING = ("conductance", "stage", "infiltration_factor")


def _validate_system_data(system: str, system_data: dict[str, Any]) -> None:
    lengths = {name: len(system_data[name]) for name in ("isg", "time", "layer")}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"ISG system {system}: the lists 'isg', 'time' and 'layer' must "
            f"have equal length, got lengths {lengths}"
        )


def _layer_groups(
    intervals: Sequence[tuple[int, int, int]], layers: Sequence[int]
) -> list[tuple[int, int, int]]:
    """
    Group consecutive intervals sharing the same layer: (layer, first period,
    end period exclusive).
    """
    groups: list[tuple[int, int, int]] = []
    for entry, first, end in intervals:
        layer = layers[entry]
        if groups and groups[-1][0] == layer:
            groups[-1] = (layer, groups[-1][1], end)
        else:
            groups.append((layer, first, end))
    return groups


def _concat_packages(
    packages: Sequence[TopSystemT | None], time: np.ndarray
) -> TopSystemT | None:
    """
    Concatenate packages of consecutive periods along time. Layers absent in a
    package and periods without a package are NaN.
    """
    present = [package for package in packages if package is not None]
    if not present:
        return None
    datasets = [package.dataset for package in present]
    time_vars = [
        str(name) for name, da in datasets[0].data_vars.items() if "time" in da.dims
    ]
    concatenated = xr.concat(
        [ds[time_vars] for ds in datasets],
        dim="time",
        join="outer",
        coords="minimal",
        compat="override",
    )
    layers = np.unique(concatenated["layer"].to_numpy())
    concatenated = concatenated.reindex(time=time, layer=layers)
    other_vars = [name for name in datasets[0].data_vars if name not in time_vars]
    for name in other_vars:
        concatenated[name] = _combine_static_variable(
            [ds[name] for ds in datasets], layers
        )
    return type(present[0])._from_dataset(concatenated)


def _combine_static_variable(
    variables: Sequence[xr.DataArray], layers: np.ndarray
) -> xr.DataArray:
    """
    Combine a variable without time dimension of the packages of consecutive
    periods. Variables without layer dimension must be identical; variables
    with layer dimension are combined over layers and must agree on shared
    layers.
    """
    first = variables[0]
    name = first.name
    if "layer" not in first.dims:
        if not all(first.identical(other) for other in variables[1:]):
            raise ValueError(
                f"Cannot concatenate packages: variable {name!r} without time "
                "dimension differs between packages"
            )
        return first
    combined = first.reindex(layer=layers)
    for other in variables[1:]:
        combined = combined.combine_first(other.reindex(layer=layers))
    for other in variables:
        if not combined.sel(layer=other["layer"]).equals(other):
            raise ValueError(
                f"Cannot concatenate packages: variable {name!r} without time "
                "dimension differs between packages on shared layers"
            )
    return combined


def isg_system_packages(
    system: str,
    system_data: dict[str, Any],
    times: Sequence[datetime],
    target_dis: StructuredDiscretization,
    target_npf: NodePropertyFlow,
    allocation_option: ALLOCATION_OPTION,
    distributing_option: DISTRIBUTING_OPTION,
) -> tuple[River | None, Drainage | None]:
    """
    Convert an ISG system of an iMOD5 project file to a River and Drainage
    package.

    The active entry per period is resolved with
    :func:`imod.common.utilities.isg.activation.resolve_activation` and
    :func:`imod.common.utilities.isg.activation.active_intervals`. Every
    contiguous interval of an active entry is rasterized once with
    :func:`imod.prepare.rasterize_isg` on the horizontal grid of
    ``target_dis``, with the period edges of that interval. The bottom
    elevation is the minimum wet bottom over all active intervals of the
    system. Consecutive intervals with the same layer are converted together
    with :meth:`imod.mf6.River._from_isg_planar_data`; the resulting packages
    are concatenated along time, with NaN for the layers and periods of other
    layer groups.

    Parameters
    ----------
    system: str
        Name of the system, e.g. "isg-1", used in error messages.
    system_data: dict
        System entry of :func:`imod.formats.prj.open_projectfile_data`, with
        parallel lists "isg" (loaded ISGs), "time" (activation time per entry,
        None for a static entry) and "layer".
    times: sequence of datetime
        Period edges, used for rasterization. If the simulation time
        discretization contains additional times, the rasterized values remain
        stepwise constant within these periods rather than being averaged
        over the shorter periods.
    target_dis: StructuredDiscretization
        Model discretization.
    target_npf: NodePropertyFlow
        Node property flow package, used to distribute conductance.
    allocation_option: ALLOCATION_OPTION
        Allocation option for entries with layer 0.
    distributing_option: DISTRIBUTING_OPTION
        Distributing option for entries with layer 0 or negative layers.

    Returns
    -------
    tuple of (River or None, Drainage or None)
        Packages with a ``time`` coordinate ``times[:-1]``; None if empty.

    Raises
    ------
    ValueError
        If ``times`` contains fewer than two times or invalid times, the
        horizontal grid of ``target_dis`` cannot be rasterized on (see
        :func:`imod.prepare.rasterize_isg`), the lists of the system
        have unequal lengths, or the activation of
        entries is invalid or ambiguous (see
        :func:`imod.common.utilities.isg.activation.resolve_activation` and
        :func:`imod.common.utilities.isg.activation.active_intervals`).
    """
    _validate_system_data(system, system_data)
    if len(times) < 2:
        raise ValueError(
            f"ISG system {system}: at least two times (a start and an end) are "
            f"required to rasterize ISG data, got {len(times)}"
        )
    template = target_dis.dataset["idomain"].isel(layer=0, drop=True)
    try:
        validate_target_grid(template)
        validate_times(times)
    except ValueError as error:
        raise ValueError(f"ISG system {system}: {error}") from error
    sim_start = pd.Timestamp(times[0]).to_pydatetime()
    sim_end = pd.Timestamp(times[-1]).to_pydatetime()
    edges = np.array(times, dtype="datetime64[ns]")
    events = resolve_activation(system, system_data["time"], sim_start, sim_end)
    intervals = active_intervals(system, events, edges)

    rasterized = [
        rasterize_isg(system_data["isg"][entry], template, list(times[first : end + 1]))
        for entry, first, end in intervals
    ]
    bottom = xr.concat(
        [planar["bottom_elevation"] for planar in rasterized], dim="interval"
    ).min("interval")
    time_varying = xr.concat(
        [planar[list(_TIME_VARYING)] for planar in rasterized], dim="time"
    )

    rivers: list[River | None] = []
    drainages: list[Drainage | None] = []
    for layer, first, end in _layer_groups(intervals, system_data["layer"]):
        planar = time_varying.isel(time=slice(first, end))
        planar["bottom_elevation"] = bottom
        riv, drn = River._from_isg_planar_data(
            planar,
            target_dis,
            target_npf,
            allocation_option,
            distributing_option,
            layer,
        )
        rivers.append(riv)
        drainages.append(drn)
    river = _concat_packages(rivers, edges[:-1])
    drainage = _concat_packages(drainages, edges[:-1])
    if river is None and drainage is None:
        logger.info(
            f"ISG system {system}: no active wet cells, no River or Drainage "
            "package is added."
        )
    return river, drainage


def add_isg_packages(
    model: MutableMapping[str, Any],
    system: str,
    riv: River | None,
    drn: Drainage | None,
) -> None:
    """
    Add the River and Drainage package of an ISG system to a model under the
    keys ``f"{system}riv"`` and ``f"{system}drn"``. Empty (None) packages are
    not added.

    Raises
    ------
    ValueError
        If a key already exists in the model; packages are never overwritten.
    """
    packages = {
        f"{system}riv": riv,
        f"{system}drn": drn,
    }
    for key, package in packages.items():
        if package is not None and key in model:
            raise ValueError(
                f"ISG system {system}: package key {key!r} already exists in the model"
            )
    for key, package in packages.items():
        if package is not None:
            model[key] = package
