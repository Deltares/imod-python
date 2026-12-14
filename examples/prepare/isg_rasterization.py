"""
Rasterize an ISG river network
===============================

iMOD5 stores 1-D and 2-D river networks in ISG files: segments with
cross-sections and time-varying calculation points.
:func:`imod.prepare.rasterize_isg` converts such a network into conductance,
stage, infiltration factor and bottom elevation fields on a structured grid,
per period. This example inspects an ISG tutorial dataset, then rasterizes a
small RIV-style network and builds a River/Drainage package pair from it with
:meth:`imod.mf6.River.from_imod5_isg`.
"""

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import imod

# %%
# Load the example data
# ----------------------
#
# The iMOD5 tutorials ship a couple of small ISG networks, read with
# :func:`imod.isg.read`.

temp_dir = imod.util.temporary_directory()
isg_dir = imod.data.isg_tutorials(temp_dir / "isg")
sfr_network = imod.isg.read(isg_dir / "TUT_SFR" / "DBASE" / "SFR.ISG")
sfr_network.dataframe()

# %%
# This particular network is an SFR-style ISG (``asfr ==
# SurfaceFlowRouting.SFR``), used in iMOD5 for the MODFLOW SFR routing
# package. ``rasterize_isg`` only supports RIV-style ISG networks: SFR
# routing networks are a different concept and are not read from ISG files
# in MODFLOW 6. This is also why ``GroundwaterFlowModel.from_imod5_data``
# converts projectfile ISG river systems but still skips SFR entries with a
# warning. To demonstrate rasterization we build a small, synthetic
# RIV-style network instead.

RIV = imod.isg.SurfaceFlowRouting.RIV
riv_network = imod.isg.ISG[np.float32](
    asfr=RIV,
    labels=(),
    label=["Segment 1", "Segment 2"],
    iseg=[1, 3],
    nseg=[2, 2],
    iclc=[1, 3],
    nclc=[2, 2],
    icrs=[1, 2],
    ncrs=[1, 1],
    istw=[0, 0],
    nstw=[0, 0],
    iqhr=[0, 0],
    nqhr=[0, 0],
    isp=imod.isg.ISP[np.float32](
        x=[0.0, 500.0, 500.0, 1000.0], y=[0.0, 0.0, 0.0, 500.0]
    ),
    isd1=imod.isg.ISD1[np.float32](
        n=[2, 2, 2, 2],
        iref=[1, 3, 5, 7],
        dist=[0.0, 500.0, 0.0, 700.0],
        cname=["CP 1", "CP 2", "CP 3", "CP 4"],
    ),
    isd2=imod.isg.RivISD2[np.float32](
        idate=[20160101, 20160601] * 4,
        wlvl=[511.0, 511.5, 510.0, 510.5, 510.0, 510.5, 508.0, 508.5],
        btml=[509.0] * 8,
        resis=[1.0] * 8,
        inff=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0],
    ),
    isc1=imod.isg.ISC1[np.float32](
        n=[5, 5], iref=[1, 6], dist=[250.0, 350.0], cname=["XS 1", "XS 2"]
    ),
    isc2=imod.isg.ISC2[np.float32](
        a=[-10.0, -5.0, 0.0, 5.0, 10.0] * 2,
        b=[2.0, 1.0, 0.0, 1.0, 2.0] * 2,
        c=[0.03] * 10,
    ),
    ist1=imod.isg.IST1[np.float32](n=[], iref=[], dist=[], cname=[]),
    ist2=imod.isg.IST2[np.float32](idate=[], wlvl_up=[], wlvl_dwn=[]),
    isq1=imod.isg.ISQ1[np.float32](n=[], iref=[], dist=[], cname=[]),
    isq2=imod.isg.ISQ2[np.float32](q=[], width=[], depth=[], factor=[]),
)

# %%
# Two bent segments, each with two calculation points and a V-shaped 1-D
# cross-section; segment 1 (infiltration factor 1.0, river only) feeds into
# segment 2, whose infiltration factor drops from 0.5 to 0.0 (drainage only)
# halfway along. Plot the network geometry:

fig, ax = plt.subplots()
riv_network.plot(ax=ax)

# %%
# Build a target grid
# --------------------
#
# ``rasterize_isg`` requires a structured, square-celled target grid: x and y
# must be finite, monotonic and regularly spaced, with the same cell size in
# both directions. Its values are not used, only its coordinates and cell
# size are preserved in the output.

dx = 10.0
dy = -10.0
like_2d = imod.util.empty_2d(dx, -20.0, 1020.0, dy, -20.0, 520.0)

# %%
# Rasterize the network
# ----------------------
#
# ``times`` are at least two strictly increasing period edges; the output
# holds one time-averaged field per half-open period ``[times[i],
# times[i + 1])``, weighted by the duration each forcing record is active in
# that period.
#
# ``resolution`` is the sample spacing (in model length units) used for 1-D
# cross-sections; it does not affect 2-D cross-sections or the analytic wall
# contribution, which are always computed exactly. A finer resolution is
# more accurate but its cost grows with the inverse square of the value; the
# default of 0.5 assumes metres as the model length unit. We use a coarser
# value here to keep this example fast.

times = [datetime(2016, 1, 1), datetime(2016, 4, 1), datetime(2016, 7, 1)]
rasterized = imod.prepare.rasterize_isg(riv_network, like_2d, times, resolution=2.0)
rasterized

# %%
# The dataset has ``conductance``, ``stage`` and ``infiltration_factor`` on
# ``(time, y, x)`` (units L2/T, L and dimensionless respectively) and a
# single ``bottom_elevation`` on ``(y, x)`` (L): ``bottom_elevation`` is the
# lowest bottom elevation that is wet in any of the requested periods, not a
# separate value per period. Dry cell-periods are NaN in the time-varying
# fields (including conductance); cells that are never wet have a NaN
# bottom.

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
rasterized["conductance"].isel(time=0).plot(ax=axes[0])
rasterized["infiltration_factor"].isel(time=0).plot(ax=axes[1])
fig.tight_layout()

# %%
# Build a River and Drainage package
# -----------------------------------
#
# :meth:`imod.mf6.River.from_imod5_isg` rasterizes directly on the
# horizontal grid of a :class:`imod.mf6.StructuredDiscretization`, and
# allocates and distributes the conductance over layers like the other
# ``from_imod5_data`` river conversions. We build a minimal three-layer
# discretization and node property flow package covering the same extent.

layer = [1, 2, 3]
template = imod.util.empty_3d(dx, -20.0, 1020.0, dy, -20.0, 520.0, layer)
idomain = xr.ones_like(template, dtype=int)

top = idomain.isel(layer=0, drop=True).astype(float) * 520.0
bottom = idomain.astype(float).copy()
bottom.loc[{"layer": 1}] = 505.0
bottom.loc[{"layer": 2}] = 495.0
bottom.loc[{"layer": 3}] = 480.0

dis = imod.mf6.StructuredDiscretization(top=top, bottom=bottom, idomain=idomain)
npf = imod.mf6.NodePropertyFlow(
    icelltype=idomain * 0,
    k=idomain.astype(float) * 10.0,
    k33=idomain.astype(float) * 10.0,
)

# %%
# MODFLOW 6 RIV has no infiltration factor: the river stage, total
# conductance ``C`` and infiltration factor ``f`` from the rasterizer are
# split into a River package with conductance ``f * C`` and a Drainage
# package with conductance ``(1 - f) * C`` at the river stage, following the
# existing iMOD5 river conversion convention: ``f = 1`` (segment 1) yields
# only a River contribution, ``f = 0`` (the end of segment 2) yields only a
# Drainage contribution. With ``layer=0`` the cells are allocated and the
# conductance distributed over the three layers using the chosen allocation
# and distributing options. A side of the pair with no active cell is
# returned as ``None``.

riv, drn = imod.mf6.River.from_imod5_isg(
    riv_network,
    dis,
    npf,
    times,
    allocation_option=imod.prepare.ALLOCATION_OPTION.stage_to_riv_bot,
    distributing_option=imod.prepare.DISTRIBUTING_OPTION.by_corrected_transmissivity,
    resolution=2.0,
)
riv

# %%
drn

# %%
# Deliberate deviations from iMOD5
# ---------------------------------
#
# This conversion is numerically close to, but not identical with, iMOD5's
# ISGGRID: conductance is distributed by footprint sampling rather than
# iMOD5's centerline-and-brush distribution (the analytic wall contribution
# is assigned to the centerline cell); cells may become dry instead of
# enforcing a minimum depth; the bottom is the lowest wet elevation across
# requested periods rather than a period-specific conductance-weighted
# value; and time averaging integrates a piecewise-constant series over
# half-open periods, which differs from iMOD5's handling of its end-date
# record. See the ISG rasterization design notes for the full list and the
# representative comparisons against iMOD5.
#
# Note on ``times`` in simulation import
# ----------------------------------------
#
# :meth:`imod.mf6.GroundwaterFlowModel.from_imod5_data` and
# :meth:`imod.mf6.Modflow6Simulation.from_imod5_data` use the simulation
# import's ``times`` as the rasterization period edges for ISG river
# systems. If ``create_time_discretization`` adds further timestamps from
# other packages, the rasterized ISG values remain stepwise constant within
# their originally requested period; they are not recomputed for the
# shorter periods this creates. Include any timestamps that should split an
# ISG averaging period directly in the ``times`` passed to import. SFR
# routing networks in a projectfile, like ``sfr_network`` above, are not
# ISG river packages and are not converted by this import.
