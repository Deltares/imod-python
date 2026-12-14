ISG rasterization and MODFLOW 6 conversion design
=================================================

Status: proposed design, not an implemented API. The reference is
``ISG_bathymetry_spike.md`` and its
``spike_isg_wetted_analytic.py`` / ``spike_isg_wetted.py`` scripts in
``C:\Users\engelen\projects_wdir\imod-python\imod5_converter\isg``. The latter
contains most of the rasterization and forcing logic; the analytic variant
replaces its vertical-wall treatment. The comparison and benchmark in the
spike notes are evidence for representative inputs, not an equivalence or
performance guarantee.

Intent and scope
----------------

Turn iMOD5 ISG river networks into gridded, stage-dependent boundary data
and make that data usable both independently and through the existing
iMOD5-to-MODFLOW-6 conversion. Preserve existing non-ISG conversion behavior.
Support 1-D profiles *or* 2-D pixel cross-sections per network, but reject a
network containing both. Missing profiles or forcing are errors; do not
silently omit affected segments.

The first implementation supports planar, axis-aligned, regular **square**
structured grids, with the supplied grid's origin and extent, not a grid
derived from the network. Unstructured DISV, rotated, nonuniform and
rectangular-cell grids are deferred and must raise a clear error rather than
being approximated. Supporting these later requires different geometry
intersection and point-location implementations. Surface-water routing,
calibration of the method to iMOD5, production of its mean wetted-perimeter
diagnostic and exact replication of all ISGGRID options are not goals.

Approaches
----------

* **Shared rasterizer, constructor and import** (selected): one calculation
  produces independently useful planar fields; the MF6 constructor and
  project conversion use the same path. This avoids separate implementations
  with inconsistent numerical behavior.
* **Project import first**: embed rasterization only in import and expose it
  later. This would postpone the requested standalone API and make reuse and
  direct testing harder.

The user selected the shared approach, structured grids first, and a
River/Drainage return pair.

Public interfaces
-----------------

Names and signatures below are proposed; ``rasterize`` uses the existing
English spelling in ``imod.prepare``. The implementation and API reference
must use the same names.

.. code-block:: python

    def rasterize_isg(
        isg: ISG | str | PathLike[str],
        target_grid: xr.DataArray,
        times: Sequence[datetime],
        *,
        resolution: float = 0.5,
    ) -> xr.Dataset: ...

    class River:
        @classmethod
        def from_imod5_isg(
            cls,
            isg: ISG | str | PathLike[str],
            target_dis: StructuredDiscretization,
            target_npf: NodePropertyFlow,
            times: Sequence[datetime],
            allocation_option: ALLOCATION_OPTION,
            distributing_option: DISTRIBUTING_OPTION,
            *,
            layer: int = 0,
            resolution: float = 0.5,
        ) -> tuple[River | None, Drainage | None]: ...

Export the first function as ``imod.prepare.rasterize_isg``. A path is read
with the existing ``imod.formats.isg.read``; an already loaded ISG is used
directly. The latter avoids rereading projectfile data. ``target_grid`` is a
2-D spatial template with x/y cell-centre coordinates; its values do not
define the active domain. Preserve its coordinates and cell-size metadata.
Require finite monotonic regularly spaced centres and positive square cell
size, and support either coordinate direction consistently with the actual
grid. Extent edges are derived from centres and cell sizes, not snapped to
global multiples. Validate geometry coordinates against this same coordinate
reference system; neither API reprojects data.

``times`` are at least two strictly increasing, finite, timezone-naive
datetime edges. Output coordinate ``time`` is ``times[:-1]`` and represents
half-open periods ``[times[i], times[i+1])``; the final edge is required.
Initially reject calendars that cannot be represented by the underlying
datetime implementation instead of coercing or changing them. ``resolution``
is the positive finite horizontal sample spacing in model length units for
1-D profiles; it does not affect the analytic wall height or 2-D pixel
intersection. Document accuracy versus cost, including the default 0.5 m
assumption when model units are metres.

The dataset contains the following floating-point fields:

.. list-table::
   :header-rows: 1

   * - Field
     - Dimensions
     - Meaning
     - Units
   * - ``conductance``
     - ``time, y, x``
     - Total exfiltration C
     - L²/T
   * - ``stage``
     - ``time, y, x``
     - C-weighted stage
     - L
   * - ``infiltration_factor``
     - ``time, y, x``
     - C-weighted factor
     - dimensionless
   * - ``bottom_elevation``
     - ``y, x``
     - Minimum wet bottom
     - L

The bottom is the minimum over all requested periods, not a separate
per-period bottom. At dry cell-periods, the three time-varying fields are
NaN, including conductance; cells never wet have NaN bottom. For each wet
cell-period, expose that cell's static bottom when preparing package data.
Conductance-weighted resistance and horizontal area are internal diagnostics,
not promised public outputs; iMOD5's weighted mean wetted perimeter is not
provided. The existing comparison's 1-D effective-perimeter proxy is not the
same quantity.

The constructor rasterizes directly onto the horizontal grid of
``target_dis``; it must not regrid those results a second time. Reuse the
existing River allocation/distribution and infiltration split, extracting
shared helpers where needed rather than copying the converter. A positive
``layer`` identifies the explicit target layer; zero means allocate with the
supplied options, and a negative layer uses the existing first-active
convention. Validate layer labels and the active domain. Preserve the existing
allocation option for a drainage component above the river, and existing
bottom alignment and validation rules. Mask dry values identically across
stage, conductance and bottom. Drop an empty package and return ``None`` for
that side of the pair.

MODFLOW 6 RIV has no separate infiltration factor. For total conductance C
and factor f, use the existing split: RIV conductance ``f * C``, DRN
conductance ``(1 - f) * C`` at the river stage. Thus f=0 or f=1 can yield
only one package. Retain the existing handling for any additional drainage
resulting from allocation. Do not silently drop f or substitute a bare
``River``.

Processing design
-----------------

Place implementation helpers in ``imod.common.utilities`` and keep the
public entry point in ``imod.prepare``. Keep internal packed arrays typed;
use NumPy, pandas, xarray and existing xugrid/celltree facilities for bulk
operations. Use Numba for computation-heavy operations that cannot
reasonably be vectorized. Group related kernel arguments into typed
``NamedTuple`` structures when argument lists would otherwise become long.
Bound work and memory in spatial and period chunks; do not introduce a
Python loop over every sample, pixel or cell. Small loops over files,
segments, chunks or stress periods are acceptable when justified.

1. Validate and pack geometries, per-segment sections, calculation-point
   series, and structures. Every relevant segment must have sections and
   calculation points with required stage, bottom, resistance and
   infiltration series. Sort series and reject ambiguous duplicate
   timestamps, invalid/nonfinite values, nonpositive resistance and
   infiltration factors outside [0, 1], reporting source and segment.
   Reject mixed profile types across a network and malformed geometry.
2. Time-average the stepwise ISD2 forcing over each half-open interval using
   duration weights, extending its first and last records outside their
   range as in the spike. Interpolate stage, BTML, resistance and factor
   along each segment. Structures introduce separate upstream and downstream
   stage stations at the same chainage; interpolate the other properties
   there from calculation points, preserving the stage discontinuity.
3. For 1-D, forward-fill sections along each segment, with the first section
   extending to the segment start. Sample the footprint with flat ends;
   include every covering segment independently, including overlaps. A
   sample's elevation is period BTML plus the section's height relative to
   its minimum. Weight its horizontal area by the profile slope factor
   ``sqrt(1 + slope²)``. Use the sharp-bend outer-side rule from the spike.
   Do not silently truncate overlapping hits: grow the representation or
   raise an informative error if a bounded buffer is exceeded.
4. Treat consecutive equal-distance profile points at different elevations
   as vertical walls. For each forward-filled wall span, split the
   centerline at grid edges and intersect with the span. At each overlap
   midpoint, evaluate forcing and add
   ``length * clip(stage - BTML - low, 0, high - low) / resistance`` to
   its centerline cell. Walls contribute to conductance and the weighted
   stage and infiltration factor, not horizontal area or bottom. The
   midpoint rule is not an exact integral for varying forcing; assess it
   against refined cases, particularly around structures and cell edges.
5. For 2-D, intersect each input pixel with grid cells, using the exact
   overlap area. A wet piece contributes ``area / (resistance * abs(Zp))``;
   use factor 1 for Zp=0 or a section without reference height. A negative
   Zp piece additionally requires ``stage > HREF``. A section uses
   conductance-weighted centerline-cell forcing sampled at spacing at most
   half a cell, falling back to the nearest populated centerline cell if
   needed, as in the spike. If none exists, raise an error.
6. For 1-D, evaluate each footprint sample individually per period, with
   forcing interpolated exactly at its segment chainage from static station
   weights (downstream stage at a structure's chainage). A sample is wet if
   its height above the section minimum is below ``stage - BTML`` and adds
   ``area / resistance``. Forcing varies along the chainage, so samples
   rarely share forcing and grouping them (the spike uses each group's mean
   chainage) would only approximate this; use a Numba kernel over samples
   and period chunks instead. For 2-D, group pixel pieces by cell, section
   and flood status, where forcing is constant per section and period;
   sort by wetting level and use prefix sums/minima and binary searches per
   period. A sample or pixel is wet only below stage, not at equality.
   Sum conductance across overlaps and compute stage and factor
   using conductance weights. Compute the minimum elevation that is wet at
   least once across *all* chunks. Clip weighted stage up to the static
   bottom, as the analytic spike does, and record a diagnostic count.
   An inconsistent wet cell without a finite bottom must raise an error.
   Clip source geometry to the supplied grid; do not clamp outside samples
   into edge cells.

Projectfile and simulation integration
--------------------------------------

``imod.formats.prj.open_projectfile_data`` already eagerly reads ISGs. The
parser produces ``isg`` or numbered ``isg-N`` system entries containing
parallel ``isg``, ``time`` and ``layer`` lists; it also recognizes separate
``sfr`` keys. These are not ordinary ``riv`` grid entries. Extend
``GroundwaterFlowModel.from_imod5_data``, called by
``Modflow6Simulation.from_imod5_data``, to recognize ISG river systems and
call the shared conversion path after discretization and NPF exist. Preserve
the current behavior of all non-ISG keys and the existing public method
arguments. SFR routing networks are not ISG river packages and are outside
this design: leave their existing handling unchanged and document that this
work does not add SFR conversion.

For each ISG system, assemble the intervals into one time-varying River and
one Drainage package, dropping either if empty. Preserve system identity and
construct distinct, deterministic package keys; if a key collides with an
existing project package, raise rather than overwrite it. Validate parallel
list lengths and layer changes.

Resolve project entry activation before rasterization. A ``None`` timestamp
is a static initial entry; dated entries replace it at their timestamps and
are forward-filled. Expand the parser's 1899 repeat-alias dates annually
across the simulation range, including the preceding occurrence needed at
the start; merge them with concrete dates in chronological order. Each event
replaces the preceding selection. Reject duplicate activation times, multiple
static entries, invalid annual occurrences such as February 29 in a
non-leap year, and any case with no unambiguous active entry at the start.
Unsupported or ambiguous combinations raise with the system and time.

If an entry transition falls inside a requested period, fail with its time
and system rather than blending two different geometries implicitly.
Process contiguous active intervals of each selected ISG, then combine the
minimum wet bottom across *active* intervals for that system, so inactive
files and chunk boundaries cannot change the bottom. Apply each interval's
specified layer according to the constructor rules and assemble the
resulting layered arrays along time, preserving dry masks. Handle a changing
layer explicitly; never apply a single layer silently to all entries.

Use the simulation import's supplied ``times`` as rasterization period
edges. ``create_time_discretization`` may add other packages' timestamps:
the rasterized ISG values then remain stepwise constant within their
requested interval, rather than being recomputed for the shorter periods.
Document this distinction; users needing independently averaged ISG values
at those boundaries must include them in ``times``.

Deliberate deviations and known discrepancies
---------------------------------------------

* 1-D conductance is distributed by footprint sampling rather than iMOD5's
  centerline-and-brush distribution. The analytic wall contribution is
  intentionally assigned to the centerline cell.
* Cells may become dry, rather than enforcing iMOD5's minimum depth.
* Bottom is the lowest elevation wet in any requested period, rather than
  iMOD5's period-specific conductance-weighted bottom. Overlapping 2-D
  pixels and 1-D segments all contribute conductance; the lowest wet
  elevation determines bottom instead of averaging overlapping bottoms.
* Time averaging integrates a piecewise-constant series over half-open
  periods; iMOD5's tested ``IAVERAGE=1`` includes its end-date record.
  The end-minus-one-day adjustment in the comparison is specific to daily
  inputs, not a general equivalence for irregular records.
* The structured target extent is explicit, and outside geometry is clipped.
  The spike's point-to-cell helper clamps out-of-grid positions; correcting
  that for a user-supplied grid is intentional, not iMOD5 equivalence.

In the representative comparisons, spike total conductance was 0.29–3.78%
lower for IBRAHYM and 0.079–0.715% lower for Rivierenland. The 1-D stage
outlier near a structure and the 2-D infiltration-factor disagreement
remain unexplained; neither is an accepted semantic rule or evidence of
general equivalence. Mean wetted perimeter was not compared like-for-like.
The numerical precision observed on these datasets was considered
sufficient for now, not a universal acceptance tolerance.

Verification, performance and documentation
-------------------------------------------

* Unit-test exact small cases for profile forward fill, sloping and vertical
  walls, flat ends, sharp bends, overlaps, grid edges and clipping;
  include dry/equality thresholds and no silent overflow. Test 2-D exact
  pixel overlap, Zp signs and zero, HREF equality, and nearest-centerline
  fallback. Compare wall midpoint results with refined references where
  forcing varies or structures lie inside a piece.
* Test time-weighted irregular records, first/last extrapolation, changing
  BTML/resistance/factor, structures, period chunking and minimum bottom
  across chunks. Test validation for missing profiles/forcing, mixed
  sections, invalid grid, times, resistance and factors.
* Test standalone results, layer allocation, f=0/1/intermediate and
  complementary DRN, all-dry outputs, inactive cells, and both package
  return values. Exercise project systems, multiple files, activation
  boundaries, repeat handling, layer changes, collisions and preservation
  of existing RIV and SFR handling.
* Retain the documented IBRAHYM and Rivierenland comparisons as optional,
  reproducible integration benchmarks: 25 m grids, 24 periods, settings,
  executable version, tolerances and limitations as in the spike notes.
  Do not make external iMOD5 executables or large datasets a mandatory unit
  test dependency. Compare fields, footprints and totals, not just totals.
* Profile and measure end-to-end wall time and peak memory, including a
  cold JIT run and a warm-cache run, using fixed thread counts and the same
  output scope. The existing warm-cache medians (21.03 s vs 45.57 s for
  1-D; 43.44 s vs 140.60 s for 2-D) have unequal workload and timing
  boundaries and are directional baselines only, not a speed guarantee.
* Document public signatures, dimensions, units, averaging, grid and error
  restrictions, deliberate differences, and the RIV/DRN pair in API
  reference and a runnable example; add a changelog entry when implemented.
  No new dependency or breaking change is authorized by this design.
