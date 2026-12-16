# ISG Rasterization and MF6 Conversion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rasterize iMOD5 ISG river networks to stage-dependent gridded fields (`imod.prepare.rasterize_isg`), build RIV/DRN pairs from them (`River.from_imod5_isg`), and convert ISG systems in `GroundwaterFlowModel.from_imod5_data`.

**Architecture:** One shared calculation path: validate/pack ISG -> time-average forcing -> 1-D footprint samples + analytic walls, or 2-D pixel pieces -> per-cell/section grouping with sorted wetting levels and prefix sums per period -> planar Dataset. The MF6 constructor reuses the existing River allocation/infiltration split; project import calls the constructor per contiguous active interval.

**Tech Stack:** NumPy, pandas, xarray, Numba (kernels in `imod.common.utilities`, typed `NamedTuple` args), existing `imod.formats.isg.read`, xugrid/celltree where useful.

**Spec:** `docs/superpowers/specs/2026-12-09-isg-rasterization-design.rst` (reference spike: `C:\Users\engelen\projects_wdir\imod-python\imod5_converter\isg\spike_isg_wetted_analytic.py`, `spike_isg_wetted.py`, `ISG_bathymetry_spike.md`). Executors read the spec and the spike for the sharp-bend rule, forcing extrapolation and 2-D fallback details.

## Global Constraints

- Structured, planar, axis-aligned, regular **square** grids only; DISV, rotated, nonuniform, rectangular cells raise a clear error.
- No new dependency; no breaking public API change; non-ISG and SFR conversion behaviour unchanged (SFR stays unconverted; keep the skip warning for `sfr` keys only).
- `times`: >= 2 strictly increasing, finite, timezone-naive datetimes; output `time = times[:-1]`, half-open periods.
- `resolution`: positive finite, default `0.5` (model length units); affects 1-D sampling only.
- Output Dataset fields: `conductance`, `stage`, `infiltration_factor` (`time, y, x`), `bottom_elevation` (`y, x`), all float; dry -> NaN (incl. conductance); never-wet bottom -> NaN.
- Wet strictly below stage (equality is dry). Clip geometry to grid; never clamp outside points into edge cells.
- No Python loop per sample/pixel/cell; loops over files/segments/chunks/periods allowed. Bound memory with spatial and period chunks.
- Helpers in `imod/common/utilities/isg/`; public entry in `imod/prepare/`. Production code typed (strict mypy), NumPy docstrings.
- Overlap buffers must grow or raise; never silently truncate.

## Review Focus

1. Target grid with descending y (normal iMOD) vs ascending y: same results, coordinates preserved -> Task 1 `test_grid_direction_consistent`, Task 7 `test_coords_preserved`.
2. Network partially outside grid: outside parts contribute nothing, edge cells not inflated -> Task 4 `test_clip_outside_geometry`.
3. Stage exactly equal to a sample/pixel level or HREF: dry -> Task 4 `test_equality_is_dry`, Task 6 `test_href_equality_dry`.
4. Project ISG entry whose activation date falls inside a requested period: raises naming system and time -> Task 9 `test_transition_inside_period_raises`.
5. Generated package key collides with existing project package: raises, no overwrite -> Task 9 `test_key_collision_raises`.

---

## File Structure

- Create `imod/common/utilities/isg/__init__.py` — internal package.
- Create `imod/common/utilities/isg/validation.py` — grid/times/resolution validation; ISG packing (`PackedNetwork`).
- Create `imod/common/utilities/isg/forcing.py` — time-averaging ISD2 series, chainage interpolation, structures.
- Create `imod/common/utilities/isg/profile1d.py` — 1-D footprint sampling, slope weights, sharp-bend rule, analytic walls (Numba).
- Create `imod/common/utilities/isg/profile2d.py` — 2-D pixel/cell exact overlap, Zp/HREF rules, centerline forcing fallback.
- Create `imod/common/utilities/isg/aggregate.py` — grouping, sort by wetting level, prefix sums, per-period wetness, bottom min across chunks, stage clipping.
- Create `imod/common/utilities/isg/activation.py` — project entry activation resolution.
- Create `imod/prepare/isg.py` — `rasterize_isg`; export in `imod/prepare/__init__.py`.
- Modify `imod/mf6/riv.py` — add `River.from_imod5_isg`; extract shared helper from `from_imod5_data` (line ~441).
- Modify `imod/mf6/model_gwf.py:338-344` and river import block (~409-428) — ISG system conversion.
- Tests: `imod/tests/test_prepare/test_isg_rasterize/`, `imod/tests/test_mf6/test_mf6_riv_isg.py`, `imod/tests/test_mf6/test_import_isg.py`; fixtures `imod/tests/fixtures/isg_fixtures.py` (build small ISGs in memory; see `imod/formats/isg/README.md`, `isg.py`, `views.py` for the ISG object/writer).
- Docs: `docs/api/prepare.rst`, `docs/api/mf6.rst`, `docs/api/changelog.rst` ([Unreleased]), example `examples/prepare/isg_rasterization.py`.

---

### Task 1: Input validation (grid, times, resolution)

**Files:** Create `imod/common/utilities/isg/__init__.py`, `validation.py`; Test `imod/tests/test_prepare/test_isg_rasterize/test_validation.py`

**Interfaces — Produces:**
- `class GridSpec(NamedTuple): xmin: float; xmax: float; ymin: float; ymax: float; cellsize: float; nrow: int; ncol: int; y_descending: bool; x_descending: bool`
- `validate_target_grid(target_grid: xr.DataArray) -> GridSpec` — 2-D (y, x), finite, monotonic, regular, square, positive size; edges = centres ± half cell (no snapping).
- `validate_times(times: Sequence[datetime]) -> np.ndarray` (datetime64[ns]) — rejects <2, non-increasing, tz-aware, NaT, unrepresentable.
- `validate_resolution(resolution: float) -> float`.

- [ ] Step 1: tests: `test_valid_grid_descending_y`, `test_grid_direction_consistent`, `test_rectangular_cells_raise`, `test_nonuniform_raises`, `test_nonfinite_coords_raise`, `test_times_requires_two`, `test_times_not_increasing_raises`, `test_times_tzaware_raises`, `test_resolution_nonpositive_raises` (each `pytest.raises(ValueError, match=...)`).
- [ ] Step 2: `pixi run pytest imod/tests/test_prepare/test_isg_rasterize/test_validation.py` — FAIL (import error).
- [ ] Step 3: implement.
- [ ] Step 4: rerun — PASS.
- [ ] Step 5: commit `feat(isg): validate grid, times and resolution`.

### Task 2: Pack and validate ISG network

**Files:** Modify `validation.py`; Test `test_pack.py`; Create `imod/tests/fixtures/isg_fixtures.py` (`isg_1d_straight`, `isg_1d_bend`, `isg_2d_simple`, `isg_with_structure`).

**Interfaces — Produces:**
- `load_isg(isg: ISG | str | PathLike[str]) -> ISG` (paths via `imod.formats.isg.read`).
- `class PackedNetwork(NamedTuple)`: segment vertices (`seg_offsets`, `xy`), `profile_kind: Literal["1d", "2d"]`, sections (chainage, offsets, distance/level arrays or pixel grids + Zp/HREF), calc points (chainage, series times/values for stage, bottom, resistance, factor), structures (chainage, up/down stage series).
- `pack_network(isg: ISG) -> PackedNetwork`.

- [ ] Step 1: tests: `test_pack_1d_ok`, `test_missing_sections_raises` (match segment id), `test_missing_calc_points_raises`, `test_duplicate_timestamp_raises`, `test_nonpositive_resistance_raises`, `test_factor_outside_01_raises`, `test_mixed_profile_types_raises`, `test_malformed_geometry_raises`, `test_series_sorted`.
- [ ] Steps 2–4: FAIL / implement / PASS.
- [ ] Step 5: commit `feat(isg): pack and validate ISG networks`.

### Task 3: Forcing time-averaging and chainage interpolation

**Files:** Create `forcing.py`; Test `test_forcing.py`

**Interfaces — Produces:**
- `time_average_stepwise(series_times: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray` — duration-weighted mean over `[edges[i], edges[i+1])`; first/last record extended.
- `class Forcing(NamedTuple): chainage: np.ndarray; stage, bottom, resistance, factor: np.ndarray (n_period, n_station); seg_offsets: np.ndarray`
- `build_forcing(net: PackedNetwork, edges: np.ndarray) -> Forcing` — structures add up/downstream stage stations at equal chainage; other properties interpolated from calc points.
- `interpolate_forcing(forcing: Forcing, seg: np.ndarray, chainage: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` (vectorized; `side` selects up/down at a structure).

- [ ] Step 1: tests: `test_irregular_records_weighted` (day 0 → 1, day 3 → 4; period [day 0, day 6) → 2.5), `test_first_last_extrapolation`, `test_change_inside_period`, `test_linear_chainage_interpolation`, `test_structure_stage_discontinuity`.
- [ ] Steps 2–4; Step 5 commit `feat(isg): time-average and interpolate forcing`.

### Task 4: 1-D footprint sampling and aggregation core

**Files:** Create `profile1d.py`, `aggregate.py`; Test `test_profile1d.py`, `test_aggregate.py`

**Interfaces — Produces:**
- `class Samples(NamedTuple): cell: np.ndarray; section: np.ndarray; level_rel: np.ndarray; area: np.ndarray; seg: np.ndarray; chainage: np.ndarray` (level relative to section minimum; area already × `sqrt(1 + slope**2)`).
- `sample_1d_footprint(net: PackedNetwork, grid: GridSpec, resolution: float, bbox: tuple[float, float, float, float]) -> Samples` — forward-fill sections (first extends to segment start), flat ends, overlaps counted independently, spike's sharp-bend outer-side rule, clip to grid; growable buffer or explicit raise.
- `class PartialSums(NamedTuple): cond, stage_w, factor_w: np.ndarray (n_period, n_cell); bottom: np.ndarray (n_cell,)`
- `aggregate_periods(samples: Samples, forcing: Forcing, n_cell: int) -> PartialSums` — group (cell, section), sort by level, prefix sums, `np.searchsorted(..., side="left")` for strict wetness; `merge(a, b) -> PartialSums`; `finalize(sums, grid, template, time) -> xr.Dataset` (clip stage up to bottom, NaN dry, log clip count, raise on wet cell without finite bottom).

- [ ] Step 1: tests: `test_forward_fill_sections`, `test_sloping_wall_area_factor`, `test_flat_ends`, `test_sharp_bend_outer_side`, `test_overlapping_segments_both_count`, `test_grid_edge_split`, `test_clip_outside_geometry`, `test_equality_is_dry`, `test_buffer_overflow_not_silent`, `test_bottom_min_across_chunks`.
- [ ] Steps 2–4; commit `feat(isg): 1-D footprint sampling and aggregation`.

### Task 5: Analytic vertical walls

**Files:** Modify `profile1d.py`; Test `test_walls.py`

**Interfaces — Produces:** `wall_contributions(net: PackedNetwork, forcing: Forcing, grid: GridSpec) -> PartialSums` (bottom all +inf) — equal-distance consecutive points with different levels are walls; split centerline at grid edges; midpoint forcing; `length * clip(stage - btml - low, 0, high - low) / resistance`; centerline cell only.

- [ ] Step 1: tests: `test_wall_partial_wet`, `test_wall_fully_wet_capped`, `test_wall_dry_zero`, `test_wall_split_at_cell_edge`, `test_wall_no_area_or_bottom`, `test_wall_midpoint_vs_refined` (varying forcing + structure inside piece vs 1000-subdivision reference; assert and document tolerance).
- [ ] Steps 2–4; commit `feat(isg): analytic wall conductance`.

### Task 6: 2-D pixel cross-sections

**Files:** Create `profile2d.py`; Test `test_profile2d.py`

**Interfaces — Produces:** `pixel_pieces(net: PackedNetwork, grid: GridSpec, bbox) -> Samples` plus `zp`, `href`, `flood` arrays (exact overlap area); `centerline_forcing_2d(net, forcing, grid) -> Forcing`-per-section (centerline sampled at ≤ half cell, C-weighted, nearest populated centerline cell fallback, raise if none). Conductance `area / (resistance * abs(Zp))`; factor 1 if Zp == 0 or no HREF; negative Zp also requires `stage > HREF`.

- [ ] Step 1: tests: `test_exact_pixel_overlap`, `test_zp_positive`, `test_zp_negative_requires_href`, `test_href_equality_dry`, `test_zp_zero_uses_one`, `test_nearest_centerline_fallback`, `test_no_centerline_raises`.
- [ ] Steps 2–4; commit `feat(isg): 2-D pixel cross-sections`.

### Task 7: Public `imod.prepare.rasterize_isg`

**Files:** Create `imod/prepare/isg.py`; Modify `imod/prepare/__init__.py`; Test `test_rasterize_isg.py`

**Interfaces — Produces:** `rasterize_isg(isg: ISG | str | PathLike[str], target_grid: xr.DataArray, times: Sequence[datetime], *, resolution: float = 0.5) -> xr.Dataset` — chunk over space and periods; preserve target coords (incl. `dx`, `dy`).

- [ ] Step 1: tests: `test_dataset_fields_dims_dtype`, `test_dry_masks_nan`, `test_path_and_object_equal`, `test_chunking_invariant` (tiny chunks == single chunk), `test_coords_preserved`, `test_all_dry`.
- [ ] Steps 2–4; commit `feat(prepare): add rasterize_isg`.

### Task 8: `River.from_imod5_isg`

**Files:** Modify `imod/mf6/riv.py` (extract helper from `from_imod5_data` taking planar stage/cond/bottom/infiltration + layer, returning `(River | None, Drainage | None)`); Test `imod/tests/test_mf6/test_mf6_riv_isg.py`

**Interfaces — Produces:** `River.from_imod5_isg(cls, isg, target_dis: StructuredDiscretization, target_npf: NodePropertyFlow, times, allocation_option, distributing_option, *, layer: int = 0, resolution: float = 0.5) -> tuple[River | None, Drainage | None]`. Rasterize on `target_dis` grid (no regrid); broadcast bottom to wet cell-periods; identical NaN mask for stage/cond/bottom; reuse `_separate_infiltration_data`, `_allocate_and_distribute_planar_data`, `rise_bottom_elevation_if_needed`, `_create_drain_from_leftover_riv_imod5_data`, `mask_package__drop_if_empty`. Raise for `VerticesDiscretization`.

- [ ] Step 1: tests: `test_factor_one_only_riv`, `test_factor_zero_only_drn`, `test_intermediate_split_sums_to_total`, `test_layer_positive_explicit`, `test_layer_negative_first_active`, `test_invalid_layer_raises`, `test_inactive_cells_masked`, `test_all_dry_returns_none_none`, `test_disv_raises`.
- [ ] Steps 2–4; also `pixi run pytest imod/tests/test_mf6/test_mf6_riv.py` stays green; commit `feat(mf6): River.from_imod5_isg`.

### Task 9: Project-file activation and GWF import

**Files:** Create `imod/common/utilities/isg/activation.py`; Modify `imod/mf6/model_gwf.py:338-344` (warn only for `sfr`) and after river import (~428); Test `imod/tests/test_mf6/test_import_isg.py`

**Interfaces — Produces:**
- `resolve_activation(system: str, entry_times: list[datetime | None], sim_start: datetime, sim_end: datetime) -> list[tuple[datetime, int]]` — expands 1899 repeat dates yearly incl. preceding occurrence.
- `active_intervals(system: str, events: list[tuple[datetime, int]], edges: np.ndarray) -> list[tuple[int, int, int]]` (entry index, first period, end period exclusive); raises on transition inside a period.
- Keys `f"{system}riv"` / `f"{system}drn"` (e.g. `isg-1riv`); raise on collision. Bottom = min over active intervals per system; concat along time preserving dry masks.

- [ ] Step 1: tests: `test_static_then_dated`, `test_repeat_alias_annual`, `test_feb29_nonleap_raises`, `test_duplicate_activation_raises`, `test_multiple_static_raises`, `test_no_active_at_start_raises`, `test_transition_inside_period_raises`, `test_list_length_mismatch_raises`, `test_layer_change_between_entries`, `test_bottom_min_over_active_only`, `test_key_collision_raises`, `test_riv_and_sfr_handling_preserved`, `test_simulation_from_imod5_with_isg`.
- [ ] Steps 2–4; `pixi run pytest imod/tests/test_mf6 -k imod5`; commit `feat(mf6): convert ISG systems in from_imod5_data`.

### Task 10: Docs, example, benchmarks, final checks

**Files:** `docs/api/prepare.rst`, `docs/api/mf6.rst`, `docs/api/changelog.rst`, `examples/prepare/isg_rasterization.py`; optional benchmark `imod/tests/test_prepare/test_isg_rasterize/test_isg_benchmark.py` marked `user_acceptance` (IBRAHYM/Rivierenland, 25 m, 24 periods; skip without data).

- [ ] Document signatures, dims, units, averaging, grid restrictions, deviations, RIV/DRN pair, `times` vs extra TDIS timestamps, resolution accuracy/cost, no SFR conversion.
- [ ] `pixi run lint`, `pixi run mypy_lint`, `pixi run unittests`, `pixi run docs` — all pass.
- [ ] Profile cold/warm JIT wall time and peak memory with fixed threads; record results.
- [ ] Commit `docs: ISG rasterization`.
