"""
Optional integration benchmark against iMOD5 ISGGRID output.

Compares :func:`imod.prepare.rasterize_isg` against previously generated
iMOD5 5.6.1 ``ISGGRID`` reference output for the IBRAHYM and Rivierenland
datasets described in the ISG rasterization design notes and the
``ISG_bathymetry_spike.md`` / ``compare_isggrid.py`` spike notes: 25 m target
grids and 24 periods (daily for IBRAHYM, monthly for Rivierenland).

This test is marked ``user_acceptance`` and is skipped unless both the ISG
input and the reference output directory are available for a case, so it
never requires an iMOD5 executable or committed data. Set the following
environment variables to run it for a case:

* ``IMOD_ISG_IBRAHYM`` -- path to the IBRAHYM RIV ISG file (e.g.
  ``SOBEK_GRM_wp.ISG``).
* ``IMOD_ISG_IBRAHYM_REFERENCE`` -- directory with one subdirectory per
  period start date (``YYYYMMDD``), each containing ``COND.IDF``,
  ``STAGE.IDF``, ``BOTTOM.IDF`` and ``INFFCT.IDF`` produced by iMOD5's
  ``ISGGRID`` batch function with ``CELL_SIZE=25.0``, ``IAVERAGE=1``,
  ``ICDIST=1``, daily periods from 1996-01-01 to 1996-01-25.
* ``IMOD_ISG_RIVIERENLAND`` / ``IMOD_ISG_RIVIERENLAND_REFERENCE`` --
  analogous, for the Rivierenland RIV ISG, with monthly periods from
  2016-01-01 to 2018-01-01 (24 months).

The known deliberate deviations from iMOD5 (see the ISG rasterization
design notes) mean a tight per-cell tolerance is not expected to hold
everywhere; this test instead checks that the wet footprint overlaps
closely and that per-period totals are within a few percent, consistent
with the representative comparisons recorded there (0.29-3.78% lower for
IBRAHYM, 0.079-0.715% lower for Rivierenland).
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import imod
from imod.prepare import rasterize_isg

#: Field name in the rasterizer output, and the matching iMOD5 IDF name.
FIELDS = {
    "conductance": "COND",
    "stage": "STAGE",
    "infiltration_factor": "INFFCT",
}
#: Minimum fraction of overlap between the rasterized and reference wet
#: footprint (intersection over union of finite conductance cells).
MIN_FOOTPRINT_IOU = 0.95
#: Maximum relative difference of the per-period total conductance.
MAX_TOTAL_RELDIFF = 0.05


class Case(NamedTuple):
    name: str
    isg_env: str
    reference_env: str
    periods: pd.DatetimeIndex
    check_indices: tuple[int, ...]


CASES = (
    Case(
        name="ibrahym",
        isg_env="IMOD_ISG_IBRAHYM",
        reference_env="IMOD_ISG_IBRAHYM_REFERENCE",
        periods=pd.date_range("1996-01-01", "1996-01-25", freq="D"),
        check_indices=(0, 11, 23),
    ),
    Case(
        name="rivierenland",
        isg_env="IMOD_ISG_RIVIERENLAND",
        reference_env="IMOD_ISG_RIVIERENLAND_REFERENCE",
        periods=pd.date_range("2016-01-01", "2018-01-01", freq="MS"),
        check_indices=(0, 11, 23),
    ),
)


def _resolve(case: Case) -> tuple[Path, Path] | None:
    isg_value = os.environ.get(case.isg_env)
    reference_value = os.environ.get(case.reference_env)
    if not isg_value or not reference_value:
        return None
    isg_path = Path(isg_value)
    reference_dir = Path(reference_value)
    if not isg_path.is_file() or not reference_dir.is_dir():
        return None
    return isg_path, reference_dir


def _target_grid(isg_path: Path, cellsize: float) -> xr.DataArray:
    network = imod.isg.read(isg_path)
    xmin, ymin, xmax, ymax = network.geodataframe().total_bounds
    return imod.util.empty_2d(cellsize, xmin, xmax, -cellsize, ymin, ymax)


def _read_idf(folder: Path, name: str) -> np.ndarray:
    return imod.idf.open(folder / f"{name}.IDF").compute().values


def _footprint_iou(actual: np.ndarray, reference: np.ndarray) -> float:
    actual_wet = np.isfinite(actual)
    reference_wet = np.isfinite(reference)
    union = int((actual_wet | reference_wet).sum())
    if union == 0:
        return 1.0
    intersection = int((actual_wet & reference_wet).sum())
    return intersection / union


@pytest.mark.user_acceptance
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_isg_rasterize_matches_isggrid(case: Case) -> None:
    resolved = _resolve(case)
    if resolved is None:
        pytest.skip(
            f"Set ${case.isg_env} and ${case.reference_env} to run the "
            f"{case.name} ISGGRID benchmark."
        )
    isg_path, reference_dir = resolved

    cellsize = 25.0
    target = _target_grid(isg_path, cellsize)
    times = list(case.periods.to_pydatetime())
    ds = rasterize_isg(isg_path, target, times, resolution=0.5)

    assert ds.sizes["time"] == len(case.periods) - 1

    for index in case.check_indices:
        start = case.periods[index]
        folder = reference_dir / f"{start:%Y%m%d}"
        if not folder.is_dir():
            pytest.skip(f"No reference output for {case.name} at {folder}")

        period = ds.isel(time=index)
        for field, idf_name in FIELDS.items():
            actual = period[field].to_numpy().ravel()
            reference = _read_idf(folder, idf_name).ravel()
            assert actual.shape == reference.shape, (
                f"{case.name} {field} at {start.date()}: grid shape mismatch"
            )

            iou = _footprint_iou(actual, reference)
            assert iou >= MIN_FOOTPRINT_IOU, (
                f"{case.name} {field} at {start.date()}: wet footprint "
                f"overlap {iou:.3f} below {MIN_FOOTPRINT_IOU}"
            )

        actual_cond = period["conductance"].to_numpy()
        reference_cond = _read_idf(folder, "COND")
        actual_total = float(np.nansum(actual_cond))
        reference_total = float(np.nansum(reference_cond))
        reldiff = abs(actual_total - reference_total) / reference_total
        assert reldiff <= MAX_TOTAL_RELDIFF, (
            f"{case.name} total conductance at {start.date()}: "
            f"{actual_total:g} vs iMOD5 {reference_total:g} "
            f"({reldiff:.1%} relative difference)"
        )

        bottom = ds["bottom_elevation"].to_numpy().ravel()
        reference_bottom = _read_idf(folder, "BOTTOM").ravel()
        bottom_iou = _footprint_iou(bottom, reference_bottom)
        assert bottom_iou >= MIN_FOOTPRINT_IOU, (
            f"{case.name} bottom_elevation at {start.date()}: wet footprint "
            f"overlap {bottom_iou:.3f} below {MIN_FOOTPRINT_IOU}"
        )
