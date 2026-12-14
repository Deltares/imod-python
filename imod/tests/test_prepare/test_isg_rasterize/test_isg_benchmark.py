"""
Optional integration benchmark against iMOD5 ISGGRID output.

Compares :func:`imod.prepare.rasterize_isg` against previously generated
iMOD5 5.6.1 ``ISGGRID`` reference output for the IBRAHYM (1-D profiles) and
Rivierenland (2-D profiles) datasets: 25 m grids and 24 periods (daily for
IBRAHYM, monthly for Rivierenland). The target grid is the grid of the
reference ``COND.IDF`` of the first period, and the output is compared with
the reference by coordinates.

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

``NUMBA_NUM_THREADS`` (default 4) fixes the number of threads. The test
prints, per case, the wall time of a cold run (a fresh process with an
empty Numba cache, so including JIT compilation) and of a warm run, the
peak memory (peak resident set size of the cold process if ``psutil`` is
installed, and the ``tracemalloc`` peak of NumPy allocations; Numba-internal
allocations are not traced), and per period the footprint overlap, the
total conductance difference and per-cell difference statistics.

The deliberate deviations from iMOD5 (see the Notes of
:func:`imod.prepare.rasterize_isg`) mean a tight per-cell tolerance is not
expected to hold everywhere. The test checks that the wet footprints overlap,
that per-period total conductance is within a few percent and that the
median per-cell stage and infiltration factor differences are small. For
reference, the spike's total conductance was 0.29-3.78% lower than iMOD5's
for IBRAHYM and 0.079-0.715% lower for Rivierenland.
"""

import json
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import imod
from imod.prepare import rasterize_isg

#: Output variable and the matching iMOD5 IDF name.
FIELDS = {
    "conductance": "COND",
    "stage": "STAGE",
    "infiltration_factor": "INFFCT",
    "bottom_elevation": "BOTTOM",
}
#: Minimum intersection over union of the rasterized and reference wet
#: footprints. Cells may become dry rather than keeping iMOD5's minimum depth
#: (and vice versa), which lowers the overlap for IBRAHYM to about 0.85 in
#: the later periods, as for the spike.
MIN_FOOTPRINT_IOU = 0.8
#: Maximum relative difference of the per-period total conductance.
MAX_TOTAL_RELDIFF = 0.05
#: Maximum median absolute per-cell difference on common wet cells.
MAX_MEDIAN_ABSDIFF = {"stage": 0.05, "infiltration_factor": 0.01}
NUM_THREADS = int(os.environ.get("NUMBA_NUM_THREADS", "4"))


class Case(NamedTuple):
    name: str
    isg_env: str
    reference_env: str
    periods: pd.DatetimeIndex


CASES = (
    Case(
        name="ibrahym",
        isg_env="IMOD_ISG_IBRAHYM",
        reference_env="IMOD_ISG_IBRAHYM_REFERENCE",
        periods=pd.date_range("1996-01-01", "1996-01-25", freq="D"),
    ),
    Case(
        name="rivierenland",
        isg_env="IMOD_ISG_RIVIERENLAND",
        reference_env="IMOD_ISG_RIVIERENLAND_REFERENCE",
        periods=pd.date_range("2016-01-01", "2018-01-01", freq="MS"),
    ),
)

_COLD_RUN = """
import json, sys, time
import imod
from imod.prepare import rasterize_isg
isg_path, template_path, times = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
template = imod.idf.open(template_path).squeeze(drop=True)
times = [__import__("datetime").datetime.fromisoformat(t) for t in times]
start = time.perf_counter()
rasterize_isg(isg_path, template, times)
elapsed = time.perf_counter() - start
try:
    import psutil
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
except ImportError:
    peak = None
print(json.dumps({"elapsed": elapsed, "peak": peak}))
"""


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


def _read_idf(path: Path) -> xr.DataArray:
    return imod.idf.open(path).squeeze(drop=True).compute()


def _cold_run(
    isg_path: Path, template_path: Path, times: list[str], cache_dir: Path
) -> dict[str, float | None]:
    env = {
        **os.environ,
        "NUMBA_NUM_THREADS": str(NUM_THREADS),
        "NUMBA_CACHE_DIR": str(cache_dir),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _COLD_RUN,
            str(isg_path),
            str(template_path),
            json.dumps(times),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _footprint_iou(actual: np.ndarray, reference: np.ndarray) -> float:
    actual_wet = np.isfinite(actual)
    reference_wet = np.isfinite(reference)
    union = int((actual_wet | reference_wet).sum())
    if union == 0:
        return 1.0
    return int((actual_wet & reference_wet).sum()) / union


def _cell_stats(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    common = np.isfinite(actual) & np.isfinite(reference)
    if not common.any():
        return dict.fromkeys(("median", "p95", "max", "rel_median", "rel_p95"), np.nan)
    a = actual[common]
    r = reference[common]
    absdiff = np.abs(a - r)
    nonzero = r != 0.0
    reldiff = absdiff[nonzero] / np.abs(r[nonzero])
    return {
        "median": float(np.median(absdiff)),
        "p95": float(np.percentile(absdiff, 95)),
        "max": float(absdiff.max()),
        "rel_median": float(np.median(reldiff)) if reldiff.size else np.nan,
        "rel_p95": float(np.percentile(reldiff, 95)) if reldiff.size else np.nan,
    }


def _gib(value: float | None) -> str:
    return "n/a" if value is None else f"{value / 2**30:.2f} GiB"


@pytest.mark.user_acceptance
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_isg_rasterize_matches_isggrid(case: Case, tmp_path: Path) -> None:
    resolved = _resolve(case)
    if resolved is None:
        pytest.skip(
            f"Set ${case.isg_env} and ${case.reference_env} to run the "
            f"{case.name} ISGGRID benchmark."
        )
    isg_path, reference_dir = resolved
    first = reference_dir / f"{case.periods[0]:%Y%m%d}"
    if not (first / "COND.IDF").is_file():
        pytest.skip(f"No reference output for {case.name} at {first}")

    template_path = first / "COND.IDF"
    template = _read_idf(template_path)
    times = list(case.periods.to_pydatetime())

    cold = _cold_run(
        isg_path,
        template_path,
        [t.isoformat() for t in times],
        tmp_path / "numba_cache",
    )
    numba.set_num_threads(min(NUM_THREADS, numba.config.NUMBA_NUM_THREADS))
    tracemalloc.start()
    rasterize_isg(isg_path, template, times)
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = time.perf_counter()
    ds = rasterize_isg(isg_path, template, times)
    warm = time.perf_counter() - start
    print(
        f"\n{case.name}: grid {template.shape}, {len(times) - 1} periods, "
        f"{numba.get_num_threads()} threads; cold {cold['elapsed']:.2f} s, "
        f"warm {warm:.2f} s; peak RSS (cold process) {_gib(cold['peak'])}, "
        f"tracemalloc peak {_gib(traced_peak)}"
    )
    assert ds.sizes["time"] == len(times) - 1

    failures: list[str] = []
    print(
        "period      IoU    bot.IoU  total diff  cond rel med/p95  "
        "stage abs med/p95/max      inffct abs med/p95/max  bottom abs med/p95"
    )
    for index, start_time in enumerate(case.periods[:-1]):
        folder = reference_dir / f"{start_time:%Y%m%d}"
        if not folder.is_dir():
            continue
        period = ds.isel(time=index)
        actual: dict[str, np.ndarray] = {}
        reference: dict[str, np.ndarray] = {}
        for field, idf_name in FIELDS.items():
            ref = _read_idf(folder / f"{idf_name}.IDF")
            act, ref = xr.align(period[field], ref, join="exact")
            actual[field] = act.to_numpy()
            reference[field] = ref.to_numpy()

        iou = _footprint_iou(actual["conductance"], reference["conductance"])
        # The bottom elevation is static (lowest wet over all periods) while
        # iMOD5 writes it per period: compare it on this period's wet cells.
        bottom = np.where(
            np.isfinite(actual["conductance"]), actual["bottom_elevation"], np.nan
        )
        bottom_iou = _footprint_iou(bottom, reference["bottom_elevation"])
        reference_total = float(np.nansum(reference["conductance"]))
        total_diff = (
            float(np.nansum(actual["conductance"])) - reference_total
        ) / reference_total
        cond = _cell_stats(actual["conductance"], reference["conductance"])
        stage = _cell_stats(actual["stage"], reference["stage"])
        factor = _cell_stats(
            actual["infiltration_factor"], reference["infiltration_factor"]
        )
        bottom_stats = _cell_stats(bottom, reference["bottom_elevation"])
        print(
            f"{start_time:%Y-%m-%d}  {iou:.4f}  {bottom_iou:.4f}  "
            f"{total_diff:+9.3%}  {cond['rel_median']:.4f}/{cond['rel_p95']:.4f}  "
            f"{stage['median']:.4f}/{stage['p95']:.4f}/{stage['max']:7.3f}  "
            f"{factor['median']:.4f}/{factor['p95']:.4f}/{factor['max']:.3f}  "
            f"{bottom_stats['median']:.4f}/{bottom_stats['p95']:.4f}"
        )

        label = f"{case.name} {start_time:%Y-%m-%d}"
        if iou < MIN_FOOTPRINT_IOU:
            failures.append(f"{label}: footprint IoU {iou:.3f}")
        if bottom_iou < MIN_FOOTPRINT_IOU:
            failures.append(f"{label}: bottom footprint IoU {bottom_iou:.3f}")
        if abs(total_diff) > MAX_TOTAL_RELDIFF:
            failures.append(f"{label}: total conductance differs {total_diff:.2%}")
        for field, stats in (("stage", stage), ("infiltration_factor", factor)):
            if not stats["median"] <= MAX_MEDIAN_ABSDIFF[field]:
                failures.append(
                    f"{label}: median {field} difference {stats['median']:.4f}"
                )
    assert not failures, "\n".join(failures)
