"""
Writing a list-based boundary condition computes each stress period of
dask-backed data once, and maxbound is the largest number of records.
"""

import dask
import dask.array
import numpy as np
import pytest
import xarray as xr

import imod
from imod.mf6.write_context import WriteContext

NPER = 4


def lazy_source(counter):
    """
    A dask-backed (time, layer, y, x) array with one chunk per stress period;
    every evaluation of a chunk is counted. The active cells differ per period:
    period i has 2 + i active cells.
    """
    shape = (NPER, 2, 3, 4)

    def block(block_info=None):
        counter["n"] += 1
        i = block_info[None]["chunk-location"][0]
        a = np.full((1, 2, 3, 4), np.nan)
        a.reshape(-1)[: 2 + i] = 1.0 + i
        return a

    data = dask.array.map_blocks(
        block, chunks=((1,) * NPER, (2,), (3,), (4,)), dtype=np.float64
    )
    assert data.shape == shape
    coords = {
        "time": np.array(
            ["2000-01-01", "2001-01-01", "2002-01-01", "2003-01-01"],
            dtype="datetime64[ns]",
        ),
        "layer": [1, 2],
        "y": [2.5, 1.5, 0.5],
        "x": [0.5, 1.5, 2.5, 3.5],
        "dx": 1.0,
        "dy": -1.0,
    }
    return xr.DataArray(data, coords=coords, dims=("time", "layer", "y", "x"))


@pytest.mark.parametrize("binary", [True, False])
def test_write_computes_each_period_once(tmp_path, binary):
    counter = {"n": 0}
    source = lazy_source(counter)
    # Head and conductance share the source, as e.g. heads and conductances
    # derived from one lazily computed field do.
    ghb = imod.mf6.GeneralHeadBoundary(
        head=source + 0.5, conductance=source * 10.0, concentration=None
    )
    globaltimes = source.coords["time"].values
    write_context = WriteContext(simulation_directory=tmp_path, use_binary=binary)
    # Count the evaluations of the write only (the package checks at
    # initialization are not part of it).
    counter["n"] = 0

    with dask.config.set(scheduler="synchronous"):
        ghb._write("ghb", globaltimes, write_context)

    # One evaluation per stress period: not one per variable, and no extra
    # pass over all periods to count maxbound.
    assert counter["n"] == NPER

    content = (tmp_path / "ghb.ghb").read_text()
    assert "maxbound 5" in content
    # The same maxbound as the count over all stress periods.
    assert ghb._max_active_n() == 5
    for i in range(NPER):
        assert (tmp_path / "ghb" / f"ghb-{i}.{'bin' if binary else 'dat'}").exists()


def test_write_maxbound_without_time(tmp_path):
    head = xr.DataArray(
        np.array([[[1.0, np.nan], [np.nan, 2.0]]]),
        coords={"layer": [1], "y": [1.5, 0.5], "x": [0.5, 1.5], "dx": 1.0, "dy": -1.0},
        dims=("layer", "y", "x"),
    )
    ghb = imod.mf6.GeneralHeadBoundary(head=head, conductance=head * 0.0 + 1.0)
    write_context = WriteContext(simulation_directory=tmp_path, use_binary=True)
    ghb._write("ghb", [np.datetime64("2000-01-01")], write_context)

    content = (tmp_path / "ghb.ghb").read_text()
    assert "maxbound 2" in content
    assert ghb._max_active_n() == 2
    # The temporary value does not outlive the write.
    assert getattr(ghb, "_written_maxbound", None) is None
