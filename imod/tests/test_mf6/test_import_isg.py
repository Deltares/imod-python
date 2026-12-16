"""Tests for the conversion of iMOD5 project file ISG systems."""

from copy import copy
from datetime import datetime
from typing import Any

import numpy as np
import pytest
import xarray as xr

import imod
import imod.mf6.utilities.imod5_isg as imod5_isg_module
from imod.common.utilities.isg.activation import active_intervals, resolve_activation
from imod.mf6.utilities.imod5_isg import add_isg_packages, isg_system_packages
from imod.prepare import rasterize_isg
from imod.prepare.topsystem.allocation import ALLOCATION_OPTION
from imod.prepare.topsystem.conductance import DISTRIBUTING_OPTION
from imod.tests.fixtures.isg_fixtures import make_single_segment_isg
from imod.tests.test_mf6.test_mf6_riv_isg import make_dis, make_npf

TIMES = [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)]
ALLOCATION = ALLOCATION_OPTION.stage_to_riv_bot
DISTRIBUTING = DISTRIBUTING_OPTION.by_corrected_transmissivity


def edges(times: list[datetime]) -> np.ndarray:
    return np.array(times, dtype="datetime64[ns]")


def convert(system_data: dict[str, Any], system: str = "isg-1") -> tuple[Any, Any]:
    dis = make_dis()
    return isg_system_packages(
        system, system_data, TIMES, dis, make_npf(dis), ALLOCATION, DISTRIBUTING
    )


def test_static_then_dated():
    events = resolve_activation(
        "isg-1", [None, datetime(2020, 2, 1)], TIMES[0], TIMES[-1]
    )
    assert events == [(datetime.min, 0), (datetime(2020, 2, 1), 1)]
    assert active_intervals("isg-1", events, edges(TIMES)) == [(0, 0, 1), (1, 1, 2)]

    # A dated entry before the start replaces the static entry.
    events = resolve_activation(
        "isg-1", [None, datetime(2019, 6, 1)], TIMES[0], TIMES[-1]
    )
    assert events == [(datetime(2019, 6, 1), 1)]
    assert active_intervals("isg-1", events, edges(TIMES)) == [(1, 0, 2)]


def test_repeat_alias_annual():
    # Repeating dates as produced by open_projectfile_data: year 1899.
    summer = datetime(1899, 4, 1)
    winter = datetime(1899, 10, 1)
    start = datetime(2020, 1, 1)
    end = datetime(2022, 1, 1)
    events = resolve_activation("isg", [summer, winter], start, end)
    # Includes the preceding winter that is active at the start.
    assert events == [
        (datetime(2019, 10, 1), 1),
        (datetime(2020, 4, 1), 0),
        (datetime(2020, 10, 1), 1),
        (datetime(2021, 4, 1), 0),
        (datetime(2021, 10, 1), 1),
    ]
    period_edges = edges(
        [
            start,
            datetime(2020, 4, 1),
            datetime(2020, 10, 1),
            datetime(2021, 1, 1),
            datetime(2021, 4, 1),
            datetime(2021, 10, 1),
            end,
        ]
    )
    assert active_intervals("isg", events, period_edges) == [
        (1, 0, 1),
        (0, 1, 2),
        (1, 2, 4),
        (0, 4, 5),
        (1, 5, 6),
    ]

    # Merged chronologically with a concrete date.
    events = resolve_activation(
        "isg", [summer, datetime(2020, 6, 1)], datetime(2020, 5, 1), end
    )
    assert events == [
        (datetime(2020, 4, 1), 0),
        (datetime(2020, 6, 1), 1),
        (datetime(2021, 4, 1), 0),
    ]


def test_feb29_nonleap_raises(tmp_path):
    # The project file parser represents repeating dates in the non-leap year
    # 1899: February 29 cannot occur every year and is rejected.
    prj = tmp_path / "isg.prj"
    prj.write_text(
        "0001,(ISG),1, iMOD segment rivers\nleapday\n001,001\n"
        f" 1,2, 001, 1.0, 0.0, -999.99, '{tmp_path / 'RIV.ISG'}'\n"
        "\nPeriods\nleapday\n29-02-2000 00:00:00\n"
    )
    with pytest.raises(ValueError, match="February 29"):
        imod.formats.prj.open_projectfile_data(prj)


@pytest.mark.parametrize(
    "entry_times, message",
    [
        ([datetime(2020, 2, 1), datetime(2020, 2, 1)], "2020-02-01"),
        ([None, datetime(1899, 2, 1), datetime(2020, 2, 1)], "2020-02-01"),
    ],
)
def test_duplicate_activation_raises(entry_times, message):
    with pytest.raises(ValueError, match=f"isg-3.*{message}"):
        resolve_activation("isg-3", entry_times, TIMES[0], TIMES[-1])


def test_multiple_static_raises():
    with pytest.raises(ValueError, match="isg-2.*multiple static"):
        resolve_activation("isg-2", [None, None], TIMES[0], TIMES[-1])


def test_no_active_at_start_raises():
    with pytest.raises(ValueError, match="isg-1.*2020-01-01"):
        resolve_activation("isg-1", [datetime(2020, 2, 1)], TIMES[0], TIMES[-1])
    with pytest.raises(ValueError, match="isg-1.*2020-01-01"):
        resolve_activation("isg-1", [], TIMES[0], TIMES[-1])


def test_transition_inside_period_raises():
    events = resolve_activation(
        "isg-1", [None, datetime(2020, 2, 15)], TIMES[0], TIMES[-1]
    )
    with pytest.raises(ValueError, match="isg-1.*2020-02-15"):
        active_intervals("isg-1", events, edges(TIMES))
    # Through the conversion of a system as well.
    isg = make_single_segment_isg()
    with pytest.raises(ValueError, match="isg-1.*2020-02-15"):
        convert(
            {"isg": [isg, isg], "time": [None, datetime(2020, 2, 15)], "layer": [0, 0]}
        )


def test_list_length_mismatch_raises():
    isg = make_single_segment_isg()
    with pytest.raises(ValueError, match="isg-2.*length"):
        convert({"isg": [isg, isg], "time": [None], "layer": [0, 0]}, "isg-2")


def test_layer_change_between_entries():
    isg = make_single_segment_isg(inff=(0.5,) * 4)
    riv, drn = convert(
        {"isg": [isg, isg], "time": [None, datetime(2020, 2, 1)], "layer": [2, 3]}
    )
    total = (
        rasterize_isg(isg, make_dis()["idomain"].isel(layer=0, drop=True), TIMES)[
            "conductance"
        ]
        .sum(("y", "x"))
        .to_numpy()
    )
    for package in (riv, drn):
        np.testing.assert_array_equal(package["layer"].to_numpy(), [2, 3])
        np.testing.assert_array_equal(package["time"].to_numpy(), edges(TIMES[:-1]))
        per_layer = package["conductance"].sum(("y", "x")).to_numpy()
        # First period only in layer 2, second only in layer 3.
        assert per_layer[0, 0] > 0 and per_layer[0, 1] == 0
        assert per_layer[1, 0] == 0 and per_layer[1, 1] > 0
    combined = (
        riv["conductance"].sum(("layer", "y", "x"))
        + drn["conductance"].sum(("layer", "y", "x"))
    ).to_numpy()
    np.testing.assert_allclose(combined, total, rtol=1e-12)
    # Dry masks preserved: identical NaN masks of all fields.
    wet = riv["conductance"].notnull()
    xr.testing.assert_equal(riv["stage"].notnull(), wet)
    xr.testing.assert_equal(riv["bottom_elevation"].notnull(), wet)


def test_bottom_min_over_active_only():
    # The static entry with the lowest bottom is replaced before the start.
    low = make_single_segment_isg(btml=(5.0,) * 4)
    mid = make_single_segment_isg(btml=(8.0,) * 4)
    high = make_single_segment_isg(btml=(9.0,) * 4)
    riv, _ = convert(
        {
            "isg": [low, mid, high],
            "time": [None, datetime(2020, 1, 1), datetime(2020, 2, 1)],
            "layer": [3, 3, 3],
        }
    )
    template = make_dis()["idomain"].isel(layer=0, drop=True)
    expected = np.fmin(
        rasterize_isg(mid, template, TIMES[:2])["bottom_elevation"],
        rasterize_isg(high, template, TIMES[1:])["bottom_elevation"],
    )
    assert float(expected.min()) < 8.5
    bottom = riv["bottom_elevation"].sel(layer=3)
    for i in range(2):
        wet = bottom.isel(time=i).notnull()
        assert wet.any()
        np.testing.assert_allclose(
            bottom.isel(time=i).where(wet), expected.where(wet), rtol=1e-12
        )


def test_repeat_alias_intervals_rasterized_separately(monkeypatch):

    summer = make_single_segment_isg(wlvl=(10.0,) * 4)
    winter = make_single_segment_isg(wlvl=(9.0,) * 4)
    times = [
        datetime(2020, 1, 1),
        datetime(2020, 4, 1),
        datetime(2020, 10, 1),
        datetime(2021, 1, 1),
        datetime(2021, 4, 1),
    ]
    rasterized_periods = []

    def spy(isg: Any, template: Any, period_edges: list[datetime]) -> Any:
        rasterized_periods.append(period_edges)
        return rasterize_isg(isg, template, period_edges)

    monkeypatch.setattr(imod5_isg_module, "rasterize_isg", spy)
    dis = make_dis()
    riv, drn = isg_system_packages(
        "isg",
        {
            "isg": [summer, winter],
            "time": [datetime(1899, 4, 1), datetime(1899, 10, 1)],
            "layer": [3, 3],
        },
        times,
        dis,
        make_npf(dis),
        ALLOCATION,
        DISTRIBUTING,
    )
    # Winter, summer, winter (two periods): every interval rasterized once.
    assert rasterized_periods == [times[0:2], times[1:3], times[2:5]]
    for package in (riv, drn):
        np.testing.assert_array_equal(package["time"].to_numpy(), edges(times[:-1]))
        assert (package["conductance"].sum(("layer", "y", "x")) > 0).all()
    stage = riv["stage"].sel(layer=3).compute()
    expected = [9.0, 10.0, 9.0, 9.0]
    for i, value in enumerate(expected):
        wet = stage.isel(time=i).notnull()
        assert wet.any()
        np.testing.assert_allclose(stage.isel(time=i).where(wet, drop=True), value)


def test_too_few_times_raises():
    dis = make_dis()
    with pytest.raises(ValueError, match="isg-1.*at least two times"):
        isg_system_packages(
            "isg-1",
            {"isg": [make_single_segment_isg()], "time": [None], "layer": [0]},
            TIMES[:1],
            dis,
            make_npf(dis),
            ALLOCATION,
            DISTRIBUTING,
        )


def test_grid_error_names_system():
    # A single column cannot determine the cell size.
    idomain = make_dis()["idomain"].isel(x=[0])
    dis = make_dis(idomain)
    with pytest.raises(ValueError, match="ISG system isg-3: target_grid"):
        isg_system_packages(
            "isg-3",
            {"isg": [make_single_segment_isg()], "time": [None], "layer": [0]},
            TIMES,
            dis,
            make_npf(make_dis()),
            ALLOCATION,
            DISTRIBUTING,
        )


def test_empty_system_logged(monkeypatch):
    messages = []

    def info(message: str, *args: Any, **kwargs: Any) -> None:
        messages.append(message)

    monkeypatch.setattr(imod5_isg_module.logger, "info", info)
    dry = make_single_segment_isg(wlvl=(8.0,) * 4)
    riv, drn = convert({"isg": [dry], "time": [None], "layer": [0]}, "isg-2")
    assert riv is None
    assert drn is None
    assert any(message.startswith("ISG system isg-2: no") for message in messages)


def test_key_collision_raises():
    riv, drn = convert(
        {"isg": [make_single_segment_isg()], "time": [None], "layer": [0]}
    )
    model = imod.mf6.GroundwaterFlowModel()
    add_isg_packages(model, "isg-1", riv, drn)
    assert set(model.keys()) == {"isg-1riv", "isg-1drn"}
    with pytest.raises(ValueError, match="isg-1riv"):
        add_isg_packages(model, "isg-1", riv, drn)
    # Empty packages do not add a key.
    add_isg_packages(model, "isg-2", None, None)
    assert set(model.keys()) == {"isg-1riv", "isg-1drn"}


def imod5_isg(imod5_data: dict[str, Any]) -> Any:
    """A straight river crossing the model of the imod5 dataset at y=363000."""
    top = imod5_data["top"]["top"].isel(layer=0, drop=True)
    stage = float(top.sel(y=363000.0, method="nearest").min()) - 0.5
    return make_single_segment_isg(
        x=(194500.0, 199500.0),
        y=(363000.0, 363000.0),
        calc_dist=(0.0, 5000.0),
        idate=(20200101, 20200201, 20200101, 20200201),
        wlvl=(stage,) * 4,
        btml=(stage - 2.0,) * 4,
        section_a=(-20.0, -10.0, 0.0, 10.0, 20.0),
    )


def test_riv_and_sfr_handling_preserved(imod5_dataset, monkeypatch):
    imod5_data = copy(imod5_dataset[0])
    period_data = imod5_dataset[1]
    baseline = imod.mf6.GroundwaterFlowModel.from_imod5_data(
        imod5_data, period_data, TIMES
    )
    isg = imod5_isg(imod5_data)
    imod5_data["isg"] = {"isg": [isg], "time": [None], "layer": [0]}
    imod5_data["sfr"] = {"isg": [isg], "time": [None], "layer": [0]}

    messages = []

    def log(loglevel: Any, message: str, *args: Any, **kwargs: Any) -> None:
        messages.append(message)

    monkeypatch.setattr(imod.logging.logger, "log", log)
    model = imod.mf6.GroundwaterFlowModel.from_imod5_data(
        imod5_data, period_data, TIMES
    )

    skipped = [message for message in messages if "skipping" in message]
    assert skipped == ["SFR data is not converted, skipping: ['sfr']"]
    assert {"riv-1riv", "riv-1drn", "riv-2riv", "riv-2drn"} <= set(baseline.keys())
    assert set(model.keys()) == set(baseline.keys()) | {"isgriv", "isgdrn"}
    for key in baseline.keys():
        if key.startswith("riv"):
            xr.testing.assert_identical(model[key].dataset, baseline[key].dataset)


def test_simulation_from_imod5_with_isg(imod5_dataset, tmp_path):
    imod5_data = copy(imod5_dataset[0])
    period_data = imod5_dataset[1]
    isg = imod5_isg(imod5_data)
    times = [datetime(2000, 1, 1), datetime(2000, 2, 1), datetime(2000, 3, 1)]
    imod5_data["isg-1"] = {
        "isg": [isg, isg],
        "time": [None, datetime(2000, 2, 1)],
        # Layer 9 is the upper layer with its bottom below the river bottom.
        "layer": [0, 9],
    }

    simulation = imod.mf6.Modflow6Simulation.from_imod5_data(
        imod5_data, period_data, times
    )
    model = simulation["imported_model"]
    riv = model["isg-1riv"]
    drn = model["isg-1drn"]
    assert isinstance(riv, imod.mf6.River)
    assert isinstance(drn, imod.mf6.Drainage)
    for package in (riv, drn):
        np.testing.assert_array_equal(package["time"].to_numpy(), edges(times[:-1]))
        assert (package["conductance"].sum(("layer", "y", "x")) > 0).all()
        # The second period is in layer 9 only.
        second = package["conductance"].isel(time=1).sum(("y", "x"))
        assert second.sel(layer=9) > 0
        assert second.drop_sel(layer=9).sum() == 0

    template = model["dis"]["idomain"].isel(layer=0, drop=True)
    total = rasterize_isg(isg, template, times)["conductance"].sum(("y", "x"))
    combined = riv["conductance"].sum(("layer", "y", "x")) + drn["conductance"].sum(
        ("layer", "y", "x")
    )
    # Conductance in cells with IBOUND < 0 or inactive cells is masked.
    assert (combined.to_numpy() <= total.to_numpy() * (1 + 1e-12)).all()
    assert (combined.to_numpy() > 0.5 * total.to_numpy()).all()

    model["oc"] = imod.mf6.OutputControl(save_head="last", save_budget="last")
    for hfb_outside in ["hfb-24", "hfb-26"]:
        model.pop(hfb_outside)
    simulation.mask_all_models(model.domain)
    simulation.write(tmp_path, binary=False, validate=True)
