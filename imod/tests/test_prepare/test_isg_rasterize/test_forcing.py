"""Tests for :mod:`imod.common.utilities.isg.forcing`."""

import numpy as np
import pytest

from imod.common.utilities.isg.forcing import (
    Forcing,
    build_forcing,
    interpolate_forcing,
    time_average_stepwise,
)
from imod.common.utilities.isg.network import pack_network
from imod.formats import isg
from imod.tests.fixtures.isg_fixtures import make_single_segment_isg


def _dt(*dates: str) -> np.ndarray:
    return np.array(dates, dtype="datetime64[ns]")


def test_irregular_records_weighted() -> None:
    # Record at day 0 holds value 1 until day 3, then value 4 onward.
    # Period [day 0, day 6) = 3 days * 1 + 3 days * 4, averaged over 6 days.
    series_times = _dt("2020-01-01", "2020-01-04")
    values = np.array([1.0, 4.0])
    edges = _dt("2020-01-01", "2020-01-07")

    result = time_average_stepwise(series_times, values, edges)

    np.testing.assert_allclose(result, [2.5])


def test_first_last_extrapolation() -> None:
    # Records only span [day 1, day 2]; periods before/after must hold the
    # first/last value constant rather than extrapolating a slope.
    series_times = _dt("2020-01-02", "2020-01-03")
    values = np.array([5.0, 8.0])
    edges = _dt("2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04")

    result = time_average_stepwise(series_times, values, edges)

    np.testing.assert_allclose(result, [5.0, 5.0, 8.0])


def test_change_inside_period() -> None:
    # A record change at day 1 falls strictly inside the single requested
    # period [day 0, day 5): 1 day at value 1, then 4 days at value 2.
    series_times = _dt("2020-01-01", "2020-01-02", "2020-01-06")
    values = np.array([1.0, 2.0, 3.0])
    edges = _dt("2020-01-01", "2020-01-06")

    result = time_average_stepwise(series_times, values, edges)

    np.testing.assert_allclose(result, [1.8])


def test_linear_chainage_interpolation() -> None:
    # Two calculation points at chainage 0 and 100 with distinct, constant
    # stage; chainage interpolation between/beyond them must be linear/held.
    model = make_single_segment_isg(wlvl=(10.0, 10.0, 20.0, 20.0))
    net = pack_network(model)
    edges = _dt("2020-01-01", "2020-07-01")

    forcing = build_forcing(net, edges)
    assert isinstance(forcing, Forcing)
    np.testing.assert_allclose(forcing.chainage, [0.0, 100.0])

    seg = np.array([0, 0, 0, 0])
    chainage = np.array([-10.0, 0.0, 50.0, 150.0])
    side = np.zeros(4, dtype=np.int64)
    stage, bottom, resistance, factor = interpolate_forcing(
        forcing, seg, chainage, side
    )

    np.testing.assert_allclose(stage[0], [10.0, 10.0, 15.0, 20.0])
    np.testing.assert_allclose(bottom[0], [8.0, 8.0, 8.0, 8.0])
    np.testing.assert_allclose(resistance[0], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(factor[0], [0.5, 0.5, 0.5, 0.5])


def test_structure_stage_discontinuity(
    isg_with_structure: "isg.ISG[np.float32]",
) -> None:
    net = pack_network(isg_with_structure)
    edges = _dt("2020-01-01", "2020-02-01", "2020-07-01")

    forcing = build_forcing(net, edges)
    # Two calc-point stations plus two (upstream/downstream) structure
    # stations, all at the structure's chainage 50.
    np.testing.assert_allclose(forcing.chainage, [0.0, 50.0, 50.0, 100.0])

    seg = np.array([0, 0])
    chainage = np.array([50.0, 50.0])

    upstream_side = np.array([0, 0])
    stage_up, _, _, _ = interpolate_forcing(forcing, seg, chainage, upstream_side)
    np.testing.assert_allclose(stage_up[:, 0], [4.0, 4.5])

    downstream_side = np.array([1, 1])
    stage_down, _, _, _ = interpolate_forcing(forcing, seg, chainage, downstream_side)
    np.testing.assert_allclose(stage_down[:, 0], [3.0, 3.5])

    # Strictly before the structure: interpolates between the first calc
    # point (chainage 0, stage 10 / 10.5) and the upstream station.
    before_stage, _, _, _ = interpolate_forcing(
        forcing, np.array([0]), np.array([25.0]), np.array([0])
    )
    np.testing.assert_allclose(before_stage[:, 0], [7.0, 7.5])

    # Strictly after the structure: interpolates between the downstream
    # station and the last calc point (chainage 100, stage 10 / 10.5).
    after_stage, _, _, _ = interpolate_forcing(
        forcing, np.array([0]), np.array([75.0]), np.array([1])
    )
    np.testing.assert_allclose(after_stage[:, 0], [6.5, 7.0])


def test_structure_at_calc_point_chainage() -> None:
    # Calculation points at 0, 50 and 100 and a weir at 50: at the weir the
    # stage comes from its upstream/downstream stages, the other properties
    # from the calculation point at 50.
    model = make_single_segment_isg(
        nclc=3,
        calc_dist=(0.0, 50.0, 100.0),
        calc_cname=("CP 1", "CP 2", "CP 3"),
        calc_n=(1, 1, 1),
        calc_iref=(1, 2, 3),
        idate=(20200101, 20200101, 20200101),
        wlvl=(10.0, 20.0, 10.0),
        btml=(8.0, 7.0, 8.0),
        resis=(1.0, 3.0, 1.0),
        inff=(0.5, 0.8, 0.5),
        nstw=1,
        istw=1,
        ist1_n=(1,),
        ist1_iref=(1,),
        ist1_dist=(50.0,),
        ist1_cname=("Weir 1",),
        ist2_idate=(20200101,),
        ist2_wlvl_up=(12.0,),
        ist2_wlvl_dwn=(6.0,),
    )
    forcing = build_forcing(pack_network(model), _dt("2020-01-01", "2020-02-01"))
    np.testing.assert_allclose(forcing.chainage, [0.0, 50.0, 50.0, 100.0])

    chainage = np.array([25.0, 50.0, 50.0, 75.0])
    side = np.array([0, 0, 1, 1])
    stage, bottom, resistance, factor = interpolate_forcing(
        forcing, np.zeros(4, dtype=np.int64), chainage, side
    )
    np.testing.assert_allclose(stage[0], [11.0, 12.0, 6.0, 8.0])
    np.testing.assert_allclose(bottom[0], [7.5, 7.0, 7.0, 7.5])
    np.testing.assert_allclose(resistance[0], [2.0, 3.0, 3.0, 2.0])
    np.testing.assert_allclose(factor[0], [0.65, 0.8, 0.8, 0.65])


def test_side_only_matters_at_structure_chainage() -> None:
    # Two weirs at chainage 30 and 70; stage 10 at both calc points.
    model = make_single_segment_isg(
        wlvl=(10.0, 10.0, 10.0, 10.0),
        nstw=2,
        istw=1,
        ist1_n=(1, 1),
        ist1_iref=(1, 2),
        ist1_dist=(30.0, 70.0),
        ist1_cname=("Weir 1", "Weir 2"),
        ist2_idate=(20200101, 20200101),
        ist2_wlvl_up=(9.0, 7.0),
        ist2_wlvl_dwn=(8.0, 6.0),
    )
    forcing = build_forcing(pack_network(model), _dt("2020-01-01", "2020-02-01"))

    chainage = np.array([-5.0, 15.0, 30.0, 50.0, 70.0, 85.0, 105.0])
    expected = {
        0: [10.0, 9.5, 9.0, 7.5, 7.0, 8.0, 10.0],
        1: [10.0, 9.5, 8.0, 7.5, 6.0, 8.0, 10.0],
    }
    for side, values in expected.items():
        stage, _, _, _ = interpolate_forcing(
            forcing,
            np.zeros(chainage.size, dtype=np.int64),
            chainage,
            np.full(chainage.size, side, dtype=np.int64),
        )
        np.testing.assert_allclose(stage[0], values)


def test_build_forcing_raises_without_calc_points() -> None:
    # A structure on a segment with no calculation points cannot interpolate
    # bottom, resistance and infiltration factor.
    model = make_single_segment_isg(
        nstw=1,
        istw=1,
        ist1_n=(2,),
        ist1_iref=(1,),
        ist1_dist=(50.0,),
        ist1_cname=("Weir 1",),
        ist2_idate=(20200101, 20200201),
        ist2_wlvl_up=(4.0, 4.5),
        ist2_wlvl_dwn=(3.0, 3.5),
    )
    net = pack_network(model)
    # Force an empty calc-point series for the segment to exercise the
    # defensive check in build_forcing (pack_network itself already
    # requires at least one calc point per segment).
    empty_cp = net.calc_points._replace(
        segment=net.calc_points.segment[:0],
        chainage=net.calc_points.chainage[:0],
        offsets=net.calc_points.offsets[:1],
    )
    net = net._replace(calc_points=empty_cp)
    edges = _dt("2020-01-01", "2020-07-01")

    with pytest.raises(ValueError, match="no calculation points"):
        build_forcing(net, edges)
