"""Tests for :mod:`imod.common.utilities.isg.network`."""

import numpy as np
import pytest

from imod.common.utilities.isg.network import (
    PackedNetwork,
    Sections1D,
    Sections2D,
    load_isg,
    pack_network,
)
from imod.formats import isg
from imod.tests.fixtures.isg_fixtures import (
    make_single_segment_2d_isg,
    make_single_segment_isg,
)


def test_pack_1d_ok(isg_1d_straight: "isg.ISG[np.float32]") -> None:
    packed = pack_network(isg_1d_straight)

    assert isinstance(packed, PackedNetwork)
    assert isinstance(packed.sections, Sections1D)
    assert not hasattr(packed.sections, "profile_kind")
    assert not hasattr(packed.sections, "pixel_x")
    np.testing.assert_allclose(packed.geometry.xy, [[0.0, 0.0], [100.0, 0.0]])
    np.testing.assert_array_equal(packed.geometry.seg_offsets, [0, 2])
    np.testing.assert_allclose(packed.geometry.seg_length, [100.0])
    np.testing.assert_allclose(packed.geometry.vertex_chainage, [0.0, 100.0])
    assert packed.sections.segment.tolist() == [0]
    np.testing.assert_allclose(packed.sections.chainage, [50.0])
    np.testing.assert_allclose(packed.sections.distance, [-10.0, -5.0, 0.0, 5.0, 10.0])
    np.testing.assert_allclose(packed.sections.level, [2.0, 1.0, 0.0, 1.0, 2.0])
    assert packed.calc_points.segment.tolist() == [0, 0]
    np.testing.assert_allclose(packed.calc_points.chainage, [0.0, 100.0])
    assert packed.calc_points.time.size == 4
    assert packed.structures.segment.size == 0


def test_pack_1d_bend_ok(isg_1d_bend: "isg.ISG[np.float32]") -> None:
    packed = pack_network(isg_1d_bend)

    assert isinstance(packed.sections, Sections1D)
    np.testing.assert_allclose(packed.geometry.seg_length, [200.0])
    np.testing.assert_allclose(packed.geometry.vertex_chainage, [0.0, 100.0, 200.0])


def test_pack_2d_ok(isg_2d_simple: "isg.ISG[np.float32]") -> None:
    packed = pack_network(isg_2d_simple)

    assert isinstance(packed.sections, Sections2D)
    assert not hasattr(packed.sections, "profile_kind")
    assert not hasattr(packed.sections, "distance")
    assert packed.sections.pixel_x.size == 2
    np.testing.assert_allclose(packed.sections.cell_dx, [5.0])
    np.testing.assert_allclose(packed.sections.cell_dy, [5.0])
    np.testing.assert_allclose(packed.sections.href, [10.0])
    # First pixel has a plain positive Zp; its bottom is zm + zc / 100.
    np.testing.assert_allclose(packed.sections.pixel_z, [3.88, -2.5])
    np.testing.assert_allclose(packed.sections.pixel_zp, [15.0, -1.0])


def test_pack_with_structure_ok(isg_with_structure: "isg.ISG[np.float32]") -> None:
    packed = pack_network(isg_with_structure)

    assert packed.structures.segment.tolist() == [0]
    np.testing.assert_allclose(packed.structures.chainage, [50.0])
    np.testing.assert_allclose(packed.structures.stage_up, [4.0, 4.5])
    np.testing.assert_allclose(packed.structures.stage_down, [3.0, 3.5])


def test_load_isg_passthrough(isg_1d_straight: "isg.ISG[np.float32]") -> None:
    assert load_isg(isg_1d_straight) is isg_1d_straight


def test_missing_sections_raises() -> None:
    model = make_single_segment_isg(
        ncrs=0,
        icrs=0,
        section_n=(),
        section_iref=(),
        section_dist=(),
        section_cname=(),
        section_a=(),
        section_b=(),
        section_c=(),
    )
    with pytest.raises(ValueError, match="segment 0"):
        pack_network(model)


def test_missing_calc_points_raises() -> None:
    model = make_single_segment_isg(
        nclc=0,
        iclc=0,
        calc_n=(),
        calc_iref=(),
        calc_dist=(),
        calc_cname=(),
        idate=(),
        wlvl=(),
        btml=(),
        resis=(),
        inff=(),
    )
    with pytest.raises(ValueError, match="segment 0"):
        pack_network(model)


def test_duplicate_structure_chainage_raises() -> None:
    # Two structures at the same chainage (50.0) on the same segment cannot
    # both define the stage step there; pack_network must reject this.
    model = make_single_segment_isg(
        nstw=2,
        istw=1,
        ist1_n=(2, 2),
        ist1_iref=(1, 3),
        ist1_dist=(50.0, 50.0),
        ist1_cname=("Weir 1", "Weir 2"),
        ist2_idate=(20200101, 20200201, 20200101, 20200201),
        ist2_wlvl_up=(4.0, 4.5, 4.0, 4.5),
        ist2_wlvl_dwn=(3.0, 3.5, 3.0, 3.5),
    )
    with pytest.raises(ValueError, match="more than one structure"):
        pack_network(model)


def test_structure_at_calc_point_chainage_ok() -> None:
    # A structure may share its chainage with a calculation point (0.0).
    model = make_single_segment_isg(
        nstw=1,
        istw=1,
        ist1_n=(2,),
        ist1_iref=(1,),
        ist1_dist=(0.0,),
        ist1_cname=("Weir 1",),
        ist2_idate=(20200101, 20200201),
        ist2_wlvl_up=(4.0, 4.5),
        ist2_wlvl_dwn=(3.0, 3.5),
    )
    packed = pack_network(model)
    np.testing.assert_allclose(packed.structures.chainage, [0.0])
    np.testing.assert_allclose(packed.calc_points.chainage, [0.0, 100.0])


def test_duplicate_calc_point_chainage_raises() -> None:
    # Two calculation points at the same chainage would silently be treated
    # as a structure's stage step.
    model = make_single_segment_isg(calc_dist=(40.0, 40.0), label="Brook")
    with pytest.raises(
        ValueError, match=r"segment 0 \('Brook'\) has more than one calculation"
    ):
        pack_network(model)


def test_duplicate_timestamp_raises() -> None:
    model = make_single_segment_isg(
        idate=(20200101, 20200101, 20200101, 20200201),
    )
    with pytest.raises(ValueError, match="duplicate timestamp"):
        pack_network(model)


def test_nonpositive_resistance_raises() -> None:
    model = make_single_segment_isg(resis=(-1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="resistance"):
        pack_network(model)


def test_factor_outside_01_raises() -> None:
    model = make_single_segment_isg(inff=(1.5, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="factor"):
        pack_network(model)


def test_mixed_profile_types_raises() -> None:
    model = make_single_segment_isg(
        ncrs=2,
        icrs=1,
        section_n=(5, -3),
        section_iref=(1, 6),
        section_dist=(50.0, 75.0),
        section_cname=("XS 1", "XS 2"),
        section_a=(-10.0, -5.0, 0.0, 5.0, 10.0, -5.0, 0.0, 5.0),
        section_b=(2.0, 1.0, 0.0, 1.0, 2.0, -5.0, 0.0, 0.0),
        section_c=(0.03, 0.03, 0.03, 0.03, 0.03, 10.0, 1.5, 2.5),
    )
    with pytest.raises(ValueError, match="mixes 1-D and 2-D"):
        pack_network(model)


def test_malformed_geometry_raises() -> None:
    model = make_single_segment_isg(x=(0.0,), y=(0.0,))
    with pytest.raises(ValueError, match="malformed geometry"):
        pack_network(model)


def test_series_sorted() -> None:
    model = make_single_segment_isg(
        idate=(20200201, 20200101, 20200201, 20200101),
        wlvl=(10.5, 10.0, 10.5, 10.0),
        btml=(8.0, 8.0, 8.0, 8.0),
        resis=(1.0, 1.0, 1.0, 1.0),
        inff=(0.5, 0.5, 0.5, 0.5),
    )
    packed = pack_network(model)

    for start, stop in zip(
        packed.calc_points.offsets[:-1], packed.calc_points.offsets[1:]
    ):
        times = packed.calc_points.time[start:stop]
        assert np.all(times[:-1] <= times[1:])
    np.testing.assert_allclose(packed.calc_points.stage[:2], [10.0, 10.5])


def test_malformed_2d_pixel_raises() -> None:
    model = make_single_segment_2d_isg(dx=0.0)
    with pytest.raises(ValueError, match="invalid or non-finite 2-D"):
        pack_network(model)


def test_sfr_rejected() -> None:
    model = isg.ISG[np.float32](
        asfr=isg.SurfaceFlowRouting.SFR,
        labels=(),
        label=["Segment 1"],
        iseg=[1],
        nseg=[2],
        iclc=[1],
        nclc=[2],
        icrs=[1],
        ncrs=[1],
        istw=[0],
        nstw=[0],
        iqhr=[0],
        nqhr=[0],
        isp=isg.ISP[np.float32](x=[0.0, 100.0], y=[0.0, 0.0]),
        isd1=isg.ISD1[np.float32](
            n=[2, 2], iref=[1, 3], dist=[0.0, 100.0], cname=["CP 1", "CP 2"]
        ),
        isd2=isg.SfrISD2[np.float32](
            idate=[20200101, 20200201, 20200101, 20200201],
            ctime=["00:00:00"] * 4,
            wlvl=[10.0, 10.5, 10.0, 10.5],
            btml=[8.0] * 4,
            width=[5.0] * 4,
            thickness=[1.0] * 4,
            hcfact=[1.0] * 4,
            iupseg=[0] * 4,
            idownseg=[0] * 4,
            calcopt=[1] * 4,
            divopt=[0] * 4,
            qflow=[0.0] * 4,
            qrunoff=[0.0] * 4,
            pptsw=[0.0] * 4,
            etsw=[0.0] * 4,
        ),
        isc1=isg.ISC1[np.float32](n=[5], iref=[1], dist=[50.0], cname=["XS 1"]),
        isc2=isg.ISC2[np.float32](
            a=[-10.0, -5.0, 0.0, 5.0, 10.0],
            b=[2.0, 1.0, 0.0, 1.0, 2.0],
            c=[0.03] * 5,
        ),
        ist1=isg.IST1[np.float32](n=[], iref=[], dist=[], cname=[]),
        ist2=isg.IST2[np.float32](idate=[], wlvl_up=[], wlvl_dwn=[]),
        isq1=isg.ISQ1[np.float32](n=[], iref=[], dist=[], cname=[]),
        isq2=isg.ISQ2[np.float32](q=[], width=[], depth=[], factor=[]),
    )
    with pytest.raises(ValueError, match="RIV-style"):
        pack_network(model)
