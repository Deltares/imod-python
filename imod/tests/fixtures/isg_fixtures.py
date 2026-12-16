"""
Small, deterministic in-memory ISG networks used to test the ISG rasterizer.

Networks are built by instantiating the ISG pydantic models directly (no
files are written to disk), following the pattern used by
``imod/tests/test_formats/test_isg.py``.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from imod.formats import isg
from imod.formats.isg.views import PACKED

RIV = isg.SurfaceFlowRouting.RIV


def _isp(x: Sequence[float], y: Sequence[float]) -> "isg.ISP[np.float32]":
    return isg.ISP[np.float32](x=x, y=y)


def _isd1(
    n: Sequence[int],
    iref: Sequence[int],
    dist: Sequence[float],
    cname: Sequence[str],
) -> "isg.ISD1[np.float32]":
    return isg.ISD1[np.float32](n=n, iref=iref, dist=dist, cname=cname)


def _isd2(
    idate: Sequence[int],
    wlvl: Sequence[float],
    btml: Sequence[float],
    resis: Sequence[float],
    inff: Sequence[float],
) -> "isg.RivISD2[np.float32]":
    return isg.RivISD2[np.float32](
        idate=idate, wlvl=wlvl, btml=btml, resis=resis, inff=inff
    )


def _isc1(
    n: Sequence[int],
    iref: Sequence[int],
    dist: Sequence[float],
    cname: Sequence[str],
) -> "isg.ISC1[np.float32]":
    return isg.ISC1[np.float32](n=n, iref=iref, dist=dist, cname=cname)


def _isc2(
    a: Sequence[float], b: Sequence[float], c: Sequence[Any]
) -> "isg.ISC2[np.float32]":
    return isg.ISC2[np.float32](a=a, b=b, c=c)


def _ist1(
    n: Sequence[int] = (),
    iref: Sequence[int] = (),
    dist: Sequence[float] = (),
    cname: Sequence[str] = (),
) -> "isg.IST1[np.float32]":
    return isg.IST1[np.float32](n=n, iref=iref, dist=dist, cname=cname)


def _ist2(
    idate: Sequence[int] = (),
    wlvl_up: Sequence[float] = (),
    wlvl_dwn: Sequence[float] = (),
) -> "isg.IST2[np.float32]":
    return isg.IST2[np.float32](idate=idate, wlvl_up=wlvl_up, wlvl_dwn=wlvl_dwn)


def _isq1() -> "isg.ISQ1[np.float32]":
    return isg.ISQ1[np.float32](n=[], iref=[], dist=[], cname=[])


def _isq2() -> "isg.ISQ2[np.float32]":
    return isg.ISQ2[np.float32](q=[], width=[], depth=[], factor=[])


def make_single_segment_isg(
    *,
    label: str = "Segment 1",
    x: Sequence[float] = (0.0, 100.0),
    y: Sequence[float] = (0.0, 0.0),
    nclc: int = 2,
    iclc: int = 1,
    calc_dist: Sequence[float] = (0.0, 100.0),
    calc_cname: Sequence[str] = ("CP 1", "CP 2"),
    calc_n: Sequence[int] = (2, 2),
    calc_iref: Sequence[int] = (1, 3),
    idate: Sequence[int] = (20200101, 20200201, 20200101, 20200201),
    wlvl: Sequence[float] = (10.0, 10.5, 10.0, 10.5),
    btml: Sequence[float] = (8.0, 8.0, 8.0, 8.0),
    resis: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    inff: Sequence[float] = (0.5, 0.5, 0.5, 0.5),
    ncrs: int = 1,
    icrs: int = 1,
    section_n: Sequence[int] = (5,),
    section_iref: Sequence[int] = (1,),
    section_dist: Sequence[float] = (50.0,),
    section_cname: Sequence[str] = ("XS 1",),
    section_a: Sequence[float] = (-10.0, -5.0, 0.0, 5.0, 10.0),
    section_b: Sequence[float] = (2.0, 1.0, 0.0, 1.0, 2.0),
    section_c: Sequence[Any] = (0.03, 0.03, 0.03, 0.03, 0.03),
    nstw: int = 0,
    istw: int = 0,
    ist1_n: Sequence[int] = (),
    ist1_iref: Sequence[int] = (),
    ist1_dist: Sequence[float] = (),
    ist1_cname: Sequence[str] = (),
    ist2_idate: Sequence[int] = (),
    ist2_wlvl_up: Sequence[float] = (),
    ist2_wlvl_dwn: Sequence[float] = (),
) -> "isg.ISG[np.float32]":
    """
    A one-segment RIV ISG with calculation points, a 1-D cross-section, and
    optionally a weir structure. Keyword arguments override individual
    sub-tables to build deliberately invalid networks for validation tests.
    """
    return isg.ISG[np.float32](
        asfr=RIV,
        labels=(),
        label=[label],
        iseg=[1],
        nseg=[len(x)],
        iclc=[iclc],
        nclc=[nclc],
        icrs=[icrs],
        ncrs=[ncrs],
        istw=[istw],
        nstw=[nstw],
        iqhr=[0],
        nqhr=[0],
        isp=_isp(x, y),
        isd1=_isd1(calc_n, calc_iref, calc_dist, calc_cname),
        isd2=_isd2(idate, wlvl, btml, resis, inff),
        isc1=_isc1(section_n, section_iref, section_dist, section_cname),
        isc2=_isc2(section_a, section_b, section_c),
        ist1=_ist1(ist1_n, ist1_iref, ist1_dist, ist1_cname),
        ist2=_ist2(ist2_idate, ist2_wlvl_up, ist2_wlvl_dwn),
        isq1=_isq1(),
        isq2=_isq2(),
    )


def make_single_segment_2d_isg(
    *,
    label: str = "Segment 1",
    x: Sequence[float] = (0.0, 100.0),
    y: Sequence[float] = (0.0, 0.0),
    calc_dist: Sequence[float] = (0.0, 100.0),
    idate: Sequence[int] = (20200101, 20200201, 20200101, 20200201),
    wlvl: Sequence[float] = (10.0, 10.5, 10.0, 10.5),
    btml: Sequence[float] = (8.0, 8.0, 8.0, 8.0),
    resis: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    inff: Sequence[float] = (0.5, 0.5, 0.5, 0.5),
    section_dist: float = 50.0,
    dx: float = -5.0,
    dy: float = -5.0,
    href: float = 10.0,
    pixel_x: Sequence[float] = (0.0, 5.0),
    pixel_y: Sequence[float] = (0.0, 0.0),
    zm: Sequence[int] = (3, -2),
    zc: Sequence[int] = (88, -50),
    zp: Sequence[int] = (15, -1),
) -> "isg.ISG[np.float32]":
    """A one-segment RIV ISG with a 2-D reference-height pixel cross-section."""
    npixel = len(pixel_x)
    c = np.zeros(1 + npixel, dtype=np.float32)
    c[0] = href
    packed = c.view(np.dtype({**PACKED, "itemsize": c.itemsize}))
    pixels = slice(1, 1 + npixel)
    packed["zm"][pixels] = zm
    packed["zc"][pixels] = zc
    packed["zp"][pixels] = zp
    a = np.concatenate(([dx], pixel_x)).astype(np.float32)
    b = np.concatenate(([dy], pixel_y)).astype(np.float32)

    return isg.ISG[np.float32](
        asfr=RIV,
        labels=(),
        label=[label],
        iseg=[1],
        nseg=[len(x)],
        iclc=[1],
        nclc=[2],
        icrs=[1],
        ncrs=[1],
        istw=[0],
        nstw=[0],
        iqhr=[0],
        nqhr=[0],
        isp=_isp(x, y),
        isd1=_isd1([2, 2], [1, 3], calc_dist, ["CP 1", "CP 2"]),
        isd2=_isd2(idate, wlvl, btml, resis, inff),
        isc1=_isc1([-(1 + npixel)], [1], [section_dist], ["XS 1"]),
        isc2=_isc2(a, b, c),
        ist1=_ist1(),
        ist2=_ist2(),
        isq1=_isq1(),
        isq2=_isq2(),
    )


@pytest.fixture
def isg_1d_straight() -> "isg.ISG[np.float32]":
    """A single straight 1-D RIV segment with two calculation points."""
    return make_single_segment_isg()


@pytest.fixture
def isg_1d_bend() -> "isg.ISG[np.float32]":
    """A single bent 1-D RIV segment (3 nodes) with calculation points at its ends."""
    return make_single_segment_isg(
        x=(0.0, 100.0, 100.0),
        y=(0.0, 0.0, 100.0),
        calc_dist=(0.0, 200.0),
        section_dist=(100.0,),
    )


@pytest.fixture
def isg_2d_simple() -> "isg.ISG[np.float32]":
    """A single straight RIV segment with a 2-D pixel cross-section."""
    return make_single_segment_2d_isg()


@pytest.fixture
def isg_with_structure() -> "isg.ISG[np.float32]":
    """A single straight RIV segment with a weir structure."""
    return make_single_segment_isg(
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
