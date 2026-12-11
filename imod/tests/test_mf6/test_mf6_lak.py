import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import xugrid as xu

import imod.tests.fixtures.mf6_lake_package_fixture as mf_lake
from imod.mf6.lak import (
    CONNECTION_DIM,
    LAKE_DIM,
    Lake,
    OutletManning,
    OutletSpecified,
    OutletWeir,
)


def test_alternative_constructor(naardermeer, ijsselmeer):
    outlet1 = OutletManning("Naardermeer", "IJsselmeer", 23.0, 24.0, 25.0, 26.0)
    outlet2 = OutletManning("IJsselmeer", "Naardermeer", 27.0, 28.0, 29.0, 30.0)
    actual = Lake.from_lakes_and_outlets(
        [naardermeer(), ijsselmeer()], [outlet1, outlet2]
    )
    _ = actual._render(None, None, None, False)
    assert isinstance(actual, Lake)


def test_lake_render(lake_package):
    actual = lake_package._render(None, None, None, False)
    expected = textwrap.dedent(
        """\
        begin options
        end options

        begin dimensions
          nlakes 2
          noutlets 2
          ntables 0
        end dimensions

        begin packagedata
          1 11.0 3 Naardermeer
          2 15.0 3 IJsselmeer
        end packagedata
        """
    )
    assert actual == expected


def test_lake_render__options(lake_package):
    lake_package.dataset["stagefile"] = Path("path/to/stagefile.bin")
    lake_package.dataset["budgetfile"] = "path/to/budgetfile.bin"
    lake_package.dataset["budgetcsvfile"] = "path/to/budgetcsvfile.bin"
    lake_package._validate_init_schemata(
        True
    )  # Verify that added options pass validation.
    actual = lake_package._render(None, None, None, False)
    expected = textwrap.dedent(
        """\
        begin options
          stage fileout path{sep}to{sep}stagefile.bin
          budget fileout path/to/budgetfile.bin
          budgetcsv fileout path/to/budgetcsvfile.bin
        end options

        begin dimensions
          nlakes 2
          noutlets 2
          ntables 0
        end dimensions

        begin packagedata
          1 11.0 3 Naardermeer
          2 15.0 3 IJsselmeer
        end packagedata
        """
    ).format(sep=os.sep)
    assert actual == expected


def test_lake_connection_dataframe(lake_package):
    df = lake_package._connection_dataframe()
    assert isinstance(df, pd.DataFrame)
    actual = list(df.columns)
    expected = [
        "connection_lake_number",
        "iconn",
        "layer",
        "y",
        "x",
        "connection_type",
        "connection_bed_leak",
        "connection_bottom_elevation",
        "connection_top_elevation",
        "connection_length",
        "connection_width",
    ]
    assert actual == expected


def test_lake_outlet_dataframe(lake_package):
    df = lake_package._outlet_dataframe()
    assert isinstance(df, pd.DataFrame)
    actual = list(df.columns)
    expected = [
        "outletno",
        "outlet_lakein",
        "outlet_lakeout",
        "outlet_couttype",
        "outlet_invert",
        "outlet_width",
        "outlet_roughness",
        "outlet_slope",
    ]
    assert actual == expected


def test_lake_write(tmp_path, naardermeer, ijsselmeer):
    outlet1 = OutletManning("Naardermeer", "IJsselmeer", 23.0, 24.0, 25.0, 26.0)
    outlet2 = OutletManning("IJsselmeer", "Naardermeer", 27.0, 28.0, 29.0, 30.0)

    lake_package = Lake.from_lakes_and_outlets(
        [naardermeer(), ijsselmeer()], [outlet1, outlet2]
    )
    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test")
    expected = textwrap.dedent(
        """\
        begin options
        end options

        begin dimensions
          nlakes 2
          noutlets 2
          ntables 0
        end dimensions

        begin packagedata
          1 11.0 3 Naardermeer
          2 15.0 3 IJsselmeer
        end packagedata

        begin connectiondata
        1 1 1 2 2 horizontal 0.2 0.4 0.3 0.5 0.6
        1 2 1 2 3 horizontal 0.2 0.4 0.3 0.5 0.6
        1 3 1 3 3 horizontal 0.2 0.4 0.3 0.5 0.6
        2 1 1 5 5 horizontal 0.2 0.4 0.3 0.5 0.6
        2 2 1 5 6 horizontal 0.2 0.4 0.3 0.5 0.6
        2 3 1 6 6 horizontal 0.2 0.4 0.3 0.5 0.6
        end connectiondata

        begin outlets
        1 1 2 manning 23.0 24.0 25.0 26.0
        2 2 1 manning 27.0 28.0 29.0 30.0
        end outlets
        """
    )
    assert actual == expected


def test_lake_write__connectiondata_column_order(tmp_path):
    connection_like = xr.DataArray([1.0], dims=(CONNECTION_DIM,))
    lake = Lake(
        lake_number=xr.DataArray([1], dims=(LAKE_DIM,)),
        lake_starting_stage=xr.DataArray([1.0], dims=(LAKE_DIM,)),
        lake_boundname=xr.DataArray(["lake"], dims=(LAKE_DIM,)),
        connection_lake_number=xr.DataArray([1], dims=(CONNECTION_DIM,)),
        connection_cell_id=xr.DataArray(
            data=[[1, 2, 3]],
            coords={"celldim": ["layer", "y", "x"]},
            dims=(CONNECTION_DIM, "celldim"),
        ),
        connection_type=xr.DataArray(["horizontal"], dims=(CONNECTION_DIM,)),
        connection_bed_leak=connection_like.copy(data=[0.1]),
        connection_bottom_elevation=connection_like.copy(data=[-2.0]),
        connection_top_elevation=connection_like.copy(data=[-1.0]),
        connection_width=connection_like.copy(data=[3.0]),
        connection_length=connection_like.copy(data=[4.0]),
    )

    actual = mf_lake.write_and_read(lake, tmp_path, "lake-test")

    # ifno iconn cellid claktype bedleak belev telev connlen connwidth
    expected = textwrap.dedent(
        """\
        begin connectiondata
        1 1 1 2 3 horizontal 0.1 -2.0 -1.0 4.0 3.0
        end connectiondata
        """
    )
    assert expected in actual


def test_lake_write__outlets_column_order(tmp_path, naardermeer, ijsselmeer):
    outlet1 = OutletManning(
        "Naardermeer", "IJsselmeer", invert=23.0, width=24.0, roughness=25.0, slope=26.0
    )
    outlet2 = OutletManning(
        "IJsselmeer", "Naardermeer", invert=27.0, width=28.0, roughness=29.0, slope=30.0
    )
    lake_package = Lake.from_lakes_and_outlets(
        [naardermeer(), ijsselmeer()], [outlet1, outlet2]
    )

    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test")

    # outletno lakein lakeout couttype invert width rough slope
    expected = textwrap.dedent(
        """\
        begin outlets
        1 1 2 manning 23.0 24.0 25.0 26.0
        2 2 1 manning 27.0 28.0 29.0 30.0
        end outlets
        """
    )
    assert expected in actual


def test_lake_write__outlets_unused_fields(tmp_path, naardermeer, ijsselmeer):
    """
    MODFLOW 6 needs all eight fields on each outlet line. Fields that the
    outlet type does not use get 0.0. A missing value that the outlet type
    uses stays empty, so that MODFLOW 6 reports it.
    """
    weir = OutletWeir("Naardermeer", "IJsselmeer", invert=23.0, width=24.0)
    specified = OutletSpecified("IJsselmeer", "Naardermeer", rate=1.0)
    manning = OutletManning(
        "Naardermeer",
        "IJsselmeer",
        invert=27.0,
        width=28.0,
        roughness=np.nan,
        slope=30.0,
    )
    lake_package = Lake.from_lakes_and_outlets(
        [naardermeer(), ijsselmeer()], [weir, specified, manning]
    )

    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test")

    # outletno lakein lakeout couttype invert width rough slope
    expected = textwrap.dedent(
        """\
        begin outlets
        1 1 2 weir 23.0 24.0 0.0 0.0
        2 2 1 specified 0.0 0.0 0.0 0.0
        3 1 2 manning 27.0 28.0  30.0
        end outlets
        """
    )
    assert expected in actual


def test_lake_write_disv_three_lakes(tmp_path):
    """
    Create 6 connections.

    We assume an unstructured grid, so there are two indexes per cell (index
    and layer) instead of the usual three (row, col, layer).

    connection_number  lake_nr cell_id connection_type bed_leak bottom_elevation top_elevation connection_width connection_length
    1                        1      3,1     vertical        0.2        -1              0             0.1             0.2
    2                        1      4,1     vertical        0.3        -2              0.1           0.2             0.3
    3                        1      3,2     vertical        0.4        -3              -0.1          0.3             0.4
    4                        2     17,1     horizontal     None        -4              0.2           0.5             0.6
    5                        2     18,1     horizontal     None        -5              -0.2          0.6             0.7
    6                        3     23,1     embeddedv      None        -6              0             0.7             0.8
    """
    lake_like = xr.DataArray(np.ones(3, dtype=np.float64), dims=LAKE_DIM)
    boundnames = lake_like.copy(
        data=["IJsselmeer", "Vinkeveense_plas", "Reeuwijkse_plas"]
    )
    starting_stages = lake_like.copy(data=[1.0, 2.0, 3.0])
    lake_numbers = lake_like.copy(data=[1, 2, 3])

    connection_like = xr.DataArray(
        data=np.ones(6, dtype=np.float64), dims=(CONNECTION_DIM,)
    )
    connection_lake_number = connection_like.copy(data=[1, 1, 1, 2, 2, 3])
    connection_type = connection_like.copy(
        data=[
            "vertical",
            "vertical",
            "vertical",
            "horizontal",
            "horizontal",
            "embeddedv",
        ]
    )
    connection_bed_leak = connection_like.copy(data=[0.2, 0.3, 0.4, -1, -1, -1])
    connection_cell_id = xr.DataArray(
        data=[
            [1, 3],
            [1, 4],
            [2, 3],
            [1, 17],
            [1, 18],
            [1, 23],
        ],
        coords={"celldim": ["layer", "cell2d"]},
        dims=(CONNECTION_DIM, "celldim"),
    )
    connection_bottom_elevation = connection_like.copy(
        data=[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]
    )
    connection_top_elevation = connection_like.copy(
        data=[0.0, 0.1, -0.1, 0.2, -0.2, 0.0]
    )
    connection_width = connection_like.copy(data=[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    connection_length = connection_like.copy(data=[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])

    lake = Lake(
        # lake data
        lake_numbers,
        starting_stages,
        boundnames,
        # connection data
        connection_lake_number,
        connection_cell_id,
        connection_type,
        connection_bed_leak,
        connection_bottom_elevation,
        connection_top_elevation,
        connection_width,
        connection_length,
    )

    actual = mf_lake.write_and_read(lake, tmp_path, "lake-test")
    expected = textwrap.dedent(
        """\
        begin options
        end options

        begin dimensions
          nlakes 3
          noutlets 0
          ntables 0
        end dimensions

        begin packagedata
          1 1.0 3 IJsselmeer
          2 2.0 2 Vinkeveense_plas
          3 3.0 1 Reeuwijkse_plas
        end packagedata

        begin connectiondata
        1 1 1 3 vertical 0.2 -1.0 0.0 -1.0 -1.0
        1 2 1 4 vertical 0.3 -2.0 0.1 -2.0 -2.0
        1 3 2 3 vertical 0.4 -3.0 -0.1 -3.0 -3.0
        2 1 1 17 horizontal -1.0 -4.0 0.2 -4.0 -4.0
        2 2 1 18 horizontal -1.0 -5.0 -0.2 -5.0 -5.0
        3 1 1 23 embeddedv -1.0 -6.0 0.0 -6.0 -6.0
        end connectiondata
        """
    )
    assert actual == expected


def test_lake_rendering_transient(basic_dis, tmp_path):
    idomain, _, _ = basic_dis

    is_lake1 = xr.full_like(idomain, False, dtype=bool)
    is_lake1[1, 2, 2] = True
    is_lake1[1, 2, 3] = True
    is_lake1[1, 3, 3] = True
    is_lake2 = xr.full_like(idomain, False, dtype=bool)
    is_lake2[1, 4, 4] = True
    times_rainfall = [
        np.datetime64("2000-01-01"),
        np.datetime64("2000-03-01"),
        np.datetime64("2000-05-01"),
    ]
    rainfall = xr.DataArray(
        np.full((len(times_rainfall)), 5.0),
        coords={"time": times_rainfall},
        dims=["time"],
    )
    times_inflow = [np.datetime64("2000-02-01"), np.datetime64("2000-04-01")]
    inflow = xr.DataArray(
        np.full((len(times_inflow)), 4.0), coords={"time": times_inflow}, dims=["time"]
    )

    lake1 = mf_lake.create_lake_data_structured(
        is_lake1, 11.0, "Naardermeer", rainfall=rainfall, inflow=inflow
    )
    lake2 = mf_lake.create_lake_data_structured(
        is_lake2, 11.0, "IJsselmeer", rainfall=rainfall, inflow=inflow
    )
    times_invert = [
        np.datetime64("2000-01-01"),
        np.datetime64("2000-03-01"),
        np.datetime64("2000-05-01"),
    ]
    invert = xr.DataArray(
        np.full((len(times_invert)), 3.0),
        coords={"time": times_rainfall},
        dims=["time"],
    )
    outlet1 = OutletManning("Naardermeer", "IJsselmeer", invert, 24.0, 25.0, 26.0)
    lake_package = Lake.from_lakes_and_outlets([lake1, lake2], [outlet1])
    global_times = np.array(
        [
            np.datetime64("1999-01-01"),
            np.datetime64("2000-01-01"),
            np.datetime64("2000-02-01"),
            np.datetime64("2000-03-01"),
            np.datetime64("2000-04-01"),
            np.datetime64("2000-05-01"),
        ]
    )
    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test", global_times)
    expected = textwrap.dedent(
        """\
        begin options
        end options

        begin dimensions
          nlakes 2
          noutlets 1
          ntables 0
        end dimensions

        begin packagedata
          1 11.0 3 Naardermeer
          2 11.0 1 IJsselmeer
        end packagedata

        begin connectiondata
        1 1 2 3 3 horizontal 0.2 0.4 0.3 0.5 0.6
        1 2 2 3 4 horizontal 0.2 0.4 0.3 0.5 0.6
        1 3 2 4 4 horizontal 0.2 0.4 0.3 0.5 0.6
        2 1 2 5 5 horizontal 0.2 0.4 0.3 0.5 0.6
        end connectiondata

        begin outlets
        1 1 2 manning 0.0 24.0 25.0 26.0
        end outlets


        begin period 2
          1  rainfall 5.0
          2  rainfall 5.0
          1  invert 3.0
        end period

        begin period 3
          1  inflow 4.0
          2  inflow 4.0
        end period

        begin period 4
          1  rainfall 5.0
          2  rainfall 5.0
          1  invert 3.0
        end period

        begin period 5
          1  inflow 4.0
          2  inflow 4.0
        end period

        begin period 6
          1  rainfall 5.0
          2  rainfall 5.0
          1  invert 3.0
        end period
    """
    )
    assert actual == expected


def test_lake_rendering_transient_all_timeseries(basic_dis, tmp_path):
    idomain, _, _ = basic_dis

    is_lake1 = xr.full_like(idomain, False, dtype=bool)
    is_lake1[1, 2, 2] = True
    is_lake1[1, 2, 3] = True
    is_lake1[1, 3, 3] = True
    is_lake2 = xr.full_like(idomain, False, dtype=bool)
    is_lake2[1, 4, 4] = True
    times_of_numeric_timeseries = [
        np.datetime64("2000-01-01"),
        np.datetime64("2000-03-01"),
        np.datetime64("2000-05-01"),
    ]
    numeric = xr.DataArray(
        np.full((len(times_of_numeric_timeseries)), 5.0),
        coords={"time": times_of_numeric_timeseries},
        dims=["time"],
    )
    times_of_status_timeseries = [
        np.datetime64("2000-02-01"),
        np.datetime64("2000-04-01"),
    ]
    status = xr.DataArray(
        np.full((len(times_of_status_timeseries)), "ACTIVE"),
        coords={"time": times_of_status_timeseries},
        dims=["time"],
    )
    times_of_outlet1 = [
        np.datetime64("2000-02-01"),
        np.datetime64("2000-04-01"),
    ]
    times_of_outlet2 = [
        np.datetime64("2000-01-01"),
        np.datetime64("2000-05-01"),
    ]

    rate = xr.DataArray(
        np.full((len(times_of_outlet1)), 0.6),
        coords={"time": times_of_outlet1},
        dims=["time"],
    )
    invert = xr.DataArray(
        np.full((len(times_of_outlet2)), 0.3),
        coords={"time": times_of_outlet2},
        dims=["time"],
    )
    outlet1 = OutletManning("Naardermeer", "IJsselmeer", invert, 2, 3, 4)
    outlet2 = OutletSpecified("IJsselmeer", "Naardermeer", rate)
    invert_outlet3, width_outlet3 = xr.align(invert, numeric, join="inner")
    outlet3 = OutletWeir("IJsselmeer", "Naardermeer", invert_outlet3, width_outlet3)

    lake_with_status = mf_lake.create_lake_data_structured(
        is_lake1,
        11.0,
        "Naardermeer",
        status=status,
        stage=numeric,
        rainfall=numeric,
        evaporation=numeric,
        runoff=numeric,
        inflow=numeric,
        withdrawal=numeric,
    )
    lake_without_status = mf_lake.create_lake_data_structured(
        is_lake2,
        11.0,
        "IJsselmeer",
        stage=numeric,
        rainfall=numeric,
        evaporation=numeric,
        runoff=numeric,
        inflow=numeric,
        withdrawal=numeric,
        auxiliary=numeric,
    )
    lake_package = Lake.from_lakes_and_outlets(
        [lake_with_status, lake_without_status], [outlet1, outlet2, outlet3]
    )
    global_times = np.array(
        [
            np.datetime64("1999-01-01"),
            np.datetime64("2000-01-01"),
            np.datetime64("2000-02-01"),
            np.datetime64("2000-03-01"),
            np.datetime64("2000-04-01"),
            np.datetime64("2000-05-01"),
        ]
    )
    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test", global_times)

    expected = textwrap.dedent(
        """\
        begin options
        end options

        begin dimensions
          nlakes 2
          noutlets 3
          ntables 0
        end dimensions

        begin packagedata
          1 11.0 3 Naardermeer
          2 11.0 1 IJsselmeer
        end packagedata

        begin connectiondata
        1 1 2 3 3 horizontal 0.2 0.4 0.3 0.5 0.6
        1 2 2 3 4 horizontal 0.2 0.4 0.3 0.5 0.6
        1 3 2 4 4 horizontal 0.2 0.4 0.3 0.5 0.6
        2 1 2 5 5 horizontal 0.2 0.4 0.3 0.5 0.6
        end connectiondata

        begin outlets
        1 1 2 manning 0.0 2.0 3.0 4.0
        2 2 1 specified 0.0 0.0 0.0 0.0
        3 2 1 weir 0.0 0.0 0.0 0.0
        end outlets


        begin period 2
          1  stage 5.0
          2  stage 5.0
          1  rainfall 5.0
          2  rainfall 5.0
          1  evaporation 5.0
          2  evaporation 5.0
          1  runoff 5.0
          2  runoff 5.0
          1  inflow 5.0
          2  inflow 5.0
          1  withdrawal 5.0
          2  withdrawal 5.0
          2  auxiliary 5.0
          1  invert 0.3
          3  invert 0.3
          3  width 5.0
        end period

        begin period 3
          1  status ACTIVE
          2  rate 0.6
        end period

        begin period 4
          1  stage 5.0
          2  stage 5.0
          1  rainfall 5.0
          2  rainfall 5.0
          1  evaporation 5.0
          2  evaporation 5.0
          1  runoff 5.0
          2  runoff 5.0
          1  inflow 5.0
          2  inflow 5.0
          1  withdrawal 5.0
          2  withdrawal 5.0
          2  auxiliary 5.0
        end period

        begin period 5
          1  status ACTIVE
          2  rate 0.6
        end period

        begin period 6
          1  stage 5.0
          2  stage 5.0
          1  rainfall 5.0
          2  rainfall 5.0
          1  evaporation 5.0
          2  evaporation 5.0
          1  runoff 5.0
          2  runoff 5.0
          1  inflow 5.0
          2  inflow 5.0
          1  withdrawal 5.0
          2  withdrawal 5.0
          2  auxiliary 5.0
          1  invert 0.3
          3  invert 0.3
          3  width 5.0
        end period
    """
    )
    assert actual == expected


def test_lake_rendering_unstructured(basic_unstructured_dis, tmp_path, lake_table):
    """
    This test builds a lake package on an unstructured grid. It uses an outlet that only has a lakein; the
    lakeout is to an external boundary and the lakeout name is an empty string .
    """
    idomain, _, _ = basic_unstructured_dis

    is_lake1 = xu.full_like(idomain, False, dtype=bool)
    is_lake1[1, 2] = True
    is_lake1[
        1,
        2,
    ] = True
    is_lake1[1, 3] = True

    times_of_numeric_timeseries = [
        np.datetime64("2000-01-01"),
        np.datetime64("2000-03-01"),
        np.datetime64("2000-05-01"),
    ]
    numeric = xr.DataArray(
        np.full((len(times_of_numeric_timeseries)), 5.0),
        coords={"time": times_of_numeric_timeseries},
        dims=["time"],
    )

    lake1 = mf_lake.create_lake_data_unstructured(
        is_lake1,
        11.0,
        "Naardermeer",
        stage=numeric,
        rainfall=numeric,
        evaporation=numeric,
        runoff=numeric,
        inflow=numeric,
        withdrawal=numeric,
        lake_table=lake_table,
    )

    # this outlet only has an input lake. THe output lake is external and hence an empty string is passed as its name.
    outlet1 = OutletManning("Naardermeer", "", 3.0, 2.0, 3.0, 4.0)
    lake_package = Lake.from_lakes_and_outlets([lake1], [outlet1])

    global_times = np.array(
        [
            np.datetime64("1999-01-01"),
            np.datetime64("2000-01-01"),
            np.datetime64("2000-02-01"),
            np.datetime64("2000-03-01"),
            np.datetime64("2000-04-01"),
            np.datetime64("2000-05-01"),
        ]
    )
    actual = mf_lake.write_and_read(lake_package, tmp_path, "lake-test", global_times)
    expected = textwrap.dedent(
        """\
    begin options
    end options

    begin dimensions
      nlakes 1
      noutlets 1
      ntables 1
    end dimensions

    begin packagedata
      1 11.0 2 Naardermeer
    end packagedata

    begin connectiondata
    1 1 2 3 horizontal 0.2 0.4 0.3 0.5 0.6
    1 2 2 4 horizontal 0.2 0.4 0.3 0.5 0.6
    end connectiondata

    begin tables
      1 TAB6 FILEIN Naardermeer.ltbl
    end tables

    begin outlets
    1 1 0 manning 3.0 2.0 3.0 4.0
    end outlets


    begin period 2
      1  stage 5.0
      1  rainfall 5.0
      1  evaporation 5.0
      1  runoff 5.0
      1  inflow 5.0
      1  withdrawal 5.0
    end period

    begin period 4
      1  stage 5.0
      1  rainfall 5.0
      1  evaporation 5.0
      1  runoff 5.0
      1  inflow 5.0
      1  withdrawal 5.0
    end period

    begin period 6
      1  stage 5.0
      1  rainfall 5.0
      1  evaporation 5.0
      1  runoff 5.0
      1  inflow 5.0
      1  withdrawal 5.0
    end period
    """
    )
    assert actual == expected
