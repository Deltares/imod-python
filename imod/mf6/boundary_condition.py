import abc
import pathlib
from collections.abc import MutableMapping
from copy import copy, deepcopy
from typing import Any

import numpy as np
import xarray as xr
import xugrid as xu

from imod.common.interfaces.iboundarycondition import IBoundaryCondition
from imod.common.utilities.value_filters import enforce_scalar
from imod.mf6.auxiliary_variables import (
    expand_transient_auxiliary_variables,
    get_variable_names,
)
from imod.mf6.package import Package
from imod.mf6.utilities.package import get_repeat_stress
from imod.mf6.write_context import WriteContext
from imod.typing import GridDataArray
from imod.typing.grid import GridDataset


def _dis_recarr(arrdict: dict[str, Any], layer: Any, notnull: Any) -> np.ndarray:
    # Define the numpy structured array dtype
    index_spec = [("layer", np.int32), ("row", np.int32), ("column", np.int32)]
    field_spec = [(key, np.float64) for key in arrdict]
    sparse_dtype = np.dtype(index_spec + field_spec)
    # Initialize the structured array
    nrow = notnull.sum()
    recarr = np.empty(nrow, dtype=sparse_dtype)
    # Fill in the indices
    if notnull.ndim == 2:
        recarr["row"], recarr["column"] = (np.argwhere(notnull) + 1).transpose()
        recarr["layer"] = layer
    else:
        ilayer, irow, icolumn = np.argwhere(notnull).transpose()
        recarr["row"] = irow + 1
        recarr["column"] = icolumn + 1
        recarr["layer"] = layer[ilayer]
    return recarr


def _disv_recarr(arrdict: dict[str, Any], layer: Any, notnull: Any) -> np.ndarray:
    # Define the numpy structured array dtype
    index_spec = [("layer", np.int32), ("cell2d", np.int32)]
    field_spec = [(key, np.float64) for key in arrdict]
    sparse_dtype = np.dtype(index_spec + field_spec)
    # Initialize the structured array
    nrow = notnull.sum()
    recarr = np.empty(nrow, dtype=sparse_dtype)
    # Fill in the indices
    if notnull.ndim == 1 and layer.size == 1:
        recarr["cell2d"] = (np.argwhere(notnull) + 1).transpose()
        recarr["layer"] = layer
    else:
        ilayer, icell2d = np.argwhere(notnull).transpose()
        recarr["cell2d"] = icell2d + 1
        recarr["layer"] = layer[ilayer]
    return recarr


class BoundaryCondition(Package, IBoundaryCondition, abc.ABC):
    """
    BoundaryCondition is used to share methods for specific stress packages
    with a time component.

    It is not meant to be used directly, only to inherit from, to implement new
    packages.

    This class only supports `list input
    <https://water.usgs.gov/water-resources/software/MODFLOW-6/mf6io_6.0.4.pdf#page=19>`_,
    not the array input which is used in :class:`Package`.
    """

    def __init__(
        self, allargs: MutableMapping[str, GridDataArray | float | int | bool | str]
    ) -> None:
        # Convert repeat_stress in dict to a xr.DataArray in the right shape if
        # necessary, which is required to merge it into the dataset.
        if "repeat_stress" in allargs.keys() and isinstance(
            allargs["repeat_stress"], dict
        ):
            allargs["repeat_stress"] = get_repeat_stress(allargs["repeat_stress"])
        # Call the Package constructor, this merges the arguments into a dataset.
        super().__init__(allargs)
        if "concentration" in allargs.keys() and allargs["concentration"] is None:
            # Remove vars inplace
            del self.dataset["concentration"]
            del self.dataset["concentration_boundary_type"]
        else:
            expand_transient_auxiliary_variables(self)

    def _max_active_n(self) -> int:
        """
        Determine the maximum active number of cells that are active
        during a stress period.
        """
        if not hasattr(self, "_period_data") or len(self._period_data) == 0:
            raise ValueError("No period data variables defined for this package.")
        # Get the last period data element to work around the first variable
        # (cellid) of the Mf6HorizontalFlowBarrier having an additional
        # dimension.
        da = self.dataset[self._period_data[-1]]
        if "time" in da.coords:
            nmax = int(da.groupby("time").count(xr.ALL_DIMS).max())
        else:
            nmax = int(da.count())
        return nmax

    def _write_binaryfile(
        self, outpath: str | pathlib.Path, struct_array: np.ndarray
    ) -> None:
        with open(outpath, "w") as f:
            struct_array.tofile(f)

    def _write_textfile(
        self, outpath: str | pathlib.Path, struct_array: np.ndarray
    ) -> None:
        fields = struct_array.dtype.fields
        if fields is None:
            raise ValueError("struct_array should be a structured array")
        fmt = [self._number_format(field[0]) for field in fields.values()]
        header = " ".join(list(fields.keys()))
        np.savetxt(fname=outpath, X=struct_array, fmt=fmt, header=header)

    def _write_datafile(
        self, outpath: pathlib.Path, ds: GridDataset, binary: bool
    ) -> int:
        """
        Writes a modflow6 binary data file. Returns the number of records
        written.
        """
        # Compute all variables of the stress period together: with dask-backed
        # data, accessing ``.values`` per variable would evaluate the task
        # graph they share (e.g. a common source of head and conductance) once
        # per variable.
        ds = ds.compute()
        layer = ds["layer"].values if "layer" in ds.coords else None
        arrdict = self._ds_to_arrdict(ds)
        struct_array = self._to_struct_array(arrdict, layer)
        outpath.parent.mkdir(exist_ok=True, parents=True)
        if binary:
            self._write_binaryfile(outpath, struct_array)
        else:
            self._write_textfile(outpath, struct_array)
        return int(struct_array.size)

    def _ds_to_arrdict(self, ds: GridDataset) -> dict[str, np.ndarray]:
        for datavar in ds.data_vars:
            if ds[datavar].shape == ():
                raise ValueError(
                    f"{datavar} in {self._pkg_id} package cannot be a scalar"
                )

        arrdict: dict[str, np.ndarray] = {}
        for datavar in ds.data_vars:
            arrdict[str(datavar)] = ds[datavar].values

        return arrdict

    def _to_struct_array(
        self, arrdict: dict[str, np.ndarray], layer: np.ndarray | None
    ) -> np.ndarray:
        """Convert from dense arrays to list based input"""
        # TODO stream the data per stress period
        # TODO add pkgcheck that period table aligns
        # Get the number of valid values
        if layer is None:
            raise ValueError("Layer should be provided")

        data = next(iter(arrdict.values()))
        notnull = ~np.isnan(data)

        if isinstance(self.dataset, xr.Dataset):
            recarr = _dis_recarr(arrdict, layer, notnull)
        elif isinstance(self.dataset, xu.UgridDataset):
            recarr = _disv_recarr(arrdict, layer, notnull)
        else:
            raise TypeError(
                "self.dataset should be xarray.Dataset or xugrid.UgridDataset,"
                f" is {type(self.dataset)} instead"
            )
        # Fill in the data
        for key, arr in arrdict.items():
            values = arr[notnull].astype(np.float64)
            recarr[key] = values

        return recarr

    def _period_paths(
        self,
        directory: pathlib.Path | str,
        pkgname: str,
        globaltimes: list[np.datetime64] | np.ndarray,
        bin_ds: GridDataset,
        binary: bool,
    ) -> dict[np.int64, str]:
        directory = pathlib.Path(directory) / pkgname

        if binary:
            ext = "bin"
        else:
            ext = "dat"

        periods: dict[np.int64, str] = {}
        # Force to np.int64 for mypy and numpy >= 2.2.4
        one = np.int64(1)
        if "time" in bin_ds:  # one of bin_ds has time
            package_times = bin_ds.coords["time"].values
            starts = np.searchsorted(globaltimes, package_times) + one
            for i, start in enumerate(starts):
                path = directory / f"{self._pkg_id}-{i}.{ext}"
                periods[start] = path.as_posix()

            repeat_stress = self.dataset.get("repeat_stress")
            if repeat_stress is not None and repeat_stress.values[()] is not None:
                keys = repeat_stress.isel(repeat_items=0).values
                values = repeat_stress.isel(repeat_items=1).values
                repeat_starts = np.searchsorted(globaltimes, keys) + one
                values_index = np.searchsorted(globaltimes, values) + one
                for j, start_repeat in zip(values_index, repeat_starts):
                    periods[start_repeat] = periods[j]
                # Now make sure the periods are sorted by key.
                periods = dict(sorted(periods.items()))
        else:
            path = directory / f"{self._pkg_id}.{ext}"
            periods[one] = path.as_posix()

        return periods

    def _get_unfiltered_pkg_options(
        self,
        predefined_options: dict[str, Any],
        not_options: list[str] | None = None,
    ) -> dict[str, Any]:
        options = copy(predefined_options)

        if not_options is None:
            other_exceptions = ["concentration", "repeat_stress"]
            not_options = self._get_period_varnames() + other_exceptions

        for varname in self.dataset.data_vars.keys():  # pylint:disable=no-member
            if varname in not_options:
                continue
            v = enforce_scalar(self.dataset[varname])
            options[str(varname)] = v
        return options

    def _get_pkg_options(
        self,
        predefined_options: dict[str, Any],
        not_options: list[str] | None = None,
    ) -> dict[str, Any]:
        unfiltered_options = self._get_unfiltered_pkg_options(
            predefined_options, not_options=not_options
        )
        # Filter out options which are None or False
        options = {
            key: value
            for key, value in unfiltered_options.items()
            if self._valid(value)
        }
        return options

    def _get_bin_ds(self) -> GridDataset:
        """
        Get binary dataset data for stress periods, this data will be written to
        datafiles. This method can be overriden to do some extra operations on
        this dataset before writing.
        """
        return self[self._get_period_varnames()]

    def _render(
        self,
        directory: pathlib.Path | str,
        pkgname: str,
        globaltimes: list[np.datetime64] | np.ndarray,
        binary: bool,
    ) -> str:
        """Render fills in the template only, doesn't write binary data"""
        d: dict[str, Any] = {"binary": binary}
        bin_ds = self._get_bin_ds()
        # construct the rest (dict for render)
        d = self._get_pkg_options(d)
        # _write writes the period data first and keeps the largest number of
        # records, so that the data need not be computed again to count them.
        maxbound = getattr(self, "_written_maxbound", None)
        d["maxbound"] = self._max_active_n() if maxbound is None else maxbound
        d["periods"] = self._period_paths(
            directory, pkgname, globaltimes, bin_ds, binary
        )

        if (hasattr(self, "_auxiliary_data")) and (names := get_variable_names(self)):
            d["auxiliary"] = names

        return self._template.render(d)

    def _write_perioddata(
        self, directory: pathlib.Path, pkgname: str, binary: bool
    ) -> int | None:
        """
        Writes the data file of every stress period. Returns the largest
        number of records of a stress period (maxbound), or None when the
        package has no period data.
        """
        if len(self._get_period_varnames()) == 0:
            return None
        bin_ds = self._get_bin_ds()

        if binary:
            ext = "bin"
        else:
            ext = "dat"

        if "time" in bin_ds:  # one of bin_ds has time
            maxbound = 0
            for i in range(len(self.dataset.time)):
                path = directory / pkgname / f"{self._pkg_id}-{i}.{ext}"
                n = self._write_datafile(
                    path, bin_ds.isel(time=i), binary=binary
                )  # one timestep
                maxbound = max(maxbound, n)
        else:
            path = directory / pkgname / f"{self._pkg_id}.{ext}"
            maxbound = self._write_datafile(path, bin_ds, binary=binary)
        return maxbound

    def _write(
        self,
        pkgname: str,
        globaltimes: list[np.datetime64] | np.ndarray,
        write_context: WriteContext,
    ) -> None:
        """
        writes the binary data and the blockfile

        directory is modelname

        The period data are written first: the blockfile needs maxbound, the
        largest number of records of a stress period, which is then known
        without computing the (possibly lazy) data a second time.
        """
        directory = write_context.write_directory
        maxbound = self._write_perioddata(
            directory=directory,
            pkgname=pkgname,
            binary=write_context.use_binary,
        )
        self._written_maxbound = maxbound
        try:
            super()._write(pkgname, globaltimes, write_context)
        finally:
            self._written_maxbound = None

    def _get_period_varnames(self) -> list[str]:
        """
        Get variable names for transient data of this package. These will be the
        variables that are written to binary files and referenced in the block
        file.

        Returns
        -------
        list[str]
            List of variable names that are used for transient data in this
            package.

        Examples
        --------
        To get the variable names for transient data in a package, e.g. a River
        package:

        >>> river = imod.mf6.River.from_file("river_with_concentration.nc")
        >>> river._get_period_varnames()
        >>> # prints: ['stage', 'conductance', 'bottom_elevation', 'species1', 'species2']
        """
        result: list[str] = []
        if hasattr(self, "_period_data"):
            result.extend(self._period_data)
        if hasattr(self, "_optional_data"):
            for varname in self._optional_data:
                if varname in self.dataset.data_vars:
                    result.append(varname)
        if hasattr(self, "_auxiliary_data"):
            result.extend(get_variable_names(self))

        return result


class AdvancedBoundaryCondition(BoundaryCondition, abc.ABC):
    """
    Class dedicated to advanced boundary conditions, since MF6 does not support
    binary files for Advanced Boundary conditions.

    The advanced boundary condition packages are: "uzf", "lak", "maw", "sfr".

    """

    def _get_field_spec_from_dtype(self, recarr: Any) -> list[tuple[str, Any]]:
        """
        From https://stackoverflow.com/questions/21777125/how-to-output-dtype-to-a-list-or-dict
        """
        return [
            (x, y[0])
            for x, y in sorted(recarr.dtype.fields.items(), key=lambda k: k[1])
        ]

    def _write_file(self, outpath: str | pathlib.Path, sparse_data: Any) -> None:
        """
        Write to textfile, which is necessary for Advanced Stress Packages
        """
        fields = sparse_data.dtype.fields
        fmt = [self._number_format(field[0]) for field in fields.values()]
        header = " ".join(list(fields.keys()))
        np.savetxt(fname=outpath, X=sparse_data, fmt=fmt, header=header)

    @abc.abstractmethod
    def _package_data_to_sparse(self) -> Any:
        """
        Get packagedata, override with function for the advanced boundary
        condition in particular
        """
        return

    def _write_packagedata(
        self, directory: pathlib.Path, pkgname: str, binary: bool
    ) -> None:
        outpath = directory / pkgname / f"{self._pkg_id}-pkgdata.dat"
        outpath.parent.mkdir(exist_ok=True, parents=True)
        package_data = self._package_data_to_sparse()
        self._write_file(outpath, package_data)

    def _write(
        self,
        pkgname: str,
        globaltimes: list[np.datetime64] | np.ndarray,
        write_context: WriteContext,
    ) -> None:
        boundary_condition_write_context = deepcopy(write_context)
        boundary_condition_write_context.use_binary = False

        self._fill_stress_perioddata()
        super()._write(pkgname, globaltimes, boundary_condition_write_context)

        directory = boundary_condition_write_context.write_directory
        self._write_packagedata(directory, pkgname, binary=False)

    @abc.abstractmethod
    def _fill_stress_perioddata(self) -> None:
        raise NotImplementedError
