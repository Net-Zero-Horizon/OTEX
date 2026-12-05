# -*- coding: utf-8 -*-
"""HYCOM ocean temperature download over OPeNDAP (no authentication).

Two experiments are used:
  - GLBv0.08/expt_53.X  (reanalysis, 1994-2015)
  - GLBy0.08/expt_93.0  (analysis, Dec 2018 - Sep 2024; OTEX uses 2019-2024)

Files are written with CMEMS variable and dimension names so that
:func:`otex.data.cmems.data_processing` reads them unchanged.
"""

import os
from time import time as _time

import numpy as np

# HYCOM standard depth levels (40 layers), in metres.
HYCOM_DEPTHS = [
    0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0,
    30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
    125.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0, 700.0,
    800.0, 900.0, 1000.0, 1250.0, 1500.0, 2000.0, 2500.0, 3000.0,
    4000.0, 5000.0,
]

HYCOM_EXPERIMENTS = {
    "reanalysis": {
        "url": "https://tds.hycom.org/thredds/dodsC/GLBv0.08/expt_53.X",
        "years": (1994, 2015),
        "time_origin": "2000-01-01 00:00:00",
    },
    "analysis": {
        "url": "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0",
        "years": (2019, 2024),
        "time_origin": "2000-01-01 00:00:00",
    },
}


def get_nearest_hycom_depth(target_depth: float) -> float:
    """Return the HYCOM standard depth level nearest to ``target_depth`` (m, positive down)."""
    return min(HYCOM_DEPTHS, key=lambda d: abs(d - target_depth))


def hycom_levels_around(depth: float) -> list:
    """The HYCOM levels on both sides of ``depth`` [m], or the one level at it,
    from which :func:`otex.data.cmems.data_processing` interpolates."""
    from .cmems import _LEVEL_TOLERANCE
    levels = np.asarray(HYCOM_DEPTHS)
    at = np.flatnonzero(np.abs(levels - depth) <= _LEVEL_TOLERANCE * depth)
    if at.size:
        return [float(levels[at[0]])]
    if not levels[0] < depth < levels[-1]:
        raise ValueError(f"{depth} m is outside the HYCOM levels ({levels[0]}-{levels[-1]} m)")
    return [float(levels[levels < depth].max()), float(levels[levels > depth].min())]


def get_hycom_experiment(year: int) -> dict:
    """Select the appropriate HYCOM experiment for *year*.

    Raises
    ------
    ValueError
        If ``year`` is outside 1994-2015 and 2019-2024 (including the
        2016-2018 gap between the two products).
    """
    for exp in HYCOM_EXPERIMENTS.values():
        y_min, y_max = exp["years"]
        if y_min <= year <= y_max:
            return exp
    raise ValueError(
        f"HYCOM data is not available for year {year}.  "
        f"Available ranges: reanalysis 1994-2015, analysis 2019-2024."
    )


def _lon_to_360(lon: float) -> float:
    """Convert longitude from -180..180 to 0..360 (HYCOM convention)."""
    return lon % 360.0


def download_data(cost_level, inputs, studied_region, new_path):
    """Download HYCOM ocean temperature data for a region.

    Drop-in replacement for :func:`otex.data.cmems.download_data`: same
    signature, same file names (``T_<depth>m_<year>_<region>_<part>.nc``)
    and CMEMS variable and dimension names (``thetao``, ``latitude``,
    ``longitude``, ``depth``, ``time``). Each file holds the HYCOM levels
    on both sides of its inlet depth (:func:`hycom_levels_around`). Files
    are tagged ``otex_data_source = 'HYCOM'``.

    Parameters
    ----------
    cost_level : str
        Unused; kept for signature compatibility.
    inputs : dict
        Configuration dictionary (from ``parameters_and_constants``).
    studied_region : str
        Country / territory name or ISO code, resolved with
        :func:`otex.data.regions.resolve_region`.
    new_path : str
        Output directory for downloaded NetCDF files.

    Returns
    -------
    list[str]
        Paths to downloaded NetCDF files (WW files first, then CW).

    Raises
    ------
    ValueError
        If a year falls outside the HYCOM experiments (see
        :func:`get_hycom_experiment`).
    """
    import xarray as xr

    from otex.data.regions import resolve_region
    from otex.data.sites import _DEFAULT_OFFSHORE_BUFFER_DEG, _expand_bbox

    print(f"    [HYCOM download] Resolving region: {studied_region}", flush=True)
    region = resolve_region(studied_region)
    parts_list = [_expand_bbox(b, _DEFAULT_OFFSHORE_BUFFER_DEG) for b in region.bboxes]
    parts = len(parts_list)

    depth_WW = inputs["length_WW_inlet"]
    depth_CW = inputs["length_CW_inlet"]

    # Without year_start / year_end, use the year of date_start.
    year_start = inputs.get("year_start")
    year_end = inputs.get("year_end")
    if year_start is None or year_end is None:
        single_year = int(inputs["date_start"][:4])
        year_start = year_start or single_year
        year_end = year_end or single_year
    years = list(range(int(year_start), int(year_end) + 1))

    files: list[str] = []

    for depth in [depth_WW, depth_CW]:
        levels = hycom_levels_around(depth)
        print(
            f"    [HYCOM download] Requested depth {depth}m → HYCOM levels {levels} m",
            flush=True,
        )

        for part in range(parts):
            _bbox = parts_list[part]
            north = float(_bbox.north)
            south = float(_bbox.south)
            west = float(_bbox.west)
            east = float(_bbox.east)

            for year in years:
                date_start = f"{year}-01-01 00:00:00"
                date_end = f"{year}-12-31 21:00:00"

                experiment = get_hycom_experiment(year)
                opendap_url = experiment["url"]
                print(
                    f"    [HYCOM download] Year {year}: experiment {opendap_url} "
                    f"(covers {experiment['years'][0]}-{experiment['years'][1]})",
                    flush=True,
                )

                filename = (
                    f"T_{round(depth, 0)}m_{year}"
                    f"_{studied_region}_{part + 1}.nc"
                ).replace(" ", "_")
                filepath = os.path.join(new_path, filename)
                files.append(filepath)

                if os.path.exists(filepath):
                    try:
                        import netCDF4

                        nc = netCDF4.Dataset(filepath, "r")
                        nc.close()
                        readable = True
                    except Exception:
                        readable = False
                        print(
                            f"    [HYCOM download] {filename} is corrupted, re-downloading...",
                            flush=True,
                        )
                        try:
                            os.remove(filepath)
                        except OSError:
                            pass

                    if readable:
                        # The name encodes neither the data source nor the
                        # window, so check both. Outside the try above so a
                        # mismatch raises instead of the file being deleted.
                        from otex.data.cache_validation import validate_cached_file
                        from otex.data.cmems import _brackets
                        validate_cached_file(filepath, "HYCOM", north, south, west, east)
                        with netCDF4.Dataset(filepath, "r") as cached:
                            cached_levels = np.asarray(cached.variables["depth"][:], dtype=np.float64)
                        if _brackets(cached_levels, depth):
                            print(
                                f"    [HYCOM download] {filename} already exists and is valid.",
                                flush=True,
                            )
                            continue
                        # Files of earlier versions hold only the level nearest the inlet.
                        print(
                            f"    [HYCOM download] {filename} holds the levels {cached_levels} m, "
                            f"not both sides of {depth} m: downloading it again.",
                            flush=True,
                        )
                        os.remove(filepath)

                start_time = _time()
                print(
                    f"    [HYCOM download] Downloading {filename} "
                    f"(depths={levels} m, part {part + 1}/{parts})...",
                    flush=True,
                )

                west_360 = _lon_to_360(west)
                east_360 = _lon_to_360(east)

                # OPeNDAP time axis is in hours since the experiment's origin.
                import datetime

                t_origin = datetime.datetime.strptime(
                    experiment["time_origin"], "%Y-%m-%d %H:%M:%S"
                )
                t_start = datetime.datetime.strptime(date_start, "%Y-%m-%d %H:%M:%S")
                t_end = datetime.datetime.strptime(date_end, "%Y-%m-%d %H:%M:%S")

                hours_start = (t_start - t_origin).total_seconds() / 3600.0
                hours_end = (t_end - t_origin).total_seconds() / 3600.0

                # Lazy open; data is transferred by .load() below.
                ds = xr.open_dataset(opendap_url, decode_times=False)

                try:
                    ds_depth = ds.sel(depth=levels, method="nearest")

                    ds_time = ds_depth.sel(
                        time=slice(hours_start, hours_end),
                    )

                    # In 0-360, a window crossing the prime meridian has west > east.
                    if west_360 <= east_360:
                        ds_sub = ds_time.sel(
                            lat=slice(south, north),
                            lon=slice(west_360, east_360),
                        )
                    else:
                        ds_west = ds_time.sel(
                            lat=slice(south, north),
                            lon=slice(west_360, 360.0),
                        )
                        ds_east = ds_time.sel(
                            lat=slice(south, north),
                            lon=slice(0.0, east_360),
                        )
                        ds_sub = xr.concat([ds_west, ds_east], dim="lon")

                    temp = ds_sub["water_temp"].load()

                    # CMEMS layout: thetao(time, depth, latitude, longitude).
                    out_ds = xr.Dataset(
                        {
                            "thetao": xr.DataArray(
                                temp.values[:, np.newaxis, :, :]
                                if temp.ndim == 3
                                else temp.values,
                                dims=["time", "depth", "latitude", "longitude"],
                            ),
                        },
                        coords={
                            "time": (
                                "time",
                                ds_sub["time"].values,
                                {"units": f"hours since {experiment['time_origin']}"},
                            ),
                            "depth": ("depth", levels),
                            "latitude": ("latitude", ds_sub["lat"].values),
                            "longitude": (
                                "longitude",
                                # Back to -180..180, as in CMEMS.
                                np.where(
                                    ds_sub["lon"].values > 180,
                                    ds_sub["lon"].values - 360,
                                    ds_sub["lon"].values,
                                ),
                            ),
                        },
                    )

                    # Lets otex.data.cache_validation tell it from a CMEMS
                    # download of the same name.
                    out_ds.attrs["otex_data_source"] = "HYCOM"
                    out_ds.attrs["source"] = opendap_url

                    os.makedirs(os.path.dirname(filepath) or new_path, exist_ok=True)

                    out_ds.to_netcdf(filepath, format="NETCDF3_CLASSIC")
                    elapsed = (_time() - start_time) / 60
                    print(
                        f"    [HYCOM download] {filename} saved. "
                        f"Time: {elapsed:.2f} minutes.",
                        flush=True,
                    )

                finally:
                    ds.close()

    print(f"    [HYCOM download] Returning {len(files)} files", flush=True)
    return files
