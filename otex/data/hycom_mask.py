# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""HYCOM valid-cell mask for site pre-filtering.

HYCOM counterpart of :mod:`otex.data.cmems_mask`. HYCOM GLBv/GLBy0.08 has
its own bathymetry and grid (~0.04° lat × 0.08° lon, longitudes in 0-360),
so the CMEMS mask does not transfer. The mask comes from a single-time,
single-depth ``water_temp`` snapshot fetched over OPeNDAP (no
authentication) and cached under ``$OTEX_CACHE_DIR/hycom_mask`` (default
``~/.otex/cache/hycom_mask``). :func:`otex.data.sites.build_sites` uses it
when ``data_source='HYCOM'``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Tuple

import numpy as np

from .hycom import (
    get_hycom_experiment,
    get_nearest_hycom_depth,
    _lon_to_360,
)


def _cache_dir() -> Path:
    base = os.environ.get("OTEX_CACHE_DIR")
    d = (Path(base) if base else Path.home() / ".otex" / "cache") / "hycom_mask"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(west: float, east: float, south: float, north: float,
               depth_m: float, experiment_url: str) -> str:
    payload = repr((round(west, 4), round(east, 4),
                    round(south, 4), round(north, 4),
                    round(depth_m, 2), experiment_url)).encode()
    return hashlib.sha1(payload).hexdigest()[:14]


def _download_snapshot(nc_path: Path, west: float, east: float,
                       south: float, north: float,
                       depth_m: float, experiment: dict) -> None:
    """Fetch a single-time, single-depth HYCOM ``water_temp`` slice to ``nc_path``.

    The bbox is converted to HYCOM's 0-360 longitudes and the depth snapped
    to the nearest of its 40 levels.
    """
    import xarray as xr

    w360 = _lon_to_360(west)
    e360 = _lon_to_360(east)
    hycom_depth = get_nearest_hycom_depth(depth_m)

    ds = xr.open_dataset(experiment['url'], decode_times=False)
    try:
        field = ds['water_temp'].sel(lat=slice(south, north), depth=hycom_depth).isel(time=0)
        if w360 <= e360:
            sub = field.sel(lon=slice(w360, e360))
        else:
            # A bbox spanning 0° longitude wraps on the 0-360 axis.
            sub = xr.concat([field.sel(lon=slice(w360, 360.0)),
                             field.sel(lon=slice(0.0, e360))], dim='lon')
        # DataArray.to_netcdf keeps the coordinates, including the scalar depth.
        sub.load().to_netcdf(nc_path)
    finally:
        ds.close()


def hycom_valid_mask(west: float, east: float, south: float, north: float,
                     depth_m: float,
                     year: int = 2023,
                     refresh: bool = False,
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the HYCOM valid-cell mask for a bbox at ``depth_m``.

    Parameters
    ----------
    west, east, south, north : float
        Bounding box in the -180..180 longitude convention. Converted
        to 0-360 internally for the HYCOM query.
    depth_m : float
        Depth in metres (positive downward). Snapped to the nearest of
        the 40 HYCOM standard levels via
        :func:`otex.data.hycom.get_nearest_hycom_depth`.
    year : int
        Selects the HYCOM experiment (``GLBv0.08/expt_53.X`` for
        1994-2015, ``GLBy0.08/expt_93.0`` for 2019-2024). The mask is
        effectively time-invariant, but experiments can differ in land
        mask.
    refresh : bool
        If True, ignore any cached mask and re-download.

    Returns
    -------
    (lons, lats, mask) : (ndarray, ndarray, ndarray)
        1-D longitude (in -180..180) and latitude arrays and a 2-D
        boolean mask indexed as ``mask[lat_i, lon_i]``. ``True`` means
        HYCOM has valid ocean data at that cell + depth.
    """
    import xarray as xr

    experiment = get_hycom_experiment(int(year))

    key = _cache_key(west, east, south, north, depth_m, experiment['url'])
    nc_path = _cache_dir() / f"hycom_mask_{key}.nc"

    if refresh or not nc_path.exists():
        _download_snapshot(nc_path, west, east, south, north,
                           depth_m, experiment)

    with xr.open_dataset(nc_path) as ds:
        # Dims (lat, lon) after the depth .sel and .isel(time=0).
        water_temp = ds['water_temp'].values
        lons_360 = np.asarray(ds['lon'].values, dtype=np.float64)
        lats = np.asarray(ds['lat'].values, dtype=np.float64)

    # To -180..180, sorted ascending so index lookups are monotonic.
    lons = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
    order = np.argsort(lons)
    lons = lons[order]
    mask = ~np.isnan(water_temp)
    mask = mask[:, order]

    return lons, lats, mask

