# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""CMEMS valid-cell mask for site pre-filtering.

OTEX classifies sites with ETOPO 2022 bathymetry (60 arcsec), while CMEMS
GLORYS12v1 uses ETOPO2 (~4 km). Many cells that ETOPO 2022 puts at
600-3000 m are land or below the model seafloor in CMEMS, so
``data_processing`` would drop them as NaN; around banks and channels
(Bahamas, Maldives, Marshall Islands) that can be over 90 % of the
candidates.

The mask comes from a single-time, single-depth CMEMS snapshot per bbox,
cached under ``$OTEX_CACHE_DIR/cmems_mask`` (default
``~/.otex/cache/cmems_mask``). :func:`otex.data.sites.build_sites` takes
its valid cells as the candidate sites. On machines without internet,
warm the cache first on one that has it; later calls read it offline.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Tuple

import numpy as np


# Same product as otex.data.cmems.download_data.
_CMEMS_DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
_CMEMS_VERSION = "202311"

# Snapshot date for the mask. Any date in the reanalysis window works;
# the mask only changes with CMEMS bathymetry revisions.
_MASK_DATE = "2023-01-01"


def _cache_dir() -> Path:
    base = os.environ.get("OTEX_CACHE_DIR")
    d = (Path(base) if base else Path.home() / ".otex" / "cache") / "cmems_mask"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(west: float, east: float, south: float, north: float,
               depth_m: float) -> str:
    payload = repr((round(west, 4), round(east, 4),
                    round(south, 4), round(north, 4),
                    round(depth_m, 2))).encode()
    return hashlib.sha1(payload).hexdigest()[:14]


def _download_snapshot(nc_path: Path, west: float, east: float,
                       south: float, north: float,
                       depth_m: float) -> None:
    """Fetch a 1-day, 1-depth CMEMS thetao subset covering the bbox to ``nc_path``.

    Same client and dataset as :func:`otex.data.cmems.download_data`, so
    the mask is on the same model grid.
    """
    import copernicusmarine

    copernicusmarine.subset(
        dataset_id=_CMEMS_DATASET,
        dataset_version=_CMEMS_VERSION,
        variables=['thetao'],
        minimum_longitude=float(west),
        maximum_longitude=float(east),
        minimum_latitude=float(south),
        maximum_latitude=float(north),
        minimum_depth=float(depth_m),
        maximum_depth=float(depth_m),
        start_datetime=_MASK_DATE,
        end_datetime=_MASK_DATE,
        output_directory=str(nc_path.parent),
        output_filename=nc_path.name,
        netcdf3_compatible=True,
        force_download=True,
    )


def cmems_valid_mask(west: float, east: float, south: float, north: float,
                     depth_m: float,
                     refresh: bool = False,
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the CMEMS-grid valid-cell mask for a bbox at ``depth_m``.

    Parameters
    ----------
    west, east, south, north : float
        Bounding box in degrees.
    depth_m : float
        Depth at which to sample the mask (positive metres below sea
        surface). Cells where CMEMS returns NaN at this depth are
        marked ``False`` (typically because CMEMS bathymetry places
        the seafloor above ``depth_m`` at that cell).
    refresh : bool
        If True, ignore any cached mask and re-download.

    Returns
    -------
    (lons, lats, mask) : (ndarray, ndarray, ndarray)
        1-D longitude and latitude arrays and a 2-D boolean mask
        indexed as ``mask[lat_i, lon_i]``. ``True`` means CMEMS has
        valid ocean data at that cell + depth.

    Notes
    -----
    Requires ``copernicusmarine`` and (on the first call per bbox)
    an active internet connection with CMEMS credentials configured.
    Subsequent calls read the on-disk cache and are offline.
    """
    import xarray as xr

    key = _cache_key(west, east, south, north, depth_m)
    nc_path = _cache_dir() / f"cmems_mask_{key}.nc"

    if refresh or not nc_path.exists():
        _download_snapshot(nc_path, west, east, south, north, depth_m)

    with xr.open_dataset(nc_path) as ds:
        # thetao is (time, depth, latitude, longitude) with length-1 time and depth.
        thetao = ds['thetao'].isel(time=0, depth=0).values
        lons = np.asarray(ds['longitude'].values, dtype=np.float64)
        lats = np.asarray(ds['latitude'].values, dtype=np.float64)

    mask = ~np.isnan(thetao)
    return lons, lats, mask

