# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
"""
Created on Fri Mar  3 16:08:37 2023

@author: jkalanger
"""

import netCDF4
import pandas as pd
import numpy as np

import sys
# HDF5 files pickled under NumPy < 2 reference numpy.core, renamed numpy._core in NumPy 2.
if not hasattr(np, 'core'):
    np.core = np._core

import datetime
import os
import re
import time as _time_module
from collections import defaultdict

from ..economics.costs import transmission_efficiency

# Imported on first call to download_data; the processing helpers work without it.
copernicusmarine = None

# File locking: fcntl on Unix, msvcrt on Windows.
if sys.platform == 'win32':
    import msvcrt
    FCNTL_AVAILABLE = False
else:
    import fcntl
    FCNTL_AVAILABLE = True

_sleep = _time_module.sleep
_time = _time_module.time

def lock_file(file_handle, blocking=True):
    """Take an exclusive lock on an open file.

    On Windows a blocking call tries 10 times, 0.1 s apart, then raises
    IOError.
    """
    if FCNTL_AVAILABLE:
        if blocking:
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX)
        else:
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        retry = 0
        max_retries = 10 if blocking else 1
        while retry < max_retries:
            try:
                msvcrt.locking(file_handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except IOError:
                if retry < max_retries - 1:
                    _sleep(0.1)
                    retry += 1
                else:
                    raise

def unlock_file(file_handle):
    """Release a lock taken with :func:`lock_file`."""
    if FCNTL_AVAILABLE:
        fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)
    else:
        try:
            msvcrt.locking(file_handle.fileno(), msvcrt.LK_UNLCK, 1)
        except IOError:
            pass  # Already unlocked


def download_data(cost_level,inputs,studied_region,new_path):
    """Download daily CMEMS temperature at the WW and CW inlet depths for a region.

    Source: ``cmems_mod_glo_phy_my_0.083deg_P1D-m`` (version 202311),
    variable ``thetao``. Writes one NetCDF per (depth, bbox part, year) to
    ``new_path`` as ``T_<depth>m_<year>_<region>_<part>.nc``, which keeps each
    request small; :func:`data_processing` groups the files by year. An existing
    readable file is reused after
    :func:`otex.data.cache_validation.validate_cached_file` checks it; an
    unreadable one is deleted and downloaded again.

    Returns
    -------
    list[str]
        File paths, all WW files first, then CW.
    """
    global copernicusmarine
    if copernicusmarine is None:
        import copernicusmarine as _cm
        copernicusmarine = _cm

    print(f"    [download_data] Resolving region: {studied_region}", flush=True)
    from otex.data.regions import resolve_region
    from otex.data.sites import _DEFAULT_OFFSHORE_BUFFER_DEG, _expand_bbox
    region = resolve_region(studied_region)
    # Pad the land bbox with an offshore buffer so the window covers deep water.
    parts_list = [_expand_bbox(b, _DEFAULT_OFFSHORE_BUFFER_DEG) for b in region.bboxes]
    parts = len(parts_list)
    print(f"    [download_data] Resolved to {parts} bbox part(s)", flush=True)

    depth_WW = inputs['length_WW_inlet']
    depth_CW = inputs['length_CW_inlet']

    # Without year_start / year_end, use the year of date_start.
    year_start = inputs.get('year_start')
    year_end = inputs.get('year_end')
    if year_start is None or year_end is None:
        single_year = int(inputs['date_start'][0:4])
        year_start = year_start or single_year
        year_end = year_end or single_year
    years = list(range(int(year_start), int(year_end) + 1))

    files = []
    print(f"    [download_data] Starting download loop for depths: {depth_WW}, {depth_CW}; years: {years}", flush=True)
    for depth in [depth_WW,depth_CW]:
        print(f"    [download_data] Processing depth: {depth}m", flush=True)
        for part in range(0,parts):
            print(f"    [download_data] Processing part {part+1}/{parts}", flush=True)

            print("    [download_data] Getting coordinates...", flush=True)
            _bbox = parts_list[part]
            north = float(_bbox.north)
            south = float(_bbox.south)
            west = float(_bbox.west)
            east = float(_bbox.east)
            print(f"    [download_data] Coordinates: N={north}, S={south}, W={west}, E={east}", flush=True)

            for year in years:
                date_start = f'{year}-01-01 00:00:00'
                date_end = f'{year}-12-31 21:00:00'

                start_time = _time()
                print(f"    [download_data] Creating filename for year {year}...", flush=True)
                filename = f'T_{round(depth,0)}m_{year}_{studied_region}_{part+1}.nc'.replace(" ","_")
                filepath = os.path.join(new_path, filename)
                files.append(filepath)
                os.makedirs(new_path, exist_ok=True)
                print(filepath, flush=True)
                print("    [download_data] Checking if file exists...", flush=True)

                file_is_valid = False
                try:
                    if os.path.exists(filepath):
                        try:
                            test_nc = netCDF4.Dataset(filepath, 'r')
                            test_nc.close()
                            file_is_valid = True
                            print("    [download_data] File exists and is valid.", flush=True)
                        except:
                            print("    [download_data] File exists but is corrupted, will re-download...", flush=True)
                            try:
                                os.remove(filepath)
                            except:
                                pass
                            file_is_valid = False
                    else:
                        print("    [download_data] File does not exist.", flush=True)
                except Exception as e:
                    print(f"    [download_data] ERROR checking file: {e}", flush=True)
                    file_is_valid = False

                if file_is_valid:
                    # The name encodes neither the data source nor the window, so
                    # check both. Outside the try above so a mismatch raises
                    # instead of the file being deleted as corrupted.
                    from otex.data.cache_validation import validate_cached_file
                    validate_cached_file(filepath, 'CMEMS', north, south, west, east)
                    print('File already exists and is valid. No download necessary.', flush=True)
                    continue
                else:
                    try:
                        copernicusmarine.subset(
                            dataset_id = "cmems_mod_glo_phy_my_0.083deg_P1D-m",
                            dataset_version="202311",
                            variables = ['thetao'],
                            minimum_longitude = west,
                            maximum_longitude = east,
                            minimum_latitude = south,
                            maximum_latitude = north,
                            minimum_depth = depth,
                            maximum_depth = depth,
                            start_datetime = date_start,
                            end_datetime = date_end,
                            force_download = True,
                            output_directory = new_path,
                            output_filename = filename,
                            netcdf3_compatible = True  # Avoid h5netcdf dimension scale issues
                        )
                    except RuntimeError as e:
                        if "H5DSis_scale" in str(e):
                            print("    Warning: h5netcdf error, retrying with compression disabled...")
                            copernicusmarine.subset(
                                dataset_id = "cmems_mod_glo_phy_my_0.083deg_P1D-m",
                                dataset_version="202311",
                                variables = ['thetao'],
                                minimum_longitude = west,
                                maximum_longitude = east,
                                minimum_latitude = south,
                                maximum_latitude = north,
                                minimum_depth = depth,
                                maximum_depth = depth,
                                start_datetime = date_start,
                                end_datetime = date_end,
                                force_download = True,
                                output_directory = new_path,
                                output_filename = filename,
                                netcdf_compression_enabled = False
                            )
                        else:
                            raise


                    end_time = _time()
                    print(f'{filename} saved. Time for download: ' + str(round((end_time-start_time)/60,2)) + ' minutes.')



    print(f"    [download_data] Returning {len(files)} files", flush=True)
    return files


# Regex matches the filename pattern produced by ``download_data``:
#   T_{depth}m_{YYYY}_{region}_{part}.nc   (with optional .0 in depth)
# The region segment may itself contain underscores, so the year is
# captured as the *first* 4-digit token after the depth segment.
_YEAR_FROM_FILENAME_RE = re.compile(r'T_[\d.]+m_(\d{4})_')


def _year_from_filename(path: str) -> int:
    """Extract the calendar year from a NetCDF filename produced by download_data.

    Raises ValueError if the filename does not match the expected pattern.
    """
    name = os.path.basename(path)
    m = _YEAR_FROM_FILENAME_RE.search(name)
    if not m:
        raise ValueError(
            f"Cannot extract year from filename '{name}'. Expected pattern "
            f"'T_<depth>m_<YYYY>_<region>_<part>.nc'."
        )
    return int(m.group(1))


def _group_files_by_year(files):
    """Group a flat file list into ``{year: [paths]}``, years ascending, paths in input order."""
    grouped = defaultdict(list)
    for f in files:
        grouped[_year_from_filename(f)].append(f)
    return {y: grouped[y] for y in sorted(grouped)}


def _extract_year_data(year_files, sites_dict, time_origin):
    """Read all NetCDF parts for one calendar year and return a DataFrame.

    Raises ``Warning`` if a file cannot be opened.

    Returns
    -------
    df : pd.DataFrame
        Index = timestamps for that year, columns = "lon_lat" labels.
    coordinates, dist_shore, id_sites : np.ndarray
        Site metadata aligned with the columns of df: coordinates has shape
        (n, 2), dist_shore and id_sites (1, n).
    depth : int
        Depth in metres read from the files.
    """
    for f in year_files:
        try:
            netCDF4.Dataset(f, 'r').close()
        except Exception:
            raise Warning(
                f'{f} was not downloaded successfully. Please try '
                f'downloading the file later.'
            )

    # Time axis is shared across parts within a single year.
    first = netCDF4.Dataset(year_files[0], 'r')
    time = first.variables['time'][:]
    timestamp = [time_origin + datetime.timedelta(hours=int(step)) for step in time]
    first.close()

    # Collect matches in lists and concatenate once; growing an array per
    # match is quadratic.
    matched_T_columns: list = []
    matched_lon: list = []
    matched_lat: list = []
    matched_dist: list = []
    matched_ids: list = []
    depth = None

    for f in year_files:
        ds = netCDF4.Dataset(f, 'r')
        # Upcast before rounding: CMEMS stores coordinates as float32, and
        # rounding in float32 gives keys like 23.83300018 that miss sites_dict.
        latitude = np.round(ds.variables['latitude'][:].astype(np.float64), 3)
        longitude = np.round(ds.variables['longitude'][:].astype(np.float64), 3)
        depth = int(ds.variables['depth'][:])
        T_water = np.asarray(ds.variables['thetao'][:], dtype=np.float64)
        # Flatten depth (length 1) and the grid so all matched cells come out
        # in one fancy-index slice.
        T_flat = T_water.reshape(T_water.shape[0], -1)   # (time, n_lat*n_lon)
        n_lon = len(longitude)

        flat_indices: list = []
        for idx_lat, lat_val in enumerate(latitude):
            for idx_lon, lon_val in enumerate(longitude):
                key = (float(lon_val), float(lat_val))
                hit = sites_dict.get(key)
                if hit is None:
                    continue
                dist_shore_val, id_site_val = hit
                flat_indices.append(idx_lat * n_lon + idx_lon)
                matched_lon.append(float(lon_val))
                matched_lat.append(float(lat_val))
                matched_dist.append(float(dist_shore_val))
                matched_ids.append(float(id_site_val))

        if flat_indices:
            matched_T_columns.append(T_flat[:, flat_indices])
        ds.close()

    if matched_T_columns:
        T_water_profiles = np.concatenate(matched_T_columns, axis=1)
        coordinates = np.column_stack([matched_lon, matched_lat])
        dist_shore = np.array([matched_dist], dtype=np.float64)
        id_sites = np.array([matched_ids], dtype=np.float64)
    else:
        T_water_profiles = np.zeros((time.shape[0], 0), dtype=np.float64)
        coordinates = np.zeros((0, 2), dtype=np.float64)
        dist_shore = np.zeros((1, 0), dtype=np.float64)
        id_sites = np.zeros((1, 0), dtype=np.float64)

    df = pd.DataFrame(T_water_profiles,
                      columns=[f'{c[0]}_{c[1]}' for c in coordinates])
    if len(timestamp) != df.shape[0]:
        raise ValueError(
            f"Timestamp length ({len(timestamp)}) does not match data rows "
            f"({df.shape[0]}) in year files {year_files}"
        )
    df['time'] = timestamp
    df = df.set_index('time')
    return df, coordinates, dist_shore, id_sites, depth


def data_processing(files,sites_df,inputs,studied_region,new_path,water,nan_columns = None):
    """Clean the temperature series at one inlet depth and cache them as HDF5.

    Keeps the grid cells that match a site of ``sites_df`` (lon/lat rounded
    to 3 decimals), stacks the years, resamples to ``inputs['t_resolution']``,
    removes outliers and drops sites with NaN left after interpolation.
    ``water`` is ``'WW'`` or ``'CW'``. Pass the ``nan_columns`` returned for
    CW to drop the same sites from WW.

    Writes ``T_<depth>m_<year_label>_<region>.h5`` to ``new_path`` (which
    must end with a path separator) under a lock file, and sets
    ``inputs['dist_shore']`` and ``inputs['eff_trans']``.

    Returns
    -------
    tuple
        ``(T_water_profiles, T_water_design, coordinates, id_sites,
        timestamps, inputs, nan_columns)``. ``T_water_design`` has three
        rows, most conservative first: min / median / max for WW,
        max / median / min for CW. ``nan_columns`` holds the column indices
        of the dropped sites.
    """
    sites = np.vstack((sites_df['longitude'],sites_df['latitude'],sites_df['dist_shore'],sites_df['id'])).T

    # Keys are float64 coordinates rounded to 3 decimals.
    sites_dict = {}
    for i in range(sites.shape[0]):
        key = (np.round(sites[i, 0], 3), np.round(sites[i, 1], 3))
        sites_dict[key] = (sites[i, 2], sites[i, 3])  # dist_shore, id

    time_origin = datetime.datetime.strptime(inputs['time_origin'], '%Y-%m-%d %H:%M:%S')

    # One group per calendar year; the yearly frames are stacked along time.
    files_by_year = _group_files_by_year(files)

    per_year_dfs = []
    coordinates = dist_shore = id_sites = None
    depth = None

    for year, year_files in files_by_year.items():
        df_y, coords_y, dist_y, ids_y, depth_y = _extract_year_data(
            year_files, sites_dict, time_origin
        )
        if coordinates is None:
            coordinates, dist_shore, id_sites = coords_y, dist_y, ids_y
            depth = depth_y
        else:
            # Every year must yield the same sites.
            if not np.array_equal(coords_y, coordinates):
                raise ValueError(
                    f"Site coordinates for year {year} do not match the "
                    f"reference year {next(iter(files_by_year))}. The region "
                    f"download window must be identical across all years."
                )
        per_year_dfs.append(df_y)

    T_water_profiles_df = pd.concat(per_year_dfs).sort_index()
    T_water_profiles = np.array(T_water_profiles_df, dtype=np.float64)

    eff_trans = transmission_efficiency(dist_shore, inputs['threshold_AC_DC'])

    # Mask fill values such as -30000; anything <= 0 is treated as faulty.

    T_water_profiles_df = T_water_profiles_df.mask(T_water_profiles_df <= 0)

    # Drop duplicate timestamps from overlapping input files.
    if T_water_profiles_df.index.duplicated().any():
        T_water_profiles_df = T_water_profiles_df[~T_water_profiles_df.index.duplicated(keep='first')]

    # Resample to inputs['t_resolution']; missing steps become NaN and are interpolated.
    T_water_profiles_df = T_water_profiles_df.asfreq(f'{inputs["t_resolution"]}')
    T_water_profiles_df = T_water_profiles_df.interpolate(method='linear')

    # Outliers lie beyond the quartiles by more than 3x the rolling 30-step IQR.
    # 3x instead of the usual 1.5x keeps genuine temperature extremes.
    r = T_water_profiles_df.rolling(window=30)
    mps = (r.quantile(0.75) - r.quantile(0.25))*3 

    T_water_profiles_df[(T_water_profiles_df < T_water_profiles_df.quantile(0.25) - mps) |
                        (T_water_profiles_df > T_water_profiles_df.quantile(0.75) + mps)] = np.nan
    
    T_water_profiles_df = T_water_profiles_df.interpolate(method='linear')
    
    # Drop every site with a NaN left after interpolation (no data at all, or a
    # leading gap), or the sites listed in the nan_columns passed in.

    if nan_columns is None:
        nan_columns = np.unique(np.where(T_water_profiles_df.isna())[1])
    nan_columns = np.asarray(nan_columns, dtype=np.int64).ravel()

    T_water_profiles_df = T_water_profiles_df.drop(columns=T_water_profiles_df.columns[nan_columns])
    T_water_profiles = np.array(T_water_profiles_df,dtype=np.float64)
    
    # Design temperatures for the nine WW x CW design configurations. Row 0 is
    # the most conservative (coldest WW, warmest CW).

    if water == 'CW':
        T_water_design = np.round(np.array([np.max(T_water_profiles_df,axis=0),
                                            np.median(T_water_profiles_df,axis=0),
                                            np.min(T_water_profiles_df,axis=0)]),1)
    elif water == 'WW':
        T_water_design = np.round(np.array([np.min(T_water_profiles_df,axis=0),
                                            np.median(T_water_profiles_df,axis=0),
                                            np.max(T_water_profiles_df,axis=0)]),1) 
    else:
        raise ValueError('Invalid input for seawater. Please select "CW" for cold deep seawater or "WW" for warm surface seawater.')
        
    coordinates = np.delete(coordinates,nan_columns,axis=0)
    dist_shore = np.delete(dist_shore,nan_columns,axis=1)
    inputs['dist_shore'] = dist_shore
    eff_trans = np.delete(eff_trans,nan_columns,axis=1)
    inputs['eff_trans'] = eff_trans
    id_sites = np.delete(id_sites,nan_columns,axis=1)
    
    # Multi-year label such as '2020-2022', else the year of date_start.
    year_label = inputs.get('year_label') or inputs['date_start'][0:4]

    filename = f'T_{round(depth,0)}m_{year_label}_{studied_region}.h5'.replace(" ","_")
    h5_filepath = new_path + filename
    lockfile_path = h5_filepath + '.lock'

    # Lock so parallel runs do not write the same file at once.
    max_retries = 30
    retry_delay = 2  # seconds

    for attempt in range(max_retries):
        try:
            with open(lockfile_path, 'w') as lockfile:
                try:
                    # Non-blocking attempts first; the last attempt blocks.
                    lock_file(lockfile, blocking=False)
                except IOError:
                    if attempt < max_retries - 1:
                        print(f"    [data_processing] File {filename} is locked, waiting {retry_delay}s (attempt {attempt+1}/{max_retries})...", flush=True)
                        _sleep(retry_delay)
                        continue
                    else:
                        print(f"    [data_processing] Acquiring blocking lock for {filename}...", flush=True)
                        lock_file(lockfile, blocking=True)

                # Another process may have written it while we waited.
                if os.path.exists(h5_filepath):
                    print(f'    [data_processing] File {filename} already exists (created by another process), skipping write.', flush=True)
                    unlock_file(lockfile)
                    break

                print(f'    [data_processing] Writing {filename} with exclusive lock...', flush=True)
                T_water_profiles_df.to_hdf(h5_filepath, key='T_water_profiles', mode='w')
                pd.DataFrame(T_water_design).to_hdf(h5_filepath, key='T_water_design')
                pd.DataFrame(dist_shore).to_hdf(h5_filepath, key='dist_shore')
                pd.DataFrame(eff_trans).to_hdf(h5_filepath, key='eff_trans')
                pd.DataFrame(coordinates).to_hdf(h5_filepath, key='coordinates')
                pd.DataFrame(nan_columns).to_hdf(h5_filepath, key='nan_columns')
                pd.DataFrame(id_sites).to_hdf(h5_filepath, key='id_sites')

                print(f'Processing {filename} successful. h5 temperature profiles exported.\n', flush=True)

                unlock_file(lockfile)
                break

        except Exception as e:
            print(f"    [data_processing] ERROR writing {filename}: {e}", flush=True)
            if attempt < max_retries - 1:
                _sleep(retry_delay)
                continue
            else:
                raise

    try:
        os.remove(lockfile_path)
    except OSError:
        pass
            
    return T_water_profiles, T_water_design, coordinates, id_sites, T_water_profiles_df.index, inputs, nan_columns
        
def load_temperatures(file,inputs):
    """Load the HDF5 file written by :func:`data_processing`.

    Sets ``inputs['dist_shore']`` and ``inputs['eff_trans']``. Returns the
    same tuple as :func:`data_processing`.
    """

    T_water_profiles_df = pd.read_hdf(file,key='T_water_profiles')
    timestamp = T_water_profiles_df.index
    T_water_profiles = np.array(T_water_profiles_df,dtype=np.float64)
    T_water_design = np.array(pd.read_hdf(file,key='T_water_design'),dtype=np.float64)

    inputs['dist_shore'] = np.array(pd.read_hdf(file,key='dist_shore'),dtype=np.float64)
    inputs['eff_trans'] = np.array(pd.read_hdf(file,key='eff_trans'),dtype=np.float64)

    coordinates = np.array(pd.read_hdf(file,key='coordinates'),dtype=np.float64)
    nan_columns = np.array(pd.read_hdf(file,key='nan_columns'),dtype=np.int64).ravel()

    id_sites = np.array(pd.read_hdf(file,key='id_sites'),dtype=np.float64)

    # Single-site files can hold coordinates as shape (2,) or (2, 1); make it (1, 2).
    if coordinates.ndim == 1:
        coordinates = coordinates.reshape(1, -1)
    elif coordinates.ndim == 2 and coordinates.shape[1] == 1 and coordinates.shape[0] == 2:
        coordinates = coordinates.T
    if coordinates.ndim == 2 and coordinates.shape[1] < 2:
        raise ValueError(f"Invalid coordinates shape {coordinates.shape} in file {file}. "
                        f"Expected shape (n_sites, 2). Please re-download data for this region.")

    return T_water_profiles, T_water_design, coordinates, id_sites, timestamp, inputs, nan_columns
