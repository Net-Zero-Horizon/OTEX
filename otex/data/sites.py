# -*- coding: utf-8 -*-
"""On-demand site builder for OTEC regional analyses.

Builds a DataFrame with columns id, longitude, latitude, region,
water_depth and dist_shore:

* coordinates → valid cells of the CMEMS / HYCOM grid mask (default), or
  a uniform grid at ``grid_resolution`` (default 1/12°);
* water_depth → ETOPO 2022 1-arcmin bathymetry (`bathymetry.py`);
* dist_shore  → great-circle distance to Natural Earth coastline
  (`coastline.py`);
* region      → label propagated from the caller.

Results are cached as ``$OTEX_CACHE_DIR/sites/<key>.parquet`` (default
``~/.otex/cache/sites``). The key covers the bbox, depth filters, grid
resolution, buffer, ``lat_max``, ``cmems_verify``, ``cmems_verify_depth``
and ``data_source``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .bathymetry import fetch_bathymetry
from .coastline import distance_to_shore
from .hycom import get_hycom_experiment
from .regions import BBox, Region, resolve_region

# Default native CMEMS / HYCOM grid resolution in degrees.
_DEFAULT_GRID_RES_DEG = 1.0 / 12.0   # 0.0833°

# Padding around a region's admin-0 bbox to reach offshore water. 2° (~220 km)
# covers typical OTEC distances to shore of up to ~200 km.
_DEFAULT_OFFSHORE_BUFFER_DEG = 2.0


def _cache_dir() -> Path:
    base = os.environ.get("OTEX_CACHE_DIR")
    if base:
        d = Path(base) / "sites"
    else:
        d = Path.home() / ".otex" / "cache" / "sites"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(
    bboxes: List[BBox],
    region_label: str,
    min_depth: float,
    max_depth: float,
    grid_resolution: float,
    offshore_buffer: float,
    lat_max: Optional[float] = None,
    cmems_verify: bool = False,
    cmems_verify_depth: Optional[float] = None,
    data_source: str = 'CMEMS',
    hycom_year: int = 2023,
) -> str:
    # The mask source (and HYCOM experiment) matters only with verification;
    # left out otherwise so CMEMS and HYCOM runs share the unverified cache.
    source = data_source.upper() if cmems_verify else None
    if source == 'HYCOM':
        source = (source, get_hycom_experiment(int(hycom_year))['url'])
    payload = repr((
        [b.as_tuple() for b in bboxes],
        region_label, min_depth, max_depth,
        grid_resolution, offshore_buffer, lat_max,
        cmems_verify, cmems_verify_depth, source,
    )).encode()
    return hashlib.sha1(payload).hexdigest()[:14]


def _expand_bbox(bbox: BBox, buffer_deg: float) -> BBox:
    """Pad a bbox by `buffer_deg` on each side, clipping to global range."""
    return BBox(
        north=min(90.0, bbox.north + buffer_deg),
        south=max(-90.0, bbox.south - buffer_deg),
        east=min(180.0, bbox.east + buffer_deg),
        west=max(-180.0, bbox.west - buffer_deg),
    )


def _make_grid(bbox: BBox, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a uniform lon/lat grid covering bbox at `step` resolution."""
    # Snap edges to the grid origin so multi-region runs share cells.
    lon_min = np.floor(bbox.west / step) * step
    lon_max = np.ceil(bbox.east / step) * step
    lat_min = np.floor(bbox.south / step) * step
    lat_max = np.ceil(bbox.north / step) * step
    lons = np.arange(lon_min, lon_max + step / 2, step)
    lats = np.arange(lat_min, lat_max + step / 2, step)
    LON, LAT = np.meshgrid(lons, lats)
    return LON.ravel(), LAT.ravel()


def _build_part(
    bbox: BBox,
    region_label: str,
    *,
    min_depth: float,
    max_depth: float,
    grid_resolution: float,
    offshore_buffer: float,
    cmems_verify: bool = False,
    cmems_verify_depth: float = 1062.44,
    data_source: str = 'CMEMS',
    hycom_year: int = 2023,
    refresh: bool = False,
) -> pd.DataFrame:
    """Build sites for one bbox part of a region.

    With ``cmems_verify`` the candidates are the valid cells of the
    dataset's own grid mask at ``cmems_verify_depth`` (CMEMS or HYCOM per
    ``data_source``), so they line up with the downstream lookup. Without
    it they come from the uniform ``_make_grid`` grid, and
    ``data_processing`` drops cells that miss the dataset's native grid.
    """
    expanded = _expand_bbox(bbox, offshore_buffer)

    if cmems_verify:
        src = data_source.upper()
        if src == 'HYCOM':
            from .hycom_mask import hycom_valid_mask
            lons_grid, lats_grid, mask_arr = hycom_valid_mask(
                west=expanded.west, east=expanded.east,
                south=expanded.south, north=expanded.north,
                depth_m=cmems_verify_depth,
                year=hycom_year, refresh=refresh,
            )
        else:
            from .cmems_mask import cmems_valid_mask
            lons_grid, lats_grid, mask_arr = cmems_valid_mask(
                west=expanded.west, east=expanded.east,
                south=expanded.south, north=expanded.north,
                depth_m=cmems_verify_depth, refresh=refresh,
            )
        # Round to 3 decimals in float64, as the lookup in
        # cmems._extract_year_data does.
        lat_idx, lon_idx = np.where(mask_arr)
        lon = np.round(lons_grid[lon_idx].astype(np.float64), 3)
        lat = np.round(lats_grid[lat_idx].astype(np.float64), 3)
    else:
        lon, lat = _make_grid(expanded, grid_resolution)

    # Keep ocean cells with depth in [min_depth, max_depth].
    bat = fetch_bathymetry(
        north=expanded.north, south=expanded.south,
        east=expanded.east, west=expanded.west,
    )
    elev = bat.water_depth_at(lon, lat)            # negative = below sea level
    # water_depth is stored as elevation: -1500 means 1500 m below sea level.
    # The filters in regional.py rely on this sign.
    depth_abs = -elev                               # positive depth in metres
    mask = (depth_abs >= min_depth) & (depth_abs <= max_depth)
    if not np.any(mask):
        # No ocean cells in the depth range. build_sites adds 'id' after
        # concatenating the parts.
        return pd.DataFrame(columns=[
            'longitude', 'latitude', 'region',
            'water_depth', 'dist_shore',
        ])

    lon_keep = lon[mask]
    lat_keep = lat[mask]
    elev_keep = elev[mask]                          # already negative for ocean

    dist = distance_to_shore(lon_keep, lat_keep)

    # Sort by (lon, lat) so site IDs are deterministic across runs.
    order = np.lexsort((lat_keep, lon_keep))
    return pd.DataFrame({
        'longitude': lon_keep[order],
        'latitude': lat_keep[order],
        'region': region_label,
        'water_depth': elev_keep[order],            # elevation, m (negative)
        'dist_shore': dist[order],
    })


def build_sites(
    region: Optional[Union[str, Region]] = None,
    *,
    bbox: Optional[Union[BBox, Tuple[float, float, float, float]]] = None,
    polygon: Optional[object] = None,
    min_depth: float = 600.0,
    max_depth: float = 3000.0,
    grid_resolution: float = _DEFAULT_GRID_RES_DEG,
    offshore_buffer_deg: float = _DEFAULT_OFFSHORE_BUFFER_DEG,
    lat_max: Optional[float] = None,
    cmems_verify: bool = True,
    cmems_verify_depth: float = 1062.44,
    data_source: str = 'CMEMS',
    hycom_year: int = 2023,
    refresh: bool = False,
) -> pd.DataFrame:
    """Build a feasible OTEC sites DataFrame on demand.

    Exactly one of ``region``, ``bbox``, or ``polygon`` must be given.

    Parameters
    ----------
    region : str or Region
        Country / territory name or ISO code. Resolved via Natural
        Earth admin-0 boundaries (see :func:`resolve_region`).
    bbox : BBox or (north, south, east, west) tuple
        Direct bounding box, in degrees.
    polygon : shapely Polygon or MultiPolygon
        Custom area. Sites are generated within the polygon's bounds
        and then kept only if the polygon contains them.
    min_depth : float
        Minimum water depth (m, positive). Default 600 m, as
        ``DepthLimits.min_depth``.
    max_depth : float
        Maximum water depth (m, positive).
    grid_resolution : float
        Grid step in degrees when ``cmems_verify`` is False. Default 1/12°,
        the CMEMS (``cmems_mod_glo_phy_my_0.083deg_P1D-m``) and HYCOM
        (``GLBy0.08``) resolution.
    offshore_buffer_deg : float
        Padding around the region's admin-0 bbox to reach offshore water.
        Default 2° (~220 km).
    lat_max : float, optional
        Keep only sites with ``abs(latitude) <= lat_max``.
    cmems_verify : bool
        If True, the candidates are the cells where the dataset chosen by
        ``data_source`` has data at ``cmems_verify_depth``, so cells the
        year-long download would return as NaN never enter the catalogue.
        The first call per bbox downloads a snapshot (CMEMS needs
        ``copernicusmarine`` and credentials); the mask is then cached
        under ``$OTEX_CACHE_DIR/cmems_mask/`` or ``hycom_mask/``. Download
        errors propagate. If False, a uniform grid at ``grid_resolution``
        is used.
    cmems_verify_depth : float
        Depth (m) at which the mask is sampled. The default 1062.44 m is
        close to the default CW inlet length
        (``SeawaterPipes.cw_inlet_length``, 1062.4 m);
        ``regional.run_regional_analysis`` passes
        ``inputs['length_CW_inlet']``. A search over CW depths should pass
        the deepest depth it visits, or set ``cmems_verify=False``.
    data_source : {'CMEMS', 'HYCOM'}
        Dataset whose grid mask is used: CMEMS (1/12°, ETOPO2 bathymetry)
        or HYCOM (~0.04° lat × 0.08° lon, its own bathymetry).
    hycom_year : int
        Selects the HYCOM experiment for the mask snapshot
        (``GLBv0.08/expt_53.X`` for 1994-2015, ``GLBy0.08/expt_93.0`` for
        2019-2024). Ignored for CMEMS.
    refresh : bool
        If True, ignore on-disk caches and re-compute.

    Returns
    -------
    pandas.DataFrame
        Columns: ``id``, ``longitude``, ``latitude``, ``region``,
        ``water_depth`` (elevation in m, negative below sea level),
        ``dist_shore`` (km).
    """
    if sum(x is not None for x in (region, bbox, polygon)) != 1:
        raise ValueError(
            "build_sites: pass exactly one of region=, bbox=, polygon="
        )

    if region is not None:
        if isinstance(region, str):
            region = resolve_region(region)
        bboxes = list(region.bboxes)
        region_label = region.name
        polygon_geom = region.geometry
    elif bbox is not None:
        if isinstance(bbox, tuple):
            n, s, e, w = bbox
            bbox = BBox(north=n, south=s, east=e, west=w)
        bboxes = [bbox]
        region_label = "custom_bbox"
        polygon_geom = None
    else:
        polygon_geom = polygon
        minx, miny, maxx, maxy = polygon.bounds
        bboxes = [BBox(north=maxy, south=miny, east=maxx, west=minx)]
        region_label = "custom_polygon"

    cache_path = _cache_dir() / (_cache_key(
        bboxes, region_label, min_depth, max_depth,
        grid_resolution, offshore_buffer_deg, lat_max,
        cmems_verify, cmems_verify_depth if cmems_verify else None,
        data_source=data_source, hycom_year=hycom_year,
    ) + '.parquet')
    if cache_path.exists() and not refresh:
        return pd.read_parquet(cache_path)

    frames = []
    for part in bboxes:
        df = _build_part(
            part, region_label,
            min_depth=min_depth, max_depth=max_depth,
            grid_resolution=grid_resolution,
            offshore_buffer=offshore_buffer_deg,
            cmems_verify=cmems_verify,
            cmems_verify_depth=cmems_verify_depth,
            data_source=data_source,
            hycom_year=hycom_year,
            refresh=refresh,
        )
        frames.append(df)
    sites = pd.concat(frames, ignore_index=True)

    # Only for polygon=; for region= the containment test would drop the
    # offshore buffer.
    if polygon is not None and not sites.empty:
        from shapely.geometry import Point
        keep = sites.apply(
            lambda r: polygon_geom.contains(Point(r['longitude'], r['latitude'])),
            axis=1,
        )
        sites = sites[keep].reset_index(drop=True)

    if lat_max is not None and not sites.empty:
        sites = sites[sites['latitude'].abs() <= float(lat_max)].reset_index(drop=True)

    if cmems_verify and not sites.empty:
        print(
            f"  [build_sites] {data_source.upper()} native grid: "
            f"{len(sites)} sites at {cmems_verify_depth:.0f} m."
        )

    # Deterministic integer IDs, sorted by longitude then latitude across all parts.
    sites = sites.sort_values(['longitude', 'latitude']).reset_index(drop=True)
    sites.insert(0, 'id', np.arange(1, len(sites) + 1, dtype=np.int64))

    sites.to_parquet(cache_path, index=False)
    return sites
