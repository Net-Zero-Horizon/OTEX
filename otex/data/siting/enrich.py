# -*- coding: utf-8 -*-
"""
Enrich a sites DataFrame with siting attributes derived from global layers.

Adds these columns (False / 0.0, with a printed warning, when a layer is unavailable):

    in_mpa_strict        bool   - inside WDPA IUCN cat I-IV polygon (with buffer)
    ais_density_pct      float  - vessel-density percentile at site, 0..100
    pga_475              float  - peak ground acceleration [g] at site
    cyclone_freq_per_yr  float  - count of IBTrACS tracks within 100 km / years

geopandas / rasterio are imported lazily. Without the `siting` extra the
columns are still added with those neutral values, so downstream code can
rely on them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .download import SitingDownloadError, ensure_layers


_STRICT_IUCN_CATEGORIES = {"Ia", "Ib", "II", "III", "IV"}
_CYCLONE_RADIUS_KM = 100.0
# GEM hazard maps cover land only, so an offshore site takes the max PGA
# within this distance (the nearest coastal source dominates).
_PGA_WINDOW_KM = 50.0


def enrich_sites(
    sites_df: pd.DataFrame,
    *,
    mpa_buffer_km: float = 5.0,
    ais_buffer_km: float = 5.0,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
    layers: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Return a copy of sites_df with siting columns appended.

    Args:
        sites_df: must contain 'longitude' and 'latitude' columns (EPSG:4326).
        mpa_buffer_km: buffer applied to MPA polygons before point-in-polygon test.
        ais_buffer_km: buffer applied around the site when sampling AIS density.
        cache_dir: override default cache location.
        refresh: force re-download of layers.
        layers: subset of {"wdpa", "ais", "pga", "ibtracs"} (default: all four).

    Notes:
        - Sites outside a raster's footprint get 0.0.
        - A layer that fails to download or process prints a warning and
          leaves its column at the neutral default (False / 0.0).
    """
    out = sites_df.copy()
    out["in_mpa_strict"] = False
    out["ais_density_pct"] = 0.0
    out["pga_475"] = 0.0
    out["cyclone_freq_per_yr"] = 0.0

    if layers is None:
        layers = ["wdpa", "ais", "pga", "ibtracs"]

    try:
        paths = ensure_layers(layers, cache_dir=cache_dir, refresh=refresh)
    except SitingDownloadError as exc:
        print(f"[siting] WARNING: {exc}. Returning neutral siting columns.")
        return out

    if "wdpa" in paths:
        try:
            out["in_mpa_strict"] = _flag_in_mpa(
                out, paths["wdpa"], buffer_km=mpa_buffer_km
            )
        except Exception as exc:
            print(f"[siting] WARNING: WDPA enrichment failed: {exc}")

    if "ais" in paths:
        try:
            out["ais_density_pct"] = _sample_ais_percentile(
                out, paths["ais"], buffer_km=ais_buffer_km
            )
        except Exception as exc:
            print(f"[siting] WARNING: AIS enrichment failed: {exc}")

    if "pga" in paths:
        try:
            vals = _sample_raster_window(out, paths["pga"], buffer_km=_PGA_WINDOW_KM)
            out["pga_475"] = np.nan_to_num(vals, nan=0.0)
        except Exception as exc:
            print(f"[siting] WARNING: PGA enrichment failed: {exc}")

    if "ibtracs" in paths:
        try:
            out["cyclone_freq_per_yr"] = _cyclone_frequency(
                out, paths["ibtracs"], radius_km=_CYCLONE_RADIUS_KM
            )
        except Exception as exc:
            print(f"[siting] WARNING: IBTrACS enrichment failed: {exc}")

    return out


def _require(module_name: str):
    try:
        return __import__(module_name)
    except ImportError as exc:
        raise ImportError(
            f"'{module_name}' is required for siting enrichment. "
            "Install with: pip install otex[siting]"
        ) from exc


def _flag_in_mpa(sites: pd.DataFrame, wdpa_path: Path, buffer_km: float) -> np.ndarray:
    """Boolean mask: site lies inside a strictly-protected (IUCN I-IV) MPA.

    `wdpa_path` is a single vector file (.gpkg, .shp, .parquet) or a
    directory with the WDPA shapefile distribution, which the 2 GB
    shapefile limit splits into parts (shp_0, shp_1, shp_2). Every polygon
    shapefile is read, clipped to the sites' bbox plus buffer, so the
    ~5 GB dataset is never loaded whole.
    """
    gpd = _require("geopandas")
    _require("shapely")

    wdpa_path = Path(wdpa_path)
    if wdpa_path.is_dir():
        # WDPA also publishes areas as points; keep those out of the join.
        files = sorted(
            p for p in wdpa_path.rglob("*.shp")
            if "point" not in p.name.lower()
        )
        if not files:
            # Fall back to any shapefile.
            files = sorted(wdpa_path.rglob("*.shp"))
        if not files:
            raise FileNotFoundError(f"No .shp file found under {wdpa_path}")
    else:
        files = [wdpa_path]

    # Read WDPA only within the sites' bbox plus buffer.
    deg_buf = (buffer_km / 111.0) + 0.5  # extra slack for high-latitude widening
    minx = sites["longitude"].min() - deg_buf
    maxx = sites["longitude"].max() + deg_buf
    miny = sites["latitude"].min() - deg_buf
    maxy = sites["latitude"].max() + deg_buf
    bbox = (minx, miny, maxx, maxy)

    parts = []
    for f in files:
        try:
            gdf = gpd.read_file(f, bbox=bbox)
        except Exception as exc:
            print(f"[siting] WARNING: skipping {f.name}: {exc}")
            continue
        if gdf.empty:
            continue
        if "IUCN_CAT" in gdf.columns:
            gdf = gdf[gdf["IUCN_CAT"].isin(_STRICT_IUCN_CATEGORIES)]
        # Some WDPA .prj files in the archive are empty; assume EPSG:4326.
        if gdf.crs is None:
            gdf = gdf.set_crs(4326, allow_override=True)
        if not gdf.empty:
            parts.append(gdf[["geometry"]])

    if not parts:
        return np.zeros(len(sites), dtype=bool)

    strict = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)

    # Buffer in metric CRS (Web Mercator is fine for 5 km within mid-latitudes)
    strict = strict.to_crs(3857)
    strict["geometry"] = strict.geometry.buffer(buffer_km * 1000.0)
    strict = strict.to_crs(4326)

    pts = gpd.GeoDataFrame(
        sites[["longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(sites["longitude"], sites["latitude"]),
        crs=4326,
    )
    joined = gpd.sjoin(pts, strict[["geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined["index_right"].notna().values


def _sample_ais_percentile(
    sites: pd.DataFrame, ais_path: Path, buffer_km: float
) -> np.ndarray:
    """Return AIS vessel-density percentile [0, 100] at each site.

    Takes the max density within ``buffer_km`` of each site, so a site one
    cell off a busy lane still registers. The percentile is the rank among
    the raster's positive cells; sites without data get 0.
    """
    rio = _require("rasterio")
    raw = _sample_raster_window(sites, ais_path, buffer_km)
    with rio.open(ais_path) as src:
        sample = src.read(1, masked=True).compressed()
    if sample.size == 0:
        return np.zeros(len(sites))
    positive = sample[sample > 0]
    if positive.size == 0:
        return np.zeros(len(sites))
    sorted_pos = np.sort(positive)
    pct = np.searchsorted(sorted_pos, raw, side="right") / sorted_pos.size * 100.0
    pct = np.where(np.isnan(raw), 0.0, pct)
    return np.clip(pct, 0.0, 100.0)


def _sample_raster_window(
    sites: pd.DataFrame, raster_path: Path, buffer_km: float
) -> np.ndarray:
    """Max raster value within ``buffer_km`` of each site.

    NaN where the window cannot be read, 0.0 where it holds no finite data.
    """
    rio = _require("rasterio")
    from rasterio.windows import from_bounds

    out = np.full(len(sites), np.nan, dtype=float)
    deg_per_km_lat = 1.0 / 111.0
    with rio.open(raster_path) as src:
        for i, (lon, lat) in enumerate(
            zip(sites["longitude"].values, sites["latitude"].values)
        ):
            deg_per_km_lon = 1.0 / (111.0 * max(np.cos(np.radians(lat)), 0.1))
            dlon = buffer_km * deg_per_km_lon
            dlat = buffer_km * deg_per_km_lat
            try:
                win = from_bounds(
                    lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform
                )
                arr = src.read(1, window=win, masked=True)
                # GEM PGA marks missing values with NaN as well as nodata. Cast
                # to float first (int arrays cannot hold NaN), then use nanmax.
                data = arr.astype(float).filled(np.nan)
                # Treat extreme sentinels (DBL_MAX-style nodata) as NaN
                data = np.where(np.abs(data) > 1e30, np.nan, data)
                if data.size and np.any(np.isfinite(data)):
                    out[i] = float(np.nanmax(data))
                else:
                    out[i] = 0.0
            except Exception:
                out[i] = np.nan
    return out


def _cyclone_frequency(
    sites: pd.DataFrame, ibtracs_path: Path, radius_km: float
) -> np.ndarray:
    """Storms per year with a track point within `radius_km` of each site (IBTrACS v4).

    Years are the span of the ``season`` values in the file.
    """
    xr = _require("xarray")
    ds = xr.open_dataset(ibtracs_path)
    # IBTrACS variables of interest: lat, lon, season; shape (storm, time)
    if "lat" not in ds or "lon" not in ds or "season" not in ds:
        raise ValueError("IBTrACS file missing expected variables (lat/lon/season)")

    storm_lat = ds["lat"].values  # (n_storms, n_obs)
    storm_lon = ds["lon"].values
    seasons = ds["season"].values
    seasons = seasons[~pd.isna(seasons)]
    n_years = max(1, int(np.ptp(seasons)) + 1)

    # Flatten all track points, dropping NaN, with each point's storm index.
    pts = np.column_stack([storm_lat.ravel(), storm_lon.ravel()])
    pts = pts[~np.isnan(pts).any(axis=1)]
    storm_idx = np.repeat(np.arange(storm_lat.shape[0]), storm_lat.shape[1])[
        ~np.isnan(np.column_stack([storm_lat.ravel(), storm_lon.ravel()])).any(axis=1)
    ]

    out = np.zeros(len(sites), dtype=float)
    site_lat = sites["latitude"].values
    site_lon = sites["longitude"].values

    for i in range(len(sites)):
        d = _haversine_km(site_lat[i], site_lon[i], pts[:, 0], pts[:, 1])
        within = d <= radius_km
        if not np.any(within):
            continue
        unique_storms = np.unique(storm_idx[within])
        out[i] = unique_storms.size / n_years
    return out


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    rad = np.radians
    dlat = rad(lat2 - lat1)
    dlon = rad(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(rad(lat1)) * np.cos(rad(lat2)) * np.sin(dlon / 2) ** 2
    # Rounding can push 'a' slightly above 1.
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
