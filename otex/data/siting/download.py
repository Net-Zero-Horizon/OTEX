# -*- coding: utf-8 -*-
"""
Download and cache global siting layers (WDPA, World Bank AIS shipping density,
GEM PGA, IBTrACS).

Layers are downloaded once to ~/.otex/siting_cache/ (or the cache_dir passed
in) and reused. Pass refresh=True to force re-download.

Each default URL can be overridden with an environment variable:

    OTEX_WDPA_URL          - zip of the WDPA polygon shapefiles
    OTEX_AIS_URL           - zip holding a vessel-density GeoTIFF
    OTEX_PGA_URL           - zip holding a GEM PGA 475-yr GeoTIFF
    OTEX_IBTRACS_URL       - NOAA IBTrACS NetCDF
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional


DEFAULT_CACHE_DIR = Path.home() / ".otex" / "siting_cache"


class SitingDownloadError(RuntimeError):
    """Raised when a siting layer cannot be downloaded or located."""


# Default sources; each URL can be overridden with its url_env variable.
LAYER_SOURCES: Dict[str, Dict[str, str]] = {
    "wdpa": {
        # WDPA April 2026 snapshot mirrored on Zenodo with direct download
        # (no click-through, CC-BY 4.0). DOI: 10.5281/zenodo.19873142.
        # ~4.2 GB archive of the full shapefile distribution, extracted into
        # <cache_dir>/wdpa/; enrich.py reads every polygon *.shp inside.
        "url_env": "OTEX_WDPA_URL",
        "default_url": (
            "https://zenodo.org/api/records/19873142/files/"
            "WDPA_04_2026.zip/content"
        ),
        "filename": "wdpa",
        "archive": "zip_all",
    },
    "ais": {
        # World Bank / IMF Global Shipping Traffic Density (dataset 0037580):
        # all vessel types, AIS 2015-2021 cumulative, ~500 m global, no auth,
        # CC-BY 4.0, 510 MB zipped GeoTIFF. Unit: AIS pings per cell (proxy
        # for vessel-hours). Per-category variants (commercial, fishing,
        # passenger) live at sibling URLs.
        "url_env": "OTEX_AIS_URL",
        "default_url": (
            "https://datacatalogfiles.worldbank.org/"
            "ddh-published/0037580/5/DR0045406/shipdensity_global.zip"
        ),
        "filename": "global_vessel_density.tif",
        "archive": "zip",
    },
    "pga": {
        # GEM Global Seismic Hazard Map v2023.1 - PGA at 10% probability of
        # exceedance in 50 years (475-yr return period), reference rock site.
        # Zenodo deposit, pinned version DOI 10.5281/zenodo.8409647.
        # License: CC-BY-NC-SA 4.0 (non-commercial, share-alike).
        # ~33 MB ZIP holding the GeoTIFF, extracted on download.
        "url_env": "OTEX_PGA_URL",
        "default_url": (
            "https://zenodo.org/api/records/8409647/files/"
            "GEM-GSHM_PGA-475y-rock_v2023.zip/content"
        ),
        "filename": "gem_pga_475.tif",
        "archive": "zip",  # signals _download_file to extract
    },
    "ibtracs": {
        # NOAA NCEI IBTrACS v04r01, all basins, NetCDF.
        "url_env": "OTEX_IBTRACS_URL",
        "default_url": (
            "https://www.ncei.noaa.gov/data/"
            "international-best-track-archive-for-climate-stewardship-ibtracs/"
            "v04r01/access/netcdf/IBTrACS.ALL.v04r01.nc"
        ),
        "filename": "ibtracs_all.nc",
    },
}


def get_cache_dir(cache_dir: Optional[str | os.PathLike] = None) -> Path:
    """Return the resolved cache directory, creating it if needed."""
    path = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_url(layer: str) -> str:
    src = LAYER_SOURCES[layer]
    return os.environ.get(src["url_env"], src["default_url"])


def _download_file(url: str, dest: Path, archive: Optional[str] = None) -> None:
    """Stream a URL to `dest`, unpacking it if `archive` is set.

    With archive='zip' the archive member whose suffix matches `dest` (e.g.
    the first .tif for dest=foo.tif) is written to `dest`. With
    archive='zip_all' the whole archive is extracted into the directory
    `dest`. Any failure raises SitingDownloadError.
    """
    try:
        import requests
    except ImportError as exc:
        raise SitingDownloadError(
            "The 'requests' package is required to download siting layers. "
            "Install OTEX with the siting extra: pip install otex[siting]"
        ) from exc

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        if archive == "zip":
            _extract_zip_member(tmp, dest)
            tmp.unlink(missing_ok=True)
        elif archive == "zip_all":
            _extract_zip_all(tmp, dest)
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(dest)
    except Exception as exc:  # network, HTTP, IO
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise SitingDownloadError(
            f"Failed to download {url} -> {dest}: {exc}"
        ) from exc


def _extract_zip_all(zip_path: Path, dest_dir: Path) -> None:
    """Extract all members into dest_dir (created if missing)."""
    import zipfile

    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def _extract_zip_member(zip_path: Path, dest: Path) -> None:
    """Extract the first archive member matching dest's suffix into dest."""
    import zipfile

    target_suffix = dest.suffix.lower()
    with zipfile.ZipFile(zip_path) as zf:
        candidates = [n for n in zf.namelist() if n.lower().endswith(target_suffix)]
        if not candidates:
            raise SitingDownloadError(
                f"No '{target_suffix}' member found in archive {zip_path}"
            )
        # Prefer top-level entries, then shorter names.
        candidates.sort(key=lambda n: (n.count("/"), len(n)))
        with zf.open(candidates[0]) as src, open(dest, "wb") as out:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)


def ensure_layers(
    layers: Optional[list[str]] = None,
    cache_dir: Optional[str | os.PathLike] = None,
    refresh: bool = False,
) -> Dict[str, Path]:
    """
    Make sure each requested layer exists on disk; download if missing.

    Args:
        layers: subset of {"wdpa", "ais", "pga", "ibtracs"}; default = all.
        cache_dir: where to store files (default ~/.otex/siting_cache).
        refresh: force re-download even if cached.

    Returns:
        Mapping {layer_name: local_path}.

    Raises:
        SitingDownloadError for an unknown layer, or when a missing layer has
        no URL or fails to download.
    """
    if layers is None:
        layers = list(LAYER_SOURCES.keys())

    cache = get_cache_dir(cache_dir)
    out: Dict[str, Path] = {}
    for layer in layers:
        if layer not in LAYER_SOURCES:
            raise SitingDownloadError(f"Unknown siting layer: {layer}")
        spec = LAYER_SOURCES[layer]
        dest = cache / spec["filename"]
        # An empty directory left by a failed extract does not count as cached.
        already_cached = dest.exists() and (
            dest.is_file() or any(dest.iterdir())
        )
        if already_cached and not refresh:
            out[layer] = dest
            continue
        url = _resolve_url(layer)
        if not url:
            raise SitingDownloadError(
                f"No URL configured for layer '{layer}'. Set the {spec['url_env']} "
                f"environment variable or place the file at {dest} manually."
            )
        print(f"[siting] downloading {layer} from {url} -> {dest}")
        _download_file(url, dest, archive=spec.get("archive"))
        out[layer] = dest
    return out
