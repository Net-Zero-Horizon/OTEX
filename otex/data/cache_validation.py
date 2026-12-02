# -*- coding: utf-8 -*-
"""Check that a NetCDF already on disk is the one the current run would download.

CMEMS and HYCOM downloads share one file name
(``T_<depth>m_<year>_<region>_<part>.nc``) and one directory per region, and
an existing file used to be reused on the name alone. Two things then went
wrong without any message:

* a HYCOM run picked up CMEMS files (or the reverse) and analysed the other
  source's grid — a Jamaica HYCOM run over CMEMS files kept 3 sites out of
  1739 and reported success;
* files downloaded by an OTEX version that used a different download window
  were read as if they covered the current one, dropping every site outside
  the old window.
"""

from typing import Optional

import numpy as np

# Latitude range covered by both ocean models (GLORYS12 and HYCOM GLBy0.08).
_MODEL_LAT_MIN, _MODEL_LAT_MAX = -80.0, 90.0

# How many grid steps the file may fall short of the requested window. A
# subset keeps the grid points inside the window, so it normally stops less
# than one step short of each edge.
_EDGE_TOLERANCE_STEPS = 2.0


class CachedFileMismatch(ValueError):
    """An existing download does not match the data source or window requested."""


def detect_source(dataset) -> Optional[str]:
    """Return ``'CMEMS'``, ``'HYCOM'`` or ``None`` (unknown) for an open NetCDF."""
    attrs = {name: str(dataset.getncattr(name)) for name in dataset.ncattrs()}

    tagged = attrs.get('otex_data_source')
    if tagged:
        return tagged.upper()
    if ('copernicusmarine_version' in attrs
            or 'CMEMS' in attrs.get('comment', '').upper()
            or 'MERCATOR' in attrs.get('institution', '').upper()):
        return 'CMEMS'
    if not attrs:
        # otex.data.hycom wrote no global attributes before it started
        # tagging its files; every CMEMS product carries a full set.
        return 'HYCOM'
    return None


def _covers(values, low, high) -> bool:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return False
    # Median spacing: a part that touches the antimeridian holds one jump of
    # ~360 degrees between +180 and -179.9, which must not set the tolerance.
    step = float(np.median(np.abs(np.diff(values)))) if values.size > 1 else 0.1
    tolerance = _EDGE_TOLERANCE_STEPS * step + 1e-6
    return values.min() <= low + tolerance and values.max() >= high - tolerance


def validate_cached_file(filepath, source, north, south, west, east) -> None:
    """Raise :class:`CachedFileMismatch` if ``filepath`` cannot stand in for a download.

    Parameters
    ----------
    filepath : str
        Existing, readable NetCDF file.
    source : str
        Data source of the current run, ``'CMEMS'`` or ``'HYCOM'``.
    north, south, west, east : float
        Download window of the current run, in degrees (-180..180).
    """
    import netCDF4

    with netCDF4.Dataset(filepath, 'r') as dataset:
        found = detect_source(dataset)
        lat = dataset.variables['latitude'][:] if 'latitude' in dataset.variables else None
        lon = dataset.variables['longitude'][:] if 'longitude' in dataset.variables else None

    problems = []
    if found is not None and found != source.upper():
        problems.append(f"it holds {found} data but this run uses {source.upper()}")

    if lat is not None and lon is not None:
        want_south = max(float(south), _MODEL_LAT_MIN)
        want_north = min(float(north), _MODEL_LAT_MAX)
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        if float(east) < 180.0:
            # A part starting at the antimeridian may store its first
            # meridian as +180; it is the western edge (-180) of this window.
            lon = np.where(lon >= 180.0, lon - 360.0, lon)
        if not (_covers(lat, want_south, want_north) and _covers(lon, float(west), float(east))):
            problems.append(
                f"it covers latitude {lat.min():.3f}..{lat.max():.3f}, "
                f"longitude {lon.min():.3f}..{lon.max():.3f} but this run needs "
                f"latitude {want_south:.3f}..{want_north:.3f}, "
                f"longitude {float(west):.3f}..{float(east):.3f}"
            )

    if problems:
        raise CachedFileMismatch(
            f"Existing file {filepath} cannot be reused: " + "; ".join(problems) + ". "
            "Downloads are reused by file name, which does not encode the data "
            "source or the download window. Delete or move the file to download "
            "it again, or pass a different output_dir for this run."
        )
