# -*- coding: utf-8 -*-
"""Loaders for the region and site catalogues.

Nothing is bundled: regions come from Natural Earth admin-0
(:func:`otex.data.regions.resolve_region`), sites are built on demand by
:func:`otex.data.sites.build_sites`, and electricity demand comes from
:func:`otex.data.demand.fetch_demand_TWh`.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Optional

import pandas as pd


def get_data_path(filename: str) -> Path:
    """Return the path of ``filename`` inside the ``otex.data`` package."""
    return resources.files("otex.data").joinpath(filename)


def load_regions() -> pd.DataFrame:
    """Return a DataFrame describing every known region.

    Columns:

    * ``region``: display name (Natural Earth ``NAME``).
    * ``iso_a3``: ISO 3166-1 alpha-3 code where available.
    * ``north``, ``south``, ``east``, ``west``: bounding box of the
      region's full geometry. For regions crossing the antimeridian
      (e.g. Fiji) it spans about -180..180; :func:`otex.data.regions.resolve_region`
      gives the per-part bboxes that the downloads use.

    Electricity demand is not included; use
    :func:`otex.data.demand.fetch_demand_TWh`.
    """
    from .regions import _load_countries

    gdf = _load_countries()
    rows = []
    for _, r in gdf.iterrows():
        geom = r["geometry"]
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        rows.append({
            "region": str(r.get("NAME", "")),
            "iso_a3": str(r.get("ISO_A3", r.get("ADM0_A3", ""))),
            "north": maxy,
            "south": miny,
            "east": maxx,
            "west": minx,
        })
    return pd.DataFrame(rows)


def load_sites(region: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """Build the OTEC site DataFrame for ``region`` on demand.

    Extra keyword arguments go to :func:`otex.data.sites.build_sites`
    (e.g. ``min_depth``, ``max_depth``, ``grid_resolution``).

    Parameters
    ----------
    region : str
        Country / territory name or ISO code (resolved via Natural
        Earth). See :func:`otex.data.regions.resolve_region`.

    Raises
    ------
    ValueError
        If ``region`` is None.
    """
    if region is None:
        raise ValueError(
            "load_sites() requires a region argument since 0.2.0. "
            "The bundled CMEMS_points_with_properties.csv was removed "
            "in favour of on-demand site building. Pass a region name "
            "or ISO code, or use otex.data.sites.build_sites() directly."
        )
    from .sites import build_sites
    return build_sites(region, **kwargs)
