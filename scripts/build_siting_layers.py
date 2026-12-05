#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Siting attributes for the OTEC sites of one region.

Builds the region's sites (otex.data.sites.build_sites), runs the same
enrichment as a regional run (otex.data.siting.enrich_sites) and writes the
result as a CSV. Use it to inspect the enriched table, or to fill the layer
cache before a batch run.

Usage:
    python scripts/build_siting_layers.py Jamaica
    python scripts/build_siting_layers.py Jamaica --refresh --mpa-buffer 10
    python scripts/build_siting_layers.py PHL --output sites_PHL.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from otex.data.sites import build_sites
from otex.data.siting import enrich_sites


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", help="Country / territory name or ISO code.")
    parser.add_argument("--mpa-buffer", type=float, default=5.0,
                        help="Buffer (km) around protected areas. Default: 5.0")
    parser.add_argument("--ais-buffer", type=float, default=5.0,
                        help="Buffer (km) for AIS density sampling. Default: 5.0")
    parser.add_argument("--cache-dir", default=None,
                        help="Override siting cache directory.")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-download layers even if cached.")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: sites_<region>_siting.csv).")
    parser.add_argument("--layers", nargs="+", default=None,
                        choices=["wdpa", "ais", "pga", "ibtracs"],
                        help="Restrict to a subset of layers.")
    args = parser.parse_args()

    sites = build_sites(args.region)
    print(f"[siting] loaded {len(sites)} sites; running enrichment...")
    enriched = enrich_sites(
        sites,
        mpa_buffer_km=args.mpa_buffer,
        ais_buffer_km=args.ais_buffer,
        cache_dir=args.cache_dir,
        refresh=args.refresh,
        layers=args.layers,
    )

    out_path = Path(args.output or f"sites_{args.region.replace(' ', '_')}_siting.csv")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(out_path, sep=";", index=False)
    print(f"[siting] wrote {out_path}")
    print(enriched.head())
    return 0


if __name__ == "__main__":
    sys.exit(main())
