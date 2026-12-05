# -*- coding: utf-8 -*-
"""
Tests for the siting layer: configuration, hazard cost multipliers, fallbacks
when layers are missing, and raster sampling.

No network access and no real WDPA, vessel density, GEM or IBTrACS files.
"""

import zipfile

import numpy as np
import pandas as pd
import pytest

from otex.config import OTEXConfig, SitingConfig, parameters_and_constants
from otex.data.siting import enrich_sites
from otex.data.siting.download import (
    SitingDownloadError,
    ensure_layers,
)
from otex.data.siting import download as dl_mod


class TestSitingConfig:
    def test_defaults_disabled(self):
        s = SitingConfig()
        assert s.enable_mpa_filter is False
        assert s.enable_ais_filter is False
        assert s.enable_hazard_costs is False

    def test_defaults_buffers_5km(self):
        s = SitingConfig()
        assert s.mpa_buffer_km == 5.0
        assert s.ais_buffer_km == 5.0

    def test_legacy_dict_exposes_keys(self):
        cfg = OTEXConfig()
        cfg.siting.enable_mpa_filter = True
        cfg.siting.w_seismic = 0.3
        legacy = cfg.to_legacy_dict()
        assert legacy['siting_enable_mpa_filter'] is True
        assert legacy['siting_w_seismic'] == 0.3
        assert 'siting_mpa_buffer_km' in legacy

    def test_legacy_function_still_works(self):
        # parameters_and_constants carries the siting keys with neutral defaults.
        inputs = parameters_and_constants()
        assert inputs['siting_enable_mpa_filter'] is False
        assert inputs['siting_enable_ais_filter'] is False
        assert inputs['siting_w_ais'] == 0.20


class TestHazardMultipliers:
    """capex_opex_lcoe scales CAPEX and OPEX by the siting risk multipliers."""

    @pytest.fixture(scope='class')
    def plant(self):
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-50000, cost_level='low_cost')
        inputs['dist_shore'] = np.array([20.0])
        plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')
        return plant, inputs

    @pytest.fixture
    def multipliers(self, plant):
        from otex.economics.costs import capex_opex_lcoe
        plant_nom, inputs = plant
        weights = dict(siting_w_ais=0.2, siting_w_seismic=0.15, siting_w_cyclone=0.25)
        _, capex_0, opex_0, _ = capex_opex_lcoe(plant_nom, dict(inputs, **weights), 'low_cost')

        def ratios(ais_pct, pga_g, cyc_yr):
            hazards = dict(inputs, **weights, ais_density_pct=ais_pct, pga_475=pga_g,
                           cyclone_freq_per_yr=cyc_yr)
            _, capex, opex, _ = capex_opex_lcoe(plant_nom, hazards, 'low_cost')
            return float(np.ravel(capex / capex_0)[0]), float(np.ravel(opex / opex_0)[0])
        return ratios

    def test_zero_hazards_no_penalty(self, multipliers):
        capex, opex = multipliers(0.0, 0.0, 0.0)
        assert capex == pytest.approx(1.0)
        assert opex == pytest.approx(1.0)

    def test_seismic_only_hits_capex(self, multipliers):
        capex, opex = multipliers(0.0, 0.4, 0.0)
        assert capex == pytest.approx(1.15)
        assert opex == pytest.approx(1.0)

    def test_cyclone_only_hits_opex(self, multipliers):
        capex, opex = multipliers(0.0, 0.0, 0.5)
        assert capex == pytest.approx(1.0)
        assert opex == pytest.approx(1.25)

    def test_ais_hits_both(self, multipliers):
        capex, opex = multipliers(95.0, 0.0, 0.0)
        assert capex == pytest.approx(1.20)
        assert opex == pytest.approx(1.20)

    def test_normalization_caps_at_one(self, multipliers):
        # PGA above the reference clamps to 1.
        capex, _ = multipliers(0.0, 5.0, 0.0)
        assert capex == pytest.approx(1.15)


class TestDownloadCache:
    def test_unknown_layer_raises(self, tmp_path):
        with pytest.raises(SitingDownloadError):
            ensure_layers(layers=["nonexistent"], cache_dir=tmp_path)

    def test_missing_url_raises_with_hint(self, tmp_path, monkeypatch):
        # With no default URL and no env var, the error names the env var to set.
        from otex.data.siting import download as dl
        monkeypatch.setitem(dl.LAYER_SOURCES["wdpa"], "default_url", "")
        monkeypatch.delenv("OTEX_WDPA_URL", raising=False)
        with pytest.raises(SitingDownloadError) as exc:
            ensure_layers(layers=["wdpa"], cache_dir=tmp_path)
        msg = str(exc.value)
        assert "OTEX_WDPA_URL" in msg
        assert "wdpa" in msg

    def test_existing_cache_reused(self, tmp_path):
        # An existing file is returned without a download.
        target = tmp_path / "ibtracs_all.nc"
        target.write_bytes(b"stub")
        result = ensure_layers(layers=["ibtracs"], cache_dir=tmp_path)
        assert result["ibtracs"] == target
        assert target.read_bytes() == b"stub"  # untouched


class TestEnrichGracefulDegradation:
    def test_no_layers_available_returns_neutral_columns(self, tmp_path, monkeypatch):
        # Empty the built-in URLs as well as the env vars, so every layer
        # fails and enrich_sites falls back to neutral values.
        from otex.data.siting import download as dl
        for layer in dl.LAYER_SOURCES.values():
            monkeypatch.setitem(layer, "default_url", "")
        for var in ("OTEX_WDPA_URL", "OTEX_AIS_URL", "OTEX_PGA_URL", "OTEX_IBTRACS_URL"):
            monkeypatch.delenv(var, raising=False)

        sites = pd.DataFrame({
            "id": [1, 2],
            "longitude": [-80.0, 145.0],
            "latitude": [25.0, -15.0],
        })
        out = enrich_sites(sites, cache_dir=tmp_path)
        assert list(out["in_mpa_strict"]) == [False, False]
        assert (out["ais_density_pct"] == 0.0).all()
        assert (out["pga_475"] == 0.0).all()
        assert (out["cyclone_freq_per_yr"] == 0.0).all()


# Raster sampling runs on tiny synthetic GeoTIFFs. This module-level
# importorskip skips every test in the file when rasterio is missing.
rasterio = pytest.importorskip("rasterio")


def _write_geotiff(path, arr, *, dtype, nodata, transform=None, crs="EPSG:4326"):
    """Write a single-band GeoTIFF."""
    from rasterio.transform import from_origin

    if transform is None:
        # 0.1 degree pixels with the bottom-left corner at (0, 0).
        transform = from_origin(0.0, float(arr.shape[0]) * 0.1, 0.1, 0.1)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr.astype(dtype), 1)


class TestRasterSamplingBugs:
    """Window sampling of integer, NaN-filled and sentinel-filled rasters."""

    def test_int32_raster_does_not_crash(self, tmp_path):
        """An int32 raster (vessel density) samples even though NaN does not fit in int32."""
        from otex.data.siting.enrich import _sample_raster_window

        path = tmp_path / "intraster.tif"
        # 5x5 positive integers; no pixel holds the nodata value.
        arr = np.arange(25, dtype=np.int32).reshape(5, 5) + 1
        _write_geotiff(path, arr, dtype="int32", nodata=2147483647)

        sites = pd.DataFrame({"longitude": [0.25], "latitude": [0.25]})
        out = _sample_raster_window(sites, path, buffer_km=10.0)

        assert np.isfinite(out[0])
        assert out[0] > 0  # max within window must be positive

    def test_float_raster_with_nan_uses_nanmax(self, tmp_path):
        """NaN pixels (GEM PGA over the ocean) do not hide the window maximum."""
        from otex.data.siting.enrich import _sample_raster_window

        path = tmp_path / "nanraster.tif"
        arr = np.array([
            [np.nan, np.nan, np.nan, np.nan, np.nan],
            [np.nan, 0.10,    np.nan, np.nan, np.nan],
            [np.nan, np.nan, 0.30,    np.nan, np.nan],
            [np.nan, np.nan, np.nan, 0.50,    np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ], dtype=np.float64)
        _write_geotiff(path, arr, dtype="float64", nodata=None)

        sites = pd.DataFrame({"longitude": [0.25], "latitude": [0.25]})
        out = _sample_raster_window(sites, path, buffer_km=300.0)

        assert np.isfinite(out[0])
        assert out[0] == pytest.approx(0.50)

    def test_extreme_sentinel_treated_as_missing(self, tmp_path):
        """Values above 1e30, such as GEM PGA's DBL_MAX nodata, count as missing."""
        from otex.data.siting.enrich import _sample_raster_window

        path = tmp_path / "sentinel.tif"
        arr = np.full((5, 5), 1.7976931348623157e+308, dtype=np.float64)
        arr[2, 2] = 0.25  # one real value
        _write_geotiff(path, arr, dtype="float64", nodata=None)

        sites = pd.DataFrame({"longitude": [0.25], "latitude": [0.25]})
        out = _sample_raster_window(sites, path, buffer_km=300.0)

        assert out[0] == pytest.approx(0.25)


class TestZipExtraction:
    """The download helper extracts ZIP archives in two modes."""

    def test_zip_member_extracts_matching_suffix(self, tmp_path):
        from otex.data.siting.download import _extract_zip_member

        zip_path = tmp_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("readme.txt", "ignore me")
            zf.writestr("payload.tif", b"GTIFF_BYTES")

        dest = tmp_path / "out.tif"
        _extract_zip_member(zip_path, dest)
        assert dest.read_bytes() == b"GTIFF_BYTES"

    def test_zip_member_raises_when_no_match(self, tmp_path):
        from otex.data.siting.download import _extract_zip_member

        zip_path = tmp_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("readme.txt", "no raster here")

        dest = tmp_path / "out.tif"
        with pytest.raises(SitingDownloadError):
            _extract_zip_member(zip_path, dest)

    def test_zip_all_extracts_every_member(self, tmp_path):
        """zip_all extracts every member, nested ones too (WDPA ships multi-file shapefiles)."""
        from otex.data.siting.download import _extract_zip_all

        zip_path = tmp_path / "wdpa.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("a.shp", b"shp")
            zf.writestr("a.dbf", b"dbf")
            zf.writestr("a.shx", b"shx")
            zf.writestr("nested/b.shp", b"shp2")

        dest = tmp_path / "wdpa"
        _extract_zip_all(zip_path, dest)
        assert (dest / "a.shp").read_bytes() == b"shp"
        assert (dest / "a.dbf").exists()
        assert (dest / "a.shx").exists()
        assert (dest / "nested" / "b.shp").read_bytes() == b"shp2"

    def test_directory_cache_must_be_non_empty(self, tmp_path, monkeypatch):
        """An empty cache directory, as a failed extraction leaves, does not count as cached."""
        empty_dir = tmp_path / "wdpa"
        empty_dir.mkdir()

        # With no URL to fall back on, ensure_layers must raise.
        monkeypatch.setitem(dl_mod.LAYER_SOURCES["wdpa"], "default_url", "")
        monkeypatch.delenv("OTEX_WDPA_URL", raising=False)
        with pytest.raises(SitingDownloadError):
            ensure_layers(layers=["wdpa"], cache_dir=tmp_path)


class TestHaversineEdgeCases:
    """Coincident points give 0 km even when rounding pushes the haversine term above 1."""

    def test_zero_distance_no_nan(self):
        from otex.data.siting.enrich import _haversine_km

        d = _haversine_km(15.0, -77.0, np.array([15.0]), np.array([-77.0]))
        assert np.all(np.isfinite(d))
        assert d[0] == pytest.approx(0.0, abs=1e-6)
