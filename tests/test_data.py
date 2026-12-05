# -*- coding: utf-8 -*-
"""
Tests for otex.data module.
"""

import pytest
import numpy as np


class TestDataConfig:

    def test_cmems_config(self):
        """CMEMS times count from 1950."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants(data='CMEMS')

        assert inputs['data'] == 'CMEMS'
        assert 'time_origin' in inputs
        assert '1950' in inputs['time_origin']

    def test_hycom_config(self):
        """HYCOM times count from 2000."""
        from otex.config import DataConfig, OTEXConfig

        data_config = DataConfig(source='HYCOM')
        config = OTEXConfig(data=data_config)
        legacy = config.to_legacy_dict()

        assert legacy['data'] == 'HYCOM'
        assert 'time_origin' in legacy
        assert '2000' in legacy['time_origin']

    def test_time_resolution(self):
        """The inputs dict has t_resolution."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 't_resolution' in inputs


class TestCMEMSFunctions:

    def test_download_data_honours_new_path_argument(self, tmp_path, monkeypatch):
        """cmems.download_data writes into the caller's ``new_path``."""
        import os
        import sys
        import types
        from pathlib import Path
        import otex.data.cmems as cmems_mod

        captured = []

        def fake_subset(**kwargs):
            captured.append(kwargs)
            # Create the file so the next existence check finds it.
            out_dir = kwargs['output_directory']
            os.makedirs(out_dir, exist_ok=True)
            (Path(out_dir) / kwargs['output_filename']).write_bytes(b'')

        # Stub copernicusmarine so download_data runs without the SDK.
        stub = types.SimpleNamespace(subset=fake_subset)
        monkeypatch.setitem(sys.modules, 'copernicusmarine', stub)
        monkeypatch.setattr(cmems_mod, 'copernicusmarine', stub)
        # Skip the netCDF4 check on the empty file.
        class _DummyNC:
            def __init__(self, *a, **kw): pass
            def close(self): pass
        monkeypatch.setattr(cmems_mod, 'netCDF4',
                             types.SimpleNamespace(Dataset=_DummyNC))

        custom_path = str(tmp_path / 'my_custom_run_dir') + os.sep

        inputs = {
            'length_WW_inlet': 21.6,
            'length_CW_inlet': 1062.4,
            'date_start': '2020-01-01 00:00:00',
            'date_end': '2020-12-31 21:00:00',
            'year_start': 2020,
            'year_end': 2020,
        }

        cmems_mod.download_data('low_cost', inputs, 'Jamaica', custom_path)

        assert captured, "fake copernicusmarine.subset was never called"
        for call in captured:
            assert call['output_directory'] == custom_path, (
                f"download_data ignored new_path: wrote to "
                f"{call['output_directory']!r} instead of {custom_path!r}"
            )


class TestHYCOMModule:

    def test_hycom_module_exists(self):
        """The hycom module imports."""
        from otex.data import hycom
        assert hycom is not None

    def test_hycom_download_data_function_exists(self):
        """hycom.download_data is callable."""
        from otex.data.hycom import download_data
        assert callable(download_data)

    def test_hycom_depth_levels(self):
        """HYCOM has 40 standard depth levels from 0 to 5000 m."""
        from otex.data.hycom import HYCOM_DEPTHS
        assert len(HYCOM_DEPTHS) == 40
        assert HYCOM_DEPTHS[0] == 0.0
        assert HYCOM_DEPTHS[-1] == 5000.0

    def test_get_nearest_hycom_depth_surface(self):
        """The nearest HYCOM depth to 22 m is 20 m."""
        from otex.data.hycom import get_nearest_hycom_depth
        assert get_nearest_hycom_depth(22.0) == 20.0

    def test_get_nearest_hycom_depth_deep(self):
        """The nearest HYCOM depth to 1062 m is 1000 m."""
        from otex.data.hycom import get_nearest_hycom_depth
        assert get_nearest_hycom_depth(1062.0) == 1000.0

    def test_hycom_levels_around_the_inlets(self):
        """The levels on both sides of an inlet, or the one level at it."""
        from otex.data.hycom import hycom_levels_around
        assert hycom_levels_around(21.6) == [20.0, 25.0]
        assert hycom_levels_around(1062.4) == [1000.0, 1250.0]
        assert hycom_levels_around(1000.0) == [1000.0]

    def test_get_nearest_hycom_depth_exact(self):
        """A HYCOM depth maps to itself."""
        from otex.data.hycom import get_nearest_hycom_depth
        assert get_nearest_hycom_depth(500.0) == 500.0

    def test_get_nearest_hycom_depth_midpoint(self):
        """650 m maps to 600 or 700 m."""
        from otex.data.hycom import get_nearest_hycom_depth
        result = get_nearest_hycom_depth(650.0)
        assert result in (600.0, 700.0)

    def test_get_hycom_experiment_reanalysis(self):
        """2010 uses the reanalysis experiment 53.X."""
        from otex.data.hycom import get_hycom_experiment
        exp = get_hycom_experiment(2010)
        assert "expt_53.X" in exp["url"]

    def test_get_hycom_experiment_analysis(self):
        """2020 uses the analysis experiment 93.0."""
        from otex.data.hycom import get_hycom_experiment
        exp = get_hycom_experiment(2020)
        assert "expt_93.0" in exp["url"]

    def test_get_hycom_experiment_gap_raises(self):
        """2017 falls in a data gap and raises."""
        from otex.data.hycom import get_hycom_experiment
        with pytest.raises(ValueError, match="not available"):
            get_hycom_experiment(2017)

    def test_hycom_experiments_have_required_keys(self):
        """Every experiment has url, years and time_origin."""
        from otex.data.hycom import HYCOM_EXPERIMENTS
        for name, exp in HYCOM_EXPERIMENTS.items():
            assert "url" in exp, f"{name} missing 'url'"
            assert "years" in exp, f"{name} missing 'years'"
            assert "time_origin" in exp, f"{name} missing 'time_origin'"

    def test_lazy_import_download_data_hycom(self):
        """otex.data exposes download_data_hycom through its lazy import."""
        from otex.data import download_data_hycom
        assert callable(download_data_hycom)


class TestMultiYearHelpers:
    """Year extraction from file names for multi-year processing."""

    def test_year_from_filename_simple(self):
        from otex.data.cmems import _year_from_filename
        assert _year_from_filename('T_20.0m_2021_Jamaica_1.nc') == 2021

    def test_year_from_filename_with_path(self):
        from otex.data.cmems import _year_from_filename
        assert _year_from_filename('/tmp/runs/T_1062.0m_2018_New_Zealand_2.nc') == 2018

    def test_year_from_filename_int_depth(self):
        from otex.data.cmems import _year_from_filename
        # Older files may have integer depth (no decimal point)
        assert _year_from_filename('T_20m_2020_Hawaii_1.nc') == 2020

    def test_year_from_filename_invalid_raises(self):
        from otex.data.cmems import _year_from_filename
        with pytest.raises(ValueError, match="Cannot extract year"):
            _year_from_filename('not_a_temperature_file.nc')

    def test_group_files_by_year_orders_chronologically(self):
        from otex.data.cmems import _group_files_by_year
        files = [
            'T_20.0m_2022_X_1.nc',
            'T_20.0m_2020_X_1.nc',
            'T_20.0m_2021_X_1.nc',
            'T_20.0m_2020_X_2.nc',
        ]
        grouped = _group_files_by_year(files)
        assert list(grouped.keys()) == [2020, 2021, 2022]
        assert len(grouped[2020]) == 2
        assert len(grouped[2021]) == 1


class TestCmemsCleaning:
    """Temperature at the inlet depth and spike removal of the CMEMS data."""

    def test_temperature_between_levels(self):
        """Linear in depth between the levels on both sides, or the one with data."""
        from otex.data.cmems import _at_depth
        levels = np.array([763.33, 902.34, 1062.44])
        T = np.ma.masked_array(np.array([[[6.0, 6.0]], [[5.0, 5.0]], [[4.0, 4.0]]]).reshape(1, 3, 1, 2),
                               mask=[[[[False, False]], [[False, False]], [[False, True]]]])
        weight = (1000.0 - 902.34) / (1062.44 - 902.34)
        np.testing.assert_allclose(_at_depth(levels, T, 1000.0), [[[5.0 - weight, 5.0]]])
        np.testing.assert_allclose(_at_depth(levels, T, 1062.4), [[[4.0, np.nan]]])
        with pytest.raises(ValueError, match='both sides'):
            _at_depth(levels[:2], T[:, :2], 1000.0)

    def test_spikes_go_and_seasons_stay(self):
        """A 5 K spike is removed; the seasonal extremes are kept."""
        import pandas as pd
        from otex.data.cmems import _remove_spikes
        days = np.arange(365)
        T = 26.5 + 2.5 * np.sin(2 * np.pi * days / 365) + 0.1 * np.random.default_rng(0).standard_normal(365)
        T[120] += 5.0
        clean = _remove_spikes(pd.DataFrame({'site': T}, index=pd.date_range('2020-01-01', periods=365)))
        assert np.isnan(clean['site'].iloc[120])
        seasonal = np.delete(T, 120)
        assert clean['site'].max() == seasonal.max() and clean['site'].min() == seasonal.min()
        assert clean['site'].isna().mean() < 0.02


class TestMultiYearDataProcessing:
    """End-to-end tests for data_processing with synthetic NetCDF files."""

    def _write_synthetic_nc(self, path, year, depth=20.0, n_days=365,
                            lats=None, lons=None, base_temp=28.0):
        """Create a minimal CMEMS-compatible NetCDF for one year."""
        import netCDF4
        import datetime

        if lats is None:
            lats = np.array([10.0, 10.5])
        if lons is None:
            lons = np.array([-80.0, -79.5])

        # Hours since 1950-01-01 to year-01-01
        t_origin = datetime.datetime(1950, 1, 1)
        t_year_start = datetime.datetime(year, 1, 1)
        hours_offset = (t_year_start - t_origin).total_seconds() / 3600.0
        time_vals = hours_offset + np.arange(n_days) * 24.0

        ds = netCDF4.Dataset(path, 'w', format='NETCDF3_CLASSIC')
        ds.createDimension('time', n_days)
        ds.createDimension('depth', 1)
        ds.createDimension('latitude', len(lats))
        ds.createDimension('longitude', len(lons))

        v_time = ds.createVariable('time', 'f8', ('time',))
        v_time[:] = time_vals
        v_depth = ds.createVariable('depth', 'f4', ('depth',))
        v_depth[:] = [depth]
        v_lat = ds.createVariable('latitude', 'f4', ('latitude',))
        v_lat[:] = lats
        v_lon = ds.createVariable('longitude', 'f4', ('longitude',))
        v_lon[:] = lons

        v_T = ds.createVariable('thetao', 'f4',
                                ('time', 'depth', 'latitude', 'longitude'))
        # Simple seasonal signal + per-year offset to verify concatenation works.
        season = 2.0 * np.sin(2 * np.pi * np.arange(n_days) / 365.25)
        T = base_temp + season + (year - 2020) * 0.1
        v_T[:] = np.broadcast_to(
            T[:, None, None, None],
            (n_days, 1, len(lats), len(lons)),
        ).astype('f4')
        ds.close()

    def test_synthetic_helper_writes_readable_file(self, tmp_path):
        """The synthetic NetCDF helper writes a readable file."""
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            pytest.skip("netCDF4 not available")
        path = str(tmp_path / 'T_20.0m_2020_TestRegion_1.nc')
        self._write_synthetic_nc(path, 2020, n_days=10)
        import netCDF4
        nc = netCDF4.Dataset(path, 'r')
        assert nc.variables['thetao'].shape == (10, 1, 2, 2)
        nc.close()

    def _make_sites_df(self, lats, lons):
        import pandas as pd
        rows = []
        sid = 1
        for lat in lats:
            for lon in lons:
                rows.append({
                    'longitude': float(lon),
                    'latitude': float(lat),
                    'dist_shore': 10.0,
                    'id': sid,
                })
                sid += 1
        return pd.DataFrame(rows)

    def test_data_processing_multiyear_concatenates_time_axis(self, tmp_path):
        """Files from three years give a time series three times as long."""
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            pytest.skip("netCDF4 not available")

        from otex.data.cmems import data_processing
        from otex.config import parameters_and_constants

        lats = np.array([10.0, 10.5])
        lons = np.array([-80.0, -79.5])

        # 30 days per year keeps the test fast.
        n_days_per_year = 30
        files = []
        for year in (2020, 2021, 2022):
            p = tmp_path / f'T_20.0m_{year}_TestRegion_1.nc'
            self._write_synthetic_nc(str(p), year, depth=20.0,
                                      n_days=n_days_per_year,
                                      lats=lats, lons=lons)
            files.append(str(p))

        sites_df = self._make_sites_df(lats, lons)
        inputs = parameters_and_constants(year_start=2020, year_end=2022)
        inputs['length_WW_inlet'], inputs['length_CW_inlet'] = 20.0, 1000.0

        T_profiles, T_design, coords, ids, ts, inputs_out, nan_cols = data_processing(
            files, sites_df, inputs, 'TestRegion', str(tmp_path) + '/', 'WW'
        )

        # 3 x 30 days; asfreq('24H') can lose a day or two at the gaps between years.
        assert T_profiles.shape[0] >= 3 * n_days_per_year - 2
        assert T_profiles.shape[1] == 4  # 2 lats × 2 lons
        assert ts[0].year == 2020
        assert ts[-1].year == 2022

        # The cache file carries the multi-year label.
        cache_files = list(tmp_path.glob('T_20*m_2020-2022_TestRegion.h5'))
        assert len(cache_files) == 1, \
            f"Expected one multi-year H5 file, found: {list(tmp_path.glob('*.h5'))}"

    def test_data_processing_single_year_unchanged(self, tmp_path):
        """A single year keeps the single-year cache file name."""
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            pytest.skip("netCDF4 not available")

        from otex.data.cmems import data_processing
        from otex.config import parameters_and_constants

        lats = np.array([10.0, 10.5])
        lons = np.array([-80.0, -79.5])

        p = tmp_path / 'T_20.0m_2020_TestRegion_1.nc'
        self._write_synthetic_nc(str(p), 2020, depth=20.0,
                                  n_days=30, lats=lats, lons=lons)

        sites_df = self._make_sites_df(lats, lons)
        inputs = parameters_and_constants(year_start=2020, year_end=2020)
        inputs['length_WW_inlet'], inputs['length_CW_inlet'] = 20.0, 1000.0

        data_processing(
            [str(p)], sites_df, inputs, 'TestRegion', str(tmp_path) + '/', 'WW'
        )

        cache_files = list(tmp_path.glob('T_20*m_2020_TestRegion.h5'))
        assert len(cache_files) == 1, \
            f"Expected single-year H5 file, found: {list(tmp_path.glob('*.h5'))}"

    def test_cached_cold_water_drops_the_same_sites_from_warm_water(self, tmp_path):
        """Sites without cold-water data are dropped from the warm water too,
        whether the cold-water columns come fresh or from the cache."""
        netCDF4 = pytest.importorskip("netCDF4")
        from otex.data.cmems import data_processing, load_temperatures
        from otex.config import parameters_and_constants

        lats = np.array([10.0, 10.5])
        lons = np.array([-80.0, -79.5])
        sites_df = self._make_sites_df(lats, lons)
        cw = tmp_path / 'T_1000.0m_2020_TestRegion_1.nc'
        ww = tmp_path / 'T_20.0m_2020_TestRegion_1.nc'
        self._write_synthetic_nc(str(cw), 2020, depth=1000.0, n_days=30, lats=lats, lons=lons,
                                 base_temp=5.0)
        self._write_synthetic_nc(str(ww), 2020, depth=20.0, n_days=30, lats=lats, lons=lons)
        with netCDF4.Dataset(str(cw), 'a') as ds:
            ds.variables['thetao'][:, 0, 0, 1] = -30000.0   # seabed above 1000 m
            ds.variables['thetao'][:, 0, 1, 1] = -30000.0

        inputs = parameters_and_constants(year_start=2020, year_end=2020)

        inputs['length_WW_inlet'], inputs['length_CW_inlet'] = 20.0, 1000.0
        out_dir = str(tmp_path) + '/'
        fresh = data_processing([str(cw)], sites_df, inputs, 'TestRegion', out_dir, 'CW')
        cached = load_temperatures(str(tmp_path / 'T_1000.0m_2020_TestRegion.h5'), inputs)
        for cw_out in (fresh, cached):
            np.testing.assert_array_equal(cw_out[-1], [1, 3])
            for h5 in tmp_path.glob('T_20m_*.h5'):
                h5.unlink()
            T_WW, _, _, ids, _, _, _ = data_processing([str(ww)], sites_df, inputs, 'TestRegion',
                                                        out_dir, 'WW', cw_out[-1])
            assert T_WW.shape[1] == 2
            np.testing.assert_array_equal(np.ravel(ids), np.ravel(cw_out[3]))

    def test_data_processing_mismatched_sites_across_years_raises(self, tmp_path):
        """Yearly files with different site grids raise."""
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            pytest.skip("netCDF4 not available")

        from otex.data.cmems import data_processing
        from otex.config import parameters_and_constants

        # 2021 has a shifted grid.
        f20 = tmp_path / 'T_20.0m_2020_TestRegion_1.nc'
        f21 = tmp_path / 'T_20.0m_2021_TestRegion_1.nc'
        self._write_synthetic_nc(str(f20), 2020, n_days=30,
                                  lats=np.array([10.0, 10.5]),
                                  lons=np.array([-80.0, -79.5]))
        self._write_synthetic_nc(str(f21), 2021, n_days=30,
                                  lats=np.array([20.0, 20.5]),  # different!
                                  lons=np.array([-80.0, -79.5]))

        # The sites overlap both grids, so the error is a mismatch, not a lack of sites.
        sites_df = self._make_sites_df(
            lats=np.array([10.0, 10.5, 20.0, 20.5]),
            lons=np.array([-80.0, -79.5]),
        )
        inputs = parameters_and_constants(year_start=2020, year_end=2021)
        inputs['length_WW_inlet'], inputs['length_CW_inlet'] = 20.0, 1000.0

        with pytest.raises(ValueError, match="do not match"):
            data_processing(
                [str(f20), str(f21)], sites_df, inputs,
                'TestRegion', str(tmp_path) + '/', 'WW'
            )


# Region, site and coastline helpers; none needs the network.

class TestRegionsHelpers:
    """Pure-Python helpers in otex.data.regions and sites."""

    def test_bbox_dataclass_basic(self):
        from otex.data.regions import BBox
        b = BBox(north=20, south=10, east=-70, west=-80)
        assert b.as_tuple() == (20, 10, -70, -80)
        assert not b.crosses_antimeridian

    def test_bbox_antimeridian_detection(self):
        from otex.data.regions import BBox
        b = BBox(north=10, south=-10, east=-170, west=170)
        assert b.crosses_antimeridian

    def test_split_at_antimeridian_simple_geometry(self):
        from shapely.geometry import box
        from otex.data.regions import _split_at_antimeridian
        # Simple polygon entirely on one side: returns single bbox.
        geom = box(-80, 10, -70, 20)
        parts = _split_at_antimeridian(geom)
        assert len(parts) == 1
        assert parts[0].east == -70
        assert parts[0].west == -80

    def test_expand_bbox_clips_to_global_range(self):
        from otex.data.regions import BBox
        from otex.data.sites import _expand_bbox
        # bbox near pole; buffer must not exceed 90.
        b = BBox(north=88, south=-88, east=170, west=-170)
        out = _expand_bbox(b, 5.0)
        assert out.north == 90.0
        assert out.south == -90.0
        assert out.east == 175.0
        assert out.west == -175.0

    def test_make_grid_resolution(self):
        from otex.data.regions import BBox
        from otex.data.sites import _make_grid
        b = BBox(north=10, south=0, east=10, west=0)
        lon, lat = _make_grid(b, step=1.0)
        # Both ends are included after snapping: 11 x 11 points.
        assert lon.size == 11 * 11
        assert lat.size == 11 * 11
        assert float(lon.min()) == 0.0
        assert float(lon.max()) == 10.0


class TestCoastlineHelpers:
    """Math-only helpers in otex.data.coastline."""

    def test_lonlat_to_ecef_unit_sphere(self):
        import numpy as np
        from otex.data.coastline import _lonlat_to_ecef
        # All ECEF unit-sphere points must have norm 1.
        lons = np.array([0.0, 90.0, -45.0, 180.0])
        lats = np.array([0.0, 0.0, 30.0, -60.0])
        pts = _lonlat_to_ecef(lons, lats)
        norms = np.linalg.norm(pts, axis=-1)
        np.testing.assert_allclose(norms, np.ones(4), atol=1e-12)

    def test_chord_to_arc_km_zero(self):
        import numpy as np
        from otex.data.coastline import _chord_to_arc_km
        np.testing.assert_allclose(_chord_to_arc_km(np.array(0.0)), 0.0)

    def test_chord_to_arc_km_full_diameter(self):
        import numpy as np
        from otex.data.coastline import _chord_to_arc_km, _EARTH_RADIUS_KM
        # A chord of 2 (the diameter) spans half the circumference, pi R.
        result = float(_chord_to_arc_km(np.array(2.0)))
        np.testing.assert_allclose(result, np.pi * _EARTH_RADIUS_KM, rtol=1e-9)


class TestLoadRegionsLegacyAPI:
    """The load_sites entry point and the multi-source demand lookup, without network."""

    def test_load_sites_requires_region_now(self):
        import pytest
        from otex.data.resources import load_sites
        with pytest.raises(ValueError, match="requires a region"):
            load_sites()

    def test_demand_module_exposes_multi_source_api(self):
        from otex.data.demand import (
            fetch_demand_TWh, _fetch_owid, _fetch_world_bank,
        )
        assert callable(fetch_demand_TWh)
        assert callable(_fetch_owid)
        assert callable(_fetch_world_bank)

    def test_demand_falls_back_when_first_provider_fails(self):
        """The demand lookup tries each provider in turn and stops at the first success."""
        from otex.data.demand import fetch_demand_TWh
        calls = []

        def failing(_iso):
            calls.append('failing')
            return None

        def succeeding(_iso):
            calls.append('succeeding')
            return 12.34, 2024

        twh, src, year = fetch_demand_TWh(
            'XYZ',
            providers=[('first', failing), ('second', succeeding)],
        )
        assert twh == 12.34
        assert src == 'second'
        assert year == 2024
        assert calls == ['failing', 'succeeding']

    def test_demand_returns_none_when_all_providers_fail(self):
        from otex.data.demand import fetch_demand_TWh
        twh, src, year = fetch_demand_TWh(
            'XYZ',
            providers=[('a', lambda _: None), ('b', lambda _: None)],
        )
        assert twh is None and src is None and year is None


class TestRegionalPipelineE2E:
    """run_regional_analysis end to end on synthetic CMEMS data.

    Network steps are stubbed. The run goes through data processing,
    off-design analysis and NPV, and writes its CSVs to the caller's output_dir.
    """

    def _make_synthetic_netcdfs(self, tmp_path, region_name, years,
                                  lats, lons, ww_depth=21.5988, cw_depth=1062.4402):
        """Write paired WW + CW NetCDFs for each year. Returns the path list."""
        import netCDF4
        import datetime

        files = []
        # download_data convention: WW depth files first, then CW.
        for depth in (ww_depth, cw_depth):
            for year in years:
                fname = f'T_{round(depth, 0)}m_{year}_{region_name}_1.nc'
                fpath = tmp_path / fname
                t_origin = datetime.datetime(1950, 1, 1)
                t_year = datetime.datetime(year, 1, 1)
                hours_offset = (t_year - t_origin).total_seconds() / 3600.0
                n_days = 60   # longer than the window of the spike filter
                time_vals = hours_offset + np.arange(n_days) * 24.0
                # Warm water near 28 degC, cold near 5 degC, with 30-day swings of 0.5 and 0.2 K.
                if depth < 100:   # warm water
                    base, swing = 28.0, 0.5
                else:
                    base, swing = 5.0, 0.2
                T = base + swing * np.sin(2 * np.pi * np.arange(n_days) / 30.0)

                ds = netCDF4.Dataset(str(fpath), 'w', format='NETCDF3_CLASSIC')
                ds.createDimension('time', n_days)
                ds.createDimension('depth', 1)
                ds.createDimension('latitude', len(lats))
                ds.createDimension('longitude', len(lons))
                ds.createVariable('time', 'f8', ('time',))[:] = time_vals
                ds.createVariable('depth', 'f4', ('depth',))[:] = [depth]
                ds.createVariable('latitude', 'f4', ('latitude',))[:] = lats
                ds.createVariable('longitude', 'f4', ('longitude',))[:] = lons
                T_grid = ds.createVariable('thetao', 'f4',
                                            ('time', 'depth', 'latitude', 'longitude'))
                T_grid[:] = np.broadcast_to(
                    T[:, None, None, None],
                    (n_days, 1, len(lats), len(lons)),
                ).astype('f4')
                ds.close()
                files.append(str(fpath))
        return files

    def _make_synthetic_sites_df(self, region_name, lats, lons):
        import pandas as pd
        rows, sid = [], 1
        for lat in lats:
            for lon in lons:
                rows.append({
                    'longitude': float(lon),
                    'latitude': float(lat),
                    'region': region_name,
                    'water_depth': -1500.0,   # legacy convention: negative = ocean
                    'dist_shore': 30.0,
                    'id': sid,
                })
                sid += 1
        return pd.DataFrame(rows)

    def test_run_regional_analysis_full_pipeline(self, tmp_path, monkeypatch):
        try:
            import netCDF4   # noqa: F401
        except ImportError:
            pytest.skip("netCDF4 not available")

        from pathlib import Path
        import pandas as pd
        from otex.regional import run_regional_analysis

        region_name = 'TestLand'
        years = [2020, 2021]
        lats = np.round(np.linspace(10.0, 11.0, 4), 3)
        lons = np.round(np.linspace(-80.0, -79.0, 4), 3)

        nc_files = self._make_synthetic_netcdfs(
            tmp_path, region_name, years, lats, lons,
        )
        sites_df = self._make_synthetic_sites_df(region_name, lats, lons)

        # Stub the network steps so the run never reaches Natural Earth, ETOPO or CMEMS.
        import otex.data.cmems as cmems_mod
        import otex.regional as regional_mod

        def fake_download(cost_level, inputs, studied_region, new_path):
            return nc_files

        def fake_load_sites(region, **kwargs):
            return sites_df

        monkeypatch.setattr(cmems_mod, 'download_data', fake_download)
        monkeypatch.setattr(regional_mod, 'load_sites', fake_load_sites)

        # use_coolprop=False keeps the test independent of CoolProp.
        out_dir = str(tmp_path / 'out')
        otec_plants, sites = run_regional_analysis(
            studied_region=region_name,
            p_gross=-50000,            # 50 MW for a fast off-design sweep
            cost_level='low_cost',
            year_start=years[0],
            year_end=years[-1],
            cycle_type='rankine_closed',
            fluid_type='ammonia',
            use_coolprop=False,
            output_dir=out_dir,
        )

        # Every site has a positive LCOE and AEP.
        assert len(sites) > 0, "No sites survived the pipeline"
        assert 'LCOE' in sites.columns
        assert 'AEP' in sites.columns
        assert sites['LCOE'].notna().all(), "LCOE has NaN entries"
        assert (sites['LCOE'] > 0).all(), "LCOE non-positive"
        assert (sites['AEP'] > 0).all(), "AEP non-positive"

        # Multi-year columns appear when n_years > 1.
        for col in ('LCOE_legacy', 'AEP_min', 'AEP_p50', 'AEP_max', 'AEP_std'):
            assert col in sites.columns, f"Missing multi-year column: {col}"

        # The CSVs land in output_dir, in a run directory named after the
        # cycle, fluid and installation so configurations can coexist.
        stem = f'{region_name}_rankine_closed_ammonia_offshore_2020-2021_50.0_MW_low_cost'
        run_dir = Path(out_dir) / region_name / stem
        sites_csv = run_dir / f'OTEC_sites_{stem}.csv'
        yearly_csv = run_dir / f'OTEC_sites_yearly_{stem}.csv'
        assert sites_csv.exists(), f"Site CSV not written to {sites_csv}"
        assert yearly_csv.exists(), f"Yearly CSV not written to {yearly_csv}"

        # The yearly CSV has one row per site and year.
        yearly = pd.read_csv(yearly_csv, sep=';')
        assert len(yearly) == len(sites) * len(years)
        assert set(yearly['year'].unique()) == set(years)


class TestHycomMask:
    """The HYCOM mask on its 0-360 longitude grid."""

    @staticmethod
    def _fake_hycom():
        import xarray as xr
        lon = np.arange(0.0, 360.0, 2.0)
        lat = np.array([-1.0, 0.0, 1.0])
        temp = np.full((1, 1, lat.size, lon.size), 25.0)
        temp[..., 1, lon == 2.0] = np.nan              # one land cell east of 0°
        return xr.Dataset(
            {'water_temp': (('time', 'depth', 'lat', 'lon'), temp)},
            coords={'time': [0.0], 'depth': [1000.0], 'lat': lat, 'lon': lon},
        )

    def test_bbox_across_zero_longitude(self, tmp_path, monkeypatch):
        from unittest.mock import patch
        from otex.data.hycom_mask import hycom_valid_mask
        import xarray as xr
        monkeypatch.setenv('OTEX_CACHE_DIR', str(tmp_path))
        real_open = xr.open_dataset

        def fake_open(path, *args, **kwargs):
            return self._fake_hycom() if str(path).startswith('http') else real_open(path, *args, **kwargs)

        with patch('xarray.open_dataset', side_effect=fake_open):
            lons, lats, mask = hycom_valid_mask(-5.0, 5.0, -1.0, 1.0, 1000.0, year=2020)
        np.testing.assert_array_equal(lons, [-4.0, -2.0, 0.0, 2.0, 4.0])
        assert mask.shape == (3, 5)
        assert not mask[1, 3] and mask.sum() == 14
