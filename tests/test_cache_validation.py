# -*- coding: utf-8 -*-
"""
Tests for otex.data.cache_validation: an existing download is reused only if
it holds the requested data source and covers the requested window.
"""

import os

import numpy as np
import pytest

netCDF4 = pytest.importorskip('netCDF4')

from otex.data.cache_validation import (  # noqa: E402
    CachedFileMismatch, detect_source, validate_cached_file,
)

# Global attributes copernicusmarine leaves on a GLORYS12 subset.
CMEMS_ATTRS = {
    'comment': 'CMEMS product',
    'institution': 'MERCATOR OCEAN',
    'source': 'MERCATOR GLORYS12V1',
    'copernicusmarine_version': '2.3.0',
}
HYCOM_ATTRS = {'otex_data_source': 'HYCOM'}

# Jamaica download window (country bounds padded by 2 degrees).
JAMAICA = dict(north=20.5222, south=15.7149, west=-80.3395, east=-74.2108)


def write_nc(path, lat, lon, attrs, levels=None):
    with netCDF4.Dataset(str(path), 'w', format='NETCDF3_CLASSIC') as nc:
        nc.createDimension('latitude', len(lat))
        nc.createDimension('longitude', len(lon))
        nc.createVariable('latitude', 'f4', ('latitude',))[:] = lat
        nc.createVariable('longitude', 'f4', ('longitude',))[:] = lon
        if levels is not None:
            nc.createDimension('depth', len(levels))
            nc.createVariable('depth', 'f4', ('depth',))[:] = levels
        nc.setncatts(attrs)
    return str(path)


def grid(low, high, step):
    """Grid points inside [low, high], as a subset request returns them."""
    first = np.ceil(low / step) * step
    return np.arange(first, high + 1e-9, step)


def jamaica_file(path, attrs, step=1 / 12, levels=None):
    return write_nc(path, grid(JAMAICA['south'], JAMAICA['north'], step),
                    grid(JAMAICA['west'], JAMAICA['east'], step), attrs, levels)


class TestDetectSource:

    @pytest.mark.parametrize('attrs,expected', [
        (CMEMS_ATTRS, 'CMEMS'),
        ({'comment': 'CMEMS product'}, 'CMEMS'),
        ({'institution': 'MERCATOR OCEAN'}, 'CMEMS'),
        (HYCOM_ATTRS, 'HYCOM'),
        ({}, 'HYCOM'),                      # HYCOM files written before tagging
        ({'title': 'something else'}, None),
    ])
    def test_source_from_global_attributes(self, tmp_path, attrs, expected):
        path = jamaica_file(tmp_path / 'f.nc', attrs)
        with netCDF4.Dataset(path) as nc:
            assert detect_source(nc) == expected


class TestValidateCachedFile:

    @pytest.mark.parametrize('attrs,source', [
        (CMEMS_ATTRS, 'CMEMS'), (HYCOM_ATTRS, 'HYCOM'), ({}, 'HYCOM')])
    def test_matching_file_is_accepted(self, tmp_path, attrs, source):
        path = jamaica_file(tmp_path / 'f.nc', attrs)
        validate_cached_file(path, source, **JAMAICA)

    @pytest.mark.parametrize('attrs,source,held', [
        (CMEMS_ATTRS, 'HYCOM', 'CMEMS'),
        (HYCOM_ATTRS, 'CMEMS', 'HYCOM'),
        ({}, 'CMEMS', 'HYCOM'),
    ])
    def test_other_source_is_rejected(self, tmp_path, attrs, source, held):
        """A cached file from the other data source is rejected, even under the same name."""
        path = jamaica_file(tmp_path / 'f.nc', attrs)
        with pytest.raises(CachedFileMismatch,
                           match=f'holds {held} data but this run uses {source}'):
            validate_cached_file(path, source, **JAMAICA)

    def test_unknown_source_is_only_checked_for_coverage(self, tmp_path):
        path = jamaica_file(tmp_path / 'f.nc', {'title': 'user supplied'})
        validate_cached_file(path, 'CMEMS', **JAMAICA)
        validate_cached_file(path, 'HYCOM', **JAMAICA)

    def test_other_window_is_rejected(self, tmp_path):
        """A file for a more southern window is rejected, naming both latitude ranges."""
        path = write_nc(tmp_path / 'f.nc', np.linspace(14.083, 19.333, 64),
                        np.linspace(-80.75, -74.083, 81), CMEMS_ATTRS)
        with pytest.raises(CachedFileMismatch) as err:
            validate_cached_file(path, 'CMEMS', **JAMAICA)
        message = str(err.value)
        assert path in message
        assert 'covers latitude 14.083..19.333' in message
        assert 'needs latitude 15.715..20.522' in message

    @pytest.mark.parametrize('edge', ['north', 'south', 'west', 'east'])
    def test_each_edge_is_checked(self, tmp_path, edge):
        window = dict(JAMAICA)
        shift = 1.0 if edge in ('north', 'east') else -1.0
        window[edge] += shift       # ask for one more degree than the file has
        path = jamaica_file(tmp_path / 'f.nc', CMEMS_ATTRS)
        with pytest.raises(CachedFileMismatch):
            validate_cached_file(path, 'CMEMS', **window)

    def test_larger_file_is_accepted(self, tmp_path):
        path = write_nc(tmp_path / 'f.nc', grid(10, 25, 1 / 12),
                        grid(-85, -70, 1 / 12), CMEMS_ATTRS)
        validate_cached_file(path, 'CMEMS', **JAMAICA)

    def test_window_beyond_model_latitudes_is_clipped(self, tmp_path):
        """A window reaching 90 S accepts a file that starts at the models' 80 S limit."""
        path = write_nc(tmp_path / 'f.nc', grid(-80, -61.23, 1 / 12),
                        grid(-2, 180, 1 / 12)[:-1], CMEMS_ATTRS)
        validate_cached_file(path, 'CMEMS', north=-61.23, south=-90.0,
                             west=-2.0, east=180.0)

    def test_part_touching_the_antimeridian(self, tmp_path):
        """Coverage holds for HYCOM longitudes 180..183.75 E stored as 180, -179.92, ..."""
        lon_360 = grid(180.0, 183.75, 0.08)
        lon = np.where(lon_360 > 180, lon_360 - 360, lon_360)
        lat = grid(-22.67, -14.13, 0.04)
        path = write_nc(tmp_path / 'f.nc', lat, lon, HYCOM_ATTRS)
        validate_cached_file(path, 'HYCOM', north=-14.13, south=-22.67,
                             west=-180.0, east=-176.25)
        with pytest.raises(CachedFileMismatch):
            validate_cached_file(path, 'HYCOM', north=-14.13, south=-22.67,
                                 west=-180.0, east=-170.0)


class TestDownloadersValidateExistingFiles:
    """download_data stops on a mismatched file: no download, no deletion."""

    INPUTS = {
        'length_WW_inlet': 21.6,
        'length_CW_inlet': 1062.4,
        'date_start': '2020-01-01 00:00:00',
        'date_end': '2020-12-31 21:00:00',
        'year_start': 2020,
        'year_end': 2020,
    }

    def test_hycom_run_rejects_cmems_file(self, tmp_path):
        from otex.data import hycom

        path = jamaica_file(tmp_path / 'T_22.0m_2020_Jamaica_1.nc', CMEMS_ATTRS)
        with pytest.raises(CachedFileMismatch, match='holds CMEMS data'):
            hycom.download_data('low_cost', self.INPUTS, 'Jamaica',
                                str(tmp_path) + os.sep)
        assert os.path.exists(path)

    def test_cmems_run_rejects_hycom_file(self, tmp_path, monkeypatch):
        import sys
        import types
        import otex.data.cmems as cmems_mod

        def no_download(**kwargs):
            raise AssertionError('a mismatched file must not trigger a download')

        stub = types.SimpleNamespace(subset=no_download)
        monkeypatch.setitem(sys.modules, 'copernicusmarine', stub)
        monkeypatch.setattr(cmems_mod, 'copernicusmarine', stub, raising=False)

        path = jamaica_file(tmp_path / 'T_22.0m_2020_Jamaica_1.nc', HYCOM_ATTRS,
                            step=0.08)
        with pytest.raises(CachedFileMismatch, match='holds HYCOM data'):
            cmems_mod.download_data('low_cost', self.INPUTS, 'Jamaica',
                                    str(tmp_path) + os.sep)
        assert os.path.exists(path)

    def test_cmems_run_reuses_matching_files(self, tmp_path, monkeypatch):
        import sys
        import types
        import otex.data.cmems as cmems_mod

        def no_download(**kwargs):
            raise AssertionError('matching files must be reused')

        stub = types.SimpleNamespace(subset=no_download)
        monkeypatch.setitem(sys.modules, 'copernicusmarine', stub)
        monkeypatch.setattr(cmems_mod, 'copernicusmarine', stub, raising=False)

        for depth, levels in (('22.0', [18.4952, 21.5988]), ('1062.0', [1062.4402])):
            jamaica_file(tmp_path / f'T_{depth}m_2020_Jamaica_1.nc', CMEMS_ATTRS, levels=levels)
        files = cmems_mod.download_data('low_cost', self.INPUTS, 'Jamaica',
                                        str(tmp_path) + os.sep)
        assert [os.path.basename(f) for f in files] == [
            'T_22.0m_2020_Jamaica_1.nc', 'T_1062.0m_2020_Jamaica_1.nc']

    def test_cmems_downloads_again_a_file_of_the_nearest_level(self, tmp_path, monkeypatch):
        """A cached file holding only the level nearest the inlet (earlier
        versions) is replaced by the levels on both sides of it."""
        import sys
        import types
        import otex.data.cmems as cmems_mod

        requests = []
        stub = types.SimpleNamespace(subset=lambda **kwargs: requests.append(kwargs))
        monkeypatch.setitem(sys.modules, 'copernicusmarine', stub)
        monkeypatch.setattr(cmems_mod, 'copernicusmarine', stub, raising=False)

        inputs = {**self.INPUTS, 'length_CW_inlet': 1000.0}
        jamaica_file(tmp_path / 'T_22.0m_2020_Jamaica_1.nc', CMEMS_ATTRS, levels=[21.5988])
        stale = jamaica_file(tmp_path / 'T_1000.0m_2020_Jamaica_1.nc', CMEMS_ATTRS,
                             levels=[1062.4402])
        cmems_mod.download_data('low_cost', inputs, 'Jamaica', str(tmp_path) + os.sep)
        assert not os.path.exists(stale)
        assert [(r['minimum_depth'], r['maximum_depth']) for r in requests] == [(800.0, 1250.0)]
