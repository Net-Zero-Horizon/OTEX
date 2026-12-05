# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Warm-layer thickness of ``otex.plant.pipes`` from the WOA23 climatology.

The density head of a cold-water pipe from depth D is
g * integral_0^D (rho(D) - rho(z)) dz. ``otex.plant.pipes.density_head``
writes it as g * H(D) * (rho(T_D) - rho(T_surface)) at 35 g/kg, with H the
median over the tropical WOA23 annual profiles (temperature and salinity,
1 degree, 30 S-30 N) where the top 20 m are at least 16 K warmer than D.
This script recomputes that table and the scatter of the sites around it.

Usage::

    python scripts/warm_layer_from_woa.py
"""
import numpy as np
import xarray as xr

from otex.plant.pipes import G, seawater_density

URL = 'https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA/{0}/netcdf/decav/1.00/woa23_decav_{1}00_01.nc'
DEPTHS = (400.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0, 2000.0, 2500.0, 3000.0)
MIN_DELTA_T = 16.0  # K between 20 m and the intake


def tropical_profiles(variable, key):
    ds = xr.open_dataset(URL.format(variable, key), decode_times=False)
    field = ds[f'{key}_an'].isel(time=0).sel(lat=slice(-30, 30), depth=slice(0, max(DEPTHS)))
    return field['depth'].values, field.values.reshape(field.shape[0], -1)


def main():
    z, T = tropical_profiles('temperature', 't')
    _, S = tropical_profiles('salinity', 's')
    T20 = T[np.searchsorted(z, 20.0)]
    print(' depth [m]  sites  H [m]  head p10 / p50 / p90 [kPa]')
    for D in DEPTHS:
        sites = np.where(np.isfinite(T[np.searchsorted(z, D)]) & np.isfinite(T20))[0]
        fine = np.arange(0.0, D + 1e-9, 5.0)
        t = np.array([np.interp(fine, z, T[:, k]) for k in sites]).T
        s = np.array([np.interp(fine, z, S[:, k]) for k in sites]).T
        otec = (T20[sites] - t[-1]) >= MIN_DELTA_T
        rho = seawater_density(t, s)
        head = G * np.trapezoid(rho[-1] - rho, fine, axis=0)[otec] / 1000
        contrast = (seawater_density(t[-1]) - seawater_density(T20[sites]))[otec]
        H = np.median(head * 1000 / (G * contrast))
        print(f'{D:9.0f}  {otec.sum():5d}  {H:5.0f}  {np.percentile(head, 10):5.2f} / '
              f'{np.median(head):5.2f} / {np.percentile(head, 90):5.2f}')


if __name__ == '__main__':
    main()
