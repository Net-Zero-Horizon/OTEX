# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""OTEX against measurements from OTEC plants and test facilities.

Each case imposes measured conditions on an OTEX model and compares the
result with the measured quantity, with the measurement uncertainty. The
cases, their sources and what they show are in docs/validation.md.

Usage::

    python scripts/validation_cases.py          # offline cases
    python scripts/validation_cases.py --woa    # adds the WOA23 profile off Keahole Point
"""
import argparse

import numpy as np

from otex.config import parameters_and_constants
from otex.core.cycles import RankineOpenCycle
from otex.core.fluids import water_saturation_temperature
from otex.core.mixtures import AmmoniaWaterMixture
from otex.plant.pipes import G, density_head, seawater_density

FT = 0.3048          # m
GPM = 6.309e-5       # m3/s


def fahrenheit(T):
    return (T - 32.0) / 1.8


def otec1_density_head(woa=False):
    """OTEC-1, Hoshide et al. (1983), ETEC-82-19: with no flow the cold-water
    sump stood 3 ft below the sea (p. 122) for an intake at about 2200 ft
    (p. 17); seawater at 77.5 and 41.8 degF (Table 4-7). Levels are given to
    the foot: +-0.5 ft."""
    depth, T_warm, T_cold = 2200 * FT, fahrenheit(77.5), fahrenheit(41.8)
    measured, uncertainty = 3 * FT, 0.5 * FT
    head = density_head(T_cold, T_cold, T_warm, depth, 0.0)
    rows = [('OTEX (warm-layer table)', 1000 * head / (seawater_density(T_cold) * G))]
    if woa:
        import xarray as xr
        url = 'https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA/{0}/netcdf/decav/1.00/woa23_decav_{1}00_01.nc'
        profile = {}
        for variable, key in (('temperature', 't'), ('salinity', 's')):
            ds = xr.open_dataset(url.format(variable, key), decode_times=False)
            column = ds[f'{key}_an'].isel(time=0).sel(lat=19.5, lon=-156.5, method='nearest')
            profile[key] = (column['depth'].values, column.values)
        z, T = profile['t']
        S = profile['s'][1]
        fine = np.arange(0.0, depth + 1e-9, 1.0)
        rho = seawater_density(np.interp(fine, z, T), np.interp(fine, z, S))
        rows.append(('WOA23 profile, 19.5 N 156.5 W', np.trapezoid(rho[-1] - rho, fine) / rho[-1]))
    print('OTEC-1: sump level below the sea with no flow [m]')
    print(f'  measured {measured:.2f} +- {uncertainty:.2f}')
    for label, value in rows:
        print(f'  {label:32s} {value:.2f}   error {value - measured:+.2f}')


def nelha_open_cycle():
    """NELHA 210 kW open-cycle plant, Vega (1997), DOE/CH/10539-T1: means of a
    60-min record in Nov 1996 (App. A pp. 3-6) and the derived steam flow and
    isentropic drop (pp. 4-5). Pressures +-5 Pa, temperatures +-0.05 degC,
    water flows +-100 gpm (App. B)."""
    p_in, p_out = 2512.0, 1362.0                       # Pa, turbine inlet and outlet
    T_in, T_out = water_saturation_temperature(np.array([p_in, p_out]) / 1e5)
    m_warm = 8419 * GPM * seawater_density(26.33)      # kg/s
    states = RankineOpenCycle().calculate_cycle_states(
        T_in, T_out, np.nan, np.nan, {'eff_isen_turb': 1.0, 'eff_isen_pump': 1.0})
    drop = float(np.ravel(states['h_3'] - states['h_4'])[0])
    T_low, T_high = water_saturation_temperature(np.array([p_in - 5, p_out + 5]) / 1e5)
    narrow = RankineOpenCycle().calculate_cycle_states(
        T_low, T_high, np.nan, np.nan, {'eff_isen_turb': 1.0, 'eff_isen_pump': 1.0})
    drop_uncertainty = drop - float(np.ravel(narrow['h_3'] - narrow['h_4'])[0])
    cp = parameters_and_constants()['cp_water']
    steam = m_warm * cp * (26.33 - 22.48) / float(np.ravel(states['h_3'] - states['h_1'])[0])
    vacuum = RankineOpenCycle.vacuum_pump_factor
    print('NELHA open cycle')
    print(f'  isentropic drop [kJ/kg]   measured 80.6 +- {drop_uncertainty:.1f}   OTEX {drop:.2f}')
    print(f'  steam [kg/s]              measured 3.41 +- 1.6 %   OTEX {steam:.3f}')
    print(f'  evaporator approach [K]   measured {22.48 - T_in:.2f}   OTEX default '
          f'{parameters_and_constants()["T_pinch_WW"]:.2f}')
    print(f'  vacuum system [% gross]   measured 17 (35 kW, four centrifugal stages), '
          f'29 (55 kW, 1996)   OTEX {100 * vacuum:.1f}')


def saga_separator():
    """Saga 30 kW Uehara plant, Ikegami, Yasunaga & Harada (2006), Bull. Soc.
    Sea Water Sci. Jpn 60, 32-38: basic solution of 0.95 NH3 at 2.07 kg/s
    takes 1684 kW in the evaporator (pp. 36-37), entering at 17.3 degC and
    leaving to the separator at about 906 kPa (Figs. 9-10, read to +-0.3 K).
    Vapour over basic flow 0.573 (Table 4, flowmeters to 1 % and 0.1 %);
    lean liquid about 0.86 NH3 (Fig. 7, liquid density to 1 kg/m3). The
    duty rests on a 2.1 K warm-water drop measured to +-0.1 K per sensor:
    +-7 %. The 27.2 degC and 891.9 kPa of p. 36 are the first-turbine inlet."""
    mixture = AmmoniaWaterMixture()
    z, p_separator = 0.95, 9.06
    h_in = mixture.enthalpy_liquid(17.3, 9.4, z)

    def separator(duty_share):
        return mixture.state_at_enthalpy(p_separator, z, h_in + duty_share * 1684.0 / 2.07)

    state = separator(1.0)
    fraction = state['vapor_fraction']
    spread = (separator(1.07)['vapor_fraction'] - separator(0.93)['vapor_fraction']) / 2
    _, x_lean, y_rich = mixture.flash(state['T'], p_separator, z)
    from_compositions = (z - 0.86) / (y_rich - 0.86)
    print('Saga 30 kW Uehara: vapour fraction at the separator')
    print('  measured, flows        0.573 +- 0.01')
    print(f'  measured, compositions {from_compositions:.3f}   (lean liquid 0.86, vapour {y_rich:.4f})')
    print(f'  OTEX, equilibrium      {fraction:.3f} +- {spread:.3f}   '
          f'(at {state["T"]:.1f} degC from the evaporator duty, lean liquid {x_lean:.3f})')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--woa', action='store_true', help='also integrate the WOA23 profile (network)')
    args = parser.parse_args()
    otec1_density_head(args.woa)
    print()
    nelha_open_cycle()
    print()
    saga_separator()


if __name__ == '__main__':
    main()
