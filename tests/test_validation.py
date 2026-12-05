# -*- coding: utf-8 -*-
"""OTEX against measurements (docs/validation.md, scripts/validation_cases.py)."""

import numpy as np
import pytest

from otex.core.cycles import RankineOpenCycle
from otex.core.fluids import water_saturation_temperature
from otex.core.mixtures import AmmoniaWaterMixture
from otex.plant.pipes import G, density_head, seawater_density


def test_otec1_sump_level_with_no_flow():
    """OTEC-1 (Hoshide et al. 1983, pp. 17 and 122): the cold-water sump stood
    3 ft below the sea with no flow, intake at 2200 ft, seawater at 77.5 /
    41.8 degF. Within the reading (0.5 ft) and the scatter of the warm-layer
    table (2.4 kPa)."""
    T_warm, T_cold = (77.5 - 32) / 1.8, (41.8 - 32) / 1.8
    head = density_head(T_cold, T_cold, T_warm, 2200 * 0.3048, 0.0)
    level = 1000 * head / (seawater_density(T_cold) * G)
    tolerance = np.hypot(0.5 * 0.3048, 2400 / (seawater_density(T_cold) * G))
    assert level == pytest.approx(3 * 0.3048, abs=tolerance)


def test_nelha_flash_and_expansion():
    """NELHA 210 kW open cycle (Vega 1997): 80.6 kJ/kg between the measured
    turbine pressures (+-5 Pa) and 3.41 kg/s of steam (+-1.6 %) from 8419 gpm
    of warm water cooled from 26.33 to 22.48 degC."""
    T_in, T_out = water_saturation_temperature(np.array([2512.0, 1362.0]) / 1e5)
    states = RankineOpenCycle().calculate_cycle_states(
        T_in, T_out, np.nan, np.nan, {'eff_isen_turb': 1.0, 'eff_isen_pump': 1.0})
    assert np.ravel(states['h_3'] - states['h_4'])[0] == pytest.approx(80.6, abs=0.7)
    m_warm = 8419 * 6.309e-5 * seawater_density(26.33)
    steam = m_warm * 4.0 * (26.33 - 22.48) / np.ravel(states['h_3'] - states['h_1'])[0]
    assert steam == pytest.approx(3.41, rel=0.016)


def test_saga_separator_at_the_evaporator_duty():
    """Saga 30 kW Uehara plant (Ikegami et al. 2006): 0.95 NH3 at 2.07 kg/s
    takes 1684 kW (+-7 %) from 17.3 degC to the separator at 906 kPa. The
    vapour fraction from the lean-liquid composition (0.644) lies within the
    equilibrium band; the flowmeters (0.573) fall below it."""
    mixture = AmmoniaWaterMixture()
    h_in = mixture.enthalpy_liquid(17.3, 9.4, 0.95)
    fractions = [mixture.state_at_enthalpy(9.06, 0.95, h_in + share * 1684.0 / 2.07)['vapor_fraction']
                 for share in (0.93, 1.07)]
    assert fractions[0] < 0.644 < fractions[1]
    assert 0.573 + 0.01 < fractions[0]
