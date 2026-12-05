# -*- coding: utf-8 -*-
"""Tests for otex.plant.pipes."""

import numpy as np
import pytest

from otex.config import parameters_and_constants
from otex.economics.costs import capex_opex_lcoe
from otex.plant.pipes import (density_head, friction_factor, pipe_lengths, pressure_drop, pump_power,
                              seawater_density, seawater_pipe_sizing, seawater_viscosity)
from otex.plant.sizing import otec_sizing


@pytest.mark.parametrize('T, mu', [(0.01, 1.7914e-3), (20.0, 1.0016e-3), (40.0, 0.6527e-3)])
def test_fresh_water_viscosity(T, mu):
    """At zero salinity, within 0.1 % of IAPWS 2008."""
    assert seawater_viscosity(T, 0.0) == pytest.approx(mu, rel=1e-3)


def test_salt_raises_the_viscosity():
    """Seawater of 35 g/kg is 6-8 % more viscous than fresh water."""
    T = np.array([5.0, 25.0])
    ratio = seawater_viscosity(T, 35.0) / seawater_viscosity(T, 0.0)
    assert np.all((ratio > 1.06) & (ratio < 1.08))


@pytest.mark.parametrize('Re', [1e5, 1e6, 1e7])
@pytest.mark.parametrize('relative_roughness', [1e-5, 1e-4, 4e-3])
def test_friction_factor_against_colebrook(Re, relative_roughness):
    f = 0.02
    for _ in range(100):
        f = (-2 * np.log10(relative_roughness / 3.7 + 2.51 / (Re * np.sqrt(f))))**-2
    assert friction_factor(Re, relative_roughness) == pytest.approx(f, rel=0.01)


def test_heat_exchanger_loss_at_its_own_velocity():
    """Without pipe length only K_L dynamic pressures at the heat-exchanger velocity remain."""
    for u in (1.0, 2.0):
        drop = pressure_drop(20.0, u, 5.0, 1025.0, 1e-3, 0.0, 100.0, 0.8)
        assert drop == pytest.approx(100.0 * 1025.0 * 0.8**2 / 2 / 1000)


@pytest.mark.parametrize('T, S, rho', [(0.0, 35.0, 1028.1063), (25.0, 35.0, 1023.3431), (4.0, 0.0, 999.9750)])
def test_seawater_density(T, S, rho):
    """UNESCO EOS-80 at one atmosphere."""
    assert seawater_density(T, S) == pytest.approx(rho, abs=1e-3)


class TestDensityHead:

    def test_cold_water_rises_through_a_lighter_ocean(self):
        """About 9 kPa from 1000 m (median of WOA23), less the discharge sinking back from 60 m."""
        inlet = density_head(5.0, 5.0, 27.0, 1000.0, 0.0)
        assert 8.0 < inlet < 11.0
        assert density_head(5.0, 8.0, 27.0, 1000.0, 60.0) == pytest.approx(
            inlet - 9.81 * 60 * (seawater_density(8.0) - seawater_density(27.0)) / 1000)

    def test_surface_water_has_only_its_discharge(self):
        assert density_head(27.0, 27.0, 27.0, 21.6, 60.0) == 0.0
        assert density_head(27.0, 24.0, 27.0, 21.6, 60.0) < 0.0

    def test_no_power_from_a_negative_drop(self):
        inputs = parameters_and_constants()
        assert pump_power(1.0e4, 1024.0, -0.5, inputs) == 0.0


class TestSizing:

    @staticmethod
    def _inputs(**changes):
        # Rough pipes, so that friction can reach the pressure limit
        inputs = parameters_and_constants(p_gross=-100000)
        inputs['roughness_pipe'] = 0.03
        inputs.update(changes)
        return inputs

    def test_fastest_flow_within_the_pressure_limit(self):
        """Either the top velocity, or the velocity whose drop is the limit."""
        inputs = self._inputs()
        m = np.array([2.0e4, 1.5e5, 4.0e5])
        for length in (1000.0, 8000.0):
            pipes = seawater_pipe_sizing(np.full(3, 5.0), m, 1027.0, length, inputs)
            u, drop = np.ravel(pipes['u_pipes']), np.ravel(pipes['p_drop'])
            at_top = u == inputs['u_pipes']
            assert np.all(drop[at_top] < inputs['max_p'])
            np.testing.assert_allclose(drop[~at_top], inputs['max_p'], rtol=1e-9)
            if length == 8000.0:
                assert np.any(~at_top)

    def test_a_longer_pipe_is_wider(self):
        inputs = self._inputs()
        m = np.full(2, 1.5e5)
        short = seawater_pipe_sizing(np.full(2, 5.0), m, 1027.0, np.array([1000.0, 1000.0]), inputs)
        long = seawater_pipe_sizing(np.full(2, 5.0), m, 1027.0, np.array([1000.0, 20000.0]), inputs)
        np.testing.assert_allclose(long['A_pipes'][0], short['A_pipes'][0])
        assert long['A_pipes'][1] > short['A_pipes'][1]
        assert long['p_drop'][1] <= inputs['max_p']

    def test_cheapest_velocity(self):
        """With a cost, the velocity of lowest cost within the limits."""
        inputs = self._inputs()
        m = np.array([1.5e5, 1.5e5, 1.5e5])
        length = np.array([1000.0, 1000.0, 12000.0])
        fastest = seawater_pipe_sizing(np.full(3, 5.0), m, 1027.0, length, inputs)
        target = np.array([1.3, 3.0, 3.0])
        pipes = seawater_pipe_sizing(np.full(3, 5.0), m, 1027.0, length, inputs,
                                     cost=lambda p: (p['u_pipes'] - target)**2)
        u = np.ravel(pipes['u_pipes'])
        assert u[0] == pytest.approx(1.3, rel=1e-4)
        np.testing.assert_allclose(u[1:], np.ravel(fastest['u_pipes'])[1:], rtol=1e-4)
        assert u[2] < inputs['u_pipes'] and np.ravel(pipes['p_drop'])[2] <= inputs['max_p'] * (1 + 1e-9)

    def test_plant_pipes_at_the_lowest_lcoe(self):
        """Slower or faster cold-water pipes do not lower the LCOE of the design."""
        import otex.plant.sizing as sizing

        inputs = parameters_and_constants(p_gross=-20000)
        inputs['dist_shore'] = np.array([20.0])
        inputs['roughness_pipe'] = 0.03
        inputs['length_CW_inlet'], inputs['length_CW'] = 5000.0, 5060.0
        T_WW, T_CW = np.array([27.0, 25.0]), np.array([5.0, 4.0])
        plant = otec_sizing(T_WW, T_CW, 3.0, 3.0, inputs, 'low_cost')
        best = np.ravel(capex_opex_lcoe(plant, inputs, 'low_cost')[3])
        u_CW = np.ravel(plant['u_pipes_CW'])
        assert np.all(u_CW < inputs['u_pipes'])

        original = sizing.seawater_pipe_sizing
        for factor in (0.98, 1.02):
            def at_velocity(T, m, rho, length, inputs, head=0.0, cost=None):
                if cost is None or rho != inputs['rho_CW']:
                    return original(T, m, rho, length, inputs, head, cost)
                return original(T, m, rho, length, inputs, head,
                                cost=lambda p: (p['u_pipes'] - factor * u_CW)**2)
            sizing.seawater_pipe_sizing = at_velocity
            try:
                other = otec_sizing(T_WW, T_CW, 3.0, 3.0, inputs, 'low_cost')
            finally:
                sizing.seawater_pipe_sizing = original
            np.testing.assert_allclose(np.ravel(other['u_pipes_CW']), factor * u_CW, rtol=1e-3)
            assert np.all(np.ravel(capex_opex_lcoe(other, inputs, 'low_cost')[3]) > best)


class TestOnshore:

    @staticmethod
    def _plant(installation_type, dist_shore):
        inputs = parameters_and_constants(p_gross=-50000, installation_type=installation_type)
        inputs['dist_shore'] = np.array(dist_shore, dtype=np.float64)
        plant = otec_sizing(np.full(len(dist_shore), 27.0), np.full(len(dist_shore), 5.0), 3.0, 3.0,
                            inputs, 'low_cost')
        _, _, _, lcoe = capex_opex_lcoe(plant, inputs, 'low_cost')
        return inputs, plant, np.ravel(lcoe)

    def test_cold_water_pipe_runs_along_the_seabed_to_the_site(self):
        inputs = parameters_and_constants(installation_type='onshore')
        inputs['dist_shore'] = np.array([[0.0, 3.0]])
        length_WW, length_CW = pipe_lengths(inputs)
        assert length_WW == inputs['length_WW']
        depth = inputs['length_CW_inlet']
        np.testing.assert_allclose(length_CW, inputs['length_CW'] - depth + np.hypot([0.0, 3000.0], depth))

    def test_offshore_pipes_do_not_depend_on_the_distance(self):
        inputs = parameters_and_constants(installation_type='offshore')
        inputs['dist_shore'] = np.array([30.0])
        assert pipe_lengths(inputs) == (inputs['length_WW'], inputs['length_CW'])

    def test_needs_the_distance(self):
        inputs = parameters_and_constants(installation_type='onshore')
        with pytest.raises(ValueError, match='dist_shore'):
            pipe_lengths(inputs)

    def test_farther_sites_need_more_pipe_and_pumping(self):
        _, offshore, lcoe_offshore = self._plant('offshore', [0.5, 3.0, 10.0])
        _, onshore, lcoe_onshore = self._plant('onshore', [0.5, 3.0, 10.0])
        mass = np.ravel(onshore['m_pipes_CW'])
        pumping = np.ravel(onshore['p_pump_CW_nom'])
        assert np.all(np.diff(mass) > 0) and np.all(mass > np.ravel(offshore['m_pipes_CW']))
        assert np.all(np.diff(pumping) >= 0)
        assert np.all(np.diff(lcoe_onshore) > 0)
        # Next to a steep coast the platform costs more than the pipe and the intake works.
        assert lcoe_onshore[0] < lcoe_offshore[0]
        assert lcoe_onshore[-1] > lcoe_offshore[-1]

    def test_operation_pumps_through_the_same_pipe(self):
        from otex.plant.operation import otec_operation

        inputs, plant, _ = self._plant('onshore', [4.0])
        inputs['eff_trans'] = np.array([1.0])
        plant['CAPEX'], plant['OPEX'] = capex_opex_lcoe(plant, inputs, 'low_cost')[1:3]
        op = otec_operation(plant, np.full((2, 1), 27.0), np.full((2, 1), 5.0), inputs)
        np.testing.assert_allclose(np.asarray(op['p_pump_CW'])[0], np.ravel(plant['p_pump_CW_nom']), rtol=1e-9)
