# -*- coding: utf-8 -*-
"""
Tests for otex.plant module.
"""

import warnings

import numpy as np
import pytest


class TestPlantComponents:
    """Tests for plant component calculations."""

    def test_imports(self):
        """Plant modules should be importable."""
        from otex.plant import components
        from otex.plant import sizing
        from otex.plant import operation
        from otex.plant import utils

    def test_components_module_functions(self):
        """Components module should have expected functions."""
        from otex.plant import components

        # Check for common component-related functions
        module_contents = dir(components)
        assert len(module_contents) > 0


class TestPlantSizing:
    """Tests for plant sizing calculations."""

    def test_sizing_module_exists(self):
        """Sizing module should exist."""
        from otex.plant import sizing
        assert sizing is not None

    @staticmethod
    def _size(inputs):
        from otex.plant.sizing import otec_sizing
        return otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0,
                           inputs, 'low_cost')

    @pytest.mark.parametrize('p_gross', [-50000, -100000])
    def test_default_inputs_give_nonzero_net_power(self, p_gross):
        """Sizing straight from parameters_and_constants() must not zero p_net.

        Regression: the transmission-efficiency placeholder used to be 0.0,
        so a plant sized before ``eff_trans`` was assigned reported
        net power = 0 and parasitic load = gross power.
        """
        from otex.config import parameters_and_constants
        inputs = parameters_and_constants(p_gross=p_gross)
        plant = self._size(inputs)

        gross_el = -p_gross * inputs['eff_turb_el'] * inputs['eff_turb_mech']
        expected = gross_el - plant['p_pump_total_nom'][0]
        assert -plant['p_net_nom'][0] == pytest.approx(expected)
        assert 0 < -plant['p_net_nom'][0] < -p_gross
        assert plant['eff_net_nom'][0] > 0

    def test_net_power_scales_with_transmission_efficiency(self):
        """eff_trans set before sizing scales p_net and nothing else."""
        from otex.config import parameters_and_constants
        inputs = parameters_and_constants(p_gross=-50000)
        at_plant = self._size(inputs)

        inputs['eff_trans'] = 0.9
        delivered = self._size(inputs)

        assert delivered['p_net_nom'][0] == pytest.approx(
            0.9 * at_plant['p_net_nom'][0])
        assert delivered['p_pump_total_nom'][0] == pytest.approx(
            at_plant['p_pump_total_nom'][0])

    @pytest.mark.parametrize(
        'cycle_type', ['rankine_closed', 'rankine_hybrid', 'rankine_open'])
    def test_single_site_outputs_are_arrays(self, cycle_type):
        """Every per-site output of a one-site sizing is indexable with [0].

        Regression: with CoolProp fluids a size-1 temperature array came
        back as a Python float, so ``plant['m_WW_nom'][0]`` raised
        ``TypeError`` in the quickstart notebook.
        """
        from otex.config import parameters_and_constants
        inputs = parameters_and_constants(p_gross=-50000, cycle_type=cycle_type)
        plant = self._size(inputs)

        passthrough = {'del_T_WW', 'del_T_CW'}  # returned exactly as given
        scalars = [k for k, v in plant.items()
                   if k not in passthrough and np.ndim(v) == 0]
        assert scalars == []
        assert plant['m_WW_nom'][0] > 0
        assert plant['m_CW_nom'][0] > 0

    @pytest.mark.parametrize('cycle_type', [
        'rankine_closed', 'rankine_open', 'kalina'])
    @pytest.mark.parametrize('as_input', [
        float, np.float64, np.array, lambda t: [t], lambda t: (t,)],
        ids=['float', 'np.float64', '0-d array', 'list', 'tuple'])
    def test_scalar_and_sequence_temperatures(self, cycle_type, as_input):
        """Scalars, 0-d arrays, lists and tuples size the same plant.

        Scalars must keep working (they did before the pipe work arrays
        followed the input shape); lists and tuples used to raise
        ``TypeError`` on the first subtraction.
        """
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        def size(T_warm, T_cold):
            inputs = parameters_and_constants(p_gross=-50000,
                                              cycle_type=cycle_type)
            return otec_sizing(T_warm, T_cold, 3.0, 3.0, inputs, 'low_cost')

        reference = size(np.array([28.0]), np.array([5.0]))
        plant = size(as_input(28.0), as_input(5.0))

        for key in ('p_net_nom', 'A_evap', 'A_cond', 'm_WW_nom', 'm_CW_nom',
                    'p_pump_total_nom', 'd_pipes_CW'):
            np.testing.assert_allclose(np.ravel(plant[key]),
                                       np.ravel(reference[key]),
                                       rtol=1e-12, err_msg=key)

    @pytest.mark.parametrize('p_gross', [50000, 0])
    def test_non_negative_gross_power_is_rejected(self, p_gross):
        """A positive or zero p_gross raises instead of sizing nonsense.

        Regression: it used to return negative heat-exchanger areas and
        flows with a NaN net power, and no error.
        """
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=p_gross)
        with pytest.raises(ValueError, match='p_gross must be negative'):
            otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0,
                        inputs, 'low_cost')

    @pytest.mark.parametrize('cycle_type', [
        'rankine_closed', 'rankine_hybrid', 'rankine_open', 'kalina', 'uehara'])
    @pytest.mark.parametrize('shape', [(1, 1), (1, 3), (2, 3)])
    def test_2d_inputs_match_1d(self, cycle_type, shape):
        """2-D temperature arrays size the same plants as their 1-D ravel.

        Regression: Kalina / Uehara raised ``TypeError`` for a (1, 1) input
        and the closed Rankine cycles raised ``IndexError`` for (1, n),
        because the mixture entropy and the seawater-pipe sizing assumed
        flat arrays.
        """
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        n = shape[0] * shape[1]
        T_WW = np.array([28.0, 27.0, 29.0, 28.5, 26.0, 30.0])[:n]
        T_CW = np.array([5.0, 5.0, 4.5, 5.5, 4.0, 6.0])[:n]

        def size(T_warm, T_cold):
            inputs = parameters_and_constants(p_gross=-50000,
                                              cycle_type=cycle_type)
            return otec_sizing(T_warm, T_cold, 3.0, 3.0, inputs, 'low_cost')

        flat = size(T_WW.copy(), T_CW.copy())
        grid = size(T_WW.reshape(shape).copy(), T_CW.reshape(shape).copy())

        for key, value in grid.items():
            if key in ('del_T_WW', 'del_T_CW'):
                continue
            assert np.shape(value) == shape, key
            np.testing.assert_allclose(np.ravel(value), np.ravel(flat[key]),
                                       rtol=1e-12, err_msg=key)


class TestKalinaSolutionPump:
    """The Kalina pump moves the basic solution, not just the turbine vapour."""

    @pytest.mark.parametrize('split_ratio', [0.30, 0.50, 0.70])
    def test_pump_power_uses_basic_solution_flow(self, split_ratio):
        """Regression: sizing multiplied the pump head by the turbine
        (rich-vapour) flow, under-counting the pump power by 1/f."""
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=-50000, cycle_type='kalina')
        inputs['kalina_split_ratio'] = split_ratio
        plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0,
                            inputs, 'low_cost')

        cycle = inputs['thermodynamic_cycle']
        states = cycle.calculate_cycle_states(
            plant['T_evap_nom'], plant['T_cond_nom'], np.nan, np.nan, inputs)
        flows = cycle.calculate_mass_flow(inputs['p_gross'], states)

        # sizing keeps m_NH3 as the turbine flow
        np.testing.assert_allclose(plant['m_NH3_nom'], flows['m_rich'])
        expected = flows['m_basic'] * (states['h_3'] - states['h_2'])
        np.testing.assert_allclose(plant['p_pump_NH3_nom'] * inputs['eff_pump_NH3_mech'], expected)
        np.testing.assert_allclose(
            plant['p_pump_NH3_nom'],
            cycle.calculate_pump_power(flows, states, inputs))

    def test_other_cycles_pump_the_turbine_flow(self):
        from otex.plant.utils import working_fluid_pump_flow, working_fluid_pump_power

        m = np.array([10.0, 20.0])
        np.testing.assert_array_equal(
            working_fluid_pump_flow(m, {'cycle_type': 'rankine_hybrid'}), m)
        np.testing.assert_array_equal(working_fluid_pump_flow(m, {}), m)
        np.testing.assert_allclose(
            working_fluid_pump_flow(
                m, {'cycle_type': 'kalina', 'split_ratio': 0.25}), m / 0.25)
        np.testing.assert_allclose(
            working_fluid_pump_power(m, {'h_1': 100.0, 'h_2': 101.5}), 1.5 * m)
        np.testing.assert_allclose(
            working_fluid_pump_power(
                m, {'cycle_type': 'uehara', 'split_ratio': 0.25, 'w_pump_basic': 0.8}),
            0.8 * m / 0.25)


class TestKalinaOptimizer:
    """The design optimiser minimises the design LCOE and stays at
    pressures the absorber can hold."""

    # One point per axis except the split ratio: fast, still a search.
    GRIDS = dict(x_basic_grid=(0.95,), f_grid=(0.5, 0.7),
                 del_T_WW_grid=(3.0,), del_T_CW_grid=(3.0,),
                 pinch_evap_grid=(1.0,), pinch_cond_grid=(1.0,))

    @staticmethod
    def _inputs(cycle_type='kalina', dist_shore=20.0):
        from otex.config import parameters_and_constants
        inputs = parameters_and_constants(p_gross=-50000, cycle_type=cycle_type)
        if dist_shore is not None:
            inputs['dist_shore'] = np.array([dist_shore])
        return inputs

    def test_default_search_keeps_the_bubble_pressure(self):
        """Regression: the default search went down to half the bubble
        pressure of the basic solution at T_cond, where the absorber would
        need to be far colder than the cold seawater, and reported a net
        efficiency above the Carnot limit."""
        from otex.plant.kalina_optimizer import optimize_kalina_design

        result = optimize_kalina_design(T_WW=28.0, T_CW=5.0,
                                        inputs=self._inputs(), **self.GRIDS)
        assert result['p_cond_frac'] == 1.0

        plant = result['plant']
        mixture = self._inputs()['thermodynamic_cycle'].mixture
        bubble = mixture.saturation_pressure(
            float(plant['T_cond_nom'][0]), result['x_basic'])
        assert plant['p_cond_nom'][0] == pytest.approx(bubble)
        assert plant['pinch_cond_nom'][0] >= 1.0 - 1e-9

    @pytest.mark.parametrize('grid', [(0.5, 1.0), (0.99,)])
    def test_pressure_below_bubble_is_rejected(self, grid):
        from otex.plant.kalina_optimizer import optimize_kalina_design

        with pytest.raises(ValueError, match='p_cond_frac_grid values must be >= 1.0'):
            optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                   p_cond_frac_grid=grid, **self.GRIDS)

    def test_higher_back_pressure_is_still_allowed(self):
        from otex.plant.kalina_optimizer import optimize_kalina_design

        result = optimize_kalina_design(
            T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
            p_cond_frac_grid=(1.0, 1.1), refine=False, **self.GRIDS)
        # A higher back pressure only costs turbine work.
        assert result['p_cond_frac'] == 1.0
        assert result['P_net_kW'] > 0

    def test_search_finds_the_cheapest_design(self):
        """The optimum of a grid costs no more than each of its points
        sized alone, and reports the LCOE of the plant it returns."""
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.kalina_optimizer import optimize_kalina_design
        from otex.plant.sizing import otec_sizing

        result = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                        refine=False, **self.GRIDS)
        assert result['objective'] == 'lcoe'
        for f in self.GRIDS['f_grid']:
            inputs = {**self._inputs(), 'kalina_split_ratio': f}
            plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')
            lcoe = float(np.ravel(capex_opex_lcoe(plant, inputs, 'low_cost')[3])[0])
            assert result['LCOE'] <= lcoe + 1e-9
        inputs = {**self._inputs(), 'kalina_split_ratio': result['f']}
        lcoe = capex_opex_lcoe(result['plant'], inputs, 'low_cost')[3]
        assert result['LCOE'] == pytest.approx(float(np.ravel(lcoe)[0]))
        assert result['P_net_kW'] == pytest.approx(-float(result['plant']['p_net_nom'][0]))

    def test_cost_weighs_the_pinch_against_the_power(self):
        """Regression: the optimiser maximised net power with no cost, so
        it always took the smallest pinch, whose exchangers cost more than
        the power they add."""
        from otex.plant.kalina_optimizer import optimize_kalina_design

        grids = {**self.GRIDS, 'f_grid': (0.7,),
                 'pinch_evap_grid': (0.5, 1.0, 2.0), 'pinch_cond_grid': (0.5, 1.0, 2.0)}
        cheapest = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                          refine=False, **grids)
        strongest = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                           objective='p_net', refine=False, **grids)
        assert (strongest['pinch_evap_K'], strongest['pinch_cond_K']) == (0.5, 0.5)
        assert (cheapest['pinch_evap_K'], cheapest['pinch_cond_K']) != (0.5, 0.5)
        assert cheapest['LCOE'] < strongest['LCOE']
        assert cheapest['P_net_kW'] < strongest['P_net_kW']

    def test_distance_to_shore(self):
        """The LCOE needs the distance to shore (cable cost): from the
        argument or from the inputs, never assumed."""
        from otex.plant.kalina_optimizer import optimize_kalina_design

        bare = self._inputs(dist_shore=None)
        with pytest.raises(ValueError, match='distance to shore'):
            optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=bare, refine=False,
                                   **self.GRIDS)
        # Net power alone does not need it.
        result = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=bare, objective='p_net',
                                        refine=False, **self.GRIDS)
        assert result['P_net_kW'] > 0 and np.isnan(result['LCOE'])
        # The argument and the inputs key give the same design.
        by_argument = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=bare,
                                             dist_shore=20.0, refine=False, **self.GRIDS)
        by_inputs = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                           refine=False, **self.GRIDS)
        assert by_argument['LCOE'] == pytest.approx(by_inputs['LCOE'], rel=1e-12)
        far = optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=bare,
                                     dist_shore=100.0, refine=False, **self.GRIDS)
        assert far['LCOE'] > by_argument['LCOE']
        with pytest.raises(ValueError, match='one site'):
            optimize_kalina_design(T_WW=28.0, T_CW=5.0,
                                   inputs={**bare, 'dist_shore': np.array([[10.0, 20.0]])},
                                   refine=False, **self.GRIDS)

    def test_unknown_objective_is_rejected(self):
        from otex.plant.kalina_optimizer import optimize_kalina_design

        with pytest.raises(ValueError, match='objective'):
            optimize_kalina_design(T_WW=28.0, T_CW=5.0, inputs=self._inputs(),
                                   objective='efficiency', **self.GRIDS)

    def test_uehara_search_varies_its_own_split_ratio_and_extraction(self):
        """Regression: the search always wrote ``kalina_split_ratio``, which
        the Uehara cycle does not read, so every split ratio of the grid
        sized the same plant."""
        from otex.core.cycles import UeharaCycle
        from otex.plant.kalina_optimizer import optimize_kalina_design

        inputs = self._inputs('uehara')
        results = {
            (f, phi): optimize_kalina_design(
                T_WW=28.0, T_CW=5.0, inputs=inputs, cycle_class=UeharaCycle,
                refine=False, extraction_grid=(phi,), **{**self.GRIDS, 'f_grid': (f,)})
            for f in (0.30, 0.70) for phi in (0.1, 0.5)
        }
        for (f, phi), result in results.items():
            assert result['f'] == f and result['extraction'] == phi
            plant = result['plant']
            assert plant['split_ratio_nom'][0] == pytest.approx(f, abs=1e-9)
            assert plant['extraction_ratio_nom'][0] > 0
        assert results[(0.70, 0.1)]['P_net_kW'] > results[(0.30, 0.1)]['P_net_kW'] + 500
        assert results[(0.70, 0.1)]['P_net_kW'] != results[(0.70, 0.5)]['P_net_kW']


class TestMixtureCyclePlant:
    """Kalina and Uehara plants are sized from their own cycle states."""

    @staticmethod
    def _size(cycle_type, **overrides):
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=-50000, cycle_type=cycle_type)
        inputs.update(overrides)
        plant = otec_sizing(np.array([28.0, 26.0]), np.array([5.0, 6.0]), 3.0, 3.0,
                            inputs, 'low_cost')
        return inputs, plant

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_plant_matches_the_cycle(self, cycle_type):
        """Regression: sizing took the Uehara turbine work from the first
        stage only (41 % more working fluid than its cycle needs, with the
        heat duties and exchanger areas to match) and left the lean liquid
        out of the absorber duty of both cycles."""
        inputs, plant = self._size(cycle_type)
        cycle = inputs['thermodynamic_cycle']
        states = cycle.calculate_cycle_states(
            plant['T_evap_nom'], plant['T_cond_nom'], np.nan, np.nan, inputs)
        flows = cycle.calculate_mass_flow(inputs['p_gross'], states)
        Q_evap, Q_cond, _ = cycle.calculate_heat_transfer(flows, states)

        np.testing.assert_allclose(plant['m_NH3_nom'], flows['m_rich'])
        np.testing.assert_allclose(plant['Q_evap_nom'], Q_evap)
        np.testing.assert_allclose(plant['Q_cond_nom'], -Q_cond)
        np.testing.assert_allclose(plant['p_evap_nom'], states['p_evap'])
        np.testing.assert_allclose(plant['p_cond_nom'], states['p_cond'])
        np.testing.assert_allclose(
            plant['p_pump_NH3_nom'],
            cycle.calculate_pump_power(flows, states, inputs))

    @pytest.mark.parametrize('cycle_type', [
        'kalina', 'uehara', 'rankine_closed', 'rankine_hybrid'])
    def test_first_law(self, cycle_type):
        """Heat from the warm water + pump work = gross power + heat to the
        cold water. The Kalina plant missed it by 5 MW of its 50 MW."""
        inputs, plant = self._size(cycle_type)
        residual = (plant['Q_evap_nom'] + plant['Q_cond_nom']
                    + plant['p_pump_NH3_nom'] * inputs['eff_pump_NH3_mech'] + inputs['p_gross'])
        np.testing.assert_allclose(residual, 0.0, atol=1e-6 * abs(inputs['p_gross']))

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_default_plant_delivers_power(self, cycle_type):
        """Below the Carnot limit of the seawater temperatures, above zero."""
        inputs, plant = self._size(cycle_type)
        assert np.all(plant['p_net_nom'] < -15000)
        assert np.all(plant['p_net_nom'] > inputs['p_gross'])
        carnot = 1 - (np.array([5.0, 6.0]) + 273.15) / (np.array([28.0, 26.0]) + 273.15)
        assert np.all(-inputs['p_gross'] / plant['Q_evap_nom'] < carnot)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_pinch_along_the_exchangers(self, cycle_type):
        """The design keeps the pinch everywhere along both exchangers and
        stops within a step of the 0.1 K grid from it."""
        inputs, plant = self._size(cycle_type)
        for key, target in (('pinch_evap_nom', inputs['T_pinch_WW']),
                            ('pinch_cond_nom', inputs['T_pinch_CW'])):
            assert np.all(plant[key] >= target - 1e-9), key
            assert np.all(plant[key] < target + 0.25), key

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_glide_credit(self, cycle_type):
        """With the glide matched to the seawater, the separator runs warmer
        than an isothermal evaporator can (T_WW_in - dT_WW - pinch) and
        the condenser outlet colder than an isothermal condenser."""
        inputs, plant = self._size(cycle_type)
        T_WW, T_CW = np.array([28.0, 26.0]), np.array([5.0, 6.0])
        assert np.all(plant['T_evap_nom'] > T_WW - 3.0 - inputs['T_pinch_WW'] + 1.0)
        assert np.all(plant['T_cond_nom'] < T_CW + 3.0 + inputs['T_pinch_CW'] - 1.0)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_areas_follow_the_profiles(self, cycle_type):
        """The areas are the integral of dQ / (U dT) along both profiles,
        here summed over 20000 slices of each exchanger. An isothermal
        evaporator at the separator temperature could not run at all: the
        warm seawater leaves colder than that."""
        inputs, plant = self._size(cycle_type)
        cycle = inputs['thermodynamic_cycle']
        states = cycle.calculate_cycle_states(
            plant['T_evap_nom'], plant['T_cond_nom'], np.nan, np.nan, inputs)
        T_WW, T_CW = np.array([28.0, 26.0]), np.array([5.0, 6.0])
        x = (np.arange(20000) + 0.5) / 20000

        for site in range(2):
            T_fluid = np.interp(x, states['evap_q'][site], states['evap_T'][site])
            dT = T_WW[site] - 3.0 * (1.0 - x) - T_fluid
            A_evap = plant['Q_evap_nom'][site] / inputs['U_evap'] * np.mean(1.0 / dT)
            assert plant['A_evap'][site] == pytest.approx(A_evap, rel=1e-6)

            T_fluid = np.interp(x, states['cond_q'][site], states['cond_T'][site])
            dT = T_fluid - (T_CW[site] + 3.0 * x)
            A_cond = -plant['Q_cond_nom'][site] / inputs['U_cond'] * np.mean(1.0 / dT)
            assert plant['A_cond'][site] == pytest.approx(A_cond, rel=1e-6)

        assert np.all(plant['T_evap_nom'] > T_WW - 3.0)
        assert np.all(plant['T_cond_nom'] < T_CW + 3.0)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_operation_at_design_temperatures_is_the_design_point(self, cycle_type):
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.operation import otec_operation

        inputs, plant = self._size(
            cycle_type, dist_shore=np.full((1, 2), 20.0), eff_trans=np.full((1, 2), 0.97))
        _, plant['CAPEX'], plant['OPEX'], plant['LCOE_nom'] = capex_opex_lcoe(
            plant, inputs, 'low_cost')
        T_WW = np.tile([28.0, 26.0], (3, 1))
        T_CW = np.tile([5.0, 6.0], (3, 1))

        operation = otec_operation(plant, T_WW, T_CW, inputs)

        for key in ('p_net', 'Q_evap', 'Q_cond'):
            np.testing.assert_allclose(
                operation[key], np.tile(np.ravel(plant[key + '_nom']), (3, 1)),
                rtol=1e-8, err_msg=key)


class TestDesignPressureOverrides:
    """``p_cond_design`` / ``p_evap_design`` only where the pinch holds."""

    @staticmethod
    def _size(cycle_type='kalina', **overrides):
        return TestMixtureCyclePlant._size(cycle_type, **overrides)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_condenser_pressure_below_the_pinch_is_rejected(self, cycle_type):
        """Regression: any pressure was accepted, and the absorber outlet
        was then "liquid" at a temperature below the cold seawater."""
        _, base = self._size(cycle_type)
        pressure = base['p_cond_nom']

        with pytest.raises(ValueError, match="p_cond_design.*pinch.*condenser"):
            self._size(cycle_type, p_cond_design=0.97 * pressure)
        with pytest.raises(ValueError, match="p_cond_design"):
            # one pressure for both sites: too low for the warmer condenser
            self._size(cycle_type, p_cond_design=float(pressure.min()))

    def test_higher_condenser_pressure_costs_turbine_work(self):
        """The condenser outlet is the bubble point of the higher pressure:
        warmer, with a larger pinch and less turbine work."""
        _, base = self._size()
        _, plant = self._size(p_cond_design=1.05 * base['p_cond_nom'])

        np.testing.assert_allclose(plant['p_cond_nom'], 1.05 * base['p_cond_nom'])
        assert np.all(plant['T_cond_nom'] > base['T_cond_nom'])
        assert np.all(plant['pinch_cond_nom'] > base['pinch_cond_nom'])
        assert np.all(plant['p_net_nom'] > base['p_net_nom'])      # less output
        assert np.all(plant['m_NH3_nom'] > base['m_NH3_nom'])

    def test_evaporator_pressure_sets_the_separator(self):
        """A lower evaporator pressure at the design split ratio: a colder
        separator, a larger evaporator pinch and less turbine work."""
        inputs, base = self._size()
        _, plant = self._size(p_evap_design=base['p_evap_nom'] - 0.3)

        cycle = inputs['thermodynamic_cycle']
        np.testing.assert_allclose(plant['p_evap_nom'], base['p_evap_nom'] - 0.3)
        np.testing.assert_allclose(plant['split_ratio_nom'], cycle.split_ratio(inputs))
        assert np.all(plant['T_evap_nom'] < base['T_evap_nom'])
        assert np.all(plant['pinch_evap_nom'] > base['pinch_evap_nom'])
        assert np.all(plant['p_net_nom'] > base['p_net_nom'])

    def test_evaporator_pressure_above_the_pinch_is_rejected(self):
        with pytest.raises(ValueError, match="p_evap_design.*pinch.*evaporator"):
            self._size(p_evap_design=12.0)

    def test_pure_fluid_cycles_ignore_the_overrides(self):
        _, base = self._size('rankine_closed')
        _, plant = self._size('rankine_closed', p_cond_design=1.0, p_evap_design=30.0)
        for key in ('p_evap_nom', 'p_cond_nom', 'p_net_nom'):
            np.testing.assert_array_equal(plant[key], base[key])


class TestOffDesignRegulation:
    """Operation keeps the design exchangers: the working fluid is regulated
    first, then the seawater flows that fit the areas."""

    T_WW_DESIGN, T_CW_DESIGN = np.array([28.0, 26.0]), np.array([5.0, 6.0])

    @classmethod
    def _plant(cls, cycle_type, **overrides):
        from otex.economics.costs import capex_opex_lcoe

        inputs, plant = TestMixtureCyclePlant._size(
            cycle_type, dist_shore=np.full((1, 2), 20.0), eff_trans=np.full((1, 2), 0.97),
            **overrides)
        _, plant['CAPEX'], plant['OPEX'], plant['LCOE_nom'] = capex_opex_lcoe(
            plant, inputs, 'low_cost')
        return inputs, plant

    @classmethod
    def _operate(cls, cycle_type, T_WW, T_CW, **overrides):
        from otex.plant.operation import otec_operation

        inputs, plant = cls._plant(cycle_type, **overrides)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            return inputs, plant, otec_operation(plant, T_WW, T_CW, inputs)

    @classmethod
    def _random_year(cls, n=60, seed=3):
        rng = np.random.default_rng(seed)
        T_WW = cls.T_WW_DESIGN + rng.uniform(-3.0, 1.5, (n, 2))
        T_CW = cls.T_CW_DESIGN + rng.uniform(-0.5, 1.5, (n, 2))
        return T_WW, T_CW

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara', 'rankine_closed', 'rankine_hybrid'])
    def test_first_law_every_hour(self, cycle_type):
        inputs, _, op = self._operate(cycle_type, *self._random_year())
        residual = op['Q_evap'] + op['Q_cond'] + op['p_gross'] + op['p_pump_NH3'] * inputs['eff_pump_NH3_mech']
        np.testing.assert_allclose(residual, 0.0, atol=1e-6 * abs(inputs['p_gross']))

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara', 'rankine_closed'])
    def test_flows_and_output_stay_within_the_design(self, cycle_type):
        """The seawater pumps run at most at their design flow and the
        turbine at most at its design flow."""
        inputs, plant, op = self._operate(cycle_type, *self._random_year())
        assert np.all(op['m_WW'] <= plant['m_WW_nom'] * (1 + 1e-9))
        assert np.all(op['m_CW'] <= plant['m_CW_nom'] * (1 + 1e-9))
        assert np.all(op['m_NH3'] <= plant['m_NH3_nom'] * (1 + 1e-9))
        assert np.all(op['p_gross'] >= inputs['p_gross'] * (1 + 1e-9))
        # Exchangers transfer what their seawater gives up.
        np.testing.assert_allclose(
            op['Q_evap'], op['m_WW'] * inputs['cp_water'] * (self._random_year()[0] - op['T_WW_out']),
            rtol=1e-9, atol=1e-6)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'rankine_closed'])
    def test_sites_are_regulated_independently(self, cycle_type):
        """Regression: with several sites the flows solved for the hours
        that need less seawater were written into a temporary copy, and
        every site ran its pumps at the design flow when the water was
        warmer than at design. One site at a time showed nothing."""
        from otex.plant.operation import otec_operation

        T_WW, T_CW = self._random_year(n=40)
        T_WW = T_WW + 1.0
        inputs, plant, together = self._operate(cycle_type, T_WW, T_CW)
        for site in range(2):
            alone_plant = {key: (np.asarray(value)[..., site:site + 1] if np.ndim(value) else value)
                           for key, value in plant.items()}
            alone_inputs = {**inputs, 'eff_trans': np.asarray(inputs['eff_trans'])[..., site:site + 1]}
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                alone = otec_operation(alone_plant, T_WW[:, site:site + 1], T_CW[:, site:site + 1],
                                       alone_inputs)
            for key in ('p_net', 'm_WW', 'm_CW', 'm_NH3', 'Q_evap', 'Q_cond'):
                np.testing.assert_allclose(together[key][:, site], alone[key][:, 0], rtol=1e-10,
                                           err_msg=key)
        # Warmer water than at design: less warm seawater is pumped.
        warm = T_WW > np.ravel(plant['T_WW_in_nom']) + 0.5
        assert np.any(warm)
        assert np.all(together['m_WW'][warm] < np.broadcast_to(plant['m_WW_nom'], T_WW.shape)[warm])

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara', 'rankine_closed'])
    def test_colder_warm_water_gives_less_power(self, cycle_type):
        T_WW = self.T_WW_DESIGN + np.linspace(-4.0, 0.0, 9)[:, None]
        T_CW = np.tile(self.T_CW_DESIGN, (9, 1))
        _, plant, op = self._operate(cycle_type, T_WW, T_CW)
        output = -op['p_net']
        assert np.all(np.diff(output, axis=0) >= -1e-6 * np.abs(output[1:]))
        assert np.all(output[0] < 0.75 * output[-1])
        np.testing.assert_allclose(op['p_net'][-1], np.ravel(plant['p_net_nom']), rtol=1e-8)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'rankine_closed'])
    def test_stopped_hours_count_as_zero(self, cycle_type):
        """Regression: an hour without net output was NaN, which the mean
        of the LCOE skipped, as if the plant had not existed then."""
        T_WW = np.tile(self.T_WW_DESIGN, (4, 1))
        T_CW = np.tile(self.T_CW_DESIGN, (4, 1))
        T_WW[1] = 12.0          # far too cold to run
        T_WW[2, 0] = np.nan     # no data
        _, _, op = self._operate(cycle_type, T_WW, T_CW)

        for key in ('p_net', 'p_gross', 'p_pump_total', 'm_WW', 'm_CW', 'm_NH3', 'Q_evap', 'Q_cond'):
            np.testing.assert_array_equal(op[key][1], 0.0, err_msg=key)
        np.testing.assert_array_equal(op['T_WW_out'][1], T_WW[1])
        np.testing.assert_array_equal(op['T_CW_out'][1], T_CW[1])
        assert np.isnan(op['p_net'][2, 0]) and op['p_net'][2, 1] < 0

        _, _, running = self._operate(cycle_type, np.tile(self.T_WW_DESIGN, (4, 1)), T_CW)
        assert np.all(op['LCOE'] > running['LCOE'])

    def test_hybrid_runs_its_flash_turbine_off_design(self):
        """Regression: operation left out the hybrid's steam turbine, which
        sizing counts."""
        T_WW, T_CW = self._random_year()
        inputs, _, hybrid = self._operate('rankine_hybrid', T_WW, T_CW)
        _, _, closed = self._operate('rankine_closed', T_WW, T_CW)
        np.testing.assert_allclose(hybrid['p_gross'], closed['p_gross'], rtol=1e-12)
        assert np.all(hybrid['p_net'] < closed['p_net'])
        boost = inputs['hybrid_secondary_boost']
        turbines = inputs['eff_turb_el'] * inputs['eff_turb_mech']
        extra = hybrid['p_net'] - closed['p_net']
        expected = (boost * hybrid['p_gross'] * turbines
                    + (hybrid['p_pump_total'] - closed['p_pump_total'])) * inputs['eff_trans']
        np.testing.assert_allclose(extra, expected, rtol=1e-9)

    def test_pressure_regulation_follows_the_working_fluid(self):
        """Regression: off-design pressures came from the ammonia
        polynomial whatever the working fluid."""
        pytest.importorskip('CoolProp')  # R134a has no polynomial fallback
        from otex.config import parameters_and_constants
        from otex.plant.components import pressure_regulation
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=-50000, fluid_type='r134a')
        plant = otec_sizing(self.T_WW_DESIGN, self.T_CW_DESIGN, 3.0, 3.0, inputs, 'low_cost')
        T_WW = self.T_WW_DESIGN - np.array([[0.0], [2.0]])
        T_evap, p_evap = pressure_regulation(T_WW, plant, inputs, 'evap')
        fluid = inputs['working_fluid']
        np.testing.assert_allclose(p_evap, fluid.saturation_pressure(T_evap), rtol=1e-9)
        np.testing.assert_allclose(p_evap[0], plant['p_evap_nom'], rtol=1e-9)
        # R134a boils at about two thirds of the ammonia pressure here.
        ammonia = parameters_and_constants(p_gross=-50000)['working_fluid']
        assert np.all(p_evap < 0.8 * ammonia.saturation_pressure(T_evap))


class TestPlantOperation:
    """Tests for plant operation calculations."""

    def test_operation_module_exists(self):
        """Operation module should exist."""
        from otex.plant import operation
        assert operation is not None


class TestOffDesignAnalysis:
    """Tests for off-design analysis module."""

    def test_off_design_module_exists(self):
        """Off-design module should exist."""
        from otex.plant import off_design_analysis
        assert off_design_analysis is not None

    def test_off_design_function_exists(self):
        """off_design_analysis function should exist."""
        from otex.plant.off_design_analysis import off_design_analysis
        assert callable(off_design_analysis)

    @pytest.mark.parametrize('sites', [np.array([28.0, 25.0]), np.array(27.0)])
    def test_on_design_picks_the_lowest_lcoe(self, sites):
        """Regression: the warm-water drop was read back with the cold-water
        step and a hard-coded 2 K minimum, and the LCOE matrix was
        allocated with its axes swapped, which broke ranges of different
        length."""
        from otex.config import parameters_and_constants
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.off_design_analysis import on_design_analysis
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=-50000)
        # warm-water drop 2.5-5 K, cold-water rise 3-4 K, 0.5 K steps
        inputs['del_T_for_looping'] = [25, 30, 50, 40, 5, 5]
        n = sites.size
        inputs['dist_shore'] = np.full((1, n), 20.0)
        inputs['eff_trans'] = np.full((1, n), 0.97)
        T_CW = np.full(sites.shape, 5.0)

        plant, _ = on_design_analysis(sites, T_CW, inputs, 'low_cost')

        best = np.full(sites.shape, np.inf)
        for dT_WW in np.arange(2.5, 5.01, 0.5):
            for dT_CW in np.arange(3.0, 4.01, 0.5):
                trial = otec_sizing(sites, T_CW, dT_WW, dT_CW, inputs, 'low_cost')
                best = np.minimum(best, capex_opex_lcoe(trial, inputs, 'low_cost')[3])
        np.testing.assert_allclose(plant['LCOE_nom'], best, rtol=1e-12)
        assert np.all((np.ravel(plant['del_T_WW']) >= 2.5) & (np.ravel(plant['del_T_WW']) <= 5.0))
        assert np.all((np.ravel(plant['del_T_CW']) >= 3.0) & (np.ravel(plant['del_T_CW']) <= 4.0))

    @pytest.mark.parametrize('cycle_type', ['rankine_closed', 'kalina'])
    def test_default_search_finds_the_optimum_inside_its_ranges(self, cycle_type):
        """The coarse grid and local search land on the optimum of the full
        0.5 K grid, and the default ranges contain it. Regression: the
        ranges stopped at 5 K, below the cold-water optimum of every
        cycle at these temperatures."""
        import itertools
        from otex.config import parameters_and_constants
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.off_design_analysis import on_design_analysis
        from otex.plant.sizing import otec_sizing

        T_WW, T_CW = np.array([26.0, 28.0, 30.0]), np.array([6.5, 5.0, 4.0])
        inputs = parameters_and_constants(p_gross=-50000, cycle_type=cycle_type)
        WW_min, CW_min, WW_max, CW_max, step_WW, step_CW = inputs['del_T_for_looping']
        assert (WW_max, CW_max) == (80, 100)
        inputs['dist_shore'] = np.full((1, 3), 20.0)

        plant, _ = on_design_analysis(T_WW, T_CW, inputs, 'low_cost')

        # Every pair of the full grid at every site, sized at once
        pairs = np.array(list(itertools.product(range(WW_min, WW_max + 1, step_WW),
                                                range(CW_min, CW_max + 1, step_CW)))) / 10
        site = np.repeat(np.arange(3), len(pairs))
        full = {**inputs, 'dist_shore': np.full(site.size, 20.0)}
        trial = otec_sizing(T_WW[site], T_CW[site], np.tile(pairs[:, 0], 3),
                            np.tile(pairs[:, 1], 3), full, 'low_cost')
        with np.errstate(divide='ignore', invalid='ignore'):
            lcoe = np.ravel(capex_opex_lcoe(trial, full, 'low_cost')[3]).reshape(3, -1)
        best = np.nanargmin(lcoe, axis=1)
        np.testing.assert_allclose(np.ravel(plant['LCOE_nom']), lcoe[np.arange(3), best],
                                   rtol=1e-12)
        np.testing.assert_allclose(np.ravel(plant['del_T_WW']), pairs[best, 0])
        np.testing.assert_allclose(np.ravel(plant['del_T_CW']), pairs[best, 1])
        assert np.all(pairs[best, 0] < WW_max / 10) and np.all(pairs[best, 1] < CW_max / 10)
        assert np.any(pairs[best, 1] > 5.0)


class TestPipeCalculations:
    """Tests for pipe-related calculations."""

    def test_pipe_properties_in_config(self):
        """Pipe properties should be in config."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        # Check pipe-related keys
        assert 'length_WW' in inputs
        assert 'length_CW' in inputs
        assert 'SDR_ratio' in inputs
        assert 'rho_pipe' in inputs
        assert 'roughness_pipe' in inputs

    def test_pipe_lengths_positive(self):
        """Pipe lengths should be positive."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert inputs['length_WW'] > 0
        assert inputs['length_CW'] > 0

    def test_cw_pipe_longer_than_ww(self):
        """Cold water pipe should be longer than warm water pipe."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        # CW intake is typically at 1000m depth, WW at 20m
        assert inputs['length_CW'] > inputs['length_WW']

    @staticmethod
    def _seawater_pumps(change):
        """Seawater pump power at design and in operation at the design
        temperatures, for inputs changed by ``change``."""
        from otex.config import parameters_and_constants
        from otex.plant.off_design_analysis import on_design_analysis
        from otex.plant.operation import otec_operation

        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_closed')
        change(inputs)
        inputs['dist_shore'] = np.full((1, 2), 20.0)
        inputs['eff_trans'] = np.full((1, 2), 1.0)
        T_WW, T_CW = np.array([26.0, 28.0]), np.array([5.0, 5.0])
        plant, _ = on_design_analysis(T_WW, T_CW, inputs, 'low_cost')
        op = otec_operation(plant, np.tile(T_WW, (2, 1)), np.tile(T_CW, (2, 1)), inputs)
        design = np.ravel(plant['p_pump_WW_nom']) + np.ravel(plant['p_pump_CW_nom'])
        operation = np.asarray(op['p_pump_WW'])[0] + np.asarray(op['p_pump_CW'])[0]
        return design, operation

    def _set_both(inputs):
        inputs['eff_hyd'] = inputs['eff_sw_pump_hyd'] = 0.6

    def _descriptive_only(inputs):
        del inputs['eff_hyd'], inputs['eff_el']
        inputs['eff_sw_pump_hyd'] = 0.6

    def _terse_only(inputs):
        del inputs['eff_sw_pump_hyd'], inputs['eff_sw_pump_el']
        inputs['eff_hyd'] = 0.6

    @pytest.mark.parametrize('change', [_set_both, _descriptive_only, _terse_only])
    def test_operation_pumps_with_the_design_efficiency(self, change):
        """Regression: operation read only ``eff_hyd`` / ``eff_el`` while
        sizing read ``eff_sw_pump_*`` first, so a plant could pump 25 %
        more or less at its own design temperatures than it was sized
        for. Either name alone, or both agreeing, now apply to both."""
        base, _ = self._seawater_pumps(lambda inputs: None)
        design, operation = self._seawater_pumps(change)
        np.testing.assert_allclose(operation, design, rtol=1e-9)
        # 0.6 instead of 0.8 (the drops of the cheapest plant move too)
        assert np.all(np.abs(design) > 1.2 * np.abs(base))

    @pytest.mark.parametrize('name', ['eff_hyd', 'eff_sw_pump_hyd', 'eff_el', 'eff_sw_pump_el'])
    def test_disagreeing_pump_efficiency_names_raise(self, name):
        """The two names of one efficiency must agree: which one the
        caller meant cannot be told. Sizing used the descriptive one, with
        a warning, which ignored a change of the terse one."""
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing
        from otex.plant.utils import seawater_pump_efficiency

        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_closed')
        inputs[name] = 0.6
        with pytest.raises(ValueError, match='must agree'):
            seawater_pump_efficiency(inputs)
        with pytest.raises(ValueError, match='must agree'):
            otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')

    def test_an_infeasible_design_leaves_the_others_alone(self):
        """Regression: a design needing more than 1000 pipe pairs (or a
        velocity below 0.1 m/s) stopped the pressure-drop iteration of
        every design sized with it, which kept the pressure drop of the
        previous pass: the pump power of all of them changed."""
        from otex.config import parameters_and_constants
        from otex.plant.sizing import seawater_pipe_sizing

        inputs = parameters_and_constants(p_gross=-100000)
        flows = np.array([2.0e4, 1.5e5, 4.0e5])
        alone = seawater_pipe_sizing(np.full(3, 27.0), flows, 1025.0, inputs['length_CW'], inputs)
        mixed = seawater_pipe_sizing(np.full(5, 27.0), np.append(flows, [np.inf, 5.0e8]), 1025.0,
                                     inputs['length_CW'], inputs)
        for key, value in alone.items():
            np.testing.assert_allclose(np.ravel(mixed[key])[:3], np.ravel(value), rtol=1e-12)
            assert np.all(np.isnan(np.ravel(mixed[key])[3:])) or key == 'A_pipes'
        # The fewest pipe pairs whose diameter stays within the maximum
        max_d = inputs['pipe_properties'][7]
        pairs = np.ravel(alone['num_pipes']) / 2
        assert np.all(np.ravel(alone['d_pipes']) <= max_d)
        A = np.ravel(alone['A_pipes'])
        several = pairs > 1
        assert np.any(several)
        assert np.all(np.sqrt(4 * A[several] / (np.pi * (pairs[several] - 1))) > max_d)


class TestHeatExchangerParameters:
    """Tests for heat exchanger parameters."""

    def test_heat_transfer_coefficients(self):
        """Heat transfer coefficients should be present."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'U_evap' in inputs
        assert 'U_cond' in inputs
        assert inputs['U_evap'] > 0
        assert inputs['U_cond'] > 0

    def test_pinch_temperatures(self):
        """Pinch point temperatures should be defined."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'T_pinch_WW' in inputs
        assert 'T_pinch_CW' in inputs
        assert inputs['T_pinch_WW'] > 0
        assert inputs['T_pinch_CW'] > 0


class TestEfficiencies:
    """Tests for component efficiencies."""

    def test_turbine_efficiencies(self):
        """Turbine efficiencies should be present and valid."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'eff_isen_turb' in inputs
        assert 0 < inputs['eff_isen_turb'] <= 1

        assert 'eff_turb_mech' in inputs
        assert 0 < inputs['eff_turb_mech'] <= 1

        assert 'eff_turb_el' in inputs
        assert 0 < inputs['eff_turb_el'] <= 1

    def test_pump_efficiencies(self):
        """Pump efficiencies should be present and valid."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'eff_isen_pump' in inputs
        assert 0 < inputs['eff_isen_pump'] <= 1

        assert 'eff_hyd' in inputs
        assert 0 < inputs['eff_hyd'] <= 1

    def test_efficiencies_array(self):
        """Efficiencies array should be present."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'efficiencies' in inputs
        assert len(inputs['efficiencies']) == 8


class TestDepthLimits:
    """Tests for depth limit parameters."""

    def test_depth_limits_present(self):
        """Depth limits should be in config."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        assert 'min_depth' in inputs
        assert 'max_depth' in inputs

    def test_depth_limits_negative(self):
        """Depth limits should be negative (below sea level convention)."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        # Convention: negative values for depth below sea level
        assert inputs['min_depth'] < 0
        assert inputs['max_depth'] < 0

    def test_max_depth_deeper_than_min(self):
        """Max depth should be deeper (more negative) than min depth."""
        from otex.config import parameters_and_constants

        inputs = parameters_and_constants()

        # More negative = deeper
        assert inputs['max_depth'] < inputs['min_depth']
