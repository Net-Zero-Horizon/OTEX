# -*- coding: utf-8 -*-
"""
Tests for otex.plant module.
"""

import pytest
import numpy as np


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
