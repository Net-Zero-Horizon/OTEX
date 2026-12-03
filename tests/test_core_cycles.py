# -*- coding: utf-8 -*-
"""
Tests for otex.core.cycles module.
"""

import pytest
import numpy as np
from otex.core.cycles import get_thermodynamic_cycle
from otex.core.fluids import get_working_fluid


class TestGetThermodynamicCycle:
    """Tests for get_thermodynamic_cycle factory function."""

    def test_rankine_closed_default(self):
        """Should return Rankine closed cycle by default."""
        wf = get_working_fluid('ammonia', use_coolprop=False)
        cycle = get_thermodynamic_cycle('rankine_closed', working_fluid=wf)

        assert cycle is not None
        assert hasattr(cycle, 'calculate_cycle_states')

    def test_rankine_open(self):
        """Should support Rankine open cycle."""
        cycle = get_thermodynamic_cycle('rankine_open')

        assert cycle is not None

    def test_kalina_cycle(self):
        """Should support Kalina cycle."""
        cycle = get_thermodynamic_cycle('kalina', ammonia_concentration=0.7)

        assert cycle is not None

    def test_uehara_cycle(self):
        """Should support Uehara cycle."""
        cycle = get_thermodynamic_cycle('uehara', ammonia_concentration=0.7)

        assert cycle is not None

    def test_invalid_cycle_type(self):
        """Should raise error for invalid cycle type."""
        with pytest.raises((ValueError, KeyError)):
            get_thermodynamic_cycle('invalid_cycle')


class TestRankineClosedCycle:
    """Tests for Rankine closed cycle calculations."""

    @pytest.fixture
    def cycle(self):
        """Create Rankine closed cycle with ammonia."""
        wf = get_working_fluid('ammonia', use_coolprop=False)
        return get_thermodynamic_cycle('rankine_closed', working_fluid=wf)

    def test_has_calculate_method(self, cycle):
        """Cycle should have calculate_cycle_states method."""
        assert hasattr(cycle, 'calculate_cycle_states')
        assert callable(cycle.calculate_cycle_states)

    def test_has_heat_transfer_method(self, cycle):
        """Cycle should have calculate_heat_transfer method."""
        assert hasattr(cycle, 'calculate_heat_transfer')
        assert callable(cycle.calculate_heat_transfer)

    def test_has_mass_flow_method(self, cycle):
        """Cycle should have calculate_mass_flow method."""
        assert hasattr(cycle, 'calculate_mass_flow')
        assert callable(cycle.calculate_mass_flow)

    def test_has_pump_power_method(self, cycle):
        """Cycle should have calculate_pump_power method."""
        assert hasattr(cycle, 'calculate_pump_power')
        assert callable(cycle.calculate_pump_power)

    def test_fluid_property(self, cycle):
        """Cycle should have reference to working fluid."""
        assert hasattr(cycle, 'fluid')
        assert cycle.fluid is not None


class TestRankineOpenCycle:
    """Tests for Rankine open (flash) cycle."""

    @pytest.fixture
    def cycle(self):
        """Create Rankine open cycle."""
        return get_thermodynamic_cycle('rankine_open')

    def test_cycle_exists(self, cycle):
        """Cycle should be created successfully."""
        assert cycle is not None

    def test_has_calculate_method(self, cycle):
        """Should have calculate_cycle_states method."""
        assert hasattr(cycle, 'calculate_cycle_states')


class TestKalinaCycle:
    """Tests for Kalina cycle."""

    @pytest.fixture
    def cycle(self):
        """Create Kalina cycle."""
        return get_thermodynamic_cycle('kalina', ammonia_concentration=0.7)

    def test_cycle_exists(self, cycle):
        """Cycle should be created successfully."""
        assert cycle is not None

    def test_has_calculate_method(self, cycle):
        """Should have calculate_cycle_states method."""
        assert hasattr(cycle, 'calculate_cycle_states')

    def test_has_mixture(self, cycle):
        """Kalina cycle should have mixture component."""
        # Kalina uses NH3-H2O mixture internally
        assert hasattr(cycle, 'mixture') or hasattr(cycle, 'x_basic')

    def test_ammonia_concentration_stored(self, cycle):
        """Ammonia concentration should be accessible via x_basic."""
        if hasattr(cycle, 'x_basic'):
            assert 0 < cycle.x_basic < 1


class TestUeharaCycle:
    """Tests for Uehara cycle."""

    @pytest.fixture
    def cycle(self):
        """Create Uehara cycle."""
        return get_thermodynamic_cycle('uehara', ammonia_concentration=0.7)

    def test_cycle_exists(self, cycle):
        """Cycle should be created successfully."""
        assert cycle is not None

    def test_has_calculate_method(self, cycle):
        """Should have calculate_cycle_states method."""
        assert hasattr(cycle, 'calculate_cycle_states')


class TestCycleNames:
    """Tests for cycle identification."""

    def test_rankine_closed_name(self):
        """Rankine closed cycle should have identifiable name."""
        wf = get_working_fluid('ammonia', use_coolprop=False)
        cycle = get_thermodynamic_cycle('rankine_closed', working_fluid=wf)

        assert hasattr(cycle, 'name')
        assert 'rankine' in cycle.name.lower() or 'closed' in cycle.name.lower()

    def test_rankine_open_name(self):
        """Rankine open cycle should have identifiable name."""
        cycle = get_thermodynamic_cycle('rankine_open')

        assert hasattr(cycle, 'name')

    def test_kalina_name(self):
        """Kalina cycle should have identifiable name."""
        cycle = get_thermodynamic_cycle('kalina', ammonia_concentration=0.7)

        assert hasattr(cycle, 'name')
        assert 'kalina' in cycle.name.lower()


# ---------------------------------------------------------------------------
# Kalina / Uehara: Carnot bound, balances, feasibility and validation
# ---------------------------------------------------------------------------

# Both cycles have exceeded the Carnot limit twice: first because the turbine
# outlet enthalpy folded the latent heat of condensation into the turbine
# work, later because the vapour properties of the mixture did not depend on
# pressure. The tests below hold the cycles to the limit of their own loop
# temperatures, which is stricter than the seawater temperatures. States
# follow Uehara, Ikegami & Nishida (1998): 2 condenser outlet, 5 separator,
# 6 rich vapour, 7 lean liquid, 10 turbine outlet; Uehara adds 11 (outlet
# of the high-pressure stage), 13 and 15 (feed heater).

import pytest

MIXTURE_CYCLES = ['kalina', 'uehara']
T_EVAP, T_COND = 24.0, 9.0


def _mixture_run(name, x_basic, split, T_evap=T_EVAP, T_cond=T_COND, **overrides):
    """States and flows of a 100 MW (gross) mixture cycle between a
    separator at ``T_evap`` and a condenser outlet at ``T_cond``."""
    from otex.core.cycles import KalinaCycle, UeharaCycle

    cycle = {'kalina': KalinaCycle, 'uehara': UeharaCycle}[name](ammonia_concentration=x_basic)
    inputs = {
        'eff_isen_turb': 0.82, 'eff_isen_pump': 0.80, 'eff_pump_NH3_mech': 0.95,
        f'{name}_split_ratio': split, f'{name}_regen_approach_K': 5.0,
        **overrides,
    }
    states = cycle.calculate_cycle_states(T_evap, T_cond, np.nan, np.nan, inputs)
    flows = cycle.calculate_mass_flow(-100000, states)
    return cycle, inputs, states, flows


def _efficiency(states):
    """Net work of the fluid over the heat taken from the warm seawater."""
    return (states['w_turbine'] - states['w_pump']) / states['q_evap']


class TestCarnotBound:
    """Kalina and Uehara stay below the Carnot limit of their own loop."""

    CARNOT = (T_EVAP - T_COND) / (T_EVAP + 273.15)

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', [
        (0.70, 0.10), (0.85, 0.20), (0.90, 0.30), (0.95, 0.30), (0.95, 0.70), (0.99, 0.50)])
    @pytest.mark.parametrize('machines', [0.82, 1.0])
    def test_efficiency_below_carnot(self, name, x_basic, split, machines):
        """Even with ideal machines: the mixture model gave them 1.5 times
        the Carnot efficiency while its vapour ignored the pressure."""
        _, _, states, _ = _mixture_run(name, x_basic, split, eff_isen_turb=machines,
                                       eff_isen_pump=machines)
        assert 0 < _efficiency(states) < self.CARNOT

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', [(0.85, 0.20), (0.95, 0.30)])
    def test_efficiency_at_otec_conditions(self, name, x_basic, split):
        """3-4 % with real machines: 60-75 % of the 5.05 % Carnot limit."""
        _, _, states, _ = _mixture_run(name, x_basic, split)
        assert 0.030 <= _efficiency(states) <= 0.040

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_lean_solution_leaves_little_for_the_turbine(self, name):
        """At 70 % ammonia boiling 30 % of the solution at 24 degC needs a
        pressure barely above the absorber's, so the cycle is all but idle."""
        _, _, lean, _ = _mixture_run(name, 0.70, 0.30)
        _, _, rich, _ = _mixture_run(name, 0.95, 0.30)
        assert lean['p_evap'] - lean['p_cond'] < 0.2 * (rich['p_evap'] - rich['p_cond'])
        assert _efficiency(lean) < 0.25 * _efficiency(rich)

    def test_turbine_drop_matches_the_pressure_ratio(self):
        """48 kJ/kg between 9.07 and 5.66 bar with an 82 % turbine. Ammonia
        alone gives 49 between its own saturation pressures at 24 and
        9 degC (9.73 and 5.94 bar); earlier models gave 525 and then 81."""
        _, _, states, _ = _mixture_run('kalina', 0.95, 0.30)
        assert states['p_evap'] == pytest.approx(9.068, abs=0.005)
        assert states['p_cond'] == pytest.approx(5.661, abs=0.005)
        assert states['h_6'] - states['h_10'] == pytest.approx(48.5, abs=1.0)


class TestUeharaTopology:
    """Uehara is not a Kalina cycle with a two-stage turbine: part of the
    vapour leaves between the stages, heats the condensate in a feed heater
    and joins it, so the condenser carries less flow at a leaner
    composition than the evaporator."""

    @staticmethod
    def _run(**overrides):
        return _mixture_run('uehara', 0.95, 0.30, **overrides)

    def test_extraction_between_the_stages(self):
        _, _, states, flows = self._run()
        assert states['p_cond'] < states['p_ext'] < states['p_evap']
        assert states['h_6'] > states['h_11'] > states['h_10']
        assert 0.0 < states['extraction_ratio'] < states['split_ratio']
        assert flows['m_extraction'] == pytest.approx(states['extraction_ratio'] * flows['m_basic'])
        assert flows['m_cond'] + flows['m_extraction'] == pytest.approx(flows['m_basic'])
        # The turbine work counts the extracted vapour in the first stage only.
        V, omega = states['split_ratio'], states['extraction_ratio']
        assert states['w_turbine'] == pytest.approx(
            V * (states['h_6'] - states['h_11']) + (V - omega) * (states['h_11'] - states['h_10']))

    def test_feed_heater_balances(self):
        """Mass, ammonia and energy balances of the feed heater; by default
        it delivers saturated liquid at the extraction pressure."""
        cycle, _, states, _ = self._run()
        omega, y = states['extraction_ratio'], states['y_rich']
        assert (1.0 - omega) * states['x_cond'] + omega * y == pytest.approx(0.95, abs=1e-12)
        assert states['x_cond'] < 0.95
        assert states['h_15'] == pytest.approx(
            (1.0 - omega) * states['h_13'] + omega * states['h_11'], rel=1e-12)
        mix = cycle.mixture
        T_sat = mix.saturation_temperature(states['p_ext'], 0.95)
        assert states['T_15'] == pytest.approx(T_sat, abs=1e-6)
        assert states['h_15'] == pytest.approx(mix.enthalpy_liquid(T_sat, states['p_ext'], 0.95),
                                               abs=1e-4)
        # Regression: h_15 equals the saturated enthalpy up to round-off,
        # and where round-off put it just below, the outlet temperature
        # came from one linear step from the condensate, 0.01 K off.
        T_liquid = cycle._liquid_temperature(states['h_15'], states['T_13'], states['p_ext'], 0.95)
        assert T_liquid == pytest.approx(T_sat, abs=1e-8)

    def test_condenser_holds_the_leaner_condensate(self):
        """The condensate is leaner than the basic solution, so its bubble
        pressure at the same temperature is lower than Kalina's."""
        cycle, _, uehara, _ = self._run()
        _, _, kalina, _ = _mixture_run('kalina', 0.95, 0.30)
        assert uehara['p_cond'] == pytest.approx(
            cycle.mixture.saturation_pressure(T_COND, uehara['x_cond']), rel=1e-9)
        assert uehara['p_cond'] < kalina['p_cond']

    def test_given_extraction_ratio(self):
        """``uehara_extraction_ratio`` sets the extraction instead of the
        saturated-heater rule; without extraction the turbine work is that
        of the same expansion in one line."""
        _, _, states, _ = self._run(uehara_extraction_ratio=0.01)
        assert states['extraction_ratio'] == pytest.approx(0.01)
        assert np.isfinite(states['w_turbine'])
        _, _, none, _ = self._run(uehara_extraction_ratio=0.0)
        _, _, kalina, _ = _mixture_run('kalina', 0.95, 0.30)
        assert none['x_cond'] == pytest.approx(0.95)
        assert none['p_cond'] == pytest.approx(kalina['p_cond'], rel=1e-9)
        # Two stages with the same efficiency recover a little (reheat).
        assert kalina['w_turbine'] < none['w_turbine'] < 1.01 * kalina['w_turbine']

    def test_too_much_extraction_does_not_run(self):
        """More vapour than the heater can condense leaves pump 2 with a
        two-phase inlet."""
        _, _, states, _ = self._run()
        _, _, more, _ = self._run(uehara_extraction_ratio=1.5 * states['extraction_ratio'])
        assert np.isnan(more['w_turbine'])

    @pytest.mark.parametrize('key,value', [
        ('uehara_extraction_pressure_fraction', 0.0),
        ('uehara_extraction_pressure_fraction', 1.0),
        ('uehara_extraction_ratio', -0.1),
        ('uehara_extraction_ratio', 1.0)])
    def test_parameters_outside_their_range(self, key, value):
        with pytest.raises(ValueError, match=key):
            self._run(**{key: value})


class TestIkegami2006Validation:
    """Ikegami, Yasunaga & Harada (2006), Bull. Soc. Sea Water Sci. Jpn.
    60(1), 39-46, Tables 1-2: separator at 0.8 MPa and 25 degC, condenser
    outlet at 10 degC, ideal turbine and pumps. Case H has an ideal
    regenerator, case L none. Their enthalpies are 200 kJ/kg above the
    reference of :mod:`otex.core.mixtures`; the efficiencies are given to
    0.01 points, the pressures to 0.01 MPa."""

    IDEAL = {'eff_isen_turb': 1.0, 'eff_isen_pump': 1.0}
    CASES = {
        # x_basic, regenerator approach [K], paper: p_low, p_ext [bar],
        # split, extraction ratio, eta Kalina, eta Uehara [%], h_1, h_10, h_11
        'H': (0.820, 0.0, 5.08, 5.26, 0.1115, 0.0039, 4.25, 4.27, 253.7, 1441.8, 1446.2),
        'L': (0.856, 100.0, 5.31, 6.55, 0.2894, 0.0232, 3.52, 3.65, 521.7, 1447.3, 1473.6),
    }

    @pytest.mark.parametrize('case', CASES)
    def test_kalina(self, case):
        from otex.core.cycles import KalinaCycle

        x, approach, p_low, _, split, _, eta, _, _, _, _ = self.CASES[case]
        states = KalinaCycle(x).calculate_cycle_states(
            25.0, 10.0, 8.0, np.nan, {**self.IDEAL, 'kalina_regen_approach_K': approach})
        assert states['split_ratio'] == pytest.approx(split, abs=5e-4)
        assert states['p_cond'] == pytest.approx(p_low, abs=0.05)
        assert 100 * _efficiency(states) == pytest.approx(eta, abs=0.015)

    @pytest.mark.parametrize('case', CASES)
    def test_uehara(self, case):
        """At the paper's extraction pressure the saturated-heater rule
        gives the paper's extraction ratio, states and efficiency."""
        from otex.core.cycles import UeharaCycle

        x, approach, p_low, p_ext, split, omega, _, eta, h_1, h_10, h_11 = self.CASES[case]
        states = UeharaCycle(x).calculate_cycle_states(25.0, 10.0, 8.0, np.nan, {
            **self.IDEAL, 'uehara_regen_approach_K': approach,
            'uehara_extraction_pressure_fraction': (p_ext - p_low) / (8.0 - p_low)})
        assert states['split_ratio'] == pytest.approx(split, abs=5e-4)
        assert states['p_ext'] == pytest.approx(p_ext, abs=0.01)
        assert states['extraction_ratio'] == pytest.approx(omega, abs=3e-4)
        assert 100 * _efficiency(states) == pytest.approx(eta, abs=0.015)
        for key, paper in (('h_1', h_1), ('h_10', h_10), ('h_11', h_11)):
            assert states[key] + 200.0 == pytest.approx(paper, abs=0.5), key

    @pytest.mark.parametrize('case', CASES)
    def test_uehara_beats_kalina(self, case):
        """The extraction is worth more without a regenerator (case L)."""
        from otex.core.cycles import KalinaCycle, UeharaCycle

        x, approach, p_low, p_ext, *_ = self.CASES[case]
        kalina = KalinaCycle(x).calculate_cycle_states(
            25.0, 10.0, 8.0, np.nan, {**self.IDEAL, 'kalina_regen_approach_K': approach})
        uehara = UeharaCycle(x).calculate_cycle_states(25.0, 10.0, 8.0, np.nan, {
            **self.IDEAL, 'uehara_regen_approach_K': approach,
            'uehara_extraction_pressure_fraction': (p_ext - p_low) / (8.0 - p_low)})
        gain = _efficiency(uehara) - _efficiency(kalina)
        assert gain > 0
        assert (gain > 0.001) == (case == 'L')


class TestMixtureCycleBalances:

    CASES = [(0.85, 0.20), (0.95, 0.30), (0.99, 0.60)]

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', CASES)
    def test_separator(self, name, x_basic, split):
        """The split ratio is the vapour fraction of the flash at
        (T_evap, p_evap), and the two streams add up to the basic solution."""
        _, _, states, flows = _mixture_run(name, x_basic, split)
        f = states['split_ratio']
        assert f == pytest.approx(split, abs=1e-9)
        assert f * states['y_rich'] + (1 - f) * states['x_lean'] == pytest.approx(x_basic, abs=1e-12)
        assert states['x_lean'] < x_basic < states['y_rich']
        assert flows['m_rich'] + flows['m_lean'] == pytest.approx(flows['m_basic'])
        assert flows['m_rich'] == pytest.approx(split * flows['m_basic'])

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', CASES)
    def test_regenerator(self, name, x_basic, split):
        cycle, _, states, flows = _mixture_run(name, x_basic, split)
        taken = flows['m_basic'] * (states['h_4'] - states['h_3'])
        given = flows['m_lean'] * (states['h_7'] - states['h_8'])
        assert taken == pytest.approx(given, rel=1e-12)
        assert given > 0
        assert cycle.calculate_heat_transfer(flows, states)[2] == pytest.approx(given)
        assert states['T_8'] == pytest.approx(states['T_3'] + 5.0)

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', CASES)
    def test_first_law(self, name, x_basic, split):
        """Heat in minus heat out equals turbine work minus pump work."""
        cycle, inputs, states, flows = _mixture_run(name, x_basic, split)
        Q_evap, Q_cond, _ = cycle.calculate_heat_transfer(flows, states)
        pump = cycle.calculate_pump_power(flows, states, inputs) * inputs['eff_pump_NH3_mech']
        turbine = flows['m_basic'] * states['w_turbine']

        assert turbine == pytest.approx(100000)
        assert Q_evap - Q_cond == pytest.approx(turbine - pump, rel=1e-10)

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_pressures_and_temperatures_are_inverse(self, name):
        cycle, inputs, states, _ = _mixture_run(name, 0.95, 0.30)
        back = cycle.calculate_cycle_states(np.nan, np.nan, states['p_evap'], states['p_cond'],
                                            inputs)
        assert back['T_evap'] == pytest.approx(T_EVAP, abs=1e-6)
        assert back['T_cond'] == pytest.approx(T_COND, abs=1e-5)

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_profiles(self, name):
        """The evaporator profile runs from the regenerator outlet to the
        separator and the condenser profile from the condenser outlet to
        the absorber outlet, both monotonic in temperature."""
        _, _, states, _ = _mixture_run(name, 0.95, 0.30)
        for side, low, high in (('evap', 'T_4', 'T_evap'), ('cond', 'T_cond', 'T_1')):
            q, T = states[f'{side}_q'], states[f'{side}_T']
            assert q[0] == 0.0 and q[-1] == pytest.approx(1.0)
            assert np.all(np.diff(q) >= 0) and np.all(np.diff(T) >= -1e-9)
            assert T[0] == pytest.approx(states[low], abs=1e-6)
            assert T[-1] == pytest.approx(states[high], abs=1e-6)

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_glide_grows_with_the_split_ratio(self, name):
        """Boiling 30 % of a 95 % solution leaves the vapour close to the
        liquid's composition: under 1 K of glide, a Rankine cycle with a
        leaner turbine flow. Boiling 70 % spreads it over about 4 K, what
        the seawater gives up in a 4-5 K exchanger."""
        for split, low, high in ((0.30, 0.3, 1.0), (0.70, 3.0, 5.0)):
            _, _, states, _ = _mixture_run(name, 0.95, split)
            assert low < states['T_evap'] - states['T_bubble_evap'] < high, split
            assert low < states['T_1'] - states['T_cond'] < high, split


class TestMixtureCycleFeasibility:
    """States the loop cannot hold come back as NaN instead of a number."""

    @staticmethod
    def _states(name, p_evap, p_cond, x_basic=0.95, T_cond=T_COND):
        from otex.core.cycles import get_thermodynamic_cycle
        cycle = get_thermodynamic_cycle(name, ammonia_concentration=x_basic)
        return cycle, cycle.calculate_cycle_states(T_EVAP, T_cond, p_evap, p_cond, {})

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_condenser_pressure_below_the_bubble_pressure(self, name):
        """Regression: half the bubble pressure used to return a cycle whose
        absorber outlet was "liquid" 15 K below the cold seawater."""
        _, bubble = self._states(name, np.nan, np.nan)
        for factor, runs in ((1.0 + 1e-6, True), (1.05, True), (0.99, False), (0.5, False)):
            _, states = self._states(name, np.nan, factor * bubble['p_cond'])
            assert np.isfinite(states['w_turbine']) == runs, factor
            assert np.isfinite(states['split_ratio']) == runs, factor

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_no_vapour_and_no_liquid_in_the_separator(self, name):
        cycle, _ = self._states(name, 9.0, 5.7)
        bubble = cycle.mixture.saturation_pressure(T_EVAP, 0.95)
        dew = cycle.mixture.dew_pressure(T_EVAP, 0.95)
        p_cond = cycle.mixture.saturation_pressure(T_COND, 0.95)
        assert dew < p_cond  # so a dry separator also has no turbine drop

        for p_evap in (1.01 * bubble, 0.99 * dew, p_cond, 0.9 * p_cond):
            _, states = self._states(name, p_evap, np.nan)
            assert np.isnan(states['split_ratio']), p_evap
            assert np.isnan(states['w_turbine']), p_evap

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('split', [0.0, 1.0, -0.2, 1.5])
    def test_split_ratio_outside_the_open_interval(self, name, split):
        from otex.core.cycles import get_thermodynamic_cycle
        cycle = get_thermodynamic_cycle(name)
        with pytest.raises(ValueError, match=f'{name}_split_ratio'):
            cycle.design_pressures(T_EVAP, T_COND, {f'{name}_split_ratio': split})

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_shapes_and_repeated_values(self, name):
        """Scalars give floats; arrays keep their shape, with NaN and
        repeated temperatures (solved once) in any position."""
        cycle, inputs, scalar, _ = _mixture_run(name, 0.95, 0.30)
        assert all(isinstance(scalar[key], float) for key in ('h_1', 'h_5', 'split_ratio'))

        T_evap = np.array([[24.0, np.nan, 26.0], [24.0, 24.0, 26.0]])
        T_cond = np.full(T_evap.shape, 9.0)
        states = cycle.calculate_cycle_states(T_evap, T_cond, np.nan, np.nan, inputs)

        for key in ('h_1', 'h_3', 'h_5', 'h_10', 'split_ratio', 'w_turbine'):
            assert states[key].shape == T_evap.shape, key
            assert np.isnan(states[key][0, 1]), key
            np.testing.assert_allclose(states[key][[0, 1, 1], [0, 0, 1]], scalar[key],
                                       rtol=1e-12, err_msg=key)
            assert states[key][0, 2] == states[key][1, 2], key
        assert states['h_5'][0, 2] != states['h_5'][0, 0]
        assert states['evap_T'].shape == T_evap.shape + scalar['evap_T'].shape

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    def test_repeated_calls_follow_the_inputs(self, name):
        """A cycle object keeps the states it has solved; the turbine
        efficiency, the split ratio and the composition are part of what
        it keeps them by."""
        cycle, inputs, first, _ = _mixture_run(name, 0.95, 0.30)
        args = (T_EVAP, T_COND, np.nan, np.nan)

        again = cycle.calculate_cycle_states(*args, inputs)
        assert again['h_10'] == first['h_10']

        ideal = cycle.calculate_cycle_states(*args, {**inputs, 'eff_isen_turb': 1.0})
        assert ideal['h_10'] < first['h_10'] - 5.0

        other_split = {**inputs, f'{name}_split_ratio': 0.5}
        assert cycle.design_pressures(T_EVAP, T_COND, other_split)[0] < first['p_evap'] - 0.05

        cycle.x_basic = 0.90
        leaner = cycle.calculate_cycle_states(T_EVAP, T_COND, np.nan, np.nan, inputs)
        assert leaner['x_basic'] == 0.90
        assert leaner['p_evap'] < first['p_evap'] - 0.2
        assert leaner['h_1'] != first['h_1']


class TestMixtureSaturation:
    """Antoine equations for pure-component sat pressures must be physical."""

    def test_nh3_saturation_pressure_at_otec_temps(self):
        from otex.core.mixtures import AmmoniaWaterMixture
        m = AmmoniaWaterMixture()
        # Real NH3 saturation: 0°C -> 4.30 bar, 20°C -> 8.57 bar, 30°C -> 11.67 bar
        p_0  = m._P_sat_NH3(273.15)
        p_20 = m._P_sat_NH3(293.15)
        p_30 = m._P_sat_NH3(303.15)
        assert 4.0 < p_0  < 5.0,  f"NH3 P_sat(0 C)={p_0:.2f} bar (expected ~4.3)"
        assert 8.0 < p_20 < 9.5,  f"NH3 P_sat(20 C)={p_20:.2f} bar (expected ~8.6)"
        assert 10.5 < p_30 < 13,  f"NH3 P_sat(30 C)={p_30:.2f} bar (expected ~11.7)"

    def test_nh3_saturation_temperature_inverse_round_trip(self):
        from otex.core.mixtures import AmmoniaWaterMixture
        m = AmmoniaWaterMixture()
        # Round trip: P -> T_sat -> P should be self-consistent
        for P in [4.3, 8.0, 10.0, 12.0]:
            T_K = m._T_sat_NH3_inverse(P)
            P_check = m._P_sat_NH3(T_K)
            assert abs(P - P_check) / P < 1e-3, (
                f"NH3 inverse round-trip failed at P={P}: got {P_check:.3f}"
            )

    def test_h2o_saturation_at_100c_is_atmospheric(self):
        """Water boils at 100°C at 1 atm = 1.013 bar."""
        from otex.core.mixtures import AmmoniaWaterMixture
        m = AmmoniaWaterMixture()
        p_100 = m._P_sat_H2O(373.15)
        assert 0.95 < p_100 < 1.05, f"H2O P_sat(100 C)={p_100:.3f} bar (expected ~1.013)"


class TestRankineOpenHeatTransfer:
    """The flash (open) cycle's Q_evap was previously inherited from the base
    class formula `m * (h_3 - h_2)`, which inflated the heat duty by ~190x
    because it treated the entire warm-seawater flow as if it were vapor."""

    def test_open_cycle_q_evap_is_not_575_gw(self):
        from otex.core.cycles import RankineOpenCycle
        c = RankineOpenCycle()
        inputs = {
            "eff_isen_turb": 0.82, "eff_isen_pump": 0.80,
            "rho_NH3": 640, "eff_pump_NH3_mech": 0.95, "p_gross": -100000,
        }
        # Pure-NH3 pressures used as a placeholder; the open cycle does not
        # reference them for the water/steam states.
        s = c.calculate_cycle_states(24.0, 9.0, 9.7, 6.1, inputs)
        m = c.calculate_mass_flow(-100000, s)
        Q_evap, Q_cond = c.calculate_heat_transfer(m, s)
        Q_evap_val = float(np.atleast_1d(Q_evap)[0])
        # For 100 MW gross at ~3% thermal efficiency we expect Q_evap on the
        # order of single-digit GW. Anything > 50 GW is the broken case.
        assert 1e6 < Q_evap_val < 5e6, (
            f"Q_evap={Q_evap_val/1e3:.0f} MW out of physical range "
            "for 100 MW open OTEC (expected 2-4 GW)"
        )

    def test_open_cycle_thermal_efficiency_is_physical(self):
        from otex.core.cycles import RankineOpenCycle
        c = RankineOpenCycle()
        inputs = {
            "eff_isen_turb": 0.82, "eff_isen_pump": 0.80,
            "rho_NH3": 640, "eff_pump_NH3_mech": 0.95, "p_gross": -100000,
        }
        s = c.calculate_cycle_states(24.0, 9.0, 9.7, 6.1, inputs)
        m = c.calculate_mass_flow(-100000, s)
        Q_evap, _ = c.calculate_heat_transfer(m, s)
        m_steam = float(np.atleast_1d(s["m_steam"])[0])
        h_3 = float(np.atleast_1d(s["h_3"])[0])
        h_4 = float(np.atleast_1d(s["h_4"])[0])
        W_turb = m_steam * (h_3 - h_4)
        eta_thermal = W_turb / float(np.atleast_1d(Q_evap)[0])
        # Open OTEC at ΔT~18K typically reports 2-4% thermal efficiency
        assert 0.02 < eta_thermal < 0.06, (
            f"Open cycle thermal eta={eta_thermal:.4f} outside literature band"
        )


class TestCyclePumpPowerConvention:
    """All cycle-level calculate_pump_power methods must return only the
    working-fluid pump (plus cycle-specific auxiliaries like vacuum), not
    seawater pumping. Seawater pumping is computed by plant/sizing.py from
    pipe friction, so duplicating it here would double-count."""

    def test_hybrid_only_includes_nh3_and_vacuum(self):
        from otex.core.cycles import RankineHybridCycle
        from otex.core.fluids import get_working_fluid
        nh3 = get_working_fluid("ammonia", use_coolprop=False)
        c = RankineHybridCycle(working_fluid=nh3)
        inputs = {
            "eff_isen_turb": 0.82, "eff_isen_pump": 0.80,
            "rho_NH3": 640, "eff_pump_NH3_mech": 0.95, "p_gross": -100000,
            "T_pinch_WW": 1.0,
        }
        p_evap = float(np.asarray(nh3.saturation_pressure(24.0)).reshape(-1)[0])
        p_cond = float(np.asarray(nh3.saturation_pressure(9.0)).reshape(-1)[0])
        s = c.calculate_cycle_states(24.0, 9.0, p_evap, p_cond, inputs)
        m = c.calculate_mass_flow(-100000, s)
        W_pump = float(np.atleast_1d(c.calculate_pump_power(m, s, inputs))[0])
        # Hybrid pump = NH3 (~1-2 MW) + vacuum (~0.3 MW for 12% flash share).
        # If WW+CW were included it would jump above 30 MW.
        assert W_pump < 10_000, (
            f"Hybrid calculate_pump_power={W_pump:.0f} kW is too high - "
            "likely double-counts seawater pumping that plant/sizing.py "
            "already accounts for from pipe friction analysis."
        )
