# -*- coding: utf-8 -*-
"""
Tests for otex.core.cycles module.
"""

import pytest
import numpy as np
from otex.core.cycles import get_thermodynamic_cycle
from otex.core.fluids import get_working_fluid


class TestGetThermodynamicCycle:

    @pytest.mark.parametrize('name, cls', [
        ('rankine_closed', 'RankineClosedCycle'), ('rankine_hybrid', 'RankineHybridCycle'),
        ('rankine_open', 'RankineOpenCycle'), ('kalina', 'KalinaCycle'), ('uehara', 'UeharaCycle'),
        ('Kalina', 'KalinaCycle'),
    ])
    def test_cycle_by_name(self, name, cls):
        from otex.core import cycles
        wf = get_working_fluid('ammonia', use_coolprop=False)
        cycle = get_thermodynamic_cycle(name, working_fluid=wf, ammonia_concentration=0.7)
        assert type(cycle) is getattr(cycles, cls)

    def test_mixture_concentration(self):
        assert get_thermodynamic_cycle('uehara', ammonia_concentration=0.7).x_basic == 0.7

    @pytest.mark.parametrize('name', ['rankine_closed', 'rankine_hybrid'])
    def test_pure_fluid_cycle_needs_a_fluid(self, name):
        with pytest.raises(ValueError):
            get_thermodynamic_cycle(name)

    def test_invalid_cycle_type(self):
        with pytest.raises(ValueError):
            get_thermodynamic_cycle('invalid_cycle')


@pytest.mark.parametrize('fluid, coolprop_name', [
    ('ammonia', 'Ammonia'), ('r134a', 'R134a'), ('r245fa', 'R245fa'),
    ('propane', 'Propane'), ('isobutane', 'IsoButane'),
])
def test_rankine_closed_against_coolprop(fluid, coolprop_name):
    """Pump and turbine work of each fluid match a direct CoolProp calculation."""
    PropsSI = pytest.importorskip('CoolProp.CoolProp').PropsSI
    from otex.config import parameters_and_constants

    inputs = parameters_and_constants(fluid_type=fluid)
    p_evap, p_cond = inputs['working_fluid'].saturation_pressure(np.array([24.0, 10.0])) * 1e5
    s_1, h_1 = PropsSI('S', 'P', p_cond, 'Q', 0, coolprop_name), PropsSI('H', 'P', p_cond, 'Q', 0, coolprop_name)
    s_3, h_3 = PropsSI('S', 'P', p_evap, 'Q', 1, coolprop_name), PropsSI('H', 'P', p_evap, 'Q', 1, coolprop_name)
    pump = (PropsSI('H', 'P', p_evap, 'S', s_1, coolprop_name) - h_1) / 1000 / inputs['eff_isen_pump']
    turbine = (h_3 - PropsSI('H', 'P', p_cond, 'S', s_3, coolprop_name)) / 1000 * inputs['eff_isen_turb']

    states = inputs['thermodynamic_cycle'].calculate_cycle_states(24.0, 10.0, p_evap / 1e5, p_cond / 1e5, inputs)
    assert np.ravel(states['h_2'] - states['h_1'])[0] == pytest.approx(pump, rel=1e-3)
    assert np.ravel(states['h_3'] - states['h_4'])[0] == pytest.approx(turbine, rel=5e-4)


# Kalina and Uehara: Carnot bound, balances, feasibility and validation.
# States follow Uehara, Ikegami & Nishida (1998): 2 condenser outlet,
# 5 separator, 6 rich vapour, 7 lean liquid, 10 turbine outlet; Uehara adds
# 11 (outlet of the high-pressure stage), 13 and 15 (feed heater).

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
        """The efficiency stays below Carnot even with ideal machines."""
        _, _, states, _ = _mixture_run(name, x_basic, split, eff_isen_turb=machines,
                                       eff_isen_pump=machines)
        assert 0 < _efficiency(states) < self.CARNOT

    @pytest.mark.parametrize('name', MIXTURE_CYCLES)
    @pytest.mark.parametrize('x_basic,split', [(0.85, 0.20), (0.95, 0.30)])
    def test_efficiency_at_otec_conditions(self, name, x_basic, split):
        """3-4 % with real machines, 60-80 % of the 5.05 % Carnot limit."""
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
        """48 kJ/kg between 9.07 and 5.66 bar with an 82 % turbine.

        Pure ammonia gives 49 between its saturation pressures at 24 and 9 degC.
        """
        _, _, states, _ = _mixture_run('kalina', 0.95, 0.30)
        assert states['p_evap'] == pytest.approx(9.068, abs=0.005)
        assert states['p_cond'] == pytest.approx(5.661, abs=0.005)
        assert states['h_6'] - states['h_10'] == pytest.approx(48.5, abs=1.0)


class TestUeharaTopology:
    """Uehara bleeds vapour between the turbine stages into a feed heater, so
    the condenser carries less and leaner flow than the evaporator."""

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
        # h_15 can round to just below saturation; its temperature is still T_sat.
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
        """``uehara_extraction_ratio`` overrides the saturated-heater rule; 0 is near Kalina."""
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
        assert Q_evap + Q_cond == pytest.approx(turbine - pump, rel=1e-10)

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
        """Boiling 30 % of a 95 % solution glides under 1 K; boiling 70 % glides 3-5 K."""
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
        """A condenser pressure below the bubble pressure gives NaN."""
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
        """Cached states are keyed on turbine efficiency, split ratio and composition."""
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
    """Antoine saturation pressures of the pure components."""

    def test_nh3_saturation_pressure_at_otec_temps(self):
        from otex.core.mixtures import AmmoniaWaterMixture
        m = AmmoniaWaterMixture()
        # NH3 saturates at 4.30 bar at 0 degC, 8.57 at 20 degC and 11.67 at 30 degC.
        p_0  = m._P_sat_NH3(273.15)
        p_20 = m._P_sat_NH3(293.15)
        p_30 = m._P_sat_NH3(303.15)
        assert 4.0 < p_0  < 5.0,  f"NH3 P_sat(0 C)={p_0:.2f} bar (expected ~4.3)"
        assert 8.0 < p_20 < 9.5,  f"NH3 P_sat(20 C)={p_20:.2f} bar (expected ~8.6)"
        assert 10.5 < p_30 < 13,  f"NH3 P_sat(30 C)={p_30:.2f} bar (expected ~11.7)"

    def test_nh3_saturation_temperature_inverse_round_trip(self):
        from otex.core.mixtures import AmmoniaWaterMixture
        m = AmmoniaWaterMixture()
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
    """Open-cycle Q_evap counts only the flashed steam, not the whole warm-water flow."""

    def test_open_cycle_q_evap_is_not_575_gw(self):
        from otex.core.cycles import RankineOpenCycle
        c = RankineOpenCycle()
        inputs = {
            "eff_isen_turb": 0.82, "eff_isen_pump": 0.80,
            "eff_pump_NH3_mech": 0.95, "p_gross": -100000,
        }
        # Placeholder ammonia pressures; the open cycle ignores them.
        s = c.calculate_cycle_states(24.0, 9.0, 9.7, 6.1, inputs)
        m = c.calculate_mass_flow(-100000, s)
        Q_evap, Q_cond = c.calculate_heat_transfer(m, s)
        Q_evap_val = float(np.atleast_1d(Q_evap)[0])
        # 100 MW gross at about 3 % efficiency needs a few GW of heat.
        assert 1e6 < Q_evap_val < 5e6, (
            f"Q_evap={Q_evap_val/1e3:.0f} MW out of physical range "
            "for 100 MW open OTEC (expected 2-4 GW)"
        )

    def test_open_cycle_thermal_efficiency_is_physical(self):
        from otex.core.cycles import RankineOpenCycle
        c = RankineOpenCycle()
        inputs = {
            "eff_isen_turb": 0.82, "eff_isen_pump": 0.80,
            "eff_pump_NH3_mech": 0.95, "p_gross": -100000,
        }
        s = c.calculate_cycle_states(24.0, 9.0, 9.7, 6.1, inputs)
        m = c.calculate_mass_flow(-100000, s)
        Q_evap, _ = c.calculate_heat_transfer(m, s)
        eta_thermal = 100000 / float(np.atleast_1d(Q_evap)[0])
        # Open OTEC is reported at 2-4 % thermal efficiency.
        assert 0.02 < eta_thermal < 0.06, (
            f"Open cycle thermal eta={eta_thermal:.4f} outside literature band"
        )

    def test_open_cycle_methods_match_the_plant(self):
        """Steam flow, duties and vacuum power are those the plant sizes."""
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_open')
        inputs['dist_shore'] = np.array([20.0])
        plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')
        cycle = inputs['thermodynamic_cycle']
        states = cycle.calculate_cycle_states(plant['T_evap_nom'], plant['T_cond_nom'],
                                              plant['p_evap_nom'], plant['p_cond_nom'], inputs)
        m = cycle.calculate_mass_flow(inputs['p_gross'], states)
        Q_evap, Q_cond = cycle.calculate_heat_transfer(m, states)
        assert m == pytest.approx(plant['m_NH3_nom'])
        assert Q_evap == pytest.approx(plant['Q_evap_nom'])
        assert Q_cond == pytest.approx(plant['Q_cond_nom'])
        assert cycle.calculate_pump_power(m, states, inputs) == pytest.approx(cycle.vacuum_pump_factor * 50000)


class TestOpenCycleWater:
    """The open cycle's linear water properties against IAPWS-95 (CoolProp)."""

    def test_isentropic_drop_and_work_per_heat(self):
        CP = pytest.importorskip('CoolProp.CoolProp')
        from otex.core.cycles import RankineOpenCycle
        T_flash = np.array([18.0, 22.0, 26.0, 30.0, 12.0])
        T_cond = np.array([6.0, 10.0, 12.0, 14.0, 4.0])
        states = RankineOpenCycle().calculate_cycle_states(T_flash, T_cond, None, None, {'eff_isen_turb': 1.0})
        h_g = CP.PropsSI('H', 'T', T_flash + 273.15, 'Q', 1, 'Water')
        s_g = CP.PropsSI('S', 'T', T_flash + 273.15, 'Q', 1, 'Water')
        h_f = CP.PropsSI('H', 'T', T_flash + 273.15, 'Q', 0, 'Water')
        p_cond = CP.PropsSI('P', 'T', T_cond + 273.15, 'Q', 1, 'Water')
        drop = (h_g - CP.PropsSI('H', 'P', p_cond, 'S', s_g, 'Water')) / 1e3
        otex_drop = states['h_3'] - states['h_4']
        np.testing.assert_allclose(otex_drop, drop, rtol=1e-3)
        np.testing.assert_allclose(otex_drop / (states['h_3'] - states['h_2']), drop / ((h_g - h_f) / 1e3), rtol=1e-4)


class TestHybridCycle:
    """The hybrid's closed loop and flash stage."""

    def test_hybrid_methods_match_the_plant(self):
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_hybrid')
        inputs['dist_shore'] = np.array([20.0])
        plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')
        cycle = inputs['thermodynamic_cycle']
        states = cycle.calculate_cycle_states(plant['T_evap_nom'], plant['T_cond_nom'],
                                              plant['p_evap_nom'], plant['p_cond_nom'], inputs)
        m = cycle.calculate_mass_flow(inputs['p_gross'], states)
        Q_evap, Q_cond = cycle.calculate_heat_transfer(m, states)
        assert m == pytest.approx(plant['m_NH3_nom'])
        assert Q_evap == pytest.approx(plant['Q_evap_nom'])
        assert Q_cond == pytest.approx(plant['Q_cond_nom'])
        assert cycle.calculate_pump_power(m, states, inputs) == pytest.approx(plant['p_pump_NH3_nom'])

    @staticmethod
    def _flash_plant():
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_hybrid')
        inputs['dist_shore'] = np.array([20.0, 20.0])
        plant = otec_sizing(np.array([28.0, 25.0]), np.array([5.0, 6.0]), 3.0, 3.0, inputs, 'low_cost')
        return inputs, plant

    def test_flash_stage_uses_the_temperature_difference_left(self):
        """The steam forms and condenses at one temperature, a pinch from each
        seawater outlet, and carries the heat the warm water gives up."""
        inputs, plant = self._flash_plant()
        cp = inputs['cp_water']
        T_WW_in, T_CW_in = np.array([25.0, 22.0]), np.array([8.0, 9.0])
        T_sat = plant['T_flash_nom']
        T_WW_out = T_sat + inputs['T_pinch_WW']
        T_CW_out = T_sat - inputs['T_pinch_CW']
        np.testing.assert_allclose(plant['Q_flash_nom'], plant['m_WW_nom'] * cp * (T_WW_in - T_WW_out), rtol=1e-12)
        np.testing.assert_allclose(plant['Q_flash_nom'], plant['m_CW_nom'] * cp * (T_CW_out - T_CW_in), rtol=1e-12)
        CP = pytest.importorskip('CoolProp.CoolProp')
        latent = np.array([CP.PropsSI('H', 'T', T + 273.15, 'Q', 1, 'Water') - CP.PropsSI('H', 'T', T + 273.15, 'Q', 0, 'Water')
                           for T in T_sat]) / 1000.0
        # The open cycle's linear fit of the latent heat.
        np.testing.assert_allclose(plant['m_water_nom'] * latent, plant['Q_flash_nom'], rtol=1e-3)
        # Condenser area from the log-mean temperature difference.
        lmtd = (T_CW_out - T_CW_in) / np.log((T_sat - T_CW_in) / (T_sat - T_CW_out))
        np.testing.assert_allclose(plant['A_flash_cond'] * inputs['U_steam_cond'] * lmtd, plant['Q_flash_nom'], rtol=1e-9)

    def test_flash_stage_operation_at_design_gives_the_design(self):
        from otex.plant.flash import flash_stage_operation
        inputs, plant = self._flash_plant()
        T_WW_in, T_CW_in = np.array([[25.0, 22.0]]), np.array([[8.0, 9.0]])
        op = flash_stage_operation(plant, T_WW_in, T_CW_in, plant['m_WW_nom'][None, :], plant['m_CW_nom'][None, :], inputs)
        np.testing.assert_allclose(op['T_flash'][0], plant['T_flash_nom'], rtol=1e-12)
        np.testing.assert_allclose(op['m_water'][0], plant['m_water_nom'], rtol=1e-12)

    def test_flash_stage_is_paid_for(self):
        """The flash chamber and the steam condenser add to the closed loop's
        CAPEX, the fresh water is credited and the turbine is unchanged."""
        from otex.economics.costs import capex_opex_lcoe
        inputs, plant = self._flash_plant()
        with_flash = capex_opex_lcoe(plant, inputs, 'low_cost')[0]
        closed_only = {k: v for k, v in plant.items() if k not in ('m_water_nom', 'm_WW_flash_nom', 'A_flash_cond')}
        without = capex_opex_lcoe(closed_only, inputs, 'low_cost')[0]
        for key in ('evap_CAPEX', 'cond_CAPEX'):
            assert np.all(with_flash[key] > without[key]), key
        np.testing.assert_array_equal(with_flash['turbine_CAPEX'], without['turbine_CAPEX'])
        m3_per_year = plant['m_water_nom'] / 1000.0 * 3600 * 8760 * inputs['availability_factor']
        np.testing.assert_allclose(with_flash['water_credit'], inputs['water_price'] * m3_per_year, rtol=1e-12)


class TestOpenCycleCosts:
    """The open cycle's turbine and flash evaporator (Vega 2023, App. 6)."""

    def test_reference_turbine_passes_its_exhaust_steam(self):
        from otex.core.fluids import water_saturation_temperature, water_vapour_volume
        from otex.economics.cost_schemes import LOW_COST
        T_exhaust = water_saturation_temperature(0.0129)
        assert 26.08 * 0.98 * water_vapour_volume(T_exhaust) == pytest.approx(LOW_COST.steam_turbine_unit_flow, rel=1e-3)

    def test_vapour_volume_matches_iapws95(self):
        CP = pytest.importorskip('CoolProp.CoolProp')
        from otex.core.fluids import water_vapour_volume
        for T in (5.0, 10.0, 20.0, 30.0):
            v = 1.0 / CP.PropsSI('D', 'T', T + 273.15, 'Q', 1, 'Water')
            assert water_vapour_volume(T) == pytest.approx(v, rel=2.5e-3)

    def test_turbine_and_evaporator_scale_with_their_flows(self):
        from otex.config import parameters_and_constants
        from otex.economics.cost_schemes import LOW_COST
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-20000, cycle_type='rankine_open')
        inputs['dist_shore'] = np.array([20.0])
        plant = otec_sizing(np.array([27.0]), np.array([5.0]), 3.0, 3.0, inputs, 'low_cost')
        costs = capex_opex_lcoe(plant, inputs, 'low_cost')[0]
        assert costs['turbine_CAPEX'] == pytest.approx(
            LOW_COST.steam_turbine_unit_cost * plant['V_steam_exit_nom'][0] / LOW_COST.steam_turbine_unit_flow)
        assert costs['evap_CAPEX'] == pytest.approx(LOW_COST.flash_evaporator_coeff * plant['m_WW_nom'][0])
        assert plant['m_water_nom'][0] == pytest.approx(plant['m_NH3_nom'][0])
