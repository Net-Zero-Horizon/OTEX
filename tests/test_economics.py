# -*- coding: utf-8 -*-
"""
Tests for otex.economics module.
"""

import pytest
import numpy as np
from dataclasses import replace
from otex.config import parameters_and_constants, Economics, OTEXConfig
from otex.economics import CostScheme, LOW_COST, HIGH_COST, get_cost_scheme


class TestEconomicsConfig:

    def test_default_lifetime(self):
        """The default lifetime is 30 years."""
        econ = Economics()
        assert econ.lifetime_years == 30

    def test_default_discount_rate(self):
        """The default discount rate is 10 %."""
        econ = Economics()
        assert econ.discount_rate == 0.10

    def test_crf_calculation(self):
        """The CRF is r (1 + r)^n / ((1 + r)^n - 1)."""
        econ = Economics(lifetime_years=30, discount_rate=0.10)
        crf = econ.crf

        r = 0.10
        n = 30
        expected_crf = r * (1 + r)**n / ((1 + r)**n - 1)

        assert abs(crf - expected_crf) < 1e-10

    def test_crf_different_parameters(self):
        """Different lifetimes and rates give different CRFs."""
        econ1 = Economics(lifetime_years=20, discount_rate=0.08)
        econ2 = Economics(lifetime_years=30, discount_rate=0.10)

        assert econ1.crf != econ2.crf

    def test_availability_factor(self):
        """Default availability is about 91.3 % (8000 of 8760 hours)."""
        econ = Economics()
        assert 0.90 < econ.availability < 0.92


class TestCostLevel:

    def test_low_cost_pipe_material(self):
        """Low cost uses HDPE pipes."""
        inputs = parameters_and_constants(cost_level='low_cost')

        # HDPE pipe is about 960 kg/m³
        assert inputs['rho_pipe'] < 1000

    def test_high_cost_pipe_material(self):
        """High cost uses FRP pipes."""
        inputs = parameters_and_constants(cost_level='high_cost')

        # FRP density is ~1016 kg/m³
        assert inputs['rho_pipe'] > 1000

    def test_cost_level_in_inputs(self):
        """The inputs dict carries the cost level."""
        inputs_low = parameters_and_constants(cost_level='low_cost')
        inputs_high = parameters_and_constants(cost_level='high_cost')

        assert inputs_low['cost_level'] == 'low_cost'
        assert inputs_high['cost_level'] == 'high_cost'


class TestCostScheme:
    """Built-in and custom cost schemes."""

    def test_get_cost_scheme_returns_low_cost(self):
        """get_cost_scheme('low_cost') returns the LOW_COST singleton."""
        assert get_cost_scheme('low_cost') is LOW_COST

    def test_get_cost_scheme_returns_high_cost(self):
        """get_cost_scheme('high_cost') returns the HIGH_COST singleton."""
        assert get_cost_scheme('high_cost') is HIGH_COST

    def test_get_cost_scheme_passthrough(self):
        """get_cost_scheme passes a CostScheme through unchanged."""
        custom = CostScheme(turbine_coeff=400.0)
        assert get_cost_scheme(custom) is custom

    def test_get_cost_scheme_invalid_string(self):
        """An unknown name raises ValueError mentioning CostScheme."""
        with pytest.raises(ValueError, match='CostScheme'):
            get_cost_scheme('nonexistent_scheme')

    def test_get_cost_scheme_invalid_type(self):
        """Any other argument type raises TypeError."""
        with pytest.raises(TypeError):
            get_cost_scheme(42)

    def test_builtin_schemes_differ(self):
        """LOW_COST and HIGH_COST differ."""
        assert LOW_COST.turbine_coeff != HIGH_COST.turbine_coeff
        assert LOW_COST.pipes_coeff != HIGH_COST.pipes_coeff
        assert LOW_COST.opex_fraction != HIGH_COST.opex_fraction
        assert LOW_COST.pipe_density != HIGH_COST.pipe_density

    def test_custom_scheme_from_scratch(self):
        """Economics accepts a CostScheme built from scratch."""
        custom = CostScheme(
            turbine_coeff=400.0,
            opex_fraction=0.04,
            pipe_density=1000.0,
        )
        econ = Economics(cost_level=custom)
        assert econ.cost_level is custom

    def test_derived_scheme_with_replace(self):
        """replace() gives a new CostScheme with only the named field changed."""
        modified = replace(LOW_COST, turbine_coeff=999.0)
        assert modified.turbine_coeff == 999.0
        assert modified.opex_fraction == LOW_COST.opex_fraction
        assert modified is not LOW_COST

    def test_custom_scheme_pipe_density_in_legacy_dict(self):
        """A custom pipe_density reaches the inputs dict as rho_pipe."""
        custom = replace(LOW_COST, pipe_density=1050.0)
        inputs = parameters_and_constants(cost_level=custom)
        assert inputs['rho_pipe'] == pytest.approx(1050.0)

    def test_custom_scheme_stored_in_inputs(self):
        """The inputs dict stores the CostScheme itself under 'cost_level'."""
        custom = CostScheme(turbine_coeff=500.0)
        inputs = parameters_and_constants(cost_level=custom)
        assert inputs['cost_level'] is custom

    def test_otexconfig_accepts_cost_scheme(self):
        """OTEXConfig accepts a CostScheme as economics.cost_level."""
        custom = replace(HIGH_COST, opex_fraction=0.06)
        config = OTEXConfig(economics=Economics(cost_level=custom))
        legacy = config.to_legacy_dict()
        assert legacy['rho_pipe'] == pytest.approx(HIGH_COST.pipe_density)


class TestEconomicInputs:

    def test_crf_in_inputs(self):
        """The inputs dict has a positive CRF."""
        inputs = parameters_and_constants()

        assert 'crf' in inputs
        assert inputs['crf'] > 0

    def test_lifetime_in_inputs(self):
        """The inputs dict has a 30-year lifetime."""
        inputs = parameters_and_constants()

        assert 'lifetime' in inputs
        assert inputs['lifetime'] == 30

    def test_discount_rate_in_inputs(self):
        """The inputs dict has a 10 % discount rate."""
        inputs = parameters_and_constants()

        assert 'discount_rate' in inputs
        assert inputs['discount_rate'] == 0.10


class TestTransmissionThreshold:
    """AC/DC transmission threshold."""

    def test_threshold_value(self):
        """The default threshold is 50 km."""
        inputs = parameters_and_constants()

        assert inputs['threshold_AC_DC'] == 50.0

    def test_transmission_efficiency_default_threshold(self):
        """AC formula up to 50 km, DC beyond, for any array shape."""
        pytest.importorskip('netCDF4')
        from otex.data.cmems import transmission_efficiency

        dist = np.array([[0.0, 20.0, 50.0, 60.0, 200.0]])
        eff = transmission_efficiency(dist, 50.0)

        assert eff.shape == dist.shape
        np.testing.assert_allclose(
            eff[0, :3], 0.979 - 1e-6 * dist[0, :3]**2 - 9e-5 * dist[0, :3])
        np.testing.assert_allclose(eff[0, 3:], 0.964 - 8e-5 * dist[0, 3:])

    def test_transmission_efficiency_custom_threshold(self):
        """A threshold other than 50 km moves the AC/DC switch."""
        pytest.importorskip('netCDF4')
        from otex.data.cmems import transmission_efficiency

        dist = np.array([[40.0, 60.0, 90.0]])
        eff = transmission_efficiency(dist, 80.0)

        np.testing.assert_allclose(
            eff[0, :2], 0.979 - 1e-6 * dist[0, :2]**2 - 9e-5 * dist[0, :2])
        np.testing.assert_allclose(eff[0, 2], 0.964 - 8e-5 * 90.0)

    def test_cable_cost_follows_threshold(self):
        """Cable CAPEX switches from AC to DC at ``threshold_AC_DC``."""
        from otex.plant.sizing import otec_sizing
        from otex.economics.costs import capex_opex_lcoe

        def cable_per_kw(threshold):
            inputs = parameters_and_constants(p_gross=-50000)
            inputs['threshold_AC_DC'] = threshold
            inputs['dist_shore'] = np.array([60.0])
            inputs['eff_trans'] = 0.96
            plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0,
                                inputs, 'low_cost')
            costs = capex_opex_lcoe(plant, inputs, 'low_cost')[0]
            return costs['cable_CAPEX'] / 50000

        assert cable_per_kw(50.0) == pytest.approx((2.2 * 60 + 387.8) * 1.10411)
        assert cable_per_kw(80.0) == pytest.approx((8.5 * 60 + 56.8) * 1.10411)


class TestLCOECalculation:
    """LCOE inputs and the capital recovery factor."""

    def test_lcoe_components_available(self):
        """The inputs dict has what the LCOE needs."""
        inputs = parameters_and_constants()

        required_keys = [
            'crf',
            'availability_factor',
            'lifetime',
        ]

        for key in required_keys:
            assert key in inputs, f"Missing key: {key}"

    def test_higher_crf_means_higher_cost(self):
        """A shorter lifetime or a higher discount rate raises the CRF."""
        econ_short = Economics(lifetime_years=15, discount_rate=0.10)
        econ_long = Economics(lifetime_years=30, discount_rate=0.10)

        assert econ_short.crf > econ_long.crf

        econ_low_dr = Economics(lifetime_years=30, discount_rate=0.05)
        econ_high_dr = Economics(lifetime_years=30, discount_rate=0.15)

        assert econ_high_dr.crf > econ_low_dr.crf


class TestQuickstartWorkflow:
    """The configure -> size -> cost path shown in the quickstart docs."""

    @staticmethod
    def _run(dist_shore, eff_trans):
        from otex.plant.sizing import otec_sizing
        from otex.economics.costs import capex_opex_lcoe
        inputs = parameters_and_constants(p_gross=-50000, cost_level='low_cost')
        inputs['dist_shore'] = dist_shore
        inputs['eff_trans'] = eff_trans
        plant = otec_sizing(np.array([28.0]), np.array([5.0]), 3.0, 3.0,
                            inputs, 'low_cost')
        return capex_opex_lcoe(plant, inputs, 'low_cost')

    def test_single_site_costs_are_finite_scalars(self):
        """Every cost component is a scalar that formats with ``:,.1f``, and LCOE is finite."""
        costs, capex, opex, lcoe = self._run(np.array([20.0]), 0.977)

        components = {k: v for k, v in costs.items() if k != 'installation_type'}
        assert [k for k, v in components.items() if np.ndim(v) != 0] == []
        for value in components.values():
            f"{value:,.1f}"
        assert np.isfinite(lcoe[0]) and lcoe[0] > 0

        parts = sum(v for k, v in components.items() if k.endswith('_CAPEX'))
        assert parts == pytest.approx(capex[0])

    def test_multi_site_1d_costs_cover_every_site(self):
        """1-D inputs with several sites return one value per site for every component."""
        from otex.plant.sizing import otec_sizing
        from otex.economics.costs import capex_opex_lcoe
        inputs = parameters_and_constants(p_gross=-50000, cost_level='low_cost')
        inputs['dist_shore'] = np.array([20.0, 40.0, 60.0])
        inputs['eff_trans'] = np.array([0.977, 0.974, 0.959])
        plant = otec_sizing(np.array([28.0, 27.0, 29.0]),
                            np.array([5.0, 5.0, 4.5]), 3.0, 3.0,
                            inputs, 'low_cost')
        costs, capex, opex, lcoe = capex_opex_lcoe(plant, inputs, 'low_cost')

        components = {k: v for k, v in costs.items() if k != 'installation_type'}
        assert {np.shape(v) for v in components.values()} == {(3,)}
        np.testing.assert_allclose(costs['LCOE'], lcoe)
        np.testing.assert_allclose(costs['OPEX'], opex)
        parts = sum(v for k, v in components.items() if k.endswith('_CAPEX'))
        np.testing.assert_allclose(parts, capex)
        # Cable cost follows distance, so the three sites must differ.
        assert len(set(np.round(costs['cable_CAPEX']))) == 3

    def test_regional_shapes_keep_per_site_vectors(self):
        """2-D ``dist_shore`` (1, n_sites) still yields (n_sites,) entries."""
        costs, capex, _, _ = self._run(np.array([[20.0]]), np.array([[0.977]]))

        assert np.shape(capex) == (1, 1)
        assert np.shape(costs['pump_CAPEX']) == (1,)
        assert np.shape(costs['pipes_CAPEX']) == (1,)
        assert np.shape(costs['turbine_CAPEX']) == (1,)


class TestTimeSeriesAggregation:
    """Per-year aggregation for the NPV economics."""

    def test_aggregate_p_net_by_year_3_years(self):
        import pandas as pd
        from otex.economics.timeseries import aggregate_p_net_by_year

        ts = pd.date_range('2020-01-01', '2022-12-31', freq='D')
        n = len(ts)
        p_net = np.zeros((n, 2))
        for i, year in enumerate([2020, 2021, 2022]):
            mask = ts.year == year
            p_net[mask, 0] = -100.0 * (i + 1)
            p_net[mask, 1] = -50.0 * (i + 1)

        p_by_year, years = aggregate_p_net_by_year(p_net, ts)
        assert years == [2020, 2021, 2022]
        assert p_by_year.shape == (3, 2)
        np.testing.assert_allclose(p_by_year[:, 0], [-100, -200, -300])
        np.testing.assert_allclose(p_by_year[:, 1], [-50, -100, -150])

    def test_aggregate_p_net_rejects_1d(self):
        import pandas as pd
        from otex.economics.timeseries import aggregate_p_net_by_year

        with pytest.raises(ValueError, match="2-D"):
            aggregate_p_net_by_year(
                np.zeros(365),
                pd.date_range('2020-01-01', periods=365),
            )

    def test_annual_energy_kwh_accounts_for_leap_year(self):
        from otex.economics.timeseries import annual_energy_kwh

        # Constant -100 kW. 2020 is leap, 2021 is not.
        p = np.array([[-100.0], [-100.0]])
        e = annual_energy_kwh(p, [2020, 2021], availability_factor=1.0)
        assert e[0, 0] == 100 * 8784
        assert e[1, 0] == 100 * 8760
        assert e[0, 0] - e[1, 0] == 100 * 24

    def test_annual_energy_applies_availability(self):
        from otex.economics.timeseries import annual_energy_kwh

        p = np.array([[-100.0]])
        e_full = annual_energy_kwh(p, [2021], availability_factor=1.0)
        e_partial = annual_energy_kwh(p, [2021], availability_factor=0.9)
        np.testing.assert_allclose(e_partial, 0.9 * e_full)


class TestDegradationModels:
    """Constant, logistic and step degradation."""

    def test_constant_degradation_year_zero_is_one(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='constant', rate=0.005)
        f = degradation_factor(30, cfg)
        assert f.shape == (30,)
        assert f[0] == 1.0
        np.testing.assert_allclose(f[1], 0.995)
        np.testing.assert_allclose(f[10], 0.995 ** 10)

    def test_constant_zero_rate_means_no_degradation(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='constant', rate=0.0)
        f = degradation_factor(30, cfg)
        np.testing.assert_array_equal(f, np.ones(30))

    def test_constant_rejects_invalid_rate(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        with pytest.raises(ValueError, match="rate"):
            degradation_factor(30, DegradationConfig(model='constant', rate=1.0))
        with pytest.raises(ValueError, match="rate"):
            degradation_factor(30, DegradationConfig(model='constant', rate=-0.1))

    def test_logistic_monotonically_decreasing(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='logistic', logistic_L=0.3,
                                logistic_k=0.3, logistic_t0=15.0)
        f = degradation_factor(30, cfg)
        assert np.all(np.diff(f) <= 0), "logistic must be monotonically non-increasing"
        # At t0 the factor is close to 1 - L/2.
        assert abs(f[15] - (1 - 0.3 / 2)) < 0.05

    def test_logistic_saturates_to_1_minus_L(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='logistic', logistic_L=0.3,
                                logistic_k=1.0, logistic_t0=10.0)
        f = degradation_factor(50, cfg)
        # By year 50 the sigmoid is near its asymptote.
        np.testing.assert_allclose(f[-1], 0.7, atol=0.01)

    def test_step_drops_apply_at_scheduled_years(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='step',
                                step_years=[10, 20], step_drops=[0.05, 0.05])
        f = degradation_factor(30, cfg)
        # Years 0..9 are unaffected.
        np.testing.assert_array_equal(f[:10], np.ones(10))
        # Years 10..19: 5% loss.
        np.testing.assert_allclose(f[10:20], 0.95)
        # Years 20+: another 5% loss compounded.
        np.testing.assert_allclose(f[20:], 0.95 * 0.95)

    def test_step_lengths_must_match(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig(model='step',
                                step_years=[10, 20], step_drops=[0.05])
        with pytest.raises(ValueError, match="same length"):
            degradation_factor(30, cfg)

    def test_unknown_model_raises(self):
        from otex.economics.degradation import DegradationConfig, degradation_factor
        cfg = DegradationConfig()
        cfg.model = 'wibble'  # type: ignore[assignment]
        with pytest.raises(ValueError, match="Unknown degradation model"):
            degradation_factor(30, cfg)


class TestOpexEscalation:
    """OPEX escalation models."""

    def test_flat_returns_ones(self):
        from otex.economics.degradation import (
            OpexEscalationConfig, opex_escalation_factor,
        )
        f = opex_escalation_factor(30, OpexEscalationConfig(model='flat'))
        np.testing.assert_array_equal(f, np.ones(30))

    def test_fixed_rate_geometric(self):
        from otex.economics.degradation import (
            OpexEscalationConfig, opex_escalation_factor,
        )
        f = opex_escalation_factor(
            30, OpexEscalationConfig(model='fixed_rate', rate=0.02)
        )
        assert f[0] == 1.0
        np.testing.assert_allclose(f[1], 1.02)
        np.testing.assert_allclose(f[10], 1.02 ** 10)

    def test_indexed_uses_user_array(self):
        from otex.economics.degradation import (
            OpexEscalationConfig, opex_escalation_factor,
        )
        custom = [1.0, 1.1, 1.2, 1.3, 1.4]
        f = opex_escalation_factor(
            5, OpexEscalationConfig(model='indexed', index=custom)
        )
        np.testing.assert_array_equal(f, np.array(custom))

    def test_indexed_length_must_match_lifetime(self):
        from otex.economics.degradation import (
            OpexEscalationConfig, opex_escalation_factor,
        )
        cfg = OpexEscalationConfig(model='indexed', index=[1.0, 1.1])
        with pytest.raises(ValueError, match="length"):
            opex_escalation_factor(5, cfg)

    def test_indexed_requires_index(self):
        from otex.economics.degradation import (
            OpexEscalationConfig, opex_escalation_factor,
        )
        with pytest.raises(ValueError, match="requires"):
            opex_escalation_factor(5, OpexEscalationConfig(model='indexed'))


class TestCyclicExtrapolation:
    """Cyclic extension of simulated years over the lifetime."""

    def test_extends_short_simulation_to_full_lifetime(self):
        from otex.economics.degradation import extrapolate_cyclic
        p = np.array([[-100, -200], [-110, -210], [-120, -220]])
        out = extrapolate_cyclic(p, lifetime_years=10)
        assert out.shape == (10, 2)
        np.testing.assert_array_equal(out[:3], p)
        # Year 3 wraps back to year 0.
        np.testing.assert_array_equal(out[3], p[0])
        np.testing.assert_array_equal(out[6], p[0])

    def test_truncates_long_simulation(self):
        from otex.economics.degradation import extrapolate_cyclic
        p = np.arange(40).reshape(20, 2).astype(np.float64)
        out = extrapolate_cyclic(p, lifetime_years=5)
        assert out.shape == (5, 2)
        np.testing.assert_array_equal(out, p[:5])


class TestLcoeNpv:
    """Multi-year NPV LCOE."""

    def _make_inputs(self, lifetime=30, discount=0.10, avail=1.0,
                     deg_cfg=None, esc_cfg=None):
        from otex.economics.degradation import (
            DegradationConfig, OpexEscalationConfig,
        )
        return {
            'lifetime': lifetime,
            'discount_rate': discount,
            'availability_factor': avail,
            'degradation_config': deg_cfg or DegradationConfig(rate=0.0),
            'opex_escalation_config': esc_cfg or OpexEscalationConfig(model='flat'),
        }

    def test_lcoe_npv_basic_shape(self):
        from otex.economics.costs import lcoe_npv
        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        p_by_year = np.array([[-10000.0]])  # 1 year, 1 site, 10 MW
        result = lcoe_npv(plant, self._make_inputs(), p_by_year, [2020])
        assert result.shape == (1,)
        assert result[0] > 0

    def test_lcoe_npv_matches_legacy_when_zero_degradation_zero_escalation(self):
        """Without degradation, escalation or leap years the NPV LCOE equals the CRF formula."""
        from otex.economics.costs import lcoe_npv
        from otex.config import Economics
        from otex.economics.degradation import (
            DegradationConfig, OpexEscalationConfig,
        )

        capex, opex = 1e8, 1e6
        plant = {'CAPEX': np.array([capex]), 'OPEX': np.array([opex])}
        p_by_year = np.array([[-10000.0]])

        inputs = {
            'lifetime': 30,
            'discount_rate': 0.10,
            'availability_factor': 1.0,
            'degradation_config': DegradationConfig(model='constant', rate=0.0),
            'opex_escalation_config': OpexEscalationConfig(model='flat'),
        }

        # 2021 has no leap day, matching the 8760-hour formula.
        npv_lcoe = lcoe_npv(plant, inputs, p_by_year, [2021])

        econ = Economics(lifetime_years=30, discount_rate=0.10)
        legacy_lcoe = (capex * econ.crf + opex) * 100 / (10000 * 1.0 * 8760)

        np.testing.assert_allclose(npv_lcoe[0], legacy_lcoe, rtol=1e-6)

    def test_lcoe_increases_with_degradation(self):
        from otex.economics.costs import lcoe_npv
        from otex.economics.degradation import DegradationConfig

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        p_by_year = np.array([[-10000.0]])

        no_deg = self._make_inputs(deg_cfg=DegradationConfig(rate=0.0))
        with_deg = self._make_inputs(deg_cfg=DegradationConfig(rate=0.01))

        lcoe_no = lcoe_npv(plant, no_deg, p_by_year, [2021])
        lcoe_yes = lcoe_npv(plant, with_deg, p_by_year, [2021])

        assert lcoe_yes[0] > lcoe_no[0], \
            "Degradation should reduce delivered energy and raise LCOE"

    def test_lcoe_increases_with_opex_escalation(self):
        from otex.economics.costs import lcoe_npv
        from otex.economics.degradation import OpexEscalationConfig

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        p_by_year = np.array([[-10000.0]])

        flat = self._make_inputs(esc_cfg=OpexEscalationConfig(model='flat'))
        rising = self._make_inputs(
            esc_cfg=OpexEscalationConfig(model='fixed_rate', rate=0.02)
        )

        lcoe_flat = lcoe_npv(plant, flat, p_by_year, [2021])
        lcoe_rising = lcoe_npv(plant, rising, p_by_year, [2021])

        assert lcoe_rising[0] > lcoe_flat[0]

    def test_lcoe_npv_uses_multiyear_average_correctly(self):
        """Three identical non-leap years give the same LCOE as one of them."""
        from otex.economics.costs import lcoe_npv
        from otex.economics.degradation import (
            DegradationConfig, OpexEscalationConfig,
        )

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        # Same power in three non-leap years.
        p_3yr = np.array([[-10000.0], [-10000.0], [-10000.0]])
        p_1yr = np.array([[-10000.0]])

        inputs = {
            'lifetime': 30,
            'discount_rate': 0.10,
            'availability_factor': 1.0,
            'degradation_config': DegradationConfig(rate=0.0),
            'opex_escalation_config': OpexEscalationConfig(model='flat'),
        }

        lcoe_3 = lcoe_npv(plant, inputs, p_3yr, [2021, 2022, 2023])
        lcoe_1 = lcoe_npv(plant, inputs, p_1yr, [2021])
        np.testing.assert_allclose(lcoe_3[0], lcoe_1[0], rtol=1e-6)

    def test_lcoe_npv_handles_2d_capex_opex_shape(self):
        """CAPEX and OPEX of shape (1, n_sites), as capex_opex_lcoe stores them, give a 1-D LCOE."""
        from otex.economics.costs import lcoe_npv
        plant = {
            'CAPEX': np.array([[1e8, 1.5e8, 2e8]]),  # shape (1, 3)
            'OPEX': np.array([[1e6, 1.5e6, 2e6]]),   # shape (1, 3)
        }
        p_by_year = np.full((4, 3), -10000.0)        # 4 years, 3 sites
        result = lcoe_npv(plant, self._make_inputs(), p_by_year,
                          [2020, 2021, 2022, 2023])
        assert result.shape == (3,), \
            f"Expected (3,), got {result.shape} — broadcasting bug"

    def test_lcoe_npv_rejects_non_positive_energy(self):
        from otex.economics.costs import lcoe_npv

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        # Positive p_net means the plant consumes power.
        p_by_year = np.array([[+10000.0]])

        with pytest.raises(ValueError, match="non-positive"):
            lcoe_npv(plant, self._make_inputs(), p_by_year, [2021])


class TestWaterCredit:
    """Fresh water of the open and hybrid cycles lowers the LCOE by its value."""

    def test_npv_and_crf_credit_the_same_water(self):
        from otex.config import Economics
        from otex.economics.costs import lcoe_crf, lcoe_npv
        from otex.economics.degradation import DegradationConfig, OpexEscalationConfig
        econ = Economics()
        inputs = {'lifetime': econ.lifetime_years, 'discount_rate': econ.discount_rate, 'crf': econ.crf,
                  'availability_factor': 0.9, 'water_price': 0.5,
                  'degradation_config': DegradationConfig(model='constant', rate=0.0),
                  'opex_escalation_config': OpexEscalationConfig(model='flat')}
        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        p_net, water = np.array([[-10000.0]]), np.array([[300.0]])
        energy = 10000.0 * 0.9 * 8760
        credit = 0.5 * 300.0 / 1000.0 * 3600 * 8760 * 0.9 * 100 / energy
        dry = lcoe_npv(plant, inputs, p_net, [2021])
        assert dry - lcoe_npv(plant, inputs, p_net, [2021], water) == pytest.approx(credit)
        assert lcoe_crf(plant, inputs, p_net) - lcoe_crf(plant, inputs, p_net, water) == pytest.approx(credit)
        assert lcoe_crf(plant, inputs, p_net, water) == pytest.approx(dry - credit)


class TestOnshoreCosts:
    """Building, deployment, grid connection and intake works of a coastal plant."""

    @staticmethod
    def _costs(installation_type, cost_level='low_cost'):
        from otex.economics.costs import capex_opex_lcoe
        from otex.plant.sizing import otec_sizing
        inputs = parameters_and_constants(p_gross=-20000, installation_type=installation_type)
        inputs['dist_shore'] = np.array([2.0])
        plant = otec_sizing(np.array([27.0]), np.array([5.0]), 3.0, 3.0, inputs, cost_level)
        return inputs, plant, capex_opex_lcoe(plant, inputs, cost_level)[0]

    def test_onshore_terms(self):
        inputs, plant, onshore = self._costs('onshore')
        _, _, offshore = self._costs('offshore')
        s = LOW_COST
        assert onshore['mooring_CAPEX'] == 0.0 and offshore['intake_CAPEX'] == 0.0
        assert onshore['platform_CAPEX'] == pytest.approx(
            s.onshore_structure_fraction * (offshore['platform_CAPEX'] + offshore['mooring_CAPEX']))
        assert onshore['deploy_CAPEX'] == pytest.approx(s.onshore_deploy_fraction * offshore['deploy_CAPEX'])
        p_net = -plant['p_net_nom'][0]
        assert onshore['cable_CAPEX'] == pytest.approx(s.grid_coeff * (s.grid_ref_power / p_net) ** s.grid_exp * p_net)
        flow_CW = plant['m_CW_nom'][0] / inputs['rho_CW']
        flow_WW = plant['m_WW_nom'][0] / inputs['rho_WW']
        intake = (s.intake_cw_coeff * (flow_CW / s.intake_cw_ref_flow) ** s.intake_exp
                  + s.intake_ww_coeff * (flow_WW / s.intake_ww_ref_flow) ** s.intake_exp)
        assert onshore['intake_CAPEX'] == pytest.approx(intake)

    def test_grid_connection_matches_eia(self):
        """152 USD 2021/kW at 50 MW and 41 USD 2023/kW at 650 MW (EIA cases 11 and 1)."""
        s = LOW_COST
        assert s.grid_coeff / 0.889 == pytest.approx(170.6, rel=0.01)
        assert s.grid_coeff * (s.grid_ref_power / 650000.0) ** s.grid_exp / 0.889 == pytest.approx(40.4, rel=0.03)


class TestLcoeTimeSeriesDeprecation:
    """lcoe_time_series warns only when called without a timestamp."""

    def test_warns_without_timestamp(self):
        import warnings
        from otex.economics.costs import lcoe_time_series

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        inputs = {'crf': 0.106, 'availability_factor': 1.0}
        p_ts = np.full((365, 1), -10000.0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            lcoe_time_series(plant, inputs, p_ts)
        assert any(issubclass(wi.category, DeprecationWarning) for wi in w), \
            f"Expected DeprecationWarning, got {[wi.category for wi in w]}"

    def test_no_warning_when_timestamp_provided(self):
        import warnings
        import pandas as pd
        from otex.economics.costs import lcoe_time_series

        plant = {'CAPEX': np.array([1e8]), 'OPEX': np.array([1e6])}
        from otex.economics.degradation import (
            DegradationConfig, OpexEscalationConfig,
        )
        inputs = {
            'lifetime': 30,
            'discount_rate': 0.10,
            'availability_factor': 1.0,
            'degradation_config': DegradationConfig(rate=0.0),
            'opex_escalation_config': OpexEscalationConfig(model='flat'),
        }
        ts = pd.date_range('2021-01-01', periods=365, freq='D')
        p_ts = np.full((365, 1), -10000.0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            lcoe_time_series(plant, inputs, p_ts, timestamp=ts)
        assert not any(issubclass(wi.category, DeprecationWarning) for wi in w)
