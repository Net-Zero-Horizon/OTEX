# -*- coding: utf-8 -*-
"""Tests for the design-optimisation mode (otex.optimization).

The evaluator and constraints are checked on hand-picked designs at a
synthetic Caribbean-like site (T_WW=28, T_CW=5). The full solve
(L-BFGS-B, then a pattern search) runs end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from otex.config import parameters_and_constants


@pytest.fixture
def caribbean_inputs():
    """Polynomial-fluid (CoolProp-free) inputs for fast tests."""
    return parameters_and_constants(
        p_gross=-100_000,
        cycle_type='rankine_closed',
        fluid_type='ammonia',
        use_coolprop=False,
    )


@pytest.fixture
def caribbean_site(caribbean_inputs):
    """A typical Caribbean OTEC site with median T_WW=28, T_CW=5."""
    from otex.optimization import SiteContext
    return SiteContext(
        site_id=1,
        longitude=-77.0, latitude=18.0,
        T_WW_in=28.0, T_CW_in=5.0,
        dist_shore=30.0, eff_trans=0.97,
        inputs_template=caribbean_inputs,
    )


class TestDesignVector:

    def test_round_trip_through_array(self):
        from otex.optimization import DesignVector
        x = DesignVector(p_gross=-50_000, dT_WW=3.0, dT_CW=2.5, depth_CW=900.0)
        np.testing.assert_array_equal(
            DesignVector.from_array(x.as_array()).as_array(),
            x.as_array(),
        )

    def test_rejects_wrong_size(self):
        from otex.optimization import DesignVector
        with pytest.raises(ValueError):
            DesignVector.from_array([1.0, 2.0, 3.0])

    def test_default_bounds_shape(self):
        from otex.optimization import DEFAULT_BOUNDS
        scipy_bounds = DEFAULT_BOUNDS.as_scipy()
        assert len(scipy_bounds) == 4
        # lo < hi also for p_gross, which is negative.
        for lo, hi in scipy_bounds:
            assert lo < hi


class TestEvaluator:

    def test_evaluate_runs_and_returns_finite_lcoe(self, caribbean_site):
        from otex.optimization import DesignVector, evaluate
        x = DesignVector(p_gross=-100_000, dT_WW=3.0, dT_CW=3.0, depth_CW=1000.0)
        res = evaluate(x, caribbean_site)
        assert np.isfinite(res.lcoe) and res.lcoe > 0
        assert res.p_net < 0   # net output negative by OTEX convention
        assert res.capex_total > 0

    def test_evaluator_does_not_mutate_template(self, caribbean_site):
        """Evaluations work on a copy of the inputs template."""
        from otex.optimization import DesignVector, evaluate
        x1 = DesignVector(p_gross=-50_000, dT_WW=3, dT_CW=3, depth_CW=1000)
        x2 = DesignVector(p_gross=-200_000, dT_WW=3, dT_CW=3, depth_CW=1000)
        before = dict(caribbean_site.inputs_template)
        r1 = evaluate(x1, caribbean_site)
        r2 = evaluate(x2, caribbean_site)
        assert r1.lcoe != r2.lcoe
        assert caribbean_site.inputs_template['p_gross'] == before['p_gross']


class TestConstraints:

    def test_default_design_satisfies_most_constraints(self, caribbean_site):
        from otex.optimization import (
            DesignVector, evaluate, evaluate_constraints,
        )
        x = DesignVector(p_gross=-100_000, dT_WW=3.0, dT_CW=3.0, depth_CW=1000.0)
        res = evaluate(x, caribbean_site)
        cons = evaluate_constraints(x, res, caribbean_site)

        from otex.optimization import CONSTRAINT_NAMES
        for name in CONSTRAINT_NAMES:
            assert name in cons.values

        # Every hard constraint holds (g_i <= 0).
        assert cons.max_violation == 0.0
        assert cons.feasible

    def test_pinch_violation_when_dT_too_large(self, caribbean_site):
        """Drops larger than the available temperature difference violate g_dT_total."""
        from otex.optimization import (
            DesignVector, evaluate, evaluate_constraints,
        )
        # The site offers 23 K; the drops ask for 25 K.
        x = DesignVector(p_gross=-100_000, dT_WW=15.0, dT_CW=10.0, depth_CW=1000.0)
        res = evaluate(x, caribbean_site)
        cons = evaluate_constraints(x, res, caribbean_site)
        assert cons.values['g_dT_total'] > 0

    def test_intake_below_the_seabed_violates_the_site_depth(self, caribbean_site):
        from dataclasses import replace
        from otex.optimization import DesignVector, evaluate, evaluate_constraints
        site = replace(caribbean_site, water_depth=800.0)
        x = DesignVector(p_gross=-100_000, dT_WW=3.0, dT_CW=3.0, depth_CW=1000.0)
        cons = evaluate_constraints(x, evaluate(x, site), site)
        assert cons.values['g_depth_site'] == pytest.approx(200.0)
        assert evaluate_constraints(x, evaluate(x, caribbean_site), caribbean_site).values['g_depth_site'] == 0.0


class TestDefaultStart:
    """The solver starts at the plant size of the tightest user cap."""

    @pytest.mark.parametrize('cap, p_gross_kW', [
        (dict(max_p_gross_MW=50), -50_000),
        (dict(max_p_gross_MW=50, max_p_net_MW=60), -50_000),
        (dict(max_p_net_MW=30), -50_000),
        (dict(max_aep_MWh=8760 * 0.914 * 30), -50_000),
        (dict(max_capex_MUSD=400), -50_000),
    ])
    def test_start_at_the_tightest_cap(self, caribbean_site, cap, p_gross_kW):
        from otex.optimization import DEFAULT_BOUNDS, UserConstraints
        from otex.optimization.optimize import _default_x0
        x0 = _default_x0(DEFAULT_BOUNDS, caribbean_site, UserConstraints(**cap))
        assert x0[0] == pytest.approx(p_gross_kW, rel=1e-3)

    def test_start_above_the_seabed(self, caribbean_site):
        from dataclasses import replace
        from otex.optimization import DEFAULT_BOUNDS
        from otex.optimization.optimize import _default_x0
        x0 = _default_x0(DEFAULT_BOUNDS, replace(caribbean_site, water_depth=800.0))
        assert x0[3] == 800.0


class TestPinchConstraints:
    """The pinch constraints read the pinch the plant reaches."""

    @staticmethod
    def _evaluate(cycle_type, **x):
        from otex.optimization import DesignVector, SiteContext, evaluate, evaluate_constraints
        inputs = parameters_and_constants(p_gross=-100_000, cycle_type=cycle_type)
        site = SiteContext(site_id=1, longitude=-77.0, latitude=18.0, T_WW_in=28.0, T_CW_in=5.0,
                           dist_shore=30.0, eff_trans=0.97, inputs_template=inputs)
        design = DesignVector(**{'p_gross': -100_000, 'dT_WW': 3.0, 'dT_CW': 3.0,
                                 'depth_CW': 1000.0, **x})
        result = evaluate(design, site)
        return inputs, result, evaluate_constraints(design, result, site)

    def test_pure_fluid_pinch_is_at_the_seawater_outlet(self):
        inputs, result, cons = self._evaluate('rankine_closed', dT_WW=3.5, dT_CW=2.5)
        assert np.isnan(result.pinch_evap)
        assert cons.values['g_pinch_evap'] == pytest.approx(
            result.T_evap + inputs['T_pinch_WW'] - (28.0 - 3.5))
        assert cons.values['g_pinch_cond'] == pytest.approx(
            (5.0 + 2.5) + inputs['T_pinch_CW'] - result.T_cond)

    @pytest.mark.parametrize('cycle_type', ['kalina', 'uehara'])
    def test_mixture_separator_above_the_warm_water_outlet_is_feasible(self, cycle_type):
        """A mixture separator above the warm-water outlet is feasible when the pinch holds."""
        inputs, result, cons = self._evaluate(cycle_type)
        assert result.T_evap > 28.0 - 3.0
        assert result.pinch_evap >= inputs['T_pinch_WW'] - 1e-9
        assert cons.values['g_pinch_evap'] <= 0.0
        assert cons.values['g_pinch_cond'] <= 0.0
        assert cons.values['g_pinch_evap'] == pytest.approx(
            inputs['T_pinch_WW'] - result.pinch_evap)


class TestObjective:

    def test_objective_value_increases_with_violation(self, caribbean_site):
        """An infeasible design scores a higher objective than a feasible one."""
        from otex.optimization import DesignVector, build_objective
        J = build_objective(caribbean_site)

        x_ok = DesignVector(p_gross=-100_000, dT_WW=3, dT_CW=3, depth_CW=1000)
        x_bad = DesignVector(p_gross=-100_000, dT_WW=20, dT_CW=20, depth_CW=1000)
        assert J(x_bad.as_array()) > J(x_ok.as_array())


class TestOptimizeSite:

    def test_solver_converges_and_improves_lcoe(self, caribbean_site):
        from otex.optimization import (
            DesignVector, evaluate, optimize_site,
        )
        x0 = DesignVector(p_gross=-100_000, dT_WW=3.0, dT_CW=3.0, depth_CW=1000.0)
        lcoe_start = evaluate(x0, caribbean_site).lcoe

        result = optimize_site(caribbean_site, x0=x0.as_array())
        assert result.success
        assert result.lcoe <= lcoe_start + 1e-6
        # The penalty method may leave a small violation.
        assert result.max_violation < 0.1

    def test_pure_fluid_objective_has_no_steps(self, caribbean_site):
        """Pure-fluid temperatures are not rounded, so the LCOE is smooth in dT_WW."""
        from otex.optimization import DesignVector, evaluate
        from otex.optimization.constraints import evaluate_constraints

        lcoe = []
        for dT_WW in (5.0, 5.05, 5.1):
            x = DesignVector(p_gross=-100_000, dT_WW=dT_WW, dT_CW=5.0, depth_CW=1000.0)
            result = evaluate(x, caribbean_site)
            assert result.T_evap == pytest.approx(28.0 - dT_WW - 1.0, abs=1e-12)
            assert evaluate_constraints(x, result, caribbean_site).values['g_pinch_evap'] <= 1e-12
            lcoe.append(result.lcoe)
        # Smooth: equal steps of the drop give near-equal steps of the LCOE
        assert lcoe[2] - lcoe[1] == pytest.approx(lcoe[1] - lcoe[0], rel=0.05)

    def test_pattern_search_moves_past_the_steps_of_a_mixture(self):
        """The pattern search passes the LCOE steps of Kalina's 0.1 K separator grid."""
        import itertools
        from otex.optimization import DesignVector, SiteContext, optimize_site
        from otex.optimization.objective import build_objective

        site = SiteContext(
            site_id=1, longitude=-77.0, latitude=18.0, T_WW_in=28.0, T_CW_in=5.0,
            dist_shore=30.0, eff_trans=0.97,
            inputs_template=parameters_and_constants(p_gross=-100_000, cycle_type='kalina'),
        )
        x0 = DesignVector(p_gross=-100_000, dT_WW=3.0, dT_CW=3.0, depth_CW=1000.0).as_array()
        gradient_only = optimize_site(site, x0=x0, polish=False)
        result = optimize_site(site, x0=x0)
        assert result.success
        assert result.lcoe < 0.99 * gradient_only.lcoe
        # No better design a quarter of a kelvin away in either drop
        J = build_objective(site)
        J_opt = J(result.x.as_array())
        for dW, dC in itertools.product((-0.25, 0.0, 0.25), repeat=2):
            x = result.x.as_array() + np.array([0.0, dW, dC, 0.0])
            assert J(x) >= J_opt - 1e-9


class TestUserConstraints:
    """User-imposed caps give interior optima."""

    def test_no_user_constraint_hits_upper_box_bound(self, caribbean_site):
        """Without a cap the optimum runs to the largest plant, as LCOE falls with size."""
        from otex.optimization import (
            Bounds, UserConstraints, optimize_site,
        )
        bounds = Bounds(p_gross=(-500_000, -1_000), dT_WW=(1, 6),
                        dT_CW=(1, 6), depth_CW=(600, 3000))
        r = optimize_site(caribbean_site, bounds=bounds,
                           user_constraints=UserConstraints())
        # Within 10 % of the 500 MW bound.
        assert abs(r.x.p_gross) > 450_000

    def test_max_p_gross_respected(self, caribbean_site):
        from otex.optimization import (
            Bounds, UserConstraints, optimize_site,
        )
        bounds = Bounds(p_gross=(-500_000, -1_000), dT_WW=(1, 6),
                        dT_CW=(1, 6), depth_CW=(600, 3000))
        cap_MW = 100.0
        r = optimize_site(caribbean_site, bounds=bounds,
                           user_constraints=UserConstraints(
                               max_p_gross_MW=cap_MW,
                           ))
        # At most 2 % above the cap.
        assert abs(r.x.p_gross / 1000.0) <= cap_MW * 1.02
        assert r.feasible

    def test_max_capex_respected(self, caribbean_site):
        from otex.optimization import (
            Bounds, UserConstraints, optimize_site,
        )
        bounds = Bounds(p_gross=(-500_000, -1_000), dT_WW=(1, 6),
                        dT_CW=(1, 6), depth_CW=(600, 3000))
        cap_MUSD = 800.0
        r = optimize_site(caribbean_site, bounds=bounds,
                           user_constraints=UserConstraints(
                               max_capex_MUSD=cap_MUSD,
                           ))
        assert r.capex_total / 1e6 <= cap_MUSD * 1.02
        assert r.feasible

    def test_max_p_net_respected(self, caribbean_site):
        from otex.optimization import (
            Bounds, UserConstraints, optimize_site,
        )
        bounds = Bounds(p_gross=(-500_000, -1_000), dT_WW=(1, 6),
                        dT_CW=(1, 6), depth_CW=(600, 3000))
        cap_MW = 50.0
        r = optimize_site(caribbean_site, bounds=bounds,
                           user_constraints=UserConstraints(
                               max_p_net_MW=cap_MW,
                           ))
        assert abs(r.p_net) / 1000.0 <= cap_MW * 1.05
        assert r.feasible

    def test_tighter_cap_yields_higher_lcoe(self, caribbean_site):
        """A tighter size cap gives a higher LCOE."""
        from otex.optimization import (
            Bounds, UserConstraints, optimize_site,
        )
        bounds = Bounds(p_gross=(-500_000, -1_000), dT_WW=(1, 6),
                        dT_CW=(1, 6), depth_CW=(600, 3000))
        r_big = optimize_site(caribbean_site, bounds=bounds,
                               user_constraints=UserConstraints(max_p_gross_MW=200))
        r_small = optimize_site(caribbean_site, bounds=bounds,
                                 user_constraints=UserConstraints(max_p_gross_MW=50))
        assert r_small.lcoe > r_big.lcoe
