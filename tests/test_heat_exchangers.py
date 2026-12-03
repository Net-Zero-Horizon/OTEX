"""Counter-flow heat exchangers along working-fluid temperature profiles."""

import numpy as np
import pytest

from otex.plant.heat_exchangers import (Profile, area, duty_for_area, flow_for_area,
                                        minimum_approach)

CP = 4.0  # kJ/(kg K)
U = 4.5   # kW/(m2 K)


def _lmtd(d1, d2):
    return (d1 - d2) / np.log(d1 / d2)


class TestArea:

    def test_isothermal_evaporator_is_the_log_mean(self):
        """Warm water 28 -> 25 degC against a fluid boiling at 23 degC."""
        q, T = Profile.isothermal(np.array([23.0])).take(np.array([0]))
        A = area(q, T, 1000.0, 28.0, 3.0, U, 'evap')
        assert A[0] == pytest.approx(1000.0 / (U * _lmtd(5.0, 2.0)), rel=1e-12)

    def test_isothermal_condenser_is_the_log_mean(self):
        """Cold water 5 -> 8 degC against a fluid condensing at 10 degC."""
        q, T = Profile.isothermal(np.array([10.0])).take(np.array([0]))
        A = area(q, T, 1000.0, 5.0, 3.0, U, 'cond')
        assert A[0] == pytest.approx(1000.0 / (U * _lmtd(5.0, 2.0)), rel=1e-12)

    def test_parallel_profile_has_one_temperature_difference(self):
        """A working fluid that follows the seawater 1.5 K below it."""
        q = np.linspace(0.0, 1.0, 7)
        T = 25.0 + 3.0 * q - 1.5
        assert area(q, T, 900.0, 28.0, 3.0, U, 'evap') == pytest.approx(900.0 / (U * 1.5))
        assert minimum_approach(q, T, 28.0, 3.0, 'evap') == pytest.approx(1.5)

    def test_extra_points_on_a_straight_profile_change_nothing(self):
        coarse = area(np.array([0.0, 1.0]), np.array([20.0, 24.0]), 800.0, 28.0, 3.0, U, 'evap')
        q = np.linspace(0.0, 1.0, 17)
        fine = area(q, 20.0 + 4.0 * q, 800.0, 28.0, 3.0, U, 'evap')
        assert fine == pytest.approx(coarse, rel=1e-9)

    def test_glide_needs_less_area_than_its_hot_end(self):
        """A mixture boiling from 22 to 25.5 degC, against the isothermal
        evaporator at its separator temperature: every point of the glide
        is colder, so the glide needs less area for the same duty."""
        q = np.linspace(0.0, 1.0, 9)
        glide = area(q, 22.0 + 3.5 * q, 1000.0, 28.0, 3.0, U, 'evap')
        hot_end = area(np.array([0.0, 1.0]), np.array([25.5, 25.5]), 1000.0, 28.0, 3.0, U, 'evap')
        assert np.isinf(hot_end) or glide < hot_end
        # ... and an isothermal fluid cannot boil at 25.5 degC with water leaving at 25.
        assert np.isinf(hot_end)
        assert np.isfinite(glide)

    def test_touching_or_crossing_streams_need_infinite_area(self):
        q = np.array([0.0, 0.5, 1.0])
        assert np.isinf(area(q, np.array([24.0, 26.5, 26.9]), 1.0, 28.0, 3.0, U, 'evap'))
        assert np.isinf(area(q, np.array([25.0, 26.0, 27.0]), 1.0, 28.0, 3.0, U, 'evap'))

    def test_repeated_points_are_skipped(self):
        """A liquid inlet past the bubble point repeats the first point of
        the profile; the repeated point carries no duty."""
        reference = area(np.array([0.0, 0.5, 1.0]), np.array([20.0, 22.0, 24.0]), 500.0, 28.0,
                         3.0, U, 'evap')
        repeated = area(np.array([0.0, 0.0, 0.0, 0.5, 1.0]),
                        np.array([20.0, 20.0, 20.0, 22.0, 24.0]), 500.0, 28.0, 3.0, U, 'evap')
        assert repeated == pytest.approx(reference, rel=1e-12)

    def test_profile_rows_without_a_state_are_nan(self):
        table_q = np.array([[0.0, 1.0], [0.0, 1.0]])
        table_T = np.array([[20.0, 22.0], [21.0, 23.0]])
        profile = Profile(table_q, table_T, rows=np.array([[1, -1, 0]]))
        q, T = profile.take(np.arange(3))
        np.testing.assert_array_equal(T[0], [21.0, 23.0])
        assert np.all(np.isnan(T[1])) and np.all(np.isnan(q[1]))
        np.testing.assert_array_equal(T[2], [20.0, 22.0])
        assert profile.shape == (1, 3)


class TestOffDesignSolvers:

    @pytest.mark.parametrize('side,T_in,T_wf', [('evap', 28.0, 23.0), ('cond', 5.0, 10.0)])
    def test_isothermal_duty_is_epsilon_ntu(self, side, T_in, T_wf):
        """With one working-fluid temperature, Q = (1 - exp(-UA / m cp)) m cp |T_in - T_wf|."""
        A, m = np.array([150.0, 400.0, 2000.0]), np.array([40.0, 60.0, 30.0])
        profile = Profile.isothermal(np.full(3, T_wf))
        Q = duty_for_area(profile, A, T_in, m, CP, U, side)
        expected = (1.0 - np.exp(-U * A / (m * CP))) * m * CP * abs(T_in - T_wf)
        np.testing.assert_allclose(Q, expected, rtol=1e-9)

    def test_duty_is_the_inverse_of_the_area(self):
        q = np.linspace(0.0, 1.0, 17)
        T = 19.0 + 4.0 * q ** 1.3
        profile = Profile(np.tile(q, (3, 1)), np.tile(T, (3, 1)))
        A = np.array([100.0, 300.0, 900.0])
        m = 80.0
        Q = duty_for_area(profile, A, 28.0, m, CP, U, 'evap')
        np.testing.assert_allclose(area(q, T, Q, 28.0, Q / (m * CP), U, 'evap'), A, rtol=1e-8)

    def test_a_huge_exchanger_reaches_the_pinch(self):
        """The duty stops where the streams would touch."""
        profile = Profile.isothermal(np.array([23.0]))
        Q = duty_for_area(profile, np.array([1e9]), 28.0, 50.0, CP, U, 'evap')
        assert Q[0] == pytest.approx(50.0 * CP * 5.0, rel=1e-9)

    def test_no_duty_when_the_seawater_is_too_cold(self):
        profile = Profile.isothermal(np.array([29.0]))
        assert np.isnan(duty_for_area(profile, np.array([100.0]), 28.0, 50.0, CP, U, 'evap')[0])

    @pytest.mark.parametrize('side,T_in', [('evap', 28.0), ('cond', 5.0)])
    def test_flow_is_the_inverse_of_the_area(self, side, T_in):
        """The seawater flow that transfers Q through area A, with U
        following the flow as (m / m_nom) ** 0.65; at the design duty it
        is the design flow."""
        q = np.linspace(0.0, 1.0, 9)
        T = (22.0 + 2.5 * q) if side == 'evap' else (8.0 + 2.5 * q)
        m_nom, dT_nom, Q_nom = 100.0, 3.0, 1200.0
        A = area(q, T, Q_nom, T_in, dT_nom, U, side)
        profile = Profile(np.tile(q, (3, 1)), np.tile(T, (3, 1)))
        Q = np.array([Q_nom * (1.0 - 1e-12), 900.0, 600.0])
        # m_nom chosen so that Q_nom / (m_nom cp) = dT_nom
        m = flow_for_area(profile, A, Q, T_in, CP, U, Q_nom / (CP * dT_nom), side)
        assert m[0] == pytest.approx(Q_nom / (CP * dT_nom), rel=1e-6)
        assert m[2] < m[1] < m[0]
        U_m = U * (m / (Q_nom / (CP * dT_nom))) ** 0.65
        np.testing.assert_allclose(area(q, T, Q, T_in, Q / (m * CP), U_m, side), A, rtol=1e-8)
        assert m_nom > 0

    @pytest.mark.parametrize('side,T_in,T_wf', [('evap', 28.0, 23.0), ('cond', 5.0, 10.0)])
    def test_isothermal_shortcut_matches_the_profile_solvers(self, side, T_in, T_wf):
        """Pure fluids take closed forms; the general solvers on the same
        two-point profile give the same duty and flow."""
        T = np.array([T_wf, T_wf - 0.5 if side == 'evap' else T_wf + 0.5, T_wf])
        fast = Profile.isothermal(T)
        general = Profile(fast.q, fast.T)
        assert general.uniform_T is None
        A, m = np.array([300.0, 500.0, 0.0]), np.array([60.0, 90.0, 60.0])
        np.testing.assert_allclose(duty_for_area(fast, A, T_in, m, CP, U, side),
                                   duty_for_area(general, A, T_in, m, CP, U, side), rtol=1e-10)
        Q = np.array([500.0, 800.0, 400.0])
        A = np.array([300.0, 500.0, 200.0])
        np.testing.assert_allclose(flow_for_area(fast, A, Q, T_in, CP, U, 70.0, side),
                                   flow_for_area(general, A, Q, T_in, CP, U, 70.0, side), rtol=1e-9)
        # A subset keeps the shortcut
        assert fast.subset(np.array([0, 2])).uniform_T.tolist() == [T[0], T[2]]
