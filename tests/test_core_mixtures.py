# -*- coding: utf-8 -*-
"""
Tests for otex.core.mixtures: the Ibrahim & Klein (1993) ammonia-water model.
"""

import numpy as np
import pytest

from otex.core.mixtures import AmmoniaWaterMixture, _mass_fraction, _mole_fraction, _molar_mass


@pytest.fixture(scope='module')
def mix():
    return AmmoniaWaterMixture()


def _kelvin(T):
    return T - 273.15


class TestPublishedCheckValues:
    """Values printed for this formulation in the M-PROPATH manual (1 bar)."""

    def test_coexisting_phases_at_300_K(self, mix):
        # T = 300 K, P = 1 bar, overall mole fraction 0.5:
        #   X = .32842270, Y = .98106720, QUALITY = .26289550 [kmol/kmol]
        #   VL = .19941250E-01, VV = .24657600E+02 [m3/kmol]
        z = float(_mass_fraction(0.5))
        _, x, y = mix.flash(_kelvin(300.0), 1.0, z)
        x_mol, y_mol = float(_mole_fraction(x)), float(_mole_fraction(y))

        assert x_mol == pytest.approx(0.3284227, rel=1e-6)
        assert y_mol == pytest.approx(0.9810672, rel=1e-6)
        assert (0.5 - x_mol) / (y_mol - x_mol) == pytest.approx(0.2628955, rel=1e-6)
        assert _molar_mass(x_mol) / mix.density_liquid(_kelvin(300.0), 1.0, x) == \
            pytest.approx(0.01994125, rel=1e-6)
        assert _molar_mass(y_mol) / mix.density_vapor(_kelvin(300.0), 1.0, y) == \
            pytest.approx(24.6576, rel=1e-6)

    def test_liquid_volume_at_250_K(self, mix):
        # T = 250 K, P = 1 bar, mole fraction 0.5: V = .20689990E-01 m3/kmol
        z = float(_mass_fraction(0.5))
        volume = _molar_mass(0.5) / mix.density_liquid(_kelvin(250.0), 1.0, z)
        assert volume == pytest.approx(0.02068999, rel=1e-6)

    def test_enthalpy_and_entropy_differences(self, mix):
        """The manual lists h and s on another reference state, so compare
        differences that do not depend on it: liquid of mole fraction 0.5
        at 250 K against the mixture the 300 K state splits into."""
        z = float(_mass_fraction(0.5))
        M = float(_molar_mass(0.5))
        q, x, y = mix.flash(_kelvin(300.0), 1.0, z)
        h_300 = q * mix.enthalpy_vapor(_kelvin(300.0), 1.0, y) + \
            (1 - q) * mix.enthalpy_liquid(_kelvin(300.0), 1.0, x)
        s_300 = q * mix.entropy_vapor(_kelvin(300.0), 1.0, y) + \
            (1 - q) * mix.entropy_liquid(_kelvin(300.0), 1.0, x)
        h_250 = mix.enthalpy_liquid(_kelvin(250.0), 1.0, z)
        s_250 = mix.entropy_liquid(_kelvin(250.0), 1.0, z)

        # H = 8604.314 and -2604.646 kJ/kmol, S = 47.05576 and 7.097248 kJ/(kmol K)
        assert (h_300 - h_250) * M == pytest.approx(8604.314 + 2604.646, rel=1e-5)
        assert (s_300 - s_250) * M == pytest.approx(47.05576 - 7.097248, rel=1e-5)


# Tillner-Roth & Friend (1998), J. Phys. Chem. Ref. Data 27(1), Table 4:
# bubble pressure [kPa] at temperature [degC] and NH3 mass fraction.
TILLNER_ROTH_BUBBLE = [
    (0.01, 0.5, 122.00), (0.01, 0.6, 198.62), (0.01, 0.7, 275.94),
    (0.01, 0.8, 339.15), (0.01, 0.9, 387.45), (0.01, 1.0, 429.55),
    (10.0, 0.5, 184.44), (10.0, 0.6, 292.15), (10.0, 0.7, 399.03),
    (10.0, 0.8, 486.44), (10.0, 0.9, 554.33), (10.0, 1.0, 615.05),
    (20.0, 0.5, 269.50), (20.0, 0.6, 416.63), (20.0, 0.7, 560.61),
    (20.0, 0.8, 678.61), (20.0, 0.9, 771.87), (20.0, 1.0, 857.48),
    (30.0, 0.5, 381.97), (30.0, 0.6, 577.83), (30.0, 0.7, 767.35),
    (30.0, 0.8, 923.28), (30.0, 0.9, 1048.9), (30.0, 1.0, 1167.2),
]


class TestAgainstReferenceEquation:
    """Agreement with the Tillner-Roth & Friend (1998) reference equation."""

    @pytest.mark.parametrize('T,x,p_kPa', TILLNER_ROTH_BUBBLE)
    def test_bubble_pressure(self, mix, T, x, p_kPa):
        # Within 1.5 % where the cycles work (x >= 0.7); the formulation
        # drifts low for leaner solutions (4 % at 0.6, 7 % at 0.5).
        tolerance = 0.015 if x >= 0.7 else 0.075
        assert mix.saturation_pressure(T, x) * 100 == pytest.approx(p_kPa, rel=tolerance)

    def test_saturated_liquid_heats_up_like_the_reference(self, mix):
        # h' at x = 0.9: 230.23 kJ/kg at 0.01 degC, 372.32 kJ/kg at 30 degC.
        rise = mix.enthalpy_liquid(30.0, mix.saturation_pressure(30.0, 0.9), 0.9) - \
            mix.enthalpy_liquid(0.01, mix.saturation_pressure(0.01, 0.9), 0.9)
        assert rise == pytest.approx(372.32 - 230.23, rel=0.01)


@pytest.mark.requires_coolprop
class TestPureComponents:
    """The two ends of the composition range against CoolProp."""

    @pytest.mark.parametrize('fluid,x', [('Ammonia', 1.0), ('Water', 0.0)])
    @pytest.mark.parametrize('T', [5.0, 15.0, 25.0, 35.0])
    def test_vapour_pressure_and_latent_heat(self, mix, fluid, x, T):
        CP = pytest.importorskip('CoolProp.CoolProp')
        T_K = T + 273.15
        p_sat = mix.saturation_pressure(T, x)
        latent = mix.enthalpy_vapor(T, p_sat, x) - mix.enthalpy_liquid(T, p_sat, x)

        assert p_sat == pytest.approx(CP.PropsSI('P', 'T', T_K, 'Q', 0, fluid) / 1e5, rel=0.006)
        expected = (CP.PropsSI('H', 'T', T_K, 'Q', 1, fluid)
                    - CP.PropsSI('H', 'T', T_K, 'Q', 0, fluid)) / 1e3
        assert latent == pytest.approx(expected, rel=0.002)


class TestPressureDependence:
    """Regression: vapour enthalpy and entropy used to depend on temperature
    only, which gave a turbine 57 % more work than ammonia can deliver
    (98.6 kJ/kg from 24 degC and 6.86 bar to 4.19 bar, instead of 63)."""

    def test_vapour_properties_change_with_pressure(self, mix):
        assert mix.entropy_vapor(24.0, 6.0, 0.999) > mix.entropy_vapor(24.0, 9.0, 0.999) + 0.1
        assert mix.enthalpy_vapor(24.0, 6.0, 0.999) > mix.enthalpy_vapor(24.0, 9.0, 0.999)

    @pytest.mark.parametrize('p_out,drop', [(6.0, 60.24), (4.19, 102.85)])
    def test_isentropic_expansion_of_ammonia(self, mix, p_out, drop):
        """Saturated NH3 vapour at 24 degC expanded isentropically; ``drop``
        is the enthalpy drop CoolProp 7.2 gives for pure ammonia [kJ/kg]."""
        p_in = mix.saturation_pressure(24.0, 1.0)
        h_in = mix.enthalpy_vapor(24.0, p_in, 1.0)
        s_in = mix.entropy_vapor(24.0, p_in, 1.0)

        out = mix.state_at_entropy(p_out, 1.0, s_in, T_max=24.0)

        assert h_in - out['h'] == pytest.approx(drop, rel=0.005)
        assert out['s'] == pytest.approx(s_in, abs=1e-9)
        assert 0.9 < out['vapor_fraction'] < 1.0  # ammonia expands into the wet region

    def test_expansion_is_continuous_towards_pure_ammonia(self, mix):
        drops = []
        for y in (0.9999, 0.99999, 1.0):
            p_in = mix.dew_pressure(24.0, y)
            out = mix.state_at_entropy(5.7, y, mix.entropy_vapor(24.0, p_in, y), T_max=24.0)
            drops.append(mix.enthalpy_vapor(24.0, p_in, y) - out['h'])
        assert drops[0] < drops[1] < drops[2]
        assert drops[2] - drops[1] < 1.5


class TestThermodynamicConsistency:
    """h, s and v are derivatives of one Gibbs function per phase."""

    CASES = [(24.0, 8.0, 0.9), (9.0, 5.0, 0.7), (60.0, 15.0, 0.4)]

    @pytest.mark.parametrize('phase', ['liquid', 'vapor'])
    @pytest.mark.parametrize('T,P,x', CASES)
    def test_dh_equals_T_ds_plus_v_dp(self, mix, phase, T, P, x):
        enthalpy = getattr(mix, f'enthalpy_{phase}')
        entropy = getattr(mix, f'entropy_{phase}')
        volume = 1.0 / getattr(mix, f'density_{phase}')(T, P, x)
        T_K = T + 273.15

        dT = 1e-3
        dh = enthalpy(T + dT, P, x) - enthalpy(T - dT, P, x)
        ds = entropy(T + dT, P, x) - entropy(T - dT, P, x)
        assert dh == pytest.approx(T_K * ds, rel=1e-6)

        dP = 1e-4  # bar; v dP in kJ/kg needs the factor 100
        dh = enthalpy(T, P + dP, x) - enthalpy(T, P - dP, x)
        ds = entropy(T, P + dP, x) - entropy(T, P - dP, x)
        assert dh - T_K * ds == pytest.approx(volume * 2 * dP * 100, rel=1e-5)

    @pytest.mark.parametrize('T,x', [(24.0, 0.9), (9.0, 0.7), (40.0, 0.5)])
    def test_gibbs_energy_of_each_component_matches_across_phases(self, mix, T, x):
        """At the bubble point the mixture Gibbs energy does not change when
        an infinitesimal amount boils, so moving a little liquid of the
        equilibrium vapour composition costs nothing: g_liq(x) + dg/dx (y - x)
        equals g_vap(y) on a molar basis. Checked through the entropy
        balance of a small flash instead of chemical potentials."""
        p_bubble = mix.saturation_pressure(T, x)
        T_K = T + 273.15
        q, x_liq, y_vap = mix.flash(T, p_bubble * 0.999, x)
        assert 0 < q < 0.05
        h = q * mix.enthalpy_vapor(T, p_bubble * 0.999, y_vap) + \
            (1 - q) * mix.enthalpy_liquid(T, p_bubble * 0.999, x_liq)
        s = q * mix.entropy_vapor(T, p_bubble * 0.999, y_vap) + \
            (1 - q) * mix.entropy_liquid(T, p_bubble * 0.999, x_liq)
        h0 = mix.enthalpy_liquid(T, p_bubble, x)
        s0 = mix.entropy_liquid(T, p_bubble, x)
        v_mean = 0.5 * (1.0 / mix.density_liquid(T, p_bubble, x)
                        + q / mix.density_vapor(T, p_bubble * 0.999, y_vap)
                        + (1 - q) / mix.density_liquid(T, p_bubble * 0.999, x_liq))
        # Isothermal path through equilibrium states: dg = v dP.
        dg = (h - T_K * s) - (h0 - T_K * s0)
        assert dg == pytest.approx(v_mean * (-0.001 * p_bubble) * 100, rel=0.02)


class TestPhaseEquilibrium:

    def test_flash_closes_the_mass_balance(self, mix):
        q, x, y = mix.flash(24.0, 8.5, 0.9)
        assert 0 < q < 1
        assert x < 0.9 < y
        assert q * y + (1 - q) * x == pytest.approx(0.9, abs=1e-12)

    def test_single_phase_states(self, mix):
        p_bubble = mix.saturation_pressure(24.0, 0.9)
        p_dew = mix.dew_pressure(24.0, 0.9)
        assert p_dew < p_bubble

        assert mix.flash(24.0, 1.05 * p_bubble, 0.9) == (0.0, 0.9, 0.9)
        assert mix.flash(24.0, 0.95 * p_dew, 0.9) == (1.0, 0.9, 0.9)
        # Above the vapour pressure of ammonia nothing can boil.
        assert mix.flash(24.0, 30.0, 0.9)[0] == 0.0
        # Below the vapour pressure of water everything has.
        assert mix.flash(24.0, 0.01, 0.9)[0] == 1.0

    @pytest.mark.parametrize('z', [0.7, 0.9, 0.95, 0.99])
    @pytest.mark.parametrize('fraction', [0.1, 0.3, 0.6])
    def test_flash_pressure_and_temperature_invert_the_flash(self, mix, z, fraction):
        pressure = mix.flash_pressure(24.0, z, fraction)
        assert mix.flash(24.0, pressure, z)[0] == pytest.approx(fraction, abs=1e-9)
        assert mix.flash_temperature(pressure, z, fraction) == pytest.approx(24.0, abs=1e-7)

    def test_bubble_and_dew_points_are_the_limits(self, mix):
        assert mix.flash_pressure(24.0, 0.9, 0.0) == pytest.approx(
            mix.saturation_pressure(24.0, 0.9))
        assert mix.saturation_temperature(mix.saturation_pressure(24.0, 0.9), 0.9) == \
            pytest.approx(24.0, abs=1e-7)
        p_dew = mix.dew_pressure(24.0, 0.9)
        assert mix.dew_temperature(p_dew, 0.9) == pytest.approx(24.0, abs=1e-6)
        # The first drop of liquid is far leaner than the vapour.
        assert mix.flash(24.0, p_dew * 1.001, 0.9)[1] < 0.5

    def test_vapour_is_richer_than_the_liquid(self, mix):
        p_bubble = mix.saturation_pressure(24.0, 0.7)
        y = mix.vapor_liquid_equilibrium(24.0, p_bubble, 0.7)
        assert 0.99 < y < 1.0

    def test_pure_components_boil_at_one_pressure(self, mix):
        for x in (0.0, 1.0):
            assert mix.dew_pressure(24.0, x) == pytest.approx(mix.saturation_pressure(24.0, x))


class TestStateSearch:

    def test_enthalpy_and_entropy_searches_agree(self, mix):
        p_in = mix.dew_pressure(24.0, 0.9995)
        s_in = mix.entropy_vapor(24.0, p_in, 0.9995)
        by_entropy = mix.state_at_entropy(5.5, 0.9995, s_in, T_max=24.0)
        by_enthalpy = mix.state_at_enthalpy(5.5, 0.9995, by_entropy['h'], T_max=24.0)

        assert by_enthalpy['s'] == pytest.approx(s_in, abs=1e-8)
        assert by_enthalpy['T'] == pytest.approx(by_entropy['T'], abs=1e-6)
        assert by_enthalpy['vapor_fraction'] == pytest.approx(by_entropy['vapor_fraction'], abs=1e-8)

    def test_no_state_below_the_temperature_limit(self, mix):
        """An entropy the mixture only reaches above T_max gives NaN."""
        s_hot = mix.entropy_vapor(80.0, 5.5, 0.9995)
        assert np.isnan(mix.state_at_entropy(5.5, 0.9995, s_hot, T_max=24.0)['h'])


class TestShapes:

    METHODS = [
        ('saturation_pressure', (24.0, 0.9)),
        ('saturation_temperature', (8.0, 0.9)),
        ('flash_pressure', (24.0, 0.9, 0.3)),
        ('flash_temperature', (8.0, 0.9, 0.3)),
        ('enthalpy_liquid', (24.0, 8.0, 0.9)),
        ('entropy_liquid', (24.0, 8.0, 0.9)),
        ('enthalpy_vapor', (24.0, 8.0, 0.999)),
        ('entropy_vapor', (24.0, 8.0, 0.999)),
        ('vapor_liquid_equilibrium', (24.0, 8.0, 0.9)),
    ]

    @pytest.mark.parametrize('method,args', METHODS)
    def test_scalar_in_float_out(self, mix, method, args):
        assert isinstance(getattr(mix, method)(*args), float)

    @pytest.mark.parametrize('method,args', METHODS)
    @pytest.mark.parametrize('shape', [(1,), (1, 1), (2, 3), (0,)])
    def test_array_in_array_out(self, mix, method, args, shape):
        first = np.full(shape, args[0])
        result = getattr(mix, method)(first, *args[1:])
        assert np.shape(result) == shape
        if result.size:
            np.testing.assert_allclose(result, getattr(mix, method)(*args), rtol=1e-12)

    def test_nan_in_nan_out(self, mix):
        T = np.array([24.0, np.nan])
        for result in (mix.saturation_pressure(T, 0.9), mix.flash_pressure(T, 0.9, 0.3),
                       mix.enthalpy_liquid(T, 8.0, 0.9)):
            assert np.isfinite(result[0]) and np.isnan(result[1])

    def test_composition_conversions_are_inverse(self, mix):
        for x in (0.0, 0.3, 1.0):
            assert mix._mole_to_mass_fraction(mix._mass_to_mole_fraction(x)) == pytest.approx(x)
