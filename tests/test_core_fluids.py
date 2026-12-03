# -*- coding: utf-8 -*-
"""
Tests for otex.core.fluids module.
"""

import numpy as np
import pytest
from otex.core.fluids import get_working_fluid


class TestGetWorkingFluid:
    """Tests for get_working_fluid factory function."""

    def test_ammonia_default(self):
        """Should return ammonia fluid by default."""
        fluid = get_working_fluid()
        assert fluid is not None
        assert 'ammonia' in fluid.__class__.__name__.lower() or 'ammonia' in fluid.name.lower() or 'nh3' in fluid.name.lower()

    def test_ammonia_explicit(self):
        """Should return ammonia when explicitly requested."""
        fluid = get_working_fluid('ammonia', use_coolprop=False)
        assert fluid is not None

    @pytest.mark.requires_coolprop
    @pytest.mark.parametrize('fluid_type', ['r134a', 'r245fa', 'propane', 'isobutane'])
    def test_other_fluids_with_coolprop(self, fluid_type):
        """Should support multiple fluid types with CoolProp."""
        try:
            fluid = get_working_fluid(fluid_type, use_coolprop=True)
            assert fluid is not None
        except (ImportError, ValueError) as e:
            pytest.skip(f"Fluid {fluid_type} not available: {e}")


class TestAmmoniaProperties:
    """Tests for ammonia fluid properties."""

    @pytest.fixture
    def ammonia(self):
        """Get ammonia fluid instance."""
        return get_working_fluid('ammonia', use_coolprop=False)

    def test_saturation_pressure_scalar(self, ammonia):
        """Saturation pressure should work with scalar input."""
        T = 25.0  # °C
        P = ammonia.saturation_pressure(T)

        assert P is not None
        P_val = float(np.atleast_1d(P)[0])
        assert P_val > 0
        # At 25°C, ammonia P_sat should be around 10 bar
        assert 8 < P_val < 12

    def test_saturation_pressure_array(self, ammonia):
        """Saturation pressure should work with array input."""
        T = np.array([20.0, 25.0, 30.0])
        P = ammonia.saturation_pressure(T)

        P = np.atleast_1d(P)
        assert len(P) == 3
        assert all(p > 0 for p in P)
        # Pressure should increase with temperature
        assert P[0] < P[1] < P[2]

    def test_saturation_temperature_scalar(self, ammonia):
        """Saturation temperature should work with scalar input."""
        P = 10.0  # bar (approx 1000 kPa)
        T = ammonia.saturation_temperature(P)

        T_val = float(np.atleast_1d(T)[0])
        assert T_val is not None
        # At 10 bar, T_sat should be around 25°C (298 K)
        # The polynomial returns Kelvin
        assert 290 < T_val < 310 or 17 < T_val < 37  # K or °C

    def test_saturation_temperature_inverts_every_element(self, ammonia):
        """Regression: the polynomial was inverted with ``fsolve`` over the
        first axis, so a 2-D pressure gave every row the temperature of its
        first element, and a NaN pressure warned."""
        import warnings
        T = np.array([[5.0, 12.3, np.nan], [21.95, 28.7, 30.0]])
        p = np.reshape(ammonia.saturation_pressure(T), T.shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            back = ammonia.saturation_temperature(p)
        np.testing.assert_allclose(back, T, atol=1e-9)
        assert back.shape == T.shape

    def test_enthalpy_liquid(self, ammonia):
        """Liquid enthalpy should be calculable."""
        T = 25.0
        h = ammonia.enthalpy_liquid(T)

        assert h is not None
        assert isinstance(h, (int, float, np.ndarray))

    def test_enthalpy_vapor(self, ammonia):
        """Vapor enthalpy should be calculable."""
        T = 25.0
        h = ammonia.enthalpy_vapor(T)

        assert h is not None
        # Vapor enthalpy should be greater than liquid enthalpy
        h_liq = ammonia.enthalpy_liquid(T)
        h_val = float(np.atleast_1d(h)[0])
        h_liq_val = float(np.atleast_1d(h_liq)[0])
        assert h_val > h_liq_val

    def test_entropy_liquid(self, ammonia):
        """Liquid entropy should be calculable."""
        T = 25.0
        s = ammonia.entropy_liquid(T)

        assert s is not None

    def test_entropy_vapor(self, ammonia):
        """Vapor entropy should be calculable."""
        T = 25.0
        s = ammonia.entropy_vapor(T)

        assert s is not None
        # Vapor entropy should be greater than liquid entropy
        s_liq = ammonia.entropy_liquid(T)
        s_val = float(np.atleast_1d(s)[0])
        s_liq_val = float(np.atleast_1d(s_liq)[0])
        assert s_val > s_liq_val

    def test_latent_heat_positive(self, ammonia):
        """Latent heat (h_vapor - h_liquid) should be positive."""
        T = 25.0
        h_vap = ammonia.enthalpy_vapor(T)
        h_liq = ammonia.enthalpy_liquid(T)

        L = float(np.atleast_1d(h_vap)[0]) - float(np.atleast_1d(h_liq)[0])

        assert L > 0
        # Latent heat of ammonia at 25°C should be around 1100-1200 kJ/kg
        assert 1000 < L < 1400


@pytest.mark.requires_coolprop
class TestCoolPropInputShape:
    """CoolProp-backed properties keep the shape of their input."""

    @pytest.fixture
    def ammonia(self):
        pytest.importorskip('CoolProp')
        return get_working_fluid('ammonia', use_coolprop=True)

    PROPERTIES = [
        ('saturation_pressure', 'T', 20.0),
        ('saturation_temperature', 'p', 8.0),
        ('enthalpy_liquid', 'T', 20.0),
        ('enthalpy_vapor', 'p', 8.0),
        ('entropy_liquid', 'T', 20.0),
        ('entropy_vapor', 'p', 8.0),
        ('density_liquid', 'T', 20.0),
    ]

    @pytest.mark.parametrize('method,arg,value', PROPERTIES)
    @pytest.mark.parametrize('shape', [(1,), (1, 1), (3,)])
    def test_array_in_array_out(self, ammonia, method, arg, value, shape):
        """A one-element array must not collapse to a Python float."""
        result = getattr(ammonia, method)(**{arg: np.full(shape, value)})
        assert np.shape(result) == shape
        scalar = getattr(ammonia, method)(**{arg: value})
        assert np.allclose(result, scalar)

    @pytest.mark.parametrize('method,arg,value', PROPERTIES)
    @pytest.mark.parametrize('shape', [(0,), (0, 3)])
    def test_empty_in_empty_out(self, ammonia, method, arg, value, shape):
        """Empty arrays return empty arrays instead of raising IndexError."""
        result = getattr(ammonia, method)(**{arg: np.empty(shape)})
        assert np.shape(result) == shape

    @pytest.mark.parametrize('method,arg,value', PROPERTIES)
    def test_scalar_in_scalar_out(self, ammonia, method, arg, value):
        """True scalars still return a plain float."""
        assert np.ndim(getattr(ammonia, method)(**{arg: value})) == 0


class TestFluidPhysicalConsistency:
    """Tests for physical consistency of fluid properties."""

    @pytest.fixture
    def ammonia(self):
        return get_working_fluid('ammonia', use_coolprop=False)

    def test_clausius_clapeyron_consistency(self, ammonia):
        """Pressure should increase with temperature (Clausius-Clapeyron)."""
        T1 = 20.0
        T2 = 30.0

        P1 = float(np.atleast_1d(ammonia.saturation_pressure(T1))[0])
        P2 = float(np.atleast_1d(ammonia.saturation_pressure(T2))[0])

        assert P2 > P1

    def test_enthalpy_temperature_relation(self, ammonia):
        """Enthalpy should generally increase with temperature."""
        T = np.array([15.0, 20.0, 25.0, 30.0])
        h_liq = np.array([float(np.atleast_1d(ammonia.enthalpy_liquid(t))[0]) for t in T])

        # Liquid enthalpy should increase with temperature
        for i in range(len(T) - 1):
            assert h_liq[i + 1] > h_liq[i]

    def test_latent_heat_decreases_with_temperature(self, ammonia):
        """Latent heat should decrease as temperature increases (approaching critical point)."""
        T = np.array([10.0, 20.0, 30.0])
        L = []
        for t in T:
            h_vap = float(np.atleast_1d(ammonia.enthalpy_vapor(t))[0])
            h_liq = float(np.atleast_1d(ammonia.enthalpy_liquid(t))[0])
            L.append(h_vap - h_liq)

        # Latent heat should decrease with temperature
        for i in range(len(T) - 1):
            assert L[i + 1] < L[i]


class TestWaterSaturation:
    """IAPWS-IF97 region 4, used by the open cycle."""

    def test_verification_value(self):
        """IAPWS-IF97 Table 35: 300 K -> 0.353658941e-2 MPa."""
        from otex.core.fluids import water_saturation_pressure
        assert water_saturation_pressure(26.85) == pytest.approx(0.0353658941, rel=1e-8)

    @pytest.mark.parametrize('T', [0.01, 5.0, 15.0, 25.0, 35.0, 100.0])
    def test_against_coolprop(self, T):
        CP = pytest.importorskip('CoolProp.CoolProp')
        from otex.core.fluids import water_saturation_pressure
        reference = CP.PropsSI('P', 'T', T + 273.15, 'Q', 0, 'Water') / 1e5
        assert water_saturation_pressure(T) == pytest.approx(reference, rel=2e-4)

    def test_round_trip(self):
        from otex.core.fluids import water_saturation_pressure, water_saturation_temperature
        T = np.linspace(1.0, 40.0, 40)
        np.testing.assert_allclose(water_saturation_temperature(water_saturation_pressure(T)), T,
                                   atol=1e-9)


class TestOpenCycleBelowCarnot:
    """Regression: the open cycle took its temperatures from a straight
    line through the ammonia curve and flashed 3 K below the evaporator,
    and its thermal efficiency came out above the Carnot limit."""

    def test_plant(self):
        from otex.config import parameters_and_constants
        from otex.plant.sizing import otec_sizing

        inputs = parameters_and_constants(p_gross=-50000, cycle_type='rankine_open')
        plant = otec_sizing(np.array([28.0, 26.0]), np.array([5.0, 6.0]), 3.0, 3.0,
                            inputs, 'low_cost')
        T_evap, T_cond = np.ravel(plant['T_evap_nom']), np.ravel(plant['T_cond_nom'])
        np.testing.assert_allclose(T_evap, [24.0, 22.0])
        carnot = 1.0 - (T_cond + 273.15) / (T_evap + 273.15)
        efficiency = -inputs['p_gross'] / np.ravel(plant['Q_evap_nom'])
        assert np.all(efficiency < carnot)
        assert np.all(efficiency > 0.6 * carnot)
