# -*- coding: utf-8 -*-
"""
Tests for otex.core.fluids module.
"""

import numpy as np
import pytest
from otex.core.fluids import get_working_fluid


class TestGetWorkingFluid:

    def test_ammonia_default(self):
        """Ammonia is the default working fluid."""
        fluid = get_working_fluid()
        assert fluid is not None
        assert 'ammonia' in fluid.__class__.__name__.lower() or 'ammonia' in fluid.name.lower() or 'nh3' in fluid.name.lower()

    def test_ammonia_explicit(self):
        """The polynomial ammonia model loads without CoolProp."""
        fluid = get_working_fluid('ammonia', use_coolprop=False)
        assert fluid is not None

    @pytest.mark.requires_coolprop
    @pytest.mark.parametrize('fluid_type', ['r134a', 'r245fa', 'propane', 'isobutane'])
    def test_other_fluids_with_coolprop(self, fluid_type):
        """CoolProp provides the other working fluids."""
        try:
            fluid = get_working_fluid(fluid_type, use_coolprop=True)
            assert fluid is not None
        except (ImportError, ValueError) as e:
            pytest.skip(f"Fluid {fluid_type} not available: {e}")


class TestAmmoniaProperties:
    """Polynomial ammonia properties."""

    @pytest.fixture
    def ammonia(self):
        return get_working_fluid('ammonia', use_coolprop=False)

    def test_saturation_pressure_scalar(self, ammonia):
        """Ammonia saturates at about 10 bar at 25 degC."""
        T = 25.0  # °C
        P = ammonia.saturation_pressure(T)

        assert P is not None
        P_val = float(np.atleast_1d(P)[0])
        assert P_val > 0
        assert 8 < P_val < 12

    def test_saturation_pressure_array(self, ammonia):
        """Saturation pressure takes arrays and rises with temperature."""
        T = np.array([20.0, 25.0, 30.0])
        P = ammonia.saturation_pressure(T)

        P = np.atleast_1d(P)
        assert len(P) == 3
        assert all(p > 0 for p in P)
        assert P[0] < P[1] < P[2]

    def test_saturation_temperature_scalar(self, ammonia):
        """Ammonia saturates at about 25 degC at 10 bar."""
        P = 10.0  # bar
        T = ammonia.saturation_temperature(P)

        T_val = float(np.atleast_1d(T)[0])
        assert T_val is not None
        # The polynomial returns degC; the bounds also accept K.
        assert 290 < T_val < 310 or 17 < T_val < 37  # K or °C

    def test_saturation_temperature_inverts_every_element(self, ammonia):
        """Each element of a 2-D pressure is inverted on its own; NaN passes without a warning."""
        import warnings
        T = np.array([[5.0, 12.3, np.nan], [21.95, 28.7, 30.0]])
        p = np.reshape(ammonia.saturation_pressure(T), T.shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            back = ammonia.saturation_temperature(p)
        np.testing.assert_allclose(back, T, atol=1e-9)
        assert back.shape == T.shape

    def test_enthalpy_liquid(self, ammonia):
        """Liquid enthalpy returns a number."""
        T = 25.0
        h = ammonia.enthalpy_liquid(T)

        assert h is not None
        assert isinstance(h, (int, float, np.ndarray))

    def test_enthalpy_vapor(self, ammonia):
        """Vapour enthalpy exceeds liquid enthalpy."""
        T = 25.0
        h = ammonia.enthalpy_vapor(T)

        assert h is not None
        h_liq = ammonia.enthalpy_liquid(T)
        h_val = float(np.atleast_1d(h)[0])
        h_liq_val = float(np.atleast_1d(h_liq)[0])
        assert h_val > h_liq_val

    def test_entropy_liquid(self, ammonia):
        """Liquid entropy returns a value."""
        T = 25.0
        s = ammonia.entropy_liquid(T)

        assert s is not None

    def test_entropy_vapor(self, ammonia):
        """Vapour entropy exceeds liquid entropy."""
        T = 25.0
        s = ammonia.entropy_vapor(T)

        assert s is not None
        s_liq = ammonia.entropy_liquid(T)
        s_val = float(np.atleast_1d(s)[0])
        s_liq_val = float(np.atleast_1d(s_liq)[0])
        assert s_val > s_liq_val

    def test_latent_heat_positive(self, ammonia):
        """Latent heat at 25 degC is positive and of the right size."""
        T = 25.0
        h_vap = ammonia.enthalpy_vapor(T)
        h_liq = ammonia.enthalpy_liquid(T)

        L = float(np.atleast_1d(h_vap)[0]) - float(np.atleast_1d(h_liq)[0])

        assert L > 0
        # Ammonia latent heat at 25 degC is about 1100-1200 kJ/kg.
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
    """Physical trends of ammonia properties."""

    @pytest.fixture
    def ammonia(self):
        return get_working_fluid('ammonia', use_coolprop=False)

    def test_enthalpy_temperature_relation(self, ammonia):
        """Liquid enthalpy rises with temperature."""
        T = np.array([15.0, 20.0, 25.0, 30.0])
        h_liq = np.array([float(np.atleast_1d(ammonia.enthalpy_liquid(t))[0]) for t in T])

        for i in range(len(T) - 1):
            assert h_liq[i + 1] > h_liq[i]

    @pytest.mark.parametrize('T, rho', [(0.0, 638.64), (20.0, 610.39), (40.0, 579.61)])
    def test_liquid_density(self, ammonia, T, rho):
        """Saturated-liquid density within 0.2 kg/m3 of CoolProp."""
        assert ammonia.density_liquid(T=T) == pytest.approx(rho, abs=0.2)

    def test_latent_heat_decreases_with_temperature(self, ammonia):
        """Latent heat falls as temperature rises towards the critical point."""
        T = np.array([10.0, 20.0, 30.0])
        L = []
        for t in T:
            h_vap = float(np.atleast_1d(ammonia.enthalpy_vapor(t))[0])
            h_liq = float(np.atleast_1d(ammonia.enthalpy_liquid(t))[0])
            L.append(h_vap - h_liq)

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
    """Open-cycle thermal efficiency stays below the Carnot limit."""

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
