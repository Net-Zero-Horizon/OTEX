# -*- coding: utf-8 -*-
"""
OTEX Working Fluids Module
Provides thermodynamic properties for different working fluids

Supported fluids:
- Ammonia (NH3) - original implementation
- R134a, R245fa - refrigerants
- Propane, Isobutane - hydrocarbons
- Ammonia-Water mixture (for Kalina/Uehara cycles)

Can use either:
1. CoolProp library (recommended, more accurate)
2. Polynomial correlations (fallback, faster)

@author: OTEX Development Team
"""

import functools

import numpy as np
from abc import ABC, abstractmethod

# Try to import CoolProp, but allow graceful fallback
try:
    import CoolProp.CoolProp as CP
    COOLPROP_AVAILABLE = True
except ImportError:
    COOLPROP_AVAILABLE = False
    print("Warning: CoolProp not available. Using polynomial correlations instead.")
    print("For better accuracy, install CoolProp: pip install CoolProp")


class WorkingFluid(ABC):
    """
    Abstract base class for working fluids
    All working fluids must implement these methods
    """

    def __init__(self, name):
        self.name = name
        self.molecular_weight = None  # kg/kmol
        self.critical_temp = None     # K
        self.critical_pressure = None # Pa

    @abstractmethod
    def saturation_pressure(self, T):
        """
        Calculate saturation pressure from temperature

        Args:
            T: Temperature in Celsius (scalar or array)

        Returns:
            P_sat: Saturation pressure in bar (same shape as T)
        """
        pass

    @abstractmethod
    def saturation_temperature(self, p):
        """
        Calculate saturation temperature from pressure

        Args:
            p: Pressure in bar (scalar or array)

        Returns:
            T_sat: Saturation temperature in Celsius (same shape as p)
        """
        pass

    @abstractmethod
    def enthalpy_liquid(self, T=None, p=None):
        """
        Calculate enthalpy of saturated liquid

        Args:
            T: Temperature in Celsius (provide T or p, not both)
            p: Pressure in bar

        Returns:
            h_f: Liquid enthalpy in kJ/kg
        """
        pass

    @abstractmethod
    def enthalpy_vapor(self, T=None, p=None):
        """
        Calculate enthalpy of saturated vapor

        Args:
            T: Temperature in Celsius (provide T or p, not both)
            p: Pressure in bar

        Returns:
            h_g: Vapor enthalpy in kJ/kg
        """
        pass

    @abstractmethod
    def entropy_liquid(self, T=None, p=None):
        """
        Calculate entropy of saturated liquid

        Args:
            T: Temperature in Celsius (provide T or p, not both)
            p: Pressure in bar

        Returns:
            s_f: Liquid entropy in kJ/kgK
        """
        pass

    @abstractmethod
    def entropy_vapor(self, T=None, p=None):
        """
        Calculate entropy of saturated vapor

        Args:
            T: Temperature in Celsius (provide T or p, not both)
            p: Pressure in bar

        Returns:
            s_g: Vapor entropy in kJ/kgK
        """
        pass

    @abstractmethod
    def density_liquid(self, T=None, p=None):
        """
        Calculate density of saturated liquid

        Args:
            T: Temperature in Celsius
            p: Pressure in bar

        Returns:
            rho: Density in kg/m3
        """
        pass

    def enthalpy_two_phase(self, h_f, h_g, quality):
        """
        Calculate enthalpy of two-phase mixture

        Args:
            h_f: Liquid enthalpy in kJ/kg
            h_g: Vapor enthalpy in kJ/kg
            quality: Vapor quality (0 to 1)

        Returns:
            h: Mixture enthalpy in kJ/kg
        """
        return h_f * (1 - quality) + h_g * quality

    def entropy_two_phase(self, s_f, s_g, quality):
        """
        Calculate entropy of two-phase mixture

        Args:
            s_f: Liquid entropy in kJ/kgK
            s_g: Vapor entropy in kJ/kgK
            quality: Vapor quality (0 to 1)

        Returns:
            s: Mixture entropy in kJ/kgK
        """
        return s_f * (1 - quality) + s_g * quality

    def quality_from_enthalpy(self, h, h_f, h_g):
        """
        Calculate vapor quality from enthalpy

        Args:
            h: Mixture enthalpy in kJ/kg
            h_f: Liquid enthalpy in kJ/kg
            h_g: Vapor enthalpy in kJ/kg

        Returns:
            x: Vapor quality (0 to 1)
        """
        return (h - h_f) / (h_g - h_f)

    def quality_from_entropy(self, s, s_f, s_g):
        """
        Calculate vapor quality from entropy

        Args:
            s: Mixture entropy in kJ/kgK
            s_f: Liquid entropy in kJ/kgK
            s_g: Vapor entropy in kJ/kgK

        Returns:
            x: Vapor quality (0 to 1)
        """
        return (s - s_f) / (s_g - s_f)


def _preserve_input_shape(method):
    """Return size-1 *array* inputs as arrays of the same shape.

    ``CoolPropFluid._vectorize_coolprop`` hands back a Python float whenever
    both of its inputs hold a single value, so a one-site array such as
    ``np.array([28.0])`` used to come back as a float while ``np.array([28.0,
    27.0])`` came back as an array. Downstream, ``otec_sizing`` then returned
    a mix of floats and arrays for a single site and ``plant['m_WW_nom'][0]``
    raised ``TypeError``. True scalars still return a float.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        ref = next((a for a in (*args, *kwargs.values()) if a is not None), None)
        if ref is not None and np.ndim(ref) > 0 and np.ndim(result) == 0:
            return np.full(np.shape(ref), result, dtype=np.float64)
        return result
    return wrapper


class CoolPropFluid(WorkingFluid):
    """
    Working fluid using CoolProp library for accurate properties
    """

    def __init__(self, fluid_name, coolprop_name=None):
        """
        Args:
            fluid_name: Display name (e.g., 'Ammonia')
            coolprop_name: CoolProp identifier (e.g., 'NH3')
                          If None, uses fluid_name
        """
        super().__init__(fluid_name)

        if not COOLPROP_AVAILABLE:
            raise ImportError("CoolProp is not available. Cannot use CoolPropFluid.")

        self.coolprop_name = coolprop_name if coolprop_name else fluid_name

        # Get critical properties
        self.critical_temp = CP.PropsSI('Tcrit', self.coolprop_name)
        self.critical_pressure = CP.PropsSI('Pcrit', self.coolprop_name)
        self.molecular_weight = CP.PropsSI('M', self.coolprop_name) * 1000  # kg/kmol

    def _vectorize_coolprop(self, prop, input1_name, input1_val, input2_name, input2_val):
        """Vectorized CoolProp ``PropsSI`` call.

        CoolProp >= 7.x accepts 1-D numpy arrays directly for either input
        and does the iteration in C. Earlier OTEX versions used a Python
        list comprehension here, which dominated runtime for multi-year
        runs (millions of single-element calls). This implementation
        flattens N-D inputs before the call and restores the original
        shape afterwards.

        NOTE: callers must mask out NaN values before invoking this
        function. CoolProp 7.2.0 segfaults when its vectorised PropsSI
        receives NaN input. All current callers in this module already
        do that masking.
        """
        input1_arr = np.atleast_1d(input1_val)
        input2_arr = np.atleast_1d(input2_val)

        # Empty input → empty output (no CoolProp call). Checked first: an
        # empty array paired with a scalar otherwise reaches the scalar
        # branch below and fails indexing element 0.
        if input1_arr.size == 0:
            return np.empty(input1_arr.shape, dtype=np.float64)
        if input2_arr.size == 0:
            return np.empty(input2_arr.shape, dtype=np.float64)

        # Determine the output shape. When one input is broadcast against
        # the other, the non-scalar shape wins. When both are arrays they
        # must already have matching shapes (CoolProp does element-wise).
        if input1_arr.size > 1 and input2_arr.size > 1:
            if input1_arr.shape != input2_arr.shape:
                raise ValueError(
                    f"Shape mismatch in _vectorize_coolprop: "
                    f"{input1_arr.shape} vs {input2_arr.shape}"
                )
            original_shape = input1_arr.shape
        elif input1_arr.size > 1:
            original_shape = input1_arr.shape
        elif input2_arr.size > 1:
            original_shape = input2_arr.shape
        else:
            # Both scalar: return a Python float for backward compatibility.
            return CP.PropsSI(
                prop,
                input1_name, float(input1_arr.flat[0]),
                input2_name, float(input2_arr.flat[0]),
                self.coolprop_name,
            )

        # CoolProp.PropsSI requires 1-D inputs; flatten and reshape back.
        # When one input is scalar pass it as a Python float (broadcast).
        if input1_arr.size == 1:
            arg1 = float(input1_arr.flat[0])
        else:
            arg1 = input1_arr.ravel()
        if input2_arr.size == 1:
            arg2 = float(input2_arr.flat[0])
        else:
            arg2 = input2_arr.ravel()

        result = CP.PropsSI(
            prop, input1_name, arg1, input2_name, arg2, self.coolprop_name
        )
        return np.asarray(result).reshape(original_shape)

    @_preserve_input_shape
    def saturation_pressure(self, T):
        """Temperature in Celsius, returns pressure in bar"""
        T_arr = np.atleast_1d(T)
        T_K = T_arr + 273.15

        # Handle nan values
        if np.any(np.isnan(T_K)):
            # Create output array with same shape, filled with nan
            p_Pa = np.full_like(T_K, np.nan)
            # Only compute for valid (non-nan) values
            valid_mask = ~np.isnan(T_K)
            if np.any(valid_mask):
                p_Pa[valid_mask] = self._vectorize_coolprop('P', 'T', T_K[valid_mask], 'Q', 0)
        else:
            p_Pa = self._vectorize_coolprop('P', 'T', T_K, 'Q', 0)

        return p_Pa / 1e5  # Convert Pa to bar

    @_preserve_input_shape
    def saturation_temperature(self, p):
        """Pressure in bar, returns temperature in Celsius"""
        p_arr = np.atleast_1d(p)
        p_Pa = p_arr * 1e5

        # Handle nan values
        if np.any(np.isnan(p_Pa)):
            # Create output array with same shape, filled with nan
            T_K = np.full_like(p_Pa, np.nan)
            # Only compute for valid (non-nan) values
            valid_mask = ~np.isnan(p_Pa)
            if np.any(valid_mask):
                T_K[valid_mask] = self._vectorize_coolprop('T', 'P', p_Pa[valid_mask], 'Q', 0)
        else:
            T_K = self._vectorize_coolprop('T', 'P', p_Pa, 'Q', 0)

        return T_K - 273.15

    @_preserve_input_shape
    def enthalpy_liquid(self, T=None, p=None):
        """Returns enthalpy in kJ/kg"""
        if T is not None:
            T_arr = np.atleast_1d(T)
            T_K = T_arr + 273.15
            # Handle nan values
            if np.any(np.isnan(T_K)):
                h_J = np.full_like(T_K, np.nan)
                valid_mask = ~np.isnan(T_K)
                if np.any(valid_mask):
                    h_J[valid_mask] = self._vectorize_coolprop('H', 'T', T_K[valid_mask], 'Q', 0)
            else:
                h_J = self._vectorize_coolprop('H', 'T', T_K, 'Q', 0)
        elif p is not None:
            p_arr = np.atleast_1d(p)
            p_Pa = p_arr * 1e5
            # Handle nan values
            if np.any(np.isnan(p_Pa)):
                h_J = np.full_like(p_Pa, np.nan)
                valid_mask = ~np.isnan(p_Pa)
                if np.any(valid_mask):
                    h_J[valid_mask] = self._vectorize_coolprop('H', 'P', p_Pa[valid_mask], 'Q', 0)
            else:
                h_J = self._vectorize_coolprop('H', 'P', p_Pa, 'Q', 0)
        else:
            raise ValueError("Must provide either T or p")
        return h_J / 1000  # Convert J/kg to kJ/kg

    @_preserve_input_shape
    def enthalpy_vapor(self, T=None, p=None):
        """Returns enthalpy in kJ/kg"""
        if T is not None:
            T_arr = np.atleast_1d(T)
            T_K = T_arr + 273.15
            # Handle nan values
            if np.any(np.isnan(T_K)):
                h_J = np.full_like(T_K, np.nan)
                valid_mask = ~np.isnan(T_K)
                if np.any(valid_mask):
                    h_J[valid_mask] = self._vectorize_coolprop('H', 'T', T_K[valid_mask], 'Q', 1)
            else:
                h_J = self._vectorize_coolprop('H', 'T', T_K, 'Q', 1)
        elif p is not None:
            p_arr = np.atleast_1d(p)
            p_Pa = p_arr * 1e5
            # Handle nan values
            if np.any(np.isnan(p_Pa)):
                h_J = np.full_like(p_Pa, np.nan)
                valid_mask = ~np.isnan(p_Pa)
                if np.any(valid_mask):
                    h_J[valid_mask] = self._vectorize_coolprop('H', 'P', p_Pa[valid_mask], 'Q', 1)
            else:
                h_J = self._vectorize_coolprop('H', 'P', p_Pa, 'Q', 1)
        else:
            raise ValueError("Must provide either T or p")
        return h_J / 1000  # Convert J/kg to kJ/kg

    @_preserve_input_shape
    def entropy_liquid(self, T=None, p=None):
        """Returns entropy in kJ/kgK"""
        if T is not None:
            T_arr = np.atleast_1d(T)
            T_K = T_arr + 273.15
            # Handle nan values
            if np.any(np.isnan(T_K)):
                s_J = np.full_like(T_K, np.nan)
                valid_mask = ~np.isnan(T_K)
                if np.any(valid_mask):
                    s_J[valid_mask] = self._vectorize_coolprop('S', 'T', T_K[valid_mask], 'Q', 0)
            else:
                s_J = self._vectorize_coolprop('S', 'T', T_K, 'Q', 0)
        elif p is not None:
            p_arr = np.atleast_1d(p)
            p_Pa = p_arr * 1e5
            # Handle nan values
            if np.any(np.isnan(p_Pa)):
                s_J = np.full_like(p_Pa, np.nan)
                valid_mask = ~np.isnan(p_Pa)
                if np.any(valid_mask):
                    s_J[valid_mask] = self._vectorize_coolprop('S', 'P', p_Pa[valid_mask], 'Q', 0)
            else:
                s_J = self._vectorize_coolprop('S', 'P', p_Pa, 'Q', 0)
        else:
            raise ValueError("Must provide either T or p")
        return s_J / 1000  # Convert J/kgK to kJ/kgK

    @_preserve_input_shape
    def entropy_vapor(self, T=None, p=None):
        """Returns entropy in kJ/kgK"""
        if T is not None:
            T_arr = np.atleast_1d(T)
            T_K = T_arr + 273.15
            # Handle nan values
            if np.any(np.isnan(T_K)):
                s_J = np.full_like(T_K, np.nan)
                valid_mask = ~np.isnan(T_K)
                if np.any(valid_mask):
                    s_J[valid_mask] = self._vectorize_coolprop('S', 'T', T_K[valid_mask], 'Q', 1)
            else:
                s_J = self._vectorize_coolprop('S', 'T', T_K, 'Q', 1)
        elif p is not None:
            p_arr = np.atleast_1d(p)
            p_Pa = p_arr * 1e5
            # Handle nan values
            if np.any(np.isnan(p_Pa)):
                s_J = np.full_like(p_Pa, np.nan)
                valid_mask = ~np.isnan(p_Pa)
                if np.any(valid_mask):
                    s_J[valid_mask] = self._vectorize_coolprop('S', 'P', p_Pa[valid_mask], 'Q', 1)
            else:
                s_J = self._vectorize_coolprop('S', 'P', p_Pa, 'Q', 1)
        else:
            raise ValueError("Must provide either T or p")
        return s_J / 1000  # Convert J/kgK to kJ/kgK

    @_preserve_input_shape
    def density_liquid(self, T=None, p=None):
        """Returns density in kg/m3"""
        if T is not None:
            T_arr = np.atleast_1d(T)
            T_K = T_arr + 273.15
            # Handle nan values
            if np.any(np.isnan(T_K)):
                rho = np.full_like(T_K, np.nan)
                valid_mask = ~np.isnan(T_K)
                if np.any(valid_mask):
                    rho[valid_mask] = self._vectorize_coolprop('D', 'T', T_K[valid_mask], 'Q', 0)
            else:
                rho = self._vectorize_coolprop('D', 'T', T_K, 'Q', 0)
        elif p is not None:
            p_arr = np.atleast_1d(p)
            p_Pa = p_arr * 1e5
            # Handle nan values
            if np.any(np.isnan(p_Pa)):
                rho = np.full_like(p_Pa, np.nan)
                valid_mask = ~np.isnan(p_Pa)
                if np.any(valid_mask):
                    rho[valid_mask] = self._vectorize_coolprop('D', 'P', p_Pa[valid_mask], 'Q', 0)
            else:
                rho = self._vectorize_coolprop('D', 'P', p_Pa, 'Q', 0)
        else:
            raise ValueError("Must provide either T or p")
        return rho


class PolynomialAmmonia(WorkingFluid):
    """
    Ammonia using polynomial correlations (original OTEX implementation)
    Fast but less accurate than CoolProp
    Valid range: approximately 0-40°C
    """

    def __init__(self):
        super().__init__('Ammonia_Polynomial')
        self.molecular_weight = 17.031  # kg/kmol
        self.critical_temp = 405.4      # K
        self.critical_pressure = 113.3e5  # Pa

    def saturation_pressure(self, T):
        """
        Polynomial correlation for NH3 saturation pressure
        T in Celsius, returns p in bar
        """
        T = np.atleast_1d(T)
        p = 0.00002196*T**3 + 0.00193103*T**2 + 0.1695763*T + 4.25739601
        return p

    def saturation_temperature(self, p):
        """
        Inverse of saturation pressure (numerical solution)
        p in bar, returns T in Celsius, same shape as ``p`` (NaN for NaN)

        The cubic increases everywhere (its derivative has no real root),
        so Newton's method from the linear approximation finds the one
        root. It used to run ``fsolve`` element by element over the first
        axis, which for a 2-D ``p`` gave every row the temperature of its
        first element.
        """
        p = np.asarray(p, dtype=float)
        T = (p - 4.25739601) / 0.1695763
        with np.errstate(invalid='ignore'):
            for _ in range(50):
                step = ((self.saturation_pressure(T).reshape(T.shape) - p)
                        / (0.00006588*T**2 + 0.00386206*T + 0.1695763))
                T = T - step
                if not np.any(np.abs(step) > 1e-10):
                    break
        return np.atleast_1d(T)

    def enthalpy_vapor(self, T=None, p=None):
        """
        Enthalpy of saturated vapor
        Returns h in kJ/kg
        """
        if p is not None:
            p_val = np.atleast_1d(p)
        elif T is not None:
            p_val = self.saturation_pressure(T)
        else:
            raise ValueError("Must provide either T or p")

        h_g = 28.276*np.log(p_val) + 1418.1
        return h_g

    def entropy_vapor(self, T=None, p=None):
        """
        Entropy of saturated vapor
        Returns s in kJ/kgK
        """
        if p is not None:
            p_val = np.atleast_1d(p)
        elif T is not None:
            p_val = self.saturation_pressure(T)
        else:
            raise ValueError("Must provide either T or p")

        s_g = -0.352*np.log(p_val) + 6.1284
        return s_g

    def enthalpy_liquid(self, T=None, p=None):
        """
        Enthalpy of saturated liquid
        Returns h in kJ/kg
        """
        if p is not None:
            p_val = np.atleast_1d(p)
        elif T is not None:
            p_val = self.saturation_pressure(T)
        else:
            raise ValueError("Must provide either T or p")

        h_f = -0.0235*p_val**4 + 0.9083*p_val**3 - 12.93*p_val**2 + 97.316*p_val - 39.559
        return h_f

    def entropy_liquid(self, T=None, p=None):
        """
        Entropy of saturated liquid
        Returns s in kJ/kgK
        """
        if p is not None:
            p_val = np.atleast_1d(p)
        elif T is not None:
            p_val = self.saturation_pressure(T)
        else:
            raise ValueError("Must provide either T or p")

        s_f = 0.3947*np.log(p_val) + 0.4644
        return s_f

    def density_liquid(self, T=None, p=None):
        """
        Density of saturated liquid NH3
        Returns rho in kg/m3
        """
        # Simple correlation for NH3 liquid density
        # Based on temperature (pressure has small effect on liquid density)
        if T is not None:
            T_val = np.atleast_1d(T)
        elif p is not None:
            T_val = self.saturation_temperature(p)
        else:
            raise ValueError("Must provide either T or p")

        # Linear approximation: rho decreases with temperature
        # At 0°C: ~640 kg/m3, at 40°C: ~600 kg/m3
        rho = 640 - 1.0 * T_val
        return rho


def get_working_fluid(fluid_type='ammonia', use_coolprop=True):
    """
    Factory function to get a working fluid instance

    Args:
        fluid_type: Type of fluid ('ammonia', 'r134a', 'r245fa', 'propane', 'isobutane')
        use_coolprop: If True, use CoolProp (if available), else use polynomial

    Returns:
        WorkingFluid instance
    """

    fluid_type = fluid_type.lower()

    # If CoolProp requested and available
    if use_coolprop and COOLPROP_AVAILABLE:
        fluid_map = {
            'ammonia': ('Ammonia', 'NH3'),
            'r134a': ('R134a', 'R134a'),
            'r245fa': ('R245fa', 'R245fa'),
            'propane': ('Propane', 'Propane'),
            'isobutane': ('Isobutane', 'IsoButane'),
        }

        if fluid_type in fluid_map:
            name, cp_name = fluid_map[fluid_type]
            return CoolPropFluid(name, cp_name)
        else:
            raise ValueError(f"Unknown fluid type: {fluid_type}")

    # Fallback to polynomial correlations
    else:
        if fluid_type == 'ammonia':
            return PolynomialAmmonia()
        else:
            raise ValueError(f"Polynomial correlations only available for ammonia. "
                           f"Install CoolProp to use {fluid_type}")


# Saturation line of pure water, IAPWS-IF97 region 4 (Wagner et al. 2000,
# J. Eng. Gas Turbines Power 122, 150-182). Within 0.01 % of IAPWS-95 between
# 0 and 100 degC. The open (flash-steam) cycle uses it: its working fluid is
# the seawater itself, evaporating and condensing as pure water.
_IF97_N = (0.11670521452767e4, -0.72421316703206e6, -0.17073846940092e2,
           0.12020824702470e5, -0.32325550322333e7, 0.14915108613530e2,
           -0.48232657361591e4, 0.40511340542057e6, -0.23855557567849,
           0.65017534844798e3)


def water_saturation_pressure(T):
    """Saturation pressure [bar] of pure water at ``T`` [°C] (IAPWS-IF97)."""
    n = _IF97_N
    T_K = np.asarray(T, dtype=float) + 273.15
    theta = T_K + n[8] / (T_K - n[9])
    A = theta**2 + n[0] * theta + n[1]
    B = n[2] * theta**2 + n[3] * theta + n[4]
    C = n[5] * theta**2 + n[6] * theta + n[7]
    p = (2 * C / (-B + np.sqrt(B**2 - 4 * A * C)))**4 * 10.0
    return float(p) if np.ndim(T) == 0 else p


def water_saturation_temperature(p):
    """Saturation temperature [°C] of pure water at ``p`` [bar] (IAPWS-IF97)."""
    n = _IF97_N
    beta = (np.asarray(p, dtype=float) / 10.0)**0.25
    E = beta**2 + n[2] * beta + n[5]
    F = n[0] * beta**2 + n[3] * beta + n[6]
    G = n[1] * beta**2 + n[4] * beta + n[7]
    D = 2 * G / (-F - np.sqrt(F**2 - 4 * E * G))
    T = (n[9] + D - np.sqrt((n[9] + D)**2 - 4 * (n[8] + n[9] * D))) / 2 - 273.15
    return float(T) if np.ndim(p) == 0 else T


if __name__ == "__main__":
    # Test the working fluids module
    print("Testing Working Fluids Module\n")
    print("="*60)

    # Test polynomial ammonia (always available)
    print("\n1. Testing Polynomial Ammonia:")
    nh3_poly = PolynomialAmmonia()
    T_test = np.array([5, 10, 15, 20, 25])
    p_sat = nh3_poly.saturation_pressure(T_test)
    print(f"Temperature [°C]: {T_test}")
    print(f"Sat. Pressure [bar]: {p_sat}")
    print(f"Vapor Enthalpy [kJ/kg]: {nh3_poly.enthalpy_vapor(T=T_test)}")
    print(f"Liquid Density [kg/m3]: {nh3_poly.density_liquid(T=T_test)}")

    # Test CoolProp if available
    if COOLPROP_AVAILABLE:
        print("\n2. Testing CoolProp Ammonia:")
        nh3_cp = CoolPropFluid('Ammonia', 'NH3')
        p_sat_cp = nh3_cp.saturation_pressure(T_test)
        print(f"Temperature [°C]: {T_test}")
        print(f"Sat. Pressure [bar]: {p_sat_cp}")
        print(f"Vapor Enthalpy [kJ/kg]: {nh3_cp.enthalpy_vapor(T=T_test)}")
        print(f"Liquid Density [kg/m3]: {nh3_cp.density_liquid(T=T_test)}")

        print("\n3. Comparison (Polynomial vs CoolProp):")
        print(f"Pressure difference: {np.abs(p_sat - p_sat_cp).max():.4f} bar (max)")

        print("\n4. Testing other fluids with CoolProp:")
        for fluid in ['r134a', 'propane']:
            f = get_working_fluid(fluid, use_coolprop=True)
            print(f"\n{f.name}:")
            print(f"  Sat. Pressure at 20°C: {f.saturation_pressure(20)[0]:.3f} bar")
            print(f"  Vapor Enthalpy at 20°C: {f.enthalpy_vapor(T=20)[0]:.2f} kJ/kg")
    else:
        print("\nCoolProp not available. Install with: pip install CoolProp")

    print("\n" + "="*60)
    print("Testing complete!")
