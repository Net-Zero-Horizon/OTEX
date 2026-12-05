# -*- coding: utf-8 -*-
"""
Saturation properties of the pure working fluids.

Ammonia, R134a, R245fa, propane and isobutane come from CoolProp; without
CoolProp, ammonia falls back to polynomial correlations (faster, less
accurate). Also the saturation line of pure water (IAPWS-IF97) for the
open cycle. The ammonia-water mixture of the Kalina and Uehara cycles is
in :mod:`otex.core.mixtures`.

@author: OTEX Development Team
"""

import functools

import numpy as np
from abc import ABC, abstractmethod

try:
    import CoolProp.CoolProp as CP
    COOLPROP_AVAILABLE = True
except ImportError:
    COOLPROP_AVAILABLE = False
    print("Warning: CoolProp not available. Using polynomial correlations instead.")
    print("For better accuracy, install CoolProp: pip install CoolProp")


class WorkingFluid(ABC):
    """Saturation properties of a pure working fluid.

    Temperatures in °C, pressures in bar, enthalpies in kJ/kg, entropies
    in kJ/(kg K). Inputs may be scalars or arrays.
    """

    def __init__(self, name):
        self.name = name
        self.molecular_weight = None  # kg/kmol
        self.critical_temp = None     # K
        self.critical_pressure = None # Pa

    @abstractmethod
    def saturation_pressure(self, T):
        """Saturation pressure [bar] at temperature ``T`` [°C], same shape as ``T``."""
        pass

    @abstractmethod
    def saturation_temperature(self, p):
        """Saturation temperature [°C] at pressure ``p`` [bar], same shape as ``p``."""
        pass

    @abstractmethod
    def enthalpy_liquid(self, T=None, p=None):
        """Saturated-liquid enthalpy [kJ/kg] at ``T`` [°C] or ``p`` [bar] (give one)."""
        pass

    @abstractmethod
    def enthalpy_vapor(self, T=None, p=None):
        """Saturated-vapour enthalpy [kJ/kg] at ``T`` [°C] or ``p`` [bar] (give one)."""
        pass

    @abstractmethod
    def entropy_liquid(self, T=None, p=None):
        """Saturated-liquid entropy [kJ/(kg K)] at ``T`` [°C] or ``p`` [bar] (give one)."""
        pass

    @abstractmethod
    def entropy_vapor(self, T=None, p=None):
        """Saturated-vapour entropy [kJ/(kg K)] at ``T`` [°C] or ``p`` [bar] (give one)."""
        pass

    @abstractmethod
    def density_liquid(self, T=None, p=None):
        """Saturated-liquid density [kg/m3] at ``T`` [°C] or ``p`` [bar] (give one)."""
        pass

    def enthalpy_two_phase(self, h_f, h_g, quality):
        """Enthalpy of a two-phase mixture of vapour quality ``quality`` (0-1)."""
        return h_f * (1 - quality) + h_g * quality

    def entropy_two_phase(self, s_f, s_g, quality):
        """Entropy of a two-phase mixture of vapour quality ``quality`` (0-1)."""
        return s_f * (1 - quality) + s_g * quality

    def quality_from_enthalpy(self, h, h_f, h_g):
        """Vapour quality from enthalpy; not clipped, so outside 0-1 for a single phase."""
        return (h - h_f) / (h_g - h_f)

    def quality_from_entropy(self, s, s_f, s_g):
        """Vapour quality from entropy; not clipped, so outside 0-1 for a single phase."""
        return (s - s_f) / (s_g - s_f)


def _preserve_input_shape(method):
    """Return size-1 *array* inputs as arrays of the same shape.

    ``CoolPropFluid._vectorize_coolprop`` returns a Python float when both
    of its inputs hold a single value; this turns it back into an array for
    a one-element array input such as ``np.array([28.0])``, so a one-site
    run gets arrays like any other. True scalars still return a float.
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
    """Working fluid with properties from CoolProp."""

    def __init__(self, fluid_name, coolprop_name=None):
        """
        Args:
            fluid_name: Display name (e.g. 'Ammonia')
            coolprop_name: CoolProp identifier (e.g. 'NH3'); defaults to
                fluid_name

        Raises ImportError if CoolProp is not installed.
        """
        super().__init__(fluid_name)

        if not COOLPROP_AVAILABLE:
            raise ImportError("CoolProp is not available. Cannot use CoolPropFluid.")

        self.coolprop_name = coolprop_name if coolprop_name else fluid_name

        self.critical_temp = CP.PropsSI('Tcrit', self.coolprop_name)
        self.critical_pressure = CP.PropsSI('Pcrit', self.coolprop_name)
        self.molecular_weight = CP.PropsSI('M', self.coolprop_name) * 1000  # kg/kmol

    def _vectorize_coolprop(self, prop, input1_name, input1_val, input2_name, input2_val):
        """Vectorized CoolProp ``PropsSI`` call.

        CoolProp >= 7 takes 1-D arrays for either input and loops in C.
        N-D inputs are flattened for the call and the result reshaped.
        Returns a Python float when both inputs hold one value; raises
        ``ValueError`` when two array inputs differ in shape.

        Callers must mask out NaN first: CoolProp 7.2.0 segfaults on NaN
        input.
        """
        input1_arr = np.atleast_1d(input1_val)
        input2_arr = np.atleast_1d(input2_val)

        # Before the scalar branch, which would fail to index an empty array.
        if input1_arr.size == 0:
            return np.empty(input1_arr.shape, dtype=np.float64)
        if input2_arr.size == 0:
            return np.empty(input2_arr.shape, dtype=np.float64)

        # The array input sets the output shape; two arrays must match.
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
            return CP.PropsSI(
                prop,
                input1_name, float(input1_arr.flat[0]),
                input2_name, float(input2_arr.flat[0]),
                self.coolprop_name,
            )

        # A single value goes in as a float and broadcasts against the array.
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

        # CoolProp segfaults on NaN: solve only the valid elements.
        if np.any(np.isnan(T_K)):
            p_Pa = np.full_like(T_K, np.nan)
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

        if np.any(np.isnan(p_Pa)):
            T_K = np.full_like(p_Pa, np.nan)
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
    Ammonia from polynomial correlations, valid from about 0 to 40 °C.
    Faster but less accurate than CoolProp.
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
        p in bar, returns T in Celsius, same shape as ``p`` but at least
        1-D (NaN for NaN)

        The cubic increases everywhere (its derivative has no real root),
        so Newton's method from the linear approximation finds the one
        root.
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
        if T is not None:
            T_val = np.atleast_1d(T)
        elif p is not None:
            T_val = self.saturation_temperature(p)
        else:
            raise ValueError("Must provide either T or p")

        # Fit to CoolProp, within 0.15 kg/m3 from -10 to 50 °C.
        return 638.70 - 1.3511 * T_val - 0.003205 * T_val**2


def get_working_fluid(fluid_type='ammonia', use_coolprop=True):
    """
    Working fluid by name.

    Args:
        fluid_type: 'ammonia', 'r134a', 'r245fa', 'propane' or 'isobutane'
            (case-insensitive)
        use_coolprop: Use CoolProp if it is installed; otherwise, or if
            False, the ammonia polynomials

    Raises ValueError for an unknown fluid, or for a fluid other than
    ammonia without CoolProp.
    """

    fluid_type = fluid_type.lower()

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


def water_vapour_volume(T):
    """Specific volume [m3/kg] of saturated steam at ``T`` [°C]: an ideal gas
    (R = 0.461526 kJ/kg K) at the IAPWS-IF97 saturation pressure, within
    0.2 % of IAPWS-95 below 30 °C."""
    T = np.asarray(T, dtype=float)
    return 0.461526 * (T + 273.15) / (water_saturation_pressure(T) * 100.0)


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
