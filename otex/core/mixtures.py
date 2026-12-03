# -*- coding: utf-8 -*-
"""
OTEX Ammonia-Water Mixture Properties

Thermodynamic properties of NH3-H2O mixtures for the Kalina and Uehara
cycles, from the Gibbs free energy formulation of Ibrahim & Klein (1993),
which follows Ziegler & Trepp (1984).

Each pure component has one Gibbs function for the liquid and one for the
gas, built from an equation for the volume and an equation for the heat
capacity. The liquid mixture adds an excess Gibbs energy; the gas mixture is
an ideal mixture of the two real gases. Enthalpy, entropy, volume and the
vapour-liquid equilibrium are all derivatives of those functions, so they
agree with each other: the vapour enthalpy and entropy depend on pressure,
and a cycle built on them cannot beat the Carnot limit.

Stated range of the formulation: 230-600 K, 0.2-110 bar.

Reference state: enthalpy and entropy of each pure saturated liquid are
close to zero at 0 degC (0.06 and -0.31 kJ/kg, 0.012 and 0.002 kJ/(kg K) for
ammonia and water). Only differences are meaningful.

Checks (tests/test_core_mixtures.py):
- the 1 bar check values printed in the M-PROPATH manual for this
  formulation (liquid and vapour composition and volume to 7 digits);
- pure ammonia and pure water against CoolProp (vapour pressure within
  0.6 %, latent heat within 0.1 % between 5 and 35 degC);
- the saturation table of Tillner-Roth & Friend (1998) between 0 and
  30 degC: bubble pressure within 1.5 % for ammonia mass fractions of 0.7
  and above, 4 % low at 0.6 and 7 % low at 0.5.

References:
    Ibrahim, O. M., Klein, S. A. (1993). Thermodynamic properties of
        ammonia-water mixtures. ASHRAE Transactions 99(1), 1495-1502.
    Ziegler, B., Trepp, C. (1984). Equation of state for ammonia-water
        mixtures. International Journal of Refrigeration 7(2), 101-106.
    Tillner-Roth, R., Friend, D. G. (1998). A Helmholtz free energy
        formulation of the thermodynamic properties of the mixture
        {water + ammonia}. J. Phys. Chem. Ref. Data 27(1), 63-96.

Note: CoolProp does not support the NH3-H2O binary pair in its HEOS backend.

@author: OTEX Development Team
"""

import numpy as np

# The formulation works with reduced variables: T/_T_B, P/_P_B, g/(R _T_B),
# h/(R _T_B), s/R and v _P_B/(R _T_B).
_R = 8.314       # kJ/(kmol K)
_T_B = 100.0     # K
_P_B = 10.0      # bar
_M_NH3 = 17.03026   # kg/kmol
_M_H2O = 18.0153    # kg/kmol

# Pure-component coefficients (Ibrahim & Klein 1993, Table 1).
#   A: liquid volume        v = A1 + A2 P + A3 T + A4 T^2
#   B: liquid heat capacity cp = B1 + B2 T + B3 T^2          (at P0)
#   C: gas volume           v = T/P + C1 + C2/T^3 + C3/T^11 + C4 P^2/T^11
#   D: ideal-gas heat capacity cp = D1 + D2 T + D3 T^2
#   h/s: enthalpy and entropy of liquid (L) and gas (G) at (T0, P0)
_NH3 = dict(
    A=(3.971423e-2, -1.790557e-5, -1.308905e-2, 3.752836e-3),
    B=(1.634519e1, -6.508119, 1.448937),
    C=(-1.049377e-2, -8.288224, -6.647257e2, -3.045352e3),
    D=(3.673647, 9.989629e-2, 3.617622e-2),
    hL=4.878573, hG=26.468879, sL=1.644773, sG=8.339026, T0=3.2252, P0=2.0,
)
_H2O = dict(
    A=(2.748796e-2, -1.016665e-5, -4.452025e-3, 8.389246e-4),
    B=(1.214557e1, -1.898065, 2.911966e-1),
    C=(2.136131e-2, -3.169291e1, -4.634611e4, 0.0),
    D=(4.019170, -5.175550e-2, 1.951939e-2),
    hL=21.821141, hG=60.965058, sL=5.733498, sG=13.453430, T0=5.0705, P0=3.0,
)

# Excess Gibbs energy of the liquid (Ibrahim & Klein 1993, Table 2), E1..E16.
_E = (-41.733398, 0.02414, 6.702285, -0.011475, 63.608967, -62.490768,
      1.761064, 0.008626, 0.387983, -0.004772, -4.648107, 0.836376,
      -3.553627, 0.000904, 24.361723, -20.736547)

# Mole fractions are kept this far from 0 and 1 inside logarithms.
_X_EPS = 1e-12


# --------------------------------------------------------------------------
# Reduced pure-component and excess functions
# --------------------------------------------------------------------------

def _liquid(c, T, P):
    """Reduced enthalpy, entropy and volume of a pure liquid."""
    A1, A2, A3, A4 = c['A']
    B1, B2, B3 = c['B']
    T0, P0 = c['T0'], c['P0']
    h = (c['hL'] + B1 * (T - T0) + B2 / 2 * (T**2 - T0**2) + B3 / 3 * (T**3 - T0**3)
         + (A1 - A4 * T**2) * (P - P0) + A2 / 2 * (P**2 - P0**2))
    s = (c['sL'] + B1 * np.log(T / T0) + B2 * (T - T0) + B3 / 2 * (T**2 - T0**2)
         - (A3 + 2 * A4 * T) * (P - P0))
    v = A1 + A2 * P + A3 * T + A4 * T**2
    return h, s, v


def _gas_departure(c, T, P):
    """Reduced enthalpy and entropy of a pure gas minus the ideal gas at (T, P)."""
    C1, C2, C3, C4 = c['C']
    h = C1 * P + 4 * C2 * P / T**3 + 12 * C3 * P / T**11 + 4 * C4 * P**3 / T**11
    s = 3 * C2 * P / T**4 + 11 * C3 * P / T**12 + 11 * C4 * P**3 / (3 * T**12)
    return h, s


def _gas(c, T, P):
    """Reduced enthalpy, entropy and volume of a pure gas."""
    C1, C2, C3, C4 = c['C']
    D1, D2, D3 = c['D']
    T0, P0 = c['T0'], c['P0']
    h_dep0, s_dep0 = _gas_departure(c, T0, P0)
    h_dep, s_dep = _gas_departure(c, T, P)
    h = (c['hG'] - h_dep0 + D1 * (T - T0) + D2 / 2 * (T**2 - T0**2)
         + D3 / 3 * (T**3 - T0**3) + h_dep)
    s = (c['sG'] - s_dep0 + D1 * np.log(T / T0) + D2 * (T - T0)
         + D3 / 2 * (T**2 - T0**2) - np.log(P / P0) + s_dep)
    v = T / P + C1 + C2 / T**3 + C3 / T**11 + C4 * P**2 / T**11
    return h, s, v


def _excess_functions(T, P):
    """Temperature and pressure functions F1, F2, F3 of the excess Gibbs energy."""
    E = _E
    F1 = E[0] + E[1] * P + (E[2] + E[3] * P) * T + E[4] / T + E[5] / T**2
    F2 = E[6] + E[7] * P + (E[8] + E[9] * P) * T + E[10] / T + E[11] / T**2
    F3 = E[12] + E[13] * P + E[14] / T + E[15] / T**2
    return F1, F2, F3


def _excess_properties(T, P, x):
    """Reduced excess enthalpy, entropy and volume of the liquid at mole fraction x."""
    E = _E
    d = 2 * x - 1
    w = x * (1 - x)
    h = w * ((E[0] + E[1] * P + 2 * E[4] / T + 3 * E[5] / T**2)
             + (E[6] + E[7] * P + 2 * E[10] / T + 3 * E[11] / T**2) * d
             + (E[12] + E[13] * P + 2 * E[14] / T + 3 * E[15] / T**2) * d * d)
    s = w * ((-(E[2] + E[3] * P) + E[4] / T**2 + 2 * E[5] / T**3)
             + (-(E[8] + E[9] * P) + E[10] / T**2 + 2 * E[11] / T**3) * d
             + (E[14] / T**2 + 2 * E[15] / T**3) * d * d)
    v = w * ((E[1] + E[3] * T) + (E[7] + E[9] * T) * d + E[13] * d * d)
    return h, s, v


def _phase_change_gibbs(T, P):
    """(g_liquid - g_gas)/T of pure ammonia and pure water, plus F1, F2, F3.

    Everything the equilibrium at (T, P) needs that does not depend on the
    composition.
    """
    out = []
    for c in (_NH3, _H2O):
        h_l, s_l, _ = _liquid(c, T, P)
        h_g, s_g, _ = _gas(c, T, P)
        out.append(((h_l - T * s_l) - (h_g - T * s_g)) / T)
    return (out[0], out[1]) + _excess_functions(T, P)


def _ln_k(x, T, dg_a, dg_w, F1, F2, F3):
    """ln(y_i/x_i) of ammonia and water for a liquid of mole fraction x."""
    d = 2 * x - 1
    w = x * (1 - x)
    poly = F1 + F2 * d + F3 * d * d
    g_e = w * poly
    dg_e = (1 - 2 * x) * poly + w * (2 * F2 + 4 * F3 * d)
    return (dg_a + (g_e + (1 - x) * dg_e) / T,
            dg_w + (g_e - x * dg_e) / T)


def _ln_bubble_sum(x, T, P):
    """ln(sum of y_i) for a liquid of mole fraction x: zero at the bubble point."""
    ln_ka, ln_kw = _ln_k(x, T, *_phase_change_gibbs(T, P))
    return np.log(x * np.exp(ln_ka) + (1 - x) * np.exp(ln_kw))


def _vapour_fraction(x, T, P):
    """Mole fraction of ammonia in the vapour in equilibrium with liquid x."""
    ln_ka, ln_kw = _ln_k(x, T, *_phase_change_gibbs(T, P))
    y_a = x * np.exp(ln_ka)
    return y_a / (y_a + (1 - x) * np.exp(ln_kw))


def _x_ln_x(x):
    """x ln(x), zero at x = 0."""
    x = np.asarray(x, dtype=float)
    safe = np.where(x > 0, x, 1.0)
    return np.where(x > 0, x * np.log(safe), 0.0)


def _mole_fraction(w):
    """Mole fraction of ammonia from its mass fraction."""
    w = np.asarray(w, dtype=float)
    return (w / _M_NH3) / (w / _M_NH3 + (1 - w) / _M_H2O)


def _mass_fraction(x):
    """Mass fraction of ammonia from its mole fraction."""
    x = np.asarray(x, dtype=float)
    return x * _M_NH3 / (x * _M_NH3 + (1 - x) * _M_H2O)


def _molar_mass(x):
    return x * _M_NH3 + (1 - x) * _M_H2O


# --------------------------------------------------------------------------
# Element-wise root finding
# --------------------------------------------------------------------------

def _find_root(fun, lo, hi, args=(), xtol=1e-11, max_iter=200, f_lo=None, f_hi=None):
    """Root of ``fun(x, *args)`` between ``lo`` and ``hi`` for every element.

    Illinois false position: keeps a bracket, converges faster than
    bisection. ``lo``, ``hi`` and ``args`` broadcast against each other; the
    result has their common shape. Elements whose end values do not bracket
    a root (or are NaN) return NaN. Only the elements still iterating are
    passed to ``fun``. ``f_lo`` and ``f_hi`` are the values of ``fun`` at the
    ends, for callers that already have them.
    """
    arrays = np.broadcast_arrays(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float),
                                 *[np.asarray(a, dtype=float) for a in args])
    shape = arrays[0].shape
    a = arrays[0].ravel().copy()
    b = arrays[1].ravel().copy()
    extra = [arr.ravel() for arr in arrays[2:]]

    with np.errstate(all='ignore'):
        fa = fun(a, *extra) if f_lo is None else np.broadcast_to(f_lo, shape).ravel()
        fb = fun(b, *extra) if f_hi is None else np.broadcast_to(f_hi, shape).ravel()
        root = np.full(a.shape, np.nan)
        exact_a, exact_b = fa == 0, fb == 0
        root[exact_a] = a[exact_a]
        root[exact_b & ~exact_a] = b[exact_b & ~exact_a]
        active = np.flatnonzero(np.isfinite(fa) & np.isfinite(fb) & (fa * fb < 0))
        a, b, fa, fb = a[active], b[active], fa[active], fb[active]
        extra = [arr[active] for arr in extra]

        for _ in range(max_iter):
            if active.size == 0:
                break
            x = b - fb * (b - a) / (fb - fa)
            fx = fun(x, *extra)
            crossed = fx * fb < 0
            # The end that is kept either moves to the old b or has its
            # function value halved, which stops it from being kept forever.
            a = np.where(crossed, b, a)
            fa = np.where(crossed, fb, 0.5 * fa)
            step = np.abs(x - b)
            b, fb = x, fx
            done = (step < xtol) | (fx == 0) | ~np.isfinite(fx)
            if np.any(done):
                root[active[done]] = np.where(np.isfinite(fx[done]), x[done], np.nan)
                keep = ~done
                active, a, b, fa, fb = active[keep], a[keep], b[keep], fa[keep], fb[keep]
                extra = [arr[keep] for arr in extra]
        if active.size:
            root[active] = b

    return root.reshape(shape)


def _scalar_if(result, *inputs):
    """Return a float when every input was a scalar, the array otherwise."""
    if all(np.ndim(v) == 0 for v in inputs):
        return float(np.asarray(result).reshape(-1)[0])
    return result


class AmmoniaWaterMixture:
    """
    Thermodynamic properties of the ammonia-water mixture.

    Ibrahim & Klein (1993) Gibbs free energy formulation; see the module
    docstring. Temperatures are in degC, pressures in bar, compositions are
    NH3 mass fractions, enthalpies in kJ/kg and entropies in kJ/(kg K). Every
    method accepts scalars or arrays that broadcast against each other.

    Stated range: 230-600 K, 0.2-110 bar, any composition.
    """

    def __init__(self):
        self.R = _R  # Universal gas constant [J/mol·K]
        self.M_NH3 = _M_NH3  # Molecular weight NH3 [g/mol]
        self.M_H2O = _M_H2O  # Molecular weight H2O [g/mol]

    # ----------------------------------------------------------------------
    # Saturation
    # ----------------------------------------------------------------------

    def saturation_pressure(self, T, x):
        """
        Bubble-point pressure of a liquid mixture

        Args:
            T: Temperature [°C]
            x: NH3 mass fraction of the liquid (0-1)

        Returns:
            P_sat: Bubble pressure [bar]
        """
        T_r, x_mol = self._reduced_T(T), self._clip(_mole_fraction(x))
        return _scalar_if(self._bubble_pressure(T_r, x_mol) * _P_B, T, x)

    def saturation_temperature(self, P, x):
        """
        Bubble-point temperature of a liquid mixture

        Args:
            P: Pressure [bar]
            x: NH3 mass fraction of the liquid (0-1)

        Returns:
            T_sat: Bubble temperature [°C]
        """
        P_r, x_mol = np.asarray(P, dtype=float) / _P_B, self._clip(_mole_fraction(x))
        return _scalar_if(self._bubble_temperature(P_r, x_mol) * _T_B - 273.15, P, x)

    def dew_pressure(self, T, y_vapor):
        """
        Dew-point pressure of a vapour mixture

        Args:
            T: Temperature [°C]
            y_vapor: NH3 mass fraction of the vapour (0-1)

        Returns:
            P_dew: Dew pressure [bar]
        """
        return self.flash_pressure(T, y_vapor, 1.0)

    def dew_temperature(self, P, y_vapor):
        """
        Dew-point temperature of a vapour mixture

        Args:
            P: Pressure [bar]
            y_vapor: NH3 mass fraction of the vapour (0-1)

        Returns:
            T_dew: Dew temperature [°C]
        """
        return self.flash_temperature(P, y_vapor, 1.0)

    def vapor_liquid_equilibrium(self, T, P, x_liquid):
        """
        Composition of the vapour in equilibrium with a liquid

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            x_liquid: NH3 mass fraction of the liquid (0-1)

        Returns:
            y_vapor: NH3 mass fraction of the vapour (0-1)
        """
        T_r, P_r = self._reduced_T(T), np.asarray(P, dtype=float) / _P_B
        x_mol = self._clip(_mole_fraction(x_liquid))
        with np.errstate(all='ignore'):
            y = _mass_fraction(_vapour_fraction(x_mol, T_r, P_r))
        return _scalar_if(y, T, P, x_liquid)

    def flash(self, T, P, z):
        """
        Split a mixture of overall composition z into liquid and vapour at (T, P)

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            z: Overall NH3 mass fraction (0-1)

        Returns:
            vapor_fraction: Mass fraction of the mixture that is vapour
                (0 for a sub-cooled liquid, 1 for a superheated vapour)
            x_liquid: NH3 mass fraction of the liquid (z when single-phase)
            y_vapor: NH3 mass fraction of the vapour (z when single-phase)
        """
        T_r, P_r, z_arr = np.broadcast_arrays(
            self._reduced_T(T), np.asarray(P, dtype=float) / _P_B, np.asarray(z, dtype=float))
        q, x, y = self._flash(T_r, P_r, z_arr)
        return tuple(_scalar_if(v, T, P, z) for v in (q, x, y))

    def flash_pressure(self, T, z, vapor_fraction):
        """
        Pressure at which a given mass fraction of the mixture is vapour

        Args:
            T: Temperature [°C]
            z: Overall NH3 mass fraction (0-1)
            vapor_fraction: Mass fraction that is vapour (0 = bubble point,
                1 = dew point)

        Returns:
            P: Pressure [bar]
        """
        T_r, z_arr, f = np.broadcast_arrays(
            self._reduced_T(T), np.asarray(z, dtype=float),
            np.asarray(vapor_fraction, dtype=float))
        z_mol = self._clip(_mole_fraction(z_arr))

        def residual(ln_p, T_r, z_mass, f):
            # Mass balance z = f y + (1 - f) x between the coexisting phases.
            x_mol, y_mol, _, _ = self._equilibrium(T_r, np.exp(ln_p))
            return z_mass - f * _mass_fraction(y_mol) - (1 - f) * _mass_fraction(x_mol)

        with np.errstate(all='ignore'):
            # Between the pressure at which an almost pure water liquid
            # boils (everything is vapour) and the bubble pressure of z.
            p_bubble = self._bubble_pressure(T_r, z_mol)
            p_low = self._bubble_pressure(T_r, np.full(T_r.shape, 1e-6))
            ln_p = _find_root(residual, np.log(p_low), np.log(p_bubble), args=(T_r, z_arr, f),
                              xtol=1e-12)
        pure = (z_mol <= 2 * _X_EPS) | (z_mol >= 1 - 2 * _X_EPS)
        P_r = np.where((f <= 0) | pure, p_bubble, np.exp(ln_p))
        return _scalar_if(P_r * _P_B, T, z, vapor_fraction)

    def flash_temperature(self, P, z, vapor_fraction):
        """
        Temperature at which a given mass fraction of the mixture is vapour

        Args:
            P: Pressure [bar]
            z: Overall NH3 mass fraction (0-1)
            vapor_fraction: Mass fraction that is vapour (0 = bubble point,
                1 = dew point)

        Returns:
            T: Temperature [°C]
        """
        P_r = np.asarray(P, dtype=float) / _P_B
        x_liq = self._liquid_at_vapor_fraction(z, vapor_fraction, P_r=P_r)
        T_r = self._bubble_temperature(P_r, x_liq)
        return _scalar_if(T_r * _T_B - 273.15, P, z, vapor_fraction)

    # ----------------------------------------------------------------------
    # Single-phase properties
    # ----------------------------------------------------------------------

    def enthalpy_liquid(self, T, P, x):
        """
        Liquid enthalpy of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            x: NH3 mass fraction (0-1)

        Returns:
            h_liq: Liquid enthalpy [kJ/kg]
        """
        return _scalar_if(self._liquid_properties(T, P, x)[0], T, P, x)

    def entropy_liquid(self, T, P, x):
        """
        Liquid entropy of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            x: NH3 mass fraction (0-1)

        Returns:
            s_liq: Liquid entropy [kJ/kg·K]
        """
        return _scalar_if(self._liquid_properties(T, P, x)[1], T, P, x)

    def density_liquid(self, T, P, x):
        """
        Liquid density of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            x: NH3 mass fraction (0-1)

        Returns:
            rho_liq: Liquid density [kg/m³]
        """
        return _scalar_if(1.0 / self._liquid_properties(T, P, x)[2], T, P, x)

    def enthalpy_vapor(self, T, P, y):
        """
        Vapor enthalpy of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            y: NH3 mass fraction in vapor (0-1)

        Returns:
            h_vap: Vapor enthalpy [kJ/kg]
        """
        return _scalar_if(self._vapor_properties(T, P, y)[0], T, P, y)

    def entropy_vapor(self, T, P, y):
        """
        Vapor entropy of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            y: NH3 mass fraction in vapor (0-1)

        Returns:
            s_vap: Vapor entropy [kJ/kg·K]
        """
        return _scalar_if(self._vapor_properties(T, P, y)[1], T, P, y)

    def density_vapor(self, T, P, y):
        """
        Vapor density of NH3-H2O mixture

        Args:
            T: Temperature [°C]
            P: Pressure [bar]
            y: NH3 mass fraction in vapor (0-1)

        Returns:
            rho_vap: Vapor density [kg/m³]
        """
        return _scalar_if(1.0 / self._vapor_properties(T, P, y)[2], T, P, y)

    # ----------------------------------------------------------------------
    # States of known pressure, composition and entropy or enthalpy
    # ----------------------------------------------------------------------

    def state_at_entropy(self, P, z, s, T_max=None):
        """
        State of a mixture of overall composition z at pressure P and entropy s

        The state may be liquid, two-phase or vapour. This is the end state
        of an isentropic expansion or compression to P.

        Args:
            P: Pressure [bar]
            z: Overall NH3 mass fraction (0-1)
            s: Entropy [kJ/kg·K]
            T_max: Upper bound of the temperature search [°C]; the inlet
                temperature of an expansion is a safe choice. Default 300 °C.

        Returns:
            dict with 'T' [°C], 'h' [kJ/kg], 's' [kJ/kg·K] and
            'vapor_fraction' (mass). NaN where no state exists below T_max.
        """
        return self._state_at(P, z, s, 's', T_max)

    def state_at_enthalpy(self, P, z, h, T_max=None):
        """
        State of a mixture of overall composition z at pressure P and enthalpy h

        Args:
            P: Pressure [bar]
            z: Overall NH3 mass fraction (0-1)
            h: Enthalpy [kJ/kg]
            T_max: Upper bound of the temperature search [°C]. Default 300 °C.

        Returns:
            dict with 'T' [°C], 'h' [kJ/kg], 's' [kJ/kg·K] and
            'vapor_fraction' (mass). NaN where no state exists below T_max.
        """
        return self._state_at(P, z, h, 'h', T_max)

    # ==================== Private Helper Methods ====================

    @staticmethod
    def _reduced_T(T):
        return (np.asarray(T, dtype=float) + 273.15) / _T_B

    @staticmethod
    def _clip(x_mol):
        return np.clip(x_mol, _X_EPS, 1 - _X_EPS)

    def _bubble_pressure(self, T_r, x_mol):
        """Reduced bubble pressure of a liquid of mole fraction x_mol."""
        T_K = T_r * _T_B
        # The mixture boils between the vapour pressures of its components.
        with np.errstate(all='ignore'):
            lo = np.log(0.2 * self._P_sat_H2O(T_K) / _P_B)
            hi = np.log(3.0 * self._P_sat_NH3(T_K) / _P_B)
        ln_p = _find_root(lambda ln_p, T, x: _ln_bubble_sum(x, T, np.exp(ln_p)),
                          lo, hi, args=(T_r, x_mol))
        return np.exp(ln_p)

    def _bubble_temperature(self, P_r, x_mol):
        """Reduced bubble temperature of a liquid of mole fraction x_mol."""
        P_bar = np.asarray(P_r, dtype=float) * _P_B
        with np.errstate(all='ignore'):
            lo = np.clip(self._T_sat_NH3_inverse(P_bar) - 15.0, 200.0, 640.0) / _T_B
            hi = np.clip(self._T_sat_H2O_inverse(P_bar) + 15.0, 200.0, 640.0) / _T_B
        return _find_root(lambda T, P, x: _ln_bubble_sum(x, T, P), lo, hi, args=(P_r, x_mol))

    def _equilibrium(self, T_r, P_r):
        """Mole fractions of the liquid and the vapour that coexist at (T, P).

        Also returns the state of mixtures that cannot split at (T, P):
        ``all_liquid`` above the vapour pressure of ammonia, ``all_vapor``
        below the vapour pressure of water. Compositions are NaN there.
        """
        T_r, P_r = np.broadcast_arrays(np.asarray(T_r, dtype=float), np.asarray(P_r, dtype=float))
        with np.errstate(all='ignore'):
            coeffs = _phase_change_gibbs(T_r, P_r)

            def residual(x, T, dg_a, dg_w, F1, F2, F3):
                ln_ka, ln_kw = _ln_k(x, T, dg_a, dg_w, F1, F2, F3)
                return np.log(x * np.exp(ln_ka) + (1 - x) * np.exp(ln_kw))

            lo = np.full(T_r.shape, _X_EPS)
            hi = np.full(T_r.shape, 1 - _X_EPS)
            r_lo = residual(lo, T_r, *coeffs)
            r_hi = residual(hi, T_r, *coeffs)
            x = _find_root(residual, lo, hi, args=(T_r,) + coeffs, f_lo=r_lo, f_hi=r_hi)
            ln_ka, _ = _ln_k(x, T_r, *coeffs)
            y = np.clip(x * np.exp(ln_ka), 0.0, 1.0)
        return x, y, r_hi <= 0, r_lo >= 0

    def _flash(self, T_r, P_r, z):
        """Vapour mass fraction and phase mass fractions of mixture z at (T, P)."""
        x_mol, y_mol, all_liquid, all_vapor = self._equilibrium(T_r, P_r)
        with np.errstate(all='ignore'):
            x, y = _mass_fraction(x_mol), _mass_fraction(y_mol)
            q = (z - x) / (y - x)
        q = np.where(all_liquid, 0.0, np.where(all_vapor, 1.0, q))
        q = np.where(np.isnan(q), np.nan, np.clip(q, 0.0, 1.0))
        # A single phase has the overall composition; the absent phase gets
        # it too, so its (unused) properties stay finite.
        single_phase = (q <= 0) | (q >= 1)
        return q, np.where(single_phase, z, x), np.where(single_phase, z, y)

    def _liquid_at_vapor_fraction(self, z, vapor_fraction, T_r=None, P_r=None):
        """Mole fraction of the liquid left when ``vapor_fraction`` of z has boiled.

        Give either the temperature (the pressure then follows) or the
        pressure (the temperature follows).
        """
        fixed = T_r if T_r is not None else P_r
        z_arr, f, fixed = np.broadcast_arrays(
            np.asarray(z, dtype=float), np.asarray(vapor_fraction, dtype=float),
            np.asarray(fixed, dtype=float))
        z_mol = self._clip(_mole_fraction(z_arr))

        def residual(x_mol, z_mass, f, fixed):
            # Mass balance z = f y + (1 - f) x along the bubble line.
            if T_r is not None:
                T, P = fixed, self._bubble_pressure(fixed, x_mol)
            else:
                T, P = self._bubble_temperature(fixed, x_mol), fixed
            y = _mass_fraction(_vapour_fraction(x_mol, T, P))
            return z_mass - f * y - (1 - f) * _mass_fraction(x_mol)

        with np.errstate(all='ignore'):
            x_mol = _find_root(residual, np.full(z_mol.shape, _X_EPS), z_mol,
                               args=(z_arr, f, fixed), xtol=1e-12)
        # At the bubble point nothing has boiled and the liquid is z itself;
        # a pure component keeps its composition whatever has boiled.
        pure = (z_mol <= 2 * _X_EPS) | (z_mol >= 1 - 2 * _X_EPS)
        return np.where((f <= 0) | pure, z_mol, x_mol)

    def _liquid_properties(self, T, P, x):
        """Enthalpy [kJ/kg], entropy [kJ/kg K] and volume [m3/kg] of the liquid."""
        T_r, P_r = self._reduced_T(T), np.asarray(P, dtype=float) / _P_B
        x_mol = _mole_fraction(x)
        with np.errstate(all='ignore'):
            h_a, s_a, v_a = _liquid(_NH3, T_r, P_r)
            h_w, s_w, v_w = _liquid(_H2O, T_r, P_r)
            h_e, s_e, v_e = _excess_properties(T_r, P_r, x_mol)
            s_mix = -(_x_ln_x(x_mol) + _x_ln_x(1 - x_mol))
            M = _molar_mass(x_mol)
            h = (x_mol * h_a + (1 - x_mol) * h_w + h_e) * _R * _T_B / M
            s = (x_mol * s_a + (1 - x_mol) * s_w + s_e + s_mix) * _R / M
            v = (x_mol * v_a + (1 - x_mol) * v_w + v_e) * _R * _T_B / (_P_B * 100.0) / M
        return h, s, v

    def _vapor_properties(self, T, P, y):
        """Enthalpy [kJ/kg], entropy [kJ/kg K] and volume [m3/kg] of the vapour."""
        T_r, P_r = self._reduced_T(T), np.asarray(P, dtype=float) / _P_B
        y_mol = _mole_fraction(y)
        with np.errstate(all='ignore'):
            h_a, s_a, v_a = _gas(_NH3, T_r, P_r)
            h_w, s_w, v_w = _gas(_H2O, T_r, P_r)
            s_mix = -(_x_ln_x(y_mol) + _x_ln_x(1 - y_mol))
            M = _molar_mass(y_mol)
            h = (y_mol * h_a + (1 - y_mol) * h_w) * _R * _T_B / M
            s = (y_mol * s_a + (1 - y_mol) * s_w + s_mix) * _R / M
            v = (y_mol * v_a + (1 - y_mol) * v_w) * _R * _T_B / (_P_B * 100.0) / M
        return h, s, v

    def _total_properties(self, T, P, z):
        """Enthalpy, entropy and vapour mass fraction of mixture z at (T, P)."""
        q, x, y = self._flash(self._reduced_T(T), np.asarray(P, dtype=float) / _P_B, z)
        h_l, s_l, _ = self._liquid_properties(T, P, x)
        h_v, s_v, _ = self._vapor_properties(T, P, y)
        return q * h_v + (1 - q) * h_l, q * s_v + (1 - q) * s_l, q

    def _state_at(self, P, z, value, prop, T_max):
        T_max = 300.0 if T_max is None else T_max
        P_arr, z_arr, target, T_hi = np.broadcast_arrays(
            np.asarray(P, dtype=float), np.asarray(z, dtype=float),
            np.asarray(value, dtype=float), np.asarray(T_max, dtype=float))
        index = 0 if prop == 'h' else 1

        def residual(T, P, z, target):
            return self._total_properties(T, P, z)[index] - target

        with np.errstate(all='ignore'):
            # No mixture is liquid much below the boiling point of ammonia;
            # the search never goes under the limit of the formulation.
            T_lo = np.maximum(self._T_sat_NH3_inverse(P_arr) - 10.0, 230.0) - 273.15
            T = _find_root(residual, T_lo, T_hi, args=(P_arr, z_arr, target), xtol=1e-9)
            h, s, q = (np.array(v, dtype=float) for v in self._total_properties(T, P_arr, z_arr))

            # A pure component boils at one temperature, so its properties
            # jump there and no temperature gives the target. The state is
            # then part liquid, part vapour: interpolate across the jump.
            found = h if prop == 'h' else s
            on_jump = np.abs(found - target) > 1e-7 * np.maximum(1.0, np.abs(target))
            if np.any(on_jump):
                below = self._total_properties(T[on_jump] - 1e-6, P_arr[on_jump], z_arr[on_jump])
                above = self._total_properties(T[on_jump] + 1e-6, P_arr[on_jump], z_arr[on_jump])
                weight = np.clip((target[on_jump] - below[index]) / (above[index] - below[index]),
                                 0.0, 1.0)
                h[on_jump] = below[0] + weight * (above[0] - below[0])
                s[on_jump] = below[1] + weight * (above[1] - below[1])
                q[on_jump] = below[2] + weight * (above[2] - below[2])
        inputs = (P, z, value, T_max)
        return {
            'T': _scalar_if(T, *inputs),
            'h': _scalar_if(h, *inputs),
            's': _scalar_if(s, *inputs),
            'vapor_fraction': _scalar_if(q, *inputs),
        }

    def _mass_to_mole_fraction(self, x_mass):
        """Convert mass fraction to mole fraction (vectorized, preserves shape)"""
        return _scalar_if(_mole_fraction(x_mass), x_mass)

    def _mole_to_mass_fraction(self, x_mol):
        """Convert mole fraction to mass fraction (vectorized, preserves shape)"""
        return _scalar_if(_mass_fraction(x_mol), x_mol)

    # The Antoine equations below only bracket the saturation searches; the
    # saturation states themselves come from the Gibbs functions.

    def _P_sat_NH3(self, T_K):
        """NH3 saturation pressure [bar] - Antoine equation (NIST), 239-371 K."""
        # log10(P/bar) = A - B/(T_K + C)
        A, B, C = 4.86886, 1113.928, -10.4
        return 10**(A - B / (T_K + C))

    def _P_sat_H2O(self, T_K):
        """H2O saturation pressure [bar] - Antoine equation (NIST), 255-373 K."""
        A, B, C = 4.6543, 1435.264, -64.848
        return 10**(A - B / (T_K + C))

    def _T_sat_NH3_inverse(self, P_bar):
        """Inverse of NH3 saturation pressure (Antoine inversion) [K]."""
        A, B, C = 4.86886, 1113.928, -10.4
        return B / (A - np.log10(P_bar)) - C

    def _T_sat_H2O_inverse(self, P_bar):
        """Inverse of H2O saturation pressure (Antoine inversion) [K]."""
        A, B, C = 4.6543, 1435.264, -64.848
        return B / (A - np.log10(P_bar)) - C


if __name__ == "__main__":
    mixture = AmmoniaWaterMixture()

    print("Ammonia-water mixture, Ibrahim & Klein (1993)\n")
    print(f"{'NH3 [%]':<10}{'P_bubble 24 C [bar]':<22}{'T_bubble 6 bar [C]':<22}{'y at 24 C [-]':<16}")
    for x in (0.5, 0.7, 0.9, 0.95, 0.99):
        p = mixture.saturation_pressure(24.0, x)
        print(f"{100 * x:<10.0f}{p:<22.3f}{mixture.saturation_temperature(6.0, x):<22.2f}"
              f"{mixture.vapor_liquid_equilibrium(24.0, p, x):<16.5f}")

    q, x_liq, y_vap = mixture.flash(24.0, 8.5, 0.9)
    print(f"\n90 % NH3 at 24 C and 8.5 bar: {100 * q:.1f} % vapour "
          f"({100 * y_vap:.2f} % NH3), liquid {100 * x_liq:.1f} % NH3")
