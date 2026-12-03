# -*- coding: utf-8 -*-
"""
OTEX Thermodynamic Cycles Module
Implements different OTEC power cycles

Supported cycles:
- Rankine Closed Cycle (original)
- Rankine Open Cycle (Flash)
- Rankine Hybrid Cycle (Open-Closed)
- Kalina Cycle (NH3-H2O mixture: separator, regenerator, absorber)
- Uehara Cycle (Kalina loop with turbine extraction and a feed heater)

@author: OTEX Development Team
"""

import numpy as np
from abc import ABC, abstractmethod
from .fluids import WorkingFluid


def _to_scalar(x):
    """Coerce a 0-d or single-element array to a Python float.

    NumPy >= 2.0 raises ``TypeError`` for ``float(arr)`` when ``arr.ndim > 0``,
    even for 1-element arrays (was a deprecation warning since NumPy 1.25).
    Use this helper anywhere we want a scalar regardless of input ndim.
    """
    arr = np.asarray(x)
    if arr.size == 0:
        return float("nan")
    return float(arr.reshape(-1)[0])


class ThermodynamicCycle(ABC):
    """
    Abstract base class for thermodynamic power cycles
    """

    def __init__(self, name, working_fluid):
        """
        Args:
            name: Name of the cycle
            working_fluid: WorkingFluid instance
        """
        self.name = name
        self.fluid = working_fluid

    @abstractmethod
    def calculate_cycle_states(self, T_evap, T_cond, p_evap, p_cond, inputs):
        """
        Calculate thermodynamic states at all points in the cycle

        Args:
            T_evap: Evaporator temperature [°C]
            T_cond: Condenser temperature [°C]
            p_evap: Evaporator pressure [bar]
            p_cond: Condenser pressure [bar]
            inputs: Dictionary with efficiencies and other parameters

        Returns:
            states: Dictionary with thermodynamic states
                   e.g., {'h_1': ..., 'h_2': ..., 's_1': ..., etc.}
        """
        pass

    @abstractmethod
    def calculate_mass_flow(self, p_gross, states):
        """
        Calculate required mass flow rate for target gross power

        Args:
            p_gross: Target gross power output [kW] (negative value)
            states: Dictionary with thermodynamic states

        Returns:
            m_fluid: Mass flow rate [kg/s]
        """
        pass

    @abstractmethod
    def calculate_pump_power(self, m_fluid, states, inputs):
        """
        Calculate pump power consumption

        Args:
            m_fluid: Mass flow rate [kg/s]
            states: Dictionary with thermodynamic states
            inputs: Dictionary with efficiencies

        Returns:
            p_pump: Pump power [kW] (negative value)
        """
        pass

    def calculate_heat_transfer(self, m_fluid, states):
        """
        Calculate heat transfer in evaporator and condenser

        Args:
            m_fluid: Mass flow rate [kg/s]
            states: Dictionary with thermodynamic states

        Returns:
            Q_evap: Evaporator heat transfer [kW]
            Q_cond: Condenser heat transfer [kW]
        """
        Q_evap = m_fluid * (states['h_3'] - states['h_2'])
        Q_cond = m_fluid * (states['h_1'] - states['h_4'])
        return Q_evap, Q_cond


class RankineClosedCycle(ThermodynamicCycle):
    """
    Closed Rankine Cycle (original OTEX implementation)

    Cycle diagram:
    1 → 2: Pump (liquid compression)
    2 → 3: Evaporator (heating to saturated vapor)
    3 → 4: Turbine (expansion to two-phase)
    4 → 1: Condenser (cooling to saturated liquid)
    """

    def __init__(self, working_fluid):
        super().__init__('Rankine Closed', working_fluid)

    def calculate_cycle_states(self, T_evap, T_cond, p_evap, p_cond, inputs):
        """
        Calculate Rankine cycle states

        Returns states dictionary with:
        - h_1, s_1: Condenser outlet (saturated liquid)
        - h_2, s_2: Pump outlet (compressed liquid)
        - h_3, s_3: Evaporator outlet (saturated vapor)
        - h_4, s_4: Turbine outlet (two-phase mixture)
        - x_4: Vapor quality at turbine outlet
        """

        eff_isen_turb = inputs['eff_isen_turb']
        eff_isen_pump = inputs['eff_isen_pump']

        # Use scalar density value - liquid density is nearly constant with pressure
        if 'rho_NH3' in inputs:
            rho_fluid = inputs['rho_NH3']
        else:
            # Use a scalar pressure for density calculation (take mean if array)
            p_cond_scalar = np.mean(p_cond) if isinstance(p_cond, np.ndarray) else p_cond
            rho_fluid = self.fluid.density_liquid(p=p_cond_scalar)

        # State 1: Condenser outlet (saturated liquid at p_cond)
        h_1 = self.fluid.enthalpy_liquid(p=p_cond)
        s_1 = self.fluid.entropy_liquid(p=p_cond)

        # State 2: Pump outlet (compressed liquid at p_evap)
        # Pump work: W_pump = v * (p2 - p1) / eff
        # For liquid, v ≈ 1/rho
        h_2 = 1/rho_fluid * (p_evap - p_cond) * 100000/1000 / eff_isen_pump + h_1
        # Entropy approximately constant for liquid compression
        s_2 = s_1

        # State 3: Evaporator outlet (saturated vapor at p_evap)
        h_3 = self.fluid.enthalpy_vapor(p=p_evap)
        s_3 = self.fluid.entropy_vapor(p=p_evap)

        # State 4: Turbine outlet (two-phase at p_cond)
        # First calculate isentropic expansion (s_4s = s_3)
        h_4_liq = self.fluid.enthalpy_liquid(p=p_cond)
        h_4_vap = self.fluid.enthalpy_vapor(p=p_cond)
        s_4_liq = self.fluid.entropy_liquid(p=p_cond)
        s_4_vap = self.fluid.entropy_vapor(p=p_cond)

        # Quality at isentropic state
        x_4_isen = self.fluid.quality_from_entropy(s_3, s_4_liq, s_4_vap)
        h_4_isen = self.fluid.enthalpy_two_phase(h_4_liq, h_4_vap, x_4_isen)

        # Actual state accounting for turbine efficiency
        h_4 = (h_4_isen - h_3) * eff_isen_turb + h_3

        # Actual quality
        x_4 = self.fluid.quality_from_enthalpy(h_4, h_4_liq, h_4_vap)
        s_4 = self.fluid.entropy_two_phase(s_4_liq, s_4_vap, x_4)

        states = {
            'h_1': h_1,
            's_1': s_1,
            'h_2': h_2,
            's_2': s_2,
            'h_3': h_3,
            's_3': s_3,
            'h_4': h_4,
            's_4': s_4,
            'x_4': x_4,
            'h_4_isen': h_4_isen,
            'x_4_isen': x_4_isen,
        }

        return states

    def calculate_mass_flow(self, p_gross, states):
        """
        Calculate mass flow from gross power output
        p_gross is negative (convention: power out is negative)

        W_gross = m * (h_4 - h_3)
        """
        m_fluid = p_gross / (states['h_4'] - states['h_3'])
        return m_fluid

    def calculate_pump_power(self, m_fluid, states, inputs):
        """
        Calculate pump power consumption

        W_pump = m * (h_2 - h_1) / eff_mech
        """
        eff_mech = inputs['eff_pump_NH3_mech']
        p_pump = m_fluid * (states['h_2'] - states['h_1']) / eff_mech
        return p_pump


class RankineOpenCycle(ThermodynamicCycle):
    """
    Open Rankine Cycle (Flash Steam)
    Uses seawater directly as working fluid

    This is a simplified implementation suitable for OTEC analysis.
    Assumes:
    - Flash evaporation of warm seawater under vacuum
    - Steam expansion through turbine
    - Surface condensation with cold seawater
    - Simplified water/steam properties
    """

    def __init__(self):
        # Open cycle doesn't need a separate working fluid
        # It uses seawater directly
        super().__init__('Rankine Open (Flash)', None)

    def calculate_cycle_states(self, T_evap, T_cond, p_evap, p_cond, inputs):
        """
        Flash steam cycle calculation

        States (simplified):
        1: Warm seawater inlet (liquid)
        2: Flash chamber exit (two-phase)
        3: Turbine inlet (saturated vapor from flash chamber)
        4: Turbine exit (two-phase after expansion)

        Simplified water/steam properties used
        """

        # T_evap is the saturation temperature of the flash chamber, where
        # the steam forms; the plant passes T_WW_in - del_T_WW - T_pinch_WW,
        # so the warm seawater leaves the chamber T_pinch_WW above it.
        # T_cond is the condensing temperature.
        #
        # The steam used to form 3 K below T_evap, on top of the temperature
        # drop and pinch the plant had already taken off: the plant flashed
        # 3 K colder than its own design temperature.
        T_flash = T_evap

        # State 1: liquid water at the flash temperature (simplified:
        # h = cp * T). The water that flashes leaves this state.
        cp_water = 4.18  # kJ/kg·K (specific heat of water)
        h_1 = cp_water * T_evap
        s_1 = cp_water * np.log((T_evap + 273.15) / 273.15)  # Simplified entropy

        # Latent heat of vaporization at flash temperature (temperature dependent)
        h_fg_flash = 2500 - 2.4 * T_flash  # Approximate kJ/kg at flash temperature

        # Saturation enthalpy of liquid at flash temperature
        h_f_flash = cp_water * T_flash
        h_g_flash = h_f_flash + h_fg_flash

        # Fraction of the warm seawater that flashes when it cools by
        # inputs['del_T_WW'] (3 K if not given). Only calculate_mass_flow
        # uses it; the plant takes the seawater flow from its heat balance.
        del_T_WW = inputs.get('del_T_WW', 3.0)
        quality_flash = np.where(h_fg_flash > 0, cp_water * del_T_WW / h_fg_flash, 0)
        # Typical flash quality for OTEC: 0.5-1.5% (0.005-0.015)
        quality_flash = np.clip(quality_flash, 0.001, 0.02)

        h_2 = h_1  # Isenthalpic flash (energy conserved)
        s_2 = s_1  # Approximate

        # State 3: Saturated vapor to turbine (separator output)
        h_3 = h_g_flash
        # Simplified entropy for saturated vapor at flash temperature
        s_3 = cp_water * np.log((T_flash + 273.15) / 273.15) + h_fg_flash / (T_flash + 273.15)

        # State 4: Turbine exit (isentropic expansion, then actual with efficiency)
        # Expansion to condenser pressure

        # Condenser saturation properties
        h_f_cond = cp_water * T_cond
        h_fg_cond = 2500 - 2.4 * T_cond
        h_g_cond = h_f_cond + h_fg_cond

        # Isentropic entropy at condenser pressure (simplified)
        s_f_cond = cp_water * np.log((T_cond + 273.15) / 273.15)
        s_fg_cond = h_fg_cond / (T_cond + 273.15)
        s_g_cond = s_f_cond + s_fg_cond

        # Quality at isentropic state
        # Handle both scalar and array inputs
        x_4_isen = np.where(s_fg_cond > 0,
                            np.clip((s_3 - s_f_cond) / s_fg_cond, 0, 1),
                            0)

        h_4_isen = h_f_cond + x_4_isen * h_fg_cond

        # Actual state accounting for turbine efficiency
        eff_isen_turb = inputs.get('eff_isen_turb', 0.82)
        h_4 = (h_4_isen - h_3) * eff_isen_turb + h_3

        # Actual quality
        x_4 = np.where(h_fg_cond > 0, (h_4 - h_f_cond) / h_fg_cond, 0)
        x_4 = np.clip(x_4, 0, 1)
        s_4 = s_f_cond + x_4 * s_fg_cond

        states = {
            'h_1': h_1,
            's_1': s_1,
            'h_2': h_2,
            's_2': s_2,
            'h_3': h_3,
            's_3': s_3,
            'h_4': h_4,
            's_4': s_4,
            'x_4': x_4,
            'h_4_isen': h_4_isen,
            'x_4_isen': x_4_isen,
            'quality_flash': quality_flash,
            # Condensate (fresh water) leaving the condenser.
            'h_cond_out': cp_water * T_cond,
            # Temperatures stored so calculate_heat_transfer can compute
            # the flash latent-heat duty without re-deriving them.
            'T_evap': T_evap,
            'T_cond': T_cond,
            'T_flash': T_flash,
        }

        return states

    def calculate_mass_flow(self, p_gross, states):
        """
        Calculate mass flow from gross power output

        For open cycle, p_gross is the steam turbine power
        Note: This is the STEAM mass flow, not total seawater flow
        Total seawater flow = m_steam / quality_flash

        W_gross = m_steam * (h_4 - h_3)
        """
        # Mass flow of steam through turbine
        m_steam = p_gross / (states['h_4'] - states['h_3'])

        # Store for later use
        states['m_steam'] = m_steam

        # Total warm seawater flow needed
        if states['quality_flash'] > 0:
            m_seawater_total = m_steam / states['quality_flash']
        else:
            m_seawater_total = m_steam * 100  # Assume 1% flash if not calculated

        return m_seawater_total

    def calculate_pump_power(self, m_fluid, states, inputs):
        """
        Calculate pump power consumption for open cycle

        For open cycle, pump power includes:
        1. Warm water pumps (large flow rate for flash evaporation)
        2. Cold water pumps (for condensation)
        3. Vacuum pumps for non-condensable gases removal
        4. Condensate extraction pumps

        Note: Open cycle requires MUCH larger seawater flow rates than closed cycle
        because only a small fraction (~0.5-1.5%) flashes to steam.

        Args:
            m_fluid: Total warm seawater mass flow [kg/s]
            states: Dictionary with thermodynamic states
            inputs: Dictionary with pump parameters

        Returns:
            p_pump_total: Total pump power [kW] (positive value)
        """
        # Get pump efficiencies
        eff_pump_mech = inputs.get('eff_pump_SW_mech', 0.90)
        eff_pump_hydr = inputs.get('eff_pump_SW_hyd', 0.80)
        eff_pump = eff_pump_mech * eff_pump_hydr

        # Seawater density
        rho_sw = inputs.get('rho_SW', 1025)  # kg/m³

        # --- Warm water pump ---
        # Head required: intake depth + friction losses + flash chamber vacuum head
        # Typical: 5-10 m for intake + 3-5 m friction + 5-8 m vacuum head
        head_ww = inputs.get('head_WW_pump', 15)  # meters
        g = 9.81  # m/s²

        # Warm water flow is the total seawater flow (m_fluid)
        m_ww = m_fluid
        p_pump_ww = m_ww * g * head_ww / (eff_pump * 1000)  # kW

        # --- Cold water pump ---
        # Cold water flow determined by condenser heat balance
        # Typically 1.5-2x warm water flow for open cycle
        # Cold water comes from ~1000m depth, so higher head
        cw_ww_ratio = inputs.get('CW_WW_ratio', 1.8)
        m_cw = m_ww * cw_ww_ratio
        head_cw = inputs.get('head_CW_pump', 25)  # meters (deeper intake)
        p_pump_cw = m_cw * g * head_cw / (eff_pump * 1000)  # kW

        # --- Vacuum pump ---
        # Non-condensable gas removal (dissolved gases released during flash)
        # Typically 2-4% of gross power for open cycle
        vacuum_pump_factor = inputs.get('vacuum_pump_factor', 0.035)  # 3.5%
        p_gross = inputs.get('p_gross', -100000)
        p_vacuum = abs(p_gross) * vacuum_pump_factor

        # --- Condensate pump ---
        # Extract fresh water from condenser
        m_steam = states.get('m_steam', m_fluid * 0.01)  # Steam flow
        if hasattr(m_steam, '__len__'):
            m_condensate = m_steam
        else:
            m_condensate = np.atleast_1d(m_steam)
        head_condensate = 10  # meters
        p_pump_condensate = m_condensate * g * head_condensate / (eff_pump * 1000)

        # Total pump power. Note: the warm- and cold-seawater pump terms
        # above duplicate what plant/sizing.py computes from pipe friction.
        # Open cycle is currently used standalone (not in the regional
        # plant pipeline) so the duplication does not corrupt production
        # results, but a future refactor should choose one accounting site.
        p_pump_total = p_pump_ww + p_pump_cw + p_vacuum + p_pump_condensate

        return p_pump_total

    def calculate_heat_transfer(self, m_fluid, states):
        """
        Heat duties for the open (flash-evaporation) cycle.

        The base-class formula `Q = m * (h_3 - h_2)` is wrong for the
        open cycle because m_fluid is the total warm-seawater flow but
        only m_steam = m_fluid * quality_flash actually evaporates.
        Using the base formula gave Q_evap ~190× the real value (the
        NH3-water enthalpy span got multiplied by the entire seawater
        flow instead of just the flashed vapor). Net efficiency reported
        by code paths that consume Q_evap was correspondingly off.

        Returns the same 2-tuple shape as the base class:
            Q_evap = heat absorbed from warm seawater  (≡ m_steam·h_fg)
            Q_cond = heat rejected to cold seawater    (steam condensation)
        """
        m_steam = np.atleast_1d(states.get('m_steam', m_fluid * states.get('quality_flash', 0.01)))
        T_flash = np.atleast_1d(states.get('T_flash', 18.0))
        h_fg_flash = 2500.0 - 2.4 * T_flash
        Q_evap = m_steam * h_fg_flash

        # Steam condenses from state 4 (turbine outlet, two-phase) to
        # saturated liquid at T_cond. The reference enthalpy of liquid
        # water at T_cond closes the heat-rejection balance.
        cp_water = 4.18
        T_cond_arr = np.atleast_1d(states.get('T_cond', 9.0))
        h_f_cond = cp_water * T_cond_arr
        Q_cond = m_steam * (h_f_cond - np.atleast_1d(states['h_4']))
        return Q_evap, Q_cond


# Points of the working-fluid temperature profiles of the mixture cycles:
# the boiling part of the evaporator, and the absorber-condenser from its
# inlet to the bubble point.
_PROFILE_POINTS = 16
# The design search of the mixture cycles visits separator and
# condenser-outlet temperatures on a grid of 1/_NODES_PER_K kelvin, the
# resolution to which the plant rounds the evaporating and condensing
# temperatures of the pure fluids.
_NODES_PER_K = 10
# Rows a state table keeps before it starts over.
_TABLE_LIMIT = 400000
# Stands for "derive this one" (NaN) in the keys of a state table.
_DERIVE = -1.0e9


def _node_temperature(k):
    """Temperature [°C] of design-search node ``k``."""
    return np.asarray(k, dtype=float) / _NODES_PER_K


def _nearest_node(T):
    """Design-search node nearest to temperature ``T`` [°C]."""
    return np.round(np.asarray(T, dtype=float) * _NODES_PER_K)


def _interp_rows(x, xp, fp):
    """``np.interp`` row by row: ``xp`` increases along the last axis of each row."""
    n = xp.shape[-1]
    with np.errstate(invalid='ignore'):
        i = np.clip(np.sum(xp < x[..., None], axis=-1), 1, n - 1)[..., None]
        x0 = np.take_along_axis(xp, i - 1, -1)[..., 0]
        x1 = np.take_along_axis(xp, i, -1)[..., 0]
        f0 = np.take_along_axis(fp, i - 1, -1)[..., 0]
        f1 = np.take_along_axis(fp, i, -1)[..., 0]
        w = np.clip(np.where(x1 > x0, (x - x0) / (x1 - x0), 0.0), 0.0, 1.0)
    return f0 + w * (f1 - f0)


class _StateTable:
    """Solutions of a mixture cycle, kept by the four numbers that define them.

    A row is defined by the separator temperature, the condenser-outlet
    temperature and the evaporator and condenser pressures. NaN in a
    temperature or in its pressure means "derive it from the other one".
    The design search and the hourly operation of a plant visit the same
    few thousand rows over and over, so each is solved once.
    """

    def __init__(self, solve):
        self._solve = solve
        self._row = {}
        self._data = {}
        self._size = 0

    def rows(self, T_evap, T_cond, p_evap, p_cond):
        """Row of every element (-1 where the element defines no state)."""
        arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                       for a in (T_evap, T_cond, p_evap, p_cond)))
        shape = arrays[0].shape
        keys = np.stack([a.ravel() for a in arrays], axis=1)
        missing_value = np.isnan(keys)
        defined = (~(missing_value[:, 0] & missing_value[:, 2])
                   & ~(missing_value[:, 1] & missing_value[:, 3])
                   & np.all(np.isfinite(keys) | missing_value, axis=1))
        keys = np.where(missing_value, _DERIVE, keys)
        result = np.full(keys.shape[0], -1, dtype=np.intp)
        if not np.any(defined):
            return result.reshape(shape)

        # The distinct rows: a lexicographic sort of the columns is five
        # times as fast as ``np.unique(axis=0)``, which sorts rows as bytes.
        keys = keys[defined]
        order = np.lexsort(keys.T[::-1])
        ordered = keys[order]
        first = np.empty(len(ordered), dtype=bool)
        first[0] = True
        first[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
        distinct = ordered[first]
        inverse = np.empty(len(ordered), dtype=np.intp)
        inverse[order] = np.cumsum(first) - 1
        found = np.fromiter((self._row.get(row.tobytes(), -1) for row in distinct),
                            dtype=np.intp, count=len(distinct))
        new = np.flatnonzero(found < 0)
        if new.size:
            if self._size + new.size > _TABLE_LIMIT:
                self._row, self._data, self._size = {}, {}, 0
                new = np.arange(len(distinct))
            solved = self._solve(*(np.where(column == _DERIVE, np.nan, column)
                                   for column in distinct[new].T))
            for name, values in solved.items():
                values = np.asarray(values, dtype=float)
                if values.ndim == 0:
                    values = np.full(new.size, float(values))
                self._data[name] = (values.copy() if name not in self._data
                                    else np.concatenate([self._data[name], values]))
            found[new] = np.arange(self._size, self._size + new.size)
            self._size += new.size
            for row, index in zip(distinct[new], found[new]):
                self._row[row.tobytes()] = index
        result[defined] = found[inverse]
        return result.reshape(shape)

    def column(self, name):
        """All the rows of one quantity."""
        return self._data[name]

    def take(self, rows, names=None):
        """The quantities ``names`` (all by default) at ``rows``; NaN where a row is -1."""
        if not self._data:
            # Nothing was ever solved: learn the quantities from a row that
            # defines no state.
            self._data = {name: np.asarray(v, dtype=float)[:0] for name, v in
                          self._solve(*(np.full(1, np.nan),) * 4).items()}
        rows = np.asarray(rows)
        valid = rows >= 0
        out = {}
        for name in (self._data if names is None else names):
            column = self._data[name]
            if column.shape[0] == 0:
                out[name] = np.full(rows.shape + column.shape[1:], np.nan)
                continue
            values = column[np.where(valid, rows, 0)]
            mask = valid.reshape(valid.shape + (1,) * (column.ndim - 1))
            out[name] = np.where(mask, values, np.nan)
        return out


class _AbsorptionCycle(ThermodynamicCycle):
    """
    Ammonia-water cycles: Kalina (KCS-11 type) and Uehara.

    Streams and states follow Uehara, Ikegami & Nishida (1998), Trans.
    JSME B 64(624), 2750-2755, Fig. 1. The basic solution has NH3 mass
    fraction ``x_basic`` (state 5):

      2 -> 3   pump, condenser outlet to evaporator pressure
      3 -> 4   regenerator: the lean liquid from the separator preheats it
      4 -> 5   evaporator: warm seawater boils part of it
      5 -> 6+7 separator: rich vapour 6 (mass fraction ``split_ratio`` of
               the flow) and lean liquid 7
      6 -> 10  turbine, to the condenser pressure
      7 -> 8   regenerator (hot side), 8 -> 9 throttle to the condenser pressure
      9 + 10 -> 1  absorber: the lean liquid takes up the turbine exhaust
      1 -> 2   condenser: cold seawater cools the mixture to the bubble point

    :class:`UeharaCycle` adds the extraction between two turbine stages
    and a feed heater (states 11, 13 and 15).

    Where the working fluid sits relative to the seawater
    -----------------------------------------------------
    A mixture boils and condenses over a temperature range. The plant
    sizes the evaporator and the condenser along the temperature profiles
    of both streams (:mod:`otex.plant.heat_exchangers`): the working fluid
    may follow the seawater in counter-flow, and the pinch point is where
    the two profiles come closest, not necessarily at an end.
    :meth:`glide_design` finds the highest separator temperature and the
    lowest condenser-outlet temperature that keep both pinches.

    ``T_evap`` in this class is the separator temperature (state 5, the
    hottest point of the loop) and ``T_cond`` the condenser outlet
    (state 2, the coldest). The split ratio is a design choice: with a
    separator temperature it fixes the evaporator pressure, the pressure
    at which that fraction of the solution is vapour. The condenser holds
    the bubble pressure of the solution at ``T_cond``.

    Properties come from :class:`otex.core.mixtures.AmmoniaWaterMixture`.
    """

    # Keys of the inputs dict, set by the subclasses.
    _SPLIT_KEY = None
    _SPLIT_DEFAULT = None
    _APPROACH_KEY = None

    def __init__(self, label, ammonia_concentration):
        from .mixtures import AmmoniaWaterMixture

        if not 0.0 < ammonia_concentration < 1.0:
            raise ValueError(
                f"ammonia_concentration must lie strictly between 0 and 1, got "
                f"{ammonia_concentration}."
            )
        mixture_fluid = AmmoniaWaterMixture()
        super().__init__(f'{label} (NH3 {ammonia_concentration:.0%})', mixture_fluid)
        self.x_basic = float(ammonia_concentration)  # basic solution, mass fraction
        self.mixture = mixture_fluid
        self._tables = {}

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def split_ratio(self, inputs):
        """Design mass fraction of the basic solution that leaves the separator as vapour."""
        f = float(inputs.get(self._SPLIT_KEY, self._SPLIT_DEFAULT))
        if not 0.0 < f < 1.0:
            raise ValueError(
                f"inputs['{self._SPLIT_KEY}'] must lie strictly between 0 and 1, got {f}."
            )
        return f

    def _parameters(self, inputs):
        """Everything besides temperatures and pressures the states depend on."""
        approach = float(inputs.get(self._APPROACH_KEY, 5.0))
        if approach < 0.0:
            raise ValueError(f"inputs['{self._APPROACH_KEY}'] must not be negative, got {approach}.")
        return {
            # The composition is read here, not in the solver: ``x_basic``
            # may change on an existing cycle object, and the state tables
            # are kept per set of parameters.
            'x_basic': self.x_basic,
            'split': self.split_ratio(inputs),
            'eff_turb': float(inputs.get('eff_isen_turb', 0.82)),
            'eff_pump': float(inputs.get('eff_isen_pump', 0.80)),
            'approach': approach,
        }

    def state_table(self, inputs):
        """The :class:`_StateTable` of this cycle for the parameters in ``inputs``."""
        parameters = self._parameters(inputs)
        key = tuple(sorted(parameters.items()))
        table = self._tables.get(key)
        if table is None:
            if len(self._tables) >= 64:
                self._tables.clear()
            table = self._tables[key] = _StateTable(
                lambda *columns: self._solve(*columns, parameters))
        return table

    # ------------------------------------------------------------------
    # States
    # ------------------------------------------------------------------

    def calculate_cycle_states(self, T_evap, T_cond, p_evap, p_cond, inputs):
        """States of the loop.

        ``T_evap`` is the separator temperature and ``T_cond`` the
        condenser outlet [°C]; ``p_evap`` and ``p_cond`` the two pressures
        [bar]. Give either the separator temperature or the evaporator
        pressure (NaN for the other), and either the condenser-outlet
        temperature or the condenser pressure; with both, the split ratio
        follows from the separator state and the condenser outlet may be
        sub-cooled. A combination that cannot run returns NaN: no vapour
        or no liquid in the separator, a condenser outlet that is not
        liquid, no pressure drop across the turbine.
        """
        table = self.state_table(inputs)
        rows = table.rows(T_evap, T_cond, p_evap, p_cond)
        states = table.take(rows)
        if np.ndim(rows) == 0:
            states = {key: (_to_scalar(value) if np.ndim(value) == 0 else value)
                      for key, value in states.items()}
        states['x_basic'] = self.x_basic
        return states

    def design_pressures(self, T_evap, T_cond, inputs):
        """Evaporator and condenser pressures [bar] for a separator and a condenser-outlet temperature."""
        states = self.calculate_cycle_states(T_evap, T_cond, np.nan, np.nan, inputs)
        return states['p_evap'], states['p_cond']

    def _solve(self, T_evap, T_cond, p_evap, p_cond, parameters):
        mix, z = self.mixture, parameters['x_basic']
        f = parameters['split']
        T_evap, T_cond, p_evap, p_cond = (np.array(a, dtype=float)
                                          for a in (T_evap, T_cond, p_evap, p_cond))

        with np.errstate(all='ignore'):
            # Separator (5): the split ratio gives the pressure for a
            # temperature, or the temperature for a pressure.
            derive = np.isnan(p_evap) & np.isfinite(T_evap)
            if np.any(derive):
                p_evap[derive] = mix.flash_pressure(T_evap[derive], z, f)
            derive = np.isnan(T_evap) & np.isfinite(p_evap)
            if np.any(derive):
                T_evap[derive] = mix.flash_temperature(p_evap[derive], z, f)
            V, x_lean, y = (np.asarray(v, dtype=float) for v in mix.flash(T_evap, p_evap, z))
            h_6 = mix.enthalpy_vapor(T_evap, p_evap, y)
            s_6 = mix.entropy_vapor(T_evap, p_evap, y)
            h_7 = mix.enthalpy_liquid(T_evap, p_evap, x_lean)
            s_7 = mix.entropy_liquid(T_evap, p_evap, x_lean)
            h_5 = V * h_6 + (1.0 - V) * h_7

            low = self._low_pressure_side(T_evap, T_cond, p_evap, p_cond, V, y, h_6, s_6,
                                          parameters)
            T_cond, p_cond, w_c, omega = low['T_2'], low['p_cond'], low['w_cond'], low['omega']

            # Regenerator: the lean liquid cools to ``approach`` above the
            # solution that enters the cold side (3), which takes up its heat.
            T_8 = np.minimum(low['T_3'] + parameters['approach'], T_evap)
            h_8 = mix.enthalpy_liquid(T_8, p_evap, x_lean)
            s_8 = mix.entropy_liquid(T_8, p_evap, x_lean)
            h_4 = low['h_3'] + (1.0 - V) * (h_7 - h_8)

            # Absorber: the throttled lean liquid (9) takes up the turbine
            # exhaust (10) adiabatically; the condenser takes the heat out.
            h_9 = h_8
            h_1 = ((V - omega) * low['h_10'] + (1.0 - V) * h_9) / (1.0 - omega)

            q_evap = h_5 - h_4                      # per kg of basic solution
            q_cond = (1.0 - omega) * (low['h_2'] - h_1)

            evap_q, evap_T, T_4, T_bubble = self._evaporator_profile(
                T_evap, p_evap, z, h_4, h_5)
            cond_q, cond_T, T_1, T_dew_side = self._condenser_profile(
                T_cond, p_cond, w_c, low['h_2'], h_1)

            runs = ((V > 0.0) & (V < 1.0) & (p_evap > p_cond) & low['runs']
                    & (q_evap > 0.0) & (q_cond < 0.0) & (T_1 > T_cond)
                    & np.isfinite(low['w_turbine']) & np.all(np.isfinite(evap_T), axis=-1)
                    & np.all(np.isfinite(cond_T), axis=-1))
        nan = np.where(runs, 0.0, np.nan)

        states = {
            'T_evap': T_evap, 'T_cond': T_cond, 'p_evap': p_evap, 'p_cond': p_cond,
            'split_ratio': V, 'x_lean': x_lean, 'y_rich': y, 'x_cond': w_c,
            'extraction_ratio': omega,
            'h_1': h_1, 'T_1': T_1,
            'h_4': h_4, 'T_4': T_4, 'T_bubble_evap': T_bubble,
            'h_5': h_5, 'h_6': h_6, 's_6': s_6, 'h_7': h_7, 's_7': s_7,
            'h_8': h_8, 's_8': s_8, 'T_8': T_8, 'h_9': h_9,
            'w_turbine': low['w_turbine'], 'w_pump': low['w_pump'],
            'q_evap': q_evap, 'q_cond': q_cond,
        }
        for key, value in low.items():
            if key.startswith(('h_', 's_', 'T_', 'p_')) and key not in states:
                states[key] = value
        states = {key: np.asarray(value, dtype=float) + nan for key, value in states.items()}
        nan_rows = nan[:, None] if np.ndim(nan) else nan
        states.update(evap_q=evap_q + nan_rows, evap_T=evap_T + nan_rows,
                      cond_q=cond_q + nan_rows, cond_T=cond_T + nan_rows)
        return states

    def _low_pressure_side(self, T_evap, T_cond, p_evap, p_cond, V, y, h_6, s_6, parameters):
        """Turbine, condenser outlet and pump(s); see the subclasses."""
        raise NotImplementedError

    def _condenser_outlet(self, T_cond, p_cond, w_c):
        """Condenser outlet temperature and pressure: the bubble point when one is not given."""
        mix = self.mixture
        T_cond = np.where(np.isnan(T_cond), mix.saturation_temperature(p_cond, w_c), T_cond)
        p_cond = np.where(np.isnan(p_cond), mix.saturation_pressure(T_cond, w_c), p_cond)
        return T_cond, p_cond

    def _liquid_temperature(self, h, T_near, p, x):
        """Temperature [°C] of a liquid of enthalpy ``h``, starting from ``T_near``.

        Chord steps with the heat capacity at ``T_near``, to 1e-9 K. The
        single step this used to take missed by 0.01 K from 6 K away (the
        feed-heater outlet of the Uehara cycle, the evaporator inlet), and
        which way the saturated feed heater went depended on round-off.
        """
        mix = self.mixture
        cp = mix.enthalpy_liquid(T_near + 0.5, p, x) - mix.enthalpy_liquid(T_near - 0.5, p, x)
        T = T_near + (h - mix.enthalpy_liquid(T_near, p, x)) / cp
        for _ in range(20):
            step = (h - mix.enthalpy_liquid(T, p, x)) / cp
            T = T + step
            if not np.any(np.abs(step) > 1e-9):
                break
        return T

    def _pump(self, h_in, T_in, p_in, p_out, x, eff_pump):
        """Enthalpy and temperature after pumping a liquid from ``p_in`` to ``p_out``."""
        rho = self.mixture.density_liquid(T_in, p_in, x)
        h_out = h_in + (p_out - p_in) * 100.0 / (rho * eff_pump)
        return h_out, self._liquid_temperature(h_out, T_in, p_out, x)

    def _expand(self, p_out, y, h_in, s_in, T_in, eff_turb):
        """Enthalpy of the rich vapour after a turbine stage down to ``p_out``."""
        ideal = self.mixture.state_at_entropy(p_out, y, s_in, T_max=T_in)
        return h_in - eff_turb * (h_in - ideal['h'])

    def _evaporator_profile(self, T_evap, p_evap, z, h_in, h_out):
        """Working-fluid temperature against the fraction of the evaporator duty.

        The solution enters as a liquid (or already boiling, if the
        regenerator takes it past the bubble point) and leaves at the
        separator. Returns fractions and temperatures with
        ``_PROFILE_POINTS + 1`` points, the inlet temperature and the
        bubble temperature.
        """
        mix = self.mixture
        T_bubble = mix.saturation_temperature(p_evap, z)
        h_bubble = mix.enthalpy_liquid(T_bubble, p_evap, z)
        steps = np.linspace(0.0, 1.0, _PROFILE_POINTS)
        T_boil = T_bubble[:, None] + (T_evap - T_bubble)[:, None] * steps
        h_boil = mix._total_properties(T_boil, p_evap[:, None], z)[0]
        h_boil[:, 0], h_boil[:, -1] = h_bubble, h_out

        # A liquid inlet heats along a straight line to the bubble point.
        T_liquid = self._liquid_temperature(h_in, T_bubble, p_evap, z)
        T_in = np.where(h_in <= h_bubble, T_liquid, _interp_rows(h_in, h_boil, T_boil))
        above = h_boil > h_in[:, None]
        h = np.concatenate([h_in[:, None], np.where(above, h_boil, h_in[:, None])], axis=1)
        T = np.concatenate([T_in[:, None], np.where(above, T_boil, T_in[:, None])], axis=1)
        q = (h - h_in[:, None]) / (h_out - h_in)[:, None]
        return q, T, T_in, T_bubble

    def _condenser_profile(self, T_out, p_cond, w_c, h_out, h_in):
        """Working-fluid temperature against the fraction of the condenser duty.

        From the condenser outlet (``q = 0``: liquid at ``T_out``, the
        bubble point or below it) to the absorber outlet (``q = 1``:
        the mixture of turbine exhaust and lean liquid, at equilibrium).
        Returns fractions and temperatures with ``_PROFILE_POINTS + 1``
        points, the inlet temperature and the bubble temperature.
        """
        mix = self.mixture
        T_bubble = mix.saturation_temperature(p_cond, w_c)
        T_in = mix.state_at_enthalpy(p_cond, w_c, h_in)['T']
        steps = np.linspace(0.0, 1.0, _PROFILE_POINTS)
        T_cool = T_bubble[:, None] + (T_in - T_bubble)[:, None] * steps
        h_cool = mix._total_properties(T_cool, p_cond[:, None], w_c[:, None])[0]
        h_cool[:, -1] = h_in
        h = np.concatenate([h_out[:, None], np.maximum(h_cool, h_out[:, None])], axis=1)
        T = np.concatenate([T_out[:, None], T_cool], axis=1)
        q = (h - h_out[:, None]) / (h_in - h_out)[:, None]
        return q, T, T_in, T_bubble

    # ------------------------------------------------------------------
    # Design
    # ------------------------------------------------------------------

    def glide_design(self, T_WW_in, T_CW_in, del_T_WW, del_T_CW, pinch_WW, pinch_CW, inputs,
                     p_evap=None, p_cond=None):
        """Design point that keeps the pinch along both heat exchangers.

        The warm seawater enters at ``T_WW_in`` and leaves ``del_T_WW``
        colder; the cold seawater enters at ``T_CW_in`` and leaves
        ``del_T_CW`` warmer [°C or K]. The design takes the highest
        separator temperature at which the working fluid stays at least
        ``pinch_WW`` below the warm seawater everywhere in the evaporator,
        and the lowest condenser-outlet temperature at which it stays at
        least ``pinch_CW`` above the cold seawater everywhere in the
        condenser. The two depend on each other (through the regenerator
        and the turbine exhaust); they are found in turn until neither
        changes, on a grid of 0.1 K, always on the side that keeps the
        pinch.

        ``p_evap`` / ``p_cond`` [bar] fix a pressure instead. The
        separator temperature then follows from the split ratio, the
        condenser outlet is the bubble point, and a pinch below the target
        raises ``ValueError``.

        Returns the states of :meth:`calculate_cycle_states` with the shape
        of the broadcast inputs, plus ``pinch_evap`` and ``pinch_cond``, the
        smallest temperature differences [K] in each exchanger. NaN where
        no design runs.
        """
        table = self.state_table(inputs)
        arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in
                                       (T_WW_in, T_CW_in, del_T_WW, del_T_CW, pinch_WW, pinch_CW)))
        shape = arrays[0].shape
        T_WW, T_CW, dT_WW, dT_CW, pin_WW, pin_CW = (a.ravel() for a in arrays)
        n = T_WW.size

        def given(pressure):
            if pressure is None:
                return np.full(n, np.nan)
            return np.broadcast_to(np.asarray(pressure, dtype=float), shape).ravel().copy()

        P_evap, P_cond = given(p_evap), given(p_cond)
        free_evap, free_cond = p_evap is None, p_cond is None

        def states_at(idx, k, j, names):
            T_e = _node_temperature(k) if free_evap else np.nan
            T_c = _node_temperature(j) if free_cond else np.nan
            rows = table.rows(T_e, T_c, P_evap[idx], P_cond[idx])
            return table.take(rows, names)

        def evap_pinch(idx, k, j):
            s = states_at(idx, k, j, ('evap_q', 'evap_T'))
            T_sw = T_WW[idx, None] - dT_WW[idx, None] * (1.0 - s['evap_q'])
            return np.min(T_sw - s['evap_T'], axis=-1)

        def cond_pinch(idx, k, j):
            s = states_at(idx, k, j, ('cond_q', 'cond_T'))
            T_sw = T_CW[idx, None] + dT_CW[idx, None] * s['cond_q']
            return np.min(s['cond_T'] - T_sw, axis=-1)

        tol = 1e-9
        # The separator is at least as warm as an isothermal evaporator
        # allows and colder than the seawater inlet minus the pinch; the
        # condenser outlet is at most as warm as an isothermal condenser
        # and warmer than the seawater inlet plus the pinch.
        k_lo = _nearest_node(T_WW - dT_WW - pin_WW)
        k_hi = np.maximum(np.floor((T_WW - pin_WW) * _NODES_PER_K + tol), k_lo)
        j_hi = _nearest_node(T_CW + dT_CW + pin_CW)
        j_lo = np.minimum(np.ceil((T_CW + pin_CW) * _NODES_PER_K - tol), j_hi)

        k = k_lo.copy()
        j = j_hi.copy()
        everyone = np.arange(n)
        for _ in range(12):
            k_new, j_new = k, j
            if free_evap:
                k_new = _scan(lambda idx, kk: evap_pinch(idx, kk, j[idx]) >= pin_WW[idx] - tol,
                              k_lo, k_hi, upward=True)
            if free_cond:
                j_new = _scan(lambda idx, jj: cond_pinch(idx, k_new[idx], jj) >= pin_CW[idx] - tol,
                              j_hi, j_lo, upward=False)
            settled = np.array_equal(k_new, k, equal_nan=True) and np.array_equal(j_new, j, equal_nan=True)
            k, j = k_new, j_new
            if settled:
                break

        names = None
        result = states_at(everyone, k, j, names)
        result['pinch_evap'] = evap_pinch(everyone, k, j)
        result['pinch_cond'] = cond_pinch(everyone, k, j)

        for fixed, name, target, label, key in (
                (not free_evap, 'pinch_evap', pin_WW, 'p_evap_design', 'p_evap'),
                (not free_cond, 'pinch_cond', pin_CW, 'p_cond_design', 'p_cond')):
            if not fixed:
                continue
            short = np.where(np.isfinite(result[name]), target - result[name], np.nan)
            if np.any(short > 1e-6) or np.all(np.isnan(result[name])):
                worst = int(np.nanargmax(short)) if np.any(np.isfinite(short)) else 0
                raise ValueError(
                    "inputs['{}'] = {:.4g} bar leaves a pinch of {:.3g} K in the {} "
                    "(target {:.3g} K): the working fluid comes too close to the seawater, "
                    "or the cycle does not run at that pressure.".format(
                        label, float(np.ravel(result[key])[worst]),
                        float(result[name][worst]),
                        'evaporator' if key == 'p_evap' else 'condenser', float(target[worst])))

        out = {}
        for key, value in result.items():
            value = np.asarray(value)
            out[key] = value.reshape(shape + value.shape[1:])
        out['x_basic'] = self.x_basic
        return out

    # ------------------------------------------------------------------
    # Flows and duties of a plant of given gross power
    # ------------------------------------------------------------------

    def calculate_mass_flow(self, p_gross, states):
        """Mass flows [kg/s] for a gross turbine power ``p_gross`` [kW, negative].

        ``m_basic`` through the evaporator, ``m_rich`` into the turbine,
        ``m_lean`` back from the separator, ``m_cond`` through the
        condenser (less than ``m_basic`` by the extraction of the Uehara
        cycle).
        """
        m_basic = -p_gross / states['w_turbine']
        V = states['split_ratio']
        omega = states['extraction_ratio']
        return {
            'm_basic': m_basic,
            'm_rich': V * m_basic,
            'm_lean': (1.0 - V) * m_basic,
            'm_extraction': omega * m_basic,
            'm_cond': (1.0 - omega) * m_basic,
        }

    def calculate_heat_transfer(self, m_flows, states):
        """Evaporator duty, condenser duty (heat rejected, positive) and regenerator duty [kW]."""
        m_basic = m_flows['m_basic']
        Q_evap = m_basic * states['q_evap']
        Q_cond = -m_basic * states['q_cond']
        Q_regen = m_flows['m_lean'] * (states['h_7'] - states['h_8'])
        return Q_evap, Q_cond, Q_regen

    def calculate_pump_power(self, m_flows, states, inputs):
        """Power of the working-fluid pump(s) [kW]."""
        return m_flows['m_basic'] * states['w_pump'] / inputs.get('eff_pump_NH3_mech', 0.95)


def _scan(test, start, stop, upward):
    """Last node from ``start`` towards ``stop`` before ``test`` first fails, element by element.

    ``test(idx, nodes)`` checks the elements ``idx``; it is taken to hold at
    ``start``. All the candidate nodes are checked in one call: the cycle
    states behind them are solved together, which costs far less than one
    node at a time.
    """
    start = np.asarray(start, dtype=float)
    stop = np.asarray(stop, dtype=float)
    result = start.copy()
    ok = np.isfinite(start) & np.isfinite(stop)
    span = np.where(ok, np.abs(stop - start), 0.0)
    width = int(np.max(span, initial=0.0)) + 1
    if width == 1:
        return result
    step = 1.0 if upward else -1.0
    nodes = start[:, None] + step * np.arange(width)[None, :]
    # Column 0 is ``start``; the extra last column always fails, so every
    # element has a first failure.
    holds = np.zeros((start.size, width + 1), dtype=bool)
    holds[:, 0] = True
    rows, columns = np.nonzero(ok[:, None] & (np.arange(width)[None, :] >= 1)
                               & (np.arange(width)[None, :] <= span[:, None]))
    if rows.size:
        holds[rows, columns] = test(rows, nodes[rows, columns])
    first_failure = np.argmax(~holds, axis=1)
    return np.where(ok, start + step * (first_failure - 1), start)


class KalinaCycle(_AbsorptionCycle):
    """
    Kalina cycle for OTEC (KCS-11 type, as in Uehara et al. 1998, Table 2).

    The loop of :class:`_AbsorptionCycle` with one turbine stage and one
    pump. States (Uehara et al. 1998 numbering):

       1  absorber outlet = condenser inlet (two-phase, p_cond)
       2  condenser outlet, liquid at the bubble point (T_cond, p_cond)
       3  pump outlet (p_evap)
       4  regenerator outlet = evaporator inlet
       5  evaporator outlet = separator inlet (T_evap, p_evap)
       6  rich vapour from the separator
       7  lean liquid from the separator
       8  lean liquid after the regenerator
       9  lean liquid after the throttle (h_9 = h_8)
      10  turbine outlet (p_cond)

    Tunable parameters (inputs dict):
        - 'kalina_split_ratio' (default ``_SPLIT_DEFAULT``): mass fraction of
          the basic solution that leaves the separator as vapour.
        - 'kalina_regen_approach_K' (default 5.0): temperature difference at
          the cold end of the regenerator.

    References:
        Kalina, A. I. (1984). Combined-Cycle System with Novel Bottoming
            Cycle. ASME J. Eng. Gas Turbines Power 106(4), 737-742.
        Uehara, H., Ikegami, Y., Nishida, T. (1998). Performance analysis
            of OTEC system using a cycle with absorption and extraction
            processes. Trans. JSME B 64(624), 2750-2755.
    """

    _SPLIT_KEY = 'kalina_split_ratio'
    # Boiling 70 % of the default 95 % solution spreads the glide over
    # about 4 K, close to what the seawater gives up. Over warm water at
    # 22-30 degC and cold water at 4.5-6.5 degC (seawater drops chosen for
    # the lowest LCOE, 1 K pinches, default costs) this pair comes within
    # 1.5 % of the lowest LCOE over composition and split ratio at every
    # site. Pairs with more glide (94 % and 0.70, 95 % and 0.75) do 0.5-0.9 %
    # better on average at 26-29 degC but 11-26 % worse at 22 degC warm and
    # 6.5 degC cold water, where the glide outgrows the seawater. At 0.30
    # the glide is under 1 K and the plant costs 4.5 % more than the
    # ammonia Rankine plant.
    _SPLIT_DEFAULT = 0.70
    _APPROACH_KEY = 'kalina_regen_approach_K'

    def __init__(self, ammonia_concentration=0.95):
        super().__init__('Kalina', ammonia_concentration)

    def _low_pressure_side(self, T_evap, T_cond, p_evap, p_cond, V, y, h_6, s_6, parameters):
        mix, z = self.mixture, parameters['x_basic']
        T_2, p_cond = self._condenser_outlet(T_cond, p_cond, z)
        h_2 = mix.enthalpy_liquid(T_2, p_cond, z)
        liquid = p_cond >= mix.saturation_pressure(T_2, z) * (1 - 1e-9)
        h_3, T_3 = self._pump(h_2, T_2, p_cond, p_evap, z, parameters['eff_pump'])
        h_10 = self._expand(p_cond, y, h_6, s_6, T_evap, parameters['eff_turb'])
        zero = 0.0 * V
        return {
            'T_2': T_2, 'p_cond': p_cond, 'w_cond': z + zero, 'omega': zero,
            'h_2': h_2, 's_2': mix.entropy_liquid(T_2, p_cond, z),
            'h_3': h_3, 'T_3': T_3, 'h_10': h_10,
            'w_turbine': V * (h_6 - h_10), 'w_pump': h_3 - h_2,
            'runs': liquid,
        }


class UeharaCycle(_AbsorptionCycle):
    """
    Uehara cycle (Uehara, Ikegami & Nishida 1998).

    The Kalina loop of :class:`_AbsorptionCycle` with two turbine stages
    and regenerative feed heating:

       6 -> 11   high-pressure turbine, to the extraction pressure p_ext
      11 -> 10   low-pressure turbine, to p_cond, with the vapour that is
                 not extracted
       2 -> 13   pump 1, condenser outlet to p_ext
      13 + 11 -> 15  feed heater: the extracted vapour (``extraction_ratio``
                 of the basic-solution flow) heats the condensate and joins
                 it, restoring the basic composition; a closed heater whose
                 drain is pumped forward has the same balance
      15 -> 3    pump 2, to p_evap

    The condenser carries the basic solution less the extracted vapour, so
    its composition ``x_cond`` is slightly leaner than ``x_basic``. By
    default the heater delivers saturated liquid to pump 2, the most
    extraction pump 2 accepts (Noda & Ikegami 2003); a given
    ``uehara_extraction_ratio`` sets it instead.

    Other states as in :class:`KalinaCycle` (Uehara et al. 1998, Fig. 1
    numbering).

    Tunable parameters (inputs dict):
        - 'uehara_split_ratio' (default ``_SPLIT_DEFAULT``)
        - 'uehara_regen_approach_K' (default 5.0)
        - 'uehara_extraction_pressure_fraction' (default
          ``_EXTRACTION_DEFAULT``): p_ext = p_cond + fraction (p_evap - p_cond)
        - 'uehara_extraction_ratio' (default None: saturated heater outlet)

    References:
        Uehara, H., Ikegami, Y., Nishida, T. (1998). Performance analysis
            of OTEC system using a cycle with absorption and extraction
            processes. Trans. JSME B 64(624), 2750-2755.
        Noda, T., Ikegami, Y. (2003). Trans. JSME B 69(680), 901-907.
        Ikegami, Y., Yasunaga, T., Harada, T. (2006). Bull. Soc. Sea Water
            Sci. Jpn. 60(1), 39-46.
    """

    _SPLIT_KEY = 'uehara_split_ratio'
    # The split ratio of KalinaCycle, which comes within 1.5 % of the
    # lowest LCOE at the same conditions, and an extraction a quarter of
    # the way up from the condenser pressure (between 0.15 and 0.4 the
    # LCOE changes by less than 0.1 %).
    _SPLIT_DEFAULT = 0.70
    _APPROACH_KEY = 'uehara_regen_approach_K'
    _EXTRACTION_KEY = 'uehara_extraction_pressure_fraction'
    _EXTRACTION_DEFAULT = 0.25
    _RATIO_KEY = 'uehara_extraction_ratio'

    def __init__(self, ammonia_concentration=0.95):
        super().__init__('Uehara', ammonia_concentration)

    def _parameters(self, inputs):
        parameters = super()._parameters(inputs)
        fraction = float(inputs.get(self._EXTRACTION_KEY, self._EXTRACTION_DEFAULT))
        if not 0.0 < fraction < 1.0:
            raise ValueError(
                f"inputs['{self._EXTRACTION_KEY}'] must lie strictly between 0 and 1, got {fraction}."
            )
        ratio = inputs.get(self._RATIO_KEY)
        if ratio is not None:
            ratio = float(ratio)
            if not 0.0 <= ratio < 1.0:
                raise ValueError(f"inputs['{self._RATIO_KEY}'] must lie in [0, 1), got {ratio}.")
        parameters.update(extraction=fraction, omega=-1.0 if ratio is None else ratio)
        return parameters

    def _low_pressure_side(self, T_evap, T_cond, p_evap, p_cond, V, y, h_6, s_6, parameters):
        mix, z = self.mixture, parameters['x_basic']
        eff_turb, eff_pump = parameters['eff_turb'], parameters['eff_pump']
        fraction, omega_given = parameters['extraction'], parameters['omega']
        T_given, p_given = T_cond, p_cond

        w_c = z + 0.0 * V
        omega = 0.0 * V
        # The extraction makes the condensate leaner, which lowers the
        # condenser pressure and moves the extraction pressure: iterate.
        # 1e-6 in composition changes the efficiency by < 1e-6 points.
        # The second stage does not enter the extraction; it is expanded
        # once, after the loop.
        for _ in range(12):
            T_2, p_c = self._condenser_outlet(T_given, p_given, w_c)
            p_ext = p_c + fraction * (p_evap - p_c)
            h_11 = self._expand(p_ext, y, h_6, s_6, T_evap, eff_turb)
            h_2 = mix.enthalpy_liquid(T_2, p_c, w_c)
            h_13, T_13 = self._pump(h_2, T_2, p_c, p_ext, w_c, eff_pump)
            T_sat = mix.saturation_temperature(p_ext, z)
            h_sat = mix.enthalpy_liquid(T_sat, p_ext, z)
            if omega_given < 0:
                omega_new = (h_sat - h_13) / (h_11 - h_13)
            else:
                omega_new = omega_given + 0.0 * V
            w_new = (z - omega_new * y) / (1.0 - omega_new)
            change = np.nanmax(np.abs(w_new - w_c), initial=0.0)
            w_c, omega = w_new, omega_new
            if change < 1e-6:
                break

        # The second stage ends at the condenser pressure of the last pass,
        # the one h_2, h_13 and p_ext belong to.
        p_last = p_c
        T_2, p_c = self._condenser_outlet(T_given, p_given, w_c)
        hp_exit = mix.state_at_enthalpy(p_ext, y, h_11, T_max=T_evap)
        h_10 = self._expand(p_last, y, h_11, hp_exit['s'], hp_exit['T'], eff_turb)
        h_15 = (1.0 - omega) * h_13 + omega * h_11
        T_15 = np.where(h_15 >= h_sat, T_sat, self._liquid_temperature(h_15, T_13, p_ext, z))
        h_3, T_3 = self._pump(h_15, T_15, p_ext, p_evap, z, eff_pump)
        liquid = ((p_c >= mix.saturation_pressure(T_2, w_c) * (1 - 1e-9))
                  & (h_15 <= h_sat + 1e-6) & (omega >= 0.0) & (omega < V)
                  & (p_ext > p_c) & (p_ext < p_evap))
        return {
            'T_2': T_2, 'p_cond': p_c, 'w_cond': w_c, 'omega': omega,
            'h_2': h_2, 's_2': mix.entropy_liquid(T_2, p_c, w_c),
            'h_3': h_3, 'T_3': T_3,
            'h_10': h_10, 'h_11': h_11, 's_11': hp_exit['s'], 'T_11': hp_exit['T'],
            'h_13': h_13, 'T_13': T_13, 'h_15': h_15, 'T_15': T_15, 'p_ext': p_ext,
            'w_turbine': V * (h_6 - h_11) + (V - omega) * (h_11 - h_10),
            'w_pump': (1.0 - omega) * (h_13 - h_2) + (h_3 - h_15),
            'runs': liquid,
        }


class RankineHybridCycle(ThermodynamicCycle):
    """
    Hybrid Rankine Cycle (Open-Closed Combined)
    Combines closed Rankine cycle with open flash cycle for maximum power generation

    Configuration:
    1. Primary closed cycle (NH3) - main power generation
    2. Secondary open cycle (flash steam) - extracts additional power from residual heat

    Flow sequence:
    - Warm seawater first heats NH3 in closed cycle evaporator
    - Partially cooled warm water then flashes in vacuum chamber
    - Flash steam expands through secondary turbine
    - Both cycles share cold seawater for condensation

    Advantages:
    - 8-15% higher power output compared to closed cycle alone
    - Better utilization of available thermal energy
    - Modest increase in complexity
    - Proven concept for OTEC applications

    States:
    Closed cycle: 1-4 (same as RankineClosedCycle)
    Open cycle: 5-8 (flash and steam expansion)
    """

    def __init__(self, working_fluid):
        super().__init__('Rankine Hybrid (Open-Closed)', working_fluid)

    def calculate_cycle_states(self, T_evap, T_cond, p_evap, p_cond, inputs):
        """
        Calculate hybrid cycle states

        Closed cycle (primary):
        1: Condenser outlet (saturated liquid NH3)
        2: Pump outlet (compressed liquid NH3)
        3: Evaporator outlet (saturated vapor NH3)
        4: Turbine outlet (two-phase NH3)

        Open cycle (secondary):
        5: Warm seawater after closed evaporator (liquid)
        6: Flash chamber (two-phase water)
        7: Flash steam to turbine (saturated vapor)
        8: Flash turbine outlet (two-phase water)

        Returns:
            states: Dictionary with all thermodynamic states
        """

        eff_isen_turb = inputs['eff_isen_turb']
        eff_isen_pump = inputs['eff_isen_pump']

        # === CLOSED CYCLE (NH3) - Primary power generation ===

        # Use scalar density value
        if 'rho_NH3' in inputs:
            rho_fluid = inputs['rho_NH3']
        else:
            p_cond_scalar = np.mean(p_cond) if isinstance(p_cond, np.ndarray) else p_cond
            rho_fluid = self.fluid.density_liquid(p=p_cond_scalar)

        # State 1: Condenser outlet (saturated liquid at p_cond)
        h_1 = self.fluid.enthalpy_liquid(p=p_cond)
        s_1 = self.fluid.entropy_liquid(p=p_cond)

        # State 2: Pump outlet (compressed liquid at p_evap)
        h_2 = 1/rho_fluid * (p_evap - p_cond) * 100000/1000 / eff_isen_pump + h_1
        s_2 = s_1

        # State 3: Evaporator outlet (saturated vapor at p_evap)
        h_3 = self.fluid.enthalpy_vapor(p=p_evap)
        s_3 = self.fluid.entropy_vapor(p=p_evap)

        # State 4: Turbine outlet (two-phase at p_cond)
        h_4_liq = self.fluid.enthalpy_liquid(p=p_cond)
        h_4_vap = self.fluid.enthalpy_vapor(p=p_cond)
        s_4_liq = self.fluid.entropy_liquid(p=p_cond)
        s_4_vap = self.fluid.entropy_vapor(p=p_cond)

        x_4_isen = self.fluid.quality_from_entropy(s_3, s_4_liq, s_4_vap)
        h_4_isen = self.fluid.enthalpy_two_phase(h_4_liq, h_4_vap, x_4_isen)

        h_4 = (h_4_isen - h_3) * eff_isen_turb + h_3
        x_4 = self.fluid.quality_from_enthalpy(h_4, h_4_liq, h_4_vap)
        s_4 = self.fluid.entropy_two_phase(s_4_liq, s_4_vap, x_4)

        # === OPEN CYCLE (Flash Steam) - Secondary power generation ===

        # Warm-seawater outlet from the closed-cycle evaporator. At the
        # cold end of the HX the WW exit approaches the NH3 saturation
        # temperature with the pinch ΔT, so:
        #     T_ww_post_evap = T_evap + pinch_WW
        # The previous formula `T_evap - dT_evap` placed the WW colder
        # than the NH3 boiling point and violated the heat-flow direction
        # in the closed evaporator.
        T_pinch_WW = inputs.get('T_pinch_WW', 1.0)
        T_ww_post_evap = T_evap + T_pinch_WW

        # Flash chamber temperature: a few K below the WW exit so a small
        # fraction of the residual sensible heat can flash to steam at
        # sub-atmospheric pressure.
        dT_flash = inputs.get('dT_flash', 2.0)
        T_flash = T_ww_post_evap - dT_flash

        # Simplified water properties for flash cycle
        cp_water = 4.18  # kJ/kg·K

        # State 5: Warm seawater after closed evaporator (liquid)
        h_5 = cp_water * T_ww_post_evap
        s_5 = cp_water * np.log((T_ww_post_evap + 273.15) / 273.15)

        # State 6: Flash chamber (isenthalpic flash)
        h_6 = h_5  # Isenthalpic flash process

        # Latent heat at flash temperature
        h_fg_flash = 2500 - 2.4 * T_flash  # Approximate kJ/kg
        h_f_flash = cp_water * T_flash
        h_g_flash = h_f_flash + h_fg_flash

        # Flash quality (fraction of vapor produced)
        quality_flash = np.where(h_fg_flash > 0, (h_6 - h_f_flash) / h_fg_flash, 0)
        quality_flash = np.clip(quality_flash, 0, 0.02)  # Typically 0.5-2% for hybrid OTEC

        s_6 = s_5

        # State 7: Saturated vapor to flash turbine
        h_7 = h_g_flash
        s_7 = cp_water * np.log((T_flash + 273.15) / 273.15) + h_fg_flash / (T_flash + 273.15)

        # State 8: Flash turbine outlet (expansion to condenser pressure)
        # Condenser properties
        h_f_cond = cp_water * T_cond
        h_fg_cond = 2500 - 2.4 * T_cond
        h_g_cond = h_f_cond + h_fg_cond

        s_f_cond = cp_water * np.log((T_cond + 273.15) / 273.15)
        s_fg_cond = h_fg_cond / (T_cond + 273.15)
        s_g_cond = s_f_cond + s_fg_cond

        # Isentropic expansion quality
        x_8_isen = np.where(s_fg_cond > 0,
                            np.clip((s_7 - s_f_cond) / s_fg_cond, 0, 1),
                            0)
        h_8_isen = h_f_cond + x_8_isen * h_fg_cond

        # Actual state with turbine efficiency
        # Use same turbine efficiency as closed cycle
        h_8 = (h_8_isen - h_7) * eff_isen_turb + h_7

        x_8 = np.where(h_fg_cond > 0, (h_8 - h_f_cond) / h_fg_cond, 0)
        x_8 = np.clip(x_8, 0, 1)
        s_8 = s_f_cond + x_8 * s_fg_cond

        states = {
            # Closed cycle states
            'h_1': h_1,
            's_1': s_1,
            'h_2': h_2,
            's_2': s_2,
            'h_3': h_3,
            's_3': s_3,
            'h_4': h_4,
            's_4': s_4,
            'x_4': x_4,
            'h_4_isen': h_4_isen,
            'x_4_isen': x_4_isen,

            # Open cycle states
            'h_5': h_5,
            's_5': s_5,
            'h_6': h_6,
            's_6': s_6,
            'h_7': h_7,
            's_7': s_7,
            'h_8': h_8,
            's_8': s_8,
            'x_8': x_8,
            'h_8_isen': h_8_isen,
            'x_8_isen': x_8_isen,

            # Flash parameters
            'quality_flash': quality_flash,
            'T_flash': T_flash,
            'T_ww_post_evap': T_ww_post_evap,
        }

        return states

    def calculate_mass_flow(self, p_gross, states):
        """
        Calculate mass flows for both cycles

        Total gross power is split between:
        - Closed cycle turbine (primary, ~85-90%)
        - Flash turbine (secondary, ~10-15%)

        Args:
            p_gross: Total target gross power output [kW] (negative value)
            states: Dictionary with thermodynamic states

        Returns:
            Dictionary with mass flows:
            - m_NH3: NH3 mass flow in closed cycle [kg/s]
            - m_steam: Steam mass flow in flash turbine [kg/s]
            - m_seawater: Total warm seawater flow [kg/s]
        """

        # Power split: optimize based on available enthalpy drops
        # Typical: 85-90% from closed cycle, 10-15% from flash
        power_split_closed = 0.88  # 88% from closed cycle

        # Closed cycle mass flow
        W_closed = states['h_4'] - states['h_3']  # Negative (power out)
        m_NH3 = (p_gross * power_split_closed) / W_closed

        # Flash cycle mass flow
        W_flash = states['h_8'] - states['h_7']  # Negative (power out)
        m_steam = (p_gross * (1 - power_split_closed)) / W_flash

        # Total warm seawater flow
        # Steam is fraction of total seawater (quality_flash)
        quality_flash = states['quality_flash']
        if np.any(quality_flash > 0):
            m_seawater = m_steam / quality_flash
        else:
            m_seawater = m_steam * 100  # Assume 1% if not calculated

        return {
            'm_NH3': m_NH3,
            'm_steam': m_steam,
            'm_seawater': m_seawater,
            'power_split_closed': power_split_closed,
        }

    def calculate_pump_power(self, m_flows, states, inputs):
        """
        Cycle-internal parasitic pump power for the hybrid cycle.

        By codebase convention, cycle-level methods return only the
        working-fluid (NH3) pump plus any cycle-specific auxiliary loads
        (here: the flash-chamber vacuum pump). Warm- and cold-seawater
        pumping is computed separately by plant/sizing.py from the pipe
        friction analysis, so adding it here would double-count.
        """
        eff_mech = inputs['eff_pump_NH3_mech']
        m_NH3 = m_flows['m_NH3']

        # 1. Closed-cycle NH3 pump
        p_pump_NH3 = m_NH3 * (states['h_2'] - states['h_1']) / eff_mech

        # 2. Vacuum pump for non-condensable gas removal in the flash chamber
        power_split_closed = m_flows.get('power_split_closed', 0.88)
        p_gross = inputs.get('p_gross', -100000)
        p_flash_turbine = abs(p_gross) * (1 - power_split_closed)
        p_vacuum = p_flash_turbine * inputs.get('vacuum_pump_factor', 0.025)

        return p_pump_NH3 + p_vacuum

    def calculate_heat_transfer(self, m_flows, states):
        """
        Calculate heat transfer in evaporators and condensers

        Args:
            m_flows: Dictionary with mass flows
            states: Dictionary with thermodynamic states

        Returns:
            Q_evap_closed: Closed cycle evaporator heat transfer [kW]
            Q_evap_flash: Flash evaporator (warm water cooling) [kW]
            Q_cond_total: Total condenser heat transfer [kW]
        """

        m_NH3 = m_flows['m_NH3']
        m_steam = m_flows['m_steam']
        m_seawater = m_flows['m_seawater']

        # Closed cycle evaporator
        Q_evap_closed = m_NH3 * (states['h_3'] - states['h_2'])

        # Flash cycle heat (from warm water latent heat of vaporization)
        # The steam produced takes energy from the warm water
        # Q = m_steam * h_fg (latent heat)
        cp_water = 4.18  # kJ/kg-K
        T_flash = states.get('T_flash', 18.0)
        T_flash_val = T_flash[0] if hasattr(T_flash, '__getitem__') else T_flash
        h_fg_flash = 2500 - 2.4 * T_flash_val  # Approximate latent heat
        Q_evap_flash = m_steam * h_fg_flash

        # Total condenser load (both cycles)
        Q_cond_NH3 = m_NH3 * (states['h_1'] - states['h_4'])

        # Flash steam condensation
        # Steam condenses from state 8 to saturated liquid
        # The heat released is approximately the enthalpy difference
        # Since state 8 is already two-phase, we calculate the heat to condense it to liquid
        Q_cond_steam = m_steam * states['h_8']  # Heat released when condensing

        Q_cond_total = Q_cond_NH3 + Q_cond_steam

        return Q_evap_closed, Q_evap_flash, Q_cond_total


def get_thermodynamic_cycle(cycle_type='rankine_closed', working_fluid=None, **kwargs):
    """
    Factory function to get a thermodynamic cycle instance

    Args:
        cycle_type: Type of cycle ('rankine_closed', 'rankine_open', 'rankine_hybrid', 'kalina', 'uehara')
        working_fluid: WorkingFluid instance (required for closed cycles)
        **kwargs: Additional cycle-specific parameters

    Returns:
        ThermodynamicCycle instance
    """

    cycle_type = cycle_type.lower()

    if cycle_type == 'rankine_closed':
        if working_fluid is None:
            raise ValueError("Rankine closed cycle requires a working fluid")
        return RankineClosedCycle(working_fluid)

    elif cycle_type == 'rankine_open':
        return RankineOpenCycle()

    elif cycle_type == 'rankine_hybrid':
        if working_fluid is None:
            raise ValueError("Rankine hybrid cycle requires a working fluid")
        return RankineHybridCycle(working_fluid)

    elif cycle_type == 'kalina':
        # Kalina cycle creates its own NH3-H2O mixture
        concentration = kwargs.get('ammonia_concentration', 0.95)
        return KalinaCycle(concentration)

    elif cycle_type == 'uehara':
        # Uehara cycle creates its own NH3-H2O mixture (like Kalina)
        concentration = kwargs.get('ammonia_concentration', 0.95)
        return UeharaCycle(concentration)

    else:
        raise ValueError(f"Unknown cycle type: {cycle_type}")


if __name__ == "__main__":
    # Test the thermodynamic cycles module
    from working_fluids import get_working_fluid

    print("Testing Thermodynamic Cycles Module\n")
    print("="*60)

    # Get ammonia working fluid
    nh3 = get_working_fluid('ammonia', use_coolprop=True)

    # Create Rankine closed cycle
    cycle = RankineClosedCycle(nh3)

    # Test conditions (similar to original OTEX)
    T_WW_in = 26.0  # °C
    T_CW_in = 5.0   # °C
    T_evap = 23.0   # °C (T_WW - dT_WW - T_pinch)
    T_cond = 8.0    # °C (T_CW + dT_CW + T_pinch)

    p_evap = nh3.saturation_pressure(T_evap)
    p_cond = nh3.saturation_pressure(T_cond)

    print(f"\nTest Conditions:")
    print(f"Evaporator: T = {T_evap}°C, P = {p_evap[0]:.3f} bar")
    print(f"Condenser:  T = {T_cond}°C, P = {p_cond[0]:.3f} bar")

    # Mock inputs similar to original code
    inputs = {
        'eff_isen_turb': 0.82,
        'eff_isen_pump': 0.80,
        'eff_pump_NH3_mech': 0.95,
        'rho_NH3': 625,
    }

    # Calculate cycle states
    states = cycle.calculate_cycle_states(T_evap, T_cond, p_evap, p_cond, inputs)

    print(f"\nCycle States:")
    print(f"State 1 (Condenser out): h = {states['h_1'][0]:.2f} kJ/kg, s = {states['s_1'][0]:.4f} kJ/kgK")
    print(f"State 2 (Pump out):      h = {states['h_2'][0]:.2f} kJ/kg, s = {states['s_2'][0]:.4f} kJ/kgK")
    print(f"State 3 (Evaporator out): h = {states['h_3'][0]:.2f} kJ/kg, s = {states['s_3'][0]:.4f} kJ/kgK")
    print(f"State 4 (Turbine out):    h = {states['h_4'][0]:.2f} kJ/kg, s = {states['s_4'][0]:.4f} kJ/kgK")
    print(f"Vapor quality at turbine exit: x = {states['x_4'][0]:.4f}")

    # Calculate mass flow for 100 MW gross
    p_gross = -100000  # kW
    m_fluid = cycle.calculate_mass_flow(p_gross, states)
    print(f"\nMass Flow Rate:")
    print(f"m = {m_fluid[0]:.2f} kg/s for {-p_gross/1000} MW gross power")

    # Calculate pump power
    p_pump = cycle.calculate_pump_power(m_fluid, states, inputs)
    print(f"\nPump Power:")
    print(f"P_pump = {p_pump[0]:.2f} kW")

    # Calculate heat transfer
    Q_evap, Q_cond = cycle.calculate_heat_transfer(m_fluid, states)
    print(f"\nHeat Transfer:")
    print(f"Q_evap = {Q_evap[0]:.2f} kW")
    print(f"Q_cond = {Q_cond[0]:.2f} kW")

    # Calculate efficiency
    W_net = p_gross + p_pump  # Both negative
    eff_thermal = -W_net / Q_evap
    print(f"\nCycle Efficiency:")
    print(f"Thermal efficiency = {eff_thermal[0]*100:.2f}%")

    print("\n" + "="*60)
    print("Testing complete!")
    print("\nNote: Kalina and Uehara cycles require additional implementation.")
    print("They are provided as templates for future development.")
