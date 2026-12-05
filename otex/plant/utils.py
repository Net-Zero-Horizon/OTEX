# -*- coding: utf-8 -*-
"""
Saturation properties, cycle enthalpies and the duties and powers that
follow from them, for every working fluid and cycle.

@author: OTEX Development Team
"""

import numpy as np

from ..core.fluids import water_saturation_pressure, water_saturation_temperature
from ..core.cycles import RankineHybridCycle, RankineOpenCycle

# Cycles that circulate an NH3-H2O solution. Only part of it (the separator
# split ratio) reaches the turbine; the rest returns to the absorber as lean
# liquid through the recuperator.
MIXTURE_CYCLES = ('kalina', 'uehara')

def _mixture_cycle(inputs):
    """The thermodynamic cycle of ``inputs`` if it is a mixture cycle, else None."""
    cycle = inputs.get('thermodynamic_cycle')
    if cycle is not None and hasattr(cycle, 'mixture') and hasattr(cycle, 'x_basic'):
        return cycle
    return None

def _open_cycle(inputs):
    """True if ``inputs`` describes the open (flash-steam) cycle."""
    return isinstance(inputs.get('thermodynamic_cycle'), RankineOpenCycle)

def pure_fluid_saturation_pressure(T,inputs):
    """Saturation pressure [bar] at ``T`` [°C] of the working fluid of a pure-fluid cycle:
    that of ``inputs`` (ammonia, R134a, propane ...), or pure water for the open cycle.
    """
    if _open_cycle(inputs):
        return water_saturation_pressure(T)
    return inputs['working_fluid'].saturation_pressure(T)

def working_fluid_pump_flow(m_NH3,enthalpies):
    """Mass flow through the working-fluid pump for a turbine flow ``m_NH3``.

    A mixture cycle pumps the whole basic solution, of which only the
    separator split ratio ``f`` reaches the turbine as vapour, so the pump
    moves ``m_NH3 / f``. Every other cycle pumps what it expands.
    """
    if enthalpies.get('cycle_type') in MIXTURE_CYCLES:
        return m_NH3 / enthalpies['split_ratio']
    return m_NH3

def working_fluid_pump_power(m_NH3,enthalpies):
    """Power [kW] the working-fluid pump(s) take in for a turbine flow ``m_NH3``.

    Before the mechanical efficiency. The Uehara cycle has two pumps with
    different flows; the mixture cycles carry the work per kg of basic
    solution (``w_pump_basic``).
    """
    if enthalpies.get('cycle_type') in MIXTURE_CYCLES:
        return working_fluid_pump_flow(m_NH3,enthalpies)*enthalpies['w_pump_basic']
    return working_fluid_pump_flow(m_NH3,enthalpies)*(enthalpies['h_2']-enthalpies['h_1'])

def evaporator_heat(m_NH3,enthalpies):
    """Heat [kW] taken from the warm seawater for a turbine flow ``m_NH3`` [kg/s].

    In a mixture cycle the evaporator heats the whole basic solution from
    the regenerator exit to the separator (``q_evap_basic`` per kg); the
    regenerator preheat is not seawater heat.
    """
    if enthalpies.get('cycle_type') in MIXTURE_CYCLES:
        return working_fluid_pump_flow(m_NH3,enthalpies)*enthalpies['q_evap_basic']
    return m_NH3*(enthalpies['h_3']-enthalpies['h_2'])

def condenser_heat(m_NH3,enthalpies):
    """Heat [kW, negative] given to the cold seawater for a turbine flow ``m_NH3`` [kg/s].

    In a mixture cycle the condenser cools the absorber outlet, turbine
    exhaust and lean liquid together (``q_cond_basic`` per kg of basic
    solution). In the open cycle the steam leaves as fresh water at the
    condensing temperature (``h_cond_out``), not as the warm liquid it
    flashed from.
    """
    if enthalpies.get('cycle_type') == 'rankine_open':
        return m_NH3*(enthalpies['h_cond_out']-enthalpies['h_4'])
    if enthalpies.get('cycle_type') in MIXTURE_CYCLES:
        return working_fluid_pump_flow(m_NH3,enthalpies)*enthalpies['q_cond_basic']
    return m_NH3*(enthalpies['h_1']-enthalpies['h_4'])

def mixture_enthalpies(states,cycle_type):
    """The enthalpies dict of the plant for the states of a mixture cycle.

    ``h_3`` is the turbine inlet and ``h_4`` the outlet of a single stage
    with the same work per kg of turbine flow, so ``m_NH3*(h_4-h_3)`` is
    the gross power as for a pure fluid (the Uehara cycle extracts part of
    the vapour between its stages). ``h_1`` and ``h_2`` are the condenser
    outlet and the evaporator-pressure pump outlet. Duties and pump work
    per kg of basic solution go with them, and the working-fluid
    temperature profiles along both heat exchangers when the states carry
    them.
    """
    split = states['split_ratio']
    enthalpies = {
        'h_1': states['h_2'],
        'h_2': states['h_3'],
        'h_3': states['h_6'],
        'h_4': states['h_6'] - states['w_turbine']/split,
        'split_ratio': split,
        'q_evap_basic': states['q_evap'],
        'q_cond_basic': states['q_cond'],
        'w_pump_basic': states['w_pump'],
        'cycle_type': cycle_type,
    }
    for key in ('evap_q','evap_T','cond_q','cond_T'):
        if key in states:
            enthalpies[key] = states[key]
    return enthalpies

def mixture_cycle_type(cycle):
    """'kalina' or 'uehara' for a mixture cycle object."""
    from ..core.cycles import UeharaCycle
    return 'uehara' if isinstance(cycle, UeharaCycle) else 'kalina'

# Power drawn by the vacuum system that removes the non-condensable gases the
# seawater releases when it flashes, as a fraction of the steam-turbine power.
_VACUUM_FACTOR = {'rankine_open': RankineOpenCycle.vacuum_pump_factor,
                  'rankine_hybrid': RankineHybridCycle.vacuum_pump_factor}

def secondary_power_factor(enthalpies,inputs):
    """Electric output of the whole plant over that of the main turbine.

    1 for every cycle but the hybrid, whose flash-steam turbine adds
    ``inputs['hybrid_secondary_boost']`` (0.10 by default) of the main
    turbine's power, at design and in operation.
    """
    if enthalpies.get('cycle_type') == 'rankine_hybrid':
        return 1.0 + inputs.get('hybrid_secondary_boost', RankineHybridCycle.secondary_boost)
    return 1.0

def vacuum_pump_power(p_gross,enthalpies,inputs):
    """Vacuum-system power [kW, positive] for a main-turbine output ``p_gross`` [kW, negative]."""
    cycle_type = enthalpies.get('cycle_type')
    if cycle_type not in _VACUUM_FACTOR:
        return 0.0*p_gross
    factor = inputs.get('vacuum_pump_factor', _VACUUM_FACTOR[cycle_type])
    steam_turbine = -p_gross*(secondary_power_factor(enthalpies,inputs)-1.0) if cycle_type == 'rankine_hybrid' else -p_gross
    return factor*steam_turbine

def mixture_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs):
    """Design states of the mixture cycle of ``inputs`` for these seawater conditions.

    The pinch analysis of
    :meth:`otex.core.cycles._AbsorptionCycle.glide_design` with the
    pinches of ``inputs`` and its design-pressure overrides.
    """
    cycle = _mixture_cycle(inputs)
    return cycle.glide_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,
                              inputs['T_pinch_WW'],inputs['T_pinch_CW'],inputs,
                              p_evap=inputs.get('p_evap_design'),
                              p_cond=inputs.get('p_cond_design'))

def saturation_pressures_and_temperatures(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs):
    """
    Evaporating and condensing temperatures [°C] and pressures [bar] at design.

    The temperatures sit one pinch below the warm-water outlet and above
    the cold-water outlet; where the evaporator would not be warmer than
    the condenser both are NaN. The pressures come from
    :func:`pure_fluid_saturation_pressure`. Mixture cycles take all four
    from the pinch analysis instead (:func:`mixture_design`).

    Args:
        T_WW_in: Warm water inlet temperature [°C]
        T_CW_in: Cold water inlet temperature [°C]
        del_T_WW: Warm water temperature drop [K]
        del_T_CW: Cold water temperature rise [K]

    Returns:
        T_evap, T_cond, p_evap, p_cond

    Raises:
        ValueError: an inlet temperature array is empty, or ``T_evap``
            and ``T_cond`` come out in different shapes.
    """

    T_WW_in_arr = np.atleast_1d(T_WW_in)
    T_CW_in_arr = np.atleast_1d(T_CW_in)
    del_T_WW_arr = np.atleast_1d(del_T_WW)
    del_T_CW_arr = np.atleast_1d(del_T_CW)

    if T_WW_in_arr.size == 0 or T_CW_in_arr.size == 0:
        raise ValueError(f"Empty temperature array detected: T_WW_in has {T_WW_in_arr.size} elements, "
                        f"T_CW_in has {T_CW_in_arr.size} elements. Cannot perform OTEC analysis with empty data.")

    # Not rounded: rounding to 0.1 K makes the LCOE a staircase in the drops.
    T_evap = T_WW_in - del_T_WW - inputs['T_pinch_WW']
    T_cond = T_CW_in + del_T_CW + inputs['T_pinch_CW']

    T_evap_arr = np.atleast_1d(T_evap)
    T_cond_arr = np.atleast_1d(T_cond)

    if T_evap_arr.shape != T_cond_arr.shape:
        raise ValueError(f"Shape mismatch after calculation: T_evap has shape {T_evap_arr.shape}, "
                        f"T_cond has shape {T_cond_arr.shape}. "
                        f"Input shapes: T_WW_in={T_WW_in_arr.shape}, T_CW_in={T_CW_in_arr.shape}, "
                        f"del_T_WW={del_T_WW_arr.shape}, del_T_CW={del_T_CW_arr.shape}")

    is_scalar = np.isscalar(T_evap) or (isinstance(T_evap, np.ndarray) and T_evap.ndim == 0)

    if is_scalar:
        if T_evap <= T_cond:
            T_cond = np.nan
            T_evap = np.nan
    else:
        if T_evap_arr.size == 0:
            pass  # empty, nothing to mark
        else:
            infeasible_T = np.where(T_evap <= T_cond,1,0)
            T_cond[infeasible_T==1] = np.nan
            T_evap[infeasible_T==1] = np.nan

    # Mixture cycles: pinch analysis along both heat exchangers, unless
    # inputs['p_evap_design'] / inputs['p_cond_design'] [bar] fix a pressure.
    cycle = _mixture_cycle(inputs)
    if cycle is not None:
        design = mixture_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs)
        return design['T_evap'],design['T_cond'],design['p_evap'],design['p_cond']
    p_evap = pure_fluid_saturation_pressure(T_evap,inputs)
    p_cond = pure_fluid_saturation_pressure(T_cond,inputs)

    return T_evap,T_cond,p_evap,p_cond

def enthalpies_entropies(p_evap,p_cond,inputs,T_evap=None,T_cond=None):
    """
    Enthalpies [kJ/kg] of the cycle states of ``inputs['thermodynamic_cycle']``.

    Args:
        p_evap: Evaporator pressure [bar]
        p_cond: Condenser pressure [bar]
        T_evap: Evaporator temperature [°C]. Mixture cycles (Kalina,
            Uehara) need it, as a pressure does not fix their temperature;
            without it the design rule of the cycle sets it. Pure-fluid
            cycles take the saturation temperature of ``p_evap``.
        T_cond: Condenser temperature [°C], as ``T_evap``.

    Returns:
        Dictionary with h_1, h_2, h_3, h_4. ``h_3`` and ``h_4`` are the
        turbine inlet and outlet. Mixture cycles add the split ratio, the
        duties and pump work per kg of basic solution and the temperature
        profiles (:func:`mixture_enthalpies`); use :func:`evaporator_heat`,
        :func:`condenser_heat` and :func:`working_fluid_pump_power` to turn
        the dictionary into duties and powers.

    Raises:
        ValueError: the cycle has no working fluid and is neither a mixture
            nor the open cycle, so temperatures cannot follow from pressures.
    """

    cycle = inputs['thermodynamic_cycle']
    cycle_name = cycle.name.lower() if hasattr(cycle, 'name') else ''

    # Missing temperatures: the saturation temperatures of the pressures.
    if 'working_fluid' in inputs and inputs['working_fluid'] is not None:
        working_fluid = inputs['working_fluid']
        if T_evap is None:
            T_evap = working_fluid.saturation_temperature(p_evap)
        if T_cond is None:
            T_cond = working_fluid.saturation_temperature(p_cond)
    elif _mixture_cycle(inputs) is not None:
        # Kalina/Uehara: without temperatures the split ratio and the
        # bubble point fix them.
        if T_evap is None:
            T_evap = np.nan
        if T_cond is None:
            T_cond = np.nan
    elif _open_cycle(inputs):
        # Open cycle: the seawater flashes and condenses as pure water.
        if T_evap is None:
            T_evap = water_saturation_temperature(p_evap)
        if T_cond is None:
            T_cond = water_saturation_temperature(p_cond)
    else:
        raise ValueError(
            f"Cannot derive temperatures from pressures for cycle {cycle_name!r}: "
            "pass T_evap and T_cond, or give the cycle a working fluid."
        )

    states = cycle.calculate_cycle_states(T_evap, T_cond, p_evap, p_cond, inputs)

    if _mixture_cycle(inputs) is not None:
        enthalpies = mixture_enthalpies(states, mixture_cycle_type(cycle))

    elif 'hybrid' in cycle_name:
        # Rankine hybrid: the primary loop states of a closed Rankine; the
        # tag lets secondary_power_factor add the flash-steam turbine.
        enthalpies = {
            'h_1': states['h_1'],
            'h_2': states['h_2'],
            'h_3': states['h_3'],
            'h_4': states['h_4'],
            'cycle_type': 'rankine_hybrid',
        }

    elif _open_cycle(inputs):
        # Open cycle: the steam forms from liquid at the flash
        # temperature (h_1 = h_2, no working-fluid pump) and leaves the
        # condenser as fresh water at T_cond (h_cond_out).
        enthalpies = {
            'h_1': states['h_1'],
            'h_2': states['h_2'],
            'h_3': states['h_3'],
            'h_4': states['h_4'],
            'h_cond_out': states['h_cond_out'],
            'cycle_type': 'rankine_open',
        }

    else:
        # Closed Rankine cycle
        enthalpies = {
            'h_1': states['h_1'],
            'h_2': states['h_2'],
            'h_3': states['h_3'],
            'h_4': states['h_4'],
        }

    return enthalpies
