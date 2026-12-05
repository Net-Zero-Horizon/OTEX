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
# The hybrid's desalination stage has no turbine (otex.plant.flash).
_VACUUM_FACTOR = {'rankine_open': RankineOpenCycle.vacuum_pump_factor}

def vacuum_pump_power(p_steam,enthalpies,inputs):
    """Vacuum-system power [kW, positive] of the open cycle for a steam-turbine
    output ``p_steam`` [kW, negative]; zero for the other cycles."""
    cycle_type = enthalpies.get('cycle_type')
    if cycle_type not in _VACUUM_FACTOR:
        return 0.0*p_steam
    return inputs.get('vacuum_pump_factor', _VACUUM_FACTOR[cycle_type])*-p_steam

def pipe_inputs(inputs):
    """``inputs`` for the seawater pipes. In the hybrid each stream crosses two
    exchangers in series, the closed loop's and the flash stage's: twice ``K_L``."""
    if isinstance(inputs.get('thermodynamic_cycle'), RankineHybridCycle):
        return {**inputs,'K_L':2.0*inputs['K_L']}
    return inputs

def exchanger_inputs(inputs):
    """``inputs`` for the evaporator and condenser: the open cycle condenses
    steam, with ``U_steam_cond`` instead of the working-fluid ``U_cond``."""
    if _open_cycle(inputs):
        return {**inputs,'U_cond':inputs['U_steam_cond']}
    return inputs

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

    A pure fluid evaporates one pinch below the warm-water outlet and
    condenses one pinch above the cold-water outlet; both are NaN where the
    evaporator would not be warmer than the condenser. Mixture cycles take
    all four from the pinch analysis (:func:`mixture_design`).

    Args:
        T_WW_in: Warm water inlet temperature [°C]
        T_CW_in: Cold water inlet temperature [°C]
        del_T_WW: Warm water temperature drop [K]
        del_T_CW: Cold water temperature rise [K]

    Returns:
        T_evap, T_cond, p_evap, p_cond

    Raises:
        ValueError: an inlet temperature array is empty.
    """
    if np.size(T_WW_in) == 0 or np.size(T_CW_in) == 0:
        raise ValueError(f"Empty temperature array: T_WW_in has {np.size(T_WW_in)} elements, "
                         f"T_CW_in has {np.size(T_CW_in)}.")
    if _mixture_cycle(inputs) is not None:
        design = mixture_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs)
        return design['T_evap'],design['T_cond'],design['p_evap'],design['p_cond']

    # Not rounded: rounding to 0.1 K makes the LCOE a staircase in the drops.
    T_evap = np.asarray(T_WW_in - del_T_WW - inputs['T_pinch_WW'],dtype=float)
    T_cond = np.asarray(T_CW_in + del_T_CW + inputs['T_pinch_CW'],dtype=float)
    infeasible = T_evap <= T_cond
    T_evap = np.where(infeasible,np.nan,T_evap)[()]
    T_cond = np.where(infeasible,np.nan,T_cond)[()]
    return T_evap,T_cond,pure_fluid_saturation_pressure(T_evap,inputs),pure_fluid_saturation_pressure(T_cond,inputs)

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
        # Rankine hybrid: the closed-loop states; the tag adds the flash
        # stage of otex.plant.flash.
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
            'x_4': states['x_4'],
            'T_cond': np.asarray(T_cond,dtype=float),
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
