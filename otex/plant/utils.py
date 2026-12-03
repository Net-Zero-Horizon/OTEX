# -*- coding: utf-8 -*-
"""
OTEX Plant Utilities
Helper functions for pressure drop, saturation properties, and enthalpies.
Extended to support multiple working fluids and thermodynamic cycles.

@author: OTEX Development Team
"""

import numpy as np

from ..core.fluids import water_saturation_pressure, water_saturation_temperature

def seawater_pump_efficiency(inputs):
    """Hydraulic and electrical efficiency of the seawater pumps.

    :func:`otex.config.parameters_and_constants` gives each under two
    names: ``eff_hyd`` / ``eff_el`` and ``eff_sw_pump_hyd`` /
    ``eff_sw_pump_el``. Either name may be given alone; when both are
    given they must agree, as there is no telling which one the caller
    meant. Sizing and off-design operation both read the efficiencies
    here, so a plant pumps with the same efficiency at design and in
    operation.

    Raises:
        ValueError: both names of an efficiency are given, with different
            values.
        KeyError: an efficiency is given under neither name.
    """
    efficiencies = []
    for terse, descriptive in (('eff_hyd', 'eff_sw_pump_hyd'), ('eff_el', 'eff_sw_pump_el')):
        a, b = inputs.get(terse), inputs.get(descriptive)
        if a is None and b is None:
            raise KeyError(f"inputs need the seawater-pump efficiency '{descriptive}' (or '{terse}').")
        if a is not None and b is not None and np.any(np.asarray(a) != np.asarray(b)):
            raise ValueError(
                f"inputs['{terse}'] = {a} and inputs['{descriptive}'] = {b} are two names of "
                f"one seawater-pump efficiency and must agree: set both to the value you mean.")
        efficiencies.append(b if b is not None else a)
    return tuple(efficiencies)

def pressure_drop(T_water_ts,u_water_ts,d_pipes,rho_water,roughness_pipe,length,K_L,u_HX):
    
    dyn_visc = 0.000000344285714*T_water_ts**2-0.000047107142857*T_water_ts+0.001766642857143        
    Re = u_water_ts*rho_water*d_pipes/dyn_visc                     
    f = 0.25/(np.log10((roughness_pipe/d_pipes)/3.7+5.74/(Re**0.9))**2)        
   
    p_drop = ((f*rho_water*length/d_pipes*0.5*u_water_ts**2)+(K_L*rho_water*0.5*u_HX**2))/1000
    
    return p_drop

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
    from ..core.cycles import RankineOpenCycle
    return isinstance(inputs.get('thermodynamic_cycle'), RankineOpenCycle)

def _nh3_polynomial_pressure(T):
    """Saturation pressure [bar] of ammonia, the polynomial of the original pyOTEC."""
    return 0.00002196*T**3+0.00193103*T**2+0.1695763*T+4.25739601

def pure_fluid_saturation_pressure(T,inputs):
    """Saturation pressure [bar] at ``T`` [°C] of the working fluid of a pure-fluid cycle.

    The working fluid of ``inputs`` when there is one (ammonia, R134a,
    propane ...), pure water for the open cycle, and the ammonia
    polynomial of the original pyOTEC only for inputs that name no cycle.
    Off-design operation used the ammonia polynomial for every fluid, so a
    plant designed with R134a or with CoolProp ammonia ran at pressures that
    do not belong to its own design temperatures.
    """
    working_fluid = inputs.get('working_fluid')
    if working_fluid is not None:
        return working_fluid.saturation_pressure(T)
    if _open_cycle(inputs):
        return water_saturation_pressure(T)
    return _nh3_polynomial_pressure(T)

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
    """Heat taken from the warm seawater for a turbine flow ``m_NH3``.

    In a mixture cycle the evaporator heats the whole basic solution from
    the regenerator exit to the separator (``q_evap_basic`` per kg); the
    regenerator preheat is not seawater heat.
    """
    if enthalpies.get('cycle_type') in MIXTURE_CYCLES:
        return working_fluid_pump_flow(m_NH3,enthalpies)*enthalpies['q_evap_basic']
    return m_NH3*(enthalpies['h_3']-enthalpies['h_2'])

def condenser_heat(m_NH3,enthalpies):
    """Heat given to the cold seawater (negative) for a turbine flow ``m_NH3``.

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
# seawater releases when it flashes, as a fraction of the power of the steam
# turbine (the factors of RankineOpenCycle / RankineHybridCycle). Sizing and
# operation left it out although both cycle classes define it.
_VACUUM_FACTOR = {'rankine_open': 0.035, 'rankine_hybrid': 0.025}

def secondary_power_factor(enthalpies,inputs):
    """Electric output of the whole plant over that of the main turbine.

    1 for every cycle but the hybrid, whose flash-steam turbine adds
    ``inputs['hybrid_secondary_boost']`` (0.10 by default) of the main
    turbine's power. Sizing applied it and off-design operation did not, so
    a hybrid plant produced exactly what a closed plant does at every hour.
    """
    if enthalpies.get('cycle_type') == 'rankine_hybrid':
        return 1.0 + inputs.get('hybrid_secondary_boost', 0.10)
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
    Calculate evaporator and condenser temperatures and pressures

    This function can work with:
    1. Legacy mode: uses hardcoded NH3 correlations (original implementation)
    2. Modern mode: uses working_fluid object if provided in inputs

    Args:
        T_WW_in: Warm water inlet temperature [°C]
        T_CW_in: Cold water inlet temperature [°C]
        del_T_WW: Warm water temperature drop [°C]
        del_T_CW: Cold water temperature rise [°C]
        inputs: Dictionary with parameters (may include 'working_fluid')

    Returns:
        T_evap, T_cond, p_evap, p_cond
    """

    # Ensure inputs are arrays for broadcasting
    T_WW_in_arr = np.atleast_1d(T_WW_in)
    T_CW_in_arr = np.atleast_1d(T_CW_in)
    del_T_WW_arr = np.atleast_1d(del_T_WW)
    del_T_CW_arr = np.atleast_1d(del_T_CW)

    # Check if any input array is empty
    if T_WW_in_arr.size == 0 or T_CW_in_arr.size == 0:
        raise ValueError(f"Empty temperature array detected: T_WW_in has {T_WW_in_arr.size} elements, "
                        f"T_CW_in has {T_CW_in_arr.size} elements. Cannot perform OTEC analysis with empty data.")

    # Exactly the pinch below the warm-water outlet and above the
    # cold-water outlet. pyOTEC rounded both to 0.1 K, which left the
    # pinch up to 0.05 K short of its target and made the LCOE a
    # staircase in the temperature drops.
    T_evap = T_WW_in - del_T_WW - inputs['T_pinch_WW']
    T_cond = T_CW_in + del_T_CW + inputs['T_pinch_CW']

    # Convert to arrays for consistent handling
    T_evap_arr = np.atleast_1d(T_evap)
    T_cond_arr = np.atleast_1d(T_cond)

    # Check for shape mismatch after calculation
    if T_evap_arr.shape != T_cond_arr.shape:
        raise ValueError(f"Shape mismatch after calculation: T_evap has shape {T_evap_arr.shape}, "
                        f"T_cond has shape {T_cond_arr.shape}. "
                        f"Input shapes: T_WW_in={T_WW_in_arr.shape}, T_CW_in={T_CW_in_arr.shape}, "
                        f"del_T_WW={del_T_WW_arr.shape}, del_T_CW={del_T_CW_arr.shape}")

    # Handle both scalar and array inputs
    is_scalar = np.isscalar(T_evap) or (isinstance(T_evap, np.ndarray) and T_evap.ndim == 0)

    if is_scalar:
        # Scalar case
        if T_evap <= T_cond:
            T_cond = np.nan
            T_evap = np.nan
    else:
        # Array case - check for empty arrays
        if T_evap_arr.size == 0:
            # Return empty arrays with consistent shapes
            pass  # T_evap and T_cond are already empty and same shape
        else:
            infeasible_T = np.where(T_evap <= T_cond,1,0)
            T_cond[infeasible_T==1] = np.nan
            T_evap[infeasible_T==1] = np.nan

    # Mixture cycles (Kalina, Uehara): the separator and condenser-outlet
    # temperatures come from the pinch analysis along both heat exchangers
    # (the working fluid changes temperature as it boils and condenses),
    # and the pressures with them. inputs['p_evap_design'] and
    # inputs['p_cond_design'] [bar] fix a pressure instead; see
    # :meth:`otex.core.cycles._AbsorptionCycle.glide_design`.
    cycle = _mixture_cycle(inputs)
    if cycle is not None:
        design = mixture_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs)
        return design['T_evap'],design['T_cond'],design['p_evap'],design['p_cond']
    p_evap = pure_fluid_saturation_pressure(T_evap,inputs)
    p_cond = pure_fluid_saturation_pressure(T_cond,inputs)

    return T_evap,T_cond,p_evap,p_cond

def enthalpies_entropies(p_evap,p_cond,inputs,T_evap=None,T_cond=None):
    """
    Calculate cycle enthalpies and entropies

    This function can work with:
    1. Legacy mode: uses hardcoded NH3 correlations (original implementation)
    2. Modern mode: uses thermodynamic_cycle object if provided in inputs

    Args:
        p_evap: Evaporator pressure [bar]
        p_cond: Condenser pressure [bar]
        inputs: Dictionary with parameters (may include 'thermodynamic_cycle')
        T_evap: Evaporator temperature [°C]. Used by the mixture cycles
            (Kalina, Uehara), where a pressure does not fix the temperature:
            a sub-cooled absorber outlet or a chosen separator pressure
            belong to the same pressure as a different saturated state.
            Without it the temperature is taken from the design rule of the
            cycle. Pure-fluid cycles take the saturation temperature of
            ``p_evap`` when it is not given.
        T_cond: Condenser temperature [°C], as ``T_evap``.

    Returns:
        Dictionary with h_1, h_2, h_3, h_4. ``h_3`` and ``h_4`` are the
        turbine inlet and outlet. Mixture cycles add the split ratio, the
        duties and pump work per kg of basic solution and the temperature
        profiles (:func:`mixture_enthalpies`); use :func:`evaporator_heat`,
        :func:`condenser_heat` and :func:`working_fluid_pump_power` to turn
        the dictionary into duties and powers.
    """

    # Check if modern thermodynamic cycle object is available
    if 'thermodynamic_cycle' in inputs and inputs['thermodynamic_cycle'] is not None:
        cycle = inputs['thermodynamic_cycle']
        cycle_name = cycle.name.lower() if hasattr(cycle, 'name') else ''

        # Temperatures not given: the saturation temperatures of the
        # pressures. Sizing and operation give them, so the pressures need
        # not be inverted again.
        if 'working_fluid' in inputs and inputs['working_fluid'] is not None:
            working_fluid = inputs['working_fluid']
            if T_evap is None:
                T_evap = working_fluid.saturation_temperature(p_evap)
            if T_cond is None:
                T_cond = working_fluid.saturation_temperature(p_cond)
        elif _mixture_cycle(inputs) is not None:
            # Kalina/Uehara cycle: a pressure does not fix the temperature
            # (a sub-cooled condenser outlet, a separator at another split
            # ratio). Without temperatures the split ratio and the bubble
            # point fix them.
            if T_evap is None:
                T_evap = np.nan
            if T_cond is None:
                T_cond = np.nan
        elif _open_cycle(inputs):
            # Open cycle: the seawater flashes and condenses as pure water.
            # The temperatures used to come from a linear inversion of the
            # ammonia pressure polynomial applied to ammonia pressures, which
            # put a 24 degC flash chamber at 32.4 degC.
            if T_evap is None:
                T_evap = water_saturation_temperature(p_evap)
            if T_cond is None:
                T_cond = water_saturation_temperature(p_cond)
        else:
            raise ValueError(
                f"Cannot derive temperatures from pressures for cycle {cycle_name!r}: "
                "pass T_evap and T_cond, or give the cycle a working fluid."
            )

        # Calculate cycle states using modern approach
        states = cycle.calculate_cycle_states(T_evap, T_cond, p_evap, p_cond, inputs)

        # Map states based on cycle type (cycle_name already defined above)
        if _mixture_cycle(inputs) is not None:
            enthalpies = mixture_enthalpies(states, mixture_cycle_type(cycle))

        elif 'hybrid' in cycle_name:
            # Rankine Hybrid (Open-Closed): the primary loop states are
            # identical to the closed Rankine (h_1..h_4), but the class
            # additionally computes a secondary flash-steam cycle whose
            # power contribution is captured downstream by
            # ``plant.sizing.otec_sizing`` via the
            # ``hybrid_secondary_boost`` factor. Tag the enthalpies dict
            # with ``cycle_type='rankine_hybrid'`` so sizing can apply
            # the boost without inspecting the cycle object again.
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

    else:
        # Legacy NH3 polynomial correlation (original implementation)
        eff_isen_turb = inputs['eff_isen_turb']

        # Enthalpy and Entropy at Inlet (Evaporator Outlet, 100% Steam Quality, using approximation functions from Excel)
        h_3 = 28.276*np.log(p_evap)+1418.1
        s_3 = -0.352*np.log(p_evap)+6.1284

        # Enthalpy and Entropy at Outlet, using approximation functions from Excel

        s_4_liq = 0.3947*np.log(p_cond)+0.4644
        s_4_vap = -0.352*np.log(p_cond)+6.1284

        # Enthalpies of Liquid and Vapour Phase (Enthalpy at Liquid Phase equals Enthalpy and NH3 Pump Inlet)

        h_4_liq = -0.0235*p_cond**4+0.9083*p_cond**3-12.93*p_cond**2+97.316*p_cond-39.559
        h_4_vap = 28.276*np.log(p_cond)+1418.1

        x_4_isen = (s_3-s_4_liq)/(s_4_vap-s_4_liq)
        h_4_isen = h_4_vap*x_4_isen+h_4_liq*(1-x_4_isen)
        h_4 = (h_4_isen-h_3)*eff_isen_turb+h_3

        x_4 = (h_4-h_4_liq)/(h_4_vap-h_4_liq)
        s_4 = s_4_vap*x_4+s_4_liq*(1-x_4)

        h_1 = h_4_liq # inlet enthalpy
        h_2 = 1/inputs['rho_NH3']*(p_evap-p_cond)*100000/1000/inputs['eff_isen_pump']+h_1 # outlet enthalpy

        enthalpies = {
            'h_1': h_1,
            'h_2': h_2,
            'h_3': h_3,
            'h_4': h_4,
            }

        return enthalpies