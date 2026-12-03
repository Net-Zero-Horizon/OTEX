# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
"""
Created on Tue Apr 27 11:16:02 2021

@author: jkalanger
"""

import numpy as np
from .utils import (saturation_pressures_and_temperatures, enthalpies_entropies, pressure_drop,
                    working_fluid_pump_power, evaporator_heat, condenser_heat,
                    secondary_power_factor, vacuum_pump_power, _mixture_cycle,
                    mixture_design, mixture_enthalpies, mixture_cycle_type)
from .heat_exchangers import area
from ..config import parameters_and_constants


def ammonia_pump_sizing(p_evap,p_cond,enthalpies,inputs):
    m_NH3 = inputs['p_gross']/(enthalpies['h_4']-enthalpies['h_3']) # turbine mass flow
    # Electrical power, as in otec_operation: the mechanical efficiency
    # was applied only to the total, so the nominal pump power read 5 %
    # below the operating one at the same state.
    p_pump_NH3 = working_fluid_pump_power(m_NH3,enthalpies)/inputs['eff_pump_NH3_mech']
    
    return m_NH3,p_pump_NH3

def evaporator_sizing(T_WW_in,del_T_WW,T_evap,m_NH3,enthalpies,inputs):

    del_T_log_evap = ((T_WW_in-T_evap) - ((T_WW_in-del_T_WW)-T_evap))/np.log((T_WW_in-T_evap)/((T_WW_in-del_T_WW)-T_evap))

    Q_evap = evaporator_heat(m_NH3,enthalpies)

    m_WW = Q_evap/(inputs['cp_water']*del_T_WW)
    A_evap = Q_evap/(inputs['U_evap']*del_T_log_evap)

    evaporator = {
        'm_WW': m_WW,
        'A_evap': A_evap,
        'Q_evap': Q_evap
        }

    return evaporator

def condenser_sizing(T_CW_in,del_T_CW,T_cond,m_NH3,enthalpies,inputs):
  
    del_T_log_cond = ((T_cond-T_CW_in) - (T_cond-(T_CW_in+del_T_CW)))/np.log((T_cond-T_CW_in)/(T_cond-(T_CW_in+del_T_CW)))  
    
    Q_cond = condenser_heat(m_NH3,enthalpies)
    m_CW = -Q_cond/(inputs['cp_water']*del_T_CW)
    A_cond = -Q_cond/(inputs['U_cond']*del_T_log_cond)
    
    condenser = {
        'm_CW': m_CW,
        'A_cond': A_cond,
        'Q_cond': Q_cond
        }
    
    return condenser

def glide_evaporator_sizing(T_WW_in,del_T_WW,m_NH3,enthalpies,inputs):
    """Evaporator of a mixture cycle, sized along the temperature profiles of both streams."""
    Q_evap = evaporator_heat(m_NH3,enthalpies)
    m_WW = Q_evap/(inputs['cp_water']*del_T_WW)
    A_evap = area(enthalpies['evap_q'],enthalpies['evap_T'],Q_evap,T_WW_in,del_T_WW,
                  inputs['U_evap'],'evap')
    return {'m_WW': m_WW, 'A_evap': A_evap, 'Q_evap': Q_evap}

def glide_condenser_sizing(T_CW_in,del_T_CW,m_NH3,enthalpies,inputs):
    """Condenser (absorber outlet to bubble point) of a mixture cycle, sized along both profiles."""
    Q_cond = condenser_heat(m_NH3,enthalpies)
    m_CW = -Q_cond/(inputs['cp_water']*del_T_CW)
    A_cond = area(enthalpies['cond_q'],enthalpies['cond_T'],-Q_cond,T_CW_in,del_T_CW,
                  inputs['U_cond'],'cond')
    return {'m_CW': m_CW, 'A_cond': A_cond, 'Q_cond': Q_cond}

def seawater_pipe_sizing(T_in,m_water,rho,length,inputs):
    
    ## Load and unpack inputs to improve readibility of code below   
    
    rho_pipe,roughness_pipe = inputs['pipe_material']
    length_WW, \
    length_CW, \
    SDR_ratio, \
    K_L, \
    u_pipes, \
    u_HX, \
    pressure_drop_nom, \
    max_d, \
    max_p = inputs['pipe_properties']
    
    # Work arrays take the shape of the inputs. They used to be flat
    # (sized with np.size), which only matched 1-D inputs: 2-D temperatures
    # raised IndexError / broadcast errors as soon as a second pipe pair
    # was needed. Scalar inputs keep the (1,) work arrays np.size gave
    # them; a 0-d shape would turn these into immutable numpy scalars.
    shape = np.broadcast_shapes(np.shape(T_in), np.shape(m_water)) or (1,)

    u_pipes = np.ones(shape,dtype=np.float64)*u_pipes
    p_drop = np.ones(shape,dtype=np.float64)*pressure_drop_nom
    # Defined before the loop: a nominal velocity at or below min_velocity
    # + 0.1 m/s stops it in its first pass, which used to raise NameError.
    pipe_pairs = np.full(shape,np.nan)
    d_pipes = np.full(shape,np.nan)
    thickness = np.full(shape,np.nan)
    A_pipes = np.full(shape,np.nan)
    num_pipes = np.full(shape,np.nan)
    m_pipes = np.full(shape,np.nan)

    max_iterations_outer = 200  # Maximum iterations for pressure drop loop
    min_velocity = 0.1  # Minimum velocity in m/s to prevent infeasible designs
    max_pipe_pairs = 1000
    iteration_count_outer = 0

    # Every design whose pressure drop is too high runs 0.1 m/s slower and
    # is sized again, until none is. A design that needs more than
    # ``max_pipe_pairs`` pipe pairs, or a velocity at or below
    # ``min_velocity``, has no pipes (NaN) and drops out; the others go
    # on. Both cases used to stop the iteration for every design of the
    # call, leaving the rest with the pressure drop of the previous pass.
    while np.any(p_drop >= max_p) and iteration_count_outer < max_iterations_outer:
        iteration_count_outer += 1

        u_pipes[p_drop >= max_p] = u_pipes[p_drop >= max_p] - 0.1
        u_pipes[u_pipes <= min_velocity] = np.nan

        u_HX = u_pipes/2

        A_pipes = m_water/rho/u_pipes

        # To avoid making the same calculation twice for inlet and outlet pipe, we assume that they form one single pipe
        # with the same properties (diameter, thickness, etc.) and loading (water flow, pressure drop, etc.)
        # Therefore, we don't count the individual inlet and outlet pipes, but the pipe pairs. Once we have the required pairs,
        # we multiply the pairs with 2 to obtain the number of actual pipes needed.

        # The fewest pairs (at least one) whose diameter is at most max_d:
        # from just below the closed form, up by one while too wide.
        with np.errstate(invalid='ignore',over='ignore'):
            pipe_pairs = np.maximum(np.ceil(A_pipes*4/(np.pi*max_d**2)) - 1,1)
            pipe_pairs[~np.isfinite(pipe_pairs) | (pipe_pairs > max_pipe_pairs)] = np.nan
            d_pipes = np.sqrt(A_pipes*4/(np.pi*pipe_pairs))
            while np.any(d_pipes > max_d):
                pipe_pairs[d_pipes > max_d] = pipe_pairs[d_pipes > max_d] + 1
                d_pipes = np.sqrt(A_pipes*4/(np.pi*pipe_pairs))
            pipe_pairs[pipe_pairs > max_pipe_pairs] = np.nan
            d_pipes[np.isnan(pipe_pairs)] = np.nan
        thickness = d_pipes/SDR_ratio # adjust the thickness of the pipe based on its diameter

        m_pipes = np.pi/4*((d_pipes+2*thickness)**2-d_pipes**2)*length*rho_pipe*pipe_pairs

        num_pipes = pipe_pairs*2

        p_drop = pressure_drop(T_in,u_pipes,d_pipes,rho,roughness_pipe,length,K_L,u_HX)

    if iteration_count_outer >= max_iterations_outer:
        print(f"    WARNING: Outer loop max iterations reached. Setting infeasible designs to NaN.")
        p_drop[p_drop >= max_p] = np.nan
       
    # SW-pump efficiency comes as two aliases from
    # :class:`otex.config.OTEXConfig.to_dict`: the legacy terse form
    # (``eff_hyd``/``eff_el``) and the descriptive
    # (``eff_sw_pump_hyd``/``eff_sw_pump_el``). Both are read here to
    # honour whichever the caller overrode; if they diverge we assume the
    # descriptive form is the user's edit and issue a warning so silent
    # bugs (e.g. overriding only one alias in a benchmark script) surface.
    eff_hyd_legacy = inputs.get('eff_hyd')
    eff_el_legacy = inputs.get('eff_el')
    eff_hyd_desc = inputs.get('eff_sw_pump_hyd', eff_hyd_legacy)
    eff_el_desc = inputs.get('eff_sw_pump_el', eff_el_legacy)
    if (eff_hyd_legacy is not None and eff_hyd_desc != eff_hyd_legacy) or \
       (eff_el_legacy is not None and eff_el_desc != eff_el_legacy):
        import warnings
        warnings.warn(
            f"SW-pump efficiency aliases diverge: eff_hyd={eff_hyd_legacy}, "
            f"eff_sw_pump_hyd={eff_hyd_desc}; eff_el={eff_el_legacy}, "
            f"eff_sw_pump_el={eff_el_desc}. Using the descriptive form.",
            stacklevel=2,
        )
    eff_hyd_val = eff_hyd_desc if eff_hyd_desc is not None else eff_hyd_legacy
    eff_el_val = eff_el_desc if eff_el_desc is not None else eff_el_legacy
    p_pump = m_water/rho*p_drop/eff_hyd_val/eff_el_val
    
    pipes = {
        'd_pipes': d_pipes,
        'num_pipes': num_pipes,
        'm_pipes': m_pipes,
        'A_pipes': A_pipes,
        'p_pump': p_pump
        }
    
    return pipes


def _array_if_sequence(value):
    """Turn a list / tuple into a float array; leave arrays and scalars alone."""
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    return value


def otec_sizing(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs,cost_level):
        
    # inputs = parameters_and_constants(cost_level)

    # OTEX sign convention: power leaving the plant is negative. A positive
    # or zero p_gross used to run to completion with negative heat-exchanger
    # areas and flows and a NaN net power.
    if np.any(np.asarray(inputs['p_gross']) >= 0):
        raise ValueError(
            f"p_gross must be negative (power output is negative in OTEX), "
            f"e.g. p_gross=-50000 for a 50 MW plant; got {inputs['p_gross']}."
        )

    # Plain Python sequences used to fail on the first subtraction.
    T_WW_in = _array_if_sequence(T_WW_in)
    T_CW_in = _array_if_sequence(T_CW_in)
    del_T_WW = _array_if_sequence(del_T_WW)
    del_T_CW = _array_if_sequence(del_T_CW)
    
    # Mixture cycles (Kalina, Uehara) boil and condense over a temperature
    # range: the design comes from a pinch analysis along both heat
    # exchangers, which are then sized along the same profiles.
    cycle = _mixture_cycle(inputs)
    if cycle is not None:
        design = mixture_design(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs)
        T_evap,T_cond,p_evap,p_cond = design['T_evap'],design['T_cond'],design['p_evap'],design['p_cond']
        enthalpies = mixture_enthalpies(design,mixture_cycle_type(cycle))
    else:
        T_evap,T_cond,p_evap,p_cond = saturation_pressures_and_temperatures(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs)
        enthalpies = enthalpies_entropies(p_evap,p_cond,inputs,T_evap=T_evap,T_cond=T_cond)

    # Rankine Hybrid (Open-Closed): the sized primary equipment
    # (evaporator, condenser, pumps) is that of a closed Rankine at
    # ``p_gross``; the secondary flash-steam turbine adds
    # ``hybrid_secondary_boost`` of the primary output to the electric
    # output only, so CAPEX is unchanged. 1.0 for every other cycle.
    secondary = secondary_power_factor(enthalpies,inputs)

    m_NH3,p_pump_NH3 = ammonia_pump_sizing(p_evap,p_cond,enthalpies,inputs)
    
    if cycle is not None:
        evaporator = glide_evaporator_sizing(T_WW_in,del_T_WW,m_NH3,enthalpies,inputs)
        condenser = glide_condenser_sizing(T_CW_in,del_T_CW,m_NH3,enthalpies,inputs)
    else:
        evaporator = evaporator_sizing(T_WW_in,del_T_WW,T_evap,m_NH3,enthalpies,inputs)
        condenser = condenser_sizing(T_CW_in,del_T_CW,T_cond,m_NH3,enthalpies,inputs)
    
    pipes_WW = seawater_pipe_sizing(T_WW_in,
                                    evaporator['m_WW'],
                                    inputs['rho_WW'],
                                    inputs['length_WW'],
                                    inputs)
    pipes_CW = seawater_pipe_sizing(T_CW_in,
                                    condenser['m_CW'],
                                    inputs['rho_CW'],
                                    inputs['length_CW'],
                                    inputs)
    
    # Flash cycles (open, hybrid) also run a vacuum system for the gases the
    # seawater releases; zero for the others.
    p_vacuum = vacuum_pump_power(inputs['p_gross'],enthalpies,inputs)
    p_pump_total = p_pump_NH3 + pipes_WW['p_pump'] + pipes_CW['p_pump'] + p_vacuum

    p_net = (inputs['p_gross']*secondary*inputs['eff_turb_el']*inputs['eff_turb_mech'] + p_pump_total)*inputs['eff_trans']
    eff_net = -p_net/evaporator['Q_evap']
    
    if np.any(p_net > 0):
        # print('Infeasible systems detected and replaced by NaN')
        p_net = np.where(p_net > 0, np.nan, p_net)
   
    
    # Pack results
    
    otec_plant_nominal = {
                'm_NH3_nom': m_NH3,
                
                'del_T_WW' : del_T_WW,
                'T_evap_nom' : T_evap,
                'p_evap_nom' : p_evap,
                'm_WW_nom' : evaporator['m_WW'],
                'A_evap' : evaporator['A_evap'],
                'Q_evap_nom' : evaporator['Q_evap'],
                
                # p_gross_nom is the PRIMARY-cycle nameplate (drives all
                # downstream CAPEX). The hybrid boost is captured only in
                # p_net (electrical output including flash turbine), so
                # CAPEX stays comparable to a plain closed Rankine and
                # LCOE drops with the extra energy.
                'p_gross_nom': np.ones(np.shape(p_net),dtype=np.float64)*inputs['p_gross'],
                'p_net_nom': p_net,
                'p_pump_total_nom': p_pump_total,
                'p_pump_NH3_nom': p_pump_NH3,
                'p_pump_WW_nom' : pipes_WW['p_pump'],
                'p_pump_CW_nom' : pipes_CW['p_pump'],
                'eff_net_nom' : eff_net,
                
                'del_T_CW' : del_T_CW,
                'T_cond_nom' : T_cond,
                'p_cond_nom' : p_cond,
                'm_CW_nom' : condenser['m_CW'],
                'A_cond' : condenser['A_cond'],
                'Q_cond_nom' : condenser['Q_cond'],

                'd_pipes_WW': pipes_WW['d_pipes'],
                'num_pipes_WW': pipes_WW['num_pipes'],
                'm_pipes_WW': pipes_WW['m_pipes'],
                'A_pipes_WW': pipes_WW['A_pipes'],
                'd_pipes_CW': pipes_CW['d_pipes'],
                'num_pipes_CW': pipes_CW['num_pipes'],
                'm_pipes_CW': pipes_CW['m_pipes'],  
                'A_pipes_CW': pipes_CW['A_pipes'],
                
                'h_1_nom': enthalpies['h_1'],
                'h_2_nom': enthalpies['h_2'],
                'h_3_nom': enthalpies['h_3'],
                'h_4_nom': enthalpies['h_4'],

                # Seawater inlet temperatures of the design; off-design
                # operation of the mixture cycles moves its states from them.
                'T_WW_in_nom': np.broadcast_to(np.asarray(T_WW_in,dtype=np.float64),np.shape(p_net)).copy(),
                'T_CW_in_nom': np.broadcast_to(np.asarray(T_CW_in,dtype=np.float64),np.shape(p_net)).copy(),
                }
    if cycle is not None:
        # T_evap_nom / T_cond_nom are the separator and the condenser
        # outlet; the split ratio, the extraction (Uehara) and the pinch
        # reached in each exchanger complete the design.
        otec_plant_nominal['split_ratio_nom'] = design['split_ratio']
        otec_plant_nominal['extraction_ratio_nom'] = design['extraction_ratio']
        otec_plant_nominal['pinch_evap_nom'] = design['pinch_evap']
        otec_plant_nominal['pinch_cond_nom'] = design['pinch_cond']
     
    return otec_plant_nominal
