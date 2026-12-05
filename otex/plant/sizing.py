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
from .utils import (saturation_pressures_and_temperatures, enthalpies_entropies,
                    working_fluid_pump_power, evaporator_heat, condenser_heat,
                    secondary_power_factor, vacuum_pump_power, _mixture_cycle,
                    mixture_design, mixture_enthalpies, mixture_cycle_type)
from .heat_exchangers import area
from .pipes import density_head, pipe_lengths, seawater_pipe_sizing
from ..economics.costs import capex_opex_lcoe


def ammonia_pump_sizing(p_evap,p_cond,enthalpies,inputs):
    m_NH3 = inputs['p_gross']/(enthalpies['h_4']-enthalpies['h_3']) # turbine mass flow
    # Including the mechanical efficiency, as in otec_operation.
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

def _array_if_sequence(value):
    """Turn a list / tuple into a float array; leave arrays and scalars alone."""
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    return value


def otec_sizing(T_WW_in,T_CW_in,del_T_WW,del_T_CW,inputs,cost_level):
    """Design of OTEC plants of gross power ``inputs['p_gross']`` [kW, negative].

    ``T_WW_in`` and ``T_CW_in`` [°C] are the seawater inlet temperatures and
    ``del_T_WW`` / ``del_T_CW`` [K] their drops through the heat exchangers.
    The seawater pipes run at the velocities of lowest LCOE at
    ``cost_level`` (:func:`otex.plant.pipes.seawater_pipe_sizing`); without
    ``inputs['dist_shore']`` that choice leaves out the export cable.
    """
    # OTEX sign convention: power leaving the plant is negative.
    if np.any(np.asarray(inputs['p_gross']) >= 0):
        raise ValueError(
            f"p_gross must be negative (power output is negative in OTEX), "
            f"e.g. p_gross=-50000 for a 50 MW plant; got {inputs['p_gross']}."
        )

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

    # Rankine hybrid: the equipment is that of a closed Rankine at p_gross;
    # the flash-steam turbine adds to the electric output only (1.0 otherwise).
    secondary = secondary_power_factor(enthalpies,inputs)

    m_NH3,p_pump_NH3 = ammonia_pump_sizing(p_evap,p_cond,enthalpies,inputs)
    
    if cycle is not None:
        evaporator = glide_evaporator_sizing(T_WW_in,del_T_WW,m_NH3,enthalpies,inputs)
        condenser = glide_condenser_sizing(T_CW_in,del_T_CW,m_NH3,enthalpies,inputs)
    else:
        evaporator = evaporator_sizing(T_WW_in,del_T_WW,T_evap,m_NH3,enthalpies,inputs)
        condenser = condenser_sizing(T_CW_in,del_T_CW,T_cond,m_NH3,enthalpies,inputs)
    
    # Flash cycles (open, hybrid) also run a vacuum system for the gases the
    # seawater releases; zero for the others.
    p_vacuum = vacuum_pump_power(inputs['p_gross'],enthalpies,inputs)
    p_gross_el = inputs['p_gross']*secondary*inputs['eff_turb_el']*inputs['eff_turb_mech']

    def net_power(pipes_WW,pipes_CW):
        p_pump_total = p_pump_NH3 + pipes_WW['p_pump'] + pipes_CW['p_pump'] + p_vacuum
        return p_pump_total,(p_gross_el + p_pump_total)*inputs['eff_trans']

    cost_inputs = inputs if 'dist_shore' in inputs else {**inputs,'dist_shore':np.zeros(1),'capex_cable_factor':0.0}

    def lcoe(pipes_WW,pipes_CW):
        p_pump_total,p_net = net_power(pipes_WW,pipes_CW)
        plant = {'p_gross_nom':inputs['p_gross'],'p_pump_total_nom':p_pump_total,
                 'p_net_nom':np.where(p_net < 0,p_net,np.nan),
                 'A_evap':evaporator['A_evap'],'A_cond':condenser['A_cond'],
                 'm_pipes_WW':pipes_WW['m_pipes'],'m_pipes_CW':pipes_CW['m_pipes']}
        return capex_opex_lcoe(plant,cost_inputs,cost_level)[3]

    # Fastest pipes first, then the cold-water and the warm-water velocity
    # of lowest LCOE with the other pipe fixed.
    length_WW,length_CW = pipe_lengths(inputs)
    head_WW = density_head(T_WW_in,T_WW_in-del_T_WW,T_WW_in,inputs['length_WW_inlet'],inputs['length_WW_outlet'])
    head_CW = density_head(T_CW_in,T_CW_in+del_T_CW,T_WW_in,inputs['length_CW_inlet'],inputs['length_CW_outlet'])
    pipes_WW = seawater_pipe_sizing(T_WW_in,evaporator['m_WW'],inputs['rho_WW'],length_WW,inputs,head_WW)
    pipes_CW = seawater_pipe_sizing(T_CW_in,condenser['m_CW'],inputs['rho_CW'],length_CW,inputs,head_CW,
                                    cost=lambda pipes: lcoe(pipes_WW,pipes))
    pipes_WW = seawater_pipe_sizing(T_WW_in,evaporator['m_WW'],inputs['rho_WW'],length_WW,inputs,head_WW,
                                    cost=lambda pipes: lcoe(pipes,pipes_CW))
    p_pump_total,p_net = net_power(pipes_WW,pipes_CW)
    eff_net = -p_net/evaporator['Q_evap']
    
    if np.any(p_net > 0):
        p_net = np.where(p_net > 0, np.nan, p_net)

    otec_plant_nominal = {
                'm_NH3_nom': m_NH3,
                
                'del_T_WW' : del_T_WW,
                'T_evap_nom' : T_evap,
                'p_evap_nom' : p_evap,
                'm_WW_nom' : evaporator['m_WW'],
                'A_evap' : evaporator['A_evap'],
                'Q_evap_nom' : evaporator['Q_evap'],
                
                # Primary-cycle nameplate, which sets CAPEX; the hybrid's
                # flash-steam turbine shows only in p_net_nom.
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
                'u_pipes_WW': pipes_WW['u_pipes'],
                'd_pipes_CW': pipes_CW['d_pipes'],
                'num_pipes_CW': pipes_CW['num_pipes'],
                'm_pipes_CW': pipes_CW['m_pipes'],  
                'A_pipes_CW': pipes_CW['A_pipes'],
                'u_pipes_CW': pipes_CW['u_pipes'],
                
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
