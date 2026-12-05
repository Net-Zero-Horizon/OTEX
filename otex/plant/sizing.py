# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
# Original pyOTEC header: Created on Tue Apr 27 11:16:02 2021, @author: jkalanger
"""
Design of OTEC plants: cycle states, heat exchangers and seawater pipes.
"""

import numpy as np
from .utils import (saturation_pressures_and_temperatures, enthalpies_entropies,
                    working_fluid_pump_power, evaporator_heat, condenser_heat,
                    vacuum_pump_power, pipe_inputs, exchanger_inputs, _mixture_cycle,
                    mixture_design, mixture_enthalpies, mixture_cycle_type)
from .heat_exchangers import Profile, area
from .flash import flash_stage_design
from ..core.fluids import water_vapour_volume
from .pipes import density_head, pipe_lengths, seawater_pipe_sizing
from ..economics.costs import capex_opex_lcoe


def heat_exchanger_sizing(T_WW_in,T_CW_in,del_T_WW,del_T_CW,m_wf,enthalpies,evap_profile,cond_profile,inputs):
    """Duties [kW], seawater flows [kg/s] and areas [m2] of the evaporator and condenser.

    ``evap_profile`` and ``cond_profile`` are the working-fluid temperature
    profiles (:class:`~otex.plant.heat_exchangers.Profile`); pure fluids
    are isothermal, for which the area is that of the log-mean temperature
    difference.
    """
    cp = inputs['cp_water']
    Q_evap = evaporator_heat(m_wf,enthalpies)
    Q_cond = condenser_heat(m_wf,enthalpies)
    return {
        'Q_evap': Q_evap,
        'm_WW': Q_evap/(cp*del_T_WW),
        'A_evap': area(evap_profile.q,evap_profile.T,Q_evap,T_WW_in,del_T_WW,inputs['U_evap'],'evap'),
        'Q_cond': Q_cond,
        'm_CW': -Q_cond/(cp*del_T_CW),
        'A_cond': area(cond_profile.q,cond_profile.T,-Q_cond,T_CW_in,del_T_CW,inputs['U_cond'],'cond'),
    }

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

    # Working-fluid flow through the turbine; the pump includes its
    # mechanical efficiency, as in otec_operation.
    m_NH3 = inputs['p_gross']/(enthalpies['h_4']-enthalpies['h_3'])
    p_pump_NH3 = working_fluid_pump_power(m_NH3,enthalpies)/inputs['eff_pump_NH3_mech']

    if cycle is not None:
        evap_profile = Profile(enthalpies['evap_q'],enthalpies['evap_T'])
        cond_profile = Profile(enthalpies['cond_q'],enthalpies['cond_T'])
    else:
        shape = np.broadcast_shapes(np.shape(T_evap),np.shape(T_cond))
        evap_profile = Profile.isothermal(np.broadcast_to(T_evap,shape))
        cond_profile = Profile.isothermal(np.broadcast_to(T_cond,shape))
    exchangers = heat_exchanger_sizing(T_WW_in,T_CW_in,del_T_WW,del_T_CW,m_NH3,enthalpies,
                                       evap_profile,cond_profile,exchanger_inputs(inputs))

    # Steam plants. The open cycle's condensate is fresh water, and its
    # turbine is sized by the steam leaving it. The hybrid's desalination
    # stage runs on the seawater leaving the closed loop.
    T_WW_out,T_CW_out = T_WW_in-del_T_WW,T_CW_in+del_T_CW
    flash = None
    steam = {}
    if enthalpies.get('cycle_type') == 'rankine_hybrid':
        flash = flash_stage_design(T_WW_out,T_CW_out,exchangers['m_WW'],exchangers['m_CW'],inputs)
        T_WW_out,T_CW_out = flash['T_WW_out'],flash['T_CW_out']
        steam = {'m_water_nom':flash['m_water'],'m_WW_flash_nom':exchangers['m_WW'],
                 'A_flash_cond':flash['A_flash_cond']}
    elif enthalpies.get('cycle_type') == 'rankine_open':
        steam = {'m_water_nom':m_NH3,'m_WW_flash_nom':exchangers['m_WW'],
                 'V_steam_exit_nom':m_NH3*enthalpies['x_4']*water_vapour_volume(enthalpies['T_cond'])}

    # Steam plants also run a vacuum system for the gases the seawater
    # releases; zero for the others.
    p_vacuum = vacuum_pump_power(inputs['p_gross'],enthalpies,inputs) + (flash['p_vacuum'] if flash else 0.0)
    p_gross_el = inputs['p_gross']*inputs['eff_turb_el']*inputs['eff_turb_mech']

    def net_power(pipes_WW,pipes_CW):
        p_pump_total = p_pump_NH3 + pipes_WW['p_pump'] + pipes_CW['p_pump'] + p_vacuum
        return p_pump_total,(p_gross_el + p_pump_total)*inputs['eff_trans']

    cost_inputs = inputs if 'dist_shore' in inputs else {**inputs,'dist_shore':np.zeros(1),'capex_cable_factor':0.0}

    def lcoe(pipes_WW,pipes_CW):
        p_pump_total,p_net = net_power(pipes_WW,pipes_CW)
        plant = {'p_gross_nom':inputs['p_gross'],'p_pump_total_nom':p_pump_total,
                 'p_net_nom':np.where(p_net < 0,p_net,np.nan),
                 'A_evap':exchangers['A_evap'],'A_cond':exchangers['A_cond'],
                 'm_pipes_WW':pipes_WW['m_pipes'],'m_pipes_CW':pipes_CW['m_pipes'],
                 'm_WW_nom':exchangers['m_WW'],'m_CW_nom':exchangers['m_CW'],**steam}
        return capex_opex_lcoe(plant,cost_inputs,cost_level)[3]

    # Fastest pipes first, then the cold-water and the warm-water velocity
    # of lowest LCOE with the other pipe fixed.
    length_WW,length_CW = pipe_lengths(inputs)
    head_WW = density_head(T_WW_in,T_WW_out,T_WW_in,inputs['length_WW_inlet'],inputs['length_WW_outlet'])
    head_CW = density_head(T_CW_in,T_CW_out,T_WW_in,inputs['length_CW_inlet'],inputs['length_CW_outlet'])
    piping = pipe_inputs(inputs)
    pipes_WW = seawater_pipe_sizing(T_WW_in,exchangers['m_WW'],inputs['rho_WW'],length_WW,piping,head_WW)
    pipes_CW = seawater_pipe_sizing(T_CW_in,exchangers['m_CW'],inputs['rho_CW'],length_CW,piping,head_CW,
                                    cost=lambda pipes: lcoe(pipes_WW,pipes))
    pipes_WW = seawater_pipe_sizing(T_WW_in,exchangers['m_WW'],inputs['rho_WW'],length_WW,piping,head_WW,
                                    cost=lambda pipes: lcoe(pipes,pipes_CW))
    p_pump_total,p_net = net_power(pipes_WW,pipes_CW)
    eff_net = -p_net/exchangers['Q_evap']
    
    if np.any(p_net > 0):
        p_net = np.where(p_net > 0, np.nan, p_net)

    otec_plant_nominal = {
                'm_NH3_nom': m_NH3,
                
                'del_T_WW' : del_T_WW,
                'T_evap_nom' : T_evap,
                'p_evap_nom' : p_evap,
                'm_WW_nom' : exchangers['m_WW'],
                'A_evap' : exchangers['A_evap'],
                'Q_evap_nom' : exchangers['Q_evap'],
                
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
                'm_CW_nom' : exchangers['m_CW'],
                'A_cond' : exchangers['A_cond'],
                'Q_cond_nom' : exchangers['Q_cond'],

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
    otec_plant_nominal.update(steam)
    if flash:
        otec_plant_nominal['T_flash_nom'] = flash['T_flash']
        otec_plant_nominal['Q_flash_nom'] = flash['Q_flash']
        otec_plant_nominal['UA_flash'] = flash['UA_flash']
     
    return otec_plant_nominal
