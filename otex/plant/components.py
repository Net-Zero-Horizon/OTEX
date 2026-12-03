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
Created on Mon Feb 27 10:34:18 2023

@author: jkalanger
"""

import numpy as np
from .utils import (pressure_drop, _mixture_cycle, evaporator_heat, condenser_heat,
                    pure_fluid_saturation_pressure, mixture_enthalpies, mixture_cycle_type,
                    seawater_pump_efficiency)
from .heat_exchangers import Profile, duty_for_area, flow_for_area

def pressure_regulation(T_water_profiles,otec_plant_nom,inputs,HX):
    """Evaporating or condensing temperature [°C] and pressure [bar] of a pure fluid off-design.

    The evaporator follows the warm seawater down, keeping the design
    temperature drop and pinch, but never runs above its design
    temperature; the condenser follows the cold seawater up and never runs
    below its design temperature.
    """
    if HX == 'evap':
        T_sat_ts = np.where(T_water_profiles - otec_plant_nom['Q_evap_nom']/(otec_plant_nom['m_WW_nom']*inputs['cp_water']) - otec_plant_nom['T_evap_nom'] < inputs['T_pinch_WW'],
                          T_water_profiles - otec_plant_nom['del_T_WW'] - inputs['T_pinch_WW'],
                          otec_plant_nom['T_evap_nom'])
    elif HX == 'cond':
        T_sat_ts = np.where(otec_plant_nom['T_cond_nom'] - (T_water_profiles - otec_plant_nom['Q_cond_nom']/(otec_plant_nom['m_CW_nom']*inputs['cp_water'])) < inputs['T_pinch_CW'],
                          T_water_profiles + otec_plant_nom['del_T_CW'] + inputs['T_pinch_CW'],
                          otec_plant_nom['T_cond_nom'])
    else:
        raise ValueError('Invalid heat exchanger input. Please choose between "evap" and "cond".')

    # The working fluid's own saturation line, as in sizing.
    p_sat_ts = pure_fluid_saturation_pressure(T_sat_ts,inputs)

    return T_sat_ts,p_sat_ts

# Scalar quantities of a mixture-cycle state that operation needs.
_MIXTURE_OPERATION_STATES = ('T_evap','T_cond','p_evap','p_cond','split_ratio','h_2','h_3','h_6',
                             'w_turbine','w_pump','q_evap','q_cond')

def mixture_state_regulation(T_WW_profiles,T_CW_profiles,otec_plant_nom,inputs):
    """Off-design states of a mixture cycle (Kalina, Uehara).

    The mixture analogue of :func:`pressure_regulation`: when the warm
    seawater is colder than at design, the separator runs colder by the
    same amount (on the 0.1 K grid of the design search) at the design
    split ratio; it never runs warmer than at design. The condenser outlet
    follows the cold seawater up in the same way.

    Returns the enthalpies dict of the plant, the evaporator and condenser
    temperature profiles (:class:`~otex.plant.heat_exchangers.Profile`)
    and the separator and condenser-outlet temperatures.
    """
    from ..core.cycles import _NODES_PER_K, _node_temperature, _nearest_node

    cycle = _mixture_cycle(inputs)
    table = cycle.state_table(inputs)
    shape = np.broadcast_shapes(np.shape(T_WW_profiles),np.shape(T_CW_profiles))

    def nominal(key):
        return np.broadcast_to(np.asarray(otec_plant_nom[key],dtype=float),shape)

    # Colder warm water: shift down. Warmer cold water: shift up.
    shift_evap = np.minimum(_nearest_node(T_WW_profiles - nominal('T_WW_in_nom')),0.0)
    shift_cond = np.maximum(_nearest_node(T_CW_profiles - nominal('T_CW_in_nom')),0.0)

    # At design the state is the one sizing used, defined by its
    # temperatures or by the design pressures the inputs fix.
    fixed_evap = inputs.get('p_evap_design') is not None
    fixed_cond = inputs.get('p_cond_design') is not None
    T_evap_key = np.full(shape,np.nan) if fixed_evap else nominal('T_evap_nom')
    p_evap_key = nominal('p_evap_nom') if fixed_evap else np.full(shape,np.nan)
    T_cond_key = np.full(shape,np.nan) if fixed_cond else nominal('T_cond_nom')
    p_cond_key = nominal('p_cond_nom') if fixed_cond else np.full(shape,np.nan)

    shifted = shift_evap < 0
    T_evap_key = np.where(shifted,_node_temperature(np.round(nominal('T_evap_nom')*_NODES_PER_K) + shift_evap),T_evap_key)
    p_evap_key = np.where(shifted,np.nan,p_evap_key)
    shifted = shift_cond > 0
    T_cond_key = np.where(shifted,_node_temperature(np.round(nominal('T_cond_nom')*_NODES_PER_K) + shift_cond),T_cond_key)
    p_cond_key = np.where(shifted,np.nan,p_cond_key)

    # Missing seawater data: no state.
    missing = ~(np.isfinite(T_WW_profiles) & np.isfinite(T_CW_profiles))
    T_evap_key = np.where(missing,np.nan,T_evap_key)
    p_evap_key = np.where(missing,np.nan,p_evap_key)

    rows = table.rows(T_evap_key,T_cond_key,p_evap_key,p_cond_key)
    states = table.take(rows,_MIXTURE_OPERATION_STATES)
    enthalpies_ts = mixture_enthalpies(states,mixture_cycle_type(cycle))
    evap_profile = Profile(table.column('evap_q'),table.column('evap_T'),rows)
    cond_profile = Profile(table.column('cond_q'),table.column('cond_T'),rows)
    return enthalpies_ts,evap_profile,cond_profile,states

def heat_exchanger_regulation(evap_profile,cond_profile,enthalpies_ts,T_WW_profiles,T_CW_profiles,inputs,otec_plant_nom):
    """Working-fluid and seawater flows off-design, for the areas of the design.

    At the design seawater flows the evaporator could take in, and the
    condenser give off, a certain duty along the working-fluid profiles of
    the hour (:func:`~otex.plant.heat_exchangers.duty_for_area`). The
    turbine flow is the smallest of its design value and the flows those
    two duties carry; the exchanger that does not limit it gets less
    seawater, just enough for the duty
    (:func:`~otex.plant.heat_exchangers.flow_for_area`, with the
    heat-transfer coefficient following the flow). Both exchangers
    transfer exactly what the working fluid takes in and gives off.

    This replaces the effectiveness-NTU regulation of pyOTEC, which ran
    the evaporator-limited hours at the design turbine flow (more power
    than the evaporator could supply) and the condenser-limited hours at
    the design warm-water flow with less heat than that flow gives off.
    """
    cp = inputs['cp_water']
    shape = np.broadcast_shapes(np.shape(T_WW_profiles),np.shape(T_CW_profiles),evap_profile.shape)

    def nominal(key):
        return np.broadcast_to(np.asarray(otec_plant_nom[key],dtype=float),shape)

    T_WW = np.broadcast_to(np.asarray(T_WW_profiles,dtype=float),shape)
    T_CW = np.broadcast_to(np.asarray(T_CW_profiles,dtype=float),shape)
    q_evap = np.broadcast_to(evaporator_heat(1.0,enthalpies_ts),shape)
    q_cond = np.broadcast_to(condenser_heat(1.0,enthalpies_ts),shape)
    m_WW_nom,m_CW_nom = nominal('m_WW_nom'),nominal('m_CW_nom')
    A_evap,A_cond = nominal('A_evap'),nominal('A_cond')

    Q_evap_max = duty_for_area(evap_profile,A_evap,T_WW,m_WW_nom,cp,inputs['U_evap'],'evap')
    Q_cond_max = duty_for_area(cond_profile,A_cond,T_CW,m_CW_nom,cp,inputs['U_cond'],'cond')
    with np.errstate(divide='ignore',invalid='ignore'):
        m_evap = Q_evap_max/q_evap
        m_cond = Q_cond_max/-q_cond
    m_NH3 = np.minimum(np.minimum(nominal('m_NH3_nom'),m_evap),m_cond)
    Q_evap = m_NH3*q_evap
    Q_cond = m_NH3*q_cond

    def seawater_flow(profile,limits,A,Q,T_in,U,m_nom,side):
        # A flat copy: ``ravel`` of a copy of a broadcast array may itself
        # be a copy, and assigning through it would be lost.
        m = np.array(m_nom,dtype=float).reshape(-1)
        solve = np.flatnonzero(~limits.ravel() & np.isfinite(Q).ravel())
        if solve.size:
            m[solve] = flow_for_area(profile.subset(solve),A.ravel()[solve],Q.ravel()[solve],
                                     T_in.ravel()[solve],cp,U,m_nom.ravel()[solve],side)
        return np.where(np.isfinite(m_NH3),np.minimum(m.reshape(shape),m_nom),np.nan)

    m_WW = seawater_flow(evap_profile,m_evap <= m_NH3,A_evap,Q_evap,T_WW,inputs['U_evap'],m_WW_nom,'evap')
    m_CW = seawater_flow(cond_profile,m_cond <= m_NH3,A_cond,-Q_cond,T_CW,inputs['U_cond'],m_CW_nom,'cond')
    with np.errstate(divide='ignore',invalid='ignore'):
        T_WW_out = T_WW - Q_evap/(m_WW*cp)
        T_CW_out = T_CW - Q_cond/(m_CW*cp)

    return {'m_NH3': m_NH3, 'm_WW': m_WW, 'T_WW_out': T_WW_out, 'Q_evap': Q_evap,
            'm_CW': m_CW, 'T_CW_out': T_CW_out, 'Q_cond': Q_cond}

def seawater_pipes_operation(otec_plant_nom,inputs,m_water_ts,t_water_in,rho_water,length,A_pipes,d_pipes,roughness_pipe,K_L,u_HX):
    
    V_water_ts = m_water_ts/rho_water
    u_water_ts = V_water_ts/A_pipes
    
    u_HX_ts = u_water_ts/2
    
    p_drop_ts = pressure_drop(t_water_in,u_water_ts,d_pipes,rho_water,roughness_pipe,length,K_L,u_HX_ts)
    
    # The efficiencies sizing used: this read only ``eff_hyd`` / ``eff_el``,
    # so overriding ``eff_sw_pump_*`` changed the design pumps alone.
    eff_hyd,eff_el = seawater_pump_efficiency(inputs)
    p_pump_ts = m_water_ts/rho_water*p_drop_ts/eff_hyd/eff_el
    
    return p_drop_ts,p_pump_ts
    
