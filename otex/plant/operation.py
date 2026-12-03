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
Created on Mon Feb 27 10:04:43 2023

@author: jkalanger
"""

import numpy as np
from .utils import (enthalpies_entropies, working_fluid_pump_power, secondary_power_factor,
                    vacuum_pump_power, _mixture_cycle)
from ..economics.costs import lcoe_time_series
from .components import (pressure_regulation, mixture_state_regulation, heat_exchanger_regulation,
                         seawater_pipes_operation)
from .heat_exchangers import Profile

def otec_operation(otec_plant_nom,T_WW_profiles,T_CW_profiles,inputs):
    """Hourly (or daily) operation of sized plants under varying seawater temperatures.

    ``T_WW_profiles`` and ``T_CW_profiles`` are the seawater inlet
    temperatures, time along the first axis and sites along the second.
    The working fluid is regulated first (:func:`pressure_regulation`, or
    :func:`mixture_state_regulation` for Kalina and Uehara), then the flows
    through the design heat exchangers (:func:`heat_exchanger_regulation`).
    Hours in which the plant cannot deliver net power count as zero output
    (the plant is stopped); NaN marks hours without seawater data.
    """
    # to avoid confusion with the variables used for plant sizing, we use the suffix ts for time series

    if _mixture_cycle(inputs) is None:
        T_evap_ts,p_evap_ts = pressure_regulation(T_WW_profiles,otec_plant_nom,inputs,'evap')
        T_cond_ts,p_cond_ts = pressure_regulation(T_CW_profiles,otec_plant_nom,inputs,'cond')
        enthalpies_ts = enthalpies_entropies(p_evap_ts,p_cond_ts,inputs,T_evap=T_evap_ts,T_cond=T_cond_ts)
        shape = np.broadcast_shapes(np.shape(T_WW_profiles),np.shape(T_CW_profiles),np.shape(T_evap_ts))
        evap_profile = Profile.isothermal(np.broadcast_to(T_evap_ts,shape))
        cond_profile = Profile.isothermal(np.broadcast_to(T_cond_ts,shape))
    else:
        enthalpies_ts,evap_profile,cond_profile,states = mixture_state_regulation(
            T_WW_profiles,T_CW_profiles,otec_plant_nom,inputs)
        T_evap_ts,T_cond_ts = states['T_evap'],states['T_cond']

    flows = heat_exchanger_regulation(evap_profile,cond_profile,enthalpies_ts,
                                      T_WW_profiles,T_CW_profiles,inputs,otec_plant_nom)
    m_NH3_ts,m_WW_ts,m_CW_ts = flows['m_NH3'],flows['m_WW'],flows['m_CW']

    p_pump_NH3_ts = working_fluid_pump_power(m_NH3_ts,enthalpies_ts)/inputs['eff_pump_NH3_mech']
    p_gross_ts = m_NH3_ts*(enthalpies_ts['h_4']-enthalpies_ts['h_3'])

    p_drop_WW_ts,p_pump_WW_ts = seawater_pipes_operation(otec_plant_nom,
                                                         inputs,
                                                         m_WW_ts,
                                                         T_WW_profiles,
                                                         inputs['rho_WW'],
                                                         inputs['length_WW'],
                                                         otec_plant_nom['A_pipes_WW'],
                                                         otec_plant_nom['d_pipes_WW'],
                                                         inputs['roughness_pipe'],
                                                         inputs['K_L'],
                                                         inputs['u_HX'])
    
    p_drop_CW_ts,p_pump_CW_ts = seawater_pipes_operation(otec_plant_nom,
                                                          inputs,
                                                          m_CW_ts,
                                                          T_CW_profiles,
                                                          inputs['rho_CW'],
                                                          inputs['length_CW'],
                                                          otec_plant_nom['A_pipes_CW'],
                                                          otec_plant_nom['d_pipes_CW'],
                                                          inputs['roughness_pipe'],
                                                          inputs['K_L'],
                                                          inputs['u_HX'])
    
    p_pump_total_ts = p_pump_NH3_ts + p_pump_WW_ts + p_pump_CW_ts + vacuum_pump_power(p_gross_ts,enthalpies_ts,inputs)

    # The hybrid's flash-steam turbine runs off-design too (as in sizing).
    p_net_ts = (p_gross_ts*secondary_power_factor(enthalpies_ts,inputs)*inputs['eff_turb_el']*inputs['eff_turb_mech'] + p_pump_total_ts)*inputs['eff_trans']

    # A plant that cannot deliver net power in an hour stops: zero output,
    # zero flows. These hours used to become NaN, which the yearly mean of
    # the LCOE skips, so they counted as if the plant had not existed then
    # rather than as hours without output.
    has_data = np.isfinite(T_WW_profiles) & np.isfinite(T_CW_profiles)
    stopped = has_data & ~(p_net_ts < 0)
    def stop(values):
        return np.where(stopped,0.0,values)
    p_net_ts,p_gross_ts,p_pump_total_ts = stop(p_net_ts),stop(p_gross_ts),stop(p_pump_total_ts)
    p_pump_NH3_ts,p_pump_WW_ts,p_pump_CW_ts = stop(p_pump_NH3_ts),stop(p_pump_WW_ts),stop(p_pump_CW_ts)
    m_NH3_ts,m_WW_ts,m_CW_ts = stop(m_NH3_ts),stop(m_WW_ts),stop(m_CW_ts)
    Q_evap_ts,Q_cond_ts = stop(flows['Q_evap']),stop(flows['Q_cond'])
    T_WW_out_ts = np.where(stopped,T_WW_profiles,flows['T_WW_out'])
    T_CW_out_ts = np.where(stopped,T_CW_profiles,flows['T_CW_out'])

    with np.errstate(divide='ignore',invalid='ignore'):
        eff_net_ts = np.where(stopped,np.nan,-p_net_ts/Q_evap_ts)

    LCOE_ts = lcoe_time_series(otec_plant_nom,inputs,p_net_ts)
    
    otec_plant_ts = {
        'm_NH3': m_NH3_ts,
        
        'T_evap' : T_evap_ts,
        'T_WW_out' : T_WW_out_ts,
        'm_WW' : m_WW_ts,
        'Q_evap' : Q_evap_ts,


        'T_cond' : T_cond_ts,
        'T_CW_out' : T_CW_out_ts,
        'm_CW' : m_CW_ts,
        'Q_cond' : Q_cond_ts,

        'p_gross' : p_gross_ts,
        'p_net': p_net_ts,
        'p_pump_total': p_pump_total_ts,
        'p_pump_NH3': p_pump_NH3_ts,
        'p_pump_WW' : p_pump_WW_ts,
        'p_pump_CW' : p_pump_CW_ts,
        'eff_net' : eff_net_ts,
        
        'LCOE' : LCOE_ts
        }

    return otec_plant_ts
        
    
