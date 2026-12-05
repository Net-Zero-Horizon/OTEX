# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""
Desalination stage of the Rankine hybrid cycle.

The seawater leaving the closed loop still differs by some 12-16 K. As in
the hybrid plant of Vega (2002, Marine Technology Society Journal 36(4),
pp. 25-35), it runs an open cycle without a turbine: the warm water from the
evaporator flashes under vacuum and the steam condenses on a surface cooled
by the cold water from the closed-loop condenser, as fresh water. Both
stages share the seawater flows and pipes. At the open-cycle turbine cost
of Vega (2023, Table 19), a turbine on this stage would cost more than its
power is worth.

Without a turbine the steam condenses at the flash temperature (the
pressure loss of the vapour path is neglected). At design the stage uses
the whole temperature difference left, less the pinch of each exchanger.
Off-design the flash chamber and the condenser settle at the temperature
at which what one evaporates the other condenses.
"""

import numpy as np
from ..core.cycles import RankineHybridCycle, RankineOpenCycle
from .heat_exchangers import Profile, U_FLOW_EXPONENT, area

_STEAM = RankineOpenCycle()


def _latent_heat(T, inputs):
    """Heat [kJ/kg] that turns liquid at ``T`` [°C] into saturated steam."""
    states = _STEAM.calculate_cycle_states(T, T, None, None, inputs)
    return states['h_3'] - states['h_2']


def vacuum_power(m_WW, inputs):
    """Vacuum-system power [kW] for the gases of ``m_WW`` [kg/s] of flashed warm water."""
    return inputs.get('vacuum_power_per_flow', RankineHybridCycle.vacuum_power_per_flow)*m_WW


def flash_stage_design(T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """Design of the desalination stage for warm and cold water leaving the
    closed loop at ``T_WW_in`` and ``T_CW_in`` [°C] with flows ``m_WW`` and
    ``m_CW`` [kg/s].

    Returns the fresh water [kg/s], the saturation temperature, the duty
    [kW], the conductance of the flash chamber ``UA_flash`` [kW/K] (used
    off-design), the steam-condenser area [m2] with ``U_steam_cond``, the
    vacuum-system power [kW] and the seawater outlet temperatures.
    """
    cp = inputs['cp_water']
    ratio = m_WW/m_CW
    cooling = np.maximum((T_WW_in - T_CW_in - inputs['T_pinch_WW'] - inputs['T_pinch_CW'])/(1.0 + ratio), 0.0)
    warming = ratio*cooling
    T_sat = T_WW_in - cooling - inputs['T_pinch_WW']
    duty = m_WW*cp*cooling
    water = duty/_latent_heat(T_sat, inputs)
    shape = np.shape(duty)
    profile = Profile.isothermal(np.broadcast_to(T_sat, shape))
    with np.errstate(divide='ignore', invalid='ignore'):
        A_cond = area(profile.q, profile.T, duty, T_CW_in, warming, inputs['U_steam_cond'], 'cond')
    return {
        'm_water': water,
        'T_flash': T_sat,
        'Q_flash': duty,
        # Effectiveness cooling/(cooling + pinch) of the flash chamber, as a conductance.
        'UA_flash': m_WW*cp*np.log1p(cooling/inputs['T_pinch_WW']),
        'A_flash_cond': np.where(duty > 0.0, A_cond, 0.0),
        'p_vacuum': np.where(duty > 0.0, vacuum_power(m_WW, inputs), 0.0),
        'T_WW_out': T_WW_in - cooling,
        'T_CW_out': T_CW_in + warming,
    }


def flash_stage_operation(otec_plant_nom, T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """The desalination stage in operation, for the warm and cold water leaving
    the closed loop in each hour: temperatures ``T_WW_in``, ``T_CW_in`` [°C]
    and flows ``m_WW``, ``m_CW`` [kg/s].

    The flash chamber and the condenser keep their design conductance, which
    follows the flow as in the closed loop's exchangers. With effectiveness
    e and capacity C = e m cp each, the steam settles at
    ``T = (C_WW T_WW_in + C_CW T_CW_in) / (C_WW + C_CW)``. NaN where the
    closed loop has no flow. Returns the quantities of
    :func:`flash_stage_design` but the conductance and the area.
    """
    nom = otec_plant_nom
    cp = inputs['cp_water']
    running = (m_WW > 0.0) & (m_CW > 0.0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        UA_flash = nom['UA_flash']*(m_WW/nom['m_WW_nom'])**U_FLOW_EXPONENT
        UA_cond = inputs['U_steam_cond']*nom['A_flash_cond']*(m_CW/nom['m_CW_nom'])**U_FLOW_EXPONENT
        C_WW = m_WW*cp*-np.expm1(-UA_flash/(m_WW*cp))
        C_CW = m_CW*cp*-np.expm1(-UA_cond/(m_CW*cp))
        T_sat = (C_WW*T_WW_in + C_CW*T_CW_in)/(C_WW + C_CW)
        duty = np.where(running, C_WW*(T_WW_in - T_sat), 0.0)
        T_sat = np.where(running, T_sat, np.nan)
        water = np.where(running, duty/_latent_heat(np.where(running, T_sat, 20.0), inputs), 0.0)
        T_WW_out = np.where(running, T_WW_in - duty/(m_WW*cp), T_WW_in)
        T_CW_out = np.where(running, T_CW_in + duty/(m_CW*cp), T_CW_in)
    no_flow = ~(np.isfinite(m_WW) & np.isfinite(m_CW))
    return {
        'm_water': np.where(no_flow, np.nan, water),
        'T_flash': T_sat,
        'Q_flash': np.where(no_flow, np.nan, duty),
        'p_vacuum': np.where(no_flow, np.nan, np.where(running, vacuum_power(m_WW, inputs), 0.0)),
        'T_WW_out': T_WW_out,
        'T_CW_out': T_CW_out,
    }
