# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""
Flash-steam stage of the Rankine hybrid cycle.

The seawater leaving the closed loop runs an open cycle in series: the warm
water from the evaporator flashes under vacuum, the steam expands through a
second turbine and condenses on a surface cooled by the cold water from the
closed-loop condenser. Both stages share the seawater flows and pipes, and
the steam states are those of :class:`~otex.core.cycles.RankineOpenCycle`.

At design the flash stage cools the warm water by the amount that gives its
turbine the most power. Off-design its saturation temperatures follow the
rule of :mod:`otex.plant.components`, its exchangers keep their design
areas, and its turbine passes at most its design steam flow.
"""

import numpy as np
from ..core.cycles import RankineOpenCycle
from .components import regulated_saturation
from .heat_exchangers import Profile, U_FLOW_EXPONENT, area, duty_for_area

_STEAM = RankineOpenCycle()
# The design cooling of the warm water is found to this width [K].
_COOLING_TOLERANCE = 1e-7
_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


def _steam_states(T_flash, steam, T_CW_in, m_CW, inputs):
    """Condensing temperature [°C] and steam states for ``steam`` [kg/s] formed at
    ``T_flash`` [°C]: the cold water, entering at ``T_CW_in`` with flow ``m_CW``,
    warms by the heat the steam gives off, and the steam condenses a pinch above it."""
    cp = inputs['cp_water']
    T_cond = T_CW_in + inputs['T_pinch_CW']
    # The condensed heat per kg barely moves with T_cond: this converges in a few steps.
    for _ in range(50):
        states = _STEAM.calculate_cycle_states(T_flash, T_cond, None, None, inputs)
        with np.errstate(divide='ignore', invalid='ignore'):
            new = T_CW_in + steam*(states['h_4'] - states['h_cond_out'])/(m_CW*cp) + inputs['T_pinch_CW']
        change = np.nanmax(np.abs(new - T_cond), initial=0.0)
        T_cond = new
        if change < 1e-10:
            break
    return T_cond, _STEAM.calculate_cycle_states(T_flash, T_cond, None, None, inputs)


def _stage(cooling, T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """Steam flow [kg/s], flash and condensing temperatures [°C] and states of a
    flash stage that cools the warm water by ``cooling`` [K]."""
    T_flash = T_WW_in - cooling - inputs['T_pinch_WW']
    latent = _STEAM.calculate_cycle_states(T_flash, T_flash, None, None, inputs)
    steam = m_WW*inputs['cp_water']*cooling/(latent['h_3'] - latent['h_2'])
    T_cond, states = _steam_states(T_flash, steam, T_CW_in, m_CW, inputs)
    return steam, T_flash, T_cond, states


def _cooling_for_most_power(T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """Warm-water cooling [K] of the flash stage whose turbine gives the most power
    (golden-section search; the power has one maximum between no cooling and
    a flash at the condensing temperature)."""
    def power(cooling):
        steam, _, _, states = _stage(cooling, T_WW_in, T_CW_in, m_WW, m_CW, inputs)
        return steam*(states['h_3'] - states['h_4'])

    span = T_WW_in - T_CW_in - inputs['T_pinch_WW'] - inputs['T_pinch_CW']
    shape = np.broadcast_shapes(np.shape(span), np.shape(m_WW), np.shape(m_CW))
    lo = np.zeros(shape)
    hi = np.broadcast_to(np.maximum(span, 0.0), shape).astype(float)
    while np.nanmax(hi - lo, initial=0.0) > _COOLING_TOLERANCE:
        left = lo + (1.0 - _GOLDEN)*(hi - lo)
        right = lo + _GOLDEN*(hi - lo)
        keep_left = power(left) > power(right)
        lo, hi = np.where(keep_left, lo, left), np.where(keep_left, right, hi)
    return (lo + hi)/2.0


def _isothermal_area(T_wf, Q, T_sw_in, dT_sw, U, side, shape):
    profile = Profile.isothermal(np.broadcast_to(T_wf, shape))
    with np.errstate(divide='ignore', invalid='ignore'):
        A = area(profile.q, profile.T, Q, T_sw_in, dT_sw, U, side)
    return np.where(Q > 0.0, A, np.where(np.isnan(Q), np.nan, 0.0))


def flash_stage_design(T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """Design of the flash stage for warm and cold water leaving the closed loop
    at ``T_WW_in`` and ``T_CW_in`` [°C] with flows ``m_WW`` and ``m_CW`` [kg/s].

    Returns the turbine power ``p_flash`` [kW, negative], the steam flow, the
    flash and condensing temperatures, the duties [kW] and areas [m2] of the
    flash chamber and the steam condenser (with ``U_evap`` and ``U_cond``),
    and the seawater outlet temperatures.
    """
    cp = inputs['cp_water']
    cooling = _cooling_for_most_power(T_WW_in, T_CW_in, m_WW, m_CW, inputs)
    steam, T_flash, T_cond, states = _stage(cooling, T_WW_in, T_CW_in, m_WW, m_CW, inputs)
    Q_flash = steam*(states['h_3'] - states['h_2'])
    Q_cond = steam*(states['h_cond_out'] - states['h_4'])
    warming = -Q_cond/(m_CW*cp)
    shape = np.shape(steam)
    return {
        'p_flash': steam*(states['h_4'] - states['h_3']),
        'm_steam': steam,
        'T_flash': T_flash,
        'T_flash_cond': T_cond,
        'Q_flash': Q_flash,
        'Q_flash_cond': Q_cond,
        'A_flash': _isothermal_area(T_flash, Q_flash, T_WW_in, cooling, inputs['U_evap'], 'evap', shape),
        'A_flash_cond': _isothermal_area(T_cond, -Q_cond, T_CW_in, warming, inputs['U_cond'], 'cond', shape),
        'T_WW_out': T_WW_in - cooling,
        'T_CW_out': T_CW_in + warming,
    }


def flash_stage_operation(otec_plant_nom, T_WW_in, T_CW_in, m_WW, m_CW, inputs):
    """The flash stage in operation, for the warm and cold water leaving the
    closed loop in each hour: temperatures ``T_WW_in``, ``T_CW_in`` [°C] and
    flows ``m_WW``, ``m_CW`` [kg/s].

    The flash chamber and the condenser can pass the duties their design
    areas allow at these flows, with the heat-transfer coefficients
    following the flow; the steam flow is the smallest of what either
    allows and the design flow. NaN where the closed loop has no flow.
    Returns the same quantities as :func:`flash_stage_design` but the areas.
    """
    nom = otec_plant_nom
    cp = inputs['cp_water']
    T_flash = regulated_saturation(T_WW_in, nom['T_flash_nom'], nom['T_WW_in_nom'] - nom['del_T_WW'], 'evap')
    T_cond = regulated_saturation(T_CW_in, nom['T_flash_cond_nom'], nom['T_CW_in_nom'] + nom['del_T_CW'], 'cond')
    shape = np.broadcast_shapes(np.shape(T_flash), np.shape(T_cond), np.shape(m_WW), np.shape(m_CW))
    T_flash, T_cond = np.broadcast_to(T_flash, shape), np.broadcast_to(T_cond, shape)
    states = _STEAM.calculate_cycle_states(T_flash, T_cond, None, None, inputs)
    latent = states['h_3'] - states['h_2']
    condensed = states['h_4'] - states['h_cond_out']

    with np.errstate(divide='ignore', invalid='ignore'):
        U_flash = inputs['U_evap']*(m_WW/nom['m_WW_nom'])**U_FLOW_EXPONENT
        U_cond = inputs['U_cond']*(m_CW/nom['m_CW_nom'])**U_FLOW_EXPONENT
        Q_flash_max = duty_for_area(Profile.isothermal(T_flash), nom['A_flash'], T_WW_in, m_WW, cp, U_flash, 'evap')
        Q_cond_max = duty_for_area(Profile.isothermal(T_cond), nom['A_flash_cond'], T_CW_in, m_CW, cp, U_cond, 'cond')
        steam = np.minimum(np.minimum(nom['m_steam_nom'], Q_flash_max/latent), Q_cond_max/condensed)
    running = np.isfinite(m_WW) & np.isfinite(m_CW)
    steam = np.where(running, np.nan_to_num(steam, nan=0.0), np.nan)
    Q_flash = steam*latent
    Q_cond = -steam*condensed
    with np.errstate(divide='ignore', invalid='ignore'):
        T_WW_out = np.where(steam > 0.0, T_WW_in - Q_flash/(m_WW*cp), T_WW_in)
        T_CW_out = np.where(steam > 0.0, T_CW_in - Q_cond/(m_CW*cp), T_CW_in)
    return {
        'p_flash': -steam*(states['h_3'] - states['h_4']),
        'm_steam': steam,
        'T_flash': T_flash,
        'T_flash_cond': T_cond,
        'Q_flash': Q_flash,
        'Q_flash_cond': Q_cond,
        'T_WW_out': T_WW_out,
        'T_CW_out': T_CW_out,
    }
