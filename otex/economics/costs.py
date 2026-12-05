# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
# Original pyOTEC header: Created on Wed Feb 22 10:56:12 2023, @author: jkalanger
"""
CAPEX, OPEX and LCOE of OTEC plants.

The component costs follow the cost model of Langer & Blok (2023), whose
coefficients are the cost schemes of :mod:`otex.economics.cost_schemes`.
"""

import calendar
import warnings

import numpy as np

from .cost_schemes import get_cost_scheme
from .degradation import (
    DegradationConfig,
    OpexEscalationConfig,
    degradation_factor,
    extrapolate_cyclic,
    opex_escalation_factor,
)


# kg per m3 of the fresh water sold.
_FRESH_WATER_DENSITY = 1000.0


def _hours_in_year(year: int) -> int:
    """Local copy of otex.config.hours_in_year to avoid a circular import."""
    return 8784 if calendar.isleap(year) else 8760


def transmission_efficiency(dist_shore, threshold_AC_DC=50.0):
    """Transmission efficiency from plant to grid for a distance to shore in km.

    AC cables up to ``threshold_AC_DC`` km, DC beyond it (Fragoso Rodrigues,
    2016).
    """
    dist_shore = np.asarray(dist_shore, dtype=np.float64)
    use_ac = dist_shore <= threshold_AC_DC
    eff_trans = np.empty(np.shape(dist_shore),dtype=np.float64)
    eff_trans[use_ac] = 0.979-1*10**-6*dist_shore[use_ac]**2-9*10**-5*dist_shore[use_ac]
    eff_trans[~use_ac] = 0.964-8*10**-5*dist_shore[~use_ac]
    return eff_trans

def water_revenue(m_water,inputs):
    """Yearly value [USD] of ``m_water`` [kg/s] of fresh water produced the
    whole year, at ``inputs['water_price']`` [USD/m3]."""
    return inputs.get('water_price', 0.0)*np.nan_to_num(m_water)/_FRESH_WATER_DENSITY*3600*8760

def capex_opex_lcoe(otec_plant_nom,inputs,cost_level='low_cost'):
    """
    CAPEX, OPEX and LCOE of sized OTEC plants.

    Optional multipliers in ``inputs`` (1.0 when absent):
    ``capex_turbine_factor``, ``capex_HX_factor``, ``capex_pump_factor``,
    ``capex_pipes_factor``, ``capex_structure_factor``,
    ``capex_cable_factor``, ``capex_deploy_factor``,
    ``capex_intake_factor`` scale the component costs, ``opex_factor`` the
    OPEX rate. The siting inputs
    (``ais_density_pct``, ``pga_475``, ``cyclone_freq_per_yr`` with the
    ``siting_*`` weights) add risk multipliers.

    Installation type (inputs['installation_type']):
    - 'offshore': Floating platform with mooring (default)
    - 'onshore': On the coast; the sizing already priced and pumped the
      cold-water pipe out to the site (:func:`otex.plant.pipes.pipe_lengths`)

    The open and hybrid cycles make fresh water (``m_water_nom`` [kg/s]),
    which the LCOE credits at ``inputs['water_price']`` [USD/m3]; with a high
    price the LCOE can turn negative.

    Args:
        otec_plant_nom: Sized plant from :func:`otex.plant.sizing.otec_sizing`.
        inputs: Runtime inputs; needs ``dist_shore`` [km], ``crf`` and
            ``availability_factor``.
        cost_level: 'low_cost', 'high_cost', or a CostScheme object.
            Use a CostScheme to define fully custom cost parameters or
            derive one from a built-in scheme with dataclasses.replace():
                from otex.economics import LOW_COST
                from dataclasses import replace
                scheme = replace(LOW_COST, turbine_coeff=400)

    Returns:
        CAPEX_OPEX_dict: Component costs [USD] per site, with OPEX, LCOE and
            the installation type.
        CAPEX_total: Total CAPEX [USD]
        OPEX: Annual OPEX [USD/yr]
        LCOE_nom: LCOE at the design point [ct/kWh]

    Raises:
        ValueError: the cost of a kWh before the water credit is zero or
            negative.
    """

    p_gross = otec_plant_nom['p_gross_nom']
    p_pump_total = otec_plant_nom['p_pump_total_nom']
    p_net = otec_plant_nom['p_net_nom']

    A_evap = otec_plant_nom['A_evap']
    # The hybrid's desalination stage condenses its steam on a surface.
    A_cond = otec_plant_nom['A_cond'] + otec_plant_nom.get('A_flash_cond', 0.0)

    m_pipes_WW = otec_plant_nom['m_pipes_WW']
    m_pipes_CW = otec_plant_nom['m_pipes_CW']

    dist_shore = inputs['dist_shore']

    installation_type = inputs.get('installation_type', 'offshore')

    # Uncertainty multipliers
    turbine_factor = inputs.get('capex_turbine_factor', 1.0)
    hx_factor = inputs.get('capex_HX_factor', 1.0)
    pump_factor = inputs.get('capex_pump_factor', 1.0)
    pipes_factor = inputs.get('capex_pipes_factor', 1.0)
    structure_factor = inputs.get('capex_structure_factor', 1.0)
    cable_factor = inputs.get('capex_cable_factor', 1.0)
    deploy_factor = inputs.get('capex_deploy_factor', 1.0)
    intake_factor = inputs.get('capex_intake_factor', 1.0)
    opex_factor = inputs.get('opex_factor', 1.0)

    # Siting risk multipliers, 1.0 without siting data. Shipping density (AIS)
    # raises CAPEX and OPEX, seismic hazard (PGA) CAPEX, cyclones OPEX.
    ais_pct = np.asarray(inputs.get('ais_density_pct', 0.0), dtype=np.float64)
    pga_g   = np.asarray(inputs.get('pga_475', 0.0), dtype=np.float64)
    cyc_yr  = np.asarray(inputs.get('cyclone_freq_per_yr', 0.0), dtype=np.float64)

    w_ais       = inputs.get('siting_w_ais', 0.0)
    w_seismic   = inputs.get('siting_w_seismic', 0.0)
    w_cyclone   = inputs.get('siting_w_cyclone', 0.0)
    pga_ref     = max(inputs.get('siting_pga_ref_g', 0.4), 1e-9)
    cyc_ref     = max(inputs.get('siting_cyclone_ref_per_yr', 0.5), 1e-9)
    ais_norm_pct = max(inputs.get('siting_ais_exclusion_pct', 95.0), 1e-9)

    ais_norm = np.clip(np.nan_to_num(ais_pct) / ais_norm_pct, 0.0, 1.0)
    pga_norm = np.clip(np.nan_to_num(pga_g) / pga_ref, 0.0, 1.0)
    cyc_norm = np.clip(np.nan_to_num(cyc_yr) / cyc_ref, 0.0, 1.0)

    capex_risk_mult = 1.0 + w_ais * ais_norm + w_seismic * pga_norm
    opex_risk_mult  = 1.0 + w_ais * ais_norm + w_cyclone * cyc_norm

    scheme = get_cost_scheme(cost_level)

    # Specific costs: USD/kW of gross power, USD/m2 for the heat exchangers,
    # USD/kW of pumping for the pumps and USD/kg for the pipes.
    capex_turbine   = scheme.turbine_coeff   * (scheme.turbine_ref_power   / -p_gross)      ** scheme.turbine_exp   * turbine_factor
    capex_HX        = scheme.hx_coeff        * (scheme.hx_ref_power        / -p_gross)      ** scheme.hx_exp        * hx_factor
    capex_pump      = scheme.pump_coeff      * (scheme.pump_ref_power      /  p_pump_total) ** scheme.pump_exp      * pump_factor
    capex_pipes     = scheme.pipes_coeff     * pipes_factor
    capex_structure = scheme.structure_coeff * (scheme.structure_ref_power / -p_gross)      ** scheme.structure_exp * structure_factor
    capex_deploy    = scheme.deploy_coeff    * deploy_factor
    capex_controls  = scheme.controls_coeff  * (scheme.controls_ref_power  / -p_gross)      ** scheme.controls_exp
    capex_extra     = scheme.capex_extra_fraction
    opex            = scheme.opex_fraction   * opex_factor

    if installation_type == 'onshore':
        # A building instead of a moored platform, the pipes and power block
        # installed without mooring or export cable, the substation and line
        # to the grid on the net power, and the intake works on the coast.
        capex_structure = capex_structure * scheme.onshore_structure_fraction
        capex_deploy = capex_deploy * scheme.onshore_deploy_fraction
        with np.errstate(divide='ignore', invalid='ignore'):
            capex_grid = scheme.grid_coeff * (scheme.grid_ref_power / -p_net) ** scheme.grid_exp * cable_factor
        flow_CW = otec_plant_nom['m_CW_nom'] / inputs['rho_CW']
        flow_WW = otec_plant_nom['m_WW_nom'] / inputs['rho_WW']
        CAPEX_intake = (scheme.intake_cw_coeff * (flow_CW / scheme.intake_cw_ref_flow) ** scheme.intake_exp
                        + scheme.intake_ww_coeff * (flow_WW / scheme.intake_ww_ref_flow) ** scheme.intake_exp) * intake_factor
    else:
        # Submarine export cable of Bosch et al. (2019), USD 2016 to USD 2021
        # (x 1.10411): AC up to threshold_AC_DC (default 50 km), DC beyond.
        capex_cable = np.empty(np.shape(dist_shore),dtype=np.float64)
        use_ac = dist_shore <= inputs.get('threshold_AC_DC', 50.0)
        capex_cable[use_ac] = (8.5*dist_shore[use_ac]+56.8)*1.10411 * cable_factor
        capex_cable[~use_ac] = (2.2*dist_shore[~use_ac]+387.8)*1.10411 * cable_factor
        CAPEX_intake = np.zeros(np.shape(dist_shore))

    if 'V_steam_exit_nom' in otec_plant_nom:
        # Open cycle: steam-turbine units for the steam leaving them, and a
        # flash evaporator instead of the evaporator.
        CAPEX_turbine = (scheme.steam_turbine_unit_cost * otec_plant_nom['V_steam_exit_nom']
                         / scheme.steam_turbine_unit_flow * turbine_factor)
        CAPEX_evap = 0.0
    else:
        CAPEX_turbine = capex_turbine*-p_gross
        CAPEX_evap = capex_HX*A_evap
    if 'm_WW_flash_nom' in otec_plant_nom:
        CAPEX_evap = CAPEX_evap + scheme.flash_evaporator_coeff*otec_plant_nom['m_WW_flash_nom']*hx_factor
    CAPEX_cond = capex_HX*A_cond
    CAPEX_pump = capex_pump*p_pump_total
    CAPEX_pipes = capex_pipes*(m_pipes_WW+m_pipes_CW)
    if installation_type == 'onshore':
        CAPEX_cable = capex_grid*-p_net
    else:
        CAPEX_cable = capex_cable*-p_gross
    CAPEX_structure = capex_structure*(-p_gross)
    CAPEX_deploy = capex_deploy*(-p_gross)
    CAPEX_man = capex_controls*(-p_gross)

    # Reported split of the structure: a floating plant's mooring is a
    # quarter of it; an onshore plant has none.
    if installation_type == 'onshore':
        CAPEX_mooring = np.zeros(np.shape(dist_shore))
        CAPEX_platform = CAPEX_structure
    else:
        CAPEX_mooring = CAPEX_structure / 4
        CAPEX_platform = 3 * CAPEX_structure / 4

    CAPEX_wo_extra = (CAPEX_turbine + CAPEX_evap + CAPEX_cond + CAPEX_pump + CAPEX_pipes + CAPEX_cable
                      + CAPEX_structure + CAPEX_deploy + CAPEX_man + CAPEX_intake)
    CAPEX_extra = CAPEX_wo_extra*capex_extra

    CAPEX_total_base = CAPEX_wo_extra+CAPEX_extra

    # Both risk multipliers apply to the CAPEX before risk, so OPEX (a
    # fraction of CAPEX) does not count the AIS penalty twice.
    CAPEX_total = CAPEX_total_base * capex_risk_mult
    OPEX = CAPEX_total_base * opex * opex_risk_mult

    energy = -p_net*inputs['availability_factor']*8760
    water_credit = water_revenue(otec_plant_nom.get('m_water_nom', 0.0),inputs)*inputs['availability_factor']
    LCOE_cost = (CAPEX_total*inputs['crf']+OPEX)*100/energy
    LCOE_nom = LCOE_cost - water_credit*100/energy

    # Per-site entries. Regional and optimiser runs pass (1, n_sites) inputs,
    # so most terms lose that leading axis here; CAPEX_pump and CAPEX_pipes
    # follow the sizing arrays and are already (n_sites,). With 1-D inputs,
    # one site gives plain floats and several give (n_sites,) arrays.
    lead_ndim = np.ndim(CAPEX_total)
    multi_site_1d = lead_ndim == 1 and np.size(CAPEX_total) > 1

    def _per_site(component):
        if multi_site_1d:
            return np.array(np.broadcast_to(component, np.shape(CAPEX_total)))
        if np.ndim(component) == lead_ndim:
            return component[0]
        return component

    CAPEX_OPEX_dict = {
    'turbine_CAPEX': _per_site(CAPEX_turbine),
    'evap_CAPEX': _per_site(CAPEX_evap),
    'cond_CAPEX': _per_site(CAPEX_cond),
    'pump_CAPEX': _per_site(CAPEX_pump),
    'pipes_CAPEX': _per_site(CAPEX_pipes),
    'mooring_CAPEX': _per_site(CAPEX_mooring),
    'platform_CAPEX': _per_site(CAPEX_platform),
    'deploy_CAPEX': _per_site(CAPEX_deploy),
    'man_CAPEX': _per_site(CAPEX_man),
    'cable_CAPEX': _per_site(CAPEX_cable),
    'intake_CAPEX': _per_site(CAPEX_intake),
    'extra_CAPEX': _per_site(CAPEX_extra),
    'OPEX': _per_site(OPEX),
    'water_credit': _per_site(water_credit),
    'LCOE': _per_site(LCOE_nom),
    'installation_type': installation_type
}
    if np.any(LCOE_cost <= 0):
        raise ValueError('Invalid LCOE found, please check inputs.')
    return CAPEX_OPEX_dict,CAPEX_total,OPEX,LCOE_nom

def lcoe_npv(otec_plant_nom, inputs, p_net_by_year, years, water_by_year=None):
    """Levelized cost of energy from discounted yearly cashflows.

    Discounts CAPEX, OPEX and energy over the project lifetime, with the
    degradation (constant / logistic / step) and OPEX escalation (flat /
    fixed_rate / indexed) models of the inputs. Years beyond the simulated
    ones repeat the simulated years cyclically. The fresh water of the open
    and hybrid cycles is credited at ``inputs['water_price']`` [USD/m3] and
    degrades with the power.

    Formula
    -------
    Annual energy in year *t* (kWh):

        E(t) = -P_mean_year(t) * availability * hours(year_t) * deg(t)

    Annual OPEX in year *t* (USD):

        OPEX(t) = OPEX_year_0 * esc(t)

    LCOE (¢/kWh), with t = 1..lifetime (cashflows at year end):

        LCOE = 100 * (CAPEX + Σ_t OPEX(t) / (1+r)^t) / Σ_t (E(t) / (1+r)^t)

    Parameters
    ----------
    otec_plant_nom : dict
        Must contain ``CAPEX`` and ``OPEX`` (year-0 OPEX), as populated by
        :func:`capex_opex_lcoe`.
    inputs : dict
        Runtime inputs. Reads ``availability_factor``,
        ``discount_rate``, ``lifetime``, ``degradation_config``,
        ``opex_escalation_config``.
    p_net_by_year : np.ndarray
        Mean power per (simulated_year, site), shape ``(n_sim, n_sites)``.
        Sign convention: negative = output.
    years : sequence of int
        Calendar years of the rows of ``p_net_by_year``, for leap years.
    water_by_year : np.ndarray, optional
        Mean fresh water [kg/s] per (simulated_year, site).

    Returns
    -------
    np.ndarray
        LCOE in ¢/kWh, shape ``(n_sites,)``.
    """
    if p_net_by_year.ndim != 2:
        raise ValueError(
            f"p_net_by_year must be 2-D; got shape {p_net_by_year.shape}"
        )
    n_sim = p_net_by_year.shape[0]
    if len(years) != n_sim:
        raise ValueError(
            f"years length ({len(years)}) must match p_net_by_year rows ({n_sim})"
        )

    L = int(inputs['lifetime'])
    r = float(inputs['discount_rate'])
    avail = float(inputs['availability_factor'])

    deg_cfg = inputs.get('degradation_config', DegradationConfig())
    esc_cfg = inputs.get('opex_escalation_config', OpexEscalationConfig())

    # Cyclically extend simulated years to the full lifetime, then build the
    # matching list of calendar years so leap-year hours are correct.
    p_lifetime = extrapolate_cyclic(p_net_by_year, L)
    years_cycle = [years[t % n_sim] for t in range(L)]
    hours = np.array([_hours_in_year(y) for y in years_cycle], dtype=np.float64)

    deg = degradation_factor(L, deg_cfg)             # (L,)
    esc = opex_escalation_factor(L, esc_cfg)         # (L,)

    # Energy delivered each year per site, sign-flipped to be positive.
    energy = -p_lifetime * avail * hours[:, None] * deg[:, None]   # (L, n_sites)

    # Discount factor (1+r)^t for t = 1..L (cashflows occur at year-end).
    discount = (1.0 + r) ** np.arange(1, L + 1)
    inv_disc = (1.0 / discount)[:, None]                             # (L, 1)

    npv_energy = np.sum(energy * inv_disc, axis=0)                   # (n_sites,)

    # CAPEX and OPEX are (1, n_sites) in regional runs; flatten them so the
    # yearly factors broadcast to (lifetime, n_sites).
    capex = np.asarray(otec_plant_nom['CAPEX'], dtype=np.float64).ravel()
    opex_year0 = np.asarray(otec_plant_nom['OPEX'], dtype=np.float64).ravel()
    npv_opex = np.sum(opex_year0[None, :] * esc[:, None] * inv_disc, axis=0)

    if np.any(npv_energy <= 0):
        raise ValueError(
            "NPV of delivered energy is non-positive; check power profile, "
            "availability, or degradation settings."
        )

    npv_water = 0.0
    if water_by_year is not None:
        water = extrapolate_cyclic(np.asarray(water_by_year, dtype=np.float64), L)
        revenue = water_revenue(water, inputs) * (hours / 8760.0)[:, None] * avail * deg[:, None]
        npv_water = np.sum(revenue * inv_disc, axis=0)

    return 100.0 * (capex + npv_opex - npv_water) / npv_energy


def lcoe_time_series(otec_plant_nom, inputs, p_net_ts, timestamp=None, m_water_ts=None):
    """Levelized cost of energy [ct/kWh] per site from a power time series.

    With ``timestamp``, the NPV over the years (:func:`lcoe_npv`). Without
    it, the mean power annualised with the capital recovery factor
    (``inputs['crf']``, 8760 h/yr), with a :class:`DeprecationWarning`.

    Parameters
    ----------
    otec_plant_nom : dict
        Plant cost dict (must contain ``CAPEX`` and ``OPEX``).
    inputs : dict
        Runtime inputs.
    p_net_ts : np.ndarray
        Power profile [kW, negative = output], shape ``(n_timesteps, n_sites)``.
    timestamp : pd.DatetimeIndex or sequence of datetimes, optional
        Time index aligned with ``p_net_ts`` axis 0.
    m_water_ts : np.ndarray, optional
        Fresh water [kg/s] of the open and hybrid cycles, shaped as
        ``p_net_ts``; credited at ``inputs['water_price']``.
    """
    if timestamp is not None:
        from .timeseries import aggregate_p_net_by_year
        p_net_by_year, years = aggregate_p_net_by_year(p_net_ts, timestamp)
        water_by_year = None if m_water_ts is None else aggregate_p_net_by_year(m_water_ts, timestamp)[0]
        return lcoe_npv(otec_plant_nom, inputs, p_net_by_year, years, water_by_year)

    warnings.warn(
        "lcoe_time_series called without `timestamp`; falling back to the "
        "legacy single-rate CRF formula. Pass the `timestamp` argument to "
        "use the multi-year NPV LCOE introduced in 0.2.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    return lcoe_crf(otec_plant_nom, inputs, p_net_ts, m_water_ts)


def lcoe_crf(otec_plant_nom, inputs, p_net_ts, m_water_ts=None):
    """Single-rate LCOE [ct/kWh] per site: CAPEX annualised with ``inputs['crf']``.

    The mean of ``p_net_ts`` [kW, negative = output] over all its time
    steps, 8760 h/yr, no degradation or OPEX escalation, less the mean
    fresh water ``m_water_ts`` [kg/s] at ``inputs['water_price']``.
    """
    avail = inputs['availability_factor']
    e_mean_annual = -np.nanmean(p_net_ts, axis=0) * 8760
    water = 0.0
    if m_water_ts is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            water = water_revenue(np.nanmean(m_water_ts, axis=0), inputs)
    return (otec_plant_nom['CAPEX'] * inputs['crf'] + otec_plant_nom['OPEX'] - water * avail) * 100 / (
        e_mean_annual * avail
    )
