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
Created on Wed Feb 22 10:56:12 2023

@author: jkalanger
"""

import calendar
import warnings

import numpy as np

from .cost_schemes import CostScheme, get_cost_scheme
from .degradation import (
    DegradationConfig,
    OpexEscalationConfig,
    degradation_factor,
    extrapolate_cyclic,
    opex_escalation_factor,
)


def _hours_in_year(year: int) -> int:
    """Local copy of otex.config.hours_in_year to avoid a circular import."""
    return 8784 if calendar.isleap(year) else 8760

def capex_opex_lcoe(otec_plant_nom,inputs,cost_level='low_cost'):
    """
    Calculate CAPEX, OPEX, and LCOE for OTEC plant

    Extended to support:
    - Uncertainty analysis through cost multipliers in inputs
    - Onshore vs offshore installations
    - Custom cost schemes via CostScheme objects

    Cost multipliers:
    - capex_turbine_factor, capex_HX_factor, etc.: Multiply base costs
    - opex_factor: Multiply OPEX rate

    Installation type (inputs['installation_type']):
    - 'offshore': Floating platform with mooring (default)
    - 'onshore': Land-based installation with intake/outfall pipelines

    Args:
        otec_plant_nom: Nominal plant design dictionary
        inputs: Parameters including cost factors and installation_type
        cost_level: 'low_cost', 'high_cost', or a CostScheme object.
            Use a CostScheme to define fully custom cost parameters or
            derive one from a built-in scheme with dataclasses.replace():
                from otex.economics import LOW_COST
                from dataclasses import replace
                scheme = replace(LOW_COST, turbine_coeff=400)

    Returns:
        CAPEX_OPEX_dict: Dictionary with component costs
        CAPEX_total: Total CAPEX
        OPEX: Annual OPEX
        LCOE_nom: Levelized cost of energy
    """

    ## Unpack results from otec_steady_state

    p_gross = otec_plant_nom['p_gross_nom']
    p_pump_total = otec_plant_nom['p_pump_total_nom']
    p_net = otec_plant_nom['p_net_nom']

    A_evap = otec_plant_nom['A_evap']
    A_cond = otec_plant_nom['A_cond']

    m_pipes_WW = otec_plant_nom['m_pipes_WW']
    m_pipes_CW = otec_plant_nom['m_pipes_CW']

    dist_shore = inputs['dist_shore']

    # Get installation type (default to offshore for backward compatibility)
    installation_type = inputs.get('installation_type', 'offshore')

    # Get uncertainty multipliers (default = 1.0 if not provided)
    turbine_factor = inputs.get('capex_turbine_factor', 1.0)
    hx_factor = inputs.get('capex_HX_factor', 1.0)
    pump_factor = inputs.get('capex_pump_factor', 1.0)
    pipes_factor = inputs.get('capex_pipes_factor', 1.0)
    structure_factor = inputs.get('capex_structure_factor', 1.0)
    cable_factor = inputs.get('capex_cable_factor', 1.0)
    deploy_factor = inputs.get('capex_deploy_factor', 1.0)
    opex_factor = inputs.get('opex_factor', 1.0)

    # Siting-based risk multipliers (default = 1.0 if not provided / disabled).
    # AIS density penalizes BOTH CAPEX and OPEX, proportional to its percentile.
    # Seismic hazard (PGA) penalizes CAPEX only (structural design margins).
    # Cyclone frequency penalizes OPEX only (insurance + downtime).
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

    capex_turbine   = scheme.turbine_coeff   * (scheme.turbine_ref_power   / -p_gross)      ** scheme.turbine_exp   * turbine_factor
    capex_HX        = scheme.hx_coeff        * (scheme.hx_ref_power        / -p_gross)      ** scheme.hx_exp        * hx_factor
    capex_pump      = scheme.pump_coeff      * (scheme.pump_ref_power      /  p_pump_total) ** scheme.pump_exp      * pump_factor
    capex_pipes     = scheme.pipes_coeff     * pipes_factor
    capex_structure = scheme.structure_coeff * (scheme.structure_ref_power / -p_gross)      ** scheme.structure_exp * structure_factor
    capex_deploy    = scheme.deploy_coeff    * deploy_factor
    capex_controls  = scheme.controls_coeff  * (scheme.controls_ref_power  / -p_gross)      ** scheme.controls_exp
    capex_extra     = scheme.capex_extra_fraction
    opex            = scheme.opex_fraction   * opex_factor
    
    # ===========================================================================
    # INSTALLATION TYPE-SPECIFIC COST ADJUSTMENTS
    # ===========================================================================

    if installation_type == 'onshore':
        # ONSHORE INSTALLATION
        # - No mooring needed (plant is on land)
        # - Foundation/civil works instead of floating platform
        # - Additional intake/outfall pipeline costs (must reach optimal offshore location)
        # - Reduced deployment costs (no marine operations)
        # - Minimal transmission cable costs (connected directly to grid)

        # Structure costs become foundation/civil works (typically cheaper than offshore platform)
        capex_structure_onshore = capex_structure * 0.4  # 40% of offshore structure cost
        capex_deploy_onshore = capex_deploy * 0.3  # 30% of offshore deployment (simpler installation)

        # Additional pipeline costs to reach optimal offshore point
        # Pipes must extend from shore to the offshore location
        # Cost includes: intake pipeline, outfall pipeline, trenching, installation
        #
        # Reference costs for submarine HDPE pipelines:
        # - Large diameter (1.5-2m) HDPE pipe: ~$2-4M/km installed
        # - Trenching and burial: ~$1-2M/km
        # - Total per pipeline: ~$4-5M/km
        # - For intake + outfall (2 pipelines): ~$8-10M/km
        #
        # For a 100 MW plant, this is a FIXED cost, not scaled by capacity
        # Larger plants need larger pipes but cost doesn't scale linearly with power
        #
        # Cost model: Base cost + scaling factor for plant size
        # Base: $8M/km for both pipelines
        # Scaling: mild increase for larger plants (sqrt scaling)
        plant_size_MW = -p_gross / 1000  # Convert kW to MW
        size_scaling = np.sqrt(plant_size_MW / 100)  # Normalized to 100 MW plant
        size_scaling = np.clip(size_scaling, 0.7, 1.5)  # Bound the scaling factor

        # Pipeline cost per km (both intake and outfall) in $M/km
        pipeline_cost_per_km = 8.0 * size_scaling * pipes_factor  # $8M/km base for 100MW plant

        # Total pipeline cost in $ (not $/kW!)
        CAPEX_intake_outfall = pipeline_cost_per_km * dist_shore * 1e6  # Convert $M to $

        # Cable costs minimal for onshore (short connection to grid)
        # Fixed cost ~$50-100/kW for short grid connection
        capex_cable_onshore = 75 * cable_factor  # $/kW

        # Additional pipe mass for intake/outfall pipelines
        # Large diameter HDPE: ~200-400 kg/m per pipeline (varies with diameter)
        # For 100 MW plant: ~300 kg/m per pipeline
        pipe_mass_per_m = 300 * size_scaling  # kg/m per pipeline
        additional_pipe_mass = dist_shore * 1000 * pipe_mass_per_m * 2  # 2 pipelines, dist in km

        # Additional pumping head for longer pipelines
        # Each km adds ~1-2m of friction head loss
        pump_head_factor = 1 + 0.01 * dist_shore  # 1% increase per km

        CAPEX_turbine = capex_turbine*-p_gross
        CAPEX_evap = capex_HX*A_evap
        CAPEX_cond = capex_HX*A_cond
        CAPEX_pump = capex_pump*p_pump_total * pump_head_factor  # Scale with distance
        CAPEX_pipes = capex_pipes*(m_pipes_WW+m_pipes_CW+additional_pipe_mass)
        CAPEX_cable = capex_cable_onshore*-p_gross
        CAPEX_structure = capex_structure_onshore*(-p_gross)
        CAPEX_deploy = capex_deploy_onshore*(-p_gross)
        CAPEX_man = capex_controls*(-p_gross)

        # For onshore, structure breakdown is different
        CAPEX_mooring = np.zeros(np.shape(dist_shore))  # No mooring needed
        CAPEX_platform = CAPEX_structure  # All structure cost is foundation/civil works

    else:
        # OFFSHORE INSTALLATION (default)
        # - Floating platform with mooring system
        # - Marine deployment operations
        # - Submarine transmission cables
        # - Plant located at optimal offshore point

        capex_cable = np.empty(np.shape(dist_shore),dtype=np.float64)
        # AC cables for distances below or equal to 50 km, source: Bosch et al. (2019), costs converted from US$(2016) to US$(2021) with conversion factor 1.10411)
        # The AC/DC switch follows ``threshold_AC_DC`` (default 50 km), the
        # same one used for the transmission efficiency; it was hardcoded here.
        use_ac = dist_shore <= inputs.get('threshold_AC_DC', 50.0)
        capex_cable[use_ac] = (8.5*dist_shore[use_ac]+56.8)*1.10411 * cable_factor
        # DC cables for distances beyond 50 km, source: Bosch et al. (2019), costs converted from US$(2016) to US$(2021) with conversion factor 1.10411)
        capex_cable[~use_ac] = (2.2*dist_shore[~use_ac]+387.8)*1.10411 * cable_factor

        CAPEX_turbine = capex_turbine*-p_gross
        CAPEX_evap = capex_HX*A_evap
        CAPEX_cond = capex_HX*A_cond
        CAPEX_pump = capex_pump*p_pump_total
        CAPEX_pipes = capex_pipes*(m_pipes_WW+m_pipes_CW)
        CAPEX_cable = capex_cable*-p_gross
        CAPEX_structure = capex_structure*(-p_gross)
        CAPEX_deploy = capex_deploy*(-p_gross)
        CAPEX_man = capex_controls*(-p_gross)
        CAPEX_intake_outfall = np.zeros(np.shape(dist_shore))  # No additional intake/outfall needed

        CAPEX_mooring = CAPEX_structure / 4
        CAPEX_platform = 3* CAPEX_structure / 4

    # ===========================================================================
    # COMMON CALCULATIONS (both onshore and offshore)
    # ===========================================================================

    CAPEX_wo_extra = CAPEX_turbine + CAPEX_evap + CAPEX_cond + CAPEX_pump + CAPEX_pipes + CAPEX_cable + CAPEX_structure + CAPEX_deploy + CAPEX_man + CAPEX_intake_outfall
    CAPEX_extra = CAPEX_wo_extra*capex_extra

    CAPEX_total_base = CAPEX_wo_extra+CAPEX_extra

    # Apply siting-based risk multipliers. The AIS contribution is shared by
    # both factors, while seismic affects only CAPEX and cyclone only OPEX.
    # Both multipliers operate on the SAME pre-hazard base to avoid
    # double-counting the AIS penalty through OPEX = fraction * CAPEX.
    CAPEX_total = CAPEX_total_base * capex_risk_mult
    OPEX = CAPEX_total_base * opex * opex_risk_mult

    LCOE_nom = (CAPEX_total*inputs['crf']+OPEX)*100/(-p_net*inputs['availability_factor']*8760) # LCOE in ct/kWh 
    
    # Per-site entries of the returned dict.
    #
    # Regional and optimiser runs pass 2-D ``dist_shore`` / ``eff_trans`` of
    # shape (1, n_sites), so every term they touch is (1, n_sites) and loses
    # its leading axis here, while CAPEX_pump and CAPEX_pipes follow the 1-D
    # sizing arrays and are already (n_sites,).
    #
    # Standalone calls with 1-D inputs have no leading axis. One site gives
    # plain floats (so ``f"{costs['pump_CAPEX']:,.1f}"`` works); several
    # sites give (n_sites,) vectors. Blindly taking ``[0]`` there used to
    # return the first site only for most components.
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
    # 'structure_CAPEX': CAPEX_structure[0],
    'mooring_CAPEX': _per_site(CAPEX_mooring),
    'platform_CAPEX': _per_site(CAPEX_platform),
    'deploy_CAPEX': _per_site(CAPEX_deploy),
    'man_CAPEX': _per_site(CAPEX_man),
    'cable_CAPEX': _per_site(CAPEX_cable),
    'intake_outfall_CAPEX': _per_site(CAPEX_intake_outfall),  # New: for onshore installations
    'extra_CAPEX': _per_site(CAPEX_extra),
    'OPEX': _per_site(OPEX),
    'LCOE': _per_site(LCOE_nom),
    'installation_type': installation_type  # Record which type was used
}
    # np.where(LCOE_nom < 0)
    # CAPEX_total[0,1061]
    # OPEX[0,1061]
    # p_net[0,1061]
    # LCOE_nom[0,1061]
    # a = T_WW_profiles[:,1061]
    
    if np.any(LCOE_nom <= 0):
        raise ValueError('Invalid LCOE found, please check inputs.')
    else:
        pass
    
    # print(LCOE_nom)
    # print(len(LCOE_nom[0]))
    return CAPEX_OPEX_dict,CAPEX_total,OPEX,LCOE_nom

def lcoe_npv(otec_plant_nom, inputs, p_net_by_year, years):
    """Levelized Cost of Energy via per-year NPV cashflows.

    Replaces the legacy single-rate CRF formula with an explicit discounted
    cashflow over the project lifetime. Supports configurable degradation
    (constant / logistic / step) and OPEX escalation (flat / fixed_rate /
    indexed) models. Years that fall outside the simulated range are
    filled by **cyclically replicating** the simulated pattern.

    Formula
    -------
    Annual energy in year *t* (kWh):

        E(t) = -P_mean_year(t) * availability * hours(year_t) * deg(t)

    Annual OPEX in year *t* ($):

        OPEX(t) = OPEX_year_0 * esc(t)

    LCOE (¢/kWh):

        LCOE = 100 * (CAPEX + Σ_t OPEX(t) / (1+r)^t) / Σ_t E(t) / (1+r)^t

    Parameters
    ----------
    otec_plant_nom : dict
        Must contain ``CAPEX`` and ``OPEX`` (year-0 OPEX), as populated by
        :func:`capex_opex_lcoe`.
    inputs : dict
        Legacy input dict. Reads ``availability_factor``,
        ``discount_rate``, ``lifetime``, ``degradation_config``,
        ``opex_escalation_config``.
    p_net_by_year : np.ndarray
        Mean power per (simulated_year, site), shape ``(n_sim, n_sites)``.
        Sign convention: negative = output.
    years : sequence of int
        Calendar years aligned with rows of ``p_net_by_year`` (used to
        correctly account for leap years inside the simulated window).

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

    # CAPEX/OPEX from capex_opex_lcoe come back as (1, n_sites) because
    # the siting risk multipliers are stored that way. Squeeze to 1-D so
    # downstream broadcasting with (lifetime, 1) factors produces the
    # expected (lifetime, n_sites) intermediate without spurious axes.
    capex = np.asarray(otec_plant_nom['CAPEX'], dtype=np.float64).ravel()
    opex_year0 = np.asarray(otec_plant_nom['OPEX'], dtype=np.float64).ravel()
    npv_opex = np.sum(opex_year0[None, :] * esc[:, None] * inv_disc, axis=0)

    if np.any(npv_energy <= 0):
        raise ValueError(
            "NPV of delivered energy is non-positive; check power profile, "
            "availability, or degradation settings."
        )

    return 100.0 * (capex + npv_opex) / npv_energy


def lcoe_time_series(otec_plant_nom, inputs, p_net_ts, timestamp=None):
    """Levelized cost of energy from a power-profile time series.

    When ``timestamp`` is provided, the function uses the multi-year NPV
    formulation (:func:`lcoe_npv`). When omitted, it falls back to the
    legacy single-rate annualisation that ships with versions <= 0.1.x and
    emits a :class:`DeprecationWarning`.

    Parameters
    ----------
    otec_plant_nom : dict
        Plant cost dict (must contain ``CAPEX`` and ``OPEX``).
    inputs : dict
        Legacy parameter dict.
    p_net_ts : np.ndarray
        Power profile, shape ``(n_timesteps, n_sites)``.
    timestamp : pd.DatetimeIndex or sequence of datetimes, optional
        Time index aligned with ``p_net_ts`` axis 0. Required to enable
        the NPV path; without it the legacy formula is used.
    """
    if timestamp is not None:
        from .timeseries import aggregate_p_net_by_year
        p_net_by_year, years = aggregate_p_net_by_year(p_net_ts, timestamp)
        return lcoe_npv(otec_plant_nom, inputs, p_net_by_year, years)

    warnings.warn(
        "lcoe_time_series called without `timestamp`; falling back to the "
        "legacy single-rate CRF formula. Pass the `timestamp` argument to "
        "use the multi-year NPV LCOE introduced in 0.2.0.",
        DeprecationWarning,
        stacklevel=2,
    )

    p_net_mean = np.nanmean(p_net_ts, axis=0)
    # Legacy: assume 8760 h/yr (does not account for leap years or
    # multi-year averaging).
    e_mean_annual = -p_net_mean * 8760

    return (otec_plant_nom['CAPEX'] * inputs['crf'] + otec_plant_nom['OPEX']) * 100 / (
        e_mean_annual * inputs['availability_factor']
    )
