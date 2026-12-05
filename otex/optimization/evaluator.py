# -*- coding: utf-8 -*-
"""Design vector ``x`` -> LCOE and intermediates, for one site.

Runs ``otec_sizing`` and ``capex_opex_lcoe`` at ``x``. The per-site
context (design temperatures, distance to shore, base ``inputs`` dict)
is held in a :class:`SiteContext` reused across evaluations.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..plant.sizing import otec_sizing
from ..economics.costs import capex_opex_lcoe
from .design_vector import DesignVector


@dataclass
class SiteContext:
    """All site-specific information the evaluator needs.

    ``inputs_template`` is never modified: each evaluation works on a
    shallow copy, so sites can share one template.
    """

    site_id: int
    longitude: float
    latitude: float
    T_WW_in: float                       # °C, design (typically median)
    T_CW_in: float                       # °C, design (typically median)
    dist_shore: float                    # km
    eff_trans: float                     # transmission efficiency at this site
    inputs_template: Dict[str, Any]      # copied on every evaluation
    cost_level: str = 'low_cost'
    # Cold-water outlet length [m]; length_CW = depth_CW + this.
    pipe_outlet_extra_m: float = 60.0    # matches SeawaterPipes.cw_outlet_length
    # Water depth at the site [m, positive]; the cold-water intake cannot
    # go deeper. None: no limit.
    water_depth: Optional[float] = None


@dataclass
class DesignResult:
    """What the evaluator returns for one ``(x, site)`` call."""

    x: DesignVector

    lcoe: float                          # ¢/kWh
    p_net: float                         # kW, negative = output
    p_pump_total: float                  # kW
    capex_total: float                   # USD
    opex: float                          # USD/yr
    eff_net: float                       # dimensionless

    # Intermediates the constraints use
    T_evap: float                        # °C
    T_cond: float                        # °C
    D_pipe_WW: float                     # m, pipe inner diameter (warm)
    D_pipe_CW: float                     # m, pipe inner diameter (cold)
    p_pump_WW: float                     # kW, warm pipe pumping power
    p_pump_CW: float                     # kW, cold pipe pumping power
    # 'capex_components' (cost breakdown) and 'plant_raw' (otec_sizing output)
    extras: Dict[str, Any] = field(default_factory=dict)
    # Smallest seawater-to-working-fluid temperature difference in each
    # exchanger [K], for the mixture cycles. NaN for an isothermal fluid,
    # whose pinch is at the seawater outlet (T_evap / T_cond above).
    pinch_evap: float = float('nan')
    pinch_cond: float = float('nan')

    @property
    def feasible(self) -> bool:
        """Positive LCOE and net output; the constraints decide true feasibility."""
        return (
            np.isfinite(self.lcoe) and self.lcoe > 0
            and np.isfinite(self.p_net) and self.p_net < 0
        )


def _scalar(arr_like):
    """First element as a float, NaN if empty."""
    a = np.asarray(arr_like).ravel()
    if a.size == 0:
        return float('nan')
    return float(a[0])


def evaluate(x: DesignVector, site: SiteContext) -> DesignResult:
    """Run the forward pipeline once at the design vector ``x``.

    Works on a copy of ``site.inputs_template`` and leaves it unchanged.
    """
    inputs = copy.copy(site.inputs_template)

    # p_gross is negative (output); sizing reads inputs['p_gross'].
    inputs['p_gross'] = float(x.p_gross)
    inputs['length_CW_inlet'] = float(x.depth_CW)
    inputs['length_CW'] = float(x.depth_CW) + site.pipe_outlet_extra_m

    inputs['dist_shore'] = np.array([[site.dist_shore]], dtype=np.float64)
    inputs['eff_trans'] = np.array([[site.eff_trans]], dtype=np.float64)

    # Siting hazards default to zero; set them in the template to include
    # the siting penalty.
    for k in ('ais_density_pct', 'pga_475', 'cyclone_freq_per_yr'):
        inputs.setdefault(k, np.zeros((1, 1), dtype=np.float64))

    # One-element temperature arrays give a single plant.
    T_WW_in = np.array([site.T_WW_in], dtype=np.float64)
    T_CW_in = np.array([site.T_CW_in], dtype=np.float64)

    plant = otec_sizing(T_WW_in, T_CW_in, x.dT_WW, x.dT_CW,
                        inputs, site.cost_level)

    capex_opex_dict, capex_total, opex, lcoe_nom = capex_opex_lcoe(
        plant, inputs, cost_level=site.cost_level,
    )

    return DesignResult(
        x=x,
        lcoe=_scalar(lcoe_nom),
        p_net=_scalar(plant['p_net_nom']),
        p_pump_total=_scalar(plant['p_pump_total_nom']),
        capex_total=_scalar(capex_total),
        opex=_scalar(opex),
        eff_net=_scalar(plant.get('eff_net_nom', plant.get('eff_net', np.nan))),
        T_evap=_scalar(plant.get('T_evap_nom', np.nan)),
        T_cond=_scalar(plant.get('T_cond_nom', np.nan)),
        D_pipe_WW=_scalar(plant.get('d_pipes_WW', np.nan)),
        D_pipe_CW=_scalar(plant.get('d_pipes_CW', np.nan)),
        p_pump_WW=_scalar(plant.get('p_pump_WW_nom', np.nan)),
        p_pump_CW=_scalar(plant.get('p_pump_CW_nom', np.nan)),
        pinch_evap=_scalar(plant.get('pinch_evap_nom', np.nan)),
        pinch_cond=_scalar(plant.get('pinch_cond_nom', np.nan)),
        extras={
            'capex_components': capex_opex_dict,
            'plant_raw': plant,
        },
    )
