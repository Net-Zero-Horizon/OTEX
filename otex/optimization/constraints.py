# -*- coding: utf-8 -*-
"""Physical and technical inequality constraints g_i(x) ≤ 0.

Each constraint maps a :class:`DesignResult` to a single float. A
non-positive value means it is satisfied; a positive value is the size
of the violation, used directly by the penalty objective.

* ``g_dT_total``: ``dT_WW + dT_CW`` plus both pinches must fit in the
  ocean ΔT.
* ``g_pinch_evap``: the working fluid stays at least T_pinch_WW below
  the warm seawater (for a pure fluid, T_evap below T_WW_out).
* ``g_pinch_cond``: condenser pinch point.
* ``g_pipe_d_WW``: warm-pipe inner diameter ≤ ``max_d``.
* ``g_pipe_d_CW``: cold-pipe inner diameter ≤ ``max_d``.
* ``g_parasitic``: ``p_pump_total / |p_gross|`` ≤ 0.40.
* ``g_depth_site``: ``depth_CW`` ≤ site water depth.
* ``g_p_net_sign``: ``p_net < 0`` (net output).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .design_vector import DesignVector
from .evaluator import DesignResult, SiteContext


# Pump power fraction of gross output above which a plant is infeasible.
# Real OTEC plants sit around 25-35 %.
MAX_PARASITIC_FRACTION = 0.40

CONSTRAINT_NAMES: List[str] = [
    'g_dT_total',
    'g_pinch_evap',
    'g_pinch_cond',
    'g_pipe_d_WW',
    'g_pipe_d_CW',
    'g_parasitic',
    'g_depth_site',
    'g_p_net_sign',
]


@dataclass
class ConstraintResult:
    """All eight constraint values for a single ``(x, site)`` evaluation."""

    values: Dict[str, float] = field(default_factory=dict)

    @property
    def violations(self) -> Dict[str, float]:
        """Only the strictly positive (violated) entries."""
        return {k: v for k, v in self.values.items() if v > 0}

    @property
    def max_violation(self) -> float:
        if not self.values:
            return 0.0
        return max(0.0, max(self.values.values()))

    @property
    def feasible(self) -> bool:
        return self.max_violation == 0.0

    def as_array(self) -> np.ndarray:
        """Return values in :data:`CONSTRAINT_NAMES` order."""
        return np.array([self.values.get(k, np.nan) for k in CONSTRAINT_NAMES],
                        dtype=np.float64)


def evaluate_constraints(
    x: DesignVector,
    result: DesignResult,
    site: SiteContext,
) -> ConstraintResult:
    """Compute all eight g_i values for one design evaluation."""
    inputs = site.inputs_template

    available_dT = site.T_WW_in - site.T_CW_in
    pinch_margin = inputs.get('T_pinch_WW', 1.0) + inputs.get('T_pinch_CW', 1.0)
    g_dT_total = (x.dT_WW + x.dT_CW + pinch_margin) - available_dT

    # A pure fluid's pinch is at the seawater outlet. A mixture's comes
    # from its profile: its separator can be warmer than the warm-water
    # outlet, which the outlet formula would count as a violation.
    pinch_evap = result.pinch_evap
    if not np.isfinite(pinch_evap):
        pinch_evap = (site.T_WW_in - x.dT_WW) - result.T_evap
    pinch_cond = result.pinch_cond
    if not np.isfinite(pinch_cond):
        pinch_cond = result.T_cond - (site.T_CW_in + x.dT_CW)
    g_pinch_evap = inputs.get('T_pinch_WW', 1.0) - pinch_evap
    g_pinch_cond = inputs.get('T_pinch_CW', 1.0) - pinch_cond

    max_d = inputs.get('max_d', 8.0)
    g_pipe_d_WW = result.D_pipe_WW - max_d
    g_pipe_d_CW = result.D_pipe_CW - max_d

    p_gross_abs = abs(x.p_gross)
    if p_gross_abs <= 0:
        g_parasitic = 1.0
    else:
        g_parasitic = (result.p_pump_total / p_gross_abs) - MAX_PARASITIC_FRACTION

    # Never violated at a site of unknown depth.
    site_water_depth = x.depth_CW if site.water_depth is None else abs(site.water_depth)
    g_depth_site = x.depth_CW - site_water_depth

    if not np.isfinite(result.p_net):
        g_p_net_sign = 1.0
    else:
        g_p_net_sign = float(result.p_net)   # > 0 means consuming

    return ConstraintResult(values={
        'g_dT_total':   float(g_dT_total),
        'g_pinch_evap': float(g_pinch_evap),
        'g_pinch_cond': float(g_pinch_cond),
        'g_pipe_d_WW':  float(g_pipe_d_WW),
        'g_pipe_d_CW':  float(g_pipe_d_CW),
        'g_parasitic':  float(g_parasitic),
        'g_depth_site': float(g_depth_site),
        'g_p_net_sign': float(g_p_net_sign),
    })
