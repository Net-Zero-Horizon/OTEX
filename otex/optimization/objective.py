# -*- coding: utf-8 -*-
"""Penalty-method objective J(x) = LCOE(x) + Σ λ_i max(0, g_i(x))².

Turns the constrained NLP

    min   LCOE(x)
    s.t.  g_i(x) ≤ 0   ∀ i

into an unconstrained problem with a quadratic penalty for every
violated constraint. The default weights are large, to keep the solver
near feasibility; pass a dict to :func:`build_objective` to override
entries of :data:`DEFAULT_PENALTY_WEIGHTS`.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from .constraints import (
    CONSTRAINT_NAMES,
    evaluate_constraints,
)
from .design_vector import DesignVector
from .evaluator import DesignResult, SiteContext, evaluate
from .user_constraints import (
    USER_CONSTRAINT_DEFAULT_WEIGHT,
    UserConstraints,
    evaluate_user_constraints,
)


# One λ per constraint, since the units of g_i differ. A 1 K pinch
# violation costs 50 ¢/kWh, about twice a typical LCOE.
DEFAULT_PENALTY_WEIGHTS: Dict[str, float] = {
    'g_dT_total':   50.0,    # K
    'g_pinch_evap': 50.0,    # K
    'g_pinch_cond': 50.0,    # K
    'g_pipe_d_WW':   5.0,    # m
    'g_pipe_d_CW':   5.0,    # m
    'g_parasitic': 200.0,    # dimensionless (penalises overshooting 40 %)
    'g_depth_site':  0.01,   # m  (depth_CW is large)
    'g_p_net_sign':  0.001,  # kW (the magnitude is huge; tiny weight)
}


def _penalty(g_value: float, weight: float) -> float:
    """Quadratic outside-only penalty: ``λ · max(0, g)²``."""
    v = max(0.0, g_value)
    return weight * v * v


def build_objective(
    site: SiteContext,
    penalty_weights: Optional[Dict[str, float]] = None,
    evaluator: Callable[[DesignVector, SiteContext], DesignResult] = evaluate,
    user_constraints: Optional[UserConstraints] = None,
) -> Callable[[np.ndarray], float]:
    """Return ``J(x) -> float`` for ``scipy.optimize``, ``x`` in physical units.

    Penalises the physical constraints and any active
    :class:`UserConstraints`. Without a user cap the optimum is the
    largest plant the bounds allow.
    """
    weights = dict(DEFAULT_PENALTY_WEIGHTS)
    if penalty_weights:
        weights.update(penalty_weights)

    user = user_constraints or UserConstraints()

    def J(x_arr: np.ndarray) -> float:
        x = DesignVector.from_array(x_arr)
        result = evaluator(x, site)

        # A flat 1e6 for a non-finite or non-positive LCOE; the
        # constraint penalties below still vary with x.
        base = result.lcoe if np.isfinite(result.lcoe) and result.lcoe > 0 else 1e6

        cons = evaluate_constraints(x, result, site)
        penalty = 0.0
        for name in CONSTRAINT_NAMES:
            g = cons.values.get(name, 0.0)
            if not np.isfinite(g):
                penalty += weights.get(name, 1.0) * 1e6
                continue
            penalty += _penalty(g, weights.get(name, 1.0))

        # User caps are normalised, so they share one weight.
        for u_val in evaluate_user_constraints(result, site, user).values():
            if not np.isfinite(u_val):
                penalty += USER_CONSTRAINT_DEFAULT_WEIGHT * 1e6
                continue
            penalty += _penalty(u_val, USER_CONSTRAINT_DEFAULT_WEIGHT)

        return float(base + penalty)

    return J
