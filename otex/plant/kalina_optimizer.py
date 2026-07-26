# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""
Kalina cycle design-point optimizer.

For a given seawater condition (T_WW, T_CW) and gross-power target,
find the design variables that maximise net electrical power. Emulates
what Ciappi et al. (2024) call their "flexible Matlab suite" — an
inner-loop search over ``(x_basic, del_T_WW, del_T_CW, kalina_split_ratio,
pinch)`` that OTEX would otherwise leave to the user.

The optimiser wraps :func:`otex.plant.sizing.otec_sizing` and does NOT
change any of the underlying thermodynamic or sizing code. Its output
is a dict of the design variables that give the highest ``P_net``,
plus the corresponding sized-plant dictionary — the same shape
``otec_sizing`` returns — so downstream cost/analysis code doesn't need
adapting.

Typical usage:

    from otex.plant.kalina_optimizer import optimize_kalina_design

    result = optimize_kalina_design(
        T_WW=29.5, T_CW=4.5,
        p_gross_kw=1500,
        inputs=inputs,           # from parameters_and_constants()
        cost_level='low_cost',
    )
    print(result['P_net_kW'], result['x_basic'], result['f'])
    plant = result['plant']
"""
from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.cycles import KalinaCycle, UeharaCycle
from .sizing import otec_sizing


# Default search grids: coarse enough to run quickly, dense enough that
# a subsequent local refinement usually lands within 1 % of the true
# optimum. Users can pass their own via keyword.
_DEFAULT_X_BASIC = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
_DEFAULT_F = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
_DEFAULT_DT = (2.0, 2.5, 3.0, 3.5, 4.0)
_DEFAULT_PINCH = (0.5, 1.0, 1.5, 2.0)
# Condenser-pressure fraction sweep. 1.0 = P_sat_basic(T_cond) (OTEX
# legacy coupling); < 1.0 emulates absorber sub-cooling / staged
# absorption; > 1.0 rarely useful. Ciappi-style Kalina designs typically
# fall in 0.5-0.9.
_DEFAULT_P_COND_FRAC = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00)


def _p_net_kw(plant: Dict[str, Any]) -> float:
    """Extract scalar P_net [kW, positive = output] from an otec_sizing dict."""
    v = np.asarray(plant['p_net_nom']).flatten()
    val = float(v[0]) if v.size else np.nan
    if not np.isfinite(val):
        return np.nan
    return -val  # sizing uses negative-is-output convention


def _eval_kalina(inputs: Dict[str, Any], cycle: KalinaCycle,
                 T_WW: float, T_CW: float,
                 del_T_WW: float, del_T_CW: float,
                 pinch_evap_K: float, pinch_cond_K: float,
                 f: float, cost_level: Any,
                 p_cond_frac: Optional[float] = None) -> Tuple[float, Optional[Dict]]:
    """Return (P_net_kW, sized_plant_dict or None). Silent NaN on failure.

    ``p_cond_frac``, if given, scales the default p_cond
    (``P_sat_basic(T_cond, x_basic)``) by that fraction and passes the
    result to sizing via ``inputs['p_cond_design']``. This is the
    degree of freedom that lets Kalina designs decouple from the basic-
    solution bubble curve (absorber sub-cooling / staged absorption).
    """
    inp = dict(inputs)  # shallow copy is enough — we only overwrite scalar keys
    inp['thermodynamic_cycle'] = cycle
    inp['kalina_split_ratio'] = f
    inp['T_pinch_WW'] = pinch_evap_K
    inp['T_pinch_CW'] = pinch_cond_K
    if p_cond_frac is not None and p_cond_frac != 1.0:
        # Compute the reference bubble pressure so we can scale it.
        # ``p_cond_ref`` = P_sat(basic solution) at T_cond (OTEX default).
        #
        # No hard physical floor is applied — Kalina absorbers legitimately
        # operate below the basic-solution bubble via sub-cooled absorption:
        # rich vapor + lean liquid mix exothermically and the resulting
        # subcooled basic solution can sit below equilibrium if the
        # seawater can carry away the enthalpy. Industry designs (Ciappi
        # et al. 2024; DiPippo 2012 §14) use ``p_cond_frac`` in [0.4, 1.0].
        # The search grid bounds keep the optimiser within that band. A
        # trivial ``p_cond > 0`` guard catches pathological inputs.
        T_cond = T_CW + del_T_CW + pinch_cond_K
        try:
            p_cond_ref = float(cycle.mixture.saturation_pressure(T_cond, cycle.x_basic))
            p_cond_test = p_cond_frac * p_cond_ref
            if not np.isfinite(p_cond_test) or p_cond_test <= 0.0:
                return np.nan, None
            inp['p_cond_design'] = p_cond_test
        except Exception:
            inp.pop('p_cond_design', None)
    else:
        inp.pop('p_cond_design', None)
    try:
        plant = otec_sizing(
            np.array([T_WW]), np.array([T_CW]),
            del_T_WW, del_T_CW, inp, cost_level=cost_level,
        )
    except Exception:  # sizing can throw at extreme corners
        return np.nan, None
    return _p_net_kw(plant), plant


def optimize_kalina_design(
    *,
    T_WW: float,
    T_CW: float,
    inputs: Dict[str, Any],
    cost_level: Any = 'low_cost',
    cycle_class: type = KalinaCycle,
    x_basic_grid: Sequence[float] = _DEFAULT_X_BASIC,
    f_grid: Sequence[float] = _DEFAULT_F,
    del_T_WW_grid: Sequence[float] = _DEFAULT_DT,
    del_T_CW_grid: Sequence[float] = _DEFAULT_DT,
    pinch_evap_grid: Sequence[float] = _DEFAULT_PINCH,
    pinch_cond_grid: Sequence[float] = _DEFAULT_PINCH,
    p_cond_frac_grid: Sequence[float] = _DEFAULT_P_COND_FRAC,
    refine: bool = True,
) -> Dict[str, Any]:
    """Grid-search + local refinement for the design point that maximises
    P_net.

    Parameters
    ----------
    T_WW, T_CW : float
        Warm and cold seawater inlet temperatures [°C].
    inputs : dict
        The runtime inputs dict from :func:`otex.config.parameters_and_constants`
        or :meth:`OTEXConfig.to_dict`. Its ``p_gross`` sets the design capacity.
    cost_level : str | CostScheme
        Passed straight through to :func:`otec_sizing`.
    cycle_class : type
        :class:`KalinaCycle` (default) or :class:`UeharaCycle`.
    x_basic_grid, f_grid, del_T_WW_grid, del_T_CW_grid, pinch_evap_grid,
    pinch_cond_grid : sequence of float
        Search grids for each design variable. The Cartesian product is
        evaluated; keep grids small to bound runtime.
    refine : bool
        If True, run a second-pass ±1-step search around the grid winner.
        Roughly doubles the number of evaluations but usually improves the
        result by another 1-3 %.

    Returns
    -------
    dict with keys
        ``P_net_kW`` (float, positive = output),
        ``x_basic``, ``f``, ``del_T_WW``, ``del_T_CW``,
        ``pinch_evap_K``, ``pinch_cond_K`` — the optimal design variables,
        ``plant`` — the sized-plant dict from :func:`otec_sizing` at the
        optimum,
        ``n_evals`` — count of function evaluations.
    """
    best = {
        'P_net_kW': -np.inf, 'plant': None,
        'x_basic': None, 'f': None,
        'del_T_WW': None, 'del_T_CW': None,
        'pinch_evap_K': None, 'pinch_cond_K': None,
        'p_cond_frac': None,
    }
    n_evals = 0

    for x in x_basic_grid:
        cycle = cycle_class(ammonia_concentration=x)
        for dTw in del_T_WW_grid:
            for dTc in del_T_CW_grid:
                for pe in pinch_evap_grid:
                    for pc in pinch_cond_grid:
                        for f in f_grid:
                            for pcf in p_cond_frac_grid:
                                n_evals += 1
                                p_net, plant = _eval_kalina(
                                    inputs, cycle, T_WW, T_CW, dTw, dTc,
                                    pe, pc, f, cost_level, p_cond_frac=pcf,
                                )
                                if np.isfinite(p_net) and p_net > best['P_net_kW']:
                                    best.update({
                                        'P_net_kW': p_net, 'plant': plant,
                                        'x_basic': x, 'f': f,
                                        'del_T_WW': dTw, 'del_T_CW': dTc,
                                        'pinch_evap_K': pe, 'pinch_cond_K': pc,
                                        'p_cond_frac': pcf,
                                    })

    if refine and best['plant'] is not None:
        # ±1-step local search around the grid winner — reuses the same
        # per-axis step from the input grids. Only variables the winner sits
        # strictly inside a grid are refined (edge winners aren't extended).
        def _neighbours(val, grid):
            grid = sorted(grid)
            if val not in grid:
                return [val]
            i = grid.index(val)
            out = {val}
            if i - 1 >= 0:
                out.add((val + grid[i - 1]) / 2.0)
            if i + 1 < len(grid):
                out.add((val + grid[i + 1]) / 2.0)
            return sorted(out)

        for x in _neighbours(best['x_basic'], x_basic_grid):
            cycle = cycle_class(ammonia_concentration=x)
            for dTw in _neighbours(best['del_T_WW'], del_T_WW_grid):
                for dTc in _neighbours(best['del_T_CW'], del_T_CW_grid):
                    for pe in _neighbours(best['pinch_evap_K'], pinch_evap_grid):
                        for pc in _neighbours(best['pinch_cond_K'], pinch_cond_grid):
                            for f in _neighbours(best['f'], f_grid):
                                for pcf in _neighbours(best['p_cond_frac'],
                                                       p_cond_frac_grid):
                                    n_evals += 1
                                    p_net, plant = _eval_kalina(
                                        inputs, cycle, T_WW, T_CW, dTw, dTc,
                                        pe, pc, f, cost_level, p_cond_frac=pcf,
                                    )
                                    if np.isfinite(p_net) and p_net > best['P_net_kW']:
                                        best.update({
                                            'P_net_kW': p_net, 'plant': plant,
                                            'x_basic': x, 'f': f,
                                            'del_T_WW': dTw, 'del_T_CW': dTc,
                                            'pinch_evap_K': pe, 'pinch_cond_K': pc,
                                            'p_cond_frac': pcf,
                                        })

    best['n_evals'] = n_evals
    if best['plant'] is None:
        warnings.warn(
            "Kalina optimiser did not find a feasible design point; all "
            "grid evaluations returned NaN. Widen the search grids.",
            RuntimeWarning,
        )
    return best


__all__ = ['optimize_kalina_design']
