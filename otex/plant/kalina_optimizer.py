# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""
Design-point optimizer of the Kalina and Uehara cycles.

For a given seawater condition (T_WW, T_CW) and gross power, search the
composition of the basic solution, the split ratio, the seawater
temperature drops, the pinches and (Uehara) the extraction pressure for
the design with the lowest levelised cost of electricity at the design
point, the cost that :func:`otex.plant.off_design_analysis.on_design_analysis`
minimises over the temperature drops. ``objective='p_net'`` maximises the
net power instead.

The optimiser wraps :func:`otex.plant.sizing.otec_sizing` and
:func:`otex.economics.costs.capex_opex_lcoe`. Its output is a dict of
the winning design variables plus the sized-plant dictionary of that
design, the same shape ``otec_sizing`` returns for one site.

Typical usage:

    from otex.config import parameters_and_constants
    from otex.plant.kalina_optimizer import optimize_kalina_design

    inputs = parameters_and_constants(p_gross=-50000, cycle_type='kalina')
    result = optimize_kalina_design(
        T_WW=28.0, T_CW=5.0,
        inputs=inputs,
        dist_shore=20.0,         # km, for the cable and its cost
        cost_level='low_cost',
    )
    print(result['LCOE'], result['P_net_kW'], result['x_basic'], result['f'])
    plant = result['plant']
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..core.cycles import KalinaCycle, UeharaCycle
from ..economics.costs import capex_opex_lcoe
from .sizing import otec_sizing


# Default search grids: coarse enough to run quickly, dense enough that
# the local refinement usually lands within 1 % of the true optimum. Users
# can pass their own via keyword.
_DEFAULT_X_BASIC = (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98)
_DEFAULT_F = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
# The ranges of ``TemperatureDeltas`` (otex.config), in 1 K steps; the
# refinement adds the 0.5 K midpoints next to the winner.
_DEFAULT_DT_WW = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
_DEFAULT_DT_CW = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
_DEFAULT_PINCH = (0.5, 1.0, 1.5, 2.0)
# Extraction pressure of the Uehara cycle, as a fraction of the way from
# the condenser pressure to the evaporator pressure (ignored for Kalina).
_DEFAULT_EXTRACTION = (0.1, 0.2, 0.3, 0.5)
# Condenser pressure as a multiple of the one the pinch analysis gives
# (the bubble pressure of the solution at the coldest condenser outlet the
# cold seawater allows). Values above 1.0 raise the back pressure and
# leave a larger condenser pinch; below 1.0 the absorber outlet would have
# to be colder than the seawater allows, so those are rejected.
_DEFAULT_P_COND_FRAC = (1.00,)

_OBJECTIVES = ('lcoe', 'p_net')


def _pick(plant: Dict[str, Any], i: int, n: int) -> Dict[str, Any]:
    """The sized plant of design ``i`` out of ``n`` sized together, as one-element arrays."""
    out = {}
    for key, value in plant.items():
        if np.ndim(value) >= 1 and np.shape(value)[0] == n:
            out[key] = np.asarray(value)[i:i + 1].copy()
        else:
            out[key] = value
    return out


def _evaluate(inputs: Dict[str, Any], cycle, T_WW: float, T_CW: float,
              designs: np.ndarray, f: float, extraction: Optional[float],
              p_cond_frac: float, cost_level: Any):
    """Net power [kW, positive], LCOE [ct/kWh] and sized plants of every
    row of ``designs``.

    ``designs`` holds (del_T_WW, del_T_CW, pinch_WW, pinch_CW) per row; they
    are sized in one call. NaN where a design does not deliver net power;
    the LCOE is NaN everywhere when ``inputs`` has no ``dist_shore``.
    """
    inp = dict(inputs)
    inp['thermodynamic_cycle'] = cycle
    inp[cycle._SPLIT_KEY] = f
    if extraction is not None and isinstance(cycle, UeharaCycle):
        inp[UeharaCycle._EXTRACTION_KEY] = extraction
    inp.pop('p_cond_design', None)
    inp.pop('p_evap_design', None)
    n = len(designs)
    dT_WW, dT_CW, pinch_WW, pinch_CW = (designs[:, i] for i in range(4))
    inp['T_pinch_WW'] = pinch_WW
    inp['T_pinch_CW'] = pinch_CW
    T_WW_in, T_CW_in = np.full(n, float(T_WW)), np.full(n, float(T_CW))
    try:
        plant = otec_sizing(T_WW_in, T_CW_in, dT_WW, dT_CW, inp, cost_level=cost_level)
        if p_cond_frac != 1.0:
            inp['p_cond_design'] = p_cond_frac * np.asarray(plant['p_cond_nom'], dtype=float)
            plant = otec_sizing(T_WW_in, T_CW_in, dT_WW, dT_CW, inp, cost_level=cost_level)
    except ValueError:
        return np.full(n, np.nan), np.full(n, np.nan), None
    p_net = -np.ravel(np.asarray(plant['p_net_nom'], dtype=float))
    runs = np.isfinite(p_net) & (p_net > 0)
    lcoe = np.full(n, np.nan)
    if 'dist_shore' in inp and np.any(runs):
        with np.errstate(divide='ignore', invalid='ignore'):
            lcoe = np.broadcast_to(np.ravel(capex_opex_lcoe(plant, inp, cost_level)[3]), (n,))
        lcoe = np.where(runs & np.isfinite(lcoe), lcoe, np.nan)
    return np.where(runs, p_net, np.nan), lcoe, plant


def optimize_kalina_design(
    *,
    T_WW: float,
    T_CW: float,
    inputs: Dict[str, Any],
    dist_shore: Optional[float] = None,
    cost_level: Any = 'low_cost',
    objective: str = 'lcoe',
    cycle_class: type = KalinaCycle,
    x_basic_grid: Sequence[float] = _DEFAULT_X_BASIC,
    f_grid: Sequence[float] = _DEFAULT_F,
    del_T_WW_grid: Sequence[float] = _DEFAULT_DT_WW,
    del_T_CW_grid: Sequence[float] = _DEFAULT_DT_CW,
    pinch_evap_grid: Sequence[float] = _DEFAULT_PINCH,
    pinch_cond_grid: Sequence[float] = _DEFAULT_PINCH,
    p_cond_frac_grid: Sequence[float] = _DEFAULT_P_COND_FRAC,
    extraction_grid: Optional[Sequence[float]] = None,
    refine: bool = True,
) -> Dict[str, Any]:
    """Grid search + local refinement for the design point with the
    lowest LCOE (or the highest net power).

    Parameters
    ----------
    T_WW, T_CW : float
        Warm and cold seawater inlet temperatures [°C].
    inputs : dict
        The runtime inputs dict from :func:`otex.config.parameters_and_constants`
        or :meth:`OTEXConfig.to_dict`. Its ``p_gross`` sets the design
        capacity and its ``eff_trans`` the transmission efficiency.
    dist_shore : float, optional
        Distance to shore [km], which sets the cost of the export cable.
        Defaults to ``inputs['dist_shore']``; one of the two is required
        for ``objective='lcoe'``.
    cost_level : str | CostScheme
        Passed straight through to :func:`otec_sizing` and
        :func:`capex_opex_lcoe`.
    objective : {'lcoe', 'p_net'}
        ``'lcoe'`` (default) picks the design with the lowest LCOE at the
        design point: a smaller pinch or a larger seawater temperature
        drop raises the net power but also the exchanger area or the
        seawater pumping, and only the cost weighs one against the other.
        ``'p_net'`` picks the highest net power at the given gross power,
        whatever its cost; it ends at the largest drops and the smallest
        pinches of the grids.
    cycle_class : type
        :class:`KalinaCycle` (default) or :class:`UeharaCycle`.
    x_basic_grid, f_grid, del_T_WW_grid, del_T_CW_grid, pinch_evap_grid,
    pinch_cond_grid : sequence of float
        Search grids for each design variable. The Cartesian product is
        evaluated; the temperature differences and pinches of one
        composition and split ratio are sized in one vectorised call.
    p_cond_frac_grid : sequence of float
        Condenser pressure as a multiple of the one the pinch analysis
        gives. Defaults to ``(1.0,)``. Every value must be >= 1.0: a lower
        pressure needs an absorber colder than the cold seawater allows, so
        it is rejected with ``ValueError``.
    extraction_grid : sequence of float, optional
        Uehara cycle only: extraction pressures, as fractions of the way
        from the condenser to the evaporator pressure. Defaults to
        ``(0.1, 0.2, 0.3, 0.5)``.
    refine : bool
        If True, run a second pass at the midpoints next to the grid winner.

    Returns
    -------
    dict with keys
        ``objective``,
        ``LCOE`` (float, ct/kWh at the design point; NaN without a
        distance to shore),
        ``P_net_kW`` (float, positive = output),
        ``x_basic``, ``f``, ``del_T_WW``, ``del_T_CW``,
        ``pinch_evap_K``, ``pinch_cond_K``, ``p_cond_frac`` and, for the
        Uehara cycle, ``extraction`` — the optimal design variables,
        ``plant`` — the sized-plant dict from :func:`otec_sizing` at the
        optimum (one-element arrays),
        ``n_evals`` — count of designs sized.
    """
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}, got {objective!r}")
    if dist_shore is None and 'dist_shore' in inputs:
        given = np.ravel(np.asarray(inputs['dist_shore'], dtype=np.float64))
        if given.size != 1:
            raise ValueError(
                f"inputs['dist_shore'] holds {given.size} distances; the optimiser "
                "designs one site: pass dist_shore (km)."
            )
        dist_shore = given[0]
    if dist_shore is not None:
        inputs = {**inputs, 'dist_shore': np.array([float(dist_shore)], dtype=np.float64)}
    elif objective == 'lcoe':
        raise ValueError(
            "objective='lcoe' needs the distance to shore, which sets the cost of "
            "the export cable: pass dist_shore (km) or set inputs['dist_shore']."
        )
    below_bubble = [v for v in p_cond_frac_grid if v < 1.0]
    if below_bubble:
        raise ValueError(
            f"p_cond_frac_grid values must be >= 1.0, got {below_bubble}. "
            "Below the pressure of the pinch analysis the absorber would have "
            "to be colder than the cold seawater allows."
        )
    uehara = issubclass(cycle_class, UeharaCycle)
    if uehara:
        extraction_grid = tuple(_DEFAULT_EXTRACTION if extraction_grid is None else extraction_grid)
    else:
        extraction_grid = (None,)

    best = {
        'objective': objective, 'LCOE': np.nan, 'score': np.inf,
        'P_net_kW': np.nan, 'plant': None,
        'x_basic': None, 'f': None,
        'del_T_WW': None, 'del_T_CW': None,
        'pinch_evap_K': None, 'pinch_cond_K': None,
        'p_cond_frac': None,
    }
    if uehara:
        best['extraction'] = None
    n_evals = 0

    def search(x_values, f_values, phi_values, frac_values, dTw_values, dTc_values,
               pe_values, pc_values):
        nonlocal n_evals
        designs = np.array(list(itertools.product(dTw_values, dTc_values, pe_values, pc_values)),
                           dtype=float)
        for x in x_values:
            cycle = cycle_class(ammonia_concentration=x)
            for f, phi, frac in itertools.product(f_values, phi_values, frac_values):
                n_evals += len(designs)
                p_net, lcoe, plant = _evaluate(inputs, cycle, T_WW, T_CW, designs, f, phi,
                                               frac, cost_level)
                # Lower is better.
                score = lcoe if objective == 'lcoe' else -p_net
                if plant is None or not np.any(np.isfinite(score)):
                    continue
                i = int(np.nanargmin(score))
                if score[i] < best['score']:
                    best.update({
                        'score': float(score[i]), 'LCOE': float(lcoe[i]),
                        'P_net_kW': float(p_net[i]), 'plant': _pick(plant, i, len(designs)),
                        'x_basic': x, 'f': f,
                        'del_T_WW': float(designs[i, 0]), 'del_T_CW': float(designs[i, 1]),
                        'pinch_evap_K': float(designs[i, 2]), 'pinch_cond_K': float(designs[i, 3]),
                        'p_cond_frac': frac,
                    })
                    if uehara:
                        best['extraction'] = phi

    search(x_basic_grid, f_grid, extraction_grid, p_cond_frac_grid,
           del_T_WW_grid, del_T_CW_grid, pinch_evap_grid, pinch_cond_grid)

    if refine and best['plant'] is not None:
        # Midpoints next to the grid winner, for every variable.
        def _neighbours(val, grid):
            grid = sorted(v for v in grid if v is not None)
            if val is None or val not in grid:
                return [val]
            i = grid.index(val)
            out = {val}
            if i - 1 >= 0:
                out.add((val + grid[i - 1]) / 2.0)
            if i + 1 < len(grid):
                out.add((val + grid[i + 1]) / 2.0)
            return sorted(out)

        winner = dict(best)
        search(_neighbours(winner['x_basic'], x_basic_grid),
               _neighbours(winner['f'], f_grid),
               _neighbours(winner.get('extraction'), extraction_grid),
               _neighbours(winner['p_cond_frac'], p_cond_frac_grid),
               _neighbours(winner['del_T_WW'], del_T_WW_grid),
               _neighbours(winner['del_T_CW'], del_T_CW_grid),
               _neighbours(winner['pinch_evap_K'], pinch_evap_grid),
               _neighbours(winner['pinch_cond_K'], pinch_cond_grid))

    best.pop('score')
    best['n_evals'] = n_evals
    if best['plant'] is None:
        warnings.warn(
            "Kalina optimiser did not find a feasible design point; all "
            "grid evaluations returned NaN. Widen the search grids.",
            RuntimeWarning,
        )
    return best


__all__ = ['optimize_kalina_design']
