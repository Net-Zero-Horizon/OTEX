# -*- coding: utf-8 -*-
"""Per-site design optimisation.

Minimises LCOE from the forward pipeline (``otec_sizing`` +
``capex_opex_lcoe``) plus quadratic penalties on physical and technical
constraint violations, over four continuous design variables. Cycle
type, working fluid and installation type are fixed by the user; to
compare them, run the optimisation once per configuration.

Public API:

* :class:`DesignVector`: the four continuous decision variables.
* :class:`SiteContext`: site temperatures and ``inputs`` template.
* :func:`evaluate`: ``x -> DesignResult``, without side effects.
* :func:`optimize_site`: local NLP solve for a single site.
* :func:`run_regional_optimization`: every site in a region.
"""

from .design_vector import DesignVector, DEFAULT_BOUNDS, Bounds
from .evaluator import SiteContext, DesignResult, evaluate
from .constraints import ConstraintResult, evaluate_constraints, CONSTRAINT_NAMES
from .objective import build_objective, DEFAULT_PENALTY_WEIGHTS
from .user_constraints import UserConstraints, evaluate_user_constraints
from .optimize import (
    OptimizationResult,
    optimize_site,
    run_regional_optimization,
)

__all__ = [
    'DesignVector',
    'DEFAULT_BOUNDS',
    'Bounds',
    'SiteContext',
    'DesignResult',
    'evaluate',
    'ConstraintResult',
    'evaluate_constraints',
    'CONSTRAINT_NAMES',
    'UserConstraints',
    'evaluate_user_constraints',
    'build_objective',
    'DEFAULT_PENALTY_WEIGHTS',
    'OptimizationResult',
    'optimize_site',
    'run_regional_optimization',
]
