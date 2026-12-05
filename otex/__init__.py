# -*- coding: utf-8 -*-
"""
OTEX - Ocean Thermal Energy eXchange
A Python library for OTEC plant design, simulation, and analysis.

Main modules:
- otex.core: Thermodynamic cycles, working fluids, and mixture properties
- otex.plant: Plant sizing, operation, and component modeling
- otex.economics: Costs and LCOE
- otex.optimization: Per-site design optimisation
- otex.analysis: Uncertainty and sensitivity analysis
- otex.data: Oceanographic data (CMEMS, HYCOM) and site catalogues
- otex.config: Configuration
"""

def _read_version():
    """Version of the running OTEX, read from the package metadata.

    ``pyproject.toml`` is the only place a release sets it; an uninstalled
    source tree reads it from there, and anything else gives "0+unknown".
    """
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("otex")
    except PackageNotFoundError:
        pass
    import re
    from pathlib import Path
    try:
        text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return "0+unknown"
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match and re.search(r'^name\s*=\s*"otex"', text, re.MULTILINE):
        return match.group(1)
    return "0+unknown"


__version__ = _read_version()
__author__ = "OTEX Development Team"

from .config import OTEXConfig, get_default_config

from .core import (
    ThermodynamicCycle,
    RankineClosedCycle,
    RankineOpenCycle,
    RankineHybridCycle,
    KalinaCycle,
    UeharaCycle,
    get_thermodynamic_cycle,
    WorkingFluid,
    CoolPropFluid,
    PolynomialAmmonia,
    get_working_fluid,
    AmmoniaWaterMixture,
)
from .plant import (
    otec_sizing,
    otec_operation,
    enthalpies_entropies,
)
from .economics import (
    capex_opex_lcoe,
    lcoe_time_series,
    CostScheme,
    LOW_COST,
    HIGH_COST,
    get_cost_scheme,
)

__all__ = [
    # Version
    "__version__",
    # Config
    "OTEXConfig",
    "get_default_config",
    # Core - Cycles
    "ThermodynamicCycle",
    "RankineClosedCycle",
    "RankineOpenCycle",
    "RankineHybridCycle",
    "KalinaCycle",
    "UeharaCycle",
    "get_thermodynamic_cycle",
    # Core - Fluids
    "WorkingFluid",
    "CoolPropFluid",
    "PolynomialAmmonia",
    "get_working_fluid",
    # Core - Mixtures
    "AmmoniaWaterMixture",
    # Plant
    "otec_sizing",
    "otec_operation",
    "enthalpies_entropies",
    # Economics
    "capex_opex_lcoe",
    "lcoe_time_series",
    "CostScheme",
    "LOW_COST",
    "HIGH_COST",
    "get_cost_scheme",
    # Regional
    "run_regional_analysis",
]


def __getattr__(name):
    """Import ``run_regional_analysis`` on first use: it needs copernicusmarine."""
    if name == "run_regional_analysis":
        from .regional import run_regional_analysis
        return run_regional_analysis
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
