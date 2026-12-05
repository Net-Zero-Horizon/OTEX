# -*- coding: utf-8 -*-
"""
Uncertain OTEC plant parameters: nominal values and probability distributions.
"""

from dataclasses import dataclass, field
from typing import List, Literal, Tuple, Optional
import numpy as np
from scipy import stats

from ..core.cycles import RankineHybridCycle


@dataclass
class UncertainParameter:
    """
    An uncertain parameter and its distribution.

    Attributes:
        name: Key in the inputs dict, or one of the aliases
            'turbine_isentropic_efficiency', 'pump_isentropic_efficiency'
            and 'discount_rate' (which also updates 'crf')
        nominal: Nominal value; the mode of a triangular distribution
        distribution: 'uniform', 'normal' or 'triangular'
        bounds: For uniform/triangular: (min, max); for normal: (mean, std)
        category: Group used in exported tables
    """
    name: str
    nominal: float
    distribution: Literal['uniform', 'normal', 'triangular'] = 'uniform'
    bounds: Tuple[float, float] = (0.0, 1.0)
    category: Literal['thermodynamic', 'economic', 'efficiency'] = 'thermodynamic'

    def __post_init__(self):
        """Raise ValueError if the bounds do not fit the distribution."""
        if self.distribution == 'uniform':
            if self.bounds[0] >= self.bounds[1]:
                raise ValueError(
                    f"Parameter '{self.name}': uniform bounds must satisfy min < max"
                )
        elif self.distribution == 'normal':
            if self.bounds[1] <= 0:
                raise ValueError(
                    f"Parameter '{self.name}': normal distribution requires positive std"
                )
        elif self.distribution == 'triangular':
            if self.bounds[0] >= self.bounds[1]:
                raise ValueError(
                    f"Parameter '{self.name}': triangular bounds must satisfy min < max"
                )

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        Draw n random samples; ``rng`` defaults to an unseeded generator.
        """
        if rng is None:
            rng = np.random.default_rng()

        if self.distribution == 'uniform':
            return rng.uniform(self.bounds[0], self.bounds[1], n)
        elif self.distribution == 'normal':
            mean, std = self.bounds
            return rng.normal(mean, std, n)
        elif self.distribution == 'triangular':
            left, right = self.bounds
            mode = self.nominal
            mode = np.clip(mode, left, right)
            return rng.triangular(left, mode, right, n)
        else:
            raise ValueError(f"Unknown distribution: {self.distribution}")

    def ppf(self, q: np.ndarray) -> np.ndarray:
        """
        Inverse CDF at quantiles ``q`` in [0, 1], for Latin Hypercube Sampling.
        """
        if self.distribution == 'uniform':
            return stats.uniform.ppf(
                q, loc=self.bounds[0], scale=self.bounds[1] - self.bounds[0]
            )
        elif self.distribution == 'normal':
            mean, std = self.bounds
            return stats.norm.ppf(q, loc=mean, scale=std)
        elif self.distribution == 'triangular':
            left, right = self.bounds
            mode = np.clip(self.nominal, left, right)
            c = (mode - left) / (right - left) if right != left else 0.5
            return stats.triang.ppf(q, c, loc=left, scale=right - left)
        else:
            raise ValueError(f"Unknown distribution: {self.distribution}")


def get_default_parameters(cycle_type: str = 'rankine_closed',
                           installation_type: str = 'offshore') -> List[UncertainParameter]:
    """
    Default uncertain parameters: efficiencies, heat-exchanger U and seawater
    loss, cost factors and discount rate. The flash cycles ('rankine_open',
    'rankine_hybrid') add the vacuum-system power, the steam-condenser U and
    the price of their fresh water; onshore plants the intake works.

    The heat-exchanger and vacuum ranges span the measurements in
    docs/validation.md, with OTEX's default as the mode.
    """
    parameters = [
        # Efficiencies: normal, centred on nominal
        UncertainParameter(
            name='turbine_isentropic_efficiency',
            nominal=0.82,
            distribution='normal',
            bounds=(0.82, 0.041),  # mean=0.82, std=0.041 (~5%)
            category='efficiency'
        ),
        UncertainParameter(
            name='pump_isentropic_efficiency',
            nominal=0.80,
            distribution='normal',
            bounds=(0.80, 0.04),  # mean=0.80, std=0.04 (~5%)
            category='efficiency'
        ),

        # Seawater units at their design velocity: OTEC-1 shell-and-tube
        # (low U, K_L about 10) to the best Saga plate at 1 m/s (U 5.6, K_L 128),
        # Makai's thin-foil condenser reaching 4.2.
        UncertainParameter(
            name='U_evap',
            nominal=4.5,
            distribution='triangular',
            bounds=(2.8, 5.6),
            category='thermodynamic'
        ),
        UncertainParameter(
            name='U_cond',
            nominal=3.5,
            distribution='triangular',
            bounds=(1.8, 4.2),
            category='thermodynamic'
        ),
        UncertainParameter(
            name='K_L',
            nominal=30.0,
            distribution='triangular',
            bounds=(10.0, 130.0),
            category='thermodynamic'
        ),

        # CAPEX cost factors (uniform, skewed upward)
        UncertainParameter(
            name='capex_turbine_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.5),
            category='economic'
        ),
        UncertainParameter(
            name='capex_HX_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.5),
            category='economic'
        ),
        UncertainParameter(
            name='capex_pump_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.5),
            category='economic'
        ),
        UncertainParameter(
            name='capex_structure_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.5),
            category='economic'
        ),

        # OPEX factor (uniform, smaller range)
        UncertainParameter(
            name='opex_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.2),
            category='economic'
        ),

        # Discount rate (uniform, wide range)
        UncertainParameter(
            name='discount_rate',
            nominal=0.10,
            distribution='uniform',
            bounds=(0.05, 0.15),
            category='economic'
        ),
    ]
    # Vacuum system up to the 17 % of the gross power the NELHA plant drew with
    # direct-contact condensation, 3.4 times OTEX's default; the hybrid's per
    # kg/s of warm water over the same span.
    if cycle_type == 'rankine_open':
        parameters.append(UncertainParameter(
            name='vacuum_pump_factor',
            nominal=0.05,
            distribution='triangular',
            bounds=(0.035, 0.17),
            category='thermodynamic'
        ))
    if cycle_type == 'rankine_hybrid':
        per_flow = RankineHybridCycle.vacuum_power_per_flow
        parameters.append(UncertainParameter(
            name='vacuum_power_per_flow',
            nominal=per_flow,
            distribution='triangular',
            bounds=(0.7*per_flow, 3.4*per_flow),
            category='thermodynamic'
        ))
    if cycle_type in ('rankine_open', 'rankine_hybrid'):
        # Steam surface condensers of Vega (2023, App. 6 section 6); reverse
        # osmosis at 0.5 USD/m3 for the largest plants to 1.5 for 2000-6000
        # m3/day (Vega 2023).
        parameters.append(UncertainParameter(
            name='U_steam_cond',
            nominal=2.0,
            distribution='triangular',
            bounds=(1.4, 2.2),
            category='thermodynamic'
        ))
        parameters.append(UncertainParameter(
            name='water_price',
            nominal=0.5,
            distribution='uniform',
            bounds=(0.5, 1.5),
            category='economic'
        ))
    if installation_type == 'onshore':
        # A building of 0.05-0.2 of the floating platform. The intake works
        # from a cliff site without Kumejima's reef crossing and pipe
        # protection (a quarter of its cold-water intake works) upward.
        for parameter in parameters:
            if parameter.name == 'capex_structure_factor':
                parameter.bounds = (0.5, 2.0)
        parameters.append(UncertainParameter(
            name='capex_intake_factor',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.25, 1.5),
            category='economic'
        ))
    return parameters


@dataclass
class UncertaintyConfig:
    """
    Configuration for uncertainty analysis.

    Attributes:
        parameters: Uncertain parameters (default: get_default_parameters())
        n_samples: Number of Monte Carlo samples
        seed: Random seed
        parallel: Use a process pool
        n_workers: Number of parallel workers (None = one per CPU)
    """
    parameters: List[UncertainParameter] = field(default_factory=get_default_parameters)
    n_samples: int = 1000
    seed: int = 42
    parallel: bool = True
    n_workers: Optional[int] = None

    @property
    def n_params(self) -> int:
        """Number of uncertain parameters."""
        return len(self.parameters)

    @property
    def parameter_names(self) -> List[str]:
        """List of parameter names."""
        return [p.name for p in self.parameters]
