# -*- coding: utf-8 -*-
"""
Sensitivity analysis for OTEC plants.

- Sobol indices (global, variance-based), with SALib's Saltelli sampling
- Tornado analysis (local, one at a time)
"""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm

from .distributions import UncertaintyConfig, get_default_parameters
from .uncertainty import _run_model


@dataclass
class SobolResults:
    """
    Results from Sobol sensitivity analysis.

    Attributes:
        S1: First-order sensitivity indices
        ST: Total-order sensitivity indices
        S1_conf: SALib confidence intervals for S1
        ST_conf: SALib confidence intervals for ST
        parameter_names: Names of parameters
        output_name: Output variable analysed
    """
    S1: np.ndarray
    ST: np.ndarray
    S1_conf: np.ndarray = field(default_factory=lambda: np.array([]))
    ST_conf: np.ndarray = field(default_factory=lambda: np.array([]))
    parameter_names: List[str] = field(default_factory=list)
    output_name: str = 'lcoe'

    def get_ranking(self, index: str = 'ST') -> List[Tuple[str, float]]:
        """
        (parameter_name, index) pairs sorted by absolute value, largest first.

        Args:
            index: 'S1' for first-order, anything else for total-order
        """
        indices = self.S1 if index == 'S1' else self.ST
        ranking = sorted(
            zip(self.parameter_names, indices),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        return ranking

    def to_dict(self) -> Dict:
        """Indices by parameter name, both rankings and the output name."""
        return {
            'S1': dict(zip(self.parameter_names, self.S1)),
            'ST': dict(zip(self.parameter_names, self.ST)),
            'ranking_ST': self.get_ranking('ST'),
            'ranking_S1': self.get_ranking('S1'),
            'output': self.output_name
        }

    def to_dataframe(self, config=None):
        """
        The indices as a DataFrame; see :func:`otex.analysis.export.make_sobol_df`.

        Parameters
        ----------
        config : UncertaintyConfig, optional
            Supplies the parameter categories.
        """
        from .export import make_sobol_df
        return make_sobol_df(self, config=config)


@dataclass
class TornadoResults:
    """
    Results from Tornado diagram analysis.

    Attributes:
        parameter_names: Names of parameters
        low_values: Output with the parameter at its low value
        high_values: Output with the parameter at its high value
        baseline: Output with all parameters at nominal
        swings: high_values - low_values (computed if not given)
        output_name: Output variable analysed
    """
    parameter_names: List[str]
    low_values: np.ndarray
    high_values: np.ndarray
    baseline: float
    swings: np.ndarray = field(default_factory=lambda: np.array([]))
    output_name: str = 'lcoe'

    def __post_init__(self):
        if len(self.swings) == 0:
            self.swings = self.high_values - self.low_values

    def get_ranking(self) -> List[Tuple[str, float]]:
        """
        (parameter_name, swing) pairs sorted by absolute swing, largest first.
        """
        ranking = sorted(
            zip(self.parameter_names, self.swings),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        return ranking

    def to_dict(self) -> Dict:
        """All fields as plain lists, plus the ranking."""
        return {
            'parameter_names': self.parameter_names,
            'low_values': self.low_values.tolist(),
            'high_values': self.high_values.tolist(),
            'baseline': self.baseline,
            'swings': self.swings.tolist(),
            'ranking': self.get_ranking(),
            'output': self.output_name
        }

    def to_dataframe(self, config=None):
        """
        The results as a DataFrame; see :func:`otex.analysis.export.make_tornado_df`.

        Parameters
        ----------
        config : UncertaintyConfig, optional
            Supplies the parameter categories, nominals and bounds.
        """
        from .export import make_tornado_df
        return make_tornado_df(self, config=config)


def _run_model_args(args: tuple) -> Dict[str, float]:
    """:func:`_run_model` on one tuple of arguments, for process pools."""
    return _run_model(*args)


class SobolAnalysis:
    """
    Global sensitivity analysis with Sobol indices (needs SALib).

    Example:
        >>> from otex.analysis import SobolAnalysis
        >>> sobol = SobolAnalysis(T_WW=28.0, T_CW=5.0, n_samples=512)
        >>> results = sobol.run(output='lcoe')
        >>> for name, val in results.get_ranking()[:5]:
        ...     print(f"{name}: ST={val:.3f}")
    """

    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        n_samples: int = 1024,
        calc_second_order: bool = False,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost',
        cycle_type: str = 'rankine_closed',
        fluid_type: str = 'ammonia',
        installation_type: str = 'offshore',
        use_coolprop: bool = True,
    ):
        """
        ``n_samples`` is the Saltelli base sample N: the model runs
        N * (n_params + 2) times, or N * (2 * n_params + 2) with
        ``calc_second_order``.
        """
        self.T_WW = T_WW
        self.T_CW = T_CW
        self.n_samples = n_samples
        self.calc_second_order = calc_second_order
        self.config = config or UncertaintyConfig(parameters=get_default_parameters(cycle_type, installation_type))
        self.p_gross = p_gross
        self.cost_level = cost_level
        self.cycle_type = cycle_type
        self.fluid_type = fluid_type
        self.installation_type = installation_type
        self.use_coolprop = use_coolprop

    def run(self, output: str = 'lcoe', show_progress: bool = True) -> SobolResults:
        """
        Run Sobol sensitivity analysis.

        Args:
            output: 'lcoe', 'net_power', 'capex' or 'opex'

        Raises:
            ImportError: SALib is not installed.
        """
        try:
            from SALib.sample import sobol as sobol_sample
            from SALib.analyze import sobol
        except ImportError:
            raise ImportError(
                "SALib is required for Sobol analysis. "
                "Install with: pip install SALib"
            )

        # The indices are computed on a uniform sample of the unit cube; each
        # column maps to its parameter through the inverse CDF, as in the
        # Monte Carlo sampling.
        params = self.config.parameters
        problem = {
            'num_vars': len(params),
            'names': [p.name for p in params],
            'bounds': [[0.0, 1.0]] * len(params),
        }
        unit = sobol_sample.sample(problem, self.n_samples,
                                   calc_second_order=self.calc_second_order,
                                   seed=self.config.seed)
        param_values = np.column_stack([p.ppf(unit[:, i]) for i, p in enumerate(params)])

        n_runs = param_values.shape[0]
        args_list = [
            (self.T_WW, self.T_CW, dict(zip(problem['names'], values)),
             self.p_gross, self.cost_level, self.cycle_type, self.fluid_type,
             self.installation_type, self.use_coolprop)
            for values in param_values
        ]

        # A run takes up to a few seconds with Kalina and Uehara.
        if self.config.parallel and n_runs > 10:
            workers = self.config.n_workers or os.cpu_count() or 1
            with ProcessPoolExecutor(max_workers=workers) as executor:
                chunk = max(1, n_runs // (4 * workers))
                results = executor.map(_run_model_args, args_list, chunksize=chunk)
                if show_progress:
                    results = tqdm(results, total=n_runs, desc=f"Sobol ({output})")
                Y = np.array([result[output] for result in results], dtype=float)
        else:
            iterator = args_list
            if show_progress:
                iterator = tqdm(iterator, desc=f"Sobol ({output})")
            Y = np.array([_run_model_args(args)[output] for args in iterator], dtype=float)

        # SALib needs every run, so failed ones take the mean of the rest.
        valid_mask = ~np.isnan(Y)
        if not np.all(valid_mask):
            Y[~valid_mask] = np.nanmean(Y)

        Si = sobol.analyze(
            problem, Y,
            calc_second_order=self.calc_second_order,
            print_to_console=False
        )

        return SobolResults(
            S1=np.array(Si['S1']),
            ST=np.array(Si['ST']),
            S1_conf=np.array(Si.get('S1_conf', [])),
            ST_conf=np.array(Si.get('ST_conf', [])),
            parameter_names=problem['names'],
            output_name=output
        )


class TornadoAnalysis:
    """
    One-at-a-time sensitivity analysis for tornado diagrams.

    Varies each parameter alone, with the others at nominal.

    Example:
        >>> from otex.analysis import TornadoAnalysis
        >>> tornado = TornadoAnalysis(T_WW=28.0, T_CW=5.0, variation_pct=10.0)
        >>> results = tornado.run(output='lcoe')
        >>> for name, swing in results.get_ranking()[:5]:
        ...     print(f"{name}: swing={swing:.2f}")
    """

    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        variation_pct: float = 10.0,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost',
        cycle_type: str = 'rankine_closed',
        fluid_type: str = 'ammonia',
        installation_type: str = 'offshore',
        use_coolprop: bool = True,
    ):
        """
        ``variation_pct`` applies only to ``run(use_bounds=False)``.
        """
        self.cycle_type = cycle_type
        self.fluid_type = fluid_type
        self.installation_type = installation_type
        self.use_coolprop = use_coolprop
        self.T_WW = T_WW
        self.T_CW = T_CW
        self.variation_pct = variation_pct
        self.config = config or UncertaintyConfig(parameters=get_default_parameters(cycle_type, installation_type))
        self.p_gross = p_gross
        self.cost_level = cost_level

    def _get_parameter_bounds(self, param) -> Tuple[float, float]:
        """Low and high values: the bounds, or mean ± 2 std for a normal."""
        if param.distribution == 'uniform':
            return param.bounds[0], param.bounds[1]
        elif param.distribution == 'normal':
            mean, std = param.bounds
            return mean - 2*std, mean + 2*std
        else:
            return param.bounds[0], param.bounds[1]

    def run(
        self,
        output: str = 'lcoe',
        use_bounds: bool = True,
        show_progress: bool = True
    ) -> TornadoResults:
        """
        Run tornado analysis.

        Args:
            output: 'lcoe', 'net_power', 'capex' or 'opex'
            use_bounds: If False, use nominal ± variation_pct %
        """
        params = self.config.parameters
        n_params = len(params)
        param_names = [p.name for p in params]

        nominal_overrides = {p.name: p.nominal for p in params}
        baseline_result = _run_model(
            self.T_WW, self.T_CW, nominal_overrides,
            self.p_gross, self.cost_level,
            self.cycle_type, self.fluid_type,
            self.installation_type, self.use_coolprop,
        )
        baseline = baseline_result[output]

        low_values = np.zeros(n_params)
        high_values = np.zeros(n_params)

        iterator = enumerate(params)
        if show_progress:
            iterator = tqdm(list(iterator), desc=f"Tornado ({output})")

        for i, param in iterator:
            if use_bounds:
                low_val, high_val = self._get_parameter_bounds(param)
            else:
                pct = self.variation_pct / 100.0
                low_val = param.nominal * (1 - pct)
                high_val = param.nominal * (1 + pct)

            overrides = nominal_overrides.copy()
            overrides[param.name] = low_val
            result_low = _run_model(
                self.T_WW, self.T_CW, overrides,
                self.p_gross, self.cost_level,
                self.cycle_type, self.fluid_type,
                self.installation_type, self.use_coolprop,
            )
            low_values[i] = result_low[output]

            overrides[param.name] = high_val
            result_high = _run_model(
                self.T_WW, self.T_CW, overrides,
                self.p_gross, self.cost_level,
                self.cycle_type, self.fluid_type,
                self.installation_type, self.use_coolprop,
            )
            high_values[i] = result_high[output]

        return TornadoResults(
            parameter_names=param_names,
            low_values=low_values,
            high_values=high_values,
            baseline=baseline,
            output_name=output
        )
