# -*- coding: utf-8 -*-
"""
Monte Carlo uncertainty analysis for OTEC plants.

Propagates parameter uncertainty through the sizing and cost models with
Latin Hypercube Sampling.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import qmc, skew, kurtosis
from tqdm import tqdm

from .distributions import UncertaintyConfig, get_default_parameters


@dataclass
class UncertaintyResults:
    """
    Results from Monte Carlo uncertainty analysis; NaN marks a failed run.

    Attributes:
        samples: Parameter samples, shape (n_samples, n_params)
        lcoe: LCOE [ct/kWh], shape (n_samples,)
        net_power: Net power [kW], negative for output, shape (n_samples,)
        capex: Total CAPEX [USD], shape (n_samples,)
        opex: Annual OPEX [USD/yr], shape (n_samples,)
        parameter_names: Parameter names, in column order of ``samples``
        config: Configuration used for the analysis
    """
    samples: np.ndarray
    lcoe: np.ndarray
    net_power: np.ndarray
    capex: np.ndarray
    opex: np.ndarray = field(default_factory=lambda: np.array([]))
    parameter_names: List[str] = field(default_factory=list)
    config: Optional[UncertaintyConfig] = None

    def compute_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Summary statistics of each output, ignoring NaN runs.

        Returns:
            ``{output: {f'{output}_mean': ..., f'{output}_p95': ..., ...}}``
        """
        outputs = {
            'lcoe': self.lcoe,
            'net_power': self.net_power,
            'capex': self.capex,
            'opex': self.opex
        }

        stats = {}
        for name, values in outputs.items():
            if len(values) == 0:
                continue

            valid = values[~np.isnan(values)]
            if len(valid) == 0:
                stats[name] = {f'{name}_mean': np.nan}
                continue

            stats[name] = {
                f'{name}_mean': np.mean(valid),
                f'{name}_std': np.std(valid),
                f'{name}_median': np.median(valid),
                f'{name}_min': np.min(valid),
                f'{name}_max': np.max(valid),
                f'{name}_p5': np.percentile(valid, 5),
                f'{name}_p10': np.percentile(valid, 10),
                f'{name}_p25': np.percentile(valid, 25),
                f'{name}_p75': np.percentile(valid, 75),
                f'{name}_p90': np.percentile(valid, 90),
                f'{name}_p95': np.percentile(valid, 95),
                f'{name}_cv': np.std(valid) / np.mean(valid) if np.mean(valid) != 0 else np.nan,
                f'{name}_skewness': float(skew(valid)),
                f'{name}_kurtosis': float(kurtosis(valid)),
                f'{name}_n_valid': len(valid),
                f'{name}_n_invalid': len(values) - len(valid)
            }

        return stats

    def to_dataframe(self):
        """
        One row per run: ``sample_id``, the parameters, ``lcoe``,
        ``net_power``, ``capex``, ``opex`` and ``valid`` (LCOE not NaN).
        """
        from .export import make_samples_df
        return make_samples_df(self)

    def get_confidence_interval(
        self, output: str = 'lcoe', confidence: float = 0.90
    ) -> tuple:
        """
        Central percentile interval of an output, ignoring NaN runs.

        Args:
            output: 'lcoe', 'net_power', 'capex' or 'opex'
            confidence: Fraction of runs inside (0.90 gives P5 to P95)

        Returns:
            (lower, upper)
        """
        values = getattr(self, output)
        valid = values[~np.isnan(values)]

        alpha = (1 - confidence) / 2
        lower = np.percentile(valid, alpha * 100)
        upper = np.percentile(valid, (1 - alpha) * 100)

        return lower, upper


# UncertainParameter names that differ from their inputs key.
_INPUT_KEYS = {
    'turbine_isentropic_efficiency': 'eff_isen_turb',
    'pump_isentropic_efficiency': 'eff_isen_pump',
}
_OUTPUTS = ('lcoe', 'net_power', 'capex', 'opex')


def _run_model(
    T_WW: float,
    T_CW: float,
    param_overrides: Dict[str, float],
    p_gross: float = -100000,
    cost_level: str = 'low_cost',
    cycle_type: str = 'rankine_closed',
    fluid_type: str = 'ammonia',
    installation_type: str = 'offshore',
    use_coolprop: bool = True,
) -> Dict[str, float]:
    """LCOE, net power, CAPEX and OPEX of one plant with some parameters overridden.

    The plant sits 10 km offshore and cools both seawater streams by 3 K.
    ``param_overrides`` maps :class:`UncertainParameter` names to values.
    All NaN if the model raises.
    """
    from otex.config import parameters_and_constants
    from otex.plant.sizing import otec_sizing
    from otex.economics.costs import capex_opex_lcoe, transmission_efficiency

    try:
        inputs = parameters_and_constants(
            p_gross=p_gross, cost_level=cost_level,
            cycle_type=cycle_type, fluid_type=fluid_type,
            installation_type=installation_type,
            use_coolprop=use_coolprop,
        )
        for name, value in param_overrides.items():
            inputs[_INPUT_KEYS.get(name, name)] = value
        if 'discount_rate' in param_overrides:
            r, n = inputs['discount_rate'], inputs['lifetime']
            inputs['crf'] = r * (1 + r)**n / ((1 + r)**n - 1)

        inputs['dist_shore'] = np.array([10.0])
        inputs['eff_trans'] = transmission_efficiency(inputs['dist_shore'],
                                                      inputs.get('threshold_AC_DC', 50.0))

        plant = otec_sizing(np.array([T_WW]), np.array([T_CW]), 3.0, 3.0, inputs, cost_level)
        _, capex, opex, lcoe = capex_opex_lcoe(plant, inputs, cost_level)
        return {
            'lcoe': float(lcoe[0]),
            'net_power': float(plant['p_net_nom'][0]),
            'capex': float(capex[0]),
            'opex': float(opex[0]),
        }
    except Exception:
        return dict.fromkeys(_OUTPUTS, np.nan)


def _run_single_simulation(args: tuple) -> Dict[str, float]:
    """:func:`_run_model` for one sample, for process pools.

    ``args`` is ``(sample_values, param_names, T_WW, T_CW, p_gross,
    cost_level, cycle_type, fluid_type, installation_type, use_coolprop)``.
    """
    values, names, T_WW, T_CW, *model_args = args
    return _run_model(T_WW, T_CW, dict(zip(names, values)), *model_args)


class MonteCarloAnalysis:
    """
    Monte Carlo analysis with Latin Hypercube Sampling for OTEC uncertainty.

    Example:
        >>> from otex.analysis import MonteCarloAnalysis, UncertaintyConfig
        >>> config = UncertaintyConfig(n_samples=1000, seed=42)
        >>> mc = MonteCarloAnalysis(T_WW=28.0, T_CW=5.0, config=config)
        >>> results = mc.run()
        >>> stats = results.compute_statistics()
        >>> print(f"LCOE: {stats['lcoe']['lcoe_mean']:.2f} ct/kWh")
    """

    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost',
        cycle_type: str = 'rankine_closed',
        fluid_type: str = 'ammonia',
        installation_type: str = 'offshore',
        use_coolprop: bool = True,
    ):
        """
        Args:
            T_WW: Warm water temperature (°C)
            T_CW: Cold water temperature (°C)
            config: Uncertainty configuration (defaults if None)
            p_gross: Gross power output (kW, negative)
            cost_level: 'low_cost' or 'high_cost'
            installation_type: 'offshore' or 'onshore'
        """
        self.T_WW = T_WW
        self.T_CW = T_CW
        self.config = config or UncertaintyConfig(parameters=get_default_parameters(cycle_type, installation_type))
        self.p_gross = p_gross
        self.cost_level = cost_level
        self.cycle_type = cycle_type
        self.fluid_type = fluid_type
        self.installation_type = installation_type
        self.use_coolprop = use_coolprop

        self._samples: Optional[np.ndarray] = None

    def _generate_samples(self) -> np.ndarray:
        """
        Latin Hypercube samples, shape (n_samples, n_params).
        """
        n_samples = self.config.n_samples
        n_params = self.config.n_params
        seed = self.config.seed

        sampler = qmc.LatinHypercube(d=n_params, seed=seed)
        unit_samples = sampler.random(n=n_samples)

        # Map the unit hypercube through each parameter's inverse CDF
        samples = np.zeros((n_samples, n_params))
        for i, param in enumerate(self.config.parameters):
            samples[:, i] = param.ppf(unit_samples[:, i])

        return samples

    @property
    def samples(self) -> np.ndarray:
        """LHS samples, generated on first access."""
        if self._samples is None:
            self._samples = self._generate_samples()
        return self._samples

    def run(self, show_progress: bool = True) -> UncertaintyResults:
        """
        Run every sample, in a process pool when ``config.parallel`` is set
        and there are more than 10 samples.
        """
        samples = self.samples
        n_samples = self.config.n_samples
        param_names = self.config.parameter_names

        lcoe = np.zeros(n_samples)
        net_power = np.zeros(n_samples)
        capex = np.zeros(n_samples)
        opex = np.zeros(n_samples)

        args_list = [
            (samples[i], param_names, self.T_WW, self.T_CW,
             self.p_gross, self.cost_level,
             self.cycle_type, self.fluid_type, self.installation_type,
             self.use_coolprop)
            for i in range(n_samples)
        ]

        if self.config.parallel and self.config.n_samples > 10:
            n_workers = self.config.n_workers
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(_run_single_simulation, args): i
                    for i, args in enumerate(args_list)
                }

                iterator = as_completed(futures)
                if show_progress:
                    iterator = tqdm(iterator, total=n_samples, desc="Monte Carlo")

                for future in iterator:
                    i = futures[future]
                    result = future.result()
                    lcoe[i] = result['lcoe']
                    net_power[i] = result['net_power']
                    capex[i] = result['capex']
                    opex[i] = result['opex']
        else:
            iterator = range(n_samples)
            if show_progress:
                iterator = tqdm(iterator, desc="Monte Carlo")

            for i in iterator:
                result = _run_single_simulation(args_list[i])
                lcoe[i] = result['lcoe']
                net_power[i] = result['net_power']
                capex[i] = result['capex']
                opex[i] = result['opex']

        return UncertaintyResults(
            samples=samples,
            lcoe=lcoe,
            net_power=net_power,
            capex=capex,
            opex=opex,
            parameter_names=param_names,
            config=self.config
        )

    def compute_correlations(
        self, results: UncertaintyResults, output: str = 'lcoe'
    ) -> Dict[str, float]:
        """
        Spearman rank correlation of each parameter with ``output``,
        over the runs where it is not NaN.

        Returns:
            ``{parameter_name: rho}``
        """
        from scipy.stats import spearmanr

        output_values = getattr(results, output)
        valid = ~np.isnan(output_values)

        correlations = {}
        for i, name in enumerate(self.config.parameter_names):
            param_values = results.samples[valid, i]
            out_values = output_values[valid]
            corr, _ = spearmanr(param_values, out_values)
            correlations[name] = corr

        return correlations
