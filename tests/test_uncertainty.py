# -*- coding: utf-8 -*-
"""
Tests for otex.analysis uncertainty module.
"""

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from otex.analysis.distributions import (
    UncertainParameter,
    UncertaintyConfig,
    get_default_parameters,
)
from otex.analysis.uncertainty import (
    MonteCarloAnalysis,
    UncertaintyResults,
)
from otex.analysis.sensitivity import (
    TornadoAnalysis,
    TornadoResults,
)


class TestUncertainParameter:

    def test_uniform_parameter_creation(self):
        """A uniform parameter keeps its name, nominal, distribution and bounds."""
        param = UncertainParameter(
            name='test_param',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.8, 1.2)
        )
        assert param.name == 'test_param'
        assert param.nominal == 1.0
        assert param.distribution == 'uniform'
        assert param.bounds == (0.8, 1.2)

    def test_normal_parameter_creation(self):
        """A normal parameter keeps its distribution and category."""
        param = UncertainParameter(
            name='efficiency',
            nominal=0.82,
            distribution='normal',
            bounds=(0.82, 0.04),  # mean, std
            category='efficiency'
        )
        assert param.distribution == 'normal'
        assert param.category == 'efficiency'

    def test_uniform_bounds_validation(self):
        """Uniform bounds must have min < max."""
        with pytest.raises(ValueError, match="min < max"):
            UncertainParameter(
                name='bad',
                nominal=1.0,
                distribution='uniform',
                bounds=(1.2, 0.8)  # Invalid: min > max
            )

    def test_normal_std_validation(self):
        """Normal distribution requires positive std."""
        with pytest.raises(ValueError, match="positive std"):
            UncertainParameter(
                name='bad',
                nominal=1.0,
                distribution='normal',
                bounds=(1.0, -0.1)  # Invalid: negative std
            )

    def test_sample_uniform(self):
        """Uniform samples stay within the bounds."""
        param = UncertainParameter(
            name='test',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.5, 1.5)
        )
        rng = np.random.default_rng(42)
        samples = param.sample(1000, rng)

        assert len(samples) == 1000
        assert np.all(samples >= 0.5)
        assert np.all(samples <= 1.5)

    def test_sample_normal(self):
        """Normal samples have the given mean and std."""
        param = UncertainParameter(
            name='test',
            nominal=0.82,
            distribution='normal',
            bounds=(0.82, 0.04)
        )
        rng = np.random.default_rng(42)
        samples = param.sample(10000, rng)

        assert abs(np.mean(samples) - 0.82) < 0.01
        assert abs(np.std(samples) - 0.04) < 0.005

    def test_ppf_uniform(self):
        """The uniform ppf maps quantiles linearly onto the bounds."""
        param = UncertainParameter(
            name='test',
            nominal=1.0,
            distribution='uniform',
            bounds=(0.0, 2.0)
        )
        quantiles = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        values = param.ppf(quantiles)

        np.testing.assert_array_almost_equal(
            values, [0.0, 0.5, 1.0, 1.5, 2.0]
        )

    def test_ppf_normal(self):
        """The normal ppf of 0.5 is the mean."""
        param = UncertainParameter(
            name='test',
            nominal=0.0,
            distribution='normal',
            bounds=(0.0, 1.0)  # mean=0, std=1
        )
        # Median of standard normal is 0
        assert abs(param.ppf(np.array([0.5]))[0]) < 1e-10


class TestUncertaintyConfig:

    def test_default_config(self):
        """Defaults: 1000 samples, seed 42, parallel, default parameters."""
        config = UncertaintyConfig()
        assert config.n_samples == 1000
        assert config.seed == 42
        assert config.parallel is True
        assert len(config.parameters) > 0

    def test_n_params_property(self):
        """n_params counts the parameters."""
        config = UncertaintyConfig()
        assert config.n_params == len(config.parameters)

    def test_parameter_names_property(self):
        """parameter_names is a list of strings."""
        config = UncertaintyConfig()
        names = config.parameter_names
        assert isinstance(names, list)
        assert all(isinstance(n, str) for n in names)

    def test_custom_parameters(self):
        """Custom parameters and sample count are kept."""
        params = [
            UncertainParameter('p1', 1.0, 'uniform', (0.5, 1.5)),
            UncertainParameter('p2', 2.0, 'uniform', (1.0, 3.0)),
        ]
        config = UncertaintyConfig(parameters=params, n_samples=500)

        assert config.n_params == 2
        assert config.n_samples == 500
        assert config.parameter_names == ['p1', 'p2']


class TestDefaultParameters:

    def test_default_parameters_exist(self):
        """The default parameter set is not empty."""
        params = get_default_parameters()
        assert len(params) > 0

    def test_default_parameters_names(self):
        """The default set includes the main efficiencies, U values and discount rate."""
        params = get_default_parameters()
        names = [p.name for p in params]

        expected = [
            'turbine_isentropic_efficiency',
            'pump_isentropic_efficiency',
            'U_evap',
            'U_cond',
            'K_L',
            'discount_rate',
        ]
        for exp in expected:
            assert exp in names, f"Missing parameter: {exp}"

    def test_vacuum_only_for_flash_cycles(self):
        """The vacuum system, steam condenser and water price are uncertain only where there are some."""
        closed = [p.name for p in get_default_parameters()]
        for name in ('vacuum_pump_factor', 'vacuum_power_per_flow', 'U_steam_cond', 'water_price'):
            assert name not in closed
        assert 'vacuum_pump_factor' in [p.name for p in get_default_parameters('rankine_open')]
        assert 'vacuum_power_per_flow' in [p.name for p in get_default_parameters('rankine_hybrid')]
        for cycle in ('rankine_open', 'rankine_hybrid'):
            names = [p.name for p in get_default_parameters(cycle)]
            assert 'U_steam_cond' in names and 'water_price' in names

    def test_intake_works_only_onshore(self):
        assert 'capex_intake_factor' not in [p.name for p in get_default_parameters()]
        onshore = {p.name: p for p in get_default_parameters('rankine_closed', 'onshore')}
        assert 'capex_intake_factor' in onshore
        assert onshore['capex_structure_factor'].bounds == (0.5, 2.0)
        assert {p.name: p for p in get_default_parameters()}['capex_structure_factor'].bounds == (0.8, 1.5)

    def test_default_parameters_categories(self):
        """Every default parameter has a known category."""
        params = get_default_parameters()
        valid_categories = {'thermodynamic', 'economic', 'efficiency'}

        for p in params:
            assert p.category in valid_categories


class TestMonteCarloAnalysis:

    def test_initialization(self):
        """MonteCarloAnalysis keeps its temperatures and config."""
        config = UncertaintyConfig(n_samples=10)
        mc = MonteCarloAnalysis(
            T_WW=28.0,
            T_CW=5.0,
            config=config
        )
        assert mc.T_WW == 28.0
        assert mc.T_CW == 5.0
        assert mc.config.n_samples == 10

    def test_lhs_sampling(self):
        """LHS samples have shape (n_samples, n_params)."""
        config = UncertaintyConfig(n_samples=100, seed=42)
        mc = MonteCarloAnalysis(T_WW=28.0, T_CW=5.0, config=config)

        samples = mc.samples
        assert samples.shape == (100, config.n_params)

    def test_lhs_reproducibility(self):
        """The same seed gives the same LHS samples."""
        config = UncertaintyConfig(n_samples=50, seed=123)

        mc1 = MonteCarloAnalysis(T_WW=28.0, T_CW=5.0, config=config)
        mc2 = MonteCarloAnalysis(T_WW=28.0, T_CW=5.0, config=config)

        np.testing.assert_array_equal(mc1.samples, mc2.samples)

    def test_lhs_coverage(self):
        """LHS samples cover the whole range."""
        params = [
            UncertainParameter('p1', 0.5, 'uniform', (0.0, 1.0)),
        ]
        config = UncertaintyConfig(parameters=params, n_samples=100, seed=42)
        mc = MonteCarloAnalysis(T_WW=28.0, T_CW=5.0, config=config)

        samples = mc.samples[:, 0]

        # Each tenth of the range holds at least 5 of the 100 samples.
        hist, _ = np.histogram(samples, bins=10, range=(0, 1))
        assert np.all(hist >= 5), "LHS should provide good coverage"

    @pytest.mark.slow
    def test_run_small_sample(self):
        """A five-sample run returns one result per sample."""
        config = UncertaintyConfig(n_samples=5, seed=42, parallel=False)
        mc = MonteCarloAnalysis(
            T_WW=28.0,
            T_CW=5.0,
            config=config,
            p_gross=-136000,
            cost_level='low_cost'
        )

        results = mc.run(show_progress=False)

        assert isinstance(results, UncertaintyResults)
        assert len(results.lcoe) == 5
        assert len(results.net_power) == 5
        assert len(results.capex) == 5


class TestUncertaintyResults:

    def test_compute_statistics(self):
        """compute_statistics reports mean, std, p5 and p95 of the LCOE."""
        results = UncertaintyResults(
            samples=np.random.randn(100, 3),
            lcoe=np.random.uniform(10, 20, 100),
            net_power=np.random.uniform(-100000, -50000, 100),
            capex=np.random.uniform(1e8, 2e8, 100),
            opex=np.random.uniform(1e6, 2e6, 100),
            parameter_names=['p1', 'p2', 'p3']
        )

        stats = results.compute_statistics()

        assert 'lcoe' in stats
        assert 'lcoe_mean' in stats['lcoe']
        assert 'lcoe_std' in stats['lcoe']
        assert 'lcoe_p5' in stats['lcoe']
        assert 'lcoe_p95' in stats['lcoe']

    def test_compute_statistics_with_nan(self):
        """NaN results count as invalid."""
        lcoe = np.array([10.0, 15.0, np.nan, 20.0, 12.0])
        results = UncertaintyResults(
            samples=np.zeros((5, 1)),
            lcoe=lcoe,
            net_power=np.zeros(5),
            capex=np.zeros(5),
            parameter_names=['p1']
        )

        stats = results.compute_statistics()
        assert stats['lcoe']['lcoe_n_valid'] == 4
        assert stats['lcoe']['lcoe_n_invalid'] == 1

    def test_get_confidence_interval(self):
        """The 90 % interval brackets the mean."""
        np.random.seed(42)
        lcoe = np.random.normal(15, 2, 1000)
        results = UncertaintyResults(
            samples=np.zeros((1000, 1)),
            lcoe=lcoe,
            net_power=np.zeros(1000),
            capex=np.zeros(1000),
            parameter_names=['p1']
        )

        low, high = results.get_confidence_interval('lcoe', confidence=0.90)
        assert low < 15 < high
        assert high - low < 10  # about 6.6 for N(15, 2)


class TestTornadoAnalysis:

    def test_initialization(self):
        """TornadoAnalysis keeps its temperatures and defaults to a 10 % variation."""
        tornado = TornadoAnalysis(T_WW=28.0, T_CW=5.0)
        assert tornado.T_WW == 28.0
        assert tornado.T_CW == 5.0
        assert tornado.variation_pct == 10.0

    @pytest.mark.slow
    def test_run_tornado(self):
        """A one-parameter tornado run returns one swing."""
        params = [
            UncertainParameter('discount_rate', 0.10, 'uniform', (0.05, 0.15)),
        ]
        config = UncertaintyConfig(parameters=params)

        tornado = TornadoAnalysis(
            T_WW=28.0,
            T_CW=5.0,
            config=config,
            p_gross=-136000,
            cost_level='low_cost'
        )

        results = tornado.run(output='lcoe', show_progress=False)

        assert isinstance(results, TornadoResults)
        assert len(results.parameter_names) == 1
        assert results.baseline > 0
        assert len(results.swings) == 1


class TestTornadoResults:

    def test_swing_calculation(self):
        """The swing is high minus low."""
        results = TornadoResults(
            parameter_names=['p1', 'p2'],
            low_values=np.array([10.0, 12.0]),
            high_values=np.array([20.0, 18.0]),
            baseline=15.0
        )

        np.testing.assert_array_equal(results.swings, [10.0, 6.0])

    def test_get_ranking(self):
        """Parameters rank by swing, largest first."""
        results = TornadoResults(
            parameter_names=['p1', 'p2', 'p3'],
            low_values=np.array([10.0, 14.0, 5.0]),
            high_values=np.array([20.0, 16.0, 25.0]),
            baseline=15.0
        )

        ranking = results.get_ranking()
        # p3 has swing 20, p1 has swing 10, p2 has swing 2
        assert ranking[0][0] == 'p3'
        assert ranking[1][0] == 'p1'
        assert ranking[2][0] == 'p2'

    def test_to_dict(self):
        """to_dict carries baseline, ranking and output name."""
        results = TornadoResults(
            parameter_names=['p1'],
            low_values=np.array([10.0]),
            high_values=np.array([20.0]),
            baseline=15.0,
            output_name='lcoe'
        )

        d = results.to_dict()
        assert 'baseline' in d
        assert 'ranking' in d
        assert d['output'] == 'lcoe'


class TestVisualization:
    """Plots build without errors."""

    def test_plot_histogram_creation(self):
        """plot_histogram returns an axis."""
        from otex.analysis.visualization import plot_histogram

        results = UncertaintyResults(
            samples=np.zeros((100, 1)),
            lcoe=np.random.uniform(10, 20, 100),
            net_power=np.zeros(100),
            capex=np.zeros(100),
            parameter_names=['p1']
        )

        ax = plot_histogram(results, output='lcoe')
        assert ax is not None
        plt.close('all')

    def test_plot_tornado_creation(self):
        """plot_tornado returns an axis."""
        from otex.analysis.visualization import plot_tornado

        results = TornadoResults(
            parameter_names=['p1', 'p2', 'p3'],
            low_values=np.array([10.0, 12.0, 8.0]),
            high_values=np.array([20.0, 18.0, 22.0]),
            baseline=15.0
        )

        ax = plot_tornado(results)
        assert ax is not None
        plt.close('all')

    def test_plot_cumulative_distribution(self):
        """plot_cumulative_distribution returns an axis."""
        from otex.analysis.visualization import plot_cumulative_distribution

        results = UncertaintyResults(
            samples=np.zeros((100, 1)),
            lcoe=np.random.uniform(10, 20, 100),
            net_power=np.zeros(100),
            capex=np.zeros(100),
            parameter_names=['p1']
        )

        ax = plot_cumulative_distribution(results, output='lcoe')
        assert ax is not None
        plt.close('all')


# Tests that run SobolAnalysis skip without SALib.
class TestSobolAnalysis:

    @pytest.fixture
    def check_salib(self):
        """Skip without SALib."""
        pytest.importorskip("SALib")

    def test_initialization(self, check_salib):
        """SobolAnalysis keeps its temperature and sample count."""
        from otex.analysis.sensitivity import SobolAnalysis

        sobol = SobolAnalysis(T_WW=28.0, T_CW=5.0, n_samples=64)
        assert sobol.T_WW == 28.0
        assert sobol.n_samples == 64

    def test_parallel_run_matches_sequential(self, check_salib):
        """A process pool gives the same indices as a sequential run."""
        from otex.analysis.sensitivity import SobolAnalysis

        params = [
            UncertainParameter('capex_turbine_factor', 1.0, 'uniform', (0.8, 1.5), 'economic'),
            UncertainParameter('discount_rate', 0.10, 'uniform', (0.05, 0.15), 'economic'),
        ]
        indices = []
        for parallel in (False, True):
            config = UncertaintyConfig(parameters=params, parallel=parallel, n_workers=2)
            sobol = SobolAnalysis(T_WW=28.0, T_CW=5.0, n_samples=8, config=config,
                                  use_coolprop=False)
            indices.append(sobol.run(show_progress=False).ST)
        np.testing.assert_allclose(indices[1], indices[0], rtol=1e-12)
        assert np.all(np.isfinite(indices[0]))

    def test_samples_follow_the_parameter_distributions(self, check_salib, monkeypatch):
        """A normal parameter keeps its standard deviation, as in Monte Carlo."""
        from otex.analysis import sensitivity
        seen = []

        def fake_model(T_WW, T_CW, overrides, *args):
            seen.append(overrides['eff'])
            return {'lcoe': overrides['eff'] + overrides['f']}

        monkeypatch.setattr(sensitivity, '_run_model', fake_model)
        params = [UncertainParameter('eff', 0.82, 'normal', (0.82, 0.04)),
                  UncertainParameter('f', 1.0, 'uniform', (0.8, 1.5))]
        config = UncertaintyConfig(parameters=params, parallel=False)
        sensitivity.SobolAnalysis(28.0, 5.0, n_samples=1024, config=config).run(show_progress=False)
        assert np.std(seen) == pytest.approx(0.04, rel=0.05)

    def test_sobol_results_ranking(self):
        """SobolResults ranks by ST, largest first."""
        from otex.analysis.sensitivity import SobolResults

        results = SobolResults(
            S1=np.array([0.1, 0.3, 0.2]),
            ST=np.array([0.15, 0.4, 0.25]),
            parameter_names=['p1', 'p2', 'p3']
        )

        ranking = results.get_ranking('ST')
        assert ranking[0][0] == 'p2'
        assert ranking[1][0] == 'p3'
        assert ranking[2][0] == 'p1'


class TestExportModule:
    """Export of results to data frames and files."""

    @pytest.fixture
    def mc_results(self):
        """Minimal UncertaintyResults for export tests."""
        rng = np.random.default_rng(0)
        n, p = 50, 3
        samples = rng.uniform(0.8, 1.2, (n, p))
        lcoe = 10 + rng.normal(0, 2, n)
        lcoe[5] = np.nan   # simulate one invalid run

        params = [
            UncertainParameter('capex_turbine_factor', 1.0, 'uniform', (0.8, 1.5), 'economic'),
            UncertainParameter('discount_rate',         0.10, 'uniform', (0.05, 0.15), 'economic'),
            UncertainParameter('U_evap',                4.5,  'uniform', (4.05, 4.95), 'thermodynamic'),
        ]
        config = UncertaintyConfig(parameters=params, n_samples=n, seed=0)

        return UncertaintyResults(
            samples=samples,
            lcoe=lcoe,
            net_power=rng.uniform(-120000, -100000, n),
            capex=rng.uniform(4e8, 6e8, n),
            opex=rng.uniform(1.2e7, 1.8e7, n),
            parameter_names=[p.name for p in params],
            config=config,
        )

    @pytest.fixture
    def tornado_results(self):
        """Minimal TornadoResults for export tests."""
        from otex.analysis.sensitivity import TornadoResults
        return TornadoResults(
            parameter_names=['discount_rate', 'capex_turbine_factor'],
            low_values=np.array([8.0, 11.0]),
            high_values=np.array([18.0, 14.0]),
            baseline=12.5,
            output_name='lcoe',
        )

    @pytest.fixture
    def sobol_results(self):
        """Minimal SobolResults for export tests."""
        from otex.analysis.sensitivity import SobolResults
        return SobolResults(
            S1=np.array([0.30, 0.15, 0.05]),
            ST=np.array([0.35, 0.20, 0.08]),
            S1_conf=np.array([0.02, 0.01, 0.005]),
            ST_conf=np.array([0.03, 0.02, 0.008]),
            parameter_names=['discount_rate', 'capex_turbine_factor', 'U_evap'],
            output_name='lcoe',
        )

    def test_samples_df_shape(self, mc_results):
        from otex.analysis.export import make_samples_df
        df = make_samples_df(mc_results)
        assert df.shape[0] == 50
        # columns: sample_id + 3 params + lcoe + net_power + capex + opex + valid
        assert df.shape[1] == 1 + 3 + 5

    def test_samples_df_columns(self, mc_results):
        from otex.analysis.export import make_samples_df
        df = make_samples_df(mc_results)
        assert 'sample_id' in df.columns
        assert 'lcoe' in df.columns
        assert 'valid' in df.columns
        assert 'capex_turbine_factor' in df.columns

    def test_samples_df_valid_column(self, mc_results):
        from otex.analysis.export import make_samples_df
        df = make_samples_df(mc_results)
        # One NaN was injected at index 5
        assert df['valid'].sum() == 49
        assert not df.loc[5, 'valid']

    def test_statistics_df_outputs(self, mc_results):
        from otex.analysis.export import make_statistics_df
        df = make_statistics_df(mc_results)
        assert set(['lcoe', 'net_power', 'capex', 'opex']).issubset(set(df['output']))

    def test_statistics_df_has_skewness(self, mc_results):
        from otex.analysis.export import make_statistics_df
        df = make_statistics_df(mc_results)
        assert 'skewness' in df.columns
        assert 'kurtosis' in df.columns

    def test_statistics_df_has_p10_p90(self, mc_results):
        from otex.analysis.export import make_statistics_df
        df = make_statistics_df(mc_results)
        assert 'p10' in df.columns
        assert 'p90' in df.columns

    def test_statistics_df_n_valid(self, mc_results):
        from otex.analysis.export import make_statistics_df
        df = make_statistics_df(mc_results)
        lcoe_row = df[df['output'] == 'lcoe'].iloc[0]
        assert lcoe_row['n_valid'] == 49
        assert lcoe_row['n_invalid'] == 1

    def test_correlations_df_shape(self, mc_results):
        from otex.analysis.export import make_correlations_df
        df = make_correlations_df(mc_results)
        assert len(df) == 3  # one row per parameter

    def test_correlations_df_has_rho_columns(self, mc_results):
        from otex.analysis.export import make_correlations_df
        df = make_correlations_df(mc_results)
        assert 'lcoe_rho' in df.columns
        assert 'lcoe_pvalue' in df.columns
        assert 'net_power_rho' in df.columns

    def test_correlations_df_rho_range(self, mc_results):
        from otex.analysis.export import make_correlations_df
        df = make_correlations_df(mc_results)
        rho = df['lcoe_rho'].dropna()
        assert (rho.abs() <= 1.0).all()

    def test_correlations_df_has_rank(self, mc_results):
        from otex.analysis.export import make_correlations_df
        df = make_correlations_df(mc_results)
        assert 'lcoe_rank' in df.columns
        assert df['lcoe_rank'].min() == 1

    def test_parameters_df(self, mc_results):
        from otex.analysis.export import make_parameters_df
        df = make_parameters_df(mc_results.config)
        assert len(df) == 3
        assert 'nominal' in df.columns
        assert 'distribution' in df.columns
        assert 'category' in df.columns

    def test_tornado_df_shape(self, tornado_results, mc_results):
        from otex.analysis.export import make_tornado_df
        df = make_tornado_df(tornado_results, config=mc_results.config)
        assert len(df) == 2

    def test_tornado_df_rank(self, tornado_results):
        from otex.analysis.export import make_tornado_df
        df = make_tornado_df(tornado_results)
        assert df.iloc[0]['rank'] == 1
        # discount_rate has swing 10, capex_turbine_factor has swing 3
        assert df.iloc[0]['parameter'] == 'discount_rate'

    def test_tornado_df_swing_pct(self, tornado_results):
        from otex.analysis.export import make_tornado_df
        df = make_tornado_df(tornado_results)
        assert 'swing_pct' in df.columns
        pct = df.iloc[0]['swing_pct']
        expected = (18.0 - 8.0) / abs(12.5) * 100
        assert abs(pct - expected) < 0.01

    def test_sobol_df_shape(self, sobol_results):
        from otex.analysis.export import make_sobol_df
        df = make_sobol_df(sobol_results)
        assert len(df) == 3

    def test_sobol_df_ranked_by_ST(self, sobol_results):
        from otex.analysis.export import make_sobol_df
        df = make_sobol_df(sobol_results)
        assert df.iloc[0]['ST_rank'] == 1
        assert df.iloc[0]['parameter'] == 'discount_rate'

    def test_sobol_df_interactions(self, sobol_results):
        from otex.analysis.export import make_sobol_df
        df = make_sobol_df(sobol_results)
        for _, row in df.iterrows():
            assert row['interactions'] == pytest.approx(row['ST'] - row['S1'])

    def test_uncertainty_results_to_dataframe(self, mc_results):
        df = mc_results.to_dataframe()
        assert hasattr(df, 'columns')
        assert 'lcoe' in df.columns

    def test_tornado_results_to_dataframe(self, tornado_results, mc_results):
        df = tornado_results.to_dataframe(config=mc_results.config)
        assert 'swing_abs' in df.columns

    def test_sobol_results_to_dataframe(self, sobol_results, mc_results):
        df = sobol_results.to_dataframe(config=mc_results.config)
        assert 'ST' in df.columns

    def test_compute_statistics_extended(self, mc_results):
        stats = mc_results.compute_statistics()
        assert 'lcoe_skewness' in stats['lcoe']
        assert 'lcoe_kurtosis' in stats['lcoe']
        assert 'lcoe_p10' in stats['lcoe']
        assert 'lcoe_p90' in stats['lcoe']

    def test_export_analysis_creates_files(self, mc_results, tornado_results, sobol_results, tmp_path):
        from otex.analysis.export import export_analysis
        export_analysis(
            output_dir=tmp_path,
            mc_results=mc_results,
            tornado_results=tornado_results,
            sobol_results=sobol_results,
            metadata={'T_WW': 28.0, 'T_CW': 5.0},
        )
        expected = ['metadata.json', 'samples.csv', 'statistics.csv',
                    'correlations.csv', 'parameters.csv', 'tornado.csv', 'sobol.csv']
        for fname in expected:
            assert (tmp_path / fname).exists(), f"Missing: {fname}"

    def test_export_analysis_samples_csv_readable(self, mc_results, tmp_path):
        import pandas as pd
        from otex.analysis.export import export_analysis
        export_analysis(tmp_path, mc_results=mc_results)
        df = pd.read_csv(tmp_path / 'samples.csv')
        assert len(df) == 50
        assert 'lcoe' in df.columns

    def test_export_analysis_metadata_json(self, mc_results, tmp_path):
        import json
        from otex.analysis.export import export_analysis
        export_analysis(tmp_path, mc_results=mc_results, metadata={'T_WW': 28.0})
        with open(tmp_path / 'metadata.json') as f:
            meta = json.load(f)
        assert meta['T_WW'] == 28.0
        assert 'monte_carlo' in meta
        assert 'timestamp' in meta

    def test_export_analysis_raises_without_results(self, tmp_path):
        from otex.analysis.export import export_analysis
        with pytest.raises(ValueError, match='At least one'):
            export_analysis(tmp_path)
