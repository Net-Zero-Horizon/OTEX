# API Reference

Complete documentation of OTEX public API.

## Module Overview

| Module | Description |
|--------|-------------|
| [`otex.config`](#otexconfig) | Configuration management |
| [`otex.core`](#otexcore) | Thermodynamic cycles and fluids |
| [`otex.plant`](#otexplant) | Plant sizing and operation |
| [`otex.economics`](#otexeconomics) | Cost analysis and LCOE |
| [`otex.analysis`](#otexanalysis) | Uncertainty and sensitivity |
| [`otex.data`](#otexdata) | Data loading and processing |
| [`otex.data.siting`](#otexdatasiting) | Protected areas, shipping lanes, and natural hazards |

---

## otex.config

Configuration management for OTEX analyses.

### `parameters_and_constants`

```python
def parameters_and_constants(
    p_gross: float = -100000,
    cost_level: Union[str, CostScheme] = 'low_cost',
    data: str = 'CMEMS',
    fluid_type: str = 'ammonia',
    cycle_type: str = 'rankine_closed',
    use_coolprop: bool = True,
    optimize_depth: bool = False,
    year: Optional[int] = None,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
) -> Dict[str, Any]
```

Create configuration dictionary for OTEC analysis.

**Parameters:**
- `p_gross`: Gross power output in kW (negative = output)
- `cost_level`: `'low_cost'`, `'high_cost'`, or a [`CostScheme`](#costscheme) object
- `data`: Data source (`'CMEMS'` or `'HYCOM'`)
- `fluid_type`: Working fluid (`'ammonia'`, `'r134a'`, etc.)
- `cycle_type`: Thermodynamic cycle type
- `use_coolprop`: Use CoolProp for fluid properties
- `optimize_depth`: Optimize cold water intake depth
- `year`: Single calendar year (deprecated since 0.2.0; emits
  `DeprecationWarning`). Use `year_start`/`year_end`.
- `year_start`: First simulated calendar year, inclusive (default 2020).
- `year_end`: Last simulated calendar year, inclusive (default
  `year_start`). Set `year_end > year_start` for multi-year simulations.

**Returns:**
- Dictionary with all configuration parameters. Multi-year extras
  exposed in the dict: `year_start`, `year_end`, `years`, `n_years`,
  `hours_total`, `year_label` (e.g. `'2020-2023'`),
  `degradation_config`, `opex_escalation_config`.

**Example:**
```python
from otex.config import parameters_and_constants

# Built-in scheme
inputs = parameters_and_constants(
    p_gross=-50000,
    cost_level='low_cost',
    cycle_type='rankine_closed'
)

# Custom scheme
from otex.economics import LOW_COST
from dataclasses import replace

my_scheme = replace(LOW_COST, turbine_coeff=400, opex_fraction=0.04)
inputs = parameters_and_constants(p_gross=-50000, cost_level=my_scheme)
```

### `OTEXConfig`

Dataclass-based configuration (modern API):

```python
from otex.config import OTEXConfig, get_default_config

config = get_default_config()
config.plant.gross_power = -50000
config.economics.discount_rate = 0.08

inputs = config.to_legacy_dict()
```

---

## otex.core

Thermodynamic cycles and working fluids.

### Cycles

Available cycles:
- `RankineClosedCycle` - Closed-loop Rankine with organic fluid
- `RankineOpenCycle` - Flash evaporation of seawater; the condensate is fresh water
- `RankineHybridCycle` - Closed cycle, then a flash desalination stage without
  turbine on the seawater it leaves (`otex.plant.flash`)

The open and hybrid plants report their fresh water, `m_water_nom` at design
and `m_water` in operation [kg/s]; the LCOE credits it at
`Economics.water_price` [USD/m³].
- `KalinaCycle` - Ammonia-water mixture (separator, regenerator, absorber)
- `UeharaCycle` - Kalina loop with vapour extracted between two turbine
  stages into a feed heater

```python
from otex.core import get_thermodynamic_cycle, get_working_fluid

# Closed cycles need a working fluid
cycle = get_thermodynamic_cycle('rankine_closed', working_fluid=get_working_fluid('ammonia'))
cycle = get_thermodynamic_cycle('kalina', ammonia_concentration=0.95)  # the default
```

Kalina and Uehara states follow the numbering of Uehara et al. (1998):
2 condenser outlet, 5 separator, 6 rich vapour, 7 lean liquid, 10
turbine outlet; Uehara adds 11 (first-stage outlet, at the extraction
pressure), 13 and 15 (feed heater). A mixture boils and condenses over a
temperature range, so the plant sizes both heat exchangers along the
temperature profiles of the two streams (`otex.plant.heat_exchangers`)
and `cycle.glide_design(...)` finds the warmest separator and the coldest
condenser outlet that keep the pinch everywhere along them.

Design parameters (keys of the inputs dict). The default split ratio
and extraction pressure, with 95 % ammonia, come within 1.5 % of the
lowest LCOE over composition and split ratio at warm water of 22-30 °C
and cold water of 4.5-6.5 °C:

| Key | Default | Meaning |
|-----|---------|---------|
| `kalina_split_ratio` / `uehara_split_ratio` | 0.70 | Fraction of the basic solution boiled off in the separator |
| `kalina_regen_approach_K` / `uehara_regen_approach_K` | 5.0 | Temperature difference at the cold end of the regenerator [K] |
| `uehara_extraction_pressure_fraction` | 0.25 | Extraction pressure, as a fraction of the way from the condenser to the evaporator pressure |
| `uehara_extraction_ratio` | None | Extracted vapour per kg of basic solution; by default the most the feed heater can condense (saturated liquid out) |
| `p_evap_design` / `p_cond_design` | None | Fix a pressure [bar] instead; a pinch below the target raises `ValueError` |

`otex.plant.kalina_optimizer.optimize_kalina_design` searches composition,
split ratio, temperature drops, pinches and (Uehara) extraction pressure
for the lowest LCOE at the design point of one site. It needs the
distance to shore (`dist_shore=` in km, or `inputs['dist_shore']`), which
sets the cable cost; `objective='p_net'` maximises the net power instead,
whatever the cost.

### Working Fluids

```python
from otex.core import get_working_fluid

# With CoolProp (recommended)
fluid = get_working_fluid('ammonia', use_coolprop=True)

# Without CoolProp (polynomial correlations)
fluid = get_working_fluid('ammonia', use_coolprop=False)
```

Available fluids: `'ammonia'`, `'r134a'`, `'r245fa'`, `'propane'`, `'isobutane'`

---

## otex.plant

Plant sizing and operation.

### `otec_sizing`

```python
def otec_sizing(
    T_WW_in: np.ndarray,
    T_CW_in: np.ndarray,
    del_T_WW: float,
    del_T_CW: float,
    inputs: Dict,
    cost_level: Union[str, CostScheme]
) -> Dict[str, np.ndarray]
```

Size OTEC plant components for given conditions.

**Parameters:**
- `T_WW_in`: Warm water inlet temperature(s) in °C
- `T_CW_in`: Cold water inlet temperature(s) in °C
- `del_T_WW`: Temperature drop in warm water (°C)
- `del_T_CW`: Temperature rise in cold water (°C)
- `inputs`: Configuration dictionary. `inputs['p_gross']` must be negative
  (a positive or zero value raises `ValueError`). `inputs['eff_trans']` is
  applied to the net power here, so set it **before** sizing; it defaults
  to `1.0` (net power at the plant terminals)
- `cost_level`: `'low_cost'`, `'high_cost'`, or a `CostScheme` object

Temperatures may be arrays of any shape, lists, or scalars; array outputs
have the shape of the temperature arrays.

**Returns:**
- Dictionary with plant parameters:
  - `p_net_nom`: Net power output (kW)
  - `p_gross_nom`: Gross power output (kW)
  - `A_evap`: Evaporator area (m²)
  - `A_cond`: Condenser area (m²)
  - `m_WW_nom`: Warm water flow rate (kg/s)
  - `m_CW_nom`: Cold water flow rate (kg/s)
  - And many more...

**Example:**
```python
import numpy as np
from otex.config import parameters_and_constants
from otex.plant.sizing import otec_sizing

inputs = parameters_and_constants(p_gross=-50000)
inputs['dist_shore'] = np.array([20.0])  # km, used by capex_opex_lcoe
inputs['eff_trans'] = 0.977              # set before sizing
plant = otec_sizing(
    np.array([28.0]),
    np.array([5.0]),
    3.0, 3.0,
    inputs, 'low_cost'
)
print(f"Net power: {-plant['p_net_nom'][0]/1000:.1f} MW")
```

---

## otex.economics

Cost analysis and LCOE calculation.

### `CostScheme`

```python
@dataclass
class CostScheme:
    # Turbine [$/kW]:   coeff * (ref_power / -p_gross) ** exp
    turbine_coeff: float = 328.0
    turbine_ref_power: float = 136000.0
    turbine_exp: float = 0.16

    # Heat exchangers [$/m²]: coeff * (ref_power / -p_gross) ** exp
    hx_coeff: float = 226.0
    hx_ref_power: float = 80000.0
    hx_exp: float = 0.16

    # Seawater pumps [$/kW]: coeff * (ref_power / p_pump_total) ** exp
    pump_coeff: float = 1674.0
    pump_ref_power: float = 5600.0
    pump_exp: float = 0.38

    # Pipes [$/kg of pipe mass]
    pipes_coeff: float = 9.0

    # Structure [$/kW]: coeff * (ref_power / -p_gross) ** exp
    structure_coeff: float = 4465.0
    structure_ref_power: float = 28100.0
    structure_exp: float = 0.35

    # Deployment [$/kW]
    deploy_coeff: float = 650.0

    # Controls & management [$/kW]: coeff * (ref_power / -p_gross) ** exp
    controls_coeff: float = 3113.0
    controls_ref_power: float = 3960.0
    controls_exp: float = 0.70

    # Contingency and OPEX (fractions)
    capex_extra_fraction: float = 0.05   # fraction of CAPEX subtotal
    opex_fraction: float = 0.03          # annual fraction of total CAPEX

    # Pipe material density [kg/m³]
    pipe_density: float = 960.0          # HDPE by default (960); FRP = 1016
```

Parametric cost scheme for OTEC plant economic analysis. All monetary values are in USD (2021).

Two built-in instances are provided as module-level constants:

| Constant | Description |
|----------|-------------|
| `LOW_COST` | Optimistic scenario — defaults shown above |
| `HIGH_COST` | Conservative scenario — higher coefficients, FRP pipes, 20% contingency |

**Creating a custom scheme:**

```python
from otex.economics import CostScheme, LOW_COST, HIGH_COST
from dataclasses import replace

# From scratch — only override what you need (all fields have defaults)
my_scheme = CostScheme(
    turbine_coeff=400,
    opex_fraction=0.04,
    pipe_density=1000.0,
)

# Derived from an existing scheme — modify specific parameters
optimistic = replace(LOW_COST, turbine_coeff=280, capex_extra_fraction=0.03)
pessimistic = replace(HIGH_COST, capex_extra_fraction=0.25)
```

A `CostScheme` holds cost coefficients only. The discount rate, lifetime and
availability belong to `Economics`:
`OTEXConfig(economics=Economics(cost_level=pessimistic, discount_rate=0.12))`.

**Using a custom scheme anywhere `cost_level` is accepted:**

```python
from otex.config import OTEXConfig, Economics, parameters_and_constants
from otex.economics import capex_opex_lcoe

# `plant` and `inputs` come from the otec_sizing example above, where
# dist_shore and eff_trans were set before sizing.
costs, capex, opex, lcoe = capex_opex_lcoe(plant, inputs, cost_level=my_scheme)

config = OTEXConfig(economics=Economics(cost_level=my_scheme))

custom_inputs = parameters_and_constants(cost_level=my_scheme)
```

### `get_cost_scheme`

```python
def get_cost_scheme(cost_level: Union[str, CostScheme]) -> CostScheme
```

Resolve a string identifier or `CostScheme` to a `CostScheme` instance.
Raises `ValueError` if the string is not a recognised built-in name.

### Multi-year NPV LCOE *(0.2.0)*

#### `lcoe_npv`

```python
def lcoe_npv(
    otec_plant_nom: Dict,
    inputs: Dict,
    p_net_by_year: np.ndarray,
    years: Sequence[int],
) -> np.ndarray
```

Levelized cost of energy via per-year discounted cashflow. Replaces the
single-rate CRF formula when `n_years > 1`. Years outside the simulated
window are filled by **cyclic replication** of the simulated pattern.

Reads `lifetime`, `discount_rate`, `availability_factor`,
`degradation_config`, and `opex_escalation_config` from `inputs`.

**Returns:** LCOE in ¢/kWh, shape `(n_sites,)`.

#### `DegradationConfig`

```python
@dataclass
class DegradationConfig:
    model: Literal['constant', 'logistic', 'step'] = 'constant'

    # constant: (1 - rate) ** t
    rate: float = 0.005

    # logistic: 1 - L / (1 + exp(-k * (t - t0)))
    logistic_L: float = 0.30
    logistic_k: float = 0.30
    logistic_t0: float = 15.0

    # step: discrete drops at scheduled years
    step_years: List[int] = [10, 20]
    step_drops: List[float] = [0.05, 0.05]
```

Per-year multiplicative power factor over the project lifetime. Year 0
is always 1.0; subsequent years follow the chosen model.

#### `OpexEscalationConfig`

```python
@dataclass
class OpexEscalationConfig:
    model: Literal['flat', 'fixed_rate', 'indexed'] = 'flat'

    # fixed_rate: (1 + rate) ** t
    rate: float = 0.0

    # indexed: per-year vector of length lifetime_years
    index: Optional[List[float]] = None
```

#### `degradation_factor`, `opex_escalation_factor`, `extrapolate_cyclic`

Helpers that build the per-year multiplier arrays and replicate
short-window simulations to the full lifetime. Mostly internal but
exposed via `otex.economics` for diagnostics.

```python
from otex.economics import degradation_factor, DegradationConfig
arr = degradation_factor(30, DegradationConfig(model='logistic'))
# arr.shape == (30,), arr[0] == 1.0
```

### `capex_opex_lcoe`

```python
def capex_opex_lcoe(
    otec_plant_nom: Dict,
    inputs: Dict,
    cost_level: Union[str, CostScheme] = 'low_cost'
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]
```

Calculate CAPEX, OPEX, and LCOE for sized plant.

**Parameters:**
- `otec_plant_nom`: Plant design from `otec_sizing()`
- `inputs`: Configuration dictionary (must include `dist_shore`, `crf`).
  Transmission losses are already inside `otec_plant_nom['p_net_nom']`;
  changing `inputs['eff_trans']` after sizing has no effect here
- `cost_level`: `'low_cost'`, `'high_cost'`, or a `CostScheme` object

**Returns:**
- `CAPEX_OPEX_dict`: Component-wise costs (floats for one site given as
  1-D input, one value per site otherwise)
- `CAPEX_total`: Total CAPEX ($)
- `OPEX`: Annual OPEX ($/year)
- `LCOE_nom`: Levelized cost of energy (ct/kWh)

**Example:**
```python
from otex.economics import capex_opex_lcoe, LOW_COST
from dataclasses import replace

# `plant` and `inputs` come from the otec_sizing example above, where
# dist_shore and eff_trans were set before sizing.

# Built-in scheme
costs, capex, opex, lcoe = capex_opex_lcoe(plant, inputs, 'low_cost')

# Custom scheme
my_scheme = replace(LOW_COST, turbine_coeff=400, opex_fraction=0.04)
costs, capex, opex, lcoe = capex_opex_lcoe(plant, inputs, my_scheme)
print(f"LCOE: {lcoe[0]:.2f} ct/kWh")
```

---

## otex.analysis

Uncertainty and sensitivity analysis.

### `UncertainParameter`

```python
@dataclass
class UncertainParameter:
    name: str
    nominal: float
    distribution: Literal['uniform', 'normal', 'triangular'] = 'uniform'
    bounds: Tuple[float, float] = (0.0, 1.0)
    category: Literal['thermodynamic', 'economic', 'efficiency'] = 'thermodynamic'
```

Define an uncertain parameter with its distribution.

### `UncertaintyConfig`

```python
@dataclass
class UncertaintyConfig:
    parameters: List[UncertainParameter]  # Default parameters if not specified
    n_samples: int = 1000
    seed: int = 42
    parallel: bool = True
    n_workers: Optional[int] = None
```

Configuration for uncertainty analysis.

### `MonteCarloAnalysis`

```python
class MonteCarloAnalysis:
    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost'
    ): ...

    def run(self, show_progress: bool = True) -> UncertaintyResults: ...
```

Monte Carlo analysis with Latin Hypercube Sampling.

### `UncertaintyResults`

```python
@dataclass
class UncertaintyResults:
    samples: np.ndarray      # (n_samples, n_params)
    lcoe: np.ndarray         # (n_samples,)
    net_power: np.ndarray    # (n_samples,)
    capex: np.ndarray        # (n_samples,)
    opex: np.ndarray         # (n_samples,)
    parameter_names: List[str]
    config: Optional[UncertaintyConfig]

    def compute_statistics(self) -> Dict[str, Dict[str, float]]: ...
    def get_confidence_interval(self, output: str, confidence: float) -> Tuple[float, float]: ...
    def to_dataframe(self) -> pd.DataFrame: ...
```

`compute_statistics()` returns per-output keys including `mean`, `std`, `median`, `cv`, `skewness`, `kurtosis`, `p5`, `p10`, `p25`, `p75`, `p90`, `p95`, `n_valid`, `n_invalid`.

`to_dataframe()` returns a tidy `pd.DataFrame` with one row per simulation run: parameter columns, output columns (`lcoe`, `net_power`, `capex`, `opex`), and a boolean `valid` column.

### `TornadoAnalysis`

```python
class TornadoAnalysis:
    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        variation_pct: float = 10.0,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost'
    ): ...

    def run(
        self,
        output: str = 'lcoe',
        use_bounds: bool = True,
        show_progress: bool = True
    ) -> TornadoResults: ...
```

### `SobolAnalysis`

```python
class SobolAnalysis:
    def __init__(
        self,
        T_WW: float,
        T_CW: float,
        n_samples: int = 1024,
        calc_second_order: bool = False,
        config: Optional[UncertaintyConfig] = None,
        p_gross: float = -100000,
        cost_level: str = 'low_cost'
    ): ...

    def run(self, output: str = 'lcoe', show_progress: bool = True) -> SobolResults: ...
```

Requires SALib package.

### Visualization Functions

```python
def plot_histogram(
    results: UncertaintyResults,
    output: str = 'lcoe',
    ax: Optional[Axes] = None,
    bins: int = 50,
    show_stats: bool = True
) -> Axes: ...

def plot_tornado(
    results: TornadoResults,
    ax: Optional[Axes] = None,
    top_n: int = 10
) -> Axes: ...

def plot_sobol_indices(
    results: SobolResults,
    ax: Optional[Axes] = None,
    top_n: int = 10
) -> Axes: ...

def plot_scatter_matrix(
    results: UncertaintyResults,
    output: str = 'lcoe',
    max_params: int = 5
) -> Figure: ...

def create_summary_figure(
    mc_results: UncertaintyResults,
    tornado_results: TornadoResults,
    sobol_results: Optional[SobolResults] = None,
    output: str = 'lcoe'
) -> Figure: ...
```

### Export Functions

```python
from otex.analysis import (
    export_analysis,
    make_samples_df,
    make_statistics_df,
    make_correlations_df,
    make_parameters_df,
    make_tornado_df,
    make_sobol_df,
)
```

#### `export_analysis`

```python
def export_analysis(
    output_dir: str | Path,
    mc_results: Optional[UncertaintyResults] = None,
    tornado_results: Optional[TornadoResults] = None,
    sobol_results: Optional[SobolResults] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path
```

Export a complete analysis bundle to `output_dir`. Creates the directory if it does not exist.

| File generated | Contents |
|----------------|----------|
| `metadata.json` | Run configuration: temperatures, cost level, sample count, seed, OTEX version, timestamp |
| `samples.csv` | Raw MC samples — parameter values + all outputs + `valid` flag, one row per run |
| `statistics.csv` | Descriptive statistics per output: mean, std, CV, skewness, kurtosis, min–max, P5–P95 |
| `correlations.csv` | Spearman ρ and p-value between each parameter and each output, ranked by `\|lcoe_rho\|` |
| `parameters.csv` | Uncertain parameter definitions: name, category, nominal, distribution, bounds |
| `tornado.csv` | OAT sensitivity: rank, swing (absolute and %), output at low/high bounds |
| `sobol.csv` | Variance-based indices: S1, ST, confidence intervals, interaction term, % of total variance |

`SobolResults.to_dataframe()` and `TornadoResults.to_dataframe()` provide per-object access to the same DataFrames.

**Example:**

```python
from otex.analysis import (
    MonteCarloAnalysis, TornadoAnalysis, SobolAnalysis,
    export_analysis,
)

mc_results      = MonteCarloAnalysis(T_WW=28, T_CW=5).run()
tornado_results = TornadoAnalysis(T_WW=28, T_CW=5).run()
sobol_results   = SobolAnalysis(T_WW=28, T_CW=5, n_samples=512).run()

export_analysis(
    output_dir='results/run_01',
    mc_results=mc_results,
    tornado_results=tornado_results,
    sobol_results=sobol_results,
    metadata={'T_WW': 28, 'T_CW': 5, 'cost_level': 'low_cost'},
)
# Exported 7 files to results/run_01
```

---

## otex.data

Data loading and processing.

### `download_data`

```python
def download_data(
    cost_level: str,
    inputs: Dict,
    studied_region: str,
    new_path: str
) -> List[str]
```

Download CMEMS oceanographic data for a region into `new_path`, one NetCDF
per depth, year and region part. A file that already exists is reused only
if it holds CMEMS data and covers the region's download window; otherwise
`otex.data.cache_validation.CachedFileMismatch` (a `ValueError`) is raised.
`otex.data.hycom.download_data` has the same signature and behaviour for
HYCOM.

### `data_processing`

```python
def data_processing(
    files: List[str],
    sites_df: pd.DataFrame,
    inputs: Dict,
    studied_region: str,
    new_path: str,
    water: str,
    nan_columns: Optional[np.ndarray] = None
) -> Tuple[...]
```

Process downloaded NetCDF files into temperature profiles.

### `load_temperatures`

```python
def load_temperatures(
    file: str,
    inputs: Dict
) -> Tuple[...]
```

Load cached temperature data from HDF5 file.

---

## otex.data.siting

Site-screening layers: protected areas, shipping lanes, seismic and cyclone
hazards. See the [Siting tutorial](../tutorials/siting.md) for the full
narrative.

### `enrich_sites`

```python
def enrich_sites(
    sites_df: pd.DataFrame,
    *,
    mpa_buffer_km: float = 5.0,
    ais_buffer_km: float = 5.0,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
    layers: Optional[List[str]] = None,
) -> pd.DataFrame
```

Append per-site siting columns: `in_mpa_strict`, `ais_density_pct`,
`pga_475`, `cyclone_freq_per_yr`. Sites for which a layer is unavailable
or out of footprint receive the neutral default (`False` / `0.0`), so the
returned DataFrame always has all four columns.

**Parameters:**
- `sites_df`: must contain `longitude` and `latitude` columns (EPSG:4326)
- `mpa_buffer_km`: buffer applied to MPA polygons before the point-in-polygon test
- `ais_buffer_km`: window radius for AIS density sampling
- `cache_dir`: override the default `~/.otex/siting_cache/`
- `refresh`: force re-download even if a layer is cached
- `layers`: subset from `{"wdpa", "ais", "pga", "ibtracs"}` (default: all)

### `ensure_layers`

```python
def ensure_layers(
    layers: Optional[List[str]] = None,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
) -> Dict[str, Path]
```

Make sure each requested layer is on disk; download if missing. Returns a
mapping `{layer_name: local_path}`. Raises `SitingDownloadError` if a layer
has no configured URL and is not already cached.

### `SitingConfig`

Dataclass attached to `OTEXConfig.siting`. See the
[Siting tutorial](../tutorials/siting.md#configuration-reference) for the
full field listing and defaults.

---

## See Also

- [Tutorials](../tutorials/) - Step-by-step guides
- [Examples](../examples/) - Jupyter notebooks
- [GitHub Repository](https://github.com/msotocalvo/OTEX)
