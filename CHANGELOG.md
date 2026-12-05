# Changelog

All notable changes to OTEX will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.5] - 2026-12-05

### Added
- **Verification and validation** (``docs/validation.md``). OTEX is now
  compared with measurements instead of other models:
  ``scripts/validation_cases.py`` and ``tests/test_validation.py`` impose
  measured conditions from OTEC-1 (density head), the NELHA 210 kW
  open-cycle plant (flash and expansion) and the Saga 30 kW Uehara plant
  (separator), and the page collects measured heat-exchanger U and seawater
  losses next to OTEX's defaults. At the Saga separator, phase equilibrium
  at the measured evaporator duty agrees with the vapour fraction from the
  lean-liquid composition; the flowmeters give 13 % less vapour.
- ``otex-regional --installation onshore`` runs plants on the coast from
  the command line.
- **Fresh water of the open and hybrid cycles.** The plants report it
  (``m_water_nom`` at design, ``m_water`` in operation, ``water_m3_day`` in
  the regional CSV), and every LCOE credits it at
  ``Economics.water_price``, 0.5 USD/m³: the rate of the largest
  reverse-osmosis plants; Vega (2023) takes 1.5 for 2000-6000 m³/day. The
  cost breakdown reports the credit as ``water_credit`` [USD/yr].
- ``HeatTransfer.U_steam_cond`` (2.0 kW/m²K) for the steam surface
  condensers of the open and hybrid cycles: 1.44 for Toshiba's
  tube-and-shell design and 2.2 for the compact-channel unit tested at
  NELHA (Vega 2023, Appendix 6). Until now the open cycle condensed its
  steam with the ammonia condenser's 3.5.

### Changed
- **The modules derived from pyOTEC are rewritten** (sizing, off-design
  regulation and operation, the off-design analysis, costs, CMEMS
  processing). Plants, operation and costs are identical to 1e-9 except
  for the changes listed here. ``NOTICE`` and the file headers say what
  OTEX keeps from pyOTEC: its plant workflow, its off-design operating
  rule, its cost model (Langer & Blok 2023, now cited in
  ``cost_schemes``) and its processing of the CMEMS data. The README no
  longer presents OTEX as built on pyOTEC.
- **Seawater pipes have their own module, ``otex.plant.pipes``, and
  run at the velocity of lowest LCOE.** ``otec_sizing`` searches each
  pipe velocity between 0.1 m/s and the fastest one within
  ``max_p``, ``u_pipes`` and ``max_d`` (until now always the fastest, in
  0.1 m/s steps). The heat-exchanger velocity is a design parameter of
  its own, ``SeawaterPipes.hx_velocity`` (1.0 m/s), that follows the flow
  in operation; it was half the pipe velocity, so a slower pipe lowered
  the heat-exchanger loss at no cost in heat transfer. The pressure drop
  uses the seawater viscosity of Sharqawy et al. (2010) instead of a
  fresh-water fit that was 16 % low at 25 °C. ``nominal_velocity`` is
  2.0 m/s, the first velocity the old loop tried, so plants whose
  fastest pipes are also the cheapest are unchanged (within 2e-5), as
  are the 100 MW plants at 1000 m. With the 30 mm roughness of pyOTEC, a
  20 MW plant at 3000 m got 3-12 % more net power and a 0.3-3 % lower LCOE
  from wider pipes; with smooth pipes (below) the fastest pipes are mostly
  the cheapest. The plant dict reports ``u_pipes_WW`` / ``u_pipes_CW``.
- **The seawater pumps overcome the density head.** Cold water rising from
  the intake is heavier than the warm layer around the pipe, and the
  discharges sink back from their outlet depth (``density_head``, UNESCO
  EOS-80 densities, warm-layer thickness from the WOA23 climatology,
  ``scripts/warm_layer_from_woa.py``). From 1000 m that is about 9 kPa,
  7 kPa net of the cold discharge.
- **Pipe roughness 0.0015 mm** (PE pipe, PPI Handbook of Polyethylene
  Pipe) instead of the 30 mm of pyOTEC. With the density head, a 100 MW
  plant at 1000 m (27 / 5 °C, 20 km offshore) goes from 57.50 to 57.86 MW
  net and from 27.83 to 27.65 ct/kWh; at 3000 m from 52.69 to 54.03 MW and
  from 46.44 to 45.26 ct/kWh.
- **Onshore plants pump and pay for their whole cold-water pipe.** The
  pipe runs straight along the seabed from the coast to the intake depth
  at the site (``pipe_lengths``), and the sizing gives its diameter, mass,
  friction and pump power. The ad hoc onshore terms of
  ``capex_opex_lcoe`` are gone: a pipeline at 8 M USD/km, 300 kg/m of
  extra pipe and 1 %/km more pump CAPEX, with no extra friction. With
  the other changes of this release, a 100 MW plant at 1 / 5 / 20 km from
  the coast goes from 20.97 / 22.67 / 29.04 to 17.23 / 39.10 / 146.56
  ct/kWh (offshore 27.28 / 27.40 / 27.83 to 19.93 / 20.01 / 20.34).
- **Heat-exchanger seawater loss ``K_L = 30``** dynamic pressures at the
  heat-exchanger velocity, instead of the 100 of pyOTEC, which had no
  source: Makai's thin-foil plate units lose 14-17 kPa at 1 m/s (HNEI
  2018-20) with U like OTEX's defaults, and 100 gave 51 kPa per heat
  exchanger, 2.5 times the shell-and-tube and thin-foil units measured.
  A 100 MW plant at 1000 m (27 / 5 °C, 20 km offshore) goes from 57.84 to
  77.59 MW net and from 27.66 to 20.34 ct/kWh; at 3000 m from 55.27 to
  75.02 MW and from 44.23 to 32.31 ct/kWh.
- **The vacuum system of the open cycle draws 5 %** of the
  steam-turbine power, instead of 3.5 % without a source: the
  warm-water gases and air leaks of the SERI 1 MW design with 80 %
  compressors (Penney et al. 1984, Table 2). A 10 MW open-cycle plant
  goes from 7.50 to 7.35 MW net.
- **The default uncertainty ranges span the measurements**
  (``docs/validation.md``): U_evap 2.8-5.6 and U_cond 1.8-4.2 kW/m²K
  instead of ±10 %, ``K_L`` 10-130, and for the open and hybrid cycles
  the vacuum system up to 3.4 times its default (17 % of the gross for the
  open cycle) and the steam condenser 1.4-2.2 kW/m²K, triangular around
  the defaults, and the water price 0.5-1.5 USD/m³. Onshore plants sample
  their building over 0.5-2 times its default and the intake works over
  0.25-1.5 (``capex_intake_factor``). ``get_default_parameters`` takes the
  ``cycle_type`` and ``installation_type``, and the analyses use those of
  their plant when no ``config`` is given.
- **Every LCOE is the NPV of ``lcoe_npv``**, including single-year runs:
  ``otec_operation`` and ``lcoe_time_series`` take the ``timestamp``.
  With the default 0.5 %/yr degradation a single-year LCOE rises by
  about 4 %. ``lcoe_crf`` keeps the single-rate formula, which regional
  multi-year runs report as ``LCOE_legacy``.
- **The hybrid cycle desalinates the seawater leaving its closed loop**
  (``otex.plant.flash``), as in the hybrid plant of Vega (2002), instead
  of adding a fixed 10 % to the turbine power. The warm water from the
  evaporator flashes under vacuum and the steam condenses as fresh water
  on the cold water from the closed-loop condenser, without a turbine: at
  the steam-turbine cost of Vega (2023, below) a turbine on this stage
  costs more than its power is worth. At design the stage uses the whole
  temperature difference left, less a pinch at each exchanger; off-design
  its flash chamber and condenser keep their conductance and the steam
  settles where they balance. The flash chamber is priced per kg/s of
  warm water and the condenser by its area at ``U_steam_cond``; its vacuum
  system draws 80 kW per 6156 kg/s of warm water (Vega 2023, Appendix 6);
  each seawater stream crosses two exchangers (twice ``K_L``). A 100 MW
  hybrid at 27 / 5 °C, 20 km offshore, goes from 86.1 to 66.4 MW net and
  from 918 to 1186 M USD, and makes 210,700 m³/day of fresh water. Its
  LCOE goes from 18.12 to 23.76 ct/kWh with water at 0.5 USD/m³ (10.53 at
  1.5), against 20.10 for the closed cycle; the stage pays from about
  0.8 USD/m³. The plant dict reports ``m_water_nom``,
  ``T_flash_nom``, ``Q_flash_nom``, ``UA_flash`` and ``A_flash_cond``, the
  operation results ``m_water``, ``T_flash`` and ``Q_flash``.
  ``RankineOpenCycle`` computes the same flows, pump powers and duties as
  the plant model; ``Q_cond`` of the absorption cycles is negative like
  that of the others.
- **The open cycle's turbine and flash evaporator are priced as Vega's**
  (2023, Appendix 6) instead of as an ammonia turbine and heat exchanger:
  turbine-generator units of 5.46 M USD 2021 for 2596 m³/s of exhaust
  steam each (26.08 kg/s at 1.29 kPa and 98 % quality), counted
  continuously, and the flash evaporator at 256 USD per kg/s of warm
  water. The exhaust volume uses ``water_vapour_volume`` (ideal gas at the
  IAPWS-IF97 saturation pressure, within 0.2 % of IAPWS-95). With the
  steam condenser and the water credit, a 100 MW open-cycle plant at
  27 / 5 °C, 20 km offshore, goes from 916 to 1187 M USD and from 20.95
  to 24.64 ct/kWh, with 90,100 m³/day of fresh water; a 10 MW plant from
  35.39 to 38.71 ct/kWh.
- **Onshore plants pay for a building, their intake works and their grid
  connection** instead of fixed fractions without a source (40 % of the
  platform, 30 % of the deployment, 75 USD/kW of cable). The building is
  0.1 of the floating platform and the deployment 0.6 of the offshore one
  (the installation of Vega & Martin 2024 without mooring and cable). The
  substation and line cost 152 USD/kW of net power at 50 MW, scaled with
  exponent 0.56 (EIA / Sargent & Lundy 2024, binary geothermal and coal
  plants). The intake works are those itemised for Kumejima (2011): reef
  crossing, pipe protection, pump pit and land piping, 42.3 M USD for
  2.70 m³/s of cold water and 15.1 M USD for 3.375 m³/s of warm water,
  growing as the flow to the power 0.24 as the same report's estimate
  (``intake_CAPEX``). A 100 MW plant at 27 / 5 °C 1 / 5 / 20 km from the
  coast goes from 16.91 / 38.03 / 141.76 to 19.12 / 40.31 / 144.40
  ct/kWh, a 10 MW plant 1 km from the coast from 25.82 to 43.99.
- **HDPE pipes weigh 960 kg/m³** (black PE100 / PE4710: ASTM D3350
  density cell 4 with carbon black) instead of the 995 of pyOTEC. Low-cost
  pipe CAPEX falls 3.5 %; a 100 MW plant at 27 / 5 °C, 20 km offshore,
  from 20.34 to 20.10 ct/kWh.
- **CMEMS and HYCOM temperatures are interpolated to the inlet depth**
  between the model levels above and below it, instead of taken from the
  nearest level (GLORYS12 levels are up to 25 % apart, HYCOM's up to
  250 m). The default inlets, 21.6 and 1062.4 m, are GLORYS12 levels and
  do not change. Cached downloads with a single level are downloaded
  again.
- **Spikes in the CMEMS series are removed with a Hampel filter** (centred
  31-step median, 3 scaled MADs, at least 0.1 K). The old filter dropped
  everything beyond the annual quartiles by three 30-step IQRs, which is
  the seasonal extremes: 17 % of daily and 33 % of hourly values, filled
  in about 0.4 K short of the extremes.
- **``off_design_analysis`` stores its time series unrounded**, with the
  timestamps as index; they were rounded to 0.01, which left two digits
  of the net efficiency.
- **The polynomial ammonia liquid density** is refitted to CoolProp
  (within 0.15 kg/m³ from -10 to 50 °C).
- **Sobol samples come from ``SALib.sample.sobol``**, seeded with
  ``config.seed`` (SALib ≥ 1.4.6).
- **``get_default_config`` raises ``TypeError``** for an unknown keyword.
- **``scripts/build_siting_layers.py``** takes the region as its argument.

### Fixed
- **The optimiser ignored the seabed depth of each site**: the start
  point and the intake-depth constraint now use ``water_depth``.
- **CMIP6 ``thetao`` in kelvin** was read as °C; the units attribute is
  checked and caches written in kelvin are converted on reading.
- **A cached CMEMS cold-water file dropped other sites** than the
  warm-water file.
- **HYCOM masks failed for regions across 0° longitude.**
- **The site cache of HYCOM-verified runs** did not depend on the HYCOM
  experiment.
- **Uncertainty runs** kept the default CRF when the discount rate was
  sampled.
- **``Configuration`` of ``off_design_analysis``** assumed three
  warm-water candidates; it now numbers any number of them.
- **The processed temperature cache was named after the model level of
  the download** while ``run_regional_analysis`` looked it up by the inlet
  depth. Where the two differ, as in every HYCOM run (20 m for the 21.6 m
  inlet), the cache was never found and the data processed again.
- **The closed and hybrid Rankine cycles pumped every working fluid with
  the density of ammonia** (``rho_NH3``, 625 kg/m3). The pump now takes
  the fluid's own condensate: R134a and R245fa pumped twice the work they
  need, propane and isobutane 9-18 % too little; ammonia is unchanged. The
  pump and turbine work of the five fluids now match a direct CoolProp
  calculation within 0.1 %.

### Removed
- The packed lists and duplicate names of the inputs dict
  (``pipe_properties``, ``pipe_material``, ``fluid_properties``,
  ``temperatures``, ``U``, ``efficiencies``, ``economic_inputs``,
  ``pressure_drop_nom``, ``eff_hyd``, ``eff_el``). Use ``max_p``, ``max_d``, ``K_L``,
  ``roughness_pipe``, ``rho_pipe``, ``eff_sw_pump_hyd`` and
  ``eff_sw_pump_el``.
- ``intake_outfall_CAPEX`` from the cost breakdown (see onshore above).
- ``rho_NH3`` from the configuration and the inputs dict, and the ammonia
  curve fits of pyOTEC that ``enthalpies_entropies`` and
  ``pure_fluid_saturation_pressure`` used for inputs without a cycle:
  the inputs need ``thermodynamic_cycle`` (and ``working_fluid``), as
  ``parameters_and_constants`` gives them.
- Unused modules and functions: ``otex.data.netcdf``,
  ``otex.data.multi_depth``, ``otex.economics.optimization``,
  ``filter_sites_by_hycom_mask``, ``filter_sites_by_cmems_mask``,
  ``get_bounds_array`` and ``get_problem_dict``.
- ``scripts/benchmark_literature.py``. Bernardoni et al. (2019), Yeh et
  al. (2005) and Ciappi et al. (2024) do not publish all the inputs of their
  plants (pinch points, pipes, separator split), so agreement with them
  depended on those choices and did not validate OTEX; the "Validated"
  agreements of 0.5.3 were of that kind. Rebuilt from Ciappi's Tables 4, 6
  and 7 with OTEX's 1 K pinch points, the global efficiency is 4.13 % for
  Rankine NH3 (paper 3.77 %) and 4.76 % for Kalina (paper 3.58 %).
- The global and Cuba case-study scripts, which belong to the studies
  rather than to the tool.
- ``hybrid_secondary_boost`` and ``secondary_power_factor`` (see the
  hybrid cycle above), and the sizing helpers ``ammonia_pump_sizing``,
  ``evaporator_sizing``, ``condenser_sizing``, ``glide_evaporator_sizing``
  and ``glide_condenser_sizing``, replaced by ``heat_exchanger_sizing``.

## [0.6.0] - 2026-12-03

### Fixed
- **Quickstart reported net power = 0 and parasitic load = gross power.**
  The transmission-efficiency default in ``Efficiencies.transmission``
  was a ``0.0`` placeholder, and ``otec_sizing`` multiplies the net power
  by ``inputs['eff_trans']``. Any plant sized before ``eff_trans`` was
  assigned (as ``01_quickstart.ipynb`` and the quickstart tutorial did)
  got ``p_net_nom = 0``, ``eff_net_nom = 0`` and an infinite LCOE. The
  default is now ``1.0`` (net power at the plant terminals). Regional,
  uncertainty, sensitivity and optimisation runs are unaffected: they
  always overwrite ``eff_trans`` per site before sizing.
- **Single-site sizing returned a mix of floats and arrays with CoolProp
  fluids**, so ``plant['m_WW_nom'][0]`` raised ``TypeError`` for
  ``rankine_closed`` / ``rankine_hybrid``. ``CoolPropFluid`` collapsed
  any one-element array to a Python float; its property methods now
  return an array of the input's shape. True scalars still return a
  float and multi-site results are numerically identical.
- **``capex_opex_lcoe`` returned ``pump_CAPEX`` and ``pipes_CAPEX`` as
  arrays** while every other component was a float when called with 1-D
  inputs, breaking ``f"{costs['pump_CAPEX']:,.1f}"``. Both now follow
  the other components. Output for the 2-D ``dist_shore`` shapes used by
  regional and optimisation runs is unchanged.
- **``capex_opex_lcoe`` reported only the first site in its component
  dict** when called with 1-D inputs for several sites: every entry was
  indexed with ``[0]``, which is only right for the ``(1, n_sites)``
  arrays of regional runs. A 1-D multi-site call now returns one value
  per site for every entry; a single site still returns floats.
- **``otex.__version__`` was stuck at ``0.3.1``** (and ``release`` in
  ``docs/conf.py`` at ``0.1.1``) while the package went on to 0.5.3, so
  bug reports and the metadata stamped into exported uncertainty results
  carried the wrong version. Both now read the installed distribution
  metadata, falling back to ``pyproject.toml`` in an uninstalled source
  tree; ``pyproject.toml`` is the only place a release needs to bump.
- **``otec_sizing`` failed on 2-D temperature arrays.** Kalina and Uehara
  raised ``TypeError`` for a ``(1, 1)`` input (NH3-H2O mixing entropy left
  a size-1 composition unmasked), and every cycle raised ``IndexError`` or
  a broadcast error for ``(1, n)`` / ``(m, n)`` inputs once a second pipe
  pair was needed (``seawater_pipe_sizing`` built flat work arrays). 2-D
  inputs now give the same plants as their 1-D ravel, in the input shape.
  1-D results are bit-for-bit unchanged.
- **``otec_sizing`` rejected lists and tuples** as temperatures
  (``TypeError`` on the first subtraction); they are now converted to
  arrays. Scalar temperatures behave exactly as in 0.5.3.
- **A positive or zero ``p_gross`` sized a nonsense plant silently**:
  negative heat-exchanger areas and seawater flows and a NaN net power.
  ``otec_sizing`` now raises ``ValueError`` naming the sign convention.
- **A non-default ``threshold_AC_DC`` crashed CMEMS data processing and
  was ignored by the cable cost.** ``data_processing`` selected sites
  with the configured threshold but picked their values with a
  hardcoded 50 km (shape mismatch for any other value), and
  ``capex_opex_lcoe`` switched AC to DC cable cost at a hardcoded 50 km.
  Both now use ``threshold_AC_DC``; the efficiency lives in the new
  ``otex.data.cmems.transmission_efficiency``. Results at the default
  50 km are bit-for-bit unchanged. Sites with a NaN distance now get a
  NaN efficiency / cable cost instead of uninitialised memory.
- **``CoolPropFluid`` property methods raised ``IndexError`` on empty
  arrays**; they return an empty array, as ``PolynomialAmmonia`` does.
- **Existing downloads were reused on their file name alone.** CMEMS and
  HYCOM write ``T_<depth>m_<year>_<region>_<part>.nc`` into the same
  region directory, so a HYCOM run silently analysed CMEMS files already
  there (and the reverse): a Jamaica HYCOM run over CMEMS files reported
  success with 3 sites instead of 1739. Files downloaded by an older
  version with a different download window were reused too, dropping
  every site outside the old window (364 of 2103 for Jamaica). Both
  downloaders now check an existing file's data source and coverage
  (``otex.data.cache_validation``) and raise ``CachedFileMismatch`` naming
  the file; nothing is deleted or re-downloaded automatically. HYCOM
  files are now tagged with an ``otex_data_source`` attribute. File and
  directory names are unchanged.
- **``02_regional_analysis.ipynb`` did not run**: it called
  ``load_sites()`` without a region (required since 0.2.0), read a
  ``demand`` column that ``load_regions()`` no longer has, and looked for
  results under an old run-directory name. It also printed AEP
  (MWh) under a GWh label.
- **Documentation examples that failed as written**: stale result paths
  in the regional and climate tutorials; ``load_sites()``
  without a region and water depth printed as distance to shore in the
  regional tutorial; a ``KeyError: 'dist_shore'`` and a histogram of
  Tornado results in the quickstart tutorial; a custom-cost example
  without imports or a sized plant in the README;
  ``get_thermodynamic_cycle('rankine_closed')`` without a working fluid
  and ``replace(HIGH_COST, discount_rate=...)`` in the API reference.
- **API reference out of date**: ``p_gross`` default shown as ``-136000``
  (it is ``-100000``) and wrong parameter names for ``download_data``,
  ``data_processing`` and ``load_temperatures``.
- **Kalina and Uehara got no credit for the temperature glide of the
  mixture.** An ammonia-water solution boils and condenses over a range
  of temperatures, so it can follow the seawater in counter-flow; that
  is the reason to use one. The plant sized both heat exchangers for a
  working fluid at one temperature and put the separator where pure
  ammonia would boil (``T_WW_in - del_T_WW - T_pinch_WW``) and the
  condenser outlet where it would condense. The design of a mixture
  cycle now comes from a pinch analysis (``glide_design`` of
  ``KalinaCycle`` / ``UeharaCycle``): the warmest separator and the
  coldest condenser outlet, on a 0.1 K grid, at which the working fluid
  stays ``T_pinch_WW`` below the warm seawater and ``T_pinch_CW`` above
  the cold seawater everywhere along each exchanger. Both exchangers are
  sized along the temperature profiles of the two streams (new module
  ``otex.plant.heat_exchangers``: counter-flow area as a sum of log-mean
  segments over 17 points of the profile). For the default plant at
  28 / 5 °C the separator moves from 24.0 to 27.0 °C and the condenser
  outlet from 9.0 to 6.9 °C. The plant dict gains ``split_ratio_nom``,
  ``extraction_ratio_nom``, ``pinch_evap_nom`` and ``pinch_cond_nom``
  (the smallest temperature difference reached in each exchanger).
- **The Uehara cycle had no extraction and no feed heater.** It was the
  Kalina loop with its turbine split into two stages and nothing between
  them. ``UeharaCycle`` is now the cycle of Uehara, Ikegami & Nishida
  (1998): part of the vapour leaves between the two turbine stages for a
  feed heater, which warms the condensate between the two pumps.
  ``inputs['uehara_extraction_pressure_fraction']`` (default 0.25) places
  the extraction pressure between the condenser and evaporator
  pressures; the extracted flow is the most the heater can condense
  (saturated liquid out) unless ``inputs['uehara_extraction_ratio']``
  gives it. ``tests/test_core_cycles.py`` runs both cycles on the two
  cases of Ikegami, Yasunaga & Harada (2006).
- **The NH3-H2O mixture model ignored pressure in the vapour phase, and
  Kalina and Uehara beat the Carnot limit.** ``AmmoniaWaterMixture``
  took vapour enthalpy and entropy from the temperature alone, so a
  turbine got 57 % more work than the fluid holds: 98.6 kJ/kg for an
  isentropic expansion from 24 °C and 6.86 bar to 4.19 bar, where
  CoolProp gives 62.9 kJ/kg for ammonia. With ideal machines the Kalina
  cycle reached 7.6 % between 24 and 9 °C (Carnot: 5.05 %), and the
  default 50 MW Kalina plant turned 6.4 % of its evaporator heat into
  gross power. The model is now the Gibbs-energy formulation of Ibrahim
  & Klein (1993): one function per phase for enthalpy, entropy and
  volume, phase equilibrium from equal chemical potentials. It
  reproduces the check values printed for this formulation in the
  M-PROPATH manual to 6-7 digits (1 bar), the vapour pressure and latent
  heat of both pure components within 0.6 % and 0.2 % of CoolProp
  (5-35 °C), and the bubble pressures of Tillner-Roth & Friend (1998)
  within 1.5 % for 70-100 % ammonia between 0 and 30 °C (4 % low at
  60 %, 7 % at 50 %). The same expansion now gives 63.0 kJ/kg. New
  methods: ``flash``, ``flash_pressure``, ``flash_temperature``,
  ``dew_pressure``, ``density_liquid``, ``density_vapor``,
  ``state_at_entropy``, ``state_at_enthalpy``. The signatures of the
  existing methods are unchanged; ``enthalpy_vapor`` and
  ``entropy_vapor`` now use the pressure they are given.
- **Kalina and Uehara cycle states rebuilt on those properties.** The
  evaporator pressure is the one at which the design split ratio of the
  basic solution is vapour at the separator temperature (it was the
  bubble pressure there, which put the separator above the warm
  seawater: 37.8 °C for 70 % ammonia and a split of 0.30), and the
  condenser outlet is liquid at its bubble point. The split ratio is the
  vapour fraction of that flash instead of a number imposed on the mass
  balance, the silent clipping of the split ratio to 0.05-0.45 is gone
  (a value outside 0-1 raises ``ValueError``), and the pump work uses
  the density of the solution instead of ``rho_NH3``.
- **Uehara plants were sized for 41 % more working fluid than their
  cycle needs.** Sizing and off-design operation took the turbine work
  from the first of the two stages only (868.6 kg/s where
  ``UeharaCycle.calculate_mass_flow`` gave 616.3 for 50 MW), which
  inflated the evaporator duty (1113 MW against 808 MW), both heat
  exchangers and the seawater flows, while the pump was sized for the
  turbine flow instead of the basic solution (489 kW against 1736 kW).
  The Kalina absorber duty left out the lean liquid, so its plant missed
  the first law by 5.3 MW. Both cycles now take turbine flow, evaporator
  and condenser duties and pump power from the states of their own
  cycle class; the first law closes to rounding for every cycle.
- **Kalina working-fluid pump power was under-counted by the split
  ratio.** Sizing and off-design operation multiplied the pump head by
  the turbine (rich-vapour) flow, but the pump moves the whole basic
  solution, ``1/f`` times more (331 kW instead of 1103 kW for a 50 MW
  plant at ``f = 0.30``). ``m_NH3`` is still the turbine flow.
- **``inputs['p_cond_design']`` accepted pressures the absorber cannot
  hold**, and ``inputs['p_evap_design']`` pressures at which no vapour
  reaches the turbine. For Kalina and Uehara a given pressure now fixes
  the state (the separator temperature follows from the split ratio,
  the condenser outlet is the bubble point), and a pressure that leaves
  less than the design pinch in its exchanger, or at which the cycle
  does not run, raises ``ValueError`` naming the pressure, the pinch it
  leaves and the target. Other cycles ignore both keys, as before.
- **The Kalina design optimiser searched condenser pressures the absorber
  cannot hold.** ``optimize_kalina_design`` swept ``p_cond`` down to half
  the bubble pressure of the basic solution at ``T_cond``. Below that
  pressure the solution is liquid only at a temperature under ``T_cond``,
  so its optimum could need an absorber far colder than the cold
  seawater (-9.8 °C with 4.5 °C seawater) and run above the Carnot limit
  of the cycle (9.24 % net efficiency against 5.43 %). The default grid is now
  ``(1.0,)`` (the pressure of the pinch analysis) and values below 1.0
  raise ``ValueError``; values above 1.0 (sub-cooled absorber outlet)
  remain valid.
- **``optimize_kalina_design(cycle_class=UeharaCycle)`` ignored the
  split-ratio grid**: it wrote ``kalina_split_ratio``, which the Uehara
  cycle does not read, so every split ratio sized the same plant.
- **``optimize_kalina_design`` picked the design with the most net
  power, whatever it cost.** At a given gross power, smaller pinches
  (larger exchangers) and larger seawater temperature drops always add
  net power, so the search ended at the smallest pinch and the largest
  drops of its grids. It now minimises the LCOE at the design point
  (``capex_opex_lcoe``, as ``on_design_analysis`` does) and needs the
  distance to shore for the cable cost (``dist_shore=`` in km or
  ``inputs['dist_shore']``; ``ValueError`` without it). The result
  carries ``LCOE`` and ``objective``; ``objective='p_net'`` keeps the old
  criterion. For the default 50 MW Kalina plant at 28 / 5 °C, 20 km from
  shore: 22.85 ct/kWh and 35.3 MW net (0.75 / 1.5 K pinches), against
  24.53 ct/kWh and 36.5 MW net (0.5 / 0.5 K) for the most net power;
  Uehara, 22.69 ct/kWh and 35.4 MW against 24.45 ct/kWh and 36.6 MW,
  with the same pinches. The most net power costs 7-8 % more per kWh.
- **Off-design operation of every cycle drew heat its exchangers cannot
  transfer.** The effectiveness-NTU regulation kept the design
  turbine flow in the hours the evaporator limits (more power than the
  evaporator can supply) and the design warm-water flow in the hours the
  condenser limits (with less heat than that flow gives off). The new
  ``heat_exchanger_regulation`` (``otex.plant.components``) takes, for
  the design areas at the design seawater flows, the duty each exchanger
  can transfer along the working-fluid profile of the hour; the turbine
  flow is the smallest of its design value and what those two duties
  carry, and the exchanger that does not limit it gets just the seawater
  it needs (heat-transfer coefficient following the flow as
  ``(m / m_nom) ** 0.65``). Both exchangers transfer exactly what the
  working fluid takes in and gives off, every hour. For the default
  closed Rankine plant over a year (365 days of 26-29 °C / 4.7-5.6 °C
  seawater) mean net power goes from 27.63 to 27.73 MW and the LCOE from
  32.09 to 31.98 ct/kWh; single hours move by up to 5.6 %.
  ``initial_NTU_and_epsilon``, ``evaporator_regulation`` and
  ``condenser_regulation`` are removed.
- **Off-design operation of Kalina and Uehara left their design point.**
  It took its pressures from the pure-ammonia polynomial, so at the
  design temperatures it ran 1.9 % (Kalina) and 4.0 % (Uehara) above the
  design net power. The new ``mixture_state_regulation`` moves the state
  on the grid of the design: when the warm water is colder than at
  design the separator runs colder by the same amount at the design
  split ratio (never warmer), and the condenser outlet follows the cold
  water up. Operation at the design temperatures returns the design
  point.
- **Off-design pressures of pure fluids came from the ammonia
  polynomial whatever the fluid**, so a plant designed with R134a,
  propane or CoolProp ammonia ran at pressures that do not belong to its
  own design temperatures. ``pressure_regulation`` now uses the
  saturation line of the working fluid (pure water for the open cycle).
- **The hybrid cycle's flash-steam turbine did nothing off-design.**
  Sizing added ``hybrid_secondary_boost`` (10 %) to the output and
  operation did not, so a hybrid plant produced exactly what a closed
  plant does at every hour. For the default plant over the year above:
  27.63 -> 31.76 MW mean net power, 32.09 -> 27.92 ct/kWh.
- **The open and hybrid cycles left out their vacuum system.** Both
  cycle classes define the power of the pumps that remove the gases the
  seawater releases when it flashes (3.5 % of the steam turbine output
  for the open cycle, 2.5 % for the hybrid), but sizing and operation
  ignored it. It now counts in ``p_pump_total``
  (``inputs['vacuum_pump_factor']`` overrides the fraction).
- **The open cycle ran at the wrong temperatures.** Its pressures came
  from the ammonia polynomial and its temperatures from a linear
  inversion of that polynomial, which put a 24 °C flash chamber at
  32.4 °C; the steam then formed another 3 K below that, on top of the
  temperature drop and pinch the plant had already taken off; and the
  condenser duty took the steam back to the warm liquid it flashed from
  instead of fresh water at the condensing temperature. The open cycle
  now uses the saturation line of water (IAPWS-IF97, new
  ``water_saturation_pressure`` / ``water_saturation_temperature`` in
  ``otex.core.fluids``) and its net efficiency stays below the Carnot
  limit. Default 50 MW plant at 28 / 5 °C: 33.36 -> 28.61 MW net,
  3.57 -> 2.40 % net efficiency, 23.65 -> 30.88 ct/kWh.
- **Hours in which a plant cannot deliver net power were NaN**, which
  the yearly mean of the LCOE skips: they counted as if the plant had
  not existed rather than as hours without output. They are now zero
  output with zero flows (``eff_net`` NaN); NaN still marks hours
  without seawater data.
- **``on_design_analysis`` failed on unequal temperature-drop ranges and
  ignored their lower bounds.** The LCOE matrix was allocated with the
  warm-water drops along the first axis and filled with the cold-water
  drops there (``IndexError`` as soon as the two ranges differ in
  length), and the winning drops were recovered with a hard-coded 2.0 K
  minimum and, for a single site, the cold-water interval for both.
- **The seawater temperature drops searched for the lowest LCOE stopped
  at 5 K**, short of the optimum of the cold-water rise. For warm water
  at 24-30 °C and cold water at 4-8 °C, 20-100 km from shore, the LCOE
  is lowest at a warm-water drop of 3-5.5 K and a cold-water rise of
  3.5-8.5 K, the larger values for Kalina and Uehara, whose glide
  follows a larger drop. The 5 K bound cost up to 1.5 % of LCOE for
  closed Rankine and 4.6 % for the mixture cycles. ``TemperatureDeltas``
  now spans 2-8 K (warm) and 2-10 K (cold), the bounds of the design
  optimiser (``otex.optimization.DEFAULT_BOUNDS``) 1-8 K and 1-10 K
  (``otex-regional-optimal --dT-max`` defaults to them; it was 6 K for
  both), and ``optimize_kalina_design`` searches the same ranges. To keep
  the wider ranges affordable, ``on_design_analysis`` sizes the pairs of
  a grid four times as coarse as the step, then moves each site to the
  cheapest neighbouring pair, at twice the step and then at the step,
  until none is cheaper. At 300 random sites (24-30.5 °C / 4-8 °C) it
  lands on the optimum of the full grid at every site, for closed
  Rankine, Kalina and Uehara and three different ranges. The LCOE at the
  design point can only fall. Over a year, a plant designed for the
  warmest decile of the year can come out slightly dearer (0.6 % for
  closed Rankine over 2103 synthetic sites): the cheapest plant at that
  temperature takes a larger cold-water rise and loses more power in the
  colder months. The regional pipeline keeps, at each site, the cheapest
  of its nine designs over the year, which is not one of those.
- **Pure fluids evaporated and condensed at temperatures rounded to
  0.1 K**, which left the pinch up to 0.05 K short of its target and
  made the LCOE a staircase in the temperature drops. They now sit
  exactly ``T_pinch_WW`` / ``T_pinch_CW`` from the seawater outlets.
  Results at whole-degree temperatures are unchanged.
- **The design optimiser (``otex.optimization.optimize_site``) stopped
  short of the optimum.** L-BFGS-B, with finite-difference gradients,
  stops at the first step of the objective it meets: the rounded
  temperatures above, the integer number of seawater pipes, and the
  0.1 K grid on which Kalina and Uehara place their separator. At 28 /
  5 °C, 30 km from shore, it ended closed Rankine (CoolProp) at the
  6 K corner of its bounds at 15.73 ct/kWh, where 4.2 / 5.7 K gives
  15.08; Kalina at 14.09 ct/kWh, where 13.80 is reachable; Uehara at
  14.47 for 13.74; and a Kalina plant capped at 120 MW at 24.74 for
  18.31. A pattern search now starts from the L-BFGS-B result and moves
  on to the optimum (``polish=False`` skips it); ``success``,
  ``n_evaluations`` and ``message`` cover both solvers.
- **The nominal working-fluid pump power read 5 % below the operating
  one at the same state**: ``p_pump_NH3_nom`` left out the mechanical
  efficiency, which sizing applied only to the total. Net power is
  unchanged.
- **``seawater_pipe_sizing`` raised ``NameError``** when the nominal pipe
  velocity is at or below 0.2 m/s; the pipes of such a design are now
  NaN, as intended.
- **One infeasible design changed the pipes of every design sized with
  it.** When a design needed more than 1000 pipe pairs, or a velocity
  below 0.1 m/s, ``seawater_pipe_sizing`` stopped its pressure-drop
  iteration for the whole call, so every other site of a regional batch
  kept the pressure drop of the previous pass and a pump power that did
  not match its pipes. Now only that design is NaN. The number of pipe
  pairs comes from the diameter limit directly instead of a loop of up
  to 1000 passes; results of feasible designs are identical.
- **Off-design operation ignored ``eff_sw_pump_hyd`` /
  ``eff_sw_pump_el``, and sizing could ignore ``eff_hyd`` / ``eff_el``.**
  The inputs carry each seawater-pump efficiency under two names. When
  they differed, sizing took the descriptive one with a warning, so a
  change of ``eff_hyd`` alone was dropped, while operation read only
  ``eff_hyd`` / ``eff_el``. Changing one name gave a plant that, at its
  own design temperatures, pumped with another efficiency than it was
  sized for: with ``eff_sw_pump_hyd=0.6`` a 50 MW plant was sized for
  19.2 MW of seawater pumping and ran with 14.4 MW. Both now read the
  efficiencies through ``otex.plant.utils.seawater_pump_efficiency``,
  which takes either name alone but raises ``ValueError`` when both are
  given with different values: set both to the value you mean. Results
  with the default efficiencies are unchanged.
- **The polynomial ammonia (``use_coolprop=False``) inverted its
  saturation curve over the first axis only**, so a 2-D pressure (hours
  by sites) gave every row the temperature of its first element, and a
  NaN pressure warned. The inversion is now element by element
  (Newton's method on the cubic, which has one root), and
  ``enthalpies_entropies`` uses the temperatures sizing and operation
  pass instead of inverting their pressures again.
- **``scripts/benchmark_literature.py`` ignored the isentropic
  efficiencies of the papers.** It stored them as ``eff_turb_iso`` /
  ``eff_pump_NH3_iso``, which nothing reads, so every row ran with the
  OTEX defaults (0.82 / 0.80). It now sets ``eff_isen_turb`` /
  ``eff_isen_pump``. It also wrote its CSV to a fixed path in ``/tmp``;
  ``--output`` now chooses it (default ``bench_otex.csv``).

### Changed
- **Results.** The default 50 MW plant at 28 / 5 °C seawater, 3 K drops,
  20 km from shore, ``low_cost``; "year" is the 365 days of 26-29 °C /
  4.7-5.6 °C seawater above:

  | Cycle | Net power at design [MW] | LCOE at design [ct/kWh] | Mean net power over the year [MW] | LCOE over the year [ct/kWh] |
  |---|---|---|---|---|
  | closed Rankine | 29.30 (unchanged) | 30.26 (unchanged) | 27.63 -> 27.73 | 32.09 -> 31.98 |
  | open | 33.36 -> 28.61 | 23.65 -> 30.88 | 30.64 -> 26.99 | 25.75 -> 32.73 |
  | hybrid | 33.71 -> 33.59 | 26.30 -> 26.40 | 27.63 -> 31.76 | 32.09 -> 27.92 |
  | Kalina | 34.62 -> 29.93 | 21.47 -> 30.11 | 34.57 -> 28.63 | 21.50 -> 31.48 |
  | Uehara | 30.89 -> 30.09 | 27.46 -> 29.75 | 31.72 -> 28.76 | 26.74 -> 31.13 |

  The old Kalina numbers came from a mixture model that beat the Carnot
  limit (see above). With both drops fixed at 3 K the mixtures gain
  little over closed Rankine. With the drops chosen per site, as
  ``on_design_analysis`` and the regional pipeline do (2-8 K warm, 2-10 K
  cold), Kalina comes out 10-12 % below closed Rankine in LCOE and Uehara
  another 0.6 % below Kalina: over 2103 synthetic sites with 26-28.5 °C
  warm water and 4.6-5.4 °C cold water, nine designs each, the mean LCOE
  is 24.0-26.4 ct/kWh for closed Rankine, 21.7-23.3 for Kalina and
  21.6-23.2 for Uehara.
- **Default split ratio 0.70 for both mixture cycles** (Kalina was 0.30,
  Uehara 0.20) **and extraction pressure fraction 0.25 for Uehara.** At
  0.30 the basic solution boils off over less than 1 K, so there is
  almost no glide to credit, and the Kalina LCOE comes out 4.5 % above
  closed Rankine. For a 100 MW plant 20 km from shore, with the drops
  chosen for the lowest LCOE at each site, 0.70 and 95 % ammonia give a
  Kalina LCOE 10.9 % and an Uehara LCOE 11.4 % below closed Rankine on
  average over warm water of 26-29 °C and cold water of 4.5 and 5.5 °C,
  and come within 1.5 % of the lowest LCOE over composition (90-97 %)
  and split ratio (0.50-0.85) at every site from 22 to 30 °C warm water
  and 4.5 to 6.5 °C cold water. Pairs with more glide do up to 0.9 %
  better at 26-29 °C but 11-26 % worse at 22 °C, where the glide
  outgrows the seawater temperature drop. Between extraction pressure
  fractions of 0.15 and 0.4 the Uehara LCOE changes by less than 0.1 %.
- **Default basic solution is 95 % ammonia** (``CycleConfig``,
  ``KalinaCycle``, ``UeharaCycle``, ``get_thermodynamic_cycle``; it was
  70 %), the composition of the split ratio above.
  Leaner solutions leave little pressure drop for the turbine at OTEC
  temperatures: the default plant nets 30 MW at 95 %, 17 MW at 90 % and
  has no design at 80 % or 70 %.
- **Kalina and Uehara state numbering follows Uehara et al. (1998)**:
  1 absorber outlet, 2 condenser outlet, 3 pump outlet, 4 regenerator
  outlet (evaporator inlet), 5 separator, 6 rich vapour, 7 lean liquid,
  8 lean liquid after the regenerator, 9 after the throttle, 10 turbine
  outlet; Uehara adds 11 (first-stage outlet, at the extraction
  pressure ``p_ext``), 13 (first-pump outlet) and 15 (feed-heater
  outlet). ``T_evap`` is the separator temperature and ``T_cond`` the
  condenser outlet. The states also carry ``split_ratio``, ``x_lean``,
  ``y_rich``, ``x_cond``, ``extraction_ratio``, the duties and works per
  kg of basic solution (``q_evap``, ``q_cond``, ``w_turbine``,
  ``w_pump``) and the temperature profiles of both exchangers
  (``evap_q`` / ``evap_T``, ``cond_q`` / ``cond_T``). Keys that kept
  their names (``h_1`` to ``h_10``, ``T_1`` ...) now refer to these
  states. Removed: the Kalina ``h_7_legacy``, ``h_10_legacy``,
  ``T_cond_rich``, ``x_poor``, ``x_7``, ``s_1``, ``s_4``, ``s_5``, and
  the keys of the old two-level Uehara model (``*_HP``, ``*_LP``,
  ``p_int``, ``T_int``, ``y_rich_int``, ``x_7``, ``x_8``, ``s_1``,
  ``s_4``, ``s_5``, ``s_9``, ``T_9``).
- ``enthalpies_entropies`` takes optional ``T_evap`` / ``T_cond`` (a
  pressure does not fix the state of a mixture), and raises
  ``ValueError`` for a cycle whose temperatures it cannot derive instead
  of inverting the ammonia polynomial linearly.
- ``optimize_kalina_design`` sizes all temperature drops and pinches of
  one composition and split ratio in one vectorised call and, for the
  Uehara cycle, also searches the extraction pressure (``extraction_grid``,
  default ``(0.1, 0.2, 0.3, 0.5)``; the result carries ``extraction``).
  The default search (56934 designs for Kalina, 227250 for Uehara) takes
  about 1.5 and 12 minutes on one core; a shorter ``extraction_grid``
  cuts the Uehara search in proportion.
- ``evaluate_constraints`` (``otex.optimization``) reads the pinch the
  plant reaches (new ``DesignResult.pinch_evap`` / ``pinch_cond``) for
  the mixture cycles, whose separator can sit above the warm-water
  outlet; the outlet rule it used for every cycle rejected every
  mixture design.
- ``SobolAnalysis`` runs its samples in parallel, as the Monte Carlo
  analysis does (``UncertaintyConfig.parallel`` / ``n_workers``). One
  sample takes about 0.05 s with closed Rankine, 0.7 s with Kalina and
  1.8 s with Uehara (each designs the cycle along both exchangers), and
  the Saltelli scheme asks for ``n_samples * (n_params + 2)`` of them:
  12288 with the defaults.
- Performance. A cycle object keeps the states of the design points it
  has solved, and the design search solves all candidate states of all
  sites together. The computation of a regional run of 2103 sites over
  one year with nine designs (synthetic seawater, one core of a machine
  shared with other jobs) takes about 11 minutes with Kalina, 10 with
  Uehara and 5.5 with closed Rankine; the wider drop search of this
  release adds 9 % (closed Rankine) to 24 % (Kalina) to the time of the
  2-5 K search of before. With the 0.5.3 code the Kalina and Uehara runs
  had not finished the first of their nine designs after 25 minutes.
- ``01_quickstart.ipynb``, ``docs/tutorials/quickstart.md`` and the
  ``docs/index.md`` example now set ``dist_shore`` / ``eff_trans`` before
  sizing; the tutorial shows real output; the index example passes
  arrays and a distance to shore so it runs as written.
- The documentation states that CMEMS and HYCOM runs of one region need
  separate ``output_dir``s, and gives measured run times for the
  Kalina / Uehara cycles and the per-site optimiser.

## [0.5.3] - 2026-07-26

### Fixed
- **Seawater-pump efficiency override was silently ignored** when set via
  the descriptive ``eff_sw_pump_hyd`` / ``eff_sw_pump_el`` keys.
  ``otex.plant.sizing.seawater_pipe_sizing`` only read the terse legacy
  form (``eff_hyd`` / ``eff_el``), so external callers overriding the
  descriptive name got no effect and the default 0.80/0.95 was used
  regardless. Both aliases are now emitted by
  ``OTEXConfig.to_dict`` and both are honoured by the sizing function,
  with a warning if they diverge.
- **Kalina evaporator sizing over-counted the recuperator preheat**,
  producing a Q_evap that was insensitive to the separator split ratio
  ``f``. The legacy expression ``m_NH3 * (h_3 - h_2)`` in
  ``evaporator_sizing`` used the enthalpy rise from pump exit all the
  way to separator vapour, effectively double-counting the recuperator
  duty. Fixed to use the actual evaporator delta
  ``m_basic * (h_evap_out - h_evap_in)`` when the cycle is Kalina;
  Rankine variants keep the legacy path unchanged. At default
  ``f=0.30`` P_net changes < 1 %; the fix restores the expected physical
  sensitivity to ``f``.

### Added
- **``otex/plant/kalina_optimizer.py``** — internal design-point
  optimiser for Kalina/Uehara cycles. Grid-searches
  ``(x_basic, f, ΔT_WW, ΔT_CW, T_pinch_evap, T_pinch_cond, p_cond_frac)``
  with an optional refinement pass to maximise net electrical output at
  a given seawater condition and gross-power target. Emulates the
  "flexible Matlab suite" approach of Ciappi et al. (2024) and closes
  the standing gap where OTEX under-predicted Kalina performance at
  externally-specified design points.
- **``inputs['p_evap_design']`` and ``inputs['p_cond_design']``**
  overrides in ``otex.plant.utils.saturation_pressures_and_temperatures``.
  Mixture-cycle sizing previously coupled ``p_cond`` to the basic-
  solution bubble pressure at ``T_cond`` — a defensible baseline but
  the reason OTEX's Kalina under-predicted sub-cooled absorber
  designs. The new overrides let external callers (or the internal
  optimiser) decouple ``p_cond`` from the basic-solution curve, which
  matches Ciappi's Kalina benchmark within 0.1 % at their published
  ``(x=0.82, f=0.30, ΔT=2.2)`` design point when
  ``p_cond_design ≈ 0.5 × P_sat(basic, T_cond)`` is used.
- **``scripts/benchmark_literature.py``** — single-site benchmark
  harness comparing OTEX against Bernardoni et al. (2019), Ciappi
  et al. (2024) Rankine and Kalina configurations, and Yeh et al.
  (2005). Includes a ``BERNARDONI_2019`` custom cost scheme so the
  economic comparison uses the paper's own coefficients.

### Validated
- **Bernardoni 2019 (NH3 Rankine, onshore, 3.936 MW gross)**:
  OTEX matches P_net within 0.0 %, LCOE within +2.5 %, and CAPEX
  within −1.9 % when using the paper's own physical inputs
  (pinch = 2.84 K, K_L = 55) and the ``BERNARDONI_2019`` cost scheme.
- **Ciappi 2024 Rankine NH3 (offshore, 1.7 MW gross)**: OTEX matches
  P_net within −1.2 % at the paper's design point.
- **Ciappi 2024 Kalina (offshore, x=0.82, f=0.30)**: with the F.1
  ``p_cond_design`` override the gap closes to −0.1 %; the internal
  Kalina optimiser exceeds the paper's reported net power by +16.3 %
  when allowed to search over all design variables, suggesting the
  paper's stated design point is not itself an optimum.

## [0.5.2] - 2026-07-22

### Changed
- **``build_sites`` now uses the ocean dataset's native grid directly
  when ``cmems_verify=True`` (Option C architectural refactor).**
  Previously ``_build_part`` generated a uniform GEBCO-derived grid via
  ``_make_grid`` and then post-filtered/snapped to CMEMS cell centres
  in an outer step; that snap-and-dedup pattern extended cleanly to
  CMEMS's symmetric 1/12° grid but broke on HYCOM GLBy0.08's
  asymmetric ~0.04° lat × 0.08° lon grid (site keys landed off-cell
  and ``data_processing`` silently dropped them). ``_build_part`` now
  dispatches directly to ``cmems_valid_mask`` or ``hycom_valid_mask``
  based on ``data_source`` and seeds the site list from the dataset's
  own ``(lon, lat)`` arrays — no snap step, no cross-grid drift, no
  duplicates. The uniform ``_make_grid`` path is retained for the
  ``cmems_verify=False`` fallback.

### Added
- **HYCOM support for ``cmems_verify=True``** via new
  ``otex/data/hycom_mask.py`` (symmetric counterpart to
  ``cmems_mask.py``). Uses the HYCOM OPeNDAP endpoint to fetch a
  single-time, single-depth ``water_temp`` snapshot and derive the
  valid-ocean mask. Cached under ``$OTEX_CACHE_DIR/hycom_mask/``.
- ``data_source`` and ``hycom_year`` parameters plumbed through
  ``regional.run_regional_analysis`` → ``load_sites`` → ``build_sites``
  so a HYCOM run picks the correct mask backend automatically.

### Fixed
- HYCOM regression introduced silently in 0.5.1: the CMEMS-specific
  mask was being applied to HYCOM runs, filtering HYCOM sites against
  a grid they don't live on. Bahamas HYCOM went from ~2600 valid
  candidates down to ~11. Fixed as part of the Option C refactor —
  each dataset is now filtered against its own mask.

### Validated
- **CMEMS Bahamas E2E**: ``build_sites`` emits 2596 sites, all 2596
  land in ``Time_series_data_*.h5`` (perfect match, 6.27 min runtime).
- **HYCOM Bahamas alignment**: ``build_sites`` emits 6180 sites
  (2.4× the previous count thanks to HYCOM's asymmetric native grid),
  all 6180 provably in the HYCOM valid-cell set by direct emulation of
  ``download_data`` + ``_extract_year_data`` (0 mismatches). Full-year
  E2E was blocked by a transient HYCOM OPeNDAP timeout during the year
  download (server-side, not a correctness issue).

## [0.5.1] - 2026-07-22

### Fixed
- **``build_sites`` CMEMS mask now aligns with the run-time CW inlet
  depth, not the hardcoded 1062 m default.** In 0.5.0 the mask was
  always sampled at ``1062.44 m`` — correct for a default single-depth
  run, but silently misaligned when a user changed
  ``SeawaterPipes.cw_inlet_length`` from the default. Sites valid at
  the actual queried depth could be dropped (or, less commonly,
  unusable sites survive) if that depth differed from 1062 m.
  ``regional.run_regional_analysis`` now forwards
  ``cmems_verify_depth=float(inputs['length_CW_inlet'])`` to
  ``load_sites`` / ``build_sites``, so the mask is sampled on the same
  CMEMS depth level the downstream ``download_data`` will query.

- **``filter_sites_by_cmems_mask`` now snaps candidate coordinates to
  the nearest CMEMS grid centre.** End-to-end validation of the 0.5.0
  fix revealed that only ~11 % of mask-verified candidates were
  reaching ``Time_series_data_*.h5`` (Bahamas: 2618 verified sites,
  but only 290 survived ``data_processing``). Root cause: OTEX's
  ``_make_grid`` places candidates on multiples of ``1/12°`` measured
  from the region bbox origin, but the CMEMS native grid has a global
  half-cell offset (~9 km at the equator), so the exact ``(lon, lat)``
  lookup in ``cmems._extract_year_data`` missed almost every
  candidate. ``filter_sites_by_cmems_mask`` now replaces each surviving
  site's coordinates with the actual CMEMS cell centre (rounded to 3
  decimals to match the downstream lookup rounding) and deduplicates
  when multiple GEBCO candidates snap to the same cell.

- **``cmems._extract_year_data`` now rounds coordinates at float64
  precision instead of float32.** Pre-existing bug uncovered by the
  same E2E validation: the CMEMS netCDF stores ``longitude`` and
  ``latitude`` as float32, and ``np.round(<float32>, 3)`` returned the
  nearest float32 to X.XXX — which for values like ``23.833`` is
  ``23.83300018310547`` because 23.833 has no exact float32
  representation. The ``sites_dict`` lookup key downstream promotes
  that value to float64 preserving the ~1e-7 offset, while the
  site-side keys — built from float64 coordinates — round cleanly to
  ``23.833``, so the two never matched. Coordinates are now upcast to
  float64 *before* rounding so both sides align.

Together these three fixes make ``build_sites`` output the exact set
of sites ``data_processing`` will populate: no silent NaN-drop
downstream. End-to-end regression on Bahamas at defaults: 2618
mask-verified sites in → 2618 sites out (was 290 in 0.5.0).

### Added
- ``build_sites`` docstring now documents the interaction with the
  formal per-site optimiser (``optimization`` package), which sweeps
  ``depth_CW`` inside ``DepthLimits`` (default 600-3000 m): optimiser
  callers should either pass ``cmems_verify_depth`` set to the deepest
  depth the search will visit or disable the pre-filter with
  ``cmems_verify=False`` and let the on-the-fly NaN mask handle
  candidate depths individually.

## [0.5.0] - 2026-07-22

### Changed
- **``build_sites`` now pre-filters candidates against the CMEMS grid
  mask by default.** Previously, ``data.sites.build_sites`` returned
  every GEBCO ocean cell in the region's bbox that met the depth
  window. On regions with complex bank/channel bathymetry (Bahamas,
  Maldives, Marshall Islands…) up to ~93 % of those candidates landed
  in CMEMS cells that GLORYS12v1 marks as land or above the model
  seafloor, and ``data_processing`` silently dropped them as NaN. The
  reported site count for Bahamas at defaults was ``290`` — pyOTEC
  reports ~1342 for the same domain because its bundled
  ``CMEMS_points_with_properties.csv`` is CMEMS-grid-aligned by
  construction. This asymmetry was reported by a user comparing the
  two frameworks.

  ``build_sites`` now downloads a single-time, single-depth CMEMS
  ``thetao`` snapshot at ``cmems_verify_depth`` (default ``1062.44 m``,
  matching ``SeawaterPipes.cw_inlet_length`` and pyOTEC's
  ``length_CW_inlet``), extracts its boolean valid-cell mask, and
  discards GEBCO candidates that fall on CMEMS-invalid cells. The
  mask is cached under ``$OTEX_CACHE_DIR/cmems_mask/`` so subsequent
  (and offline) calls are free.

  For Bahamas at defaults the pool now returns ``2618`` sites —
  the remaining gap vs pyOTEC (~1342) is explained by OTEX's wider
  admin-0 bbox with a 2° offshore buffer.

  Opt out with ``build_sites(..., cmems_verify=False)`` (matches the
  0.4.x behaviour). The graceful fallback still handles missing
  ``copernicusmarine`` / CMEMS credentials with a ``RuntimeWarning``
  and returns the un-filtered pool.

### Added
- ``otex.data.cmems_mask`` — new module exposing
  ``cmems_valid_mask(west, east, south, north, depth_m, refresh=False)``
  and ``filter_sites_by_cmems_mask(sites, ...)``. Both cache the
  downloaded snapshot per ``(bbox, depth)`` tuple under
  ``$OTEX_CACHE_DIR/cmems_mask/`` for offline reuse on HPC compute
  nodes.
- ``build_sites`` gained ``cmems_verify: bool = True`` and
  ``cmems_verify_depth: float = 1062.44`` keyword arguments. Both are
  part of the on-disk cache key so verified and unverified pools are
  cached independently.

## [0.4.1] - 2026-07-08

### Fixed
- **Rankine Hybrid cycle produced identical results to Rankine Closed.**
  ``core.cycles.RankineHybridCycle`` computed a full 8-state hybrid
  (closed primary + open flash secondary) via
  ``calculate_cycle_states``, but ``plant.utils.enthalpies_entropies``
  routed the hybrid through the same ``h_1..h_4``-only branch as a plain
  closed Rankine (states 5-8 of the flash-steam secondary were silently
  dropped). Every downstream sizing/LCOE call therefore reduced to the
  closed-cycle result, and the two cycles emitted byte-different h5
  files with numerically identical ``LCOE_nom`` and ``p_net_nom``.

### Added
- ``Efficiencies.hybrid_secondary_boost`` (default ``0.10``) — the
  design-time power uplift attributed to the flash-steam secondary
  turbine (midpoint of the 8-15 % range documented in
  ``RankineHybridCycle``). Exposed in the parameters dict as
  ``inputs['hybrid_secondary_boost']`` so uncertainty and sensitivity
  studies can sweep it.
- ``plant.utils.enthalpies_entropies`` now has an explicit ``hybrid``
  branch that tags the returned enthalpies with
  ``cycle_type='rankine_hybrid'``.
- ``plant.sizing.otec_sizing`` applies ``_hybrid_boost`` **only** to
  ``p_gross`` inside the ``p_net`` formula — the primary evaporator,
  condenser and pump sizing use the un-boosted rating, so CAPEX stays
  identical to the corresponding closed Rankine. The hybrid advantage
  therefore materialises purely as ~10-15 % more electrical output at
  the same capital cost, and LCOE drops by roughly the boost factor.
- ``scripts/regenerate_paper_figure_2.py`` and
  ``scripts/regenerate_paper_figure_3.py`` — reproducible scripts that
  rebuild the case-study figures from
  ``Data_Results/Cuba/Time_series_data_Cuba_*.h5``.

## [0.4.0] - 2026-07-08

### Changed
- **Licence: MIT → Mozilla Public Licence v. 2.0 (MPL-2.0).** Resolves a
  licence-consistency issue raised by SoftwareX editorial review:
  portions of OTEX (six files under ``otex/plant/``, ``otex/economics/``
  and ``otex/data/``) derive from Langer et al.'s pyOTEC
  (https://github.com/JKALanger/pyOTEC), which is licensed under
  EUPL-1.2 and requires derivative works to adopt a compatible licence.
  MPL-2.0 is explicitly listed as EUPL-1.2-compatible in the EUPL Art. 5
  Appendix, and preserves file-level integration into Apache-2.0
  downstreams (e.g. the ESFEX energy-systems framework). See
  ``NOTICE`` for full attribution and licence-compatibility rationale.
- ``LICENSE`` file added (canonical MPL-2.0 text, was missing).
- ``NOTICE`` file added, listing pyOTEC-derived files and reproducing
  the required attribution.
- ``README.md``, ``pyproject.toml`` (both the ``license`` field and the
  OSI classifier) updated to declare MPL-2.0.

### Fixed
- **PyPI project links** now point to the canonical repository. The
  ``[project.urls]`` table in ``pyproject.toml`` previously listed
  ``github.com/otex-dev/otex`` (which does not exist — PyPI users
  clicking *Repository* / *Issues* landed on a 404). The Homepage,
  Repository, Issues and (new) Changelog links now point to
  ``github.com/Net-Zero-Horizon/OTEX``. README CI/coverage badges and
  the ``git clone`` snippet, previously pinned to the personal fork
  ``msotocalvo/OTEX``, are also aligned to the canonical org repo.
- **CMIP6 delta cache-key alignment** (bundled from post-0.3.1
  work-in-progress). ``run_regional_analysis`` now derives its climate
  bbox from ``build_sites(studied_region, lat_max)`` so it matches the
  key ``hpc/warm_caches.py`` writes on the internet-capable login node.
  Without this, HPC compute nodes fell through to a (failing) network
  zarr fetch. Also adds ``zarr>=2.10,<3`` and ``gcsfs>=2023.1`` to core
  dependencies, since ``climate.ensemble_delta`` needs them to read
  Pangeo's Zarr archive.

## [0.3.1] - 2026-05-14

### Fixed
- Uncertainty / sensitivity analysis silently hard-coded the
  thermodynamic configuration to ``rankine_closed`` + ``ammonia`` +
  ``offshore``. Calling :class:`MonteCarloAnalysis`,
  :class:`TornadoAnalysis` or :class:`SobolAnalysis` against any
  other cycle (Kalina, Uehara, Open / Hybrid Rankine), working
  fluid, or onshore installation produced LCOE uncertainty bounds
  for the *wrong* plant — the per-simulation worker rebuilt
  ``inputs`` via ``parameters_and_constants(p_gross=..., cost_level=...)``
  with no other arguments, so the default cycle / fluid / install
  came back regardless of what the user requested.
  ``cycle_type``, ``fluid_type``, ``installation_type`` and
  ``use_coolprop`` are now first-class parameters on every
  uncertainty / sensitivity class and are forwarded into the
  per-simulation arg tuple consumed by ``_run_single_simulation``.

## [0.3.0] - 2026-05-14

### Added
- **Mode Inverso — per-site formal design optimisation.** A second
  operation mode parallel to the existing forward pipeline. Instead
  of asking *"what's the LCOE if I install P_gross MW?"*, the new
  ``otex-regional-optimal`` command answers *"what plant design
  minimises LCOE at each site?"*. The optimiser solves a 4-D
  continuous NLP per site over ``x = (p_gross, dT_WW, dT_CW,
  depth_CW)`` via L-BFGS-B on a normalised [0,1] cube, with a
  quadratic penalty method on both physical constraints (pinch
  points, pipe diameter, parasitic ratio, bathymetric fit, ΔT
  margin) and **user-supplied exogenous caps** (max AEP, CAPEX,
  p_net, p_gross, or parasitic ratio) — at least one user cap is
  required for an interior optimum because OTEX's modelled cost
  function is monotone in p_gross. Categorical choices (cycle,
  fluid, installation type) stay exogenous. The optimiser uses a
  warm-start that respects the active user cap to converge 3-10×
  faster than from the box centre. New module ``otex.optimization``
  (``DesignVector``, ``SiteContext``, ``UserConstraints``,
  ``evaluate``, ``optimize_site``, ``run_regional_optimization``).
  Tutorial: ``docs/tutorials/optimal_sizing.md``. End-to-end smoke
  on Jamaica 2020-2023 with ``--max-p-gross-MW 120 --no-coolprop``:
  242/242 sites feasible in 87 s (0.36 s/site), median LCOE 22.63
  ¢/kWh vs 24.97 in forward mode @ 100 MW fixed (−8.6 %).
- **CMIP6 climate-scenario support** (delta-method downscaling).
  ``run_regional_analysis`` accepts a non-historical scenario
  (``ssp126``/``ssp245``/``ssp370``/``ssp585``) plus a target year;
  OTEX pulls thetao deltas from a 3-model GCM ensemble
  (``MPI-ESM1-2-LR``, ``EC-Earth3``, ``CanESM5``) via the public
  Pangeo CMIP6 Zarr archive on Google Cloud, interpolates them onto
  each site's coordinates, and adds them to both the warm and cold
  CMEMS time series before the off-design analysis runs. Output
  files include a ``_<scenario>_<target_year>`` suffix; default
  ``historical`` is a no-op equivalent to the 0.2.0 pipeline.
  - New module :mod:`otex.data.climate` (``fetch_thetao_mean``,
    ``compute_delta_field``, ``ensemble_delta``, ``delta_at_points``).
  - New :class:`otex.config.ClimateConfig` and three CLI flags:
    ``--climate-scenario``, ``--climate-year``, ``--climate-models``.
  - Per-(model, scenario, period, depth, bbox) Pangeo slices are
    cached as Parquet under ``~/.otex/cache/cmip6/`` so subsequent
    runs are sub-millisecond.
  - Smoke test on Jamaica 2020-2023 under SSP2-4.5 / 2050: median
    LCOE drops 5.6% vs the historical baseline because surface
    warming (+1.0 °C) outpaces 1062 m warming (+0.3 °C), widening
    ΔT and raising AEP by ~1.8%.

### Performance
- ``otex.data.cmems._extract_year_data`` rewritten to drop the
  ``np.hstack``-per-match pattern that was O(M²) in memory ops.
  Matches are accumulated into Python lists and concatenated once
  at the end; T_water is now sliced with a single fancy-index
  operation instead of one slice per cell. **6× faster** on a
  200×200 grid with ~2000 matched sites (1.76 s → 0.30 s),
  scales linearly with grid size.

### Added
- End-to-end regression test
  ``TestRegionalPipelineE2E::test_run_regional_analysis_full_pipeline``
  exercises the full ``run_regional_analysis`` path with synthetic
  CMEMS NetCDFs. Runs in ~5 seconds, asserts CSV schema, multi-year
  columns, output_dir routing, and per-(site, year) row counts.

### Changed
- ``scripts/regional_batch.py::run_region`` is now a thin wrapper
  around ``otex.regional.run_regional_analysis``. Removed ~90 LOC
  of duplicated pipeline code, plus two pre-existing bugs that
  would have surfaced in non-default usage:
  - ``parent_dir = os.getcwd() + 'Data_Results/'`` (missing path
    separator).
  - ``pd.read_csv('CMEMS_points_with_properties.csv', ...)``
    referencing the bundled CSV that was deleted in 0.2.0.
- ``scripts/regional_analysis.py`` deleted entirely — was a stale
  duplicate of ``otex.regional.run_regional_analysis`` with a
  docstring still referencing the removed bundled CSV. Use
  ``from otex.regional import run_regional_analysis`` directly.

### Fixed
- ``otex.data.cmems.download_data`` ignored its ``new_path`` argument
  and always wrote NetCDFs to ``Data_Results/<region>/`` relative to
  the current working directory. Both ``copernicusmarine.subset``
  call sites now forward ``new_path`` directly, and the directory is
  created up front. Worked by accident in the default
  ``regional.py`` flow because that path matched; broke any caller
  using a custom output directory (HPC scratch dirs, batch scripts
  with ``--output-dir``, tests). Regression test added.

## [0.2.0] - Multi-year simulations + on-demand site catalog

### Added

#### On-demand region & site catalog (replaces bundled CSVs)
- New :mod:`otex.data.regions` — resolve country/territory by name or ISO
  3166-1 alpha-2/alpha-3 against Natural Earth admin-0 boundaries.
  Multi-part regions that cross the antimeridian (e.g. Fiji) yield
  multiple :class:`BBox` parts automatically.
- New :mod:`otex.data.bathymetry` — fetch ETOPO 2022 1-arcmin
  bathymetry subsets via NOAA NCEI THREDDS OPeNDAP, cached locally
  per-bbox in ``~/.otex/cache/bathymetry/``.
- New :mod:`otex.data.coastline` — distance-to-shore via Natural Earth
  1:50m coastlines, densified to ~2 km point cloud, KDTree on the
  unit-sphere. ±1 km accurate, sub-millisecond per query after warmup.
- New :func:`otex.data.build_sites` — builds the OTEC site DataFrame
  on demand for a region / bbox / polygon, with caching at
  ``~/.otex/cache/sites/<key>.parquet``.
- New :mod:`otex.data.demand` — multi-source electricity demand
  lookup. Tries Our World in Data first (bulk CSV, ~9 MB cached
  once locally), falls back to the World Bank Open Data API
  (``EG.USE.ELEC.KH.PC × SP.POP.TOTL``). Both sources are free and
  require no authentication. Used by ``regional_batch.py`` for
  demand-driven plant sizing.

#### Multi-year simulations
- **Multi-year simulations.** `DataConfig` now accepts `year_start` and
  `year_end` (inclusive). The thermal/oceanographic pipeline reads N years
  of NetCDFs, concatenates them along the time axis, and propagates a
  continuous `DatetimeIndex` through the rest of the analysis.
  - CLI: `otex-regional --year-start 2020 --year-end 2022`.
  - Loader validates that the SAME sites appear in every year of the
    configured range; mismatches raise a clear error pointing at the bad
    year so users know which NetCDF to re-download.
- **NPV-based LCOE** (`otex.economics.lcoe_npv`). Replaces the legacy CRF
  annualisation when `n_years > 1` with explicit per-year discounted
  cashflows. Inputs from the simulated window are extrapolated cyclically
  to the project lifetime.
- **Configurable degradation models** (`DegradationConfig`):
  `constant`, `logistic`, and `step`.
- **Configurable OPEX escalation** (`OpexEscalationConfig`):
  `flat`, `fixed_rate`, and `indexed`.
- New helper module `otex.economics.timeseries` with
  `aggregate_p_net_by_year()` and `annual_energy_kwh()` (leap-year aware).
- Multi-year aware regional outputs:
  - `OTEC_sites_*.csv` gains `LCOE_legacy`, `AEP_min`, `AEP_p50`,
    `AEP_max`, and `AEP_std` columns when `n_years > 1`.
  - New per-(site, year) CSV `OTEC_sites_yearly_*.csv` for diagnostic
    plotting.
- HYCOM backend gains the same multi-year loop; runs that span multiple
  experiment epochs (e.g. reanalysis ↔ analysis) resolve the right
  experiment per year.

### Removed
- **All bundled CSV catalogs.** The wheel ships no static data
  catalog any more:
  - `CMEMS_points_with_properties.csv` (9.7 MB site grid) → replaced
    by :func:`otex.data.build_sites` (ETOPO 2022 + Natural Earth).
  - `download_ranges_per_region.csv` (region bboxes) → replaced by
    :func:`otex.data.regions.resolve_region` (Natural Earth admin-0).
  - `country_demand.csv` (electricity demand by country) → replaced
    by :func:`otex.data.demand.fetch_demand_TWh` (OWID + World Bank).

### Changed
- :func:`otex.data.load_sites` now requires a ``region`` argument
  (the legacy zero-arg call returned a 218 k-row global DataFrame
  built from the now-deleted CSV). Pass a country name / ISO code
  and optionally ``min_depth`` / ``max_depth``.
- ``run_regional_analysis`` calls ``load_sites(region, ...)`` with
  the depth filter from ``DepthLimits`` instead of slicing a bundled
  global catalog.
- ``cmems.download_data`` and ``hycom.download_data`` resolve region
  bboxes via Natural Earth at runtime; they no longer read the
  deleted bbox CSV.
- Computed ``water_depth`` and ``dist_shore`` will differ slightly
  from the legacy CSV values (~5-10 % typical) because the
  underlying bathymetry source changed (ETOPO 2022 instead of the
  unspecified source used to build the original CSV). Downstream
  LCOE values for the same site may shift on the order of 1-2 %
  for that reason alone.
- **Minimum Python version raised to 3.10.** Python 3.9 reached
  end-of-life in October 2025 and started showing numpy/PyTables
  binary-compatibility issues on the 0.2.0 dependency set.
- `time_resolution` default in `DataConfig` is now `'24h'` (lowercase) to
  match pandas ≥ 2.2 frequency aliases. Previously this raised
  `ValueError: Invalid frequency: H` on modern pandas installs.
- Cache filenames produced by `data_processing()` and the off-design
  time-series writer use the multi-year label (`2020-2022`) when
  applicable. Single-year filenames are unchanged.
- `otex/analysis/visualization.py` axis labels for OPEX changed from
  `'OPEX ($/year)'` to `'OPEX ($/yr, lifetime-avg)'` to reflect that
  multi-year OPEX is the lifetime-discounted average.

### Deprecated
- `DataConfig.year` and the `year=` parameter on
  `parameters_and_constants()` / `get_default_config()` /
  `run_regional_analysis()`. They still work but emit a
  `DeprecationWarning`. Use `year_start`/`year_end` instead.
- `lcoe_time_series()` without a `timestamp` argument (legacy CRF path).

### Notes
- **Single-year LCOE is unchanged.** The NPV path is only triggered when
  `n_years > 1`, so existing single-year case studies produce the same
  numbers as 0.1.x.

## [0.1.4.2] - 2026-05-04

### Fixed
- The bundled reference CSVs were ignored by `.gitignore` (`*.csv`),
  so they were never tracked in git and consequently absent from CI
  builds even after the `package-data` rule was corrected in 0.1.4.1.
  The wheel now actually contains them.

## [0.1.4.1] - 2026-05-04

### Fixed
- Bundled CSV data files (`download_ranges_per_region.csv`,
  `CMEMS_points_with_properties.csv`) were missing from every wheel
  since 0.1.0 because the `package-data` rule was declared on the
  `otex` package instead of the `otex.data` sub-package. Loading the
  region database from a pip-installed copy now works.

## [0.1.4] - 2026-05-04

### Fixed
- Kalina and Uehara turbines no longer violate the Carnot limit
  (entropy-balance replaces the prior latent-heat approximation).
- Antoine coefficients for the NH3-H2O mixture properties replaced
  with NIST log10(P_bar) form.
- Rankine Open Q_evap (was inflated by the inherited base-class
  formula) and Hybrid heat-flow direction corrected.

### Changed
- Uehara rewritten as a faithful single-loop separator / 2-stage
  turbine / regenerator / absorber topology (Uehara & Ikegami, 1990).
- Kalina rewritten as faithful KCS-11 with exact mass and energy
  balances at the separator and recuperator.
- Mixture cycles now use the basic-solution bubble point for
  p_evap / p_cond instead of the pure-NH3 saturation pressure.

## [0.1.3] - 2026-05-01

### Added
- **Site-screening (siting) layers** (`otex.data.siting`)
  - Protected areas exclusion via WDPA (April 2026 snapshot, IUCN I-IV strict
    categories, configurable buffer)
  - Shipping-lane exclusion via World Bank Global Vessel Density (P95 cutoff,
    configurable buffer)
  - Seismic hazard cost multiplier via GEM Global Seismic Hazard Map
    (PGA at 475-yr return period, applied to CAPEX)
  - Tropical-cyclone cost multiplier via NOAA IBTrACS v04 (track frequency
    within 100 km, applied to OPEX)
  - On-demand download of all four global datasets to `~/.otex/siting_cache/`
    with auto-extraction of zipped distributions; subsequent runs reuse cache
  - `SitingConfig` dataclass for tuning (buffers, percentile cutoff, weights,
    normalisation references); fully off by default for backward compatibility
  - `scripts/build_siting_layers.py` CLI to pre-compute the enriched site CSV
  - Lazy import of geopandas/rasterio so the core install stays lean; install
    geospatial extras with `pip install otex[siting]`
  - Wiring in `otex.regional.run_regional_analysis` to apply hard exclusions
    and stuff per-site hazard arrays into the cost pipeline; multipliers
    applied in `otex.economics.costs.capex_opex_lcoe`
- HYCOM data source support (`otex.data.hycom`)
  - Download ocean temperature data via OPeNDAP (no authentication required)
  - Reanalysis (GLBv0.08/expt_53.X, 1994–2015) and analysis (GLBy0.08/expt_93.0, 2019–2024) experiments
  - 40 standard depth levels, 0.08° spatial resolution
  - Automatic experiment selection based on year
  - CMEMS-compatible NetCDF output (drop-in replacement)
  - `data_source='HYCOM'` parameter in `run_regional_analysis()`
- Uncertainty analysis module (`otex.analysis`)
  - Monte Carlo analysis with Latin Hypercube Sampling
  - Sobol global sensitivity analysis (requires SALib)
  - Tornado diagram analysis
  - Visualization functions for all analysis types
- CLI script for uncertainty analysis (`scripts/uncertainty_analysis.py`)
- Comprehensive documentation
  - Installation guide with CMEMS setup
  - Quick start tutorial
  - Regional analysis tutorial
  - Uncertainty analysis tutorial
  - API reference structure
- CONTRIBUTING.md with development guidelines
- This CHANGELOG.md

### Changed
- Enhanced README.md with badges, better structure, and examples

## [0.1.0] - 2024-01-30

### Added
- Initial release of OTEX
- Core thermodynamic cycle models
  - Rankine closed cycle
  - Rankine open cycle
  - Rankine hybrid cycle
  - Kalina cycle
  - Uehara cycle
- Working fluid support
  - Ammonia (polynomial and CoolProp)
  - R134a, R245fa, Propane, Isobutane (CoolProp)
- Plant sizing module
  - Component sizing (turbine, heat exchangers, pumps)
  - Seawater pipe design
  - Off-design performance analysis
- Economic analysis
  - CAPEX calculation by component
  - OPEX estimation
  - LCOE calculation
  - Onshore vs offshore cost models
- Data integration
  - CMEMS oceanographic data download
  - NetCDF processing
  - Multi-depth temperature profiles
- Configuration management
  - Centralized configuration with dataclasses
  - Legacy compatibility layer
- Regional analysis script
- Global analysis script
- Test suite with pytest

### Based On
- Original pyOTEC methodology by Langer et al. (2023)

## Version History

| Version | Date | Highlights |
|---------|------|------------|
| 0.1.0 | 2024-01-30 | Initial release |

---

## Upgrade Guide

### Upgrading to 0.2.0 (when released)

The uncertainty analysis module is fully backwards compatible. No breaking changes.

To use the new features:

```python
# New imports
from otex.analysis import (
    MonteCarloAnalysis,
    UncertaintyConfig,
    TornadoAnalysis,
    SobolAnalysis,
    plot_histogram,
    plot_tornado
)
```

Install optional dependency for Sobol analysis:
```bash
pip install SALib>=1.4.0
```

---

[Unreleased]: https://github.com/Net-Zero-Horizon/OTEX/compare/v0.6.5...HEAD
[0.6.5]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.6.5
[0.6.0]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.6.0
[0.5.3]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.5.3
[0.5.2]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.5.2
[0.5.1]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.5.1
[0.5.0]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.5.0
[0.4.1]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.4.1
[0.3.1]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.3.1
[0.3.0]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.3.0
[0.2.0]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.2.0
[0.1.4.2]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.1.4.2
[0.1.4.1]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.1.4.1
[0.1.4]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.1.4
[0.1.3]: https://github.com/Net-Zero-Horizon/OTEX/releases/tag/v0.1.3
