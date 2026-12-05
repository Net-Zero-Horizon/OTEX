# Verification and validation

OTEX is checked in two separate ways, following ASME V&V 20 (2009) and
Oberkampf & Roy (2010):

- **Verification**: OTEX solves its own equations correctly. The reference
  is an exact solution or an independent calculation with the same inputs.
- **Validation**: those equations describe real plants. The reference is a
  measurement, and OTEX runs with the measured conditions. The comparison
  error is judged against the uncertainty of the measurement and of the
  inputs.

A comparison with another model whose inputs are not all published is
neither: the missing inputs can be tuned to any agreement. OTEX therefore
has no benchmark against published plant designs.

## Verification

The test suite (`tests/`) checks, among others:

| Quantity | Reference |
|---|---|
| Pure working fluids | CoolProp: saturation, enthalpy, entropy, density |
| Closed Rankine pump and turbine work, five fluids | Direct CoolProp calculation, within 0.1 % |
| Ammonia-water mixture | M-PROPATH check values of Ibrahim & Klein (1993); Tillner-Roth & Friend (1998) bubble pressures |
| Kalina and Uehara states | Ikegami, Yasunaga & Harada (2006), ideal machines |
| All cycles | First law at design and every hour of operation; Carnot limit |
| Heat exchangers | Log-mean temperature difference; epsilon-NTU in operation |
| Seawater | UNESCO EOS-80 density; Sharqawy et al. (2010) viscosity against IAPWS 2008 |
| Pipe friction | Colebrook equation, within 1 % |

## Validation

`scripts/validation_cases.py` reproduces the numbers below.

### Density head of the cold-water pipe

OTEC-1 (Hawaii, 1980-81; Hoshide et al. 1983, pp. 17 and 122): with the
pumps stopped, the cold-water sump stood 3 ft (0.91 m) below the sea, for an
intake at 2200 ft and seawater at 25.3 / 5.4 °C. The level is given to the
foot (±0.15 m).

| | Depression [m] | Error [m] |
|---|---|---|
| Measured | 0.91 ± 0.15 | |
| Integral of the WOA23 profile at 19.5 N, 156.5 W | 0.95 | +0.04 |
| OTEX (warm-layer table, `otex.plant.pipes.density_head`) | 0.70 | −0.21 |

The physics is right: the density integral of the climatological profile
reproduces the measurement. OTEX's table of median warm-layer thicknesses
(`scripts/warm_layer_from_woa.py`) leaves the Hawaiian site, whose warm layer
is thicker than the tropical median, 2.1 kPa short. That is within the
scatter of the table (80 % of the tropical sites within 2.4 kPa at 1000 m).

### Open cycle

NELHA 210 kW open-cycle plant (Hawaii; Vega 1997, Appendix A): means of a
60-minute record in November 1996, with stated instrument precision.

| Quantity | Measured | OTEX |
|---|---|---|
| Isentropic drop between the turbine pressures (2512 / 1362 Pa) | 80.6 ± 0.7 kJ/kg | 80.58 kJ/kg |
| Steam from the warm-water flow and temperature drop | 3.41 kg/s ± 1.6 % | 3.416 kg/s |
| Approach, warm-water outlet to turbine inlet | 1.32 K | 1.00 K (default pinch) |
| Turbine efficiency | 82 % | 82 % (default) |
| Vacuum system | 35 kW with four centrifugal stages (1994), 17 % of the gross; 55 kW in 1996 | 5 % of the turbine power (default) |

The flash and the expansion are validated. The vacuum system is a parameter
rather than a model check. In 1996 the plant ran its fourth stage on an
inefficient positive-displacement compressor, which added about 20 kW (Vega
1997, p. 8), and it condensed in direct contact, which releases the gases of
the cold water as well. The SERI design of a 1 MW plant (Penney et al. 1984,
Table 2) needs 9.5 % of the gross power with 80 % efficient compressors and
direct contact, 5 % for the gases of the warm water and its air leaks.
OTEX's open cycle condenses on a surface, so only the warm water meets the
vacuum, and its default is that 5 %. The hybrid's desalination stage has no
turbine, so its vacuum system goes with the warm-water flow: 80 kW of
centrifugal compressors for the 6156 kg/s of Vega's 1.8 MW design (Vega
2023, Appendix 6, section 7), 4.4 % of that plant's gross power. The
uncertainty analysis samples both up to 3.4 times the default, the ratio of
NELHA's 17 % to 5 %.

### Uehara cycle

Saga University 30 kW Uehara plant (Ikegami, Yasunaga & Harada 2006, pp.
32-38): a 5-hour steady run with a basic solution of 0.95 NH3 at 2.07 kg/s,
which takes 1684 kW in the evaporator from 17.3 °C (Figs. 9-10) and reaches
the separator at about 906 kPa. The duty rests on a 2.1 K warm-water drop
measured to ±0.1 K per sensor, so it is known to ±7 %.

| Vapour fraction at the separator | |
|---|---|
| Measured, vapour and solution flowmeters (Table 4) | 0.573 ± 0.01 |
| Measured, from the lean-liquid composition 0.86 (Fig. 7) | 0.644 |
| OTEX, phase equilibrium at the evaporator duty (Ibrahim & Klein 1993) | 0.657 ± 0.046, at 26.5 °C |

Equilibrium agrees with the fraction from the lean-liquid composition, and
its lean liquid (0.855 NH3 at 26.5 °C) with the measured one. The
flowmeters give 13 % less vapour, outside the uncertainty of the duty; the
two measurements disagree with each other by more than their stated
precision, and Yasunaga, Ikegami & Monde put the flowmeter shortfall down to friction
in the separator mesh without measuring it. These data do not settle whether
a real separator falls short of equilibrium, which OTEX assumes for its
Kalina and Uehara plants. The 27.2 °C and 891.9 kPa of p. 36 are the
first-turbine inlet, about 0.7 K warmer than the liquid in the separator;
equilibrium there (0.714) needs 50 kJ/kg more heat than the evaporator
delivered.

### Heat exchangers

OTEX takes the overall heat-transfer coefficients (U) and the seawater-side
loss coefficient (K_L at the heat-exchanger velocity) as inputs. Measured
values, at the design velocity of each unit unless noted:

| Unit | Seawater velocity [m/s] | U evaporator / condenser [kW/m²K] | Seawater ΔP [kPa] |
|---|---|---|---|
| OTEC-1 shell-and-tube, 40 MWt (PS-10; Hoshide 1983) | 1.7-1.8 | 2.8-3.4 / 1.8-2.8 | 18.6 (evaporator) |
| Nauru shell-and-tube (Ito et al. 1982) | 2 | ~4.0 / ~2.9 | — |
| Argonne 1 MWt units, fresh water (PS-2, PS-4, PS-7) | 1.4-2.0 | 4.1-9.0 / 2.5-7.6 | 14-21 (design) |
| Makai thin-foil plate, 100 kW (HNEI 2018-20) | 1.0 | — / 3.7-4.2 | 14-17 |
| Saga plates (Yasunaga et al. 2018, Table 2), over the tested velocities | 0.2-1.8 | 0.7-6.0 | 3-160 |
| Saga 30 kW plant (Ikegami et al. 2006) | 0.59 / 0.35 | 1.41 / 0.73 | — |
| Steam surface condensers, 1.8 MW open cycle (Vega 2023, App. 6 section 6) | — | — / 1.44 tube and shell (Toshiba), 2.2 compact channel (tested at NELHA) | 11.9 (tube and shell) |
| OTEX defaults | 1.0 | 4.5 / 3.5, steam 2.0 | 15 (K_L = 30) |

U and the pressure loss go together for each design. OTEX's default loss
is that of Makai's thin-foil units, whose condenser U is close to OTEX's.
The default uncertainty ranges (`get_default_parameters`) sample U over the
seawater units of this table (2.8-5.6 / 1.8-4.2 kW/m²K, steam condensers
1.4-2.2) and K_L from the shell-and-tube units (about 10) to the best Saga
plate (128). Sampled
independently, they also pair a high U with a low loss, which no measured
unit does.

### What cannot be validated

- **Net power of a closed-cycle plant.** No open source gives a complete
  measured operating point: Nauru (1981) reports gross and net power without
  the conditions, Mini-OTEC (1979) only headline figures, and Kumejima and
  Makai no plant data.
- **Costs.** No commercial plant has been built.

## References

- Hoshide, R. K., et al. (1983). OTEC-1 test operations experience. Final
  report, ETEC-82-19.
- Ikegami, Y., Yasunaga, T., Harada, H. (2006). Performance experiments on
  ocean thermal energy conversion system using the Uehara cycle. Bull. Soc.
  Sea Water Sci. Jpn. 60, 32-38.
- Ito, F., Takazawa, K., Terayama, T. (1982). J. JSME 85(764), 728-733.
- Lorenz, J. J., et al. (1981). OTEC-1 power system test program:
  performance of one-megawatt heat exchangers. ANL/OTEC-PS-10.
- Makai Ocean Engineering (2020). OTEC heat exchanger development,
  2018-2020. Hawaii Natural Energy Institute.
- Oberkampf, W. L., Roy, C. J. (2010). Verification and Validation in
  Scientific Computing. Cambridge University Press.
- Penney, T., Bharathan, D., Althof, J., Parsons, B. (1984). Open-cycle OTEC
  research: progress summary and a design study. SERI/TP-252-2331.
- Vega, L. A. (1997). Final report on accelerated life test of the USDOE
  OC-OTEC experimental system. DOE/CH/10539-T1.
- Vega, L. A. (2023). OTEC economics: an update. Appendix 6: 1.8 MW (gross)
  land-based OC-OTEC.
- Yasunaga, T., Ikegami, Y., Monde, M. Performance test of 30 kW OTEC
  system using ammonia/water as working fluid (effects of heat source
  temperature and flow rate). Institute of Ocean Energy, Saga University,
  section 4.1.
- Yasunaga, T., Noguchi, T., Morisaki, T., Ikegami, Y. (2018). Basic heat
  exchanger performance evaluation method on OTEC. J. Mar. Sci. Eng. 6, 32.
