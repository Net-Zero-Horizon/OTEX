# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Single-site benchmark of OTEX against published OTEC literature.

Runs `otec_sizing` + `capex_opex_lcoe` for the design point reported by
each reference and prints a side-by-side comparison.

Sources:
- Bernardoni, Binotti, Giostri (2019) Renewable Energy 132, 1018-1033
- Yeh, Su, Yang (2005) Ocean Engineering 32, 685-700
- Ciappi et al. (2024) IJHE 92, 1448-1462 [Rankine NH3 + Kalina configs]

Yilmaz (2024, tRC CO2) and Ciappi Config 2 (H2O-EtOH) are out of OTEX
scope — noted in the paper as future extensions. The Kalina and Uehara
cycle states are validated against Ikegami, Yasunaga & Harada (2006) in
``tests/test_core_cycles.py``.

Usage::

    python scripts/benchmark_literature.py [--output bench_otex.csv]
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from otex.config import parameters_and_constants
from otex.economics.cost_schemes import LOW_COST
from otex.plant.sizing import otec_sizing
from otex.plant.kalina_optimizer import optimize_kalina_design
from otex.economics.costs import capex_opex_lcoe
from otex.core.cycles import KalinaCycle, UeharaCycle


# -----------------------------------------------------------------------------
# Paper-derived cost schemes (USD 2021 basis; EUR→USD ×1.075)
# -----------------------------------------------------------------------------
# Each scheme fits the OTEX cost-scaling template
#     unit_cost = coeff * (ref_power / p_gross) ** exp
# so ``coeff`` here is chosen so that at the paper's own p_gross the unit
# cost equals the paper's published figure.

# Bernardoni et al. (2019), 3.936 MW gross onshore plant
#   HX:      869 €/m² (both evap + cond)        → 934 $/m²
#   Turbo:   442 €/kW gross                     → 475 $/kW
#   CWP:     4.887 M€ for 8.28 m³/s CWP alone   → total pipes cost ~5.25 M$
#   Pumps:   1.137 M€ for both SW pumps         → 1.22 M$
#   OPEX:    3.3 %/yr of plant cost
#   FCR:     10.05 % (discount rate proxy, 30-year life)
# For OTEX matching we invert the (ref_power/p_gross)^exp factor at 3.936 MW.
_P_BERN_KW = 3936.0
_FACT_HX   = (80000.0 / _P_BERN_KW) ** 0.16    # ≈ 1.63
_FACT_TURB = (136000.0 / _P_BERN_KW) ** 0.16   # ≈ 1.86
_FACT_PUMP = (5600.0 / 1000.0) ** 0.38         # ≈ 1.94 (assuming ~1 MW pump load)

BERNARDONI_2019 = replace(
    LOW_COST,
    hx_coeff=934.0 / _FACT_HX,                 # ~573 $/m² baseline → 934 $/m² @ 3.9 MW
    turbine_coeff=475.0 / _FACT_TURB,          # ~255 $/kW baseline → 475 $/kW @ 3.9 MW
    pump_coeff=1220.0 / _FACT_PUMP,            # ~629 $/kW baseline → 1220 $/kW @ 1 MW pump
    pipes_coeff=1.2,                           # $/kg (empirical to match Bernardoni CWP total)
    structure_coeff=0.5,                       # onshore civil works, minimal
    controls_coeff=100.0,                      # engineering pushed into extra_fraction
    deploy_coeff=100.0,                        # onshore, minimal
    capex_extra_fraction=0.75,                 # Bernardoni "Other + Eng/PM" ≈ 43 % of TOTAL → ~75 % of subtotal
    opex_fraction=0.033,                       # 3.3 %/yr as reported
)


def build_inputs(*,
                 p_gross_kw: float,
                 cycle: str,
                 fluid: str,
                 installation: str,
                 length_CW_m: float,
                 length_WW_m: float = 250.0,
                 dist_shore_km: float = 0.0,
                 pinch_evap_K: float = 1.0,
                 pinch_cond_K: float = 1.0,
                 K_L: float = 100.0,
                 U_evap: float = 4.5,
                 U_cond: float = 3.5,
                 eff_turb_iso: float = 0.82,
                 eff_turb_mech: float = 0.95,
                 eff_turb_el: float = 0.95,
                 eff_pump_iso: float = 0.80,
                 eff_pump_mech: float = 0.95,
                 eff_sw_pump_hyd: float = 0.80,
                 eff_sw_pump_el: float = 0.95,
                 availability: float = 0.914,
                 project_lifetime: int = 30,
                 discount_rate: float = 0.1005,
                 cost_level: str = 'low_cost'):
    """Assemble the inputs dict expected by otec_sizing + capex_opex_lcoe,
    overriding the OTEX defaults with values reported by each paper for a
    like-for-like comparison."""
    inputs = parameters_and_constants(
        p_gross=-abs(p_gross_kw),
        cost_level=cost_level,
        fluid_type=fluid,
        cycle_type=cycle,
        installation_type=installation,
        use_coolprop=True,
        year=2020,
    )
    inputs['p_gross'] = -abs(p_gross_kw)
    inputs['length_CW'] = length_CW_m
    inputs['length_WW'] = length_WW_m
    inputs['T_pinch_WW'] = pinch_evap_K
    inputs['T_pinch_CW'] = pinch_cond_K
    inputs['K_L'] = K_L
    # pipe_properties tuple stores K_L at index 3 as well; sync both.
    pp = list(inputs['pipe_properties'])
    pp[3] = K_L
    inputs['pipe_properties'] = pp
    inputs['U_evap'] = U_evap
    inputs['U_cond'] = U_cond
    # OTEX reads the isentropic efficiencies as eff_isen_turb / eff_isen_pump.
    # They were stored here under eff_turb_iso / eff_pump_NH3_iso, which
    # nothing reads, so every row ran with the defaults (0.82 / 0.80).
    inputs['eff_isen_turb'] = eff_turb_iso
    inputs['eff_turb_mech'] = eff_turb_mech
    inputs['eff_turb_el'] = eff_turb_el
    inputs['eff_isen_pump'] = eff_pump_iso
    inputs['eff_pump_NH3_mech'] = eff_pump_mech
    # seawater_pipe_sizing reads eff_hyd / eff_el directly (not sw_pump_*)
    inputs['eff_hyd'] = eff_sw_pump_hyd
    inputs['eff_el'] = eff_sw_pump_el
    inputs['eff_sw_pump_hyd'] = eff_sw_pump_hyd
    inputs['eff_sw_pump_el'] = eff_sw_pump_el
    inputs['availability_factor'] = availability
    inputs['project_lifetime'] = project_lifetime
    inputs['discount_rate'] = discount_rate
    # Capital recovery factor (matches OTEX economics)
    r = discount_rate
    n = project_lifetime
    inputs['crf'] = r * (1 + r)**n / ((1 + r)**n - 1)
    inputs['distance_to_shore'] = np.array([dist_shore_km], dtype=np.float64)
    inputs['dist_shore'] = np.array([dist_shore_km], dtype=np.float64)
    # eff_trans: transmission efficiency (=1.0 onshore or short offshore)
    inputs['eff_trans'] = 1.0 if installation == 'onshore' else max(
        0.0, 1.0 - 0.03 * dist_shore_km / 100.0)
    return inputs


def run_bench(name, *, T_WW, T_CW, del_T_WW, del_T_CW,
              kalina_x_basic=None, kalina_split_ratio=None,
              cost_scheme=None, optimize_kalina=False, **kwargs):
    """Return dict with key computed metrics for one design point.

    For Kalina/Uehara cycles, ``kalina_x_basic`` overrides the default NH3
    mass fraction and ``kalina_split_ratio`` the separator split (of either
    cycle; the names are kept for existing callers).
    """
    inputs = build_inputs(**kwargs)
    cycle_type = kwargs.get('cycle')
    mixture = cycle_type in ('kalina', 'uehara')
    cls = UeharaCycle if cycle_type == 'uehara' else KalinaCycle
    if kalina_x_basic is not None and mixture:
        inputs['thermodynamic_cycle'] = cls(ammonia_concentration=kalina_x_basic)
    if kalina_split_ratio is not None and mixture:
        inputs[f'{cycle_type}_split_ratio'] = kalina_split_ratio
    _scheme = cost_scheme if cost_scheme is not None else inputs.get('cost_level', 'low_cost')
    if optimize_kalina and mixture:
        # Delegate to the internal design-point optimiser (lowest design
        # LCOE). Overrides any supplied del_T / pinch / f / x_basic: the
        # point is to let OTEX choose its own design.
        opt = optimize_kalina_design(
            T_WW=float(T_WW), T_CW=float(T_CW),
            inputs=inputs, cost_level=_scheme, cycle_class=cls,
        )
        plant = opt['plant']
        # Attach optimizer picks to the result for reporting.
        run_bench._last_opt = {k: opt[k] for k in
                               ('x_basic', 'f', 'del_T_WW', 'del_T_CW',
                                'pinch_evap_K', 'pinch_cond_K', 'n_evals')
                               if k in opt}
    else:
        run_bench._last_opt = None
        plant = otec_sizing(
            np.array([T_WW]), np.array([T_CW]),
            del_T_WW, del_T_CW, inputs, cost_level=_scheme)
    # LCOE via capex_opex_lcoe
    try:
        cap_dict, capex_tot, opex, lcoe = capex_opex_lcoe(
            plant, inputs, cost_level=_scheme)
        lcoe_val = float(lcoe[0]) if hasattr(lcoe, '__len__') else float(lcoe)
        capex_val = float(capex_tot[0]) if hasattr(capex_tot, '__len__') else float(capex_tot)
        opex_val = float(opex[0]) if hasattr(opex, '__len__') else float(opex)
    except Exception as exc:
        print(f"  [WARN] LCOE compute failed for {name}: {exc}")
        lcoe_val = capex_val = opex_val = np.nan

    def _scalar(x):
        v = np.asarray(x).flatten()
        return float(v[0])

    row = {
        'name': name,
        'p_gross_MW': -_scalar(plant['p_gross_nom'])/1000.0,
        'p_net_MW':  -_scalar(plant['p_net_nom'])/1000.0,
        'eff_net_%': _scalar(plant['eff_net_nom']) * 100.0,
        'A_evap_m2': _scalar(plant['A_evap']),
        'A_cond_m2': _scalar(plant['A_cond']),
        'm_NH3_kg/s': _scalar(plant['m_NH3_nom']),
        'm_WW_kg/s': _scalar(plant['m_WW_nom']),
        'm_CW_kg/s': _scalar(plant['m_CW_nom']),
        'T_evap_C': _scalar(plant['T_evap_nom']),
        'T_cond_C': _scalar(plant['T_cond_nom']),
        'CAPEX_M$': capex_val / 1e6,
        'OPEX_M$/yr': opex_val / 1e6,
        'LCOE_$/MWh': lcoe_val * 10.0,  # ct/kWh -> $/MWh
    }
    # Design picked by the optimiser, where it ran.
    for key, value in (run_bench._last_opt or {}).items():
        row[f'opt_{key}'] = value
    return row


BENCHES = [
    dict(
        name='Bernardoni-2019 (NH3 Rankine)',
        T_WW=28.0, T_CW=4.0, del_T_WW=3.26, del_T_CW=3.26,
        pinch_evap_K=2.84, pinch_cond_K=2.84,
        K_L=55.0,  # implied by Bernardoni's plate HX + reported pump power
        p_gross_kw=3936, cycle='rankine_closed', fluid='ammonia',
        installation='onshore', length_CW_m=3000.0, length_WW_m=250.0,
        eff_turb_iso=0.89, eff_turb_mech=0.98, eff_turb_el=0.985,
        eff_pump_iso=0.85, eff_pump_mech=0.95,
        eff_sw_pump_hyd=0.85, eff_sw_pump_el=0.95,
        project_lifetime=30, discount_rate=0.1005,
        cost_scheme=BERNARDONI_2019,
    ),
    dict(
        name='Yeh-2005 (NH3 Rankine, T_WW=25, T_CW=5, D=2m)',
        T_WW=25.0, T_CW=5.0, del_T_WW=3.0, del_T_CW=3.0,
        p_gross_kw=2000, cycle='rankine_closed', fluid='ammonia',
        installation='onshore', length_CW_m=4500.0, length_WW_m=250.0,
        eff_turb_iso=0.89, eff_turb_mech=0.95, eff_turb_el=0.96,
        eff_pump_iso=0.85, eff_pump_mech=0.95,
        eff_sw_pump_hyd=0.85, eff_sw_pump_el=0.95,
    ),
    dict(
        name='Ciappi-2024 Config1 (NH3 Rankine, offshore Brazil)',
        T_WW=29.5, T_CW=4.5, del_T_WW=5.0, del_T_CW=5.0,
        p_gross_kw=1700, cycle='rankine_closed', fluid='ammonia',
        installation='offshore', length_CW_m=1000.0, length_WW_m=250.0,
        dist_shore_km=30.0,
        eff_turb_iso=0.90, eff_turb_mech=0.95, eff_turb_el=0.95,
        eff_pump_iso=0.90, eff_pump_mech=0.95,
    ),
    dict(
        name='Ciappi-2024 Config3 (Kalina) — user-specified (x=0.82, f=0.30)',
        T_WW=29.5, T_CW=4.5, del_T_WW=2.2, del_T_CW=2.2,
        p_gross_kw=1500, cycle='kalina', fluid='ammonia',
        kalina_x_basic=0.82, kalina_split_ratio=0.30,
        installation='offshore', length_CW_m=1000.0, length_WW_m=250.0,
        dist_shore_km=30.0,
        eff_turb_iso=0.90, eff_turb_mech=0.95, eff_turb_el=0.95,
        eff_pump_iso=0.90, eff_pump_mech=0.95,
    ),
    dict(
        name='Ciappi-2024 Config3 (Kalina) — OTEX defaults (x=0.95, f=0.70)',
        T_WW=29.5, T_CW=4.5, del_T_WW=2.2, del_T_CW=2.2,
        p_gross_kw=1500, cycle='kalina', fluid='ammonia',
        installation='offshore', length_CW_m=1000.0, length_WW_m=250.0,
        dist_shore_km=30.0,
        eff_turb_iso=0.90, eff_turb_mech=0.95, eff_turb_el=0.95,
        eff_pump_iso=0.90, eff_pump_mech=0.95,
    ),
    dict(
        name='Ciappi-2024 Config3 (Kalina) — OTEX design optimizer',
        T_WW=29.5, T_CW=4.5, del_T_WW=2.2, del_T_CW=2.2,   # overridden by optimizer
        p_gross_kw=1500, cycle='kalina', fluid='ammonia',
        optimize_kalina=True,
        installation='offshore', length_CW_m=1000.0, length_WW_m=250.0,
        dist_shore_km=30.0,
        eff_turb_iso=0.90, eff_turb_mech=0.95, eff_turb_el=0.95,
        eff_pump_iso=0.90, eff_pump_mech=0.95,
    ),
    dict(
        name='Ciappi-2024 conditions (Uehara) — OTEX design optimizer',
        T_WW=29.5, T_CW=4.5, del_T_WW=2.2, del_T_CW=2.2,   # overridden by optimizer
        p_gross_kw=1500, cycle='uehara', fluid='ammonia',
        optimize_kalina=True,
        installation='offshore', length_CW_m=1000.0, length_WW_m=250.0,
        dist_shore_km=30.0,
        eff_turb_iso=0.90, eff_turb_mech=0.95, eff_turb_el=0.95,
        eff_pump_iso=0.90, eff_pump_mech=0.95,
    ),
]


def main(output='bench_otex.csv'):
    print("Running OTEX vs literature benchmarks ...\n")
    rows = []
    for b in BENCHES:
        b = dict(b)
        name = b.pop('name')
        try:
            row = run_bench(name, **b)
            rows.append(row)
            print(f"  ✓ {name}")
        except Exception as exc:
            import traceback
            print(f"  ✗ {name}: {exc}")
            traceback.print_exc()
    df = pd.DataFrame(rows).set_index('name')
    print("\n=== OTEX outputs ===")
    print(df.to_string(float_format=lambda x: f'{x:.3f}'))
    df.to_csv(output)
    print(f"\nSaved: {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default='bench_otex.csv',
                        help='CSV file for the results (default: ./bench_otex.csv)')
    main(parser.parse_args().output)
