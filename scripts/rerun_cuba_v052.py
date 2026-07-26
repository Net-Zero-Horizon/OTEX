# -*- coding: utf-8 -*-
"""One-off driver: re-run the Cuba case study for the SoftwareX paper with OTEX v0.5.2.

26 combos (13 cycle-fluid × 2 install) at year=2023, P_gross=136 MW, cost=low_cost.
Runs combos in parallel via ProcessPoolExecutor (default 30 workers).

CMEMS temperature files (T_21m, T_1062m) must be present in
``Data_Results/Cuba/`` before running so no two workers race on download.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

CYCLE_FLUIDS = [
    ('rankine_closed', 'ammonia'),
    ('rankine_closed', 'r134a'),
    ('rankine_closed', 'r245fa'),
    ('rankine_closed', 'propane'),
    ('rankine_closed', 'isobutane'),
    ('rankine_open', 'seawater'),
    ('rankine_hybrid', 'ammonia'),
    ('rankine_hybrid', 'r134a'),
    ('rankine_hybrid', 'r245fa'),
    ('rankine_hybrid', 'propane'),
    ('rankine_hybrid', 'isobutane'),
    ('kalina', 'ammonia'),
    ('uehara', 'ammonia'),
]
INSTALLATIONS = ['offshore', 'onshore']

REGION = 'Cuba'
P_GROSS_KW = -136000
YEAR = 2023
COST = 'low_cost'
WORKERS = 30


def run_one(args):
    """Worker: run one (cycle, fluid, installation) combo."""
    cycle, fluid, install = args
    # Silence per-worker BLAS threading — with 30 workers spawning threads,
    # oversubscription otherwise tanks throughput.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'

    from otex.regional import run_regional_analysis
    tag = f"{cycle}/{fluid}/{install}"
    t0 = time.time()
    try:
        run_regional_analysis(
            studied_region=REGION,
            p_gross=P_GROSS_KW,
            cost_level=COST,
            year=YEAR,
            cycle_type=cycle,
            fluid_type=fluid,
            installation_type=install,
            use_coolprop=True,
        )
        return tag, True, (time.time() - t0) / 60, None
    except Exception as exc:
        return tag, False, (time.time() - t0) / 60, (str(exc), traceback.format_exc())


def main():
    combos = [(c, f, i) for c, f in CYCLE_FLUIDS for i in INSTALLATIONS]
    total = len(combos)
    print(f"[{time.strftime('%H:%M:%S')}] START — {total} combos, {WORKERS} workers, "
          f"region={REGION}, P_gross={P_GROSS_KW/1000:.0f} MW, "
          f"year={YEAR}, cost={COST}", flush=True)
    t0 = time.time()
    done = 0
    failures = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_one, c): c for c in combos}
        for fut in as_completed(futures):
            tag, ok, dur, err = fut.result()
            done += 1
            elapsed = (time.time() - t0) / 60
            status = 'DONE' if ok else 'FAIL'
            print(f"[{time.strftime('%H:%M:%S')}] ({done}/{total}) {status} {tag} "
                  f"({dur:.2f} min; elapsed {elapsed:.1f} min)", flush=True)
            if not ok:
                failures.append((tag, err[0], err[1]))
    total_min = (time.time() - t0) / 60
    print(f"\n[{time.strftime('%H:%M:%S')}] ALL DONE — {total_min:.1f} min total, "
          f"{len(failures)} failures", flush=True)
    if failures:
        for tag, msg, tb in failures:
            print(f"\n--- FAIL {tag}: {msg} ---\n{tb}")
        sys.exit(1)


if __name__ == '__main__':
    main()
