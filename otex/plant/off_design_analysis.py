# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
# Original pyOTEC header: Created on Thu Feb 23 08:49:22 2023, @author: jkalanger
"""
Choice of the design of each site: the seawater temperature drops of lowest
LCOE at design, and the design temperatures of lowest LCOE in operation.
"""

import numpy as np

# HDF5 files pickled with NumPy < 2.0 refer to numpy.core (numpy._core since 2.0).
if not hasattr(np, 'core'):
    np.core = np._core

import time

import pandas as pd

from .sizing import otec_sizing
from ..economics.costs import capex_opex_lcoe
from .operation import otec_operation

def safe_hdf_write(df, filepath, key, mode='a', max_retries=30, retry_delay=1.0):
    """Write ``df`` to an HDF5 file, retrying while another process holds it.

    Waits with exponential backoff (``retry_delay`` [s] doubled per attempt,
    capped at 30 s, ±20 % jitter). Returns True once written, False after
    ``max_retries`` failed attempts or an unexpected error.

    Args:
        mode: 'a' to append, 'w' to overwrite.
    """
    import random

    waited = 0.0
    for attempt in range(max_retries):
        try:
            df.to_hdf(filepath, key=key, mode=mode)
            if attempt > 0:
                print(f"  Success writing to HDF5 after {attempt + 1} attempts")
            return True
        except (OSError, BlockingIOError, PermissionError) as e:
            if attempt < max_retries - 1:
                wait_time = min(retry_delay * (2 ** attempt), 30.0)
                # Jitter keeps parallel writers from retrying in step.
                jitter = random.uniform(0.8, 1.2)
                actual_wait = wait_time * jitter

                # Report every fifth attempt, and every one past the 16th.
                if attempt % 5 == 0 or attempt > 15:
                    print(f"  HDF5 file locked (attempt {attempt + 1}/{max_retries}), waiting {actual_wait:.1f}s...")

                time.sleep(actual_wait)
                waited += actual_wait
            else:
                print(f"ERROR: Failed to write to HDF5 after {max_retries} attempts ({waited:.0f}s)")
                print(f"  File: {filepath}")
                print(f"  Error: {e}")
                print("  This region's HDF5 data will be missing (but pickle/CSV results are preserved)")
                return False
        except Exception as e:
            print(f"ERROR: Unexpected error writing to HDF5: {e}")
            print(f"  File: {filepath}")
            return False
    return False

def _drop_grid(lo,hi,step):
    """``lo`` to ``hi`` [0.1 K] in steps of ``step``, ``hi`` always included."""
    values = list(range(lo,hi+1,step))
    if values[-1] != hi:
        values.append(hi)
    return np.array(values)

def on_design_analysis(T_WW_in,T_CW_in,inputs,cost_level='low_cost'):
    """Plant of the lowest LCOE at each site over the seawater temperature drops.

    ``inputs['del_T_for_looping']`` gives the ranges and the step of the
    warm-water drop and the cold-water rise, in tenths of a kelvin:
    ``[WW_min, CW_min, WW_max, CW_max, step_WW, step_CW]``. The search
    sizes every pair of drops on a grid four times as coarse, then moves
    each site to the cheapest of the eight pairs around it, at twice the
    given step and then at the given step, until none of them is cheaper.
    Both drops stay within their ranges. Over the ranges and seawater
    temperatures of OTEC this lands on the optimum of the full grid of
    the given step.

    Returns the sized plant, with ``CAPEX``, ``OPEX`` and ``LCOE_nom``
    added, and the cost breakdown of :func:`capex_opex_lcoe`.
    """
    del_T_WW_min, \
    del_T_CW_min, \
    del_T_WW_max, \
    del_T_CW_max, \
    interval_WW, \
    interval_CW = inputs['del_T_for_looping']
    shape = np.shape(T_WW_in)

    def lcoe(WW,CW):
        # Drops in tenths of a kelvin, scalars or one per site
        plant = otec_sizing(T_WW_in,T_CW_in,WW/10,CW/10,inputs,cost_level)
        with np.errstate(divide='ignore',invalid='ignore'):
            value = np.asarray(capex_opex_lcoe(plant,inputs,cost_level)[3],dtype=float)
        # NaN (no plant) loses to any plant
        return np.nan_to_num(value.reshape(shape),nan=10000)

    # Every pair of the coarse grid (cold-water rise along the first axis)
    CW_coarse = _drop_grid(del_T_CW_min,del_T_CW_max,4*interval_CW)
    WW_coarse = _drop_grid(del_T_WW_min,del_T_WW_max,4*interval_WW)
    lcoe_coarse = np.array([[lcoe(j,i) for j in WW_coarse] for i in CW_coarse]).reshape((-1,)+shape)
    best_CW,best_WW = np.divmod(lcoe_coarse.argmin(axis=0),len(WW_coarse))
    WW = WW_coarse[best_WW]
    CW = CW_coarse[best_CW]
    best = lcoe_coarse.min(axis=0)

    # Local search, at twice the step and then at the step. A pair already
    # sized is sized again, which costs less than keeping track of them.
    for factor in (2,1):
        step_WW,step_CW = factor*interval_WW,factor*interval_CW
        moves = [(dW,dC) for dW in (-step_WW,0,step_WW)
                 for dC in (-step_CW,0,step_CW) if (dW,dC) != (0,0)]
        for _ in range(int(max((del_T_WW_max-del_T_WW_min)/step_WW,
                               (del_T_CW_max-del_T_CW_min)/step_CW)) + 1):
            centre_WW,centre_CW = WW,CW
            for dW,dC in moves:
                trial_WW = np.clip(centre_WW + dW,del_T_WW_min,del_T_WW_max)
                trial_CW = np.clip(centre_CW + dC,del_T_CW_min,del_T_CW_max)
                value = lcoe(trial_WW,trial_CW)
                better = value < best
                best = np.where(better,value,best)
                WW = np.where(better,trial_WW,WW)
                CW = np.where(better,trial_CW,CW)
            if np.array_equal(WW,centre_WW) and np.array_equal(CW,centre_CW):
                break

    del_T_CW = CW/10
    del_T_WW = WW/10
    if T_WW_in.ndim == 0:
        del_T_CW,del_T_WW = float(del_T_CW),float(del_T_WW)

    otec_plant_nominal_lowest_lcoe = otec_sizing(T_WW_in,
                                        T_CW_in,
                                        del_T_WW,
                                        del_T_CW,
                                        inputs,
                                        cost_level)
    
    all_CAPEX_OPEX,CAPEX,OPEX,LCOE_nom = capex_opex_lcoe(otec_plant_nominal_lowest_lcoe,                                              
                                inputs,
                                cost_level)
    
    
    
    otec_plant_nominal_lowest_lcoe['CAPEX'] = CAPEX
    otec_plant_nominal_lowest_lcoe['OPEX'] = OPEX
    otec_plant_nominal_lowest_lcoe['LCOE_nom'] = LCOE_nom

    
    return otec_plant_nominal_lowest_lcoe,all_CAPEX_OPEX

def _per_site(candidates,best):
    """The values of candidate ``best[site]`` for each site.

    Values whose last axis runs over the sites are taken site by site.
    A value shared by all sites is that of the chosen candidate, or one
    value per site if the sites chose different candidates.
    """
    chosen = {}
    for key,first in candidates[0].items():
        stacked = np.stack([np.asarray(c[key]) for c in candidates])
        if stacked.ndim > 1 and stacked.shape[-1] == best.size:
            index = best.reshape((1,)*(stacked.ndim-1) + (-1,))
            chosen[key] = np.take_along_axis(stacked,index,axis=0)[0]
        elif np.all(best == best[0]):
            chosen[key] = candidates[best[0]][key]
        else:
            chosen[key] = stacked[best]
    return chosen

def off_design_analysis(T_WW_design,T_CW_design,T_WW_profiles,T_CW_profiles,inputs,coordinates,timestamp,studied_region,new_path,cost_level='low_cost',verbose=False):
    """Plant of the lowest LCOE in operation at each site, over candidate design temperatures.

    ``T_WW_design`` and ``T_CW_design`` [°C] hold the candidate design
    inlet temperatures along their first axis, and the sites along the
    second if they differ by site (:func:`otex.data.cmems.data_processing`
    gives the coldest, median and warmest warm water and the warmest,
    median and coldest cold water). Every pair is designed with
    :func:`on_design_analysis` and operated over the profiles with
    :func:`otec_operation`; each site keeps the plant of lowest LCOE, whose
    pair is ``Configuration`` = 1 + index_WW + n_WW * index_CW.

    Writes every value of the chosen plants, one column per site, to
    ``Time_series_data_*.h5`` in ``new_path`` (a directory ending in a
    separator); series over time are indexed by ``timestamp``.

    Returns the chosen plants and, per pair, the cost breakdown of
    :func:`capex_opex_lcoe`.
    """
    if verbose:
        print('\n++ Initiate off-design analysis ++\n')

    if np.size(T_WW_design) == 0 or np.size(T_CW_design) == 0:
        raise ValueError(f"No design temperatures: T_WW_design has {np.size(T_WW_design)} elements, "
                         f"T_CW_design has {np.size(T_CW_design)}.")

    candidates = []
    CAPEX_OPEX_for_comparison = []
    for t_cw_design in T_CW_design:
        for t_ww_design in T_WW_design:
            plant,all_CAPEX_OPEX = on_design_analysis(t_ww_design,t_cw_design,inputs,cost_level)
            operation = otec_operation(plant,T_WW_profiles,T_CW_profiles,inputs,timestamp)
            operation.update(plant)
            candidates.append(operation)
            CAPEX_OPEX_for_comparison.append([all_CAPEX_OPEX])

    # A candidate without a plant (NaN) loses to any plant.
    lcoe = np.stack([np.ravel(c['LCOE']) for c in candidates])
    best = np.argmin(np.where(np.isnan(lcoe),np.inf,lcoe),axis=0)
    otec_plant_lowest_lcoe = _per_site(candidates,best)
    otec_plant_lowest_lcoe['Configuration'] = best + 1 if best.size > 1 or np.ndim(T_WW_design) > 1 else int(best[0] + 1)

    # Multi-year label (e.g. '2020-2022'), else the year of date_start.
    year_label = inputs.get('year_label') or inputs['date_start'][0:4]
    p_gross = inputs['p_gross']

    # One file per region and configuration, so parallel runs do not share one.
    cycle_type = inputs.get('config_cycle_type', 'unknown_cycle')
    fluid_type = inputs.get('config_fluid_type', 'unknown_fluid')
    installation_type = inputs.get('installation_type', 'unknown_installation')

    def sanitize_filename_component(s):
        """Drop or replace the characters unsafe in a file name (not the path separators)."""
        for char in '()"':
            s = s.replace(char,'')
        for char in ' :*?<>|':
            s = s.replace(char,'_')
        return s

    config_str = '_'.join(sanitize_filename_component(s) for s in (cycle_type,fluid_type,installation_type))
    region_safe = sanitize_filename_component(studied_region)
    filename = f'Time_series_data_{region_safe}_{config_str}_{year_label}_{-p_gross/1000}_MW_{cost_level}.h5'
    filepath = new_path + filename

    columns = [f'{lon}_{lat}' for lon,lat in np.asarray(coordinates)[:,:2]]
    for key,value in otec_plant_lowest_lcoe.items():
        # Scalars and values per site become one row.
        value_array = np.asarray(value,dtype=np.float64)
        if value_array.ndim < 2:
            value_array = np.broadcast_to(value_array.reshape(1,-1),(1,len(columns)))
        frame = pd.DataFrame(value_array,columns=columns)
        if timestamp is not None and len(frame) == len(timestamp):
            frame.index = timestamp
        safe_hdf_write(frame,filepath,key=f'{key}',mode='a')

    if verbose:
        print('\nTime series data successfully exported as h5 file.\n\nEnd of script.')

    return otec_plant_lowest_lcoe,CAPEX_OPEX_for_comparison
