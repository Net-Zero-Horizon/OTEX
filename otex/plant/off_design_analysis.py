# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Portions of this file derive from pyOTEC by Jannis K. A. Langer
# (TU Delft), originally distributed under the EUPL-1.2. See NOTICE.
"""
Created on Thu Feb 23 08:49:22 2023

@author: jkalanger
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

def off_design_analysis(T_WW_design,T_CW_design,T_WW_profiles,T_CW_profiles,inputs,coordinates,timestamp,studied_region,new_path,cost_level='low_cost',verbose=False):

    if verbose:
        print('\n++ Initiate off-design analysis ++\n')

    T_WW_design_arr = np.atleast_1d(T_WW_design)
    T_CW_design_arr = np.atleast_1d(T_CW_design)

    if T_WW_design_arr.size == 0 or T_CW_design_arr.size == 0:
        error_msg = (f"Cannot perform off-design analysis: "
                    f"T_WW_design has {T_WW_design_arr.size} elements, "
                    f"T_CW_design has {T_CW_design_arr.size} elements. "
                    f"At least one temperature dataset is empty after data processing. "
                    f"This should have been caught earlier in the pipeline.")
        print(f"ERROR: {error_msg}")
        raise ValueError(error_msg)

    results_matrix = {}
    
    if T_WW_design.ndim == 1:
        lcoe_matrix = np.empty((len(T_WW_design),len(T_CW_design)),dtype=np.float64) 
    else:    
        lcoe_matrix = np.empty((len(T_WW_design),len(T_CW_design),np.shape(T_WW_profiles)[1]),dtype=np.float64)
    
    CAPEX_OPEX_for_comparison = []
    for index_cw, t_cw_design in enumerate(T_CW_design):
        for index_ww, t_ww_design in enumerate(T_WW_design):

            otec_plant_nominal_lowest_lcoe, all_CAPEX_OPEX = on_design_analysis(
                t_ww_design, t_cw_design, inputs, cost_level
            )
            otec_plant_off_design = otec_operation(
                otec_plant_nominal_lowest_lcoe, T_WW_profiles, T_CW_profiles, inputs, timestamp
            )
            otec_plant_off_design.update(otec_plant_nominal_lowest_lcoe)

            results_matrix[index_ww + index_cw * 3 + 1] = otec_plant_off_design

            if T_WW_design.ndim == 1:
                lcoe_matrix[index_cw][index_ww] = otec_plant_off_design['LCOE']
            else:
                lcoe_matrix[index_cw][index_ww][:] = otec_plant_off_design['LCOE']

            CAPEX_OPEX_for_comparison.append([all_CAPEX_OPEX])
    
    lcoe_matrix = np.nan_to_num(lcoe_matrix,nan=10000) # replace NaN with unreasonably high value
              
    index_CW_lowest_LCOE = np.argmin(np.min(lcoe_matrix,axis=1),axis=0)
    index_WW_lowest_LCOE = np.argmin(np.min(lcoe_matrix,axis=0),axis=0)
    
    configuration_lowest_LCOE = (index_WW_lowest_LCOE + index_CW_lowest_LCOE*3 + 1).T
    
    if T_WW_design.ndim == 1:
        otec_plant_lowest_lcoe = results_matrix[configuration_lowest_LCOE]
    else:

        # Start from configuration 1, the most common winner, and overwrite
        # the sites where another configuration has the lowest LCOE.
        otec_plant_lowest_lcoe = results_matrix[1]
        
        for index, plant in enumerate(index_WW_lowest_LCOE):
            if configuration_lowest_LCOE[index] == 1:
                continue
            else:
                for key in otec_plant_lowest_lcoe:
                    source_value = results_matrix[configuration_lowest_LCOE[index]][key]
                    dest_value = otec_plant_lowest_lcoe[key]

                    # Copy this site's value where the shapes allow it;
                    # scalars shared by all sites keep configuration 1's value.
                    if np.ndim(source_value) == 0:
                        if np.ndim(dest_value) == 0:
                            continue
                        else:
                            otec_plant_lowest_lcoe[key][index] = source_value
                    elif np.ndim(source_value) == 1:
                        if np.ndim(dest_value) == 0:
                            continue
                        else:
                            otec_plant_lowest_lcoe[key][index] = source_value[index]
                    else:
                        if np.ndim(dest_value) < 2:
                            continue
                        else:
                            otec_plant_lowest_lcoe[key][:,index] = source_value[:,index]
        
    otec_plant_lowest_lcoe['Configuration'] = configuration_lowest_LCOE
    
    net_power_df = pd.DataFrame(np.round(otec_plant_lowest_lcoe['p_net']/otec_plant_lowest_lcoe['p_gross_nom'],3))
    net_power_df.columns = [str(val[0]) + '_' + str(val[1]) for idx,val in enumerate(coordinates)]

    net_power_df['Time'] = timestamp
    net_power_df = net_power_df.set_index('Time')
    
    # Multi-year label (e.g. '2020-2022'), else the year of date_start.
    year_label = inputs.get('year_label') or inputs['date_start'][0:4]
    p_gross = inputs['p_gross']

    # One file per region and configuration, so parallel runs do not share one.
    cycle_type = inputs.get('config_cycle_type', 'unknown_cycle')
    fluid_type = inputs.get('config_fluid_type', 'unknown_fluid')
    installation_type = inputs.get('installation_type', 'unknown_installation')

    def sanitize_filename_component(s):
        """Drop or replace characters unsafe in a file name.

        Leaves path separators alone: use it on name parts, not on paths.
        """
        s = s.replace('(', '').replace(')', '')
        s = s.replace(' ', '_')
        s = s.replace(':', '_')
        s = s.replace('*', '_')
        s = s.replace('?', '_')
        s = s.replace('"', '')
        s = s.replace('<', '_')
        s = s.replace('>', '_')
        s = s.replace('|', '_')
        return s

    cycle_safe = sanitize_filename_component(cycle_type)
    fluid_safe = sanitize_filename_component(fluid_type)
    region_safe = sanitize_filename_component(studied_region)
    install_safe = sanitize_filename_component(installation_type)

    # new_path is a directory ending in a separator; it is not sanitized.
    config_str = f"{cycle_safe}_{fluid_safe}_{install_safe}"
    filename = f'Time_series_data_{region_safe}_{config_str}_{year_label}_{-p_gross/1000}_MW_{cost_level}.h5'
    filepath = new_path + filename

    for key,value in otec_plant_lowest_lcoe.items():
        # Scalars and 1-D values become one row.
        value_array = np.asarray(value)
        if value_array.ndim == 0:
            value_array = value_array.reshape(1, 1)
        elif value_array.ndim == 1:
            value_array = value_array.reshape(1, -1)
        df_to_write = pd.DataFrame(np.round(value_array, 2), columns=net_power_df.columns)
        safe_hdf_write(df_to_write, filepath, key=f'{key}', mode='a')

    if verbose:
        print('\nTime series data successfully exported as h5 file.\n\nEnd of script.')
    
    return otec_plant_lowest_lcoe, CAPEX_OPEX_for_comparison
