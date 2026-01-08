# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 09:47:03 2025

@author: eedward5

Looking into concavity pattern in particle traces
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import glob
from scipy.signal import find_peaks
import h5py
import numba as nb
import time
from joblib import Parallel, delayed
import multiprocessing

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import W0_General_plotting_and_statistics_for_particle_traces as trace_info

# %% 
def first_match(pattern):
    matches = glob.glob(pattern)            
    if len(matches) > 1:
        # Keep only files that contain 'shortened'
        shortened_matches = [m for m in matches if 'shortened' in m]
        if shortened_matches:
            matches = shortened_matches            
    return matches[0] if matches else None

def create_scat_double_peak_concavity_classification(plot_config, 
                                                     specific_subfolder = None,
                                                     slope_ratio = 0.2):
    incand_sum_no_nblg = 2 | 32 # NOT allowing NBLG or NBHG
    scat_sum = 1 | 16
    hdf5_folder = plot_config['hdf5_folder']
    
    bit_vals = {'SCHG_DOUBLE_PEAK': 1, 'SCHG_CONCAVITY': 2, 'SCLG_DOUBLE_PEAK': 4, 'SCLG_CONCAVITY': 8}
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # Files_01_08 150 nm core:
        if subfolder == '20240315':
            flight_title = 'ASIA-AQ'
        elif subfolder == '21360201':
            flight_title = 'Aquadag'
        else:
            flight_title = 'ARCSIX'
        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_SP2 = first_match(os.path.join(hdf5_subfolder_path, '*_SP2.h5*'))
            hdf5_filepath_PBP = first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        print(f"SP2 file for {subfolder}: {hdf5_filepath_SP2}")
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
            
        if hdf5_filepath_PBP is None or not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            continue
        tic()    
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
            classification = hdf['Classification'][:].astype(np.int64)
            schg_data_all = hdf['SCHG_Data_PySP2'][:]
            sclg_data_all = hdf['SCLG_Data_PySP2'][:]
            
            schg_saturated_all = hdf['SCHG_saturated'][:].astype(bool)
            sclg_saturated_all = hdf['SCLG_saturated'][:].astype(bool)
            
            schg_offset_all = hdf['SCHG_FitOffset'][:]
            sclg_offset_all = hdf['SCLG_FitOffset'][:]
            
            bbhg_peak_loc_all = hdf['BBHG_FitPeakPos'][:]
            bblg_peak_loc_all = hdf['BBLG_FitPeakPos'][:]
            bhbl_mass_all = hdf['BHBL_BCmass'][:]
            bhbl_diam_all = hdf['BHBL_BCdiam'][:]
            
            schg_valid  = hdf['SCHG_valid'][:].astype(bool)
            sclg_valid  = hdf['SCLG_valid'][:].astype(bool)
            bbhg_valid  = hdf['BBHG_valid'][:].astype(bool)
            bblg_valid  = hdf['BBLG_valid'][:].astype(bool)
            
            coincidence_flag_all = hdf['Scat_Incand_Coincidence_Flag'][:].astype(bool)
            
            if 'SCHG_double_peak_concavity_flag' in hdf:
                del hdf['SCHG_double_peak_concavity_flag']
                print(f'Deleted SCHG_double_peak_concavity_flag from {subfolder}')
            
            if 'SCLG_double_peak_concavity_flag' in hdf:
                del hdf['SCLG_double_peak_concavity_flag']
                print(f'Deleted SCLG_double_peak_concavity_flag from {subfolder}')
            
            try: # For ARCSIX flights
                during_flight_flag = hdf['During_Flight_Flag'][:].astype(bool)
            except Exception as e: # For aquadag and ASIA_AQ data
                print(f'Assuming {subfolder} is not for an ARCSIX flight')               
                during_flight_flag = np.ones(len(classification), dtype=bool)
                
            try:
                time_stamps_all = hdf['TimeStamp_EaPart_Floor'][:]
            except:
                print("TimeStamp_EaPart_Floor not found, setting time_stamps to 1")
                time_stamps_all = np.ones(len(classification))
        
        scat_ok = schg_valid | sclg_valid
        incand_ok = bbhg_valid | bblg_valid
        
        passed_rows = ((classification & incand_sum_no_nblg) > 0) & \
            ((classification & scat_sum) > 0) & \
                (during_flight_flag == 1) & scat_ok & incand_ok
                
        passed_indices = np.where(passed_rows)[0]
            
        schg_data = schg_data_all[passed_indices]
        sclg_data = sclg_data_all[passed_indices]
        
        schg_saturated = schg_saturated_all[passed_indices]
        sclg_saturated = sclg_saturated_all[passed_indices]
        
        schg_offset = schg_offset_all[passed_indices]
        sclg_offset = sclg_offset_all[passed_indices]
        
        bbhg_peak_loc = bbhg_peak_loc_all[passed_indices]
        bblg_peak_loc = bblg_peak_loc_all[passed_indices]
        bhbl_mass = bhbl_mass_all[passed_indices]
        bhbl_diam = bhbl_diam_all[passed_indices]
        coincidence_flag = coincidence_flag_all[passed_indices]

        time_stamps = time_stamps_all[passed_indices] if time_stamps_all is not None else None             
            
        if schg_data.shape[0] != schg_offset.shape[0] or sclg_data.shape[0] != sclg_offset.shape[0]:
            raise ValueError("Offset array lengths do not match data shape")                    
        
        schg_data = schg_data - schg_offset[:, np.newaxis]
        sclg_data = sclg_data - sclg_offset[:, np.newaxis]    
        toc()
        
        concavity_classification = np.zeros(len(classification), dtype=np.int64)
        
        print('Now moving on to numba for concavity change/double peak detection')
        tic()
        returned_classification = detect_double_peak_concav_switch(
                schg_data, sclg_data, bbhg_peak_loc, schg_saturated, sclg_saturated, 
                coincidence_flag, window_seconds=15,
                amp_frac=0.1,min_width_samples=5, slope_ratio = slope_ratio
                )
        
        concavity_classification[passed_indices] = returned_classification
        
        BC_proc.write_hdf5_dataset(hdf5_filepath_PBP, 'Classification_DoublePeak_Concavity_Scat', concavity_classification, group_name=None)            
        total_flags = np.count_nonzero(concavity_classification)
        print(f'Total number of flagged values in Classification_DoublePeak_Concavity_Scat for {subfolder}: {total_flags}')           
        
        for type_bit, val in bit_vals.items():
            print(type(concavity_classification), concavity_classification.dtype)
            print(type(val), val)
            first_ten_indices = np.where(concavity_classification & val)[0][:10]
            print(f'First 10 indices for {type_bit} on {subfolder}: {first_ten_indices}')    
        toc()

@nb.njit(parallel=True)
def detect_double_peak_concav_switch(schg_traces, sclg_traces, inc_peak_loc,
                                  schg_saturated, sclg_saturated, coincidence_flag,
                                  window_seconds=15, amp_frac=0.1,
                                  min_width_samples=5, min_prominence=50, slope_ratio = 0.5, 
                                  window_for_concavity_test = 1):
    SCHG_DOUBLE_PEAK = 1
    SCHG_CONCAVITY   = 2
    SCLG_DOUBLE_PEAK = 4
    SCLG_CONCAVITY   = 8
    
    w = window_for_concavity_test

    N, T = schg_traces.shape
    flags = np.zeros(N, dtype=np.int64)
    time_axis = np.arange(T)

    for i in nb.prange(N):
        peak_time = int(round(inc_peak_loc[i]))
        mask = time_axis < peak_time
        rising_len = np.sum(mask)
        if rising_len < 3:
            continue

        for traces, saturated, bit_double, bit_concav in [
            (schg_traces, schg_saturated, 1, 2),
            (sclg_traces, sclg_saturated, 4, 8)
        ]:
            if saturated[i] == 1:
                continue # Do not continue if scat trace is saturated. Cannot look for concavity changes or local peaks if saturated.
            
            rising_trace = traces[i, :rising_len]
            # Skip if all zeros
            peak_val = np.max(rising_trace)
            if peak_val <= 0:
                continue

            amp_threshold = amp_frac * peak_val

            # --- Method A: local maxima (double peak) ---  Only care about this if there is coincidence and a known peak at incandescence.
            if coincidence_flag[i]:
                for t in range(1, rising_len - 1):
                    if rising_trace[t] > rising_trace[t - 1] and rising_trace[t] > rising_trace[t + 1]:
                        if (peak_time - t) <= window_seconds and rising_trace[t] >= min_prominence:
                            flags[i] |= bit_double
                            # no break → allow multiple detections (though one flag bit is enough)

            # --- Method B: concavity check ---
            first_deriv = np.empty(rising_len, dtype=np.float64)
            first_deriv[0] = rising_trace[1] - rising_trace[0]        # forward diff at start
            first_deriv[-1] = rising_trace[-1] - rising_trace[-2]     # backward diff at end
            for k in range(1, rising_len - 1):
                first_deriv[k] = rising_trace[k] - rising_trace[k - 1]  # simple point-to-point change, do not want to smear data as old formula did with (1/2* val at -1 and val at +1)

            second_deriv = np.empty(rising_len, dtype=np.float64)
            second_deriv[0] = first_deriv[1] - first_deriv[0]
            second_deriv[-1] = first_deriv[-1] - first_deriv[-2]
            for k in range(1, rising_len - 1):
                second_deriv[k] = first_deriv[k] - first_deriv[k - 1]

            prev_sign = 0
            seg_start = 0
            leo_peak_idx = np.argmax(rising_trace)  # global max before incand peak
            for j in range(rising_len):
                sign = 0
                if second_deriv[j] > 0:
                    sign = 1
                elif second_deriv[j] < 0:
                    sign = -1

                if j > 0 and sign != prev_sign:
                    seg_len = j - seg_start
                    if seg_len >= min_width_samples and rising_trace[seg_start] >= amp_threshold:
                        # Ensure that the slope flattens enough around the inflection point
                        
                        if j < leo_peak_idx: # only leading edge flips
                            # Slope ratio check
                            inside_window = np.abs(first_deriv[max(0, j-w): min(rising_len, j+w+1)]) # All slopes before concavity switch
                            outside_left   = np.abs(first_deriv[max(0, j-2*w): max(0, j-w)]) # Slopes for the first three points before the segment before the concavity switch
                            outside_right  = np.abs(first_deriv[min(rising_len, j+w+1): min(rising_len, j+2*w+1)])
                            
                            if same_sign(first_deriv[max(0, j-w):j]) and same_sign(first_deriv[j+1:min(rising_len, j+w+1)]):
                                
                                if inside_window.size > 0:
                                        min_inside = np.min(inside_window)
                                
                                        # safe max of outside slopes
                                        if outside_left.size > 0 and outside_right.size > 0:
                                            max_outside = max(np.max(outside_left), np.max(outside_right))
                                        elif outside_left.size > 0:
                                            max_outside = np.max(outside_left)
                                        elif outside_right.size > 0:
                                            max_outside = np.max(outside_right)
                                        else:
                                            max_outside = 0.0
                                
                                        ratio = min_inside / max_outside if max_outside > 0 else 1.0
                                
                                        if ratio < slope_ratio:
                                            flags[i] |= bit_concav
                                            break
                    seg_start = j
                prev_sign = sign           
    return flags

@nb.njit(inline='always')
def same_sign(arr):
    if arr.size == 0:
        return False
    first = arr[0]
    if first > 0:
        for x in arr:
            if x <= 0:
                return False
        return True
    elif first < 0:
        for x in arr:
            if x >= 0:
                return False
        return True
    else:
        return False

def debug_scat_double_peak_concavity_flag(plot_config, specific_subfolder = None, indices = None, slope_ratio = 0.2):
    incand_sum_no_nblg = 2 | 32 # NOT allowing NBLG or NBHG
    scat_sum = 1 | 16
    hdf5_folder = plot_config['hdf5_folder']
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # Files_01_08 150 nm core:
        if subfolder == '20240315':
            flight_title = 'ASIA-AQ'
        elif subfolder == '21360201':
            flight_title = 'Aquadag'
        else:
            flight_title = 'ARCSIX'
        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_SP2 = first_match(os.path.join(hdf5_subfolder_path, '*_SP2.h5*'))
            hdf5_filepath_PBP = first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        print(f"SP2 file for {subfolder}: {hdf5_filepath_SP2}")
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
            
        if hdf5_filepath_PBP is None or not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            continue
    
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
            classification = hdf['Classification'][:].astype(np.int64)
            schg_data_all = hdf['SCHG_Data_PySP2'][:]
            sclg_data_all = hdf['SCLG_Data_PySP2'][:]
            
            schg_offset_all = hdf['SCHG_FitOffset'][:]
            sclg_offset_all = hdf['SCLG_FitOffset'][:]
            
            bbhg_peak_loc_all = hdf['BBHG_FitPeakPos'][:]
            schg_saturated_all = hdf['SCHG_saturated'][:].astype(bool)
            sclg_saturated_all = hdf['SCLG_saturated'][:].astype(bool)
            
            coincidence_flag_all = hdf['Scat_Incand_Coincidence_Flag'][:].astype(bool)
            
        schg_saturated = schg_saturated_all[indices]
        sclg_saturated = sclg_saturated_all[indices]
            
        schg_data = schg_data_all[indices]
        sclg_data = sclg_data_all[indices]
        
        schg_offset = schg_offset_all[indices]
        sclg_offset = sclg_offset_all[indices]
        
        bbhg_peak_loc = bbhg_peak_loc_all[indices] 
        
        coincidence_flag = coincidence_flag_all[indices]           
            
        if schg_data.shape[0] != schg_offset.shape[0] or sclg_data.shape[0] != sclg_offset.shape[0]:
            raise ValueError("Offset array lengths do not match data shape")                    
        
        schg_data = schg_data - schg_offset[:, np.newaxis]
        sclg_data = sclg_data - sclg_offset[:, np.newaxis]    

        returned_classification = debug_double_peak_concav_switch(
                schg_data, sclg_data, bbhg_peak_loc, schg_saturated, sclg_saturated, 
                coincidence_flag, window_seconds=15,
                amp_frac=0.1, min_width_samples=5, slope_ratio=slope_ratio
                )
        print(f'Returned classification for {indices}: {returned_classification}')

def debug_double_peak_concav_switch(schg_traces, sclg_traces, inc_peak_loc,
                                  schg_saturated, sclg_saturated, coincidence_flag,
                                  window_seconds=15, amp_frac=0.1,
                                  min_width_samples=5, min_prominence=50, window_for_concavity_test = 1,
                                  slope_ratio = 0.5):
    SCHG_DOUBLE_PEAK = 1
    SCHG_CONCAVITY   = 2
    SCLG_DOUBLE_PEAK = 4
    SCLG_CONCAVITY   = 8
    
    w = window_for_concavity_test

    N, T = schg_traces.shape
    flags = np.zeros(N, dtype=np.int64)
    time_axis = np.arange(T)

    for i in nb.prange(N):
        peak_time = int(round(inc_peak_loc[i]))
        mask = time_axis < peak_time
        rising_len = np.sum(mask)
        if rising_len < 3:
            continue

        for traces, saturated, bit_double, bit_concav in [
            (schg_traces, schg_saturated, 1, 2),
            (sclg_traces, sclg_saturated, 4, 8)
        ]:
            if saturated[i] == 1:
                continue # Do not continue if scat trace is saturated. Cannot look for concavity changes or local peaks if saturated.
            rising_time = time_axis[:rising_len]
            rising_trace = traces[i, :rising_len]

            # Skip if all zeros
            peak_val = np.max(rising_trace)
            if peak_val <= 0:
                continue

            amp_threshold = amp_frac * peak_val

            # --- Method A: local maxima (double peak) --- Only care if there is another peak if we know there is a peak at incandescence.
            if coincidence_flag[i]:
                for t in range(1, rising_len - 1):
                    if rising_trace[t] > rising_trace[t - 1] and rising_trace[t] > rising_trace[t + 1]:
                        if (peak_time - t) <= window_seconds and rising_trace[t] >= min_prominence:
                            flags[i] |= bit_double
                            # no break → allow multiple detections (though one flag bit is enough)

            # --- Method B: concavity check ---
            first_deriv = np.empty(rising_len, dtype=np.float64)
            first_deriv[0] = rising_trace[1] - rising_trace[0]
            first_deriv[-1] = rising_trace[-1] - rising_trace[-2]
            for k in range(1, rising_len - 1):
                first_deriv[k] = rising_trace[k] - rising_trace[k - 1]

            second_deriv = np.empty(rising_len, dtype=np.float64)
            second_deriv[0] = first_deriv[1] - first_deriv[0]
            second_deriv[-1] = first_deriv[-1] - first_deriv[-2]
            for k in range(1, rising_len - 1):
                second_deriv[k] = first_deriv[k] - first_deriv[k - 1]

            prev_sign = 0
            seg_start = 0
            leo_peak_idx = np.argmax(rising_trace)  # global max before incand peak
            for j in range(rising_len):
                sign = 0
                if second_deriv[j] > 0: 
                    sign = 1
                elif second_deriv[j] < 0:
                    sign = -1

                if j > 0 and sign != prev_sign:
                    seg_len = j - seg_start
                    if seg_len >= min_width_samples and rising_trace[seg_start] >= amp_threshold:
                        
                        if j < leo_peak_idx: # only leading edge flips
                            # Slope ratio check
                            inside_window = np.abs(first_deriv[max(0, j-w): min(rising_len, j+w+1)]) # All slopes before concavity switch
                            outside_left   = np.abs(first_deriv[max(0, j-2*w): max(0, j-w)]) # Slopes for the first three points before the segment before the concavity switch
                            outside_right  = np.abs(first_deriv[min(rising_len, j+w+1): min(rising_len, j+2*w+1)])
                            outside_window = np.concatenate([outside_left, outside_right])
                            
                            def same_sign(arr):
                                return len(arr) > 0 and (np.all(arr > 0) or np.all(arr < 0))
                            
                            if same_sign(first_deriv[max(0, j-w):j]) and same_sign(first_deriv[j+1:min(rising_len, j+w+1)]):
                                if len(inside_window) > 0 and (len(outside_left)+len(outside_right)) > 0:
                                    min_inside = np.min(inside_window)
                                    max_outside = np.max(outside_window)
                                    ratio = min_inside / max_outside if max_outside > 0 else 1.0
                                else:
                                    ratio = np.nan
                                
                                # Debug plot
                                plt.figure()
                                plt.plot(rising_time, rising_trace, label="Trace")
                                plt.axvline(rising_time[j], color="k", linestyle="--", label="Flip")
                                plt.scatter(rising_time[max(0, j-w):min(rising_len, j+w+1)], 
                                            rising_trace[max(0, j-w):min(rising_len, j+w+1)], 
                                            color="orange", label="Inside slope window")
                                plt.scatter(rising_time[max(0, j-2*w):max(0, j-w)], 
                                            rising_trace[max(0, j-2*w):max(0, j-w)], 
                                            color="red", label="Outside left")
                                plt.scatter(rising_time[min(rising_len, j+w+1):min(rising_len, j+2*w+1)], 
                                            rising_trace[min(rising_len, j+w+1):min(rising_len, j+2*w+1)], 
                                            color="red", label="Outside right")
                                plt.title(f"Flip at {j}, slope ratio={ratio:.2f}")
                                plt.legend()
                                plt.show()
            
                                if ratio < slope_ratio:  # <-- adjustable threshold
                                    flags[i] |= bit_concav
                    seg_start = j
                prev_sign = sign

    return flags

def upsample_trace(trace, factor=1, kind="linear"):
    """
    Resample 1D trace by an integer 'factor'.
    Returns (y_up, x_up) where x_up is fractional index axis.
    kind: "linear" (no overshoot) or "cubic"/"akima"/"pchip" if scipy is available.
    """
    if factor <= 1:
        n = len(trace)
        return trace.copy(), np.arange(n, dtype=float)

    n = len(trace)
    x = np.arange(n, dtype=float)
    x_up = np.linspace(0.0, n-1.0, (n-1)*factor + 1)

    # Pure NumPy (always available)
    if kind == "linear":
        y_up = np.interp(x_up, x, trace)
        return y_up, x_up

    # Optional SciPy interpolators (use only if you have SciPy installed)
    try:
        from scipy.interpolate import interp1d, Akima1DInterpolator, PchipInterpolator
    except Exception:
        # Fallback to linear if SciPy isn't present
        y_up = np.interp(x_up, x, trace)
        return y_up, x_up

    if kind == "cubic":
        f = interp1d(x, trace, kind="cubic", fill_value="extrapolate", assume_sorted=True)
        y_up = f(x_up)
    elif kind == "akima":
        y_up = Akima1DInterpolator(x, trace)(x_up)
    elif kind == "pchip":  # monotone, avoids overshoot
        y_up = PchipInterpolator(x, trace)(x_up)
    else:  # default to linear
        y_up = np.interp(x_up, x, trace)

    return y_up, x_up

def extract_debug_features(trace, peak_time, scat_saturated, scat_str, 
                           coincident_flag, window_seconds=15,
                           amp_frac=0.1, min_width_samples=5, 
                           min_prominence=50, slope_ratio = 0.5, 
                           window_for_concavity_test = 1, upsample_factor = 1, interp_kind='linear'):
    """
    Replicates the detection logic for a single particle trace
    and returns values needed for plotting.
    """
    w = window_for_concavity_test
    print(f'Upsample factor = {upsample_factor}')
    
    if scat_saturated == 1:
        print(f'{scat_str} is saturated')
        return None, None, [], []
    
    time_axis = np.arange(len(trace))
    mask = time_axis < peak_time
    rising_len = np.sum(mask)
    if rising_len < 3:
        return None, None, [], []

    rising_time = time_axis[:rising_len]
    rising_trace = trace[:rising_len]
    
    # --- Upsample rising part (time becomes fractional indices) ---
    y_up, x_up = upsample_trace(rising_trace, factor=upsample_factor, kind=interp_kind)
    rising_trace_u = y_up
    rising_time_u  = x_up  # use this for plotting
    
    # scale discrete thresholds to upsampled grid
    w_u = max(1, int(np.ceil(w * upsample_factor)))
    min_width_u = max(1, int(np.ceil(min_width_samples * upsample_factor)))

    peak_val = float(np.max(rising_trace_u))
    if peak_val <= 0:
        return rising_time_u, rising_trace_u, [], []

    amp_threshold = amp_frac * peak_val

    # --- Method A: local maxima --- this is only of interest to me if there is another peak at incandescence., worry about original trace here.
    valid_peaks = []
    if coincident_flag:        
        for t in range(1, rising_len - 1):
            if rising_trace[t] > rising_trace[t - 1] and rising_trace[t] > rising_trace[t + 1]:
                if (peak_time - t) <= window_seconds and rising_trace[t] >= min_prominence:
                    valid_peaks.append(t)

    # --- Method B: concavity flips --- use upsampled trace
    n_u = len(rising_trace_u)
    print(f'N_upsampled is {n_u} vs original trace: {rising_len}')
    
    # To match numba function:
    first_deriv = np.empty(n_u, dtype=np.float64)
    first_deriv[0] = rising_trace_u[1] - rising_trace_u[0]        # forward diff at start
    first_deriv[-1] = rising_trace_u[-1] - rising_trace_u[-2]     # backward diff at end
    for k in range(1, n_u - 1):
        first_deriv[k] = rising_trace_u[k] - rising_trace_u[k - 1]  # simple point-to-point change
        
    second_deriv = np.empty(n_u, dtype=np.float64)
    second_deriv[0] = first_deriv[1] - first_deriv[0]
    second_deriv[-1] = first_deriv[-1] - first_deriv[-2]
    for k in range(1, n_u - 1):
        second_deriv[k] = first_deriv[k] - first_deriv[k - 1]  # captures sudden concavity changes

    leo_peak_idx = int(np.argmax(rising_trace_u))  # global max before incand peak
    
    def same_sign(arr):
        return len(arr) > 0 and (np.all(arr > 0) or np.all(arr < 0))
    
    valid_flips = []
    prev_sign = 0
    seg_start = 0                    
    for j in range(n_u):
        sign = 0
        if second_deriv[j] > 0:
            sign = 1
        elif second_deriv[j] < 0:
            sign = -1

        if j > 0 and sign != prev_sign:
            seg_len = j - seg_start
            if seg_len >= min_width_u and rising_trace_u[seg_start] >= amp_threshold:
                # Ensure that the slope flattens enough around the inflection point
                
                if j < leo_peak_idx: # only leading edge flips
                    # Slope ratio check
                    inside_window = np.abs(first_deriv[max(0, j-w_u): min(n_u, j+w_u+1)]) # All slopes before concavity switch
                    outside_left   = np.abs(first_deriv[max(0, j-2*w_u): max(0, j-w_u)]) # Slopes for the first three points before the segment before the concavity switch
                    outside_right  = np.abs(first_deriv[min(n_u, j+w_u+1): min(n_u, j+2*w_u+1)])
                    outside_window = np.concatenate([outside_left, outside_right])
                    
                    if same_sign(first_deriv[max(0, j-w_u):j]) and same_sign(first_deriv[j+1:min(n_u, j+w_u+1)]):
                        if len(inside_window) > 0 and (len(outside_left)+len(outside_right)) > 0:
                            min_inside = np.min(inside_window)
                            max_outside = np.max(outside_window)
                            ratio = min_inside / max_outside if max_outside > 0 else 1.0
                        else:
                            ratio = np.nan
                        
                        # Debug plot
                        plt.figure()
                        plt.plot(rising_time, rising_trace, color='k', linewidth=1,label="Original Trace")
                        plt.plot(rising_time_u, rising_trace_u, color='orange',linewidth = 1, label="Upsampled Trace")
                        plt.axvline(rising_time_u[j], color="k", linestyle="--", label="Flip")
                        plt.scatter(rising_time_u[max(0, j-w_u):min(n_u, j+w_u+1)], 
                                    rising_trace_u[max(0, j-w_u):min(n_u, j+w_u+1)], 
                                    color="orange", label="Inside slope window")
                        plt.scatter(rising_time_u[max(0, j-2*w_u):max(0, j-w_u)], 
                                    rising_trace_u[max(0, j-2*w_u):max(0, j-w_u)], 
                                    color="red", label="Outside left")
                        plt.scatter(rising_time_u[min(n_u, j+w_u+1):min(n_u, j+2*w_u+1)], 
                                    rising_trace_u[min(n_u, j+w_u+1):min(n_u, j+2*w_u+1)], 
                                    color="red", label="Outside right")
                        plt.title(f"Flip at {j}, slope ratio={ratio:.2f}")
                        plt.legend()
                        plt.show()
    
                        if np.isfinite(ratio) and ratio < slope_ratio:  # <-- adjustable threshold
                            valid_flips.append(j)
            seg_start = j
        prev_sign = sign
    
    # May want to add these some day, but moving on for now!
    # Method C: Derivative valley
    # d = first_deriv
    # dmax = np.max(d[:leo_peak_idx]) if leo_peak_idx > 0 else np.max(d)
    # cand = []
    # for j in range(w_u, min(leo_peak_idx-1, n_u-1-w_u)):
    #     # local minimum in derivative with a margin of w_u
    #     if d[j] < d[j-1] and d[j] <= d[j+1]:
    #         left_max  = np.max(d[max(0, j-w_u):j])       # slope before valley
    #         right_max = np.max(d[j+1:min(n_u, j+1+w_u)]) # slope after valley
    #         valley_prom = min(left_max, right_max) - d[j]
    
    #         # thresholds: derivative must be mostly positive around, and valley deep enough
    #         if left_max > 0 and right_max > 0:
    #             if valley_prom >= slope_ratio * max(left_max, right_max) and d[j] >= amp_frac * dmax:
    #                 cand.append(j)
   
    # # Method D: curvature spike
    # # curvature-like score (scale-invariant-ish)
    # curv = np.abs(second_deriv) / np.power(1.0 + first_deriv**2, 1.5)
    
    # # look for strong local maxima before peak
    # curv_thr = np.percentile(curv[:leo_peak_idx], 90)  # or a multiple of median
    # curv_cand = []
    # for j in range(1, max(1, leo_peak_idx-1)):
    #     if curv[j] > curv[j-1] and curv[j] >= curv[j+1] and curv[j] >= curv_thr:
    #         curv_cand.append(j)

    # If you want flip indices in ORIGINAL grid units for plotting on original time:
    flips_orig_idx = [int(round(j / max(1, upsample_factor))) for j in valid_flips]
    
    return rising_time, rising_trace, valid_peaks, flips_orig_idx

          
def plot_debug_particle(plot_config, subfolder, row, slope_ratio=0.2, 
                        window_for_concavity_test=3, upsample_factor=3):
    hdf5_folder = plot_config['hdf5_folder']
    hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
    if os.path.isdir(hdf5_subfolder_path):
        hdf5_filepath_SP2 = first_match(os.path.join(hdf5_subfolder_path, '*_SP2.h5*'))
        hdf5_filepath_PBP = first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
    
    print(f"SP2 file for {subfolder}: {hdf5_filepath_SP2}")
    print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
        
    if hdf5_filepath_PBP is None or not os.path.exists(hdf5_filepath_PBP):
        print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
        return
        
    with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
        schg_trace = hdf['SCHG_Data_PySP2'][row]
        sclg_trace = hdf['SCLG_Data_PySP2'][row]
        schg_offset = hdf['SCHG_FitOffset'][row]
        sclg_offset = hdf['SCLG_FitOffset'][row]
        
        bbhg_peak_loc = hdf['BBHG_FitPeakPos'][row]
        bblg_peak_loc = hdf['BBLG_FitPeakPos'][row]
        schg_saturated = hdf['SCHG_saturated'][row].astype(bool)
        sclg_saturated = hdf['SCLG_saturated'][row].astype(bool)
        coincident_flag = hdf['Scat_Incand_Coincidence_Flag'][row].astype(bool)
        
    schg_trace = schg_trace - schg_offset
    sclg_trace = sclg_trace - sclg_offset
    
    bbhg_peak_time = int(round(bbhg_peak_loc))
    bblg_peak_time = int(round(bblg_peak_loc))

    schg_rising_time, schg_rising_trace, schg_peaks, schg_flips = \
        extract_debug_features(schg_trace, bbhg_peak_time, schg_saturated, 
                               'SCHG', coincident_flag, slope_ratio=slope_ratio,
                               window_for_concavity_test = window_for_concavity_test,
                               upsample_factor = upsample_factor)

    sclg_rising_time, sclg_rising_trace, sclg_peaks, sclg_flips = \
        extract_debug_features(sclg_trace, bblg_peak_time, sclg_saturated, 
                               'SCLG', coincident_flag, slope_ratio=slope_ratio,
                               window_for_concavity_test = window_for_concavity_test,
                               upsample_factor = upsample_factor)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for ax, rising_time, rising_trace, peaks, incand_peak_time, flips, scat_label, incand_label in [
        (axes[0], schg_rising_time, schg_rising_trace, schg_peaks, bbhg_peak_time, schg_flips, "SCHG", "BBHG"),
        (axes[1], sclg_rising_time, sclg_rising_trace, sclg_peaks, bblg_peak_time, sclg_flips, "SCLG", "BBLG")
    ]:
        if rising_time is None:
            ax.set_title(f"{scat_label}: no rising part")
            continue

        ax.plot(rising_time, rising_trace, label=f"{scat_label} rising trace")

        # Peaks
        if peaks:
            ax.scatter(rising_time[peaks], rising_trace[peaks],
                       color="blue", label="Valid peaks", zorder=5)
        else:
            print('There are no scattering peaks before the incandescent peak')

        # Flips
        if flips:
            flips = np.atleast_1d(flips).astype(int)
            ax.scatter(rising_time[flips], rising_trace[flips],
                       color="red", label="Valid concavity flips", zorder=5)
        else:
            print('There are no concavity flips')

        # Incand peak line
        ax.axvline(incand_peak_time, color="green", linestyle="--", label=f"{incand_label} peak time")

        ax.set_title(scat_label)
        ax.legend()

    plt.suptitle(f'{subfolder} -- Particle #{row}')
    plt.tight_layout()
    plt.show()
    
# %% Function to plot normalized histogram of size of incandescent particle versus how many particles in that size range have a correpsonding scattering peak with the incandescent peak.

def histogram_coincident_incand_scat_peaks(plot_config, n_bins, diam_range = [70, 500], time_tol = 1, fract_type = 'all incandescent'):
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    time_axis = np.arange(0,100)
    bin_edges = np.linspace(diam_range[0], diam_range[1], n_bins + 1)
    amp_frac = 0.5
    smooth_win = 3
    fs = 8
    bin_width = (diam_range[1] - diam_range[0]) / n_bins
    
    fig1, axs1 = plt.subplots(4, 6, figsize=(30, 16))
    axs1 = axs1.flatten()
    fig1.suptitle(f'Fraction coincident to {fract_type}')
    
    hdf5_folder = plot_config['hdf5_folder']
    
    subfolders = os.listdir(hdf5_folder)
    
    for idx, subfolder in enumerate(subfolders):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
            
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            # Search for any file containing '_SP2_PBP' in its name
            matching_file = trace_info.first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        
            if matching_file:
                hdf5_filepath_PBP = matching_file  # use the first match
                hdf5_filename_PBP = os.path.basename(hdf5_filepath_PBP)
                print(f'Using {hdf5_filename_PBP} for {subfolder}')
            else:
                print(f'No _SP2_PBP file found for {subfolder}')
        
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            tic()
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                classification = hdf['Classification'][:].astype(np.int64)
                sclg_saturated = hdf['SCLG_saturated'][:].astype(bool)
                bhbl_diam_all = hdf['BHBL_BCdiam'][:]
                bbhg_peak_loc_all = hdf['BBHG_FitPeakPos'][:]
                bblg_peak_loc_all = hdf['BBLG_FitPeakPos'][:]
                
                if 'During_Flight_Flag' in hdf:
                    during_flight_flag = hdf['During_Flight_Flag'][:].astype(bool)
                else:
                    print(f'No during flight flag for {subfolder}')
                    during_flight_flag = np.ones_like(classification, dtype=bool)
                
                schg_trace_all = hdf['SCHG_Data_PySP2'][:]
                sclg_trace_all = hdf['SCLG_Data_PySP2'][:]
                
                schg_peak_ht_all = hdf['SCHG_FitPeakHt'][:]
                sclg_peak_ht_all = hdf['SCLG_FitPeakHt'][:]
                
                schg_offset_all = hdf['SCHG_FitOffset'][:]
                sclg_offset_all = hdf['SCLG_FitOffset'][:] 
                
                schg_valid  = hdf['SCHG_valid'][:].astype(bool)
                sclg_valid  = hdf['SCLG_valid'][:].astype(bool)
                bbhg_valid  = hdf['BBHG_valid'][:].astype(bool)
                bblg_valid  = hdf['BBLG_valid'][:].astype(bool)
                
                coinc_incand_scat_flag = np.zeros(len(classification))
                
                scat_ok = schg_valid | sclg_valid
                incand_ok = bbhg_valid | bblg_valid

                passed_rows_incand_only = ((classification & incand_sum) > 0) & (~sclg_saturated) & during_flight_flag & incand_ok
                passed_rows = ((classification & incand_sum) > 0) & ((classification & scat_sum) > 0) & (~sclg_saturated) & during_flight_flag & incand_ok & scat_ok
                    
                passed_indices_incand_only = np.where(passed_rows_incand_only)[0]                
                bhbl_diam_incand_only = bhbl_diam_all[passed_indices_incand_only]
                                
                passed_indices = np.where(passed_rows)[0]
                
                bhbl_diam = bhbl_diam_all[passed_indices]
                bbhg_peak_loc = bbhg_peak_loc_all[passed_indices]
                bblg_peak_loc = bblg_peak_loc_all[passed_indices]
                
                schg_trace = schg_trace_all[passed_indices,:]
                sclg_trace = sclg_trace_all[passed_indices,:]
                
                schg_peak_ht = schg_peak_ht_all[passed_indices]
                sclg_peak_ht = sclg_peak_ht_all[passed_indices]
                
                schg_offset = schg_offset_all[passed_indices]
                sclg_offset = sclg_offset_all[passed_indices]
                toc()

            # bin counts for incand only 
            total_counts, _ = np.histogram(bhbl_diam_incand_only, bins=bin_edges)
            total_incand_scat_counts, _ = np.histogram(bhbl_diam, bins=bin_edges)

            print(f'Starting to calculate coincident mask for {subfolder}') 
            tic()               
            
            coincident_mask = find_coincident_particles_dual(
                schg_trace, sclg_trace,
                schg_peak_ht, sclg_peak_ht,
                schg_offset, sclg_offset,
                amp_frac=0.5, win=3, time_tol=time_tol,
                bbhg_peak_loc=bbhg_peak_loc,
                bblg_peak_loc=bblg_peak_loc
            )
            print(f'Finished calculating coincident mask for {subfolder}') 
            toc()
            
            coincident_indices = passed_indices[coincident_mask]
            coinc_incand_scat_flag[coincident_indices] = 1
            
            BC_proc.write_hdf5_dataset(hdf5_filepath_PBP, 'Scat_Incand_Coincidence_Flag', coinc_incand_scat_flag)
            
            # if add_coincident_flag:
            #     BC_proc.write_hdf5_dataset(hdf5_filepath_PBP, 'Scat_Incand_Coincidence_Flag', coinc_incand_scat_flag)
            # else:
            #     print(f'Did not add coincident flag to {subfolder} as it should already be there.')
            
            # histogram of coincident events
            coincident_counts, _ = np.histogram(bhbl_diam[coincident_mask], bins=bin_edges)
    
            # fraction
            with np.errstate(divide='ignore', invalid='ignore'):
                fraction = coincident_counts / total_counts
                fraction_incand_scat = coincident_counts/total_incand_scat_counts
                fraction[np.isnan(fraction)] = 0
                fraction_incand_scat[np.isnan(fraction_incand_scat)] = 0
    
            # plot
            ax = axs1[idx]
            if fract_type == 'all incandescent':
                ax.bar(bin_edges[:-1], fraction, width=bin_width, align='edge', edgecolor='black')
            else:
                ax.bar(bin_edges[:-1], fraction_incand_scat, width=bin_width, align='edge', edgecolor='black')
            
            ax.text(0.01,0.99,f'N incand tot: {len(bhbl_diam_incand_only)}\nN scat incand: {len(passed_indices)}\nN coinc: {np.sum(coincident_mask)}',
                    fontsize=fs, ha='left', va='top', transform=ax.transAxes)
            ax.set_title(f"{subfolder}")
            ax.set_xlabel("BC diameter (nm)")
            ax.set_ylabel("Fraction coincident")
            ax.set_ylim(0, 1)

            print(f'Finished running for {subfolder}')
    
    plt.tight_layout()
    plt.show()


@nb.njit(parallel=True)
def find_coincident_particles_dual(
    schg_traces, sclg_traces,
    schg_peak_ht, sclg_peak_ht,
    schg_offset, sclg_offset,
    amp_frac, win, time_tol,
    bbhg_peak_loc, bblg_peak_loc
):
    """
    Processes SCHG + SCLG traces in one pass to find coincident particles.

    Parameters
    ----------
    schg_traces, sclg_traces : (N, T) float
    schg_peak_ht, sclg_peak_ht : (N,) float
    schg_offset, sclg_offset : (N,) float
    amp_frac : float
    win : int  (smoothing window size, must be odd)
    time_tol : int
    bbhg_peak_loc, bblg_peak_loc : (N,) int
    """
    N, T = schg_traces.shape
    coincident_mask = np.zeros(N, dtype=np.bool_)
    half_win = win // 2

    for i in nb.prange(N):
        # Local buffers to avoid reallocation
        smoothed_schg = np.empty(T, dtype=schg_traces.dtype)
        smoothed_sclg = np.empty(T, dtype=sclg_traces.dtype)

        # --- Smooth both channels ---
        for t in range(T):
            L = max(0, t - half_win)
            R = min(T, t + half_win + 1)
            smoothed_schg[t] = np.mean(schg_traces[i, L:R])
            smoothed_sclg[t] = np.mean(sclg_traces[i, L:R])

        # Thresholds
        th_schg = amp_frac * schg_peak_ht[i] + schg_offset[i]
        th_sclg = amp_frac * sclg_peak_ht[i] + sclg_offset[i]

        # --- Check peaks in both channels ---
        for t in range(1, T-1):
            # SCHG
            if (smoothed_schg[t] >= th_schg and
                smoothed_schg[t] > smoothed_schg[t-1] and
                smoothed_schg[t] > smoothed_schg[t+1]):
                if (abs(t - bbhg_peak_loc[i]) <= time_tol or
                    abs(t - bblg_peak_loc[i]) <= time_tol):
                    coincident_mask[i] = True
                    break  # found coincidence, no need to check further

            # SCLG
            if (smoothed_sclg[t] >= th_sclg and
                smoothed_sclg[t] > smoothed_sclg[t-1] and
                smoothed_sclg[t] > smoothed_sclg[t+1]):
                if (abs(t - bbhg_peak_loc[i]) <= time_tol or
                    abs(t - bblg_peak_loc[i]) <= time_tol):
                    coincident_mask[i] = True
                    break  # found coincidence, no need to check further

    return coincident_mask

def tic():
    global _tic_time
    _tic_time = time.perf_counter()

def toc():
    print(f"Elapsed time: {time.perf_counter() - _tic_time:.2f} seconds")
    
@nb.njit(parallel=True)
def check_coincidence_numba(schg_local, sclg_local, bbhg_peak_loc, bblg_peak_loc, time_tol):
    n = schg_local.shape[0]
    coincident_mask = np.zeros(n, dtype=np.bool_)
    for i in nb.prange(n):  # parallel over particles
        # get indices of true values (local maxima) for SCHG and SCLG
        schg_peaks = np.where(schg_local[i])[0]
        sclg_peaks = np.where(sclg_local[i])[0]

        if schg_peaks.size > 0 or sclg_peaks.size > 0:
            for peak in schg_peaks:
                if abs(peak - bbhg_peak_loc[i]) <= time_tol or abs(peak - bblg_peak_loc[i]) <= time_tol:
                    coincident_mask[i] = True
                    break
            if not coincident_mask[i]:
                for peak in sclg_peaks:
                    if abs(peak - bbhg_peak_loc[i]) <= time_tol or abs(peak - bblg_peak_loc[i]) <= time_tol:
                        coincident_mask[i] = True
                        break
    return coincident_mask 

@nb.njit
def rolling_std_firstN(x, n):
    """Std estimate from the first n samples (baseline-ish)."""
    n = min(n, x.size)
    if n <= 1:
        return 0.0
    m = 0.0
    m2 = 0.0
    for i in range(n):
        delta = x[i] - m
        m += delta / (i + 1)
        m2 += delta * (x[i] - m)
    var = m2 / (n - 1)
    return np.sqrt(var) if var > 0 else 0.0

@nb.njit
def local_min(a):
    """Minimum of array a (Numba-friendly)."""
    m = a[0]
    for i in range(1, a.size):
        if a[i] < m:
            m = a[i]
    return m

@nb.njit(parallel=True)
def robust_local_maxima_numba(traces, thresh_mask, k_sigma=3.0, prom_win=4, min_dist=4, noise_nsamples=20):
    """
    traces: (N, T) float
    thresh_mask: (N, T) bool (pre-thresholded with amp_frac * peak_ht + offset)
    Returns: (N, T) bool mask of robust peaks
    """
    N, T = traces.shape
    out = np.zeros((N, T), dtype=np.bool_)
    for i in nb.prange(N):
        x = traces[i]
        # quick noise estimate from first 'noise_nsamples' points
        sigma = rolling_std_firstN(x, noise_nsamples)
        # enforce local-maximum and prominence
        last_kept = -min_dist - 1
        for t in range(1, T - 1):
            if not thresh_mask[i, t]:
                continue
            # strict local max
            if not (x[t] > x[t-1] and x[t] > x[t+1]):
                continue
            # local prominence within ±prom_win
            L = max(0, t - prom_win)
            R = min(T, t + prom_win + 1)
            # left/right minima
            left_min = local_min(x[L:t]) if t - L > 0 else x[t-1]
            right_min = local_min(x[t+1:R]) if R - (t+1) > 0 else x[t+1]
            prom = x[t] - (left_min if left_min > right_min else right_min)
            if sigma == 0.0:
                # degenerate noise estimate; require positive prominence
                if prom <= 0:
                    continue
            else:
                if prom < k_sigma * sigma:
                    continue
            # min distance from last kept peak
            if t - last_kept < min_dist:
                # keep the higher one if too close
                if x[t] > x[last_kept]:
                    out[i, last_kept] = False
                    out[i, t] = True
                    last_kept = t
                continue
            out[i, t] = True
            last_kept = t
        # ends can’t be peaks
        out[i, 0] = False
        out[i, T-1] = False
    return out

def safe_local_maxima_inplace(trace_2d, mask):
    """
    In-place local maxima detection.
    trace_2d: (n_traces, n_points) float array
    mask: boolean array of same shape, will be updated to mark only safe local maxima
    """
    # Compare with left neighbor (skip first col)
    mask[:, 1:] &= trace_2d[:, 1:] > trace_2d[:, :-1]
    # Compare with right neighbor (skip last col)
    mask[:, :-1] &= trace_2d[:, :-1] > trace_2d[:, 1:]
    # Remove first and last points (cannot be local maxima)
    mask[:, 0] = False
    mask[:, -1] = False
    return mask

def moving_avg_1d(x, win):
    if win <= 1: return x
    c = np.cumsum(np.pad(x, (1,0), mode='edge'))
    out = (c[win:] - c[:-win]) / win
    # center it to original length:
    pad_left = win//2
    pad_right = x.size - out.size - pad_left
    return np.pad(out, (pad_left, pad_right), mode='edge')

@nb.njit(parallel=True)
def smooth_traces_numba(traces, win):
    if win <= 1:
        return traces.copy()
    N, T = traces.shape
    sm = np.empty_like(traces)
    half_win = win // 2
    for i in nb.prange(N):  # parallel over particles
        x = traces[i]
        out = np.empty_like(x)
        for j in range(T):
            L = max(0, j - half_win)
            R = min(T, j + half_win + 1)
            out[j] = np.mean(x[L:R])
        sm[i] = out
    return sm

def histogram_coincident_incand_scat_debug(plot_config, n_bins, diam_range=[70, 500], n_sample=10, stop_after = None, time_tol = 3, start_index = 0):
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    amp_frac = 0.5
    fs = 8
    bin_edges = np.linspace(diam_range[0], diam_range[1], n_bins + 1)
    
    hdf5_folder = plot_config['hdf5_folder']
    subfolders = sorted(os.listdir(hdf5_folder))  
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    png_save_folder = plot_config['local_max_coinciding_peak_png_save_folder']
    
    for idx, subfolder in enumerate(subfolders):
        if stop_after and idx > stop_after:
            print(f'Skipping {subfolder}, you wanted to skip this one.')
            break
        
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        subfolder_png_path = os.path.join(png_save_folder, subfolder)
        
        # For incandescent traces:
        netcdf_filename = f"combined_sp2b_{subfolder}.nc"
        netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
        
        if not (os.path.isdir(subfolder_path) and subfolder.isdigit()):
            continue
        
        os.makedirs(subfolder_png_path, exist_ok=True)
        print(f'Working on {subfolder}')
        # Find first matching file
        matching_file = trace_info.first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        if not matching_file:
            print(f"No _SP2_PBP file found for {subfolder}")
            continue
        
        hdf5_filepath_PBP = matching_file
        with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
            classification = hdf['Classification'][:].astype(np.int64)
            sclg_saturated = hdf['SCLG_saturated'][:].astype(bool)
            
            passed_rows = ((classification & incand_sum) > 0) & ((classification & scat_sum) > 0) & (~sclg_saturated)
            passed_indices = np.where(passed_rows)[0]
            bhbl_diam = hdf['BHBL_BCdiam'][passed_indices]
        
        # Now iterate through the size bins and make sure we have 10 for each size range.
        for j in range(len(bin_edges) - 1):
            min_diam, max_diam = bin_edges[j], bin_edges[j+1]
            
            png_diam_path = os.path.join(subfolder_png_path, f'Diams_{min_diam}_{max_diam}')
            os.makedirs(png_diam_path, exist_ok=True)
            print(f'Saving {len(bin_edges) - 1} figures to {png_diam_path}')
            
            # pick n_sample from this bin
            bin_mask = (bhbl_diam >= min_diam) & (bhbl_diam < max_diam)
            bin_indices_rel = np.where(bin_mask)[0][start_index:start_index + n_sample]
            if len(bin_indices_rel) == 0:
                continue
            
            original_indices = passed_indices[bin_indices_rel]            
            # Track coincidence mask for this subfolder
            coincident_mask = np.zeros(len(bin_indices_rel), dtype=bool)
            
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                bbhg_peak_loc = hdf['BBHG_FitPeakPos'][original_indices]
                bblg_peak_loc = hdf['BBLG_FitPeakPos'][original_indices]
                schg_trace = hdf['SCHG_Data_PySP2'][original_indices]
                sclg_trace = hdf['SCLG_Data_PySP2'][original_indices]
                schg_peak_ht = hdf['SCHG_FitPeakHt'][original_indices]
                sclg_peak_ht = hdf['SCLG_FitPeakHt'][original_indices]                
                schg_offset = hdf['SCHG_FitOffset'][original_indices]
                sclg_offset = hdf['SCLG_FitOffset'][original_indices]
                
            with xr.open_dataset(netcdf_filepath, chunks={}) as ds:
                bbhg_trace = ds['Data_ch1'][original_indices].values
                bblg_trace = ds['Data_ch5'][original_indices].values
        
            # optional light smoothing
            schg_trace_s = smooth_traces_numba(schg_trace, win=3)
            sclg_trace_s = smooth_traces_numba(sclg_trace, win=3)
            
            # Threshold mask - not smoothed
            schg_mask = schg_trace >= ((amp_frac * schg_peak_ht[:, None]) + schg_offset[:, None])
            sclg_mask = sclg_trace >= ((amp_frac * sclg_peak_ht[:, None]) + sclg_offset[:, None])
            
            # Threshold mask- with smoothing
            schg_mask_s = schg_trace_s >= ((amp_frac * schg_peak_ht[:, None]) + schg_offset[:, None])
            sclg_mask_s = sclg_trace_s >= ((amp_frac * sclg_peak_ht[:, None]) + sclg_offset[:, None])
            
            # Local maxima detection (safe, in-place)
            schg_local = safe_local_maxima_inplace(schg_trace, schg_mask.copy())
            sclg_local = safe_local_maxima_inplace(sclg_trace, sclg_mask.copy())
            
            # robust local maxima
            schg_local_s = robust_local_maxima_numba(schg_trace_s, schg_mask_s, k_sigma=4.0, prom_win=3, min_dist=2)
            sclg_local_s = robust_local_maxima_numba(sclg_trace_s, sclg_mask_s, k_sigma=4.0, prom_win=3, min_dist=2)
            
            # Coincidence check per particle in this bin
            for i in range(len(bin_indices_rel)):
                schg_peaks = np.where(schg_local_s[i])[0]
                sclg_peaks = np.where(sclg_local_s[i])[0]
                if any(abs(p - bbhg_peak_loc[i]) <= time_tol or abs(p - bblg_peak_loc[i]) <= time_tol
                       for p in np.concatenate([schg_peaks, sclg_peaks])):
                    coincident_mask[i] = True
                
                # Convert peak arrays to strings
                schg_peaks_str = ', '.join(map(str, schg_peaks))
                sclg_peaks_str = ', '.join(map(str, sclg_peaks))
                # Build the text
                text = (f'Coincident mask = {coincident_mask[i]}\n'
                        f'SCHG peak loc: {schg_peaks_str}\n'
                        f'SCLG peak loc: {sclg_peaks_str}\n'
                        f'BBHG peak loc: {bbhg_peak_loc[i]}\n'
                        f'BBLG peak loc: {bblg_peak_loc[i]}\n'
                        f'BHBL diam (nm): {bhbl_diam[bin_indices_rel[i]]:.2f}')
                # Plot individual particle traces with local maxima
                plt.figure(figsize=(10,4))
                plt.plot(schg_trace[i], label='SCHG', color='blue')
                plt.plot(sclg_trace[i], label='SCLG', color='green')
                
                plt.plot(bbhg_trace[i], label='BBHG', color='black')
                plt.plot(bblg_trace[i], label='BBLG', color='gray')
                
                plt.plot(schg_trace_s[i], label='SCHG smoothed', color='blue', alpha=0.3)
                plt.plot(sclg_trace_s[i], label='SCLG smoothed', color='green', alpha=0.3)
                
                # Plot detected maxima
                plt.scatter(np.where(schg_local[i])[0], schg_trace[i, schg_local[i]], color='red', label='SCHG maxima')
                plt.scatter(np.where(sclg_local[i])[0], sclg_trace[i, sclg_local[i]], color='orange', label='SCLG maxima')
                
                plt.scatter(np.where(schg_local_s[i])[0], schg_trace_s[i, schg_local_s[i]], color='cyan', label='SCHG maxima numba')
                plt.scatter(np.where(sclg_local_s[i])[0], sclg_trace_s[i, sclg_local_s[i]], color='purple', label='SCLG maxima numba')
                
                plt.axvline(bbhg_peak_loc[i], linestyle = '--', color='black', linewidth = 0.5, label='BBHG peak loc')
                plt.axvline(bblg_peak_loc[i], linestyle = '--', color='grey', linewidth = 0.5, label='BBHG peak loc')
                ax = plt.gca()
                plt.text(0.1, 0.9, text, fontsize=fs, ha='left', va='top', 
                        transform=ax.transAxes)
                
                plt.title(f"{subfolder} - Particle index {original_indices[i]}")
                plt.xlabel("Time index")
                plt.ylabel("Signal")
                plt.legend(loc='upper right')                
                fig_name = f'Prtcl_{original_indices[i]}_traces.png'
                full_path = os.path.join(png_diam_path, fig_name)
                plt.savefig(full_path, dpi=300)
                plt.close()
                print(f'Saved figure {fig_name} to {png_diam_path}')
            print(f'Finished with diams {min_diam}_{max_diam}')
        print(f'Finished with {subfolder}')
        
        
