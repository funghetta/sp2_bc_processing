# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 10:48:19 2026

@author: eedward5

Aggregating all functions needed to handle the time delay and icing calculations
Want to also calculate 1 Hz BC mass (STP and time lag corrected)
"""

import os
import pysp2
import numpy as np
import h5py
import shutil
import xarray as xr
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
import re, glob, os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker
import pdb
import pandas as pd

def _safe_create_hdf_dataset(hdf, name, data, dtype=None):
    """Helper that deletes existing dataset and writes new."""
    if name in hdf:
        del hdf[name]
    if dtype is not None:
        hdf.create_dataset(name, data=np.asarray(data, dtype=dtype))
    else:
        hdf.create_dataset(name, data=data)
        
def _compute_bin_edges(diam_range, n_bins):
    min_sz, max_sz = diam_range
    r = (max_sz/min_sz)**(1/n_bins)
    bin_edges = np.array([min_sz * r ** (i - 1) for i in range(1, n_bins + 2)])
    dlogDp = np.log10(bin_edges[1:] / bin_edges[:-1])  
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return bin_edges, dlogDp, bin_centers

def _find_hk_file(hdf_filename, hk_hdf_folder):
    # Extract YYYYMMDD from hdf filename
    match = re.search(r'(\d{8})', hdf_filename)
    if not match:
        return None
    date_str = match.group(1)
    hk_candidates = glob.glob(os.path.join(hk_hdf_folder, f"{date_str}*.h5"))
    return hk_candidates[0] if hk_candidates else None

def _extract_date_from_filename(hdf_file):
    """
    Extract YYYYMMDD date string from filename.
    Returns string like '20240528' or None if not found.
    """
    basename = os.path.basename(hdf_file)
    match = re.search(r'(\d{8})', basename)
    return match.group(1) if match else None

def _integrate_sample_volume(time_start, time_stop, samp_times, samp_volumes):
    """
    Integrate sample volume between time_start and time_stop
    using samp_times (bin edges) and samp_volumes (rates or volumes).
    
    Parameters
    ----------
    time_start : float
        Lower bound of integration (seconds).
    time_stop : float
        Upper bound of integration (seconds).
    samp_times : 1D array
        Monotonically increasing time stamps (bin edges, e.g. 1 Hz).
    samp_volumes : 1D array
        Sample volumes associated with each interval (same length as samp_times).
    
    Returns
    -------
    float
        Integrated sample volume between time_start and time_stop.
    """

    # Ensure numpy arrays
    samp_times = np.asarray(samp_times)
    samp_volumes = np.asarray(samp_volumes)

    # Safety check
    if time_start >= time_stop:
        # print(f"time_start {time_start} is same as time_stop {time_stop}")
        # print(f"Returning volume of zero")
        return 0.0

    # Find indices for nearest samp_times just before/after the interval
    start_idx = np.searchsorted(samp_times, time_start, side="right") - 1
    stop_idx  = np.searchsorted(samp_times, time_stop, side="right")

    # Clip indices to bounds
    start_idx = max(start_idx, 0)
    stop_idx = min(stop_idx, len(samp_times)-1)

    # Build subarrays for integration
    t_sub = samp_times[start_idx:stop_idx+1]
    v_sub = samp_volumes[start_idx:stop_idx+1]

    # Add time_start and time_stop explicitly to ensure clipping
    t_clipped = np.concatenate(([time_start], t_sub, [time_stop]))
    v_clipped = np.interp(t_clipped, samp_times, samp_volumes)

    # Integrate with trapezoidal rule
    volume_integrated = np.trapz(v_clipped, t_clipped)

    return volume_integrated

# %% Create time shifted time stamp in both HDF and HK files

def create_shifted_time_stamp(hdf5_folder, 
                              hk_hdf_folder, 
                              excel_filepath,
                              sheetname = 'Final_Adjustments',
                              date_col_name = 'Date',
                              shift_col_name = 'Final shift all data',
                              target_files = None, 
                              exclude_files = None
                              ):
    
    time_shift_df = pd.read_excel(excel_filepath, sheet_name=sheetname)
    # Ensure Date column is string YYYYMMDD
    time_shift_df[date_col_name] = (
        time_shift_df[date_col_name]
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.strip()
    )
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')        
        hk_hdf_file = _find_hk_file(hdf_file, hk_hdf_folder)
        
        file_date = _extract_date_from_filename(hdf_file)
        if file_date is None:
            print(f"⚠️ Could not extract date from filename: {hdf_file}")
            continue
        
        # Look up matching row
        row = time_shift_df.loc[
            time_shift_df[date_col_name] == file_date
        ]
        
        if row.empty:
            print(f"⚠️ No time shift found for date {file_date} in Excel")
            continue
        
        # Extract shift value (assumes one row per date)
        time_shift_sec = float(row.iloc[0][shift_col_name])
        
        if hk_hdf_file is None:
            print(f'Did not find hk file for {hdf_file}, continuing')
            continue
        
        with h5py.File(hk_hdf_file, 'r+') as hdf:
            hk_time_spm = hdf['Time'][:]
            new_hk_time = hk_time_spm + time_shift_sec # negative time_shift_sec will shift time backwards, which is what we want.
            _safe_create_hdf_dataset(hdf, "Time_Delay_Adjusted", new_hk_time, dtype=np.float64)
            print("✅ Saved adjusted time array:", hk_hdf_file)
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                pbp_time_spm = hdf['TimeWave'][:]
                new_pbp_time = pbp_time_spm + time_shift_sec
                _safe_create_hdf_dataset(hdf, "TimeWave_Delay_Adjusted", new_pbp_time, dtype=np.float64)
                print("✅ Saved adjusted time array:", hdf_file)
                
        except Exception as e:
           print(f"⚠️ Failed processing {hdf_file}: {e}")
           
def add_iso_cvi_flag_ea_particle(hdf5_folder, merge_nc_folder, 
                                 target_files = None, exclude_files = None):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
        )
    
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):

        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
            
        print(f'Processing {i+1}/{total_files} : {hdf_file}') 
        # Get just the filename (no folder path)
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        # Look for matching .nc files
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        
        if len(matching_nc) == 0:
            print(f"⚠️ No matching .nc file found for date {date_str}")
            nc_file = None
        elif len(matching_nc) == 1:
            nc_file = matching_nc[0]
            print(f"🔗 Matched .nc file: {nc_file}")
        else:
            print(f"⚠️ Multiple .nc files found for date {date_str}:")
            for nc in matching_nc:
                print("  -", nc)
            nc_file = matching_nc[0]  # or handle differently
            
        if nc_file is not None:
            ds = xr.open_dataset(nc_file)
            merge_time = np.floor(ds['Time_Start'].values) 
            # Priority: Use corrected flag if present
            if 'InletFlag_LARGE_ELECorrected' in ds.variables:
                print(f"✔ Using corrected flag: InletFlag_LARGE_ELECorrected for {date_str}")
                inlet_flag = ds['InletFlag_LARGE_ELECorrected'].values
            else:
                print("⚠️ Corrected flag not found — using original InletFlag_LARGE for {date_str}")
                inlet_flag = ds['InletFlag_LARGE'].values

            print("Unique Inlet Flag types:", np.unique(inlet_flag))
            valid = ~np.isnan(inlet_flag)
            clean_types = inlet_flag.copy()
            clean_types[valid] = inlet_flag[valid].astype(int)
            
            cvi_times = merge_time[clean_types == 1]
            iso_times = merge_time[clean_types == 0]
            print(f"Found {len(cvi_times)} CVI times, {len(iso_times)} ISO times")

        with h5py.File(hdf_file, 'r+') as hdf:

            # SP2 particle timestamps (already seconds)
            sp2_times = np.floor(hdf['TimeWave_Delay_Adjusted'][:])

            # initialize mask array (float so NaN allowed)
            flag = np.full(len(sp2_times), np.nan)

            # elementwise membership tests
            cvi_mask = np.isin(sp2_times, cvi_times)
            iso_mask = np.isin(sp2_times, iso_times)

            flag[cvi_mask] = 1
            flag[iso_mask] = 0

            # save to hdf5
            if 'InletFlag_SP2_particle_Delay_Adjusted' in hdf:
                del hdf['InletFlag_SP2_particle_Delay_Adjusted']

            hdf.create_dataset('InletFlag_SP2_particle_Delay_Adjusted', data=flag)

            print(f"Saved inlet flag for {hdf_file}")

def _calc_Dg_sigmag_lognorm_distr(raw_distr, 
                                 raw_diam_centers, 
                                 lognorm_diam_range=(20,600), 
                                 n_lognorm_bins = 100,
                                 distr_id=None,
                                 distr_count=None,
                                 filename=None):
    
    ln_raw_diam_centers = np.log(raw_diam_centers)
    lognorm_bin_edges, lognorm_dlogDp, lognorm_bin_centers = _compute_bin_edges(lognorm_diam_range, n_lognorm_bins)
    log10_lognorm_diam_centers = np.log10(lognorm_bin_centers)
    total_amnt = np.sum(raw_distr) # Sum of the total number or total mass in each row.
    
    if total_amnt > 0:
        D_g = np.exp(np.sum(ln_raw_diam_centers*raw_distr)/total_amnt)
        sigma_g = np.exp(np.sqrt(np.sum((ln_raw_diam_centers - np.log(D_g))**2 * raw_distr)/total_amnt))
        
        # ⚠️ If sigma_g = 1, log10(sigma_g) = 0 and lognormal is undefined
        if sigma_g <= 1:
            print(
                f"⚠️ sigma_g=1 for distr_id {distr_id} (row {distr_count}) "
                f"in file {filename}. Lognormal undefined → returning NaNs."
            )
            return D_g, sigma_g, lognorm_bin_centers, np.full(n_lognorm_bins, np.nan)
        
        log_sigma = np.log10(sigma_g)
        dXdlogDp = total_amnt/(np.sqrt(2*np.pi)*log_sigma) * np.exp(-(log10_lognorm_diam_centers - np.log10(D_g))**2/(2*log_sigma**2))
        
        return D_g, sigma_g, lognorm_bin_centers, dXdlogDp
    else:
        return np.nan, np.nan, lognorm_bin_centers, np.full(n_lognorm_bins, np.nan)  
    
# %% Delete accidental datasets:
    
def delete_existing_distribution_datasets(hdf5_folder, 
                                          n_particles, 
                                          target_files = None, 
                                          exclude_files = None):
    """
    Delete all of the explicitly listed datasets you provided.
    Safe to call even if some datasets don't exist.
    """

    dataset_names = [

        # --- Distributions misnamed ---
        f'{n_particles}_distr_N_incand',
        f'{n_particles}_distr_N_pure_scat',
        f'{n_particles}_distr_Time_Start',
        f'{n_particles}_distr_Time_Stop',
        f'{n_particles}_distr_duration',
        f'{n_particles}_distr_id',
        f'{n_particles}_distr_id_per_particle',
        f'{n_particles}_distr_inlet_seqnum',
        f'{n_particles}_distr_inlet_seqnum_per_particle',
        f'{n_particles}_distr_inlet_type',
        f'{n_particles}_distr_inlet_type_per_particle',
    ]
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')    
        with h5py.File(hdf_file, 'r+') as hdf:

            if "Distr info time delay" in hdf:
                gp = hdf["Distr info time delay"]
            else:
                gp = None

            # Delete them if present
            for name in dataset_names:
                if name in gp:
                    try:
                        del gp[name]
                        print(f"🗑️ Deleted: {name}")
                    except Exception as e:
                        print(f"⚠️ Could not delete {name}: {e}")
                else:
                    pass  # silently skip non-existent names 
                    

# %%

def assign_particle_distributions(
        hdf5_folder,
        n_particles=5000,
        purely_scat_mask_name='Purely_Scat_Mask_1True',
        valid_incand_mask_name='Valid_Incand_Mask_1True',
        inlet_flag_name='InletFlag_SP2_particle_Delay_Adjusted',
        icing_flag_name = 'Icing_flag_per_particle',
        time_name='TimeWave_Delay_Adjusted',
        out_prefix=None,
        target_files=None,
        exclude_files=None,
        min_incand=2
    ):
    """
    Assign particles to distributions constrained by inlet type.
    - hdf5_file: path to single HDF5 file
    - n_particles: desired max number of purely-scattering particles per distribution
    - purely_scat_mask_name: boolean mask dataset name in HDF5
    - inlet_flag_name: per-particle inlet flag (0/1/NaN) dataset name
    - time_name: per-particle time variable name (seconds since midnight)
    - out_prefix: optional prefix for naming datasets (defaults to n_particles)
    """
    if out_prefix is None:
        out_prefix = f'{n_particles}_td_icing'
        
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for k, hdf5_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf5_file for tag in target_files):
                print(f"⏭️ Skipping {hdf5_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf5_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf5_file} — in exclude file list.")
                continue
        
        print(f'Processing {k+1}/{total_files} : {hdf5_file}')

        with h5py.File(hdf5_file, 'r+') as hdf:
            # Load arrays
            if purely_scat_mask_name not in hdf:
                raise KeyError(f"{purely_scat_mask_name} not in {hdf5_file}")
            if valid_incand_mask_name not in hdf:
                raise KeyError(f"{valid_incand_mask_name} not in {hdf5_file}")
            if inlet_flag_name not in hdf:
                raise KeyError(f"{inlet_flag_name} not in {hdf5_file}")
            if icing_flag_name not in hdf:
                raise KeyError(f"{icing_flag_name} not in {hdf5_file}")
            if time_name not in hdf:
                raise KeyError(f"{time_name} not in {hdf5_file}")
    
            purely_scat_mask = np.asarray(hdf[purely_scat_mask_name][:], dtype=bool)
            valid_incand_mask = np.asarray(hdf[valid_incand_mask_name][:], dtype=bool)
            inlet_flag_all = np.asarray(hdf[inlet_flag_name][:])   # may contain NaN
            icing_flag_all = np.asarray(hdf[icing_flag_name][:])
            times_all = np.asarray(hdf[time_name][:])             # per-particle time
    
            n_particles_total = len(times_all)
    
            # Initialize per-particle outputs (int arrays; -1 means unassigned)
            distr_id_per_particle = -1 * np.ones(n_particles_total, dtype=np.int32)
            distr_inlet_type_per_particle = -1 * np.ones(n_particles_total, dtype=np.int8)
            distr_inlet_seqnum_per_particle = -1 * np.ones(n_particles_total, dtype=np.int32)
            
            usable_mask = (
                purely_scat_mask &
                (icing_flag_all == 0) &
                ~np.isnan(inlet_flag_all)
            )
            
            # Find the first index where inlet_flag_all is not NaN
            valid_inlet_idx = np.flatnonzero(~np.isnan(inlet_flag_all))
            if valid_inlet_idx.size == 0:
                print(f"No valid inlet flags found in {hdf5_file}, skipping.")
                continue
            start_idx = valid_inlet_idx[0]
            # last valid particle before trailing NaNs start
            end_idx = valid_inlet_idx[-1]
    
            # Only consider purely scattering particles starting from first valid inlet
            pure_idx = np.flatnonzero(usable_mask[start_idx:end_idx+1]) + start_idx
            # already in index order, there are indices of JUST the purely scattering particles.
            if pure_idx.size == 0:
                print(f"No purely-scattering particles found in {hdf5_file}")
                continue
    
            # We'll iterate through pure_idx, grouping by inlet
            distributions = []  # list of dicts for each distribution
    
            global_distr_id = 0
            inlet_seq_counters = {0: 0, 1: 0}  # counts per inlet (isokinetic=0, cvi=1)
    
            # Start with the first pure particle
            i = 0
            while i < len(pure_idx): # Keep going until we iterate through all purely scattering particles
                start_particle_idx = pure_idx[i] # gets index of the first purely scattering particle for this iteration.
                # Determine inlet for this particle (use NaN -> treat as unknown; break group if unknown)
                inlet_val = inlet_flag_all[start_particle_idx] # These inlet_flag_all values will be NaN for the purely scattering particles before and after takeoff and landing.
                # if inlet nan, treat as unknown; we will group but mark inlet type -1
                if np.isnan(inlet_val):
                    inlet_code = -1 # Not given a meaningful inlet
                else:
                    inlet_code = int(inlet_val) # Given the same 1 or 0 as in the inlet flag per particle, where 1 is CVI and 0 is isokinetic
    
                # Start accumulating
                members = [start_particle_idx] # Start with the index of the first purely scattering particle for this iteration
                i += 1 # Change i to the index of the next purely scattering particle
                while i < len(pure_idx) and len(members) < n_particles: # Make sure that by iterating to the next purely scattering particle to check for an inlet switch, we are not going over the total number of purely scattering particles
                    next_idx = pure_idx[i]
                    next_inlet_val = inlet_flag_all[next_idx]
                    # if next inlet is nan -> treat as change (end group before unknown) to be safe
                    if np.isnan(next_inlet_val):
                        # break here - finalize current group without including NaN inlet particle
                        break
                    next_inlet_code = int(next_inlet_val)
                    if next_inlet_code != inlet_code:
                        # inlet switch -> finalize current group before including this particle
                        break
                    # else same inlet, include
                    members.append(next_idx) # if there wasn't an inlet switch yet, keep accumulating indices of purely scattering particles in members. We will break if we hit 5000 or if we hit an inlet switch.
                    i += 1
    
                # If we've collected members, finalize distribution
                if len(members) == 0:
                    # This shouldn't happen but guard
                    continue
    
                start_time = float(times_all[members[0]]) # members contains all the indices of the purely scattering particles.
                stop_time = float(times_all[members[-1]])
                duration = stop_time - start_time
                
                dist_start_idx = members[0]
                dist_stop_idx = members[-1]
                valid_incand_no_icing = valid_incand_mask & (icing_flag_all == 0)
                
                incand_idx = np.flatnonzero(
                    valid_incand_no_icing[dist_start_idx:dist_stop_idx+1]
                ) + dist_start_idx
                  
                if len(incand_idx) < min_incand:
                    # Do not want to save if there are fewer than two incandescent particles.
                    continue
                global_distr_id += 1  # 1-based id (can be changed to 0-based if desired) Once we hit 5000 particles or an inlet switch increase this number since we are creating a new distribution.                
                    
                # finalize distribution metadata
                if inlet_code in (0,1):
                    inlet_seq_counters[inlet_code] += 1 # Increase the counter for whatever inlet this distribution belongs to.
                    inlet_seqnum = inlet_seq_counters[inlet_code] # This is the number for this distribution for this inlet
                else:
                    # unknown inlet: treat seqnum as 0
                    inlet_seqnum = 0 # If the inlet wasn't detected, this is treated as number 0 for the number of distribution per inlet
                
                all_idx = np.concatenate([members, incand_idx])       
    
                distr_info = {
                    'distr_id': global_distr_id,
                    'inlet_type': inlet_code,
                    'inlet_seqnum': inlet_seqnum,
                    'start_idx': members[0],
                    'stop_idx': members[-1],
                    'n_pure_scat': len(members),
                    'n_incand': len(incand_idx),
                    'start_time': start_time,
                    'stop_time': stop_time,
                    'duration': duration
                }
                distributions.append(distr_info) # This will add a new row for each distribution for each of the topics.
    
                distr_id_per_particle[all_idx] = global_distr_id
                distr_inlet_type_per_particle[all_idx] = inlet_code
                distr_inlet_seqnum_per_particle[all_idx] = inlet_seqnum
    
                # If we stopped because group reached n_particles, continue from next pure particle (i is already set)
                # If we stopped because inlet changed (i points to first particle of new inlet) -> next loop will start a new group
                # If we stopped because next inlet was NaN and we broke, leave the NaN particle unassigned; it will be skipped because we don't include NaN in group
                # Move on
    
            # --- prepare distribution-level arrays for saving ---
            if len(distributions) == 0:
                print("No distributions found.")
                continue
    
            # Convert list of dicts into arrays
            distr_ids = np.array([d['distr_id'] for d in distributions], dtype=np.int32) # Total iterating number of distributions per flight, doesn't depend on inlet
            distr_inlet_types = np.array([d['inlet_type'] for d in distributions], dtype=np.int8) 
            distr_inlet_seqnums = np.array([d['inlet_seqnum'] for d in distributions], dtype=np.int32) # Which number distribution PER inlet
            distr_time_start = np.array([d['start_time'] for d in distributions], dtype=np.float64)
            distr_time_stop = np.array([d['stop_time'] for d in distributions], dtype=np.float64)
            distr_n_pure_scat = np.array([d['n_pure_scat'] for d in distributions], dtype=np.int32)
            distr_n_incand = np.array([d['n_incand'] for d in distributions], dtype=np.int32)
            distr_duration = np.array([d['duration'] for d in distributions], dtype=np.int32)
    
            # --- Save back into HDF5 as new datasets ---
            # --- Create / get output group ---
            out_group_name = "Distr info time delay icing"
            grp = hdf.require_group(out_group_name)

            # Per-particle
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_id_per_particle", distr_id_per_particle, dtype=np.int32)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_inlet_type_per_particle", distr_inlet_type_per_particle, dtype=np.int8)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_inlet_seqnum_per_particle", distr_inlet_seqnum_per_particle, dtype=np.int32)
    
            # Per-distribution (arrays sized by number of distributions)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_id", distr_ids, dtype=np.int32) # Counts ALL distributions sequentially, total distributions for the entire flight. Independent of inlet type
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_inlet_type", distr_inlet_types, dtype=np.int8)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_inlet_seqnum", distr_inlet_seqnums, dtype=np.int32) # Tells me the distribution number for this inlet. ISO has its own counter and so does CVI.
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_Time_Start", distr_time_start, dtype=np.float64)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_Time_Stop", distr_time_stop, dtype=np.float64)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_N_pure_scat", distr_n_pure_scat, dtype=np.int32)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_N_incand", distr_n_incand, dtype=np.int32)
            _safe_create_hdf_dataset(grp, f"{out_prefix}_distr_duration", distr_duration, dtype=np.int32)   
    
            print(f"Wrote {len(distributions)} distributions to {hdf5_file} (prefix={out_prefix})")
            
            
def calc_scaled_incand_size_mass_distr_all_N_bins(hdf5_folder, hk_hdf_folder, 
                                 target_files = None, exclude_files = None, 
                                 n_bins=20,
                                 raw_diam_range=(65,525),
                                 lognorm_diam_range=(20,600),
                                 n_particles=5000):
    
    n_lognorm_bins = n_bins
    bin_edges, dlogDp, bin_centers = _compute_bin_edges(raw_diam_range, n_bins)
    lognorm_bin_edges, lognorm_dlogDp, lognorm_bin_centers = _compute_bin_edges(lognorm_diam_range, n_lognorm_bins)
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')        
        hk_hdf_file = _find_hk_file(hdf_file, hk_hdf_folder)
        
        if hk_hdf_file is None:
            print(f'Did not find hk file for {hdf_file}, continuing')
            continue
        
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time_Delay_Adjusted'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                if "Distr info time delay icing" not in hdf:
                    print(f"⚠️ Missing 'Distr info time delay icing' group in {hdf_file}")
                    continue
                
                gp = hdf["Distr info time delay icing"]
                
                # Individual particle information
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                distr_id_per_part = gp[f'{n_particles}_td_icing_distr_id_per_particle'][:]
                bhbl_diam_nm = hdf['BHBL_BCdiam_nm'][:]
                bhbl_meas_mass = hdf['BHBL_BCmass_fg'][:]
                bhbl_scaled_N = hdf['bhbl_det_eff_weight'][:]
                bhbl_scaled_mass = hdf['bhbl_scaled_mass_fg'][:]
                
                # Distribution information
                time_start_all = gp[f'{n_particles}_td_icing_distr_Time_Start'][:]
                time_stop_all = gp[f'{n_particles}_td_icing_distr_Time_Stop'][:]
                distr_ids = gp[f'{n_particles}_td_icing_distr_id'][:]
                
                # Preallocate arrays:
                N = len(distr_ids)
                
                incand_N_per_bin = np.zeros((N, n_bins), dtype=np.int32)
                incand_size_bin = np.full(len(bhbl_diam_nm), np.nan)
                
                scaled_size_raw = np.full((N, n_bins), np.nan)
                scaled_mass_raw = np.full((N, n_bins), np.nan)
                scaled_Dg_size = np.full(N, np.nan)
                scaled_sigma_g_size = np.full(N, np.nan)
                scaled_Dg_mass = np.full(N, np.nan)
                scaled_sigma_g_mass = np.full(N, np.nan)
                
                meas_size_raw   = np.full((N, n_bins), np.nan)
                meas_mass_raw   = np.full((N, n_bins), np.nan)
                meas_Dg_size = np.full(N, np.nan)
                meas_sigma_g_size = np.full(N, np.nan)
                meas_Dg_mass = np.full(N, np.nan)
                meas_sigma_g_mass = np.full(N, np.nan)
                
                scaled_size_lognorm = np.full((N, n_lognorm_bins), np.nan)
                scaled_mass_lognorm = np.full((N, n_lognorm_bins), np.nan)
                meas_size_lognorm   = np.full((N, n_lognorm_bins), np.nan)
                meas_mass_lognorm   = np.full((N, n_lognorm_bins), np.nan)
                
                for distr_count, distr_id in enumerate(distr_ids):

                    id_mask = distr_id_per_part == distr_id
                    
                    final_incand_mask = (valid_incand_mask & id_mask)
                    if np.sum(final_incand_mask) == 0:
                        # Nothing to fill—leave this row as NaNs
                        continue
                    
                    time_start = time_start_all[distr_count]
                    time_stop = time_stop_all[distr_count]
                    
                    group_vol = _integrate_sample_volume(time_start, time_stop, hk_time_spm, hk_samp_vol_cc_std)
                    if group_vol == 0:
                        print(f'Group vol is 0 for {distr_id} in {hdf_file}')
                        continue
                    
                    distr_diams = bhbl_diam_nm[final_incand_mask]
                    distr_meas_mass = bhbl_meas_mass[final_incand_mask]
                    distr_scaled_N = bhbl_scaled_N[final_incand_mask]
                    distr_scaled_mass = bhbl_scaled_mass[final_incand_mask]

                    # bin_diameters once
                    bin_indices = np.digitize(distr_diams, bin_edges) - 1
                    valid_bin_indices = (bin_indices >= 0) & (bin_indices < n_bins)
                    
                    # --- incandescent particle COUNTS per bin (no scaling) ---
                    incand_counts = np.bincount(
                        bin_indices[valid_bin_indices],
                        minlength=n_bins
                    )                    
                                        
                    incand_N_per_bin[distr_count, :] = incand_counts
                    
                    expected = gp[f'{n_particles}_td_icing_distr_N_incand'][distr_count]
                    actual = incand_counts.sum()
                    
                    if actual != expected:
                        print(
                            f"⚠️ Distr {distr_id}: incand bin sum ({actual}) "
                            f"!= distr_N_incand ({expected})"
                        ) 
                    
                    # --- Check for out-of-range particle diameters ---
                    n_out_of_range = np.sum(~valid_bin_indices)
                    
                    if n_out_of_range > 0:
                        bad_diams = distr_diams[~valid_bin_indices]
                    
                        print(
                            f"⚠️ Distr {distr_id} ({distr_count}) in {os.path.basename(hdf_file)} has "
                            f"{n_out_of_range} particles outside bin range "
                            f"[{raw_diam_range[0]}, {raw_diam_range[1]}] nm. "
                            f"Min/Max offending diameters = {np.nanmin(bad_diams):.1f}, {np.nanmax(bad_diams):.1f} nm"
                        )
                        
                    if not np.any(valid_bin_indices):
                        print(f'All bin indices are invalid in Distr {distr_id} ({distr_count}) in {os.path.basename(hdf_file)}')
                        continue
                    
                    # Convert to 1-based bin indexing
                    bin_indices_1based = bin_indices + 1  # now 1..n_bins
                    
                    # indices of incandescent particles in the FULL array
                    incand_particle_idx = np.flatnonzero(final_incand_mask) # This gets me indices of valid particles in the full array.
                    
                    # keep only those with valid bins
                    valid_incand_particle_idx = incand_particle_idx[valid_bin_indices]
                    
                    # assign 1-based bin numbers
                    incand_size_bin[valid_incand_particle_idx] = bin_indices_1based[valid_bin_indices]
                    incand_size_bin[incand_particle_idx[~valid_bin_indices]] = np.nan
                    
                    # First create raw and lognorm size distribution of measured BC particles (not scaled)
                    size_dist_meas = np.bincount(bin_indices[valid_bin_indices], minlength=n_bins)
                    size_dist_meas_div_vol = size_dist_meas / group_vol
                    dNdlogDp_meas = size_dist_meas_div_vol / dlogDp
                    D_g_size_meas, sigma_g_size_meas, lognorm_bin_centers, lognorm_dNdlogDp_meas = \
                        _calc_Dg_sigmag_lognorm_distr(
                            size_dist_meas, 
                            bin_centers, 
                            n_lognorm_bins=n_lognorm_bins,
                            distr_id=distr_id,
                            distr_count=distr_count,
                            filename=os.path.basename(hdf_file)
                        )

                    lognorm_dNdlogDp_meas = lognorm_dNdlogDp_meas / group_vol
                    
                    # Second create raw and lognorm size distribution of SCALED BC particles
                    size_dist_scale = np.bincount(bin_indices[valid_bin_indices], distr_scaled_N[valid_bin_indices], minlength=n_bins)
                    size_dist_scale_div_vol = size_dist_scale / group_vol
                    dNdlogDp_scale = size_dist_scale_div_vol / dlogDp
                    D_g_size_scale, sigma_g_size_scale, lognorm_bin_centers, lognorm_dNdlogDp_scale = \
                        _calc_Dg_sigmag_lognorm_distr(
                            size_dist_scale, 
                            bin_centers, 
                            n_lognorm_bins=n_lognorm_bins,
                            distr_id=distr_id,
                            distr_count=distr_count,
                            filename=os.path.basename(hdf_file)
                        )

                    lognorm_dNdlogDp_scale = lognorm_dNdlogDp_scale / group_vol
                    
                    # Third create raw and lognorm mass distribution of measured (unscaled) BC particles
                    mass_dist_meas = np.bincount(bin_indices[valid_bin_indices], distr_meas_mass[valid_bin_indices], minlength=n_bins)
                    mass_dist_meas_div_vol = mass_dist_meas / group_vol
                    dMdlogDp_meas = mass_dist_meas_div_vol / dlogDp
                    D_g_mass_meas, sigma_g_mass_meas, lognorm_bin_centers, lognorm_dMdlogDp_meas = \
                        _calc_Dg_sigmag_lognorm_distr(
                            mass_dist_meas, 
                            bin_centers, 
                            n_lognorm_bins=n_lognorm_bins,
                            distr_id=distr_id,
                            distr_count=distr_count,
                            filename=os.path.basename(hdf_file)
                        )
                    lognorm_dMdlogDp_meas = lognorm_dMdlogDp_meas / group_vol
                    
                    # Fourth create raw and lognorm mass distribution of SCALED BC particles
                    mass_dist_scale = np.bincount(bin_indices[valid_bin_indices], distr_scaled_mass[valid_bin_indices], minlength=n_bins)
                    mass_dist_scale_div_vol = mass_dist_scale / group_vol
                    dMdlogDp_scale = mass_dist_scale_div_vol / dlogDp
                    D_g_mass_scale, sigma_g_mass_scale, lognorm_bin_centers, lognorm_dMdlogDp_scale = \
                        _calc_Dg_sigmag_lognorm_distr(
                            mass_dist_scale, 
                            bin_centers, 
                            n_lognorm_bins=n_lognorm_bins,
                            distr_id=distr_id,
                            distr_count=distr_count,
                            filename=os.path.basename(hdf_file)
                        )
                    lognorm_dMdlogDp_scale = lognorm_dMdlogDp_scale / group_vol
                    
                    # size distributions (20-element arrays)
                    meas_size_raw[distr_count, :] = dNdlogDp_meas
                    scaled_size_raw[distr_count, :] = dNdlogDp_scale
                    
                    meas_Dg_size[distr_count] = D_g_size_meas
                    meas_sigma_g_size[distr_count] = sigma_g_size_meas
                    scaled_Dg_size[distr_count] = D_g_size_scale
                    scaled_sigma_g_size[distr_count] = sigma_g_size_scale
                
                    # mass distributions (20-element arrays)
                    meas_mass_raw[distr_count, :] = dMdlogDp_meas
                    scaled_mass_raw[distr_count, :] = dMdlogDp_scale
                    
                    meas_Dg_mass[distr_count] = D_g_mass_meas
                    meas_sigma_g_mass[distr_count] = sigma_g_mass_meas
                    scaled_Dg_mass[distr_count] = D_g_mass_scale
                    scaled_sigma_g_mass[distr_count] = sigma_g_mass_scale
                
                    # lognormal distributions
                    meas_size_lognorm[distr_count, :] = lognorm_dNdlogDp_meas
                    scaled_size_lognorm[distr_count, :] = lognorm_dNdlogDp_scale
                
                    meas_mass_lognorm[distr_count, :] = lognorm_dMdlogDp_meas
                    scaled_mass_lognorm[distr_count, :] = lognorm_dMdlogDp_scale
                    
                # Write bin indices for all incandescent particles.
                _safe_create_hdf_dataset(
                    hdf,
                    f'{n_particles}_incand_size_bin_td_icing',
                    incand_size_bin,
                    dtype=np.float32  # or float64
                )
                
                # Create / overwrite output group
                out_group = f'BHBL_{n_bins}bin_distributions_time_delay_icing'
                if out_group in hdf:
                    del hdf[out_group]
                g = hdf.create_group(out_group)
                
                g.create_dataset('raw_bin_edges', data=bin_edges)
                g.create_dataset('raw_dlogDp', data=dlogDp)
                g.create_dataset('raw_bin_centers', data=bin_centers)
                
                g.create_dataset('lognorm_bin_edges', data=lognorm_bin_edges)
                g.create_dataset('lognorm_dlogDp', data=lognorm_dlogDp)
                g.create_dataset('lognorm_bin_centers', data=lognorm_bin_centers)
                
                g.create_dataset('incand_N_per_bin', data=incand_N_per_bin)
                
                g.create_dataset('meas_size_raw', data=meas_size_raw)
                g.create_dataset('scaled_size_raw', data=scaled_size_raw)
                g.create_dataset('meas_mass_raw', data=meas_mass_raw)
                g.create_dataset('scaled_mass_raw', data=scaled_mass_raw)
                
                g.create_dataset('meas_size_lognorm', data=meas_size_lognorm)
                g.create_dataset('scaled_size_lognorm', data=scaled_size_lognorm)
                g.create_dataset('meas_mass_lognorm', data=meas_mass_lognorm)
                g.create_dataset('scaled_mass_lognorm', data=scaled_mass_lognorm)
                
                g.create_dataset('meas_Dg_size', data=meas_Dg_size)
                g.create_dataset('meas_sigma_g_size', data=meas_sigma_g_size)
                g.create_dataset('scaled_Dg_size', data=scaled_Dg_size)
                g.create_dataset('scaled_sigma_g_size', data=scaled_sigma_g_size)
                
                g.create_dataset('meas_Dg_mass', data=meas_Dg_mass)
                g.create_dataset('meas_sigma_g_mass', data=meas_sigma_g_mass)
                g.create_dataset('scaled_Dg_mass', data=scaled_Dg_mass)
                g.create_dataset('scaled_sigma_g_mass', data=scaled_sigma_g_mass)

                print(f'Finished writing all datasets for {hdf_file}.')

        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def calc_coating_thickness(
        hdf5_folder,
        target_files=None,
        exclude_files=None,
        max_thickness = 700 # nm
    ):
    
    """
    Calculate the coating thickness for all LEO fitted particles.
    Create a final LEO flag that includes:
        LEO_IsValid
        LEO_Overshoot_FLag
        LEO_Undershoot_Flag
        LEO_Split_Sat_Flag
        LEO_Fail_Flag
        Negative thickness flag
    """
    
    REASON_CODES = {
    0: "Valid LEO + valid coating thickness",
    1: "Negative coating thickness",
    2: "Coating thickness exceeds max",
    3: "Failed LEO quality flags",
    4: "Non-finite diameter(s)"
}

    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )

    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]

        # -------------------------
        # Load HDF5 datasets
        # -------------------------
        with h5py.File(hdf_file, "r+") as hdf:
            
            try:
                bc_diam = hdf["BHBL_BCdiam_nm"][:]
                rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
                valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]
                os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)
                us_flag = hdf["LEO_Workflow/LEO_Undershoot_Flag"][:].astype(bool)
                split_sat_flag = hdf["LEO_Workflow/LEO_Split_Sat_Flag"][:].astype(bool)
                
                if not (
                    bc_diam.shape == rec_diam.shape ==
                    valid.shape == leo_fail_flag.shape
                ):
                    raise ValueError("LEO datasets have mismatched shapes")

    
                leo_mask = (
                    np.isfinite(bc_diam) &
                    np.isfinite(rec_diam) &
                    valid &
                    np.isnan(leo_fail_flag) &
                    (~os_flag) &
                    (~us_flag) &
                    (~split_sat_flag)               
                )
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            n_particles = bc_diam.shape[0]
            
            coat_thickness = (rec_diam - bc_diam) / 2

            valid_thickness_mask = (
                np.isfinite(coat_thickness) &
                (coat_thickness >= 0) &
                (coat_thickness < max_thickness)
            )
            
            final_leo_mask = leo_mask & valid_thickness_mask
            
            coat_thickness_all = np.full(n_particles, np.nan, dtype=np.float32)
            coat_thickness_all[leo_mask] = coat_thickness[leo_mask]
            
            gp = hdf.require_group("LEO_Workflow")
        
            for name in ["LEO_CoatThick_nm", "LEO_Final_Valid_Flag", "LEO_Valid_CoatThick_Flag"]:
                if name in gp:
                    del gp[name]
        
            gp.create_dataset(
                "LEO_CoatThick_nm",
                data=coat_thickness_all,
                dtype=np.float32
            )
        
            gp.create_dataset(
                "LEO_Final_Valid_Flag",
                data=final_leo_mask.astype(np.uint8),
                dtype=np.uint8
            )
            
            gp.create_dataset(
                "LEO_Valid_CoatThick_Flag",
                data=valid_thickness_mask.astype(np.uint8),
                dtype=np.uint8
            )
            
            reason = np.zeros(n_particles, dtype=np.uint8)
            # Start with everything invalid
            reason[:] = 3  # default: failed LEO quality
            
            # Non-finite diameters (highest priority failure)
            bad_diam_mask = ~(np.isfinite(bc_diam) & np.isfinite(rec_diam))
            reason[bad_diam_mask] = 4
            
            # LEO-valid but bad thickness
            neg_thick_mask = leo_mask & (coat_thickness < 0)
            too_thick_mask = leo_mask & (coat_thickness >= max_thickness)
            
            reason[neg_thick_mask] = 1
            reason[too_thick_mask] = 2
            
            # Fully valid particles (overwrite last)
            reason[final_leo_mask] = 0

            total = n_particles

            n_leo_valid = leo_mask.sum()
            n_final_valid = final_leo_mask.sum()
            
            n_neg = np.sum(reason == 1)
            n_too_thick = np.sum(reason == 2)
            n_leo_fail = np.sum(reason == 3)
            n_bad_diam = np.sum(reason == 4)
            
            print(
                f"\n📄 {os.path.basename(hdf_file)}\n"
                f"  Total particles           : {total}\n"
                f"  LEO-valid (pre-thickness) : {n_leo_valid}\n"
                f"  Final valid (with coat)   : {n_final_valid}\n"
                f"  ─────────────────────────────\n"
                f"  Failures:\n"
                f"    Negative thickness      : {n_neg}\n"
                f"    Thickness ≥ {max_thickness} nm : {n_too_thick}\n"
                f"    LEO quality failure     : {n_leo_fail}\n"
                f"    Non-finite diameters    : {n_bad_diam}\n"
            )
            
            print(f'Finished processing {hdf_file}')
            
def calc_frac_leo_fitted_incand_coating_thickness_stats(
        hdf5_folder,
        target_files=None,
        exclude_files=None,
        n_bins = 20
        ):
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )

    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]

        # -------------------------
        # Load HDF5 datasets
        # -------------------------
        with h5py.File(hdf_file, "r+") as hdf:
            
            try:
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                
                final_leo_flag = hdf["LEO_Workflow/LEO_Final_Valid_Flag"][:].astype(bool)
                coat_thickness = hdf["LEO_Workflow/LEO_CoatThick_nm"][:]
                
                gp = hdf.require_group('Distr info time delay icing')
                distr_ids = gp['5000_td_icing_distr_id'][:]
                distr_id_per_part = gp['5000_td_icing_distr_id_per_particle'][:]
                size_bin_per_part = hdf['5000_incand_size_bin_td_icing'][:]
                
                incand_per_bin = hdf['BHBL_20bin_distributions_time_delay_icing/incand_N_per_bin'][:]
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            # Now calculate the number of particles for each distribution and bin
            # that were successfully LEO fitted. Save the actual number as well as the fraction
            # Then save statistics for the coating thickness for each bin
            
            # Preallocate arrays:
            N = len(distr_ids)
            
            leo_N_per_bin = np.zeros((N, n_bins), dtype=np.int32)
            leo_frac_per_bin = np.full((N, n_bins), np.nan)

            leo_ct_median = np.full((N, n_bins), np.nan)
            leo_ct_mean   = np.full((N, n_bins), np.nan)
            leo_ct_std    = np.full((N, n_bins), np.nan)
            
            for distr_count, distr_id in enumerate(distr_ids):
                id_mask = distr_id_per_part == distr_id
                
                distr_incand_mask = (valid_incand_mask & id_mask)
                distr_leo_mask = valid_incand_mask & final_leo_flag & id_mask # valid_incand_mask and final_leo_flag should be redundant, but I'll add just to be sure.
                
                if not np.any(distr_incand_mask):
                    # If there are no incandescent particles for this distribution, it's best to leave everything as NaN
                    continue
                
                for bin_idx in range(1, n_bins + 1):  # 1-based bins

                    bin_mask = (size_bin_per_part == bin_idx) & distr_incand_mask # distr_incand_mask should be redundant since a size bin per particle was not assigned unless a particle was incandescent, but at least this focuses bin_mask to just the particles of this distribution instead of all particles across the entire flight falling in a certain bin.

                    leo_mask_bin = distr_leo_mask & bin_mask # isolating just the leo particles in this distribution in this size bin
                    n_leo = np.sum(leo_mask_bin)

                    leo_N_per_bin[distr_count, bin_idx - 1] = n_leo

                    if n_leo == 0:
                        continue

                    ct_vals = coat_thickness[leo_mask_bin] # isolating coating thicknesses for these particles in this distribution and this size bin
                    ct_vals = ct_vals[np.isfinite(ct_vals)]

                    if ct_vals.size == 0:
                        continue

                    leo_ct_median[distr_count, bin_idx - 1] = np.nanmedian(ct_vals)
                    leo_ct_mean[distr_count, bin_idx - 1]   = np.nanmean(ct_vals)
                    leo_ct_std[distr_count, bin_idx - 1]    = np.nanstd(ct_vals)

                
                if np.any(leo_N_per_bin[distr_count] > incand_per_bin[distr_count]):
                    print(f"⚠️ Leo > incand in distr {distr_id} ({os.path.basename(hdf_file)})")

                # --- Fraction ---
                incand_row = incand_per_bin[distr_count, :]
                valid = incand_row > 0

                leo_frac_per_bin[distr_count, valid] = (
                    leo_N_per_bin[distr_count, valid] / incand_row[valid]
                ) # if there is a row and size bin where incand_per_bin = 0, then frac will remain as NaN

            # --- Write outputs ---
            out_group = 'LEO_BHBL_20bin_stats_td_icing'
            if out_group in hdf:
                del hdf[out_group]
            g = hdf.create_group(out_group)

            g.create_dataset('leo_N_per_bin', data=leo_N_per_bin)
            g.create_dataset('leo_frac_per_bin', data=leo_frac_per_bin)

            g.create_dataset('coat_thick_median_nm', data=leo_ct_median)
            g.create_dataset('coat_thick_mean_nm', data=leo_ct_mean)
            g.create_dataset('coat_thick_std_nm', data=leo_ct_std)

            print(f"✅ Finished LEO bin stats for {os.path.basename(hdf_file)}") 
            
def create_iso_icing_blank_quality_flag(hdf5_folder, 
                                    excel_filepath,
                                    sheetname,
                                    date_col_name = 'Flight Date',
                                    start_col = 'Start Time',
                                    stop_col = 'Stop Time',
                                    reason_col = 'Reason',
                                    target_files = None,
                                    exclude_files = None,
                                    n_particles = 5000):
    
    issue_df = pd.read_excel(excel_filepath, sheet_name=sheetname)
    # Ensure Date column is string YYYYMMDD
    issue_df[date_col_name] = (
        issue_df[date_col_name]
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.strip()
    )
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')        
        
        file_date = _extract_date_from_filename(hdf_file)
        if file_date is None:
            print(f"⚠️ Could not extract date from filename: {hdf_file}")
            continue
        
        # Look up matching rows
        rows = issue_df.loc[
            issue_df[date_col_name] == file_date
        ]
        
        with h5py.File(hdf_file, "r+") as hdf:
            gp = hdf.require_group('Distr info time delay')
            
            try:
                distr_start = gp[f'{n_particles}_td_distr_Time_Start'][:]
                distr_stop = gp[f'{n_particles}_td_distr_Time_Stop'][:]
                distr_dur = gp[f'{n_particles}_td_distr_duration'][:]
                inlet_type = gp[f'{n_particles}_td_distr_inlet_type'][:]
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            N = len(distr_start)
            
            time_frac_issues = np.zeros(N, dtype=np.float64)
            issue_str = np.full(N, "", dtype=object)
            
            for i_distr, (t0, t1, dur, inl_type) in enumerate(zip(distr_start, distr_stop, distr_dur, inlet_type)):
                
                if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
                    continue
                if inl_type == 1:
                    print(f'Skipping {i_distr} due to inlet type = {inl_type}')
                    continue
                if not np.isfinite(dur) or dur <= 0:
                    continue
                
                overlap_time = 0.0
                reasons = set()

                # Loop over issue intervals
                for _, row in rows.iterrows():
                    iss_start = row[start_col]
                    iss_stop  = row[stop_col]
                    reason    = str(row[reason_col]).strip()

                    if not np.isfinite(iss_start) or not np.isfinite(iss_stop):
                        continue

                    # Compute overlap
                    overlap = max(0, min(t1, iss_stop) - max(t0, iss_start))
                    if overlap > 0:
                        overlap_time += overlap
                        if reason and reason.lower() != "nan":
                            reasons.add(reason)

                if overlap_time > 0:
                    time_frac_issues[i_distr] = min(overlap_time / dur, 1.0)
                    issue_str[i_distr] = ", ".join(sorted(reasons))
                else:
                    time_frac_issues[i_distr] = 0.0
                    issue_str[i_distr] = ""

            # --- Write outputs ---
            def _safe_write(name, data, dtype=None):
                if name in gp:
                    del gp[name]
                gp.create_dataset(name, data=data, dtype=dtype)

            _safe_write(
                f"{n_particles}_td_iso_time_frac_unfavorable",
                time_frac_issues,
                dtype=np.float64
            )

            _safe_write(
                f"{n_particles}_td_iso_unfavorable_reason",
                issue_str,
                dtype=h5py.string_dtype(encoding='utf-8')
            )

            print(f"✅ Quality flags written for {os.path.basename(hdf_file)}")
                
                
            gp.create_dataset('Time frac unfavorable sampling', data=time_frac_issues)

def create_filtered_bc_mass_1hz_for_iso_issues(hdf5_folder,
                                               merge_nc_folder,
                                               tkoff_land_info,
                                               excel_filepath,                                             
                                               sheetname,
                                               date_col_name = 'Flight Date',
                                               start_col = 'Start Time',
                                               stop_col = 'Stop Time',
                                               reason_col = 'Reason',
                                               target_files = None,
                                               exclude_files = None,
                                               n_particles = 5000):
    
    issue_df = pd.read_excel(excel_filepath, sheet_name=sheetname)
    # Ensure Date column is string YYYYMMDD
    issue_df[date_col_name] = (
        issue_df[date_col_name]
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.strip()
    )
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
        )
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')

        # Get just the filename (no folder path)
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        # Look for matching .nc files
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        
        if len(matching_nc) == 0:
            print(f"⚠️ No matching .nc file found for date {date_str}")
            nc_file = None
        elif len(matching_nc) == 1:
            nc_file = matching_nc[0]
            print(f"🔗 Matched .nc file: {nc_file}")
        else:
            print(f"⚠️ Multiple .nc files found for date {date_str}:")
            for nc in matching_nc:
                print("  -", nc)
            nc_file = matching_nc[0]  # or handle differently
            
        if nc_file is not None:
            ds = xr.open_dataset(nc_file)
            merge_time = ds['Time_Start'].values
            # Priority: Use corrected flag if present
            if 'InletFlag_LARGE_ELECorrected' in ds.variables:
                print(f"✔ Using corrected flag: InletFlag_LARGE_ELECorrected for {date_str}")
                inlet_flag = ds['InletFlag_LARGE_ELECorrected'].values
            else:
                print("⚠️ Corrected flag not found — using original InletFlag_LARGE for {date_str}")
                inlet_flag = ds['InletFlag_LARGE'].values        
        
        file_date = _extract_date_from_filename(hdf_file)
        if file_date is None:
            print(f"⚠️ Could not extract date from filename: {hdf_file}")
            continue
        
        # Look up matching rows
        rows = issue_df.loc[
            issue_df[date_col_name] == file_date
        ]
        
        # Get take off and landing time for this flight
        flight_row = tkoff_land_info['Date'].astype(str).values == date_str
        tkoff_time = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
        land_time = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
        
        with h5py.File(hdf_file, "r+") as hdf:
            gp = hdf.require_group('SizeMassDist_1s_Resolution_Time_Delay_2')
            
            try:
                bc_time = np.floor(gp['bhbl_time_bin_centers_1s_td'][:])
                bc_mass = gp['bhbl_mass_conc_per_1s_scaled_ngm3_td'][:] 
                n_sec = len(bc_time)
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            bc_time = np.floor(bc_time).astype(int)

            flight_mask_1hz = (
                (bc_time >= tkoff_time) &
                (bc_time <= land_time)
            )

            issue_flag_1hz = np.zeros(n_sec, dtype=np.uint8)
            bc_mass_filtered = np.full(n_sec, np.nan)
            inlet_flag_1hz = np.full(n_sec, np.nan)
            
            merge_time_sec = np.floor(merge_time).astype(int)

            from collections import defaultdict
            sec_to_inlet = defaultdict(list)
            
            for t, flg in zip(merge_time_sec, inlet_flag):
                if np.isfinite(flg):
                    sec_to_inlet[t].append(flg)
            
            for i, t in enumerate(bc_time):
                if not flight_mask_1hz[i]:
                    continue
                if t in sec_to_inlet:
                    inlet_flag_1hz[i] = np.nanmax(sec_to_inlet[t])  # CVI wins
                    
            for _, row in rows.iterrows():
                iss_start = row[start_col]
                iss_stop  = row[stop_col]
            
                if not np.isfinite(iss_start) or not np.isfinite(iss_stop):
                    continue
            
                bad = (
                    (bc_time >= iss_start) &
                    (bc_time <= iss_stop) &
                    flight_mask_1hz
                )
            
                issue_flag_1hz[bad] = 1
                
            bc_mass_filtered[:] = bc_mass[:]  # start from original

            bad_iso = (
                flight_mask_1hz &          # only in flight
                (issue_flag_1hz == 1) &     # icing issue
                (inlet_flag_1hz == 0)       # isokinetic only
            )
            
            bc_mass_filtered[bad_iso] = np.nan
            # Remove everything outside flight
            bc_mass_filtered[~flight_mask_1hz] = np.nan
            
            # --- Write outputs ---
            def _safe_write(name, data, dtype=None):
                if name in gp:
                    gp[name][...] = data
                gp.create_dataset(name, data=data, dtype=dtype)
            
            _safe_write('inlet_flag_1hz', inlet_flag_1hz, np.float32)
            _safe_write('icing_issue_flag_1hz', issue_flag_1hz, np.uint8)
            _safe_write('flight_mask_1hz', flight_mask_1hz.astype(np.uint8), np.uint8)
            _safe_write(
                'bhbl_mass_conc_per_1s_scaled_ngm3_td_iso_issues_filtered',
                bc_mass_filtered,
                np.float64
            )
            _safe_write('bc_mass_was_filtered_flag', bad_iso.astype(np.uint8), np.uint8)
            
def add_pbp_icing_flag(hdf5_folder,
                       excel_filepath,
                       sheetname,
                       date_col_name = 'Flight Date',
                       start_col = 'Start Time',
                       stop_col = 'Stop Time',
                       reason_col = 'Reason',
                       target_files=None,
                       exclude_files=None,
                       ):
    
    issue_df = pd.read_excel(excel_filepath, sheet_name=sheetname)
    # Ensure Date column is string YYYYMMDD
    issue_df[date_col_name] = (
        issue_df[date_col_name]
        .astype(str)
        .str.replace(r'\.0$', '', regex=True)
        .str.strip()
    )
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')

        file_date = _extract_date_from_filename(hdf_file)
        if file_date is None:
            print(f"⚠️ Could not extract date from filename: {hdf_file}")
            continue
        
        # Look up matching rows
        rows = issue_df.loc[
            issue_df[date_col_name] == file_date
        ]
        
        with h5py.File(hdf_file, "r+") as hdf:
           
            try:
                pbp_time = np.floor(hdf['TimeWave_Delay_Adjusted'][:]).astype(int)
                pbp_inlet_type = hdf['InletFlag_SP2_particle_Delay_Adjusted'][:] 
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            n_pbp = len(pbp_time)
            pbp_icing_flag = np.zeros(n_pbp, dtype=np.uint8)
            
            if rows.empty:
                print("ℹ️ No icing periods for this flight")
            else:               
                for _, row in rows.iterrows():
                    
                    iss_start = row[start_col]
                    iss_stop  = row[stop_col]
                    
                    if not np.isfinite(iss_start) or not np.isfinite(iss_stop):
                        continue
                    
                    icing_flag = (
                        (pbp_time >= iss_start) & 
                        (pbp_time <= iss_stop) &
                        (pbp_inlet_type == 0)
                        )
                    
                    pbp_icing_flag[icing_flag] = 1
                
            dset_name = 'Icing_flag_per_particle'
            if dset_name in hdf:
                del hdf[dset_name]
                
            hdf.create_dataset(
                dset_name, 
                data=pbp_icing_flag, 
                dtype=np.float64
                )
            
            print("Total particles:", n_pbp)
            print("Icing-flagged particles:", pbp_icing_flag.sum())
            print("Fraction iced:", pbp_icing_flag.mean())

def truncate_bc_mass_1hz_takeoff_landing(hdf5_folder,
                                               target_files = None,
                                               exclude_files = None):
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        
        with h5py.File(hdf_file, "r+") as hdf:
            gp = hdf.require_group('SizeMassDist_1s_Resolution_Time_Delay_2')
            
            try:
                bc_time = gp['bhbl_time_bin_centers_1s_td'][:].astype(int)
                bc_mass_filtered = gp['bhbl_mass_conc_per_1s_scaled_ngm3_td_iso_issues_filtered'][:]
                flight_mask_1hz = gp['flight_mask_1hz'][:]
                
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            if flight_mask_1hz.shape[0] != bc_time.shape[0]:
                raise ValueError(
                    f"flight_mask_1hz length mismatch in {os.path.basename(hdf_file)}"
                )
            mask = (flight_mask_1hz == 1)
            bc_time_cutoff = bc_time[mask]
            bc_mass_cutoff = bc_mass_filtered[mask]
            
            # --- Write outputs ---
            def _safe_write(name, data, dtype=None):
                if name in gp:
                    del gp[name]
                gp.create_dataset(name, data=data, dtype=dtype)
            
            _safe_write('bc_time_1hz_tkoff_lnd', 
                        bc_time_cutoff, 
                        int)
            _safe_write('bc_mass_ngm3_stp_icing_td_tkoff_lnd', 
                        bc_mass_cutoff, 
                        np.float64)
   