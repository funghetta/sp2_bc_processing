# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 14:35:47 2025

@author: eedward5

These are the functions that accomplish the following:
    
    Main script to apply leo technique to flight data.
    1. Will go through flight data now and determine laser profile info for all particles.
    2. Will use that laser info to create a reconstructed curve from the split trace - and will use cal data to estimate size from this.
    3. Will apply new calibration coefficients for AmmSO4 to scattering peak heights.
    
"""

import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LogNorm
from scipy.stats import linregress
from scipy.optimize import curve_fit
import warnings
from typing import Dict, Any
from joblib import Parallel, delayed
from contextlib import contextmanager
from tqdm import tqdm
import joblib

import multiprocessing

import W0_Calculating_laser_beam_intensity_profiles as laser
import ZG_Leo_fitting_known_species_sizes_split2center_stats as leo
import ZH_Redo_Calibrations_PSL_AmmSO4_FullSoot as redo_cal

def load_file_to_plot_8_ch(hdf5_folder, target_file, row,  
                           flight_file=True, calibration_file=False
                           ):
    hdf_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file in enumerate(hdf_files):
        # ✅ Skip files that aren't the target file
        if target_file not in hdf_file:
                print(f"⏭️ Skipping {hdf_file} — not the target file.")
                continue
        else:
            print(f"Found matching file for {target_file}: {os.path.basename(hdf_file)}")
    
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        with h5py.File(hdf_file, 'r') as hdf:
            plot_any_row_all_8_ch_data(hdf, date_str, row, flight_file=flight_file,
                                       calibration_file=calibration_file)
    

def plot_any_row_all_8_ch_data(hdf, date_str, row, flight_file=False, calibration_file=False):
    """
    Plots all 8 channels for a specific particle (row) in the target HDF5 file.
    The point of this function is to help me decide if a consistent split point
    between ch3 and ch7 is sufficient for it to be LEO fitted.
    The answer is no, I should also require either a ch3 or ch7 classification bit
    to be set.
    
    Parameters
    ----------
    hdf_folder : str
        Path to folder containing HDF5 files.
    target_file : str
        Substring or filename to identify the HDF5 file.
    row : int
        Row index (particle index) to plot.
    """
    
    channel_nums = np.arange(8)  # 0 to 7

    fig, axes = plt.subplots(4, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    if flight_file:
        rec_profile = hdf['LEO_Workflow/LEO_Rec_Profile'][row, :]
        bc_diam = hdf['BHBL_BCdiam_nm'][row]
        rec_diam = hdf['LEO_Workflow/LEO_Rec_Diam_nm'][row]
        split_ch = hdf['LEO_Flags/LEO_SplitChannelUsed'][row]
        fig.suptitle(f'{date_str} — Particle {row}\nBC diam: {bc_diam:.1f}, Rec diam: {rec_diam:.2f}', fontsize=14)
        
    if calibration_file:
        rec_profile_ch3 = hdf['Laser_Profile/Rec_Profile_ch3'][row, :]
        rec_profile_ch7 = hdf['Laser_Profile/Rec_Profile_ch7'][row, :]
        rec_diam = hdf['Laser_Profile/SHSL_OptDiam_reconstructed_nm'][row]
        dma_diam = hdf['DMA diameter nm'][row]
        fig.suptitle(f'{date_str} — Particle {row}\nDMA diam: {dma_diam:.1f}, Rec diam: {rec_diam:.2f}', fontsize=14)
    
    for j, ch_num in enumerate(channel_nums):
        dataset_name = f'Data_ch{ch_num}'
        if dataset_name not in hdf:
            print(f"⚠️ {dataset_name} not found in {date_str}")
            continue
        
        try:
            data = hdf[dataset_name][row, :]
        except Exception as e:
            print(f"❌ Error reading {dataset_name} row {row}: {e}")
            continue
        x = np.arange(len(data))
        
        if ch_num == 7:
            data = -data  # invert channel 7
        
        ax = axes[j]
        ax.plot(x, data, color='blue')
        ax.set_title(f'ch{ch_num}', fontsize=10)
        ax.set_xlabel('Time')
        ax.set_ylabel('Signal')
        
        if flight_file and ch_num == split_ch:
            ax.plot(x, rec_profile, 'red')
            
        if calibration_file and ch_num == 3:
            ax.plot(x, rec_profile_ch3, 'red')
            
        if calibration_file and ch_num == 7:
            ax.plot(x, rec_profile_ch7, 'red')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

def check_agreement_for_undershoot(hdf5_folder, check_dict):

    out_dict = {}
    
    hdf_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    
    for hdf_file in hdf_files:

        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]   # Extract date from filename

        # Only process flights in check_dict
        if date_str not in check_dict:
            continue

        print(f"Found matching file for {date_str}: {filename}")
        metrics_rows = []
        
        with h5py.File(hdf_file, "r") as hdf:
            
            # Load full arrays outside loop (faster)
            split_chan_all = hdf["LEO_Flags/LEO_SplitChannelUsed"][:]
            fit_to_all     = hdf["LEO_Workflow/LEO_Fit_Until"][:].astype(int)
            
            rec_prof_all   = hdf['LEO_Workflow/LEO_Rec_Profile'][:]  # shape = (N, T)
            
            raw_data_ch3 = hdf['Data_ch3'][:]
            raw_data_ch7 = hdf['Data_ch7'][:]
            
            for row in check_dict[date_str]:
                
                split_chan = split_chan_all[row]
                # Extract all datasets
                if split_chan == 3:
                    raw_split = raw_data_ch3[row, :]
                elif split_chan == 7:
                    raw_split = -raw_data_ch7[row, :] 
                else:
                    print(f"Skipping particle {row}: invalid split channel {split_chan}")
                    continue
                
                rec_prof = rec_prof_all[row, :]
                fit_to_val = fit_to_all[row]
                
                start = max(0, fit_to_val - 5)
                
                rec_segment = rec_prof[start:fit_to_val]
                raw_segment = raw_split[start:fit_to_val]
                
                # Compute pointwise ratio
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio_segment = raw_segment / rec_segment
                
                # ---- Compute metrics ----
                rmse = np.sqrt(np.mean((raw_segment - rec_segment)**2))

                with np.errstate(divide='ignore', invalid='ignore'):
                    mape = np.nanmean(np.abs((raw_segment - rec_segment) / rec_segment)) * 100
                    smpe = np.nanmean((raw_segment - rec_segment) / rec_segment) * 100

                if (np.all(np.isfinite(raw_segment)) and 
                    np.all(np.isfinite(rec_segment)) and 
                    np.std(raw_segment) > 0 and 
                    np.std(rec_segment) > 0):

                    corr = np.corrcoef(raw_segment, rec_segment)[0, 1]
                else:
                    corr = np.nan
                
               # Create base row
                row_dict = {
                    "particle": row,
                    "RMSE": rmse,
                    "MAPE": mape,
                    "SMPE": smpe,
                    "Corr": corr,
                    "Start": start,
                    "Fit to": fit_to_val
                }

                # Add ratio columns (pad to length 5 if needed)
                for i in range(5):
                    colname = f"ratio_{i+1}"
                    if i < len(ratio_segment):
                        row_dict[colname] = ratio_segment[i]
                    else:
                        row_dict[colname] = np.nan

                metrics_rows.append(row_dict)
                
        df = pd.DataFrame(metrics_rows).set_index("particle")
        out_dict[date_str] = df
                
    return out_dict
       
def check_ch0_ch4_purely_scat_bits(hdf_folder, target_file=None, exclude_files=None):
    ch0_bit = 1 
    ch4_bit = 4
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file_path in enumerate(hdf_files):
        # ✅ Skip files that contain any of the exclude file substrings
        if exclude_files and any(tag in hdf_file_path for tag in exclude_files):
            print(f"⏭️ Skipping {hdf_file_path} — in the 'exclude' list.")
            continue
        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
        print(f'Processing {i+1}/{total_files} : {hdf_file_path}')
        with h5py.File(hdf_file_path, 'r') as hdf:       
            try:
                purely_scat_mask = np.asarray(hdf['Purely_Scat_Mask_1True'][:]).astype(bool)
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:]).astype(bool)
                inlet_mask = np.asarray(hdf['5000_distr_id_per_particle'][:])
            except KeyError:
                raise KeyError("HDF missing required data arrays: 'Classification_Higher_Threshold', 'Saturation', or 'Purely_Scat_Mask_1True'")

            pure_scat_inlet_mask = purely_scat_mask & (inlet_mask >= 0)
            n_pure_scat_inlet = np.sum(pure_scat_inlet_mask)            

            just_ch0_mask = (
                pure_scat_inlet_mask &
                ((classification_higher_threshold & ch0_bit) > 0) &
                ((saturation & ch0_bit) == 0) & 
                ((classification_higher_threshold & ch4_bit) == 0) 
                )
            
            tot_just_ch0 = np.sum(just_ch0_mask)

            if tot_just_ch0 == 0:
                print('No purely scattering particles have only ch0 firing.')
                continue
            
            # Show the first few indices
            just_ch0_indices = np.flatnonzero(just_ch0_mask)
            n_to_list = min(tot_just_ch0, 5)
            
            print(f'{tot_just_ch0} have just ch0 out of {n_pure_scat_inlet} purely scattering inlet particles')
            print(f'First few indices: {just_ch0_indices[:n_to_list]}')               

def build_leo_precompute_flags_and_neighbors(
    hdf_folder: str,
    n_particles: int = 5000,
    int_extend: int = 10,
    exclude_files: list | None = None,
    target_file: str | None = None,
    del_existing_groups: bool = False,
    verbose: bool = True
):
    """
    Precompute and store LEO / purely-scatter flags and neighbor indices per HDF file.

    Saves (groups and datasets):
      /LEO_Flags/
        - LEO_IsValid          (int8)  1 if particle qualifies for LEO processing, else 0
        - LEO_SplitChannelUsed (int8)  7 | 3 | 0
        - LEO_HasValidInletFlag(int8)  1 if inlet id >= 0 else 0
      /PS_Flags/
        - PS_IsValid           (int8)  1 if purely-scat particle is usable as neighbor
        - PS_ScatChannelUsed   (int8)  4 | 0 | -1  (4 preferred, else 0, if neither channel is available use -1)
        - PS_SplitChannelUsed  (int8)  7 | 3 | -1 (7 preferred, else 3, if neither channel is available use -1)
        - PS_PkPos             (int32/float) peak position (from PkPos_chX) for chosen scat channel (nan if missing)
        - PS_SplitPos          (int32/float) split pos for chosen split channel (nan if missing)
        - PS_Offset            (float32) baseline (from Base_chX) for chosen scat channel
        - PS_PeakHeight        (float32) peak height used for normalization (from PkHt_chX)
      /LEO_Workflow/
        - LEO_Neighbor_Idxs    (int32) shape (n_particles_total, 2*int_extend) neighbor indices ( -1 if missing )

    Parameters
    ----------
    hdf_folder: str
      folder containing *.h5 files
    n_particles: int
      number of particles used in earlier distr id grouping (used only for locating inlet dataset key)
    int_extend: int
      number of neighbors on each side (so stored neighbor vector length = 2*int_extend)
    exclude_files: list[str] or None
      substrings of filenames to exclude
    target_file: str or None
      a substring - if provided, only files containing it are processed
    del_existing_groups: bool
      if True, existing LEO_Flags / PS_Flags / LEO_Workflow groups will be deleted and recreated
    verbose: bool
      print progress

    Returns
    -------
    created_summary: dict
      summary per file of paths written
    """
    # --- Bit mapping (match how classification/saturation bits are used in your code) ---
    # these values reflect the bit masks used in your past code:
    CH0_BIT = 1    # scat ch0
    CH4_BIT = 4    # scat ch4
    # split bits 
    CH3_SPLIT_BIT = 16
    CH7_SPLIT_BIT = 32

    # preferred channel numbers for storing
    SPLIT_CH_PREF = [(7, CH7_SPLIT_BIT), (3, CH3_SPLIT_BIT)]   # prefer ch7 then ch3
    SCAT_CH_PREF  = [(4, CH4_BIT), (0, CH0_BIT)]               # prefer ch4 then ch0

    hdf5_files = sorted([os.path.join(hdf_folder, f)
                         for f in os.listdir(hdf_folder) if f.endswith('.h5')])
    total_files = len(hdf5_files)
    summary = {}

    for idx, hdf_file in enumerate(hdf5_files, start=1):
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {hdf_file} (in exclude list)")
            continue
        if target_file and (target_file not in hdf_file):
            if verbose:
                print(f"⏭️ Skipping {hdf_file} (doesn't match target_file)")
            continue

        if verbose:
            print(f"Processing {idx}/{total_files}: {hdf_file}")

        created = []
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                # Ensure core arrays exist
                required = [
                    'Valid_Incand_Mask_1True',
                    'Purely_Scat_Mask_1True',
                    'Classification_Higher_Threshold',
                    'Saturation',
                    f'Distr info time delay/{n_particles}_td_distr_id_per_particle'
                ]
                for r in required:
                    if r not in hdf:
                        raise KeyError(f"Required dataset '{r}' missing from {hdf_file}")

                valid_incand_mask = np.asarray(hdf['Valid_Incand_Mask_1True'][:]).astype(bool)
                purely_scat_mask   = np.asarray(hdf['Purely_Scat_Mask_1True'][:]).astype(bool)
                classification_h   = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation          = np.asarray(hdf['Saturation'][:])
                inlet_mask          = np.asarray(hdf[f'Distr info time delay/{n_particles}_td_distr_id_per_particle'][:])

                n_total = valid_incand_mask.shape[0]

                # ------ Phase 1: LEO candidate flags (split channel preference 7 -> 3) ------
                # determine split-channel availability (bit set and not saturated)
                split7_ok = ((classification_h & CH7_SPLIT_BIT) > 0) & ((saturation & CH7_SPLIT_BIT) == 0)
                split3_ok = ((classification_h & CH3_SPLIT_BIT) > 0) & ((saturation & CH3_SPLIT_BIT) == 0)

                # choose split channel: prefer 7, else 3, else -1
                leo_split_chan = np.full(n_total, -1, dtype=np.int8) # Initialize all to -1
                leo_split_chan[split7_ok] = 7
                # for remaining where not chosen but split3_ok True, set 3
                remaining_mask = (leo_split_chan == -1) & split3_ok
                leo_split_chan[remaining_mask] = 3

                # valid inlet flag
                leo_has_inlet = inlet_mask >= 0 # Bool already

                # inlet & incand & having a split channel -> LEO candidate
                leo_is_valid = (
                    leo_has_inlet & 
                    valid_incand_mask & 
                    (leo_split_chan != -1)
                ) # bool array
                
                # Now use this validity mask to overwrite the leo_split_chan info
                leo_split_chan[~leo_is_valid] = -1


                # ------ Phase 2: Purely-scattering neighbor flags & channel selection ------
                # For neighbor purely-scat particles we require:
                #  - purely_scat_mask True
                #  - at least one split bit set and not saturated for chosen split channel
                #  - at least one scat bit set and not saturated for chosen scat channel
                # Determine preferred scattering channel usage (ch4 preferred then ch0)
                scat4_ok = ((classification_h & CH4_BIT) > 0) & ((saturation & CH4_BIT) == 0)
                scat0_ok = ((classification_h & CH0_BIT) > 0) & ((saturation & CH0_BIT) == 0)

                ps_scat_chan = np.full(n_total, -1, dtype=np.int8) # Initialize all to -1
                ps_scat_chan[scat4_ok] = 4
                ps_scat_chan[(ps_scat_chan == -1) & scat0_ok] = 0  # 0 indicates ch0 as fallback

                # Determine preferred split channel for PS particles (ch7 then ch3)
                ps_split_chan = np.full(n_total, -1, dtype=np.int8) # Initialize all to -1
                ps_split_chan[split7_ok] = 7
                ps_split_chan[(ps_split_chan == -1) & split3_ok] = 3 # Sanity check: this should be same as leo_split_chan

                # Valid PS neighbor if purely_scat_mask & chosen scat channel available & chosen split channel available
                # Has to be purely scattering, must have at leaste one scat channel set, must have at least one split channel set
                ps_is_valid = (
                    purely_scat_mask & 
                    (ps_scat_chan != -1) & 
                    (ps_split_chan != -1)
                ) # bool array
                
                # Now use this validity mask to overwrite the ps_split_chan and ps_scat_chan info
                ps_scat_chan[~ps_is_valid] = -1
                ps_split_chan[~ps_is_valid] = -1


                # ------ Phase 2b: read per-channel small datasets for PS summarization (if present) ------
                # We'll try to read Base_{scat_ch}, PkHt_{scat_ch}, PkPos_{scat_ch}, PkSplitPos_{split_ch}
                # for ch0, ch4, ch3, ch7 — if missing, we fill NaNs
                def safe_get(name, default_shape=None, dtype=float):
                    if name in hdf:
                        return np.asarray(hdf[name][:])
                    else:
                        if default_shape is None:
                            return None
                        else:
                            return np.full(default_shape, np.nan, dtype=dtype)

                # load datasets if available (we expect 1D arrays for pos/offset/hight)
                default_shape = (n_total,)
                base_ch0 = safe_get('Base_ch0', default_shape, dtype=float)
                base_ch4 = safe_get('Base_ch4', default_shape, dtype=float)
                pkht_ch0 = safe_get('PkHt_ch0', default_shape, dtype=float)
                pkht_ch4 = safe_get('PkHt_ch4', default_shape, dtype=float)
                pkpos_ch0 = safe_get('PkPos_ch0', default_shape, dtype=float)
                pkpos_ch4 = safe_get('PkPos_ch4', default_shape, dtype=float)
                # split pos for ch3 and ch7
                pk_split_ch3 = safe_get('PkSplitPos_ch3', default_shape, dtype=float)
                pk_split_ch7 = safe_get('PkSplitPos_ch7', default_shape, dtype=float)

                # Now assemble PS per-particle quick values (choose based on ps_scat_chan/ps_split_chan)
                PS_PkPos    = np.full(default_shape, np.nan, dtype=float)
                PS_SplitPos = np.full(default_shape, np.nan, dtype=float)
                PS_Offset   = np.full(default_shape, np.nan, dtype=float)
                PS_PeakHt   = np.full(default_shape, np.nan, dtype=float)

                # For scat channel: ch4 -> use ch4 arrays, else ch0 -> use ch0 arrays
                use_ch4_mask = (ps_scat_chan == 4) & ps_is_valid # Must be a particle useful for laser profiling (purely scattering, at least one scat and split channel set) AND have ch4 set for scattering.
                use_ch0_mask = (ps_scat_chan == 0) & ps_is_valid  # Must be a particle useful for laser profiling (purely scattering, at least one scat and split channel set) AND have ch0 set for scattering.

                if base_ch4 is not None:
                    PS_Offset[use_ch4_mask] = base_ch4[use_ch4_mask]
                if base_ch0 is not None:
                    PS_Offset[use_ch0_mask] = base_ch0[use_ch0_mask]

                if pkht_ch4 is not None:
                    PS_PeakHt[use_ch4_mask] = pkht_ch4[use_ch4_mask]
                if pkht_ch0 is not None:
                    PS_PeakHt[use_ch0_mask] = pkht_ch0[use_ch0_mask]

                if pkpos_ch4 is not None:
                    PS_PkPos[use_ch4_mask] = pkpos_ch4[use_ch4_mask]
                if pkpos_ch0 is not None:
                    PS_PkPos[use_ch0_mask] = pkpos_ch0[use_ch0_mask]

                # For split position: ch7 preferred else ch3
                use_split7_mask = (ps_split_chan == 7) & ps_is_valid # Must be a particle useful for laser profiling (purely scattering, at least one scat and split channel set) AND have ch7 set for split point.
                use_split3_mask = (ps_split_chan == 3) & ps_is_valid # Must be a particle useful for laser profiling (purely scattering, at least one scat and split channel set) AND have ch3 set for split point.

                if pk_split_ch7 is not None:
                    PS_SplitPos[use_split7_mask] = pk_split_ch7[use_split7_mask]
                if pk_split_ch3 is not None:
                    PS_SplitPos[use_split3_mask] = pk_split_ch3[use_split3_mask]

                # ------ Phase 3: neighbor indices for each LEO particle ------
                # For each LEO particle, find the 10 purely scattering particles 
                # immediately before and after it in time, and store their dataset 
                # indices so we can later pull their scattering traces for beam-shape 
                # and laser calculations.
                pure_scat_indices = np.flatnonzero(ps_is_valid == 1)   # sorted indices
                leo_indices = np.flatnonzero(leo_is_valid == 1)

                neighbor_slots = 2 * int_extend
                LEO_Neigh = np.full((n_total, neighbor_slots), -1, dtype=np.int32)  # default -1

                if pure_scat_indices.size == 0 or leo_indices.size == 0:
                    if verbose:
                        print("No valid purely-scat or no valid LEO particles found in this file.")
                else:
                    # positions to search in the pure_scat_indices array
                    insert_positions = np.searchsorted(pure_scat_indices, leo_indices)

                    # For each LEO particle, select int_extend neighbors before and after (excluding the leo itself)
                    # We'll loop over leo_indices (expected to be much smaller than millions)
                    for ii, (leo_idx, pos) in enumerate(zip(leo_indices, insert_positions)):
                        # left side
                        left_start = max(0, pos - int_extend)
                        left_end = pos  # up to but not including pos
                        left = pure_scat_indices[left_start:left_end] # This ensures that we are only selecting purely scattering particles
                        # right side
                        right_start = pos
                        right_end = min(len(pure_scat_indices), pos + int_extend)
                        right = pure_scat_indices[right_start:right_end] # This ensures we are only selecting purely scattering particles

                        # If the LEO particle itself is purely scattering and included in arrays, exclude it
                        # remove leo_idx from left/right if present
                        if left.size and left[-1] == leo_idx:
                            left = left[:-1]
                        if right.size and right[0] == leo_idx:
                            right = right[1:]

                        # Take the up-to-int_extend neighbors most-proximal: get final left/right
                        left_trim = left[-int_extend:] if left.size >= int_extend else left
                        right_trim = right[:int_extend] if right.size >= int_extend else right

                        neighbors = np.concatenate([left_trim, right_trim])
                        # If neighbors fewer than expected, pad with -1
                        if neighbors.size < neighbor_slots:
                            pad = -np.ones(neighbor_slots - neighbors.size, dtype=np.int32)
                            neighbors = np.concatenate([neighbors, pad])

                        LEO_Neigh[leo_idx, :] = neighbors[:neighbor_slots] # Stores the indices of the purely scattering neightbors used to provide the laser profile information.

                # ------ Create or overwrite groups & datasets in HDF ------
                # Helper for group creation/overwrite
                def ensure_group(h5f, gname):
                    if gname in h5f:
                        if del_existing_groups:
                            del h5f[gname]
                            return h5f.create_group(gname)
                        else:
                            return h5f[gname]
                    else:
                        return h5f.create_group(gname)

                # LEO_Flags
                g_leo = ensure_group(hdf, 'LEO_Flags')
                # datasets: LEO_IsValid, LEO_SplitChannelUsed, LEO_HasValidInletFlag
                if 'LEO_IsValid' in g_leo:
                    del g_leo['LEO_IsValid']
                if 'LEO_SplitChannelUsed' in g_leo:
                    del g_leo['LEO_SplitChannelUsed']

                g_leo.create_dataset('LEO_IsValid', data=leo_is_valid.astype(np.int8))
                g_leo.create_dataset('LEO_SplitChannelUsed', data=leo_split_chan.astype(np.int8))

                created.extend([g_leo['LEO_IsValid'].name, g_leo['LEO_SplitChannelUsed'].name])

                # PS_Flags
                g_ps = ensure_group(hdf, 'PS_Flags')
                # remove if present
                for name in ['PS_IsValid', 'PS_ScatChannelUsed', 'PS_SplitChannelUsed',
                             'PS_PkPos', 'PS_SplitPos', 'PS_Offset', 'PS_PeakHeight']:
                    if name in g_ps:
                        del g_ps[name]

                g_ps.create_dataset('PS_IsValid', data=ps_is_valid.astype(np.int8))
                g_ps.create_dataset('PS_ScatChannelUsed', data=ps_scat_chan.astype(np.int8))
                g_ps.create_dataset('PS_SplitChannelUsed', data=ps_split_chan.astype(np.int8))

                # small arrays
                g_ps.create_dataset('PS_PkPos', data=PS_PkPos)
                g_ps.create_dataset('PS_SplitPos', data=PS_SplitPos)
                g_ps.create_dataset('PS_Offset', data=PS_Offset.astype(np.float32))
                g_ps.create_dataset('PS_PeakHeight', data=PS_PeakHt.astype(np.float32)) # Need this because I will normalize the data by this peak height.

                created.extend([
                    g_ps['PS_IsValid'].name, g_ps['PS_ScatChannelUsed'].name, g_ps['PS_SplitChannelUsed'].name,
                    g_ps['PS_PkPos'].name, g_ps['PS_SplitPos'].name, g_ps['PS_Offset'].name, g_ps['PS_PeakHeight'].name
                ])

                # LEO_Workflow: neighbors
                g_work = ensure_group(hdf, 'LEO_Workflow')
                if 'LEO_Neighbor_Idxs' in g_work:
                    del g_work['LEO_Neighbor_Idxs']
                g_work.create_dataset('LEO_Neighbor_Idxs', data=LEO_Neigh, dtype=np.int32)
                created.append(g_work['LEO_Neighbor_Idxs'].name)

                # flush to disk
                hdf.flush()

                if verbose:
                    print(f"✅ Wrote {len(created)} datasets in {hdf_file}")

                summary[os.path.basename(hdf_file)] = created

        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            summary[os.path.basename(hdf_file)] = {'error': str(e)}

    return summary

# Gaussian function for fitting
def gaussian(x, amp, mu, sigma, offset):
    return amp * np.exp(-0.5 * ((x - mu)/sigma)**2) + offset

def fit_gaussian_sigma(profile):
    """Fit a 1D profile to a Gaussian and return the sigma."""
    x = np.arange(profile.size)
    y = profile
    if np.all(np.isnan(y)) or y.max() == y.min():
        return np.nan
    try:
        p0 = [y.max(), np.argmax(y), profile.size/8, y.min()]
        popt, _ = curve_fit(gaussian, x, y, p0=p0, maxfev=1000)
        return abs(popt[2])
    except Exception:
        return np.nan

def compute_and_save_leo_sigma_split2center(
        hdf_folder, 
        exclude_files=None,
        target_file=None,
        int_extend=10,
        verbose=True):
    
    """
    Computes split-to-center and sigma for purely scattering neighbors per LEO particle
    and saves median values back to HDF under LEO_Workflow.

    Parameters
    ----------
    hdf_file : str
        Path to HDF file with LEO_Flags, PS_Flags, LEO_Workflow, and Data_chX datasets.
    int_extend : int
        Number of neighbors on each side (must match previous neighbor computation)
    verbose : bool
        Print progress
    """

    hdf5_files = sorted([
        os.path.join(hdf_folder, f)
        for f in os.listdir(hdf_folder)
        if f.endswith('.h5')
    ])

    total_files = len(hdf5_files)
    summary = {}

    for idx, hdf_file in enumerate(hdf5_files, start=1):

        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {hdf_file} (in exclude list)")
            continue

        if target_file and (target_file not in hdf_file):
            if verbose:
                print(f"⏭️ Skipping {hdf_file} (doesn't match target_file)")
            continue

        if verbose:
            print(f"Processing {idx}/{total_files}: {hdf_file}")

        try:
            with h5py.File(hdf_file, 'r+') as hdf:

                # ----------------------------------------------------------
                # Load LEO / PS flags
                # ----------------------------------------------------------
                leo_is_valid = hdf['LEO_Flags/LEO_IsValid'][:].astype(bool)
                neighbors = hdf['LEO_Workflow/LEO_Neighbor_Idxs'][:]

                ps_is_valid     = hdf['PS_Flags/PS_IsValid'][:].astype(bool)
                ps_scat_chan    = hdf['PS_Flags/PS_ScatChannelUsed'][:]
                ps_split_chan   = hdf['PS_Flags/PS_SplitChannelUsed'][:]
                ps_pkpos        = hdf['PS_Flags/PS_PkPos'][:]
                ps_splitpos     = hdf['PS_Flags/PS_SplitPos'][:]
                ps_offset       = hdf['PS_Flags/PS_Offset'][:]
                ps_peakht       = hdf['PS_Flags/PS_PeakHeight'][:]

                n_total = leo_is_valid.size

                # Load data channels
                data_ch0 = hdf['Data_ch0'][:]
                data_ch4 = hdf['Data_ch4'][:]

                # ----------------------------------------------------------
                # 1. Compute split2center & sigma for unique pure-scattering neighbors
                # ----------------------------------------------------------
                all_neighbor_idx = neighbors[leo_is_valid, :].flatten()
                all_neighbor_idx = all_neighbor_idx[all_neighbor_idx != -1]
                unique_neighbors = np.unique(all_neighbor_idx)

                split2center_per_pure_raw = np.full(n_total, np.nan, dtype=np.float32)
                split2center_per_pure_filtered = np.full(n_total, np.nan, dtype=np.float32)
                sigma_per_pure = np.full(n_total, np.nan, dtype=np.float32)

                for pure_idx in unique_neighbors:

                    scat_ch = ps_scat_chan[pure_idx]

                    # Load correct channel
                    if scat_ch == 0:
                        data = data_ch0[pure_idx, :].astype(float)
                    elif scat_ch == 4:
                        data = data_ch4[pure_idx, :].astype(float)
                    else:
                        continue

                    # Subtract offset
                    data = data - ps_offset[pure_idx]

                    # Raw split2center
                    raw = ps_pkpos[pure_idx] - ps_splitpos[pure_idx]
                    split2center_per_pure_raw[pure_idx] = raw

                    # Filtered (remove negative)
                    if raw < 0:
                        filtered = np.nan
                    else:
                        filtered = raw
                    split2center_per_pure_filtered[pure_idx] = filtered

                    # Normalize for sigma calculation
                    if ps_peakht[pure_idx] > 0:
                        norm_profile = data / ps_peakht[pure_idx]
                    else:
                        norm_profile = np.full_like(data, np.nan)

                    sigma_per_pure[pure_idx] = fit_gaussian_sigma(norm_profile)

                # ----------------------------------------------------------
                # 2. Aggregate medians per LEO particle
                # ----------------------------------------------------------
                leo_indices = np.flatnonzero(leo_is_valid)
                n_neighbors = 2 * int_extend

                split2center_raw_arr = np.full((n_total, n_neighbors), np.nan, dtype=np.float32)
                split2center_filtered_arr = np.full((n_total, n_neighbors), np.nan, dtype=np.float32)
                sigma_arr = np.full((n_total, n_neighbors), np.nan, dtype=np.float32)

                full_neighbor_flag = np.full(n_total, -1, dtype=np.int8)

                median_split2center = np.full(n_total, np.nan, dtype=np.float32)
                median_sigma = np.full(n_total, np.nan, dtype=np.float32)

                for leo_idx in leo_indices:

                    neighbor_idx = neighbors[leo_idx, :]
                    valid_neighbors = neighbor_idx[neighbor_idx != -1]

                    # Save raw neighbor results
                    for slot, n_idx in enumerate(neighbor_idx):
                        if n_idx != -1:
                            split2center_raw_arr[leo_idx, slot] = split2center_per_pure_raw[n_idx]
                            split2center_filtered_arr[leo_idx, slot] = split2center_per_pure_filtered[n_idx]
                            sigma_arr[leo_idx, slot] = sigma_per_pure[n_idx]

                    # Full neighbor flag
                    if valid_neighbors.size == n_neighbors:
                        full_neighbor_flag[leo_idx] = 1
                    else:
                        full_neighbor_flag[leo_idx] = 0

                    # Median values
                    if valid_neighbors.size > 0:
                        median_split2center[leo_idx] = np.nanmedian(
                            split2center_per_pure_filtered[valid_neighbors]
                        )
                        median_sigma[leo_idx] = np.nanmedian(
                            sigma_per_pure[valid_neighbors]
                        )

                # ----------------------------------------------------------
                # 3. Save back to HDF5
                # ----------------------------------------------------------
                g_workflow = hdf.require_group('LEO_Workflow')

                outputs = [
                    ('LEO_Split2Center_Per_Pure_Raw', split2center_per_pure_raw, 'float'),
                    ('LEO_Split2Center_Per_Pure_Filtered', split2center_per_pure_filtered, 'float'),
                    ('LEO_Sigma_Per_Pure', sigma_per_pure, 'float'),
                    ('LEO_Split2Center_Raw_Arr', split2center_raw_arr, 'float'),
                    ('LEO_Split2Center_Filtered_Arr', split2center_filtered_arr, 'float'),
                    ('LEO_Sigma_Raw_Arr', sigma_arr, 'float'),
                    ('LEO_Full_Neighbor_Flag', full_neighbor_flag, 'int'),
                    ('LEO_Median_Split2Center', median_split2center, 'float'),
                    ('LEO_Median_Sigma', median_sigma, 'float')
                ]

                for name, arr, kind in outputs:
                    if name in g_workflow:
                        del g_workflow[name]

                    if kind == 'float':
                        g_workflow.create_dataset(name, data=arr, dtype=np.float32)
                    else:
                        g_workflow.create_dataset(name, data=arr, dtype=np.int8)

                # Summary
                n_total_leo = len(leo_indices)
                n_incomplete = np.sum(full_neighbor_flag == 0)

                print(f"ℹ️ {n_incomplete}/{n_total_leo} LEO particles did not have the full {n_neighbors} neighbors")

                if verbose:
                    print(f"✅ Saved median split2center and sigma for {n_total_leo} LEO particles in {hdf_file}")

        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            summary[os.path.basename(hdf_file)] = {'error': str(e)}

    return summary

# Optional progress bar integration for joblib
@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback:
        def __init__(self, tqdm_object):
            self.tqdm = tqdm_object
        def __call__(self, *args, **kwargs):
            self.tqdm.update()

    old_batch_callback = Parallel._backend_callback
    Parallel._backend_callback = TqdmBatchCompletionCallback(tqdm_object)
    try:
        yield tqdm_object
    finally:
        Parallel._backend_callback = old_batch_callback
        tqdm_object.close()


# ----------------------------------------------------------------------
# Worker function for one LEO particle
# ----------------------------------------------------------------------
def leo_fit_single_particle(
    raw_data_ch3, raw_data_ch7,
    offset_ch3, offset_ch7,
    split_pos_ch3, split_pos_ch7,
    med_sigma, med_split2center, split_ch, 
    recon_frac, particle_index,
    fit_func, cal_coefs
):
    
    fail_flag = np.nan # Define early so it always exists.

    try:
        sigma_i = med_sigma[particle_index]
        split2center_i = med_split2center[particle_index]
        split_ch_i = split_ch[particle_index]

        # Pick correct channel
        if split_ch_i == 3:
            trace = raw_data_ch3[particle_index].astype(float)
            offset = offset_ch3[particle_index]
            split_pt = split_pos_ch3[particle_index]
            coefs = cal_coefs['ch3']
        elif split_ch_i == 7:
            trace = -raw_data_ch7[particle_index].astype(float) # Invert the ch7 data
            offset = offset_ch7[particle_index]
            split_pt = split_pos_ch7[particle_index]
            coefs = cal_coefs['ch7']
        else:
            fail_flag = 0
            return particle_index, np.nan, np.full(100, np.nan), np.nan, np.nan, fail_flag

        if not np.isfinite(split_pt) or split_pt < 0:
            fail_flag = 1
            return particle_index, np.nan, np.full(100, np.nan), np.nan, np.nan, fail_flag

        # Compute mu_i = split + median shift
        mu_i = split_pt + int(round(split2center_i))

        # Prepare trace for fitting
        trace_no_offset = trace - offset

        # Portion of leading edge to fit
        x_end = int(recon_frac * split_pt)
        if x_end < 4:
            fail_flag = 2
            return particle_index, mu_i, np.full(100, np.nan), np.nan, np.nan, fail_flag

        range_x = (0, x_end)

        # Call your fitting function
        A_fit, _, full_gauss = fit_func(trace_no_offset, sigma_i, mu_i, range_x)

        if full_gauss is None or not np.any(np.isfinite(full_gauss)):
            fail_flag = 3
            return particle_index, mu_i, np.full(100, np.nan), np.nan, np.nan, fail_flag

        # Enforce 100-point length
        full_gauss = np.asarray(full_gauss)
        if full_gauss.shape[0] != 100:
            resized = np.full(100, np.nan)
            resized[: full_gauss.shape[0]] = full_gauss
            full_gauss = resized

        peak_ht = np.nanmax(full_gauss)
        log10_peak_ht = np.log10(peak_ht)
        rec_diam = redo_cal.peak_height_to_diam(log10_peak_ht, coefs)
        return particle_index, mu_i, full_gauss, peak_ht, rec_diam, fail_flag

    except Exception as e:
        print(f"LEO particle {particle_index} failed: {e}")
        fail_flag = 99  # unexpected failure
        return particle_index, np.nan, np.full(100, np.nan), np.nan, np.nan, fail_flag

# ----------------------------------------------------------------------
# Main parallel function
# ----------------------------------------------------------------------
def leo_fit_size_from_split_traces_parallel(
    hdf_folder,
    exclude_files=None,
    target_file=None,
    verbose=True,
    recon_frac=0.65,
    fit_func=None,
    cal_coefs_all=None,
    cal_substance='AmmSO4'
    
):
    """
    Computes reconstructed trace information for leo particles.

    Parameters
    ----------
    hdf_file : str
        Path to HDF file with LEO_Flags, PS_Flags, LEO_Workflow, and Data_chX datasets.
    verbose : bool
        Print progress
    recon_frac: float
        Tells me how much of the split trace before the split point to use for reconstructing.
    """

    if fit_func is None:
        raise ValueError("You must pass fit_leading_edge_prioritize_trace_alignment as fit_func.")
    if cal_coefs_all is None:
        raise ValueError("You must pass something in for calibration coefficients.")

    hdf_files = sorted(f for f in os.listdir(hdf_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)

    print(f"\n🚀 Starting LEO reconstruction for {total_files} HDF files")
    print(f"Using up to {min(8, multiprocessing.cpu_count())} CPUs.\n")

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_file and (target_file not in filename):
            continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")

        with h5py.File(filepath, "r+") as hdf:

            # Required datasets
            leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)
            med_sigma = hdf["LEO_Workflow/LEO_Median_Sigma"][:]
            med_split2center = hdf["LEO_Workflow/LEO_Median_Split2Center"][:]
            split_ch = hdf["LEO_Flags/LEO_SplitChannelUsed"][:]

            raw_ch3 = hdf["Data_ch3"][:]
            raw_ch7 = hdf["Data_ch7"][:]
            offset_ch3 = hdf["Base_ch3"][:]
            offset_ch7 = hdf["Base_ch7"][:]

            split_pos_ch3 = hdf["PkSplitPos_ch3"][:]
            split_pos_ch7 = hdf["PkSplitPos_ch7"][:]

            n_particles = raw_ch3.shape[0]
            cal_coefs = cal_coefs_all[cal_substance]

            # Create destination datasets
            gp = hdf.require_group("LEO_Workflow")

            ds_mu = gp.require_dataset(
                "LEO_Mu", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
            )
            ds_rec_prof = gp.require_dataset(
                "LEO_Rec_Profile", shape=(n_particles, 100), dtype=np.float32, fillvalue=np.nan
            )

            ds_pkht = gp.require_dataset(
                "LEO_Rec_PeakHt", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
            )
            ds_diam = gp.require_dataset(
                "LEO_Rec_Diam_nm", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
            )
            ds_fail_flag = gp.require_dataset(
                "LEO_Fail_Flag", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
                )

            # Indices to process
            leo_indices = np.where(leo_is_valid)[0]
            n_to_fit = len(leo_indices)
            print(f"   ➤ {n_to_fit} LEO particles to fit")

            if n_to_fit == 0:
                continue

            # Parallel computation
            with tqdm_joblib(tqdm(total=n_to_fit, desc="   Fitting LEO particles")):
                results = Parallel(
                    n_jobs=min(8, multiprocessing.cpu_count()),
                    backend="loky"
                )(
                    delayed(leo_fit_single_particle)(
                        raw_ch3, raw_ch7,
                        offset_ch3, offset_ch7,
                        split_pos_ch3, split_pos_ch7,
                        med_sigma, med_split2center, split_ch,
                        recon_frac, particle_index,
                        fit_func, cal_coefs
                    )
                    for particle_index in leo_indices
                )

            # Write results
            for particle_index, mu, prof, pkht, diam, fail_flag in results:
                ds_mu[particle_index] = mu
                ds_rec_prof[particle_index] = prof                
                ds_pkht[particle_index] = pkht
                ds_diam[particle_index] = diam
                ds_fail_flag[particle_index] = fail_flag
            hdf.flush()
            print(f"   ✅ Finished writing results for {filename}")

    print("\n🎉 All LEO reconstructions complete!\n")
    
def add_split_chan_saturation_flag(hdf5_folder, 
                                   target_files=None, 
                                   exclude_files=None,
                                   verbose=True
                                   ):
    """
    Flags particles where the split-channel trace is flat (zero slope)
    for at least `zero_slope_run` points immediately upstream of the split point.
    This often indicates channel saturation.
    """
    
    zero_slope_run = 3
    leo_buffer = 15 # Look back 15 places from the split point to look for a zero slope
    slope_threshold = 1e-5    
    summary = {}
    
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        split_sat_count = 0     # ⭐ count overshoots for this file

        with h5py.File(filepath, "r+") as hdf:
            try:
                # Extract arrays
                raw_ch3 = hdf['Data_ch3'][:]
                raw_ch7 = hdf['Data_ch7'][:]
                splitpt_ch3 = hdf['PkSplitPos_ch3'][:]
                splitpt_ch7 = hdf['PkSplitPos_ch7'][:]
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)        # 1 = valid particle
                split_chan = hdf["LEO_Flags/LEO_SplitChannelUsed"][:]
            
            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            n_particles = raw_ch3.shape[0]
            gp = hdf.require_group("LEO_Workflow")
            
            if "LEO_SplitPt" in gp:
                del gp["LEO_SplitPt"]
            if "LEO_Split_Sat_Flag" in gp:
                del gp["LEO_Split_Sat_Flag"] 
            
            ds_splitpt = gp.require_dataset(
                "LEO_SplitPt", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
            )
            
            ds_split_sat = gp.require_dataset(
                "LEO_Split_Sat_Flag", shape=(n_particles,), dtype=np.float32, fillvalue=0
            )
           
            use_split7_mask = (split_chan == 7) & leo_is_valid # Must be a particle useful for laser profiling (purely scattering, at least one scat and split channel set) AND have ch7 set for split point.
            use_split3_mask = (split_chan == 3) & leo_is_valid
            
            ds_splitpt[use_split7_mask] = splitpt_ch7[use_split7_mask]
            ds_splitpt[use_split3_mask] = splitpt_ch3[use_split3_mask]

            leo_indices = np.where(leo_is_valid)[0]
            
            for ind in leo_indices:
                split_chan_ind = split_chan[ind]
                end = int(ds_splitpt[ind] )
                if not np.isfinite(end):
                    continue
                
                start = max(0, end - leo_buffer)           
                
                if split_chan_ind == 7:
                    raw_split_data = raw_ch7[ind, :] # since I'm taking slope, not important to invert this.
                elif split_chan_ind == 3:
                    raw_split_data = raw_ch3[ind, :]
                else:
                    print(f'Cannot determine split channel to use for {ind} in {filename}')
                    continue
                segment = raw_split_data[start:end]
                if len(segment) < (zero_slope_run + 1):
                    print(f'Not enough time stamps before split pt {end} for particle {ind} in {filename}')
                    continue
                
                slope = np.diff(segment)
                
                zero_mask = np.abs(slope) < slope_threshold
                
                # Look if zero_mask has >=5 consecutive true values.
                # Convert boolean to int runs
                if np.any(np.convolve(zero_mask.astype(int), np.ones(zero_slope_run, dtype=int), 'valid') == zero_slope_run): # valid is some kind of mode.
                    ds_split_sat[ind] = 1
                    split_sat_count += 1 # accumulate overshoot_count for this flight                
                
            # ⭐ Store summary result
            summary[filename] = split_sat_count
            print(f"✔ Splt sat flagged: {split_sat_count} particles for {filename}")

    print("\n🏁 Finished scanning all files.\n")
    return summary 
    
    
def flag_leo_with_overshoot(hdf5_folder,
                       recon_frac, 
                       target_files=None,
                       exclude_files=None,
                       verbose=True,
                       leo_buffer = 2,
                       min_os_run = 5,
                       overshoot_threshold_ef = 1.2
                       ):
    """
    

    Parameters
    ----------
    hdf5_folder : TYPE
        WHERE THE HDF5 FILES FOR EACH FLIGHT ARE STORED.
    recon_frac : 
        Fraction before split point to fit for reconstructed profile. Starting with 65%
    target_files : TYPE, optional
        IF I JUST WANT TO LOOK AT ONE FILE. The default is None.
    exclude_files : TYPE, optional
        IF I WANT TO EXCLUDE ANY FILES. The default is None.
    min_os_run = 5 # Time steps for which there must be consecutive overshoot
    overshoot_threshold_ef = 1.2 # If the split trace is larger than 1.2 times 
        the rec. tract, flag as overshoot. Particle will get flagged if there 
        are 5 instances of overshoot together.

    Returns
    -------
    None.
    
    This function goes and identifies particles where LEO fit is overshot by true split trace.
    This is not a good fit, because we would interpret that as an unphysical result 
    since it means the unperturbed particle is smaller than the particle as it 
    continues through the laser. In reality, this particle should be getting smaller
    than it was at the beginning due to coating evaporation and incandescence.
    
    Instead of making overshoot_threshold an actual value, it needs to be an
    enhancememnt over the magnitude of the reconstructed profile.

    """
    summary = {}
    
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                if verbose:
                    print(f"⏭️ Skipping {filename} (not in target_files)")
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        overshoot_count = 0     # ⭐ count overshoots for this file

        with h5py.File(filepath, "r+") as hdf:
            try:
                # Extract arrays
                rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:] 
                raw_ch3 = hdf['Data_ch3'][:]
                raw_ch7 = hdf['Data_ch7'][:]
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)        # 1 = valid particle
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]
                rec_prof = hdf['LEO_Workflow/LEO_Rec_Profile'][:]
                split_chan = hdf["LEO_Flags/LEO_SplitChannelUsed"][:]
                leo_mu = hdf['LEO_Workflow/LEO_Mu'][:].astype(int)
                leo_splitpt = hdf['LEO_Workflow/LEO_SplitPt'][:].astype(int)
            
            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            n_particles = raw_ch3.shape[0]
            trace_len = raw_ch3.shape[1]
            
            gp = hdf.require_group("LEO_Workflow")
            if "LEO_Fit_Until" in gp:
                del gp["LEO_Fit_Until"]
            if "LEO_Overshoot_Flag" in gp:
                del gp["LEO_Overshoot_Flag"]           
             
            ds_fit_to = gp.require_dataset(
                "LEO_Fit_Until", shape=(n_particles,), dtype=np.float32, fillvalue=np.nan
            )            
            ds_os_flag = gp.require_dataset(
                "LEO_Overshoot_Flag", shape=(n_particles,), dtype=np.float32, fillvalue=0
            ) 
            
            ds_fit_to[leo_is_valid] = (recon_frac * leo_splitpt[leo_is_valid]).astype(int) # x value after which I want to start paying attention to when seeing if split trace exceeds rec profile.
            
            leo_mask = (
                leo_is_valid &
                np.isnan(leo_fail_flag) &
                np.isfinite(rec_diam)
                )
            
            leo_indices = np.where(leo_mask)[0]
            tot_leo_particles = len(leo_indices)
            print(f'{tot_leo_particles} LEO particles fit for {filename}')
            
            for ind in leo_indices:
                start = int(ds_fit_to[ind] - leo_buffer) # Start searching at least two points before where the LEO fitting stops.
                start = max(0, start)
                end = int(leo_mu[ind])
                end = min(end, trace_len)
                
                if end < (start + min_os_run) or (end - start) < min_os_run:
                    print(f'Not enough time stamps between (end of LEO fit - {leo_buffer}) = {start} and mu for particle {ind} = {end} in {filename}')
                    continue
                
                split_chan_ind = split_chan[ind]
                rec_prof_ind = rec_prof[ind, :]
                
                if split_chan_ind == 7:
                    raw_split_data = -raw_ch7[ind, :] # very important to invert ch7 data!
                elif split_chan_ind == 3:
                    raw_split_data = raw_ch3[ind, :]
                else:
                    print(f'Cannot determine split channel to use for {ind} in {filename}')
                    continue
                
                min_split_overshoot = overshoot_threshold_ef * rec_prof_ind[start:end] 
                diff = raw_split_data[start:end] - min_split_overshoot
                
                above_mask = diff > 0
                
                # Look if above_mask has >=5 consecutive true values.
                # Convert boolean to int runs
                if np.any(np.convolve(above_mask.astype(int), np.ones(min_os_run, dtype=int), 'valid') == min_os_run): # valid is some kind of mode.
                    ds_os_flag[ind] = 1
                    overshoot_count += 1 # accumulate overshoot_count for this flight
            
        # ⭐ Store summary result
        summary[filename] = overshoot_count
        print(f"✔ Overshoot flagged: {overshoot_count} particles for {filename}")

    print("\n🏁 Finished scanning all files.\n")
    return summary   
            
def flag_leo_with_undershoot(hdf5_folder,
                       n_points_back, 
                       target_files=None,
                       exclude_files=None,
                       verbose=True,
                       undershoot_threshold_ef = 0.5
                       ):
    """
    

    Parameters
    ----------
    hdf5_folder : TYPE
        WHERE THE HDF5 FILES FOR EACH FLIGHT ARE STORED.
    n_points_back : 
        Number of points to look back from 'Fit Until'
    target_files : TYPE, optional
        IF I JUST WANT TO LOOK AT ONE FILE. The default is None.
    exclude_files : TYPE, optional
        IF I WANT TO EXCLUDE ANY FILES. The default is None.
    min_os_run = 5 # Time steps for which there must be consecutive overshoot
    undershoot_threshold_ef = 0.5 # If the split trace is 0.5 smaller than the 
        the rec. trace at the last n_points_back, flag as undershoot. 

    Returns
    -------
    None.
    
    This function goes and identifies particles where LEO fit is undershooting.

    """
    summary = {}
    
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                if verbose:
                    print(f"⏭️ Skipping {filename} (not in target_files)")
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        undershoot_count = 0     # ⭐ count overshoots for this file

        with h5py.File(filepath, "r+") as hdf:
            try:
                # Extract arrays                 
                raw_ch3 = hdf['Data_ch3'][:]
                raw_ch7 = hdf['Data_ch7'][:]
                split_chan = hdf["LEO_Flags/LEO_SplitChannelUsed"][:]
                
                fit_to_loc = hdf["LEO_Workflow/LEO_Fit_Until"][:]
                rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
                rec_prof = hdf['LEO_Workflow/LEO_Rec_Profile'][:]
                                
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)        # 1 = valid particle
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]

            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            n_particles = raw_ch3.shape[0]
            trace_len = raw_ch3.shape[1]
            
            gp = hdf.require_group("LEO_Workflow")
            if "LEO_Undershoot_Flag" in gp:
                del gp["LEO_Undershoot_Flag"]           
                        
            ds_us_flag = gp.require_dataset(
                "LEO_Undershoot_Flag", shape=(n_particles,), dtype=np.float32, fillvalue=0
            ) 
            
            leo_mask = (
                leo_is_valid &
                np.isnan(leo_fail_flag) &
                np.isfinite(rec_diam)
                )
            
            leo_indices = np.where(leo_mask)[0]
            tot_leo_particles = len(leo_indices)
            print(f'{tot_leo_particles} LEO particles fit for {filename}')
            
            for ind in leo_indices:
                fit_to = int(fit_to_loc[ind])
            
                # Need at least n_points_back points
                if fit_to < n_points_back:
                    continue
            
                # Determine correct raw split trace
                split_chan_ind = split_chan[ind]
                if split_chan_ind == 7:
                    raw_split = -raw_ch7[ind]
                elif split_chan_ind == 3:
                    raw_split = raw_ch3[ind]
                else:
                    print(f"Unknown split channel for {ind} in {filename}")
                    continue
            
                rec_trace = rec_prof[ind]
            
                # Slice last N points before fit_to
                raw_lastN = raw_split[fit_to - n_points_back : fit_to]
                rec_lastN = rec_trace[fit_to - n_points_back : fit_to]
            
                # Thresholded reconstructed values
                threshold_recN = undershoot_threshold_ef * rec_lastN
            
                # Flag undershoot if ALL N points fall below the threshold
                if np.all(raw_lastN <= threshold_recN):
                    ds_us_flag[ind] = 1
                    undershoot_count += 1 # accumulate undershoot_count for this flight
            
        # ⭐ Store summary result
        summary[filename] = undershoot_count
        print(f"✔ Undershoot flagged: {undershoot_count} particles for {filename}")

    print("\n🏁 Finished scanning all files.\n")
    return summary             
# %% Now for plots:
    
def plot_check_split_sat_flag(hdf5_folder, 
                              png_save_folder,
                              folder_str_unsat = 'Unsaturated Split Sat Flag 0', 
                              folder_str_sat='Saturated Split Sat Flag 1', 
                              n_particles=30,
                              target_files=None,
                              exclude_files=None,
                              verbose=True):
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)
    
    unsat_folder = os.path.join(png_save_folder, folder_str_unsat)
    os.makedirs(unsat_folder, exist_ok=True)
    
    sat_folder = os.path.join(png_save_folder, folder_str_sat)
    os.makedirs(sat_folder, exist_ok=True)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        filename_base = os.path.basename(filename)
        date_str = filename_base[-11:-3]
        with h5py.File(filepath, "r") as hdf:
            try:
                # Extract arrays
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool) # 1 = valid particle
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]
                leo_split_scat_flag = hdf["LEO_Workflow/LEO_Split_Sat_Flag"][:].astype(bool)
            
            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            leo_valid_mask = leo_is_valid & np.isnan(leo_fail_flag) 
            
            leo_unsat_ind = np.where(leo_valid_mask & (leo_split_scat_flag == False))[0]
            leo_sat_ind = np.where(leo_valid_mask & (leo_split_scat_flag == True))[0]
            
            groups = [
                (leo_unsat_ind, unsat_folder),
                (leo_sat_ind,   sat_folder),
            ]
            
            for indices, folder in groups:
                
                if len(indices) == 0:
                    if verbose:
                        print(f"⚠️ No particles found for folder {folder}")
                    continue
            
                # Determine rows for plotting.
                if len(indices) > n_particles:
                    chosen_rows = np.random.choice(indices, size=n_particles, replace=False)
                else:
                    chosen_rows = indices
                    
                for row in chosen_rows:
                    # Call your existing plotting function
                    fig = plot_any_row_all_8_ch_data(
                        hdf,
                        date_str,
                        row=row,                        
                        flight_file=True,
                        calibration_file=False,
                    )
    
                    # The above function SHOWS the plot; we need to grab it
                    # So instead, modify that function to RETURN fig (recommended)
                    # But if not, save the "current" figure:
                    outname = os.path.join(folder, f"{date_str}_row{row}.png")
                    fig.savefig(outname, dpi=300)
                    plt.close(fig)
                    
def plot_check_overshoot_flag(hdf5_folder, 
                              png_save_folder,
                              folder_str_no_os = 'No Split Overshoot 0', 
                              folder_str_os='Split Overshoot 1', 
                              n_particles=30,
                              target_files=None,
                              exclude_files=None,
                              verbose=True):
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)
    
    no_os_folder = os.path.join(png_save_folder, folder_str_no_os)
    os.makedirs(no_os_folder, exist_ok=True)
    
    os_folder = os.path.join(png_save_folder, folder_str_os)
    os.makedirs(os_folder, exist_ok=True)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        filename_base = os.path.basename(filename)
        date_str = filename_base[-11:-3]
        with h5py.File(filepath, "r") as hdf:
            try:
                # Extract arrays
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool) # 1 = valid particle
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]
                leo_os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)
            
            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            leo_valid_mask = leo_is_valid & np.isnan(leo_fail_flag) 
            
            leo_no_os_ind = np.where(leo_valid_mask & ~leo_os_flag)[0]
            leo_os_ind = np.where(leo_valid_mask & leo_os_flag)[0]
            
            groups = [
                (leo_no_os_ind, no_os_folder),
                (leo_os_ind,   os_folder),
            ]
            
            for indices, folder in groups:
                
                if len(indices) == 0:
                    if verbose:
                        print(f"⚠️ No particles found for folder {folder}")
                    continue
            
                # Determine rows for plotting.
                if len(indices) > n_particles:
                    chosen_rows = np.random.choice(indices, size=n_particles, replace=False)
                else:
                    chosen_rows = indices
                    
                for row in chosen_rows:
                    # Call your existing plotting function
                    fig = plot_any_row_all_8_ch_data(
                        hdf,
                        date_str,
                        row=row,                        
                        flight_file=True,
                        calibration_file=False,
                    )
    
                    # The above function SHOWS the plot; we need to grab it
                    # So instead, modify that function to RETURN fig (recommended)
                    # But if not, save the "current" figure:
                    outname = os.path.join(folder, f"{date_str}_row{row}.png")
                    fig.savefig(outname, dpi=300)
                    plt.close(fig)
                    
def plot_check_undershoot_flag(hdf5_folder, 
                              png_save_folder,
                              folder_str_not_flagged = 'No Split Undershoot 0', 
                              folder_str_flagged='Split Undershoot 1', 
                              n_particles=30,
                              target_files=None,
                              exclude_files=None,
                              verbose=True):
    hdf_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    total_files = len(hdf_files)
    
    not_flagged_folder = os.path.join(png_save_folder, folder_str_not_flagged)
    os.makedirs(not_flagged_folder, exist_ok=True)
    
    flagged_folder = os.path.join(png_save_folder, folder_str_flagged)
    os.makedirs(flagged_folder, exist_ok=True)

    for idx, filename in enumerate(hdf_files, start=1):
        filepath = os.path.join(hdf5_folder, filename)

        # Skip logic
        if exclude_files and any(tag in filename for tag in exclude_files):
            if verbose:
                print(f"⏭️ Skipping {filename} (excluded)")
            continue

        if target_files:
            if not any(tag in filename for tag in target_files):
                continue

        print(f"\n📄 Processing {idx}/{total_files}: {filename}")
        filename_base = os.path.basename(filename)
        date_str = filename_base[-11:-3]
        with h5py.File(filepath, "r") as hdf:
            try:
                # Extract arrays
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool) # 1 = valid particle
                leo_fail_flag = hdf["LEO_Workflow/LEO_Fail_Flag"][:]
                leo_os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)
                leo_us_flag = hdf["LEO_Workflow/LEO_Undershoot_Flag"][:].astype(bool)
            
            except Exception as e:
                print(f"❌ Error reading datasets from {filepath}: {e}")
                continue
            
            leo_valid_mask = leo_is_valid & np.isnan(leo_fail_flag) & ~leo_os_flag 
            
            leo_no_us_ind = np.where(leo_valid_mask & ~leo_us_flag)[0]
            leo_us_ind = np.where(leo_valid_mask & leo_us_flag)[0]
            
            groups = [
                (leo_no_us_ind, not_flagged_folder),
                (leo_us_ind,   flagged_folder),
            ]
            
            for indices, folder in groups:
                
                if len(indices) == 0:
                    if verbose:
                        print(f"⚠️ No particles found for folder {folder}")
                    continue
            
                # Determine rows for plotting.
                if len(indices) > n_particles:
                    chosen_rows = np.random.choice(indices, size=n_particles, replace=False)
                else:
                    chosen_rows = indices
                    
                for row in chosen_rows:
                    # Call your existing plotting function
                    fig = plot_any_row_all_8_ch_data(
                        hdf,
                        date_str,
                        row=row,                        
                        flight_file=True,
                        calibration_file=False,
                    )
    
                    # The above function SHOWS the plot; we need to grab it
                    # So instead, modify that function to RETURN fig (recommended)
                    # But if not, save the "current" figure:
                    outname = os.path.join(folder, f"{date_str}_row{row}.png")
                    fig.savefig(outname, dpi=300)
                    plt.close(fig)

def plot_leo_recd_diam_hist(hdf5_folder, 
                            png_folder, 
                            target_files=None,
                            exclude_files = None,
                            bins=60, range_nm=(0, 600)):
    """
    For each HDF file: load LEO reconstructed diameters and plot a histogram.
    """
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
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        png_filename = f'rec_diam_hist_{date_str}.png'
        png_outpath = os.path.join(png_folder, png_filename)

        with h5py.File(hdf_file, "r") as hdf:
            diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
            leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)

        good = leo_is_valid & np.isfinite(diam)
        good_diam = diam[good]

        fig = plt.figure(figsize=(7, 5))
        plt.hist(good_diam, bins=bins, range=range_nm)
        plt.xlabel("Reconstructed Diameter (nm)")
        plt.ylabel("Counts")
        plt.title(f"LEO Reconstructed Diameters\n{date_str}")
        plt.grid(True, alpha=0.3)
        fig.savefig(png_outpath, dpi=300)
        plt.close(fig)

def plot_bcdiam_vs_recpeakht(hdf5_folder, 
                             png_folder, 
                             target_files=None,
                             exclude_files=None,
                             x_lim=None,
                             y_lim=None):
    """
    Make a 3-panel 2D histogram of BHBL_BCdiam_nm vs Rec_Diam:
        Left:   all valid
        Middle: exclude overshoot (OS flag = 0)
        Right:  only overshoot (OS flag = 1)
    """
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )

    for i, hdf_file in enumerate(hdf5_files):

        # filtering by filename
        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        print(f"Processing {i+1}/{len(hdf5_files)} : {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        png_outpath = os.path.join(png_folder,
                                   f"rec_diam_bc_diam_3panel_{date_str}.png")

        with h5py.File(hdf_file, "r") as hdf:

            # Load datasets
            bc_diam = hdf['BHBL_BCdiam_nm'][:]
            rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
            leo_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)
            os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)

            # Base validity for all panels
            base_mask = (
                leo_valid &
                np.isfinite(bc_diam) &
                np.isfinite(rec_diam)
            )

            masks = {
                "All valid": base_mask,
                "Exclude OS": base_mask & (~os_flag),
                "Only OS": base_mask & os_flag,
            }

            # ---- FIGURE ----
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)

            for ax, (title, mask) in zip(axes, masks.items()):

                bc = bc_diam[mask]
                rc = rec_diam[mask]

                # 2D histogram
                h = ax.hist2d(
                    bc, rc,
                    bins=200,
                    norm=LogNorm(vmin=1, vmax=80),
                    cmap='rainbow'
                )

                # Add 1:1 line
                ax.set_title(f"{title}\nN = {len(bc):,}")
                xmin, xmax = ax.get_xlim()
                ymin, ymax = ax.get_ylim()
                lo, hi = max(xmin, ymin), min(xmax, ymax)
                ax.plot([lo, hi], [lo, hi], "k--", linewidth=2)

                if x_lim is not None:
                    ax.set_xlim(x_lim)
                if y_lim is not None:
                    ax.set_ylim(y_lim)

            # Global axis labels
            fig.text(0.5, 0.04, "BHBL_BCdiam_nm (nm)", ha='center', fontsize=14)
            fig.text(0.04, 0.5, "Rec_Diam_nm", va='center', rotation='vertical', fontsize=14)

            # Colorbar
            # cb = fig.colorbar(h[3], ax=axes.ravel().tolist(), shrink=0.8)
            # cb.set_label("Counts")

            fig.suptitle(f"BCdiam vs RecDiam (3-panel) — {date_str}", fontsize=16)
            fig.tight_layout(rect=[0.05, 0.05, 1, 0.95])

            fig.savefig(png_outpath, dpi=300)
            plt.close(fig)
            
def plot_bcdiam_vs_recpeakht_binned(
        hdf5_folder,
        png_folder,
        varname_info,
        target_files=None,
        exclude_files=None,
        x_lim=None,
        y_lim=None
    ):
    
    """
    Make a multi-panel 2D histogram of BHBL_BCdiam_nm vs Rec_Diam,
    binned by a chosen flight variable (altitude, CO, RH, AMS, etc.).

    Layout:
        top row    = non-overshoot (OS=0)
        bottom row = overshoot (OS=1)
        columns    = bins of the chosen flight variable
    """

    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )

    for i, hdf_file in enumerate(hdf5_files):
        # Filename include/exclude filtering
        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]

        # -------------------------
        # Load HDF5 datasets
        # -------------------------
        with h5py.File(hdf_file, "r") as hdf:

            bc_diam = hdf["BHBL_BCdiam_nm"][:]
            rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
            valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)
            os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)
            us_flag = hdf["LEO_Workflow/LEO_Undershoot_Flag"][:].astype(bool)
            
            for varname, info in varname_info.items():
                folder_name = info['folder_name']
                bin_mode = info['bin_mode']
                bin_edges = info['bin_edges']
                
                # flight variable added earlier with add_flight_variables_ea_particle()
                if f"Flight_Variables/{varname}" not in hdf:
                    print(f"Missing flight variable {varname} in {filename}, skipping.")
                    continue
                
                var_data = hdf[f"Flight_Variables/{varname}"][:]
                
                valid_var = var_data[~np.isnan(var_data)]
                if valid_var.size < 5:
                    print(f"⚠️ Not enough data to compute percentiles for {varname} (n={valid_var.size})")
                    continue
                
                var_png_folder = os.path.join(png_folder, folder_name)
                os.makedirs(var_png_folder, exist_ok=True)

                # Base validity mask
                base_mask = (
                    valid &
                    np.isfinite(bc_diam) &
                    np.isfinite(rec_diam) &
                    np.isfinite(var_data)
                )
        
                bc = bc_diam[base_mask]
                rc = rec_diam[base_mask]
                v  = var_data[base_mask]
                osf = os_flag[base_mask]
                usf = us_flag[base_mask]
                
                if np.sum(np.isfinite(v)) < 5:
                    print(f"⚠️ Not enough usable data in {varname} after masking. Skipping.")
                    continue
        
                # -------------------------
                # Determine bins
                # -------------------------
                if bin_mode == "percentile":
                    edges = np.nanpercentile(v, [0, 25, 50, 75, 100])
                else:
                    edges = np.array(bin_edges)
        
                edges = np.asarray(edges)
                
                if edges.ndim != 1 or edges.size < 2:
                    print(
                        f"Invalid bin edges for {varname}: edges={edges}"
                    )
                    continue
                
                if np.unique(edges).size < 2:
                    print(f"⚠️ Percentile edges for {varname} are degenerate: {edges}. Skipping.")
                    continue
        
                n_bins = len(edges) - 1
        
                # -------------------------
                # Create figure
                # -------------------------
                fig, axes = plt.subplots(
                    2, n_bins, figsize=(5*n_bins, 10),
                    sharex=True, sharey=True
                )
        
                for b in range(n_bins):
                    lo, hi = edges[b], edges[b+1]
        
                    bin_mask = (v >= lo) & (v < hi)
        
                    # Top row = OS=0
                    for row, os_val in enumerate([0, 1]):
                        if os_val == 0:
                            mask = bin_mask & (osf == os_val) & (usf == os_val)
                        elif os_val == 1:
                            mask = bin_mask & ((osf == os_val) | (usf == os_val))
        
                        ax = axes[row, b]
                        ax.hist2d(
                            bc[mask],
                            rc[mask],
                            bins=150,
                            norm=LogNorm(vmin=1, vmax=100),
                            cmap="rainbow"
                        )
        
                        ax.plot([0, 800], [0, 800], "k--", lw=1.5)
                        ax.set_title(
                            f"{lo:.2f} ≤ {varname} < {hi:.2f}\n"
                            f"OS={os_val}, N={mask.sum():,}"
                        )
        
                        if x_lim: ax.set_xlim(x_lim)
                        if y_lim: ax.set_ylim(y_lim)
        
                fig.text(0.5, 0.03, "BHBL_BCdiam_nm (nm)", ha='center', fontsize=14)
                fig.text(0.03, 0.5, "Rec_Diam_nm (nm)", rotation='vertical', va='center', fontsize=14)
        
                fig.suptitle(f"{varname}: BCdiam vs RecDiam — {date_str}", fontsize=18)
                fig.tight_layout(rect=[0.05, 0.05, 1, 0.95])
        
                outfile = os.path.join(
                    png_folder,
                    folder_name, 
                    f"BCRec_vs_{varname.replace('/','_')}_binned_{date_str}.png"
                )
        
                fig.savefig(outfile, dpi=300)
                plt.close(fig)
        
                print(f"Saved: {outfile}")  
                
            print(f'Finished {hdf_file}')
            
import seaborn as sns
from scipy.stats import spearmanr

def plot_bcdiam_correlation_matrices(
        hdf5_folder,
        png_folder,
        flight_vars,  # dict: {'varname': 'display_name', ...}
        target_files=None,
        exclude_files=None,
        max_flights=20
    ):
    """
    Plot per-flight Spearman correlation matrices for BCdiam/RecDiam ratio and other variables.
    
    Parameters
    ----------
    hdf5_folder : str
        Path to HDF5 flight files.
    png_folder : str
        Where to save the figure.
    flight_vars : dict
        Dict of flight variable names in HDF5: {'HDF_varname': 'Display Name'}
    target_files : list, optional
        Subset of files to include.
    exclude_files : list, optional
        Files to skip.
    max_flights : int
        Maximum number of flights to include in figure (for layout).
    """
    fs = 16        # fontsize for ticks, labels
    annot_fs = 9   # fontsize for cell annotation values
    fig_w, fig_h = 12, 10   # width, height 
    os.makedirs(png_folder, exist_ok=True)
    hdf5_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))
    
    # Apply include/exclude filters
    filtered_files = []
    for f in hdf5_files:
        if target_files and not any(tag in f for tag in target_files):
            continue
        if exclude_files and any(tag in f for tag in exclude_files):
            continue
        filtered_files.append(f)
    
    for idx, filename in enumerate(filtered_files[:max_flights]):
        filepath = os.path.join(hdf5_folder, filename)
        date_str = filename[-11:-3]
        
        with h5py.File(filepath, 'r+') as hdf:
            try:
                bc_diam = hdf['BHBL_BCdiam_nm'][:]
                rec_diam = hdf['LEO_Workflow/LEO_Rec_Diam_nm'][:]
                valid = hdf['LEO_Flags/LEO_IsValid'][:].astype(bool)
                os_flag = hdf['LEO_Workflow/LEO_Overshoot_Flag'][:].astype(bool)
                us_flag = hdf['LEO_Workflow/LEO_Undershoot_Flag'][:].astype(bool)
                inlet_flag = hdf['5000_distr_inlet_type_per_particle'][:]
            except KeyError as e:
                print(f"❌ Missing main dataset {e} in {filename}, skipping")
                continue
            
            # Base mask: only particles with OS=0 and US=0
            mask = valid & (os_flag==0) & (us_flag==0) & (inlet_flag == 0)
            if np.sum(mask) < 5:
                print(f"⚠️ Not enough valid particles in {filename}")
                continue
            
            # Start building DataFrame
            data_dict = {}
            bc = bc_diam[mask]
            rc = rec_diam[mask]
            
            # protect division
            ratio = np.where(bc > 0, rc / bc, np.nan)
            
            # drop insane ratios (optional)
            ratio[(ratio < 0) | (ratio > 10)] = np.nan

            data_dict['Coated:core\ndiam ratio'] = ratio
            
            # Load additional flight variables, with protections
            for hdf_var, display_name in flight_vars.items():
                if f'Flight_Variables/{hdf_var}' in hdf:
                    var_data = hdf[f'Flight_Variables/{hdf_var}'][:]
                    var_masked = var_data[mask]
                    if np.any(np.isfinite(var_masked)):
                        data_dict[display_name] = var_masked
                    else:
                        print(f"⚠️ Variable {hdf_var} all NaN for {filename}")
                else:
                    print(f"⚠️ Variable {hdf_var} missing in {filename}")
            
            df = pd.DataFrame(data_dict)
            if df.shape[1] < 2:
                print(f"⚠️ Not enough variables for correlation in {filename}")
                continue
            print("Column lengths:")
            
            for k,v in data_dict.items():
                print(k, len(v))
            print(df.shape)
            print(df.isna().mean())
            
            # ---------------------------------------
            # Compute Spearman r and p-value matrices
            # ---------------------------------------
            cols = df.columns
            n = len(cols)
            R = np.zeros((n, n))
            P = np.zeros((n, n))

            for i in range(n):
                for j in range(n):
                    r, p = spearmanr(df.iloc[:, i], df.iloc[:, j], nan_policy='omit')
                    R[i, j] = r
                    P[i, j] = p

            R_df = pd.DataFrame(R, index=cols, columns=cols)
            P_df = pd.DataFrame(P, index=cols, columns=cols)

            # ---------------------------------------
            # Build annotation matrix (r + stars)
            # ---------------------------------------
            annot = R_df.copy().astype(str)

            for i in range(n):
                for j in range(n):
                    r_val = R_df.iloc[i, j]
                    p_val = P_df.iloc[i, j]
                    
                    stars = ""
                    if p_val < 0.001:
                        stars = "***"
                    elif p_val < 0.01:
                        stars = "**"
                    elif p_val < 0.05:
                        stars = "*"
                    
                    annot.iloc[i, j] = f"{r_val:.2f}{stars}"

            # ------------------------
            # Plot heatmap
            # ------------------------
            plt.figure(figsize=(fig_w, fig_h))
            ax = plt.gca()
            
            # draw heatmap without annotation
            sns.heatmap(
                R_df.astype(float),
                annot=False,
                cmap="coolwarm",
                vmin=-1, vmax=1,
                square=True,
                linewidths=0.5,
                cbar_kws={"label": "Spearman r"},
                ax=ax
            )
            
            # manual annotation (lower triangle or full matrix as you prefer)
            for i in range(n):
                for j in range(n):
                    r_val = R_df.iloc[i, j]
                    p_val = P_df.iloc[i, j]
                    if np.isnan(r_val):
                        text = ""
                    else:
                        # build stars
                        stars = ""
                        if p_val < 0.001:
                            stars = "***"
                        elif p_val < 0.01:
                            stars = "**"
                        elif p_val < 0.05:
                            stars = "*"
                        text = f"{r_val:.2f}{stars}"
            
                    ax.text(j + 0.5, i + 0.5, text,
                            ha="center", va="center", color="black", fontsize=annot_fs)
            
            # make ticks consistent
            ax.set_xticks(np.arange(len(R_df.columns)) + 0.5)
            ax.set_xticklabels(R_df.columns, rotation=45, ha='right', fontsize=fs)
            
            ax.set_yticks(np.arange(len(R_df.index)) + 0.5)
            ax.set_yticklabels(R_df.index, rotation=0, fontsize=fs)
            
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=16)
            cbar.set_label("Spearman r", fontsize=16)
            
            plt.title(f"RF{idx+1:02d} — {date_str}", fontsize=16)
            plt.tight_layout()
            outname = os.path.join(png_folder, f"CorrelationMatrix_{date_str}.png")
            plt.savefig(outname, dpi=350, bbox_inches='tight')
            plt.close()
            
# %% Investigating anomalies such as...
# 1. Negative reconstructed peak heights
# 2. Rec diams less than BC peak height
# 3. Rec diams equal to BC peak heights (just to check, I can plot these to make sure it all looks normal.)
# 4. Why is there sort of a cap in the data where rec diam isn't going above 400 nm?

def explore_recpkht_anomalies(hdf5_folder,  
                             target_files=None,
                             exclude_files=None):
    """
    Make a 2D histogram (pcolormesh-style) of BHBL_BCdiam_nm vs Rec_Peak_Ht
    for particles where leo_is_valid == 1.
    """
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    anomaly_summary = {}
    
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
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        anomaly_summary[date_str] = {
            'Ind_Neg_Rec_Diams': [],
            'Ind_Rec_Diams_<_BC_Diams': [],
            'RecBC_Diam_Diffs': [], 
            'Ind_Rec_Diams_Eq_BC_Diams': []
            }

        with h5py.File(hdf_file, "r") as hdf:

            # Extract arrays
            bc_diam = hdf['BHBL_BCdiam_nm'][:]         # in nm
            rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]           # newly calculated
            leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)        # 1 = valid particle

            # Apply mask
            mask = (leo_is_valid) & np.isfinite(bc_diam) & np.isfinite(rec_diam)
            indices_valid = np.where(mask)[0]
            bc_diam_valid = bc_diam[mask]
            rec_diam_valid = rec_diam[mask]
            
            # 1. Get indices where rec diam is < 0
            neg_rec_ind = np.where(rec_diam_valid < 0)[0]
            anomaly_summary[date_str]['Ind_Neg_Rec_Diams'] = indices_valid[neg_rec_ind].tolist()
            
            # 2. Get indices where rec diam is < bc_diam
            lower_rec_ind = np.where(rec_diam_valid < bc_diam_valid)[0]
            anomaly_summary[date_str]['Ind_Rec_Diams_<_BC_Diams'] = indices_valid[lower_rec_ind].tolist()
            
            # 3. Get indices where rec diam is == bc_diam
            diam_diffs = np.abs(rec_diam_valid - bc_diam_valid)
            rec_eq_bc_ind = np.where(diam_diffs < 1)[0]
            anomaly_summary[date_str]["RecBC_Diam_Diffs"] = diam_diffs[rec_eq_bc_ind].tolist()
            anomaly_summary[date_str]['Ind_Rec_Diams_Eq_BC_Diams'] = indices_valid[rec_eq_bc_ind].tolist()
            
    return anomaly_summary
            
def plot_leo_fit_per_BC_size(hdf5_folder, 
                             png_save_folder, 
                             target_files=None, 
                             exclude_files=None,
                             bc_diam_bin_edges = [60, 110, 140, 200, 525],
                             n_per_bin=5):
    
    os.makedirs(png_save_folder, exist_ok=True)
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    anomaly_summary = {}
    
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
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        with h5py.File(hdf_file, "r") as hdf:
            try:
                # Extract arrays
                bc_diam = hdf['BHBL_BCdiam_nm'][:]         # in nm
                rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]           # newly calculated
                leo_is_valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)        # 1 = valid particle
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            # Apply mask
            mask = (leo_is_valid) & np.isfinite(bc_diam) & np.isfinite(rec_diam)
            indices_valid = np.where(mask)[0]
            bc_diam_valid = bc_diam[mask]
            rec_diam_valid = rec_diam[mask]
        
            if len(indices_valid) == 0:
                    print("⚠️ No valid LEO particles found in this file.")
                    continue
    
            # ---- Loop over BC diameter bins ----
            for j in range(len(bc_diam_bin_edges) - 1):
                low = bc_diam_bin_edges[j]
                high = bc_diam_bin_edges[j+1]

                # New output folder for this bin
                bin_folder = os.path.join(
                    png_save_folder, 
                    f"BCdiam_{low:.0f}_{high:.0f}nm"
                )
                os.makedirs(bin_folder, exist_ok=True)

                print(f"   ➤ Bin {low}-{high} nm → saving to {bin_folder}")

                # Find rows in this BC-diameter bin
                in_bin = np.where((bc_diam_valid >= low) & (bc_diam_valid < high))[0]

                if len(in_bin) == 0:
                    print(f"      ⚠️ No particles in this BC diameter bin.")
                    continue

                # Select n_per_bin rows
                if len(in_bin) > n_per_bin:
                    chosen = np.random.choice(in_bin, size=n_per_bin, replace=False)
                else:
                    chosen = in_bin   # take them all

                # Convert local index → global row index
                chosen_rows = indices_valid[chosen]

                # ---- Call plotting function for each selected particle ----
                for row in chosen_rows:
                    print(f"      🔹 Plotting row {row}")

                    # Call your existing plotting function
                    fig = plot_any_row_all_8_ch_data(
                        hdf,
                        date_str,
                        row=row,                        
                        flight_file=True,
                        calibration_file=False,
                    )

                    # The above function SHOWS the plot; we need to grab it
                    # So instead, modify that function to RETURN fig (recommended)
                    # But if not, save the "current" figure:
                    outname = os.path.join(bin_folder, f"{date_str}_row{row}.png")
                    fig.savefig(outname, dpi=200)
                    plt.close(fig)
        
def plot_leo_fit_per_AmmSO4_size(hdf5_folder, 
                             png_save_folder, 
                             target_files=None, 
                             exclude_files=None,
                             diam_bin_edges = [190, 250, 300, 360],
                             n_per_bin=5):
    
    os.makedirs(png_save_folder, exist_ok=True)
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    anomaly_summary = {}
    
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
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        with h5py.File(hdf_file, "r") as hdf:
            try:
                # Extract arrays
                dma_diam = hdf['DMA diameter nm'][:]         # in nm
                rec_diam = hdf["Laser_Profile/SHSL_OptDiam_reconstructed_nm"][:]           # newly calculated
            except Exception as e:
                print(f"❌ Error reading datasets from {hdf_file}: {e}")
                continue
            
            # Apply mask
            mask = np.isfinite(dma_diam) & np.isfinite(rec_diam)
            indices_valid = np.where(mask)[0]
            dma_diam_valid = dma_diam[mask]
            rec_diam_valid = rec_diam[mask]
        
            if len(indices_valid) == 0:
                    print("⚠️ No valid LEO particles found in this file.")
                    continue
    
            # ---- Loop over BC diameter bins ----
            for j in range(len(diam_bin_edges) - 1):
                low = diam_bin_edges[j]
                high = diam_bin_edges[j+1]

                # New output folder for this bin
                bin_folder = os.path.join(
                    png_save_folder, 
                    f"DMAdiam_{low:.0f}_{high:.0f}nm"
                )
                os.makedirs(bin_folder, exist_ok=True)

                print(f"   ➤ Bin {low}-{high} nm → saving to {bin_folder}")

                # Find rows in this BC-diameter bin
                in_bin = np.where((dma_diam_valid >= low) & (dma_diam_valid < high))[0]

                if len(in_bin) == 0:
                    print(f"      ⚠️ No particles in this BC diameter bin.")
                    continue

                # Select n_per_bin rows
                if len(in_bin) > n_per_bin:
                    chosen = np.random.choice(in_bin, size=n_per_bin, replace=False)
                else:
                    chosen = in_bin   # take them all

                # Convert local index → global row index
                chosen_rows = indices_valid[chosen]

                # ---- Call plotting function for each selected particle ----
                for row in chosen_rows:
                    print(f"      🔹 Plotting row {row}")

                    # Call your existing plotting function
                    fig = plot_any_row_all_8_ch_data(
                        hdf,
                        date_str,
                        row=row,
                        flight_file=False,
                        calibration_file=True
                    )

                    # The above function SHOWS the plot; we need to grab it
                    # So instead, modify that function to RETURN fig (recommended)
                    # But if not, save the "current" figure:
                    outname = os.path.join(bin_folder, f"{date_str}_row{row}.png")
                    fig.savefig(outname, dpi=200)
                    plt.close(fig)    
    
# %% Work on calculating coating thickness for each LEO fit particle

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
                
                distr_ids = hdf['5000_distr_id'][:]
                distr_id_per_part = hdf['5000_distr_id_per_particle'][:]
                size_bin_per_part = hdf['5000_incand_size_bin'][:]
                
                incand_per_bin = hdf['BHBL_20bin_distributions/incand_N_per_bin'][:]
                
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
            out_group = 'LEO_BHBL_20bin_stats'
            if out_group in hdf:
                del hdf[out_group]
            g = hdf.create_group(out_group)

            g.create_dataset('leo_N_per_bin', data=leo_N_per_bin)
            g.create_dataset('leo_frac_per_bin', data=leo_frac_per_bin)

            g.create_dataset('coat_thick_median_nm', data=leo_ct_median)
            g.create_dataset('coat_thick_mean_nm', data=leo_ct_mean)
            g.create_dataset('coat_thick_std_nm', data=leo_ct_std)

            print(f"✅ Finished LEO bin stats for {os.path.basename(hdf_file)}")
                

# %% Here are functions I wrote BEFORE dividing the SP2 particle-by-particle data by inlet information:
# This is great to use for calibration data, for example.

@contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar."""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()
        
def build_and_save_laser_profile_to_hdf_parallel(hdf_folder: str,
                                        int_extend: int = 10,
                                        neighbor_window: int = 10,
                                        channels = [('ch0','ch3'), ('ch4','ch7')],
                                        start_idx: int = 0,
                                        del_laser_gp = False,
                                        exclude_files = None,
                                        target_file = None,
                                        verbose: bool = True) -> Dict[str, Any]:
    """
    For every particle of `particle_type` in the HDF file, compute the median sigma and median
    split2center (s2c) from up to `neighbor_window` particles before and after (purely-scatter),
    then compute mu = split_pt_particle + median_s2c. Save results to HDF under /Laser_Profile/.

    Parameters
    ----------
    hdf_file_path : str
        Path to the HDF5 calibration file (will be opened 'r+').
    cal_type : str
        'PSL' or 'AmmSO4' etc. Matches entries in 'Particle type' dataset.
    int_extend : int
        Number of neighbors to take on each side when building the candidate neighbor list (like your earlier int_extend).
    neighbor_window : int
        How many before/after to actually use when computing medians (default 10).
    channels : list of tuples
        Pairs of (scat_ch, split_ch) to process; default matches your mapping.
    verbose : bool
        Print progress.

    Returns
    -------
    summary : dict
        summary['num_particles'], summary['written_paths'], etc.
    """
    n_cores = min(multiprocessing.cpu_count(), 8)  # don’t overload your machine
    print(f"Using {n_cores} parallel workers")    
    scat_bits = [1, 4]   # bits used for saturation and peak height threshold
    split_bits = [16, 32]
    incand_threshold_sum = [2, 8]
    
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file_path in enumerate(hdf_files):
        # ✅ Skip files that contain any of the exclude file substrings
        if exclude_files and any(tag in hdf_file_path for tag in exclude_files):
            print(f"⏭️ Skipping {hdf_file_path} — in the 'exclude' list.")
            continue
        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
        
        with h5py.File(hdf_file_path, 'r+') as hdf:       
            # Prepare the Laser_Profile group and datasets
            gp_name = 'Laser_Profile'
            if gp_name not in hdf:
                print(f'Creating group {gp_name}')
                gp = hdf.create_group(gp_name)
            else:
                print(f'{gp_name} already exists')
                if del_laser_gp:
                    print(f"Deleting existing group {gp_name} to rebuild cleanly.")
                    del hdf[gp_name]  # this fully removes the old group and its datasets
                    gp = hdf.create_group(gp_name)
                else:
                    gp = hdf[gp_name]
            
            # Helper to create or get dataset
            def _create_or_get_ds(name, shape, dtype='f8', fillvalue=np.nan):
                if name in gp:
                    ds = gp[name]
                    # ensure shape match
                    if ds.shape != shape:
                        raise RuntimeError(f"Existing dataset {gp.name}/{name} shape {ds.shape} != expected {shape}")
                    return ds
                else:
                    return gp.create_dataset(name, shape=shape, dtype=dtype, fillvalue=fillvalue)        
                
            # We'll create per-channel datasets of shape equal to number of particles in file (so indexable by particle index)
            n_particles_total = hdf['BHBL_BCdiam_nm'].shape[0]

            # add a mask for purely scattering:
            if 'Purely_Scat_Mask_1True' in hdf:
                purely_scat_mask = np.asarray(hdf['Purely_Scat_Mask_1True'][:]).astype(bool)
    
            ds_map = {}
            
            for (scat_ch, split_ch), scat_bit, split_bit in zip(channels, scat_bits, split_bits):
                print(f'Running {scat_ch} and {split_ch}')
                
                created_paths = []
                ds_sigma_name = f'median_sigma_{scat_ch}'
                ds_s2c_name = f'median_s2c_{scat_ch}'
                ds_mu_name = f'mu_{scat_ch}'
    
                ds_sigma = _create_or_get_ds(ds_sigma_name, (n_particles_total,), dtype='f8', fillvalue=np.nan)
                ds_s2c = _create_or_get_ds(ds_s2c_name, (n_particles_total,), dtype='f8', fillvalue=np.nan)
                ds_mu = _create_or_get_ds(ds_mu_name, (n_particles_total,), dtype='f8', fillvalue=np.nan)
    
                ds_map[scat_ch] = {
                    'sigma_ds': ds_sigma,
                    's2c_ds': ds_s2c,
                    'mu_ds': ds_mu,
                    'split_ch': split_ch
                }
                created_paths.extend([ds_sigma.name, ds_s2c.name, ds_mu.name])             
                
                info = ds_map[scat_ch]
                # Check datasets exist
                d_scat_key = f'Data_{scat_ch}'
                d_base_key = f'Base_{scat_ch}'
                d_pkht_key = f'PkHt_{scat_ch}'
                d_pkpos_key = f'PkPos_{scat_ch}'
                d_splitpos_key = f'PkSplitPos_{split_ch}'
    
                for key in [d_scat_key, d_base_key, d_pkht_key, d_pkpos_key, d_splitpos_key]:
                    if key not in hdf:
                        raise KeyError(f"Required dataset {key} missing from HDF file.")
                
                # Preload datasets into memory
                raw_scat_data_all = hdf[d_scat_key][:]        # (n_particles, n_points)
                scat_offsets_all = hdf[d_base_key][:]          # (n_particles,)
                scat_pkhts_all = hdf[d_pkht_key][:]
                scat_pk_pos_all = hdf[d_pkpos_key][:]
                split_pos_all = hdf[d_splitpos_key][:]
                
                # Only use this if I started and stopped an operation in the middle of a file.
                if start_idx > 0: 
                    mu = hdf[f'Laser_Profile/mu_{scat_ch}'][:]
                    done_until = np.where(~np.isnan(mu))[0].max()
                    print(f"Last written index: {done_until}")
            
                if 'Classification_Higher_Threshold' in hdf and 'Saturation' in hdf:
                    classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                    saturation = np.asarray(hdf['Saturation'][:])
                                
                    threshold_scat_mask = ((classification_higher_threshold & scat_bit) > 0)
                    unsaturated_mask = ((saturation & scat_bit) == 0)
                    final_scat_mask = purely_scat_mask & threshold_scat_mask & unsaturated_mask # Any purely scattering particle that is above the threshold and not saturated.
                else:
                    # fallback: use purely_scat_mask only if present
                    raise KeyError("HDF missing masks; cannot find purely-scatter particle array and/or saturated array.")
    
                # I only care about laser profile information for particles where I can do the LEO fit,
                # Which means particles that have their split peak height bit set
                # And whose split trace is NOT saturated
                leo_mask = (
                    ((classification_higher_threshold & split_bit) > 0) &
                    ((saturation & split_bit) == 0)
                    )
                
                leo_indices = np.where(leo_mask)[0]
                n_leo = len(leo_indices)
                if verbose:
                    print(f"Found {n_leo} particles of type '{split_ch}' in {os.path.basename(hdf_file_path)}.")
                    print(f"First index is {leo_indices[0]}.")
        
                # precompute list of final purely-scat indices for neighbor searching
                pure_scat_indices = np.where(final_scat_mask)[0]
        
                # Neighbor lookup setup
                insert_positions = np.searchsorted(pure_scat_indices, leo_indices) 
                
                # Step 1. Collect valid tasks (particle_index + use_neighbors)
                tasks = []
                for idx_i, particle_index in enumerate(leo_indices[start_idx:], start=start_idx):
                    if verbose and (idx_i % 1000 == 0):
                        print(f'Preparing particle {idx_i+1}/{n_leo} (index {particle_index})')
                
                    pos = insert_positions[idx_i]
                    if pos < int_extend or pos > (len(pure_scat_indices) - int_extend):
                        continue
                    
                    is_pure_scat = final_scat_mask[particle_index]
                    
                    if is_pure_scat: # If this particle is purely scattering
                        before_start = max(0, pos - int_extend)
                        after_end = min(len(pure_scat_indices), pos + int_extend + 1)
                        neighbor_idxs = pure_scat_indices[before_start:after_end]
                        neighbor_idxs = neighbor_idxs[neighbor_idxs != particle_index]
                    else: # This particle is not purely scattering
                        before_start = max(0, pos - int_extend)
                        after_end = min(len(pure_scat_indices), pos + int_extend)
                        neighbor_idxs = pure_scat_indices[before_start:after_end]
                
                    if neighbor_idxs.size == 0:
                        # directly record NaNs for this particle
                        for scat_ch in ds_map:
                            ds_map[scat_ch]['sigma_ds'][particle_index] = np.nan
                            ds_map[scat_ch]['s2c_ds'][particle_index] = np.nan
                            ds_map[scat_ch]['mu_ds'][particle_index] = np.nan
                        continue
                
                    expected_neighbors = 2 * int_extend
                    if len(neighbor_idxs) != expected_neighbors:
                        print(f"⚠️ Warning: neighbor length = {len(neighbor_idxs)} (expected {expected_neighbors}) "
                              f"for calibration particle index {particle_index}")
                        left = neighbor_idxs[neighbor_idxs < particle_index]
                        right = neighbor_idxs[neighbor_idxs > particle_index]
                        left_trim = left[-int_extend:] if left.size > 0 else np.array([], dtype=int)
                        right_trim = right[:int_extend] if right.size > 0 else np.array([], dtype=int)
                        use_neighbors = np.concatenate([left_trim, right_trim])
                    else:
                        use_neighbors = neighbor_idxs
                
                    if use_neighbors.size > 0:
                        tasks.append((particle_index, use_neighbors))
                
                print('Finished appending to tasks, running parallel processing now.')
                # Step 2. Run all valid particles in parallel
                print(f"Running {len(tasks)} calibration particles in parallel...")
                results = Parallel(n_jobs=-1, backend='loky')(
                    delayed(redo_cal.process_one_particle)(
                        raw_scat_data_all, scat_offsets_all, scat_pkhts_all, 
                        scat_pk_pos_all, split_pos_all,
                        particle_index, use_neighbors
                    )
                    for particle_index, use_neighbors in tqdm(tasks, desc='Processing particles')
                )
                
                # Step 3. Write results sequentially (thread-safe)
                for particle_index, med_sigma, med_s2c, mu_val in results:
                    info['sigma_ds'][particle_index] = med_sigma
                    info['s2c_ds'][particle_index] = med_s2c
                    info['mu_ds'][particle_index] = mu_val
            
                hdf.flush()
                print(f"✅ Finished processing and writing {len(results)} particles.")
                
                print(f'Finished running all particles for {scat_ch} and {split_ch}.')
            
            print(f'Finished processing particles for {hdf_file_path}')
            
def fit_scat_to_split_save_pkht_to_hdf(hdf_folder, 
                                       frac_to_fit = 0.63,                                       
                                       channels = [('ch0','ch3'), ('ch4','ch7')],
                                       start_idx: int = 0,
                                       del_laser_gp = False,
                                       exclude_files = None,
                                       target_file = None,
                                       verbose: bool = True,
                                       max_sigma = 15,
                                       max_mu = 100):

    n_cores = min(multiprocessing.cpu_count(), 8)  # don’t overload your machine
    print(f"Using {n_cores} parallel workers")
    split_bits = [16, 32]
    
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file_path in enumerate(hdf_files):
        # ✅ Skip files that contain any of the exclude file substrings
        if exclude_files and any(tag in hdf_file_path for tag in exclude_files):
            print(f"⏭️ Skipping {hdf_file_path} — in the 'exclude' list.")
            continue
        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
    
        with h5py.File(hdf_file_path, 'r+') as hdf:
            # First identify particles that have valid split traces and peak heights
            if 'Classification_Higher_Threshold' in hdf and 'Saturation' in hdf:
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:])
            else:
                raise KeyError("HDF missing masks; cannot find Classification_Higher_Threshold.")
            
            gp_name = 'Laser_Profile'        
            if gp_name not in hdf:
                raise RuntimeError(f'Cannot find {gp_name} in hdf.')            
            gp = hdf[gp_name]      
            
            # Helper to create or get dataset
            def _create_or_get_ds(name, shape, dtype='f8', fillvalue=np.nan):
                if name in gp:
                    ds = gp[name]
                    # ensure shape match
                    if ds.shape != shape:
                        raise RuntimeError(f"Existing dataset {gp.name}/{name} shape {ds.shape} != expected {shape}")
                    return ds
                else:
                    return gp.create_dataset(name, shape=shape, dtype=dtype, fillvalue=fillvalue)
            
            # We'll create per-channel datasets of shape equal to number of particles in file (so indexable by particle index)
            n_particles_total = hdf['BHBL_BCdiam_nm'].shape[0]
            
            ds_map = {}
            
            for (scat_ch, split_ch), split_bit in zip(channels, split_bits):            
                print(f'Running {scat_ch} and {split_ch}')           
                created_paths = []
                
                ds_rec_pkht_name = f'Rec_Pkht_{split_ch}'
                ds_rec_profile_name = f'Rec_Profile_{split_ch}'
    
                ds_rec_pkht = _create_or_get_ds(ds_rec_pkht_name, (n_particles_total,), dtype='f8', fillvalue=np.nan)
                ds_rec_profile = _create_or_get_ds(ds_rec_profile_name, (n_particles_total,100), dtype='f8', fillvalue=np.nan)
    
                ds_map[split_ch] = {
                    'rec_pkht_ds': ds_rec_pkht,
                    'rec_profile_ds': ds_rec_profile
                }
                created_paths.extend([ds_rec_pkht.name, ds_rec_profile.name])
                info = ds_map[split_ch]
    
                key_info = {
                    f'Data_{split_ch}': hdf,
                    f'PkSplitPos_{split_ch}': hdf,
                    f'Base_{split_ch}': hdf,
                    f'median_sigma_{scat_ch}': gp,
                    f'mu_{scat_ch}': gp
                    }
                
                for key, loc in key_info.items():
                    if key not in loc:
                        raise KeyError(f"Required dataset {key} missing from HDF file.")
                        
                # Now open relevant data sets and create masks.
                raw_split_data_all = hdf[f'Data_{split_ch}'][:]
                if split_ch == 'ch7':
                    raw_split_data_all = -raw_split_data_all
                
                split_pos_all = hdf[f'PkSplitPos_{split_ch}'][:]
                split_offsets_all = hdf[f'Base_{split_ch}'][:]
                sigma_all = gp[f'median_sigma_{scat_ch}'][:]
                mu_all = gp[f'mu_{scat_ch}'][:]
                
                # Only use this if I started and stopped an operation in the middle of a file.
                if start_idx > 0: 
                    rec_pkht = hdf[f'Laser_Profile/Rec_Pkht_{split_ch}'][:]
                    if np.any(~np.isnan(rec_pkht)):
                        done_until = np.where(~np.isnan(rec_pkht))[0].max()
                        print(f"Last written index: {done_until}")
                    
                # create masks
                threshold_split_mask = ((classification_higher_threshold & split_bit) > 0)
                unsaturated_mask = ((saturation & split_bit) == 0)
                sigma_mu_mask = (~np.isnan(sigma_all)) & (sigma_all < max_sigma) & (~np.isnan(mu_all)) & (mu_all < max_mu)
                
                final_mask = threshold_split_mask & unsaturated_mask & sigma_mu_mask
                final_indices = np.where(final_mask)[0]
                n_total_split_fit = len(final_indices)
                
                if n_total_split_fit == 0:
                    print(f"No valid particles found for {split_ch}. Skipping.")
                    continue
                
                if verbose:
                    print(f"Found {n_total_split_fit} particles to fit reconstructed split trace in {os.path.basename(hdf_file_path)}.")
                    print(f"First index is {final_indices[0]}.")
    
                with tqdm_joblib(tqdm(desc="Processing particles", total=len(final_indices[start_idx:]))) as progress_bar:
                    results = Parallel(n_jobs=-1, backend='loky')(
                        delayed(redo_cal.reconstructed_fit_single_particle)(
                            raw_split_data_all, split_pos_all, split_offsets_all,
                            sigma_all, mu_all, particle_index, frac_to_fit=frac_to_fit
                        )
                        for particle_index in final_indices[start_idx:]
                    )
                
                for particle_index, rec_pkht, rec_profile in results:
                    info['rec_pkht_ds'][particle_index] = rec_pkht
                    info['rec_profile_ds'][particle_index] = rec_profile
                    
                hdf.flush()
                print(f"✅ Finished processing and writing {len(results)} particles.")
                
                print(f'Finished running all particles for {scat_ch} and {split_ch}.')
            
            print(f'Finished processing particles for {hdf_file_path}')
        
def shsl_diam_from_rec_pkht(hdf_folder, 
                            cal_coefs,
                            cal_material = 'AmmSO4',
                            channels = [('ch0','ch3'), ('ch4','ch7')],
                            del_laser_gp=False,
                            exclude_files = None,
                            target_file = None):
    split_bits = [16, 32]
   
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)
    
    for i, hdf_file_path in enumerate(hdf_files):
        # ✅ Skip files that contain any of the exclude file substrings
        if exclude_files and any(tag in hdf_file_path for tag in exclude_files):
            print(f"⏭️ Skipping {hdf_file_path} — in the 'exclude' list.")
            continue
        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
   
        with h5py.File(hdf_file_path, 'r+') as hdf: # Note r+ for writing
            # Prepare the Laser_Profile group and datasets
            gp_name = 'Laser_Profile'
            if gp_name not in hdf:
                print(f'Creating group {gp_name}')
                gp = hdf.create_group(gp_name)
            else:
                print(f'{gp_name} already exists')
                if del_laser_gp:
                    print(f"Deleting existing group {gp_name} to rebuild cleanly.")
                    del hdf[gp_name]  # this fully removes the old group and its datasets
                    gp = hdf.create_group(gp_name)
                else:
                    gp = hdf[gp_name]
        
            n_particles_total = hdf['BHBL_BCdiam_nm'].shape[0]
            
            # Create new data sets for OptDiam_cal2_nm and fill with NaN values to start
            ds_optdiam_cal2 = redo_cal._create_or_get_ds_in_hdf(
                gp, 'SHSL_OptDiam_reconstructed_nm', (n_particles_total,), dtype='f8', fillvalue=np.nan
                )
            
            # --- Load masks ---
            try:
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:])
            except KeyError:
                raise KeyError("HDF missing required masks: 'Classification_Higher_Threshold', 'Saturation', or 'Purely_Scat_Mask_1True'")                
                
            ch3_coefs = cal_coefs[cal_material]['ch3']
            ch7_coefs = cal_coefs[cal_material]['ch7']
            
            ch3_rec_pkht = np.asarray(gp['Rec_Pkht_ch3'][:], dtype=float)
            ch7_rec_pkht = np.asarray(gp['Rec_Pkht_ch7'][:], dtype=float)
            
            use_ch3_mask = (
                ((classification_higher_threshold & split_bits[0]) > 0) & 
                ((saturation & split_bits[0]) == 0) & # ch3 must not be saturated
                (~np.isnan(ch3_rec_pkht)) # ch3 must have a valid reconstructed peak height
                )
            
            use_ch7_mask = (
                ((classification_higher_threshold & split_bits[1]) > 0) & # ch7 must be valid
                ((saturation & split_bits[0]) > 0) & # ch3 must be saturated
                ((saturation & split_bits[1]) == 0) & # ch7 must not be saturated
                (~np.isnan(ch7_rec_pkht)) # ch7 must have a valid reconstructed peak height
                )
                
            # Check for mask overlap
            overlap_mask = use_ch3_mask & use_ch7_mask
            n_overlap = np.count_nonzero(overlap_mask)
            if n_overlap > 0:
                print(f"❌ WARNING: {n_overlap} particles are True for BOTH ch3 and ch7 — this should not happen.")
                # optional: zero them out to avoid double-assignment
                use_ch3_mask[overlap_mask] = False
                use_ch7_mask[overlap_mask] = False
                
            n_ch3 = np.count_nonzero(use_ch3_mask)
            n_ch7 = np.count_nonzero(use_ch7_mask)

            print(f"Using ch3 for {n_ch3} particles, ch7 for {n_ch7} particles")
            
            # --- Apply conversion ---
            if n_ch3 > 0:
                log10_pkht_ch3 = np.log10(ch3_rec_pkht[use_ch3_mask])
                ds_optdiam_cal2[use_ch3_mask] = redo_cal.peak_height_to_diam(log10_pkht_ch3, ch3_coefs)
                
            if n_ch7 > 0:
                log10_pkht_ch7 = np.log10(ch7_rec_pkht[use_ch7_mask])
                ds_optdiam_cal2[use_ch7_mask] = redo_cal.peak_height_to_diam(log10_pkht_ch7, ch7_coefs)                
                
            print(f"✅ Finished recalculating optical diameters for {os.path.basename(hdf_file_path)}")
        
def redo_shsl_opt_diam(hdf_folder, cal_coefs, cal_material='AmmSO4'):
    scat_bits = [1, 4]
   
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)
    exclude_files = ['20241106','20241108','20250728','20250829','20250909','21360201']  # Do not process these
    
    for i, hdf_file_path in enumerate(hdf_files):
        # ✅ Skip files that do NOT contain any of the target substrings
        if any(tag in hdf_file_path for tag in exclude_files):
            print(f"⏭️ Skipping {hdf_file_path} — in the 'exclude' list.")
            continue
        # open file
        if i > 0:
            print('Just running one file for now')
            continue
        
        with h5py.File(hdf_file_path, 'r+') as hdf: # Note r+ for writing
            n_particles_total = hdf['BHBL_BCdiam_nm'].shape[0]
            
            # Create new data sets for OptDiam_cal2_nm and fill with NaN values to start
            ds_optdiam_cal2 = redo_cal._create_or_get_ds_in_hdf(
                hdf, 'SHSL_OptDiam_cal2_nm', (n_particles_total,), dtype='f8', fillvalue=np.nan
                )
            
            # --- Load masks ---
            try:
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:])
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
            except KeyError:
                raise KeyError("HDF missing required masks: 'Classification_Higher_Threshold', 'Saturation', or 'Purely_Scat_Mask_1True'")
                
            ch0_coefs = cal_coefs[cal_material]['ch0']
            ch4_coefs = cal_coefs[cal_material]['ch4']
            
            ch0_pkht = hdf['PkHt_ch0'][:]
            ch4_pkht = hdf['PkHt_ch4'][:]
            
            use_ch0_mask = (
                purely_scat_mask &
                ((classification_higher_threshold & scat_bits[0]) > 0)
                ((saturation & scat_bits[0]) == 0)
                )
            
            use_ch4_mask = (
                purely_scat_mask &
                ((classification_higher_threshold & scat_bits[1]) > 0)
                ((saturation & scat_bits[0]) > 0) &
                ((saturation & scat_bits[1]) == 0)
                )
            
            # Check for mask overlap
            overlap_mask = use_ch0_mask & use_ch4_mask
            n_overlap = np.count_nonzero(overlap_mask)
            if n_overlap > 0:
                print(f"❌ WARNING: {n_overlap} particles are True for BOTH ch0 and ch4 — this should not happen.")
                # optional: zero them out to avoid double-assignment
                use_ch0_mask[overlap_mask] = False
                use_ch4_mask[overlap_mask] = False
                
            n_ch0 = np.count_nonzero(use_ch0_mask)
            n_ch4 = np.count_nonzero(use_ch4_mask)

            print(f"Using ch0 for {n_ch0} particles, ch4 for {n_ch4} particles")
            
            # --- Apply conversion ---
            if n_ch0 > 0:
                log10_pkht_ch0 = np.log10(ch0_pkht[use_ch0_mask])
                ds_optdiam_cal2[use_ch0_mask] = redo_cal.peak_height_to_diam(log10_pkht_ch0, ch0_coefs)
                
            if n_ch4 > 0:
                log10_pkht_ch4 = np.log10(ch4_pkht[use_ch4_mask])
                ds_optdiam_cal2[use_ch4_mask] = redo_cal.peak_height_to_diam(log10_pkht_ch4, ch4_coefs)

                
            print(f"✅ Finished recalculating optical diameters for {os.path.basename(hdf_file_path)}")

def plot_rec_split_trace_calc_diam(hdf_folder, target_file, n_particles, png_save_folder, del_laser_gp=None):
    laser_amp = 1 
    laser_base = 0
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file_path in enumerate(hdf_files):

        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
        
        with h5py.File(hdf_file_path, 'r') as hdf:       
            # Prepare the Laser_Profile group and datasets
            gp_name = 'Laser_Profile'
            if gp_name not in hdf:
                print(f'Creating group {gp_name}')
                gp = hdf.create_group(gp_name)
            else:
                print(f'{gp_name} already exists')
                if del_laser_gp:
                    print(f"Deleting existing group {gp_name} to rebuild cleanly.")
                    del hdf[gp_name]  # this fully removes the old group and its datasets
                    gp = hdf.create_group(gp_name)
                else:
                    gp = hdf[gp_name] 
                    
            rec_shsl_diam_all = gp['SHSL_OptDiam_reconstructed_nm'][:]
            dma_diam_nm_all = hdf['DMA diameter nm'][:]
            BHBL_BCdiam_nm_all = hdf['BHBL_BCdiam_nm'][:]
            SHSL_Optdiam_nm_all = hdf['SHSL_OptDiam_nm'][:]            
            
            # For the raw split, incand, and rec peak data:
            plot_info = {
                'Data_ch0': hdf['Data_ch0'][:], # SCHG
                'Data_ch1': hdf['Data_ch1'][:], # BBHG
                'Data_ch3': hdf['Data_ch3'][:], #SPHG
                'Data_ch4': hdf['Data_ch4'][:], # SCLG
                'Data_ch5': hdf['Data_ch5'][:], # BBLG
                'Data_ch7': -hdf['Data_ch7'][:],
                'Rec_Profile_ch3': gp['Rec_Profile_ch3'][:],
                'Rec_Profile_ch7': gp['Rec_Profile_ch7'][:],
                'Base_ch0': hdf['Base_ch0'][:],
                'Base_ch1': hdf['Base_ch1'][:],
                'Base_ch4': hdf['Base_ch4'][:],
                'Base_ch5': hdf['Base_ch5'][:],
                'median_sigma_ch0': gp['median_sigma_ch0'][:],
                'median_sigma_ch4': gp['median_sigma_ch4'][:],
                'mu_ch0': gp['mu_ch0'][:],
                'mu_ch4': gp['mu_ch4'][:],
                'median_s2c_ch0': gp['median_s2c_ch0'][:],
                'median_s2c_ch4': gp['median_s2c_ch4'][:]
                }
            
            print('Finished obtaining all the plot info')

            valid_mask = ~np.isnan(rec_shsl_diam_all)
            valid_indices = np.where(valid_mask)[0]
            
            rand_indices = np.random.choice(valid_indices, size=n_particles, replace=False)
            
            for particle_index in rand_indices:
                
                print(f'PLOTTING PARTICLE of INTEREST: {particle_index}')
                x = np.linspace(0,99,100)
                fig = plt.figure(figsize=(18,10))
                gs = plt.GridSpec(3,2, figure=fig, wspace=0.3, hspace=0.25)
                fig.suptitle(f'Particle {particle_index} on {target_file}', fontsize=20, fontweight='bold')
                png_name = f'{target_file}_particle_{particle_index}.png'
                full_png_filepath = os.path.join(png_save_folder, png_name)
                fs = 12
                
                SHSL_Optdiam_rec_nm = rec_shsl_diam_all[particle_index]
                dma_diam_nm = dma_diam_nm_all[particle_index]
                BHBL_BCdiam_nm = BHBL_BCdiam_nm_all[particle_index]
                SHSL_Optdiam_nm = SHSL_Optdiam_nm_all[particle_index]

                pairs = [('ch0','ch1','ch3','HG',0),('ch4','ch5','ch7','LG',1)]

                for pair_i, (scat_ch, incand_ch, split_ch, gain, col) in enumerate(pairs):
                    # For the first row, want laser profile
                    sigma = plot_info[f'median_sigma_{scat_ch}'][particle_index]
                    mu = plot_info[f'mu_{scat_ch}'][particle_index]
                    s2c = plot_info[f'median_s2c_{scat_ch}'][particle_index]
                    laser_y = leo.gaussian_with_offset(x, laser_amp, mu, sigma, laser_base)
                    
                    # For the raw split, incand, and rec peak data:
                    raw_scat_trace = plot_info[f'Data_{scat_ch}'][particle_index]
                    raw_incand_trace = plot_info[f'Data_{incand_ch}'][particle_index]
                    raw_split_trace = plot_info[f'Data_{split_ch}'][particle_index]                  
                    rec_split_trace = plot_info[f'Rec_Profile_{split_ch}'][particle_index]

                    scat_offset = plot_info[f'Base_{scat_ch}'][particle_index]
                    incand_offset = plot_info[f'Base_{incand_ch}'][particle_index]

                    scat_trace_no_offset = raw_scat_trace - scat_offset                    
                    incand_trace_no_offset = raw_incand_trace - incand_offset
                    
                    ax = fig.add_subplot(gs[0, col])
                    ax.plot(x, laser_y, color='r', lw=1, label='Laser intensity')
                    ax.set_title(f"{gain}")
                    ax.text(0.01,0.99,f'Sigma: {sigma:.1f}\nSplit2Center: {s2c:.0f}\nMu: {mu:.0f}',
                             ha='left', va='top', transform=ax.transAxes)
                    ax.legend(fontsize=fs)
                    
                    ax2 = fig.add_subplot(gs[1, col], sharex=ax)
                    ax2.plot(x, incand_trace_no_offset, color='k', lw=2, label='Incand')
                    ax2.plot(x, raw_split_trace, color='g', lw=2, label='Split')
                    ax2.plot(x, rec_split_trace, color='red', lw=2, label='Reconstructed')
                    ax2.text(0.01,0.01,f'BHBL diam: {BHBL_BCdiam_nm:.0f}', ha='left', va='bottom',
                             transform=ax2.transAxes)
                    ax2.text(0.01,0.07,f'Rec diam: {SHSL_Optdiam_rec_nm:.0f}', ha='left', va='bottom',
                             transform=ax2.transAxes)
                    ax2.text(0.01,0.13,f'DMA diam: {dma_diam_nm:.0f}', ha='left', va='bottom',
                             transform=ax2.transAxes)
                    ax2.text(0.01,0.19,f'SHSL opt diam: {SHSL_Optdiam_nm:.0f}', ha='left', va='bottom',
                             transform=ax2.transAxes)
                    
                    max_y = 1.2 * np.nanmax([np.nanmax(incand_trace_no_offset), np.nanmax(rec_split_trace)])
                    min_y = -max_y

                    ax2.set_ylim(min_y,max_y)
                    ax2.legend(fontsize=fs, ncols=1,loc='lower right')
                    
                    ax3 = fig.add_subplot(gs[2, col])
                    ax3.plot(x, scat_trace_no_offset, color='blue', lw=1, label='Scat')
                    ax3.legend(fontsize=fs)
                
                print(f'FINISHED PLOTTING: {particle_index}')
                plt.savefig(full_png_filepath, dpi=300)
                plt.close(fig)

    
def plot_shsl_dma_incand_diam(hdf_folder, target_file, dma_diams, png_save_folder, 
                              y_lims_all, x_lims_all, 
                              param_to_plot = 'diam', gain = 'low'):

    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)    
    
    for i, hdf_file_path in enumerate(hdf_files):

        if target_file:
            if target_file not in hdf_file_path:
                print(f"⏭️ Skipping {hdf_file_path} — not the target file.")
                continue
            else:
                print(f"Found matching file for {target_file}: {os.path.basename(hdf_file_path)}")
        
        with h5py.File(hdf_file_path, 'r') as hdf:       
            # Prepare the Laser_Profile group and datasets
            gp_name = 'Laser_Profile'
            if gp_name not in hdf:
                print(f'Creating group {gp_name}')
                gp = hdf.create_group(gp_name)
            else:
                print(f'{gp_name} already exists')
                gp = hdf[gp_name] 
                     
            dma_diam_nm_all = hdf['DMA diameter nm'][:]
            
            if param_to_plot == 'diam':
                x_all = hdf['BHBL_BCdiam_nm'][:]
                y_all = gp['SHSL_OptDiam_reconstructed_nm'][:]
                x_lims = x_lims_all[param_to_plot]
                y_lims = y_lims_all[param_to_plot]
                x_label = "BHBL Core Diameter (nm)"
                y_label = "Reconstructed SHSL Diameter (nm)"
            elif param_to_plot == 'pkht':
                x_lims = x_lims_all[param_to_plot][gain]
                y_lims = y_lims_all[param_to_plot][gain]
                
                if gain == 'low':
                    x_all = hdf['PkHt_ch5'][:]
                    y_all = gp['Rec_Pkht_ch7'][:]
                    x_label = 'BBLG PkHt'
                    y_label = 'Rec PkHt low gain'
                elif gain == 'high':
                    x_all = hdf['PkHt_ch1'][:]
                    y_all = gp['Rec_Pkht_ch3'][:]
                    x_label = 'BBHG PkHt'
                    y_label = 'Rec PkHt high gain'
                else:
                    raise ValueError('Gain not recognized')
            else: 
                raise ValueError('Param to plot not recognized')
            
            print('Finished obtaining all the plot info')
            
            fig = plt.figure(figsize=(18,10))
            gs = plt.GridSpec(2,2, figure=fig, wspace=0.3, hspace=0.25)
            fig.suptitle(f'{target_file}_MiniCAST', fontsize=20, fontweight='bold')
            png_name = f'{target_file}_MiniCAST.png'
            full_png_filepath = os.path.join(png_save_folder, png_name)
            n_cols = 2
            
            fs = 12
            cmap = 'rainbow'

            for i, dma_diam in enumerate(dma_diams):
                
                row, col = divmod(i, n_cols)
                ax = fig.add_subplot(gs[row, col])
                
                dma_mask = (dma_diam_nm_all == dma_diam)
               
                x_not_nan_mask = ~np.isnan(x_all)
                y_not_nan_mask = ~np.isnan(y_all)
                
                final_nan_mask = x_not_nan_mask & y_not_nan_mask
                final_mask = dma_mask & final_nan_mask
                valid_indices = np.where(final_mask)[0]
                
                x = x_all[valid_indices]
                y = y_all[valid_indices]
                
                print(f'PLOTTING 2D HISTOGRAM FOR DMA = {dma_diam}')

                h = ax.hist2d(x, y, bins=100, cmap=cmap, norm=plt.matplotlib.colors.LogNorm())
                fig.colorbar(h[3], ax=ax, label="Counts")

                # --- Plot lines ---
                # lims = [min(x.min(), y.min()), max(x.max(), y.max())]
                lims = [x_lims[0], y_lims[0], x_lims[1], y_lims[1]]
                ax.plot(lims, lims, 'k--', lw=1.5, label="1:1")

                # --- Regression line (safe handling) ---
                if len(x) > 1 and np.ptp(x) > 0:  # at least 2 points & not all identical
                    slope, intercept, r_val, p_val, std_err = linregress(x, y)
                    y_fit = slope * np.array(lims) + intercept
                    ax.plot(lims, y_fit, 'r-', lw=2,
                            label=f"Fit: y={slope:.2f}x+{intercept:.1f}\nR²={r_val**2:.3f}")
                else:
                    ax.text(0.05, 0.9, "Not enough points\nfor regression",
                            transform=ax.transAxes, fontsize=9, color='red',
                            ha='left', va='top')

                # --- Labels ---
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)
                ax.set_title(f'DMA = {dma_diam:.0f} nm', fontsize=14)
                ax.legend(loc="upper left", fontsize=9)
                ax.set_ylim(y_lims)
                ax.set_xlim(x_lims)

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
            
                
            
            
    