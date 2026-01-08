# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 15:39:23 2025

@author: eedward5

Exploring calibration for split detector.

In this script I will create calibration curves for:
SCHG
SPHG
SCLG
SPLG 

for AmmSO4 and PSLs

Here are the steps:
1. Determine the folders for the lab tests
2. Iterate through PSLs and then AmmSO4
3. For each substance, plot histograms of log10(peak height) 
- already did this for AmmSO4 SCHG and SCLG, still need to do for SPHG, SPLG, 
and all scattering and split detector channles for PSLs.
4. Create plot lines for log10(peak height) vs diameter and generate a calibration curve
5. I will store these calibration curves in a json file so that I can open it when LEO fitting.

Need to fit gaussians to split trace and see how uniform those profiles are.
Need to determine how many points before peak I will fit. -- 63% of the x values up to the split point

Another option is to redo the calibration using fullerene soot and see how this compares to aquadag.
"""
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import linregress
import warnings
from typing import Dict, Any
from joblib import Parallel, delayed
from contextlib import contextmanager
from tqdm import tqdm
import joblib

import multiprocessing

import W0_Calculating_laser_beam_intensity_profiles as laser
import ZG_Leo_fitting_known_species_sizes_split2center_stats as leo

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

def hg_lg_scat_split_incand_cal_curve(hdf_folder, hdf_file_strings, int_extend=10):
    cal_coefs = {}
    for hdf_file_str in hdf_file_strings:
        # --- Find matching file in folder ---
        matching_files = [
            os.path.join(hdf_folder, f)
            for f in os.listdir(hdf_folder)
            if hdf_file_str in f and f.endswith('.h5')
        ]

        if not matching_files:
            raise FileNotFoundError(f"No file found in {hdf_folder} containing '{hdf_file_str}'")

        # Take first match (or add logic if multiple)
        hdf_file = matching_files[0]
        print(f"Found matching file for {hdf_file_str}: {os.path.basename(hdf_file)}")
        
        if hdf_file_str == '20241106':
            cal_type = 'PSL'

        elif hdf_file_str == '20241108':
            cal_type = 'AmmSO4'

        elif hdf_file_str == '21360201':
            cal_type = 'Aquadag'

        elif hdf_file_str == '20250909':
            cal_type = 'Fullerene soot'

        else:
            raise ValueError('That folder may not contain calibration information.')
  
        with h5py.File(hdf_file, 'r') as hdf:
            if cal_type == 'PSL' or cal_type == 'AmmSO4':
                if cal_type not in cal_coefs:
                    cal_coefs[cal_type] = {}
                
                cal_coefs[cal_type]['Scat'] = scat_coefs(hdf, cal_type)
                cal_coefs[cal_type]['Split'] = split_coefs(hdf, cal_type)
        
    return cal_coefs
        
def scat_coefs(hdf, cal_type):
    log10_modes = {}
    scat_cal_info = {'ch0': {}, 'ch4': {}}
    
    part_type = hdf['Particle type'][:].astype(str)
    
    dma_diam_all = hdf[f'DMA diameter nm'][:]
    
    part_type_mask = (part_type == cal_type)    
    dma_diam = dma_diam_all[part_type_mask]
    
    unique_diams = np.unique(dma_diam)
    n_diams = len(unique_diams)
    
    for ch in ['ch0','ch4']:
        pkht_all = hdf[f'PkHt_{ch}'][:]
        pkht = pkht_all[part_type_mask]
        log10_pkht = np.log10(pkht) 
        
        fig = plt.figure(figsize=(10,2*n_diams))
        fig.suptitle(f'{cal_type} {ch} Log10(pkht) vs. diam')
        gs = GridSpec(n_diams, 1, figure=fig)
        log10_modes[ch] = {}
        
        print("Click on the histogram peaks to record the mode for each diameter.")
        print("Just hit enter if you do not want to select a mode (e.g., if there is no Q1 peak).")
        for i, diam in enumerate(unique_diams):            
            ax = fig.add_subplot(gs[i, 0])
            diam_mask = (dma_diam == diam)
            data = log10_pkht[diam_mask]
            ax.hist(data, bins=50, color='skyblue', alpha=0.7)
            ax.set_xlabel('log10(Peak Height)')
            ax.set_ylabel('Count')
            ax.text(0.01,0.99,f'{diam:.0f} nm', ha='left', va='top', transform=ax.transAxes, fontsize=10, color='k')
            plt.pause(0.2)  # Give time to render
            
            # Let user click once to select mode
            # If user clicks: pts is a list of tuples [(x, y)]
            # If user presses Enter (no click): pts = []
            print(f"Select mode for {diam:.0f} nm — click once on the histogram or press Enter to skip.")
            pts = plt.ginput(1, timeout=-1)
            if len(pts) == 0: 
                print(f"Skipped {diam:.0f} nm (no mode selected).")
                log10_modes[ch][diam] = np.nan 
                
            else:
                mode_val = pts[0][0]
                log10_modes[ch][diam] = mode_val
                ax.axvline(mode_val, color='r', linestyle='--')
                ax.text(mode_val, ax.get_ylim()[1]*0.8, f'{mode_val:.2f}', color='r', fontsize=8)  
                
        plt.tight_layout()
        plt.show()
        
        # Fit linear regression: log10(pkht) = m * diam + b
        x = np.array(list(log10_modes[ch].values()))
        y = np.array(list(log10_modes[ch].keys()))
        valid = ~np.isnan(x)
        slope, intercept, r, p, stderr = linregress(x[valid], y[valid])
    
        # Plot the calibration relationship
        plt.figure(figsize=(6,4))
        plt.scatter(x, y, label='Selected Modes')
        plt.plot(x, slope*x + intercept, color='r', label=f'Fit: y={slope:.3f}x+{intercept:.2f}, R²={r**2:.3f}')
        plt.xlabel('log10(Peak Height)')
        plt.ylabel('Diameter (nm)')
        plt.legend()
        plt.title(f'{cal_type} {ch} Calibration')
        plt.show()
        
        scat_cal_info[ch] = {
            'slope': slope,
            'intercept': intercept,
            'r2': r**2,
            'diams': log10_modes[ch].keys(),
            'mode_log10pkht': log10_modes[ch].values()
            }
    
    return scat_cal_info
            
def split_coefs(hdf, cal_type):
    # Set up location of reconstructed peak information.
    gp_name = 'Laser_Profile'        
    if gp_name not in hdf:
        raise RuntimeError(f'Cannot find {gp_name} in hdf.')            
    gp = hdf[gp_name]
    
    log10_modes = {}
    split_cal_info = {'ch3': {}, 'ch7': {}}
    
    part_type = hdf['Particle type'][:].astype(str)    
    dma_diam_all = hdf[f'DMA diameter nm'][:]
    
    part_type_mask = (part_type == cal_type)    
    dma_diam = dma_diam_all[part_type_mask]
    
    unique_diams = np.unique(dma_diam)
    n_diams = len(unique_diams)
        
    for split_ch in ['ch3','ch7']:
        pkht_all = gp[f'Rec_Pkht_{split_ch}'][:]
        pkht = pkht_all[part_type_mask]
        log10_pkht = np.log10(pkht)
        
        fig = plt.figure(figsize=(10,2*n_diams))
        fig.suptitle(f'{cal_type} {split_ch} Log10(pkht) vs. diam')
        gs = GridSpec(n_diams, 1, figure=fig)
        log10_modes[split_ch] = {}
        
        print("Click on the histogram peaks to record the mode for each diameter.")
        print("Just hit enter if you do not want to select a mode (e.g., if there is no Q1 peak).")
        for i, diam in enumerate(unique_diams):  
            ax = fig.add_subplot(gs[i, 0])
            diam_mask = (dma_diam == diam)
            data = log10_pkht[diam_mask]
            ax.hist(data, bins=50, color='skyblue', alpha=0.7)
            ax.set_xlabel('log10(Reconstructed Peak Height)')
            ax.set_ylabel('Count')
            ax.text(0.01,0.99,f'{diam:.0f} nm', ha='left', va='top', transform=ax.transAxes, fontsize=10, color='k')
            plt.pause(0.2)  # Give time to render
            
            # Let user click once to select mode
            # If user clicks: pts is a list of tuples [(x, y)]
            # If user presses Enter (no click): pts = []
            print(f"Select mode for {diam:.0f} nm — click once on the histogram or press Enter to skip.")
            pts = plt.ginput(1, timeout=-1)
            if len(pts) == 0: 
                print(f"Skipped {diam:.0f} nm (no mode selected).")
                log10_modes[split_ch][diam] = np.nan 
                
            else:
                mode_val = pts[0][0]
                log10_modes[split_ch][diam] = mode_val
                ax.axvline(mode_val, color='r', linestyle='--')
                ax.text(mode_val, ax.get_ylim()[1]*0.8, f'{mode_val:.2f}', color='r', fontsize=8)  
                
        plt.tight_layout()
        plt.show()
        
        # Fit linear regression: log10(pkht) = m * diam + b
        x = np.array(list(log10_modes[split_ch].values())) # log 10 values of peak height
        y = np.array(list(log10_modes[split_ch].keys())) # diameters
        valid = ~np.isnan(x)
        slope, intercept, r, p, stderr = linregress(x[valid], y[valid])
    
        # Plot the calibration relationship
        plt.figure(figsize=(6,4))
        plt.scatter(x, y, label='Selected Modes')
        plt.plot(x, slope*x + intercept, color='r', label=f'Fit: y={slope:.3f}x+{intercept:.2f}, R²={r**2:.3f}')
        plt.xlabel('log10(Peak Height)')
        plt.ylabel('Diameter (nm)')
        plt.legend()
        plt.title(f'{cal_type} {split_ch} Calibration')
        plt.show()
        
        split_cal_info[split_ch] = {
            'slope': slope,
            'intercept': intercept,
            'r2': r**2,
            'diams': log10_modes[split_ch].keys(),
            'mode_log10pkht': log10_modes[split_ch].values()
            }
    
    return split_cal_info
        
def _decode_h5_strings(arr):
    """Decode byte strings from HDF5 datasets to normal Python strings."""
    if isinstance(arr, bytes):
        return arr.decode('utf-8')
    elif isinstance(arr, np.ndarray) and arr.dtype.kind in {'S', 'O'}:
        return np.array([x.decode('utf-8') if isinstance(x, bytes) else x for x in arr])
    else:
        return arr

def reconstructed_fit_single_particle(raw_split_data_all, 
                                      split_pos_all, 
                                      split_offsets_all,
                                      sigma_all, mu_all, 
                                      particle_index,
                                      frac_to_fit = 0.63):
    try:    
        sigma_i = sigma_all[particle_index]
        mu_i = mu_all[particle_index]
        split_pos_i = split_pos_all[particle_index]
        offset_i = split_offsets_all[particle_index]
        raw_split_trace_i = raw_split_data_all[particle_index, :]
        
        split_data_no_offset = raw_split_trace_i - offset_i
        if np.isnan(split_pos_i) or split_pos_i <= 0:
            return particle_index, np.nan, np.full(100, np.nan)
        
        x_end = int(frac_to_fit * split_pos_i)
        
        if x_end <= 0:
            print(f"x_end is 0 for {particle_index}.")
            return particle_index, np.nan, np.nan
        
        trace_for_leo = split_data_no_offset[:x_end]
        # range_x = np.arange(0,x_end)
        range_x = (0, x_end)
        
        # print(f'Trace for LEO: {trace_for_leo}')
        # print(f'Range x: {range_x}')
        # print(f'x_end: {x_end}')
        
        try:
            A_fit, _, rec_prof_full = leo.fit_leading_edge_prioritize_trace_alignment(
                trace_for_leo, sigma_i, mu_i, range_x
            )
            
            rec_pkht = np.nanmax(rec_prof_full)
        
        except Exception as e:
            print(f"Could not calculate reconstructed scattering peak from split trace for {particle_index}: {e}")
            rec_prof_full = np.full(100, np.nan)
            rec_pkht = np.nan
            
        if rec_prof_full.shape[0] != 100:
            rec_prof_full_resized = np.full(100, np.nan)
            rec_prof_full_resized[:rec_prof_full.shape[0]] = rec_prof_full
            rec_prof_full = rec_prof_full_resized
            
        return particle_index, rec_pkht, rec_prof_full
    
    except Exception as e:
        print(f"⚠️ Particle {particle_index} failed: {e}")
        return particle_index, np.nan, np.nan

def fit_scat_to_split_save_pkht_to_hdf(hdf_file_path: str, 
                                       cal_type: str,
                                       frac_to_fit = 0.63,                                       
                                       channels = [('ch0','ch3'), ('ch4','ch7')],
                                       start_idx: int = 0,
                                       del_laser_gp = False,
                                       verbose: bool = True):

    n_cores = min(multiprocessing.cpu_count(), 8)  # don’t overload your machine
    print(f"Using {n_cores} parallel workers")
    split_higher_threshold_sum = [16, 32]
    split_saturation_sum = [16, 32]
    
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
        
        # decode Particle type dataset safely
        if 'Particle type' not in hdf:
            raise KeyError("HDF missing 'Particle type' dataset.")
        
        n_particles_total = hdf['Particle type'].shape[0]
        
        part_types_raw = hdf['Particle type'][:]
        part_types = _decode_h5_strings(part_types_raw)
        
         # add a mask for purely scattering:
        if 'Purely_Scat_Mask_1True' in hdf:
            purely_scat_mask = np.asarray(hdf['Purely_Scat_Mask_1True'][:]).astype(bool)

        ds_map = {}
        
        for (scat_ch, split_ch), split_bit, saturated_bit in zip(channels, split_higher_threshold_sum, split_saturation_sum):            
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
            unsaturated_mask = ((saturation & saturated_bit) == 0)
            sigma_mu_mask = (~np.isnan(sigma_all)) & (sigma_all < 10) & (~np.isnan(mu_all))
            part_type_mask = (part_types == cal_type)
            
            final_mask = threshold_split_mask & unsaturated_mask & sigma_mu_mask & part_type_mask
            final_indices = np.where(final_mask)[0]
            n_total_split_fit = len(final_indices)
            
            if n_total_split_fit == 0:
                print(f"No valid particles found for {split_ch}. Skipping.")
                continue
            
            if verbose:
                print(f"Found {n_total_split_fit} particles of type '{cal_type}' to fit reconstructed split trace in {os.path.basename(hdf_file_path)}.")
                print(f"First index is {final_indices[0]}.")

            with tqdm_joblib(tqdm(desc="Processing particles", total=len(final_indices[start_idx:]))) as progress_bar:
                results = Parallel(n_jobs=-1, backend='loky')(
                    delayed(reconstructed_fit_single_particle)(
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

def process_one_particle(raw_scat_data_all, scat_offsets_all, scat_pkhts_all,
                         scat_pk_pos_all, split_pos_all,
                         particle_index, use_neighbors):
    """Process one calibration particle: load neighbors, normalize, fit Gaussian, compute medians."""
    try:
        raw_scat_data = raw_scat_data_all[use_neighbors]
        scat_offsets = scat_offsets_all[use_neighbors]
        scat_pkhts = scat_pkhts_all[use_neighbors]
        scat_pk_pos = scat_pk_pos_all[use_neighbors]
        split_pos_neighbors = split_pos_all[use_neighbors]

        scat_data_no_offset = raw_scat_data - scat_offsets[:, np.newaxis]
        with np.errstate(invalid='ignore', divide='ignore'):
            denom = scat_pkhts[:, np.newaxis]
            denom_safe = np.where(np.isfinite(denom) & (denom != 0), denom, np.nan)
            scat_data_normalized = scat_data_no_offset / denom_safe

        split2center_vals = scat_pk_pos - split_pos_neighbors

        try:
            coefs, _, _, _ = leo.fit_gaussian_profile(scat_data_normalized)
            coefs = np.atleast_2d(coefs)
            sigma_vals = coefs[:, 2]
        except Exception:
            sigma_vals = np.full(use_neighbors.size, np.nan)
            split2center_vals = np.full(use_neighbors.size, np.nan)

        med_sigma = np.nanmedian(sigma_vals)
        med_s2c = np.nanmedian(split2center_vals)
        split_pt_particle = split_pos_all[particle_index]

        mu_val = (split_pt_particle + med_s2c
                  if np.isfinite(med_s2c) and np.isfinite(split_pt_particle)
                  else np.nan)

        return particle_index, med_sigma, med_s2c, mu_val

    except Exception as e:
        print(f"⚠️ Particle {particle_index} failed: {e}")
        return particle_index, np.nan, np.nan, np.nan

def build_and_save_laser_profile_to_hdf_parallel(hdf_file_path: str,
                                        cal_type: str,
                                        int_extend: int = 10,
                                        neighbor_window: int = 10,
                                        channels = [('ch0','ch3'), ('ch4','ch7')],
                                        start_idx: int = 0,
                                        del_laser_gp = False,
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
    scat_higher_threshold_sum = [1, 4]   # same as earlier
    saturation_threshold_sum = [1, 4]
    incand_threshold_sum = [2, 8]
    # open file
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

        # decode Particle type dataset safely
        if 'Particle type' not in hdf:
            raise KeyError("HDF missing 'Particle type' dataset.")
            
        # We'll create per-channel datasets of shape equal to number of particles in file (so indexable by particle index)
        n_particles_total = hdf['Particle type'].shape[0]
        
        part_types_raw = hdf['Particle type'][:]
        part_types = _decode_h5_strings(part_types_raw)
        
         # add a mask for purely scattering:
        if 'Purely_Scat_Mask_1True' in hdf:
            purely_scat_mask = np.asarray(hdf['Purely_Scat_Mask_1True'][:]).astype(bool)

        ds_map = {}
        
        for (scat_ch, split_ch), scat_bit, saturated_bit in zip(channels, scat_higher_threshold_sum, saturation_threshold_sum):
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
                unsaturated_mask = ((saturation & saturated_bit) == 0)
                final_scat_mask = purely_scat_mask & threshold_scat_mask & unsaturated_mask # Any purely scattering particle that is above the threshold and not saturated.
            else:
                # fallback: use purely_scat_mask only if present
                raise KeyError("HDF missing masks; cannot find purely-scatter particle array and/or saturated array.")

            # mask for calibration particles
            cal_mask = (
                (part_types == cal_type) &
                (final_scat_mask)               
                )
            cal_indices = np.where(cal_mask)[0]
            n_cal = len(cal_indices)
            if verbose:
                print(f"Found {n_cal} particles of type '{cal_type}' in {os.path.basename(hdf_file_path)}.")
                print(f"First index is {cal_indices[0]}.")

            # Pre-load commonly used arrays to avoid repeated reads
            # Data sets we will read: PkSplitPos_split_ch, Base_scat_ch, Data_scat_ch, PkHt_scat_ch, PkPos_scat_ch
            # We'll load per-channel arrays below for efficiency
    
            # precompute list of final purely-scat indices for neighbor searching
            pure_scat_indices = np.where(final_scat_mask)[0]
    
            # for fast neighbor lookup, for each calibration particle, find the indices in pure_scat_indices nearest to it
            # np.searchsorted on sorted array gives insertion location
            # We'll then take up to int_extend neighbors before and after
            # cal indices is a subset of where purely scattering and HG and LG scattering particles are. 
            # This line returns where cal_indices would fit inside pure_scat_indices, while maintaining order.
            insert_positions = np.searchsorted(pure_scat_indices, cal_indices) 
            
            # Step 1. Collect valid tasks (particle_index + use_neighbors)
            tasks = []
            for idx_i, particle_index in enumerate(cal_indices[start_idx:], start=start_idx):
                if verbose and (idx_i % 1000 == 0):
                    print(f'Preparing calibration particle {idx_i+1}/{n_cal} (index {particle_index})')
            
                pos = insert_positions[idx_i]
                if pos < int_extend or pos > (len(pure_scat_indices) - int_extend):
                    continue
            
                before_start = max(0, pos - int_extend)
                after_end = min(len(pure_scat_indices), pos + int_extend + 1)
                neighbor_idxs = pure_scat_indices[before_start:after_end]
                neighbor_idxs = neighbor_idxs[neighbor_idxs != particle_index]
            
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
                delayed(process_one_particle)(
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
        
def quick_rec_split_plot(hdf_file_path, split_ch, n_to_plot=5):
    
    x = np.linspace(0,99,100)
    
    with h5py.File(hdf_file_path, 'r+') as hdf:
        
        gp_name = 'Laser_Profile'        
        if gp_name not in hdf:
            raise RuntimeError(f'Cannot find {gp_name} in hdf.')            
        gp = hdf[gp_name]  
        
        split_trace_all = hdf[f'Data_{split_ch}'][:]
        if split_ch == 'ch7':
            split_trace_all = -split_trace_all
            
        rec_trace_all = gp[f'Rec_Profile_{split_ch}'][:]
        rec_pkht_all = gp[f'Rec_Pkht_{split_ch}'][:]
        
        row_mask = ~np.isnan(rec_pkht_all)
        row_indices = np.where(row_mask)[0][:n_to_plot]
        n_rows = len(row_indices)
        
        fig = plt.figure(figsize=(10,2*n_rows))
        fig.suptitle(f'{split_ch} raw and reconstructed traces')
        gs = GridSpec(n_rows, 1, figure=fig)
        
        for i, row_idx in enumerate(row_indices):
            ax = fig.add_subplot(gs[i, 0])
            
            split_trace = split_trace_all[row_idx]
            rec_trace = rec_trace_all[row_idx]
            rec_pkht = rec_pkht_all[row_idx]
            
            ax.plot(x, split_trace, color='green', lw=2, label='Split ch7 raw trace')
            ax.plot(x, rec_trace, color='red', lw=1, label='Reconstructed ch7')
            ax.text(0.01,0.99,f'Particle: {row_idx}\nRec pkht = {rec_pkht}', ha='left', va='bottom',
                     transform=ax.transAxes) 
            
def _create_or_get_ds_in_hdf(hdf, name, shape, dtype='f8', fillvalue=np.nan):
    if name in hdf:
        ds = hdf[name]
        # ensure shape match
        if ds.shape != shape:
            raise RuntimeError(f"Existing dataset {hdf.name}/{name} shape {ds.shape} != expected {shape}")
        return ds
    else:
        return hdf.create_dataset(name, shape=shape, dtype=dtype, fillvalue=fillvalue) 
    
def peak_height_to_diam(log10_pkhts, coefs):
    """Convert log10(peak height) to optical diameter using y = m*x + b."""
    m, b = coefs
    return m * log10_pkhts + b
            
def redo_shsl_opt_diam(hdf_folder, hdf_file_strings, cal_coefs):
    scat_sat_bits = [1, 4]
   
    for hdf_file_str in hdf_file_strings:
        # --- Find matching file in folder ---
        matching_files = [
            os.path.join(hdf_folder, f)
            for f in os.listdir(hdf_folder)
            if hdf_file_str in f and f.endswith('.h5')
        ]

        if not matching_files:
            raise FileNotFoundError(f"No file found in {hdf_folder} containing '{hdf_file_str}'")

        # Take first match (or add logic if multiple)
        hdf_file = matching_files[0]
        print(f"Found matching file for {hdf_file_str}: {os.path.basename(hdf_file)}")
        
        with h5py.File(hdf_file, 'r+') as hdf: # Note r+ for writing
            particle_type_all = hdf['Particle type'][:].astype(str)
            unique_part_types = np.unique(particle_type_all)
            n_particles_total = len(particle_type_all)
            
            # Create new data sets for OptDiam_cal2_nm and fill with NaN values to start
            ds_optdiam_cal2 = _create_or_get_ds_in_hdf(
                hdf, 'SHSL_OptDiam_cal2_nm', (n_particles_total,), dtype='f8', fillvalue=np.nan
                )
            
            # --- Load masks ---
            try:
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:])
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
            except KeyError:
                raise KeyError("HDF missing required masks: 'Classification_Higher_Threshold', 'Saturation', or 'Purely_Scat_Mask_1True'")
                
            for cal_part_type, cal_ch_dict in cal_coefs.items():
                if cal_part_type not in unique_part_types:
                    print(f'{cal_part_type} is not in particle types for this hdf {hdf_file_str}')
                    continue
                
                ch0_coefs = cal_ch_dict['ch0']
                ch4_coefs = cal_ch_dict['ch4']
                
                ch0_pkht = hdf['PkHt_ch0'][:]
                ch4_pkht = hdf['PkHt_ch4'][:]
                
                part_type_mask = (particle_type_all == cal_part_type)
                opt_diam_mask = part_type_mask & purely_scat_mask
                
                use_ch0_mask = (
                    opt_diam_mask & 
                    ((saturation & scat_sat_bits[0]) == 0)
                    )
                
                use_ch4_mask = (
                    opt_diam_mask & 
                    ((saturation & scat_sat_bits[0]) > 0) &
                    ((saturation & scat_sat_bits[1]) == 0)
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

                print(f"   {cal_part_type}: using ch0 for {n_ch0} particles, ch4 for {n_ch4} particles")
                
                # --- Apply conversion ---
                if n_ch0 > 0:
                    log10_pkht_ch0 = np.log10(ch0_pkht[use_ch0_mask])
                    ds_optdiam_cal2[use_ch0_mask] = peak_height_to_diam(log10_pkht_ch0, ch0_coefs)
                    
                if n_ch4 > 0:
                    log10_pkht_ch4 = np.log10(ch4_pkht[use_ch4_mask])
                    ds_optdiam_cal2[use_ch4_mask] = peak_height_to_diam(log10_pkht_ch4, ch4_coefs)
                    
                print(f'Finished with {cal_part_type}')
                
            print(f"✅ Finished recalculating optical diameters for {os.path.basename(hdf_file)}")
                
def plot_dma_opt_diams(hdf_folder, hdf_file_strings):
    part_type_diam_map = {
        'PSL': 'SHSL_OptDiam_cal2_nm',
        'AmmSO4': 'SHSL_OptDiam_cal2_nm',
        'Fullerene soot': 'BHBL_BCdiam_nm',
        'Aquadag': 'BHBL_BCdiam_nm'
    }

    for hdf_file_str in hdf_file_strings:
        # --- Find matching file ---
        matching_files = [
            os.path.join(hdf_folder, f)
            for f in os.listdir(hdf_folder)
            if hdf_file_str in f and f.endswith('.h5')
        ]
        if not matching_files:
            print(f"⚠️ No file found for '{hdf_file_str}'")
            continue

        hdf_file = matching_files[0]
        print(f"\n🟢 Plotting DMA vs optical diameters for {os.path.basename(hdf_file)}")

        with h5py.File(hdf_file, 'r') as hdf:
            
            if '21360201' not in hdf_file_str:
                # Prepare the Laser_Profile group and datasets
                gp_name = 'Laser_Profile'
                if gp_name not in hdf:
                    print(f'Creating group {gp_name}')
                    gp = hdf.create_group(gp_name)
                else:
                    print(f'{gp_name} already exists')
                    gp = hdf[gp_name]
            
            dma_diams = hdf['DMA diameter nm'][:]
            particle_types_all = hdf['Particle type'][:].astype(str)
            unique_part_types = np.unique(particle_types_all)

            # Prepare data dictionary
            plot_dict = {}
            for part_type in unique_part_types:
                if part_type not in part_type_diam_map:
                    print(f"   Skipping unknown type: {part_type}")
                    continue

                ds_name = part_type_diam_map[part_type]
                if ds_name not in hdf:
                    print(f"   Missing dataset {ds_name} for {part_type}")
                    continue

                cal_diams = hdf[ds_name][:]
                mask = (particle_types_all == part_type) & ~np.isnan(cal_diams)
                if np.count_nonzero(mask) == 0:
                    continue

                plot_dict[f"{part_type} ({ds_name})"] = {
                    "DMA": dma_diams[mask],
                    "CAL": cal_diams[mask]
                }

                # For PSL or AmmSO4, also check for old calibration
                if part_type in ['PSL', 'AmmSO4'] and 'SHSL_OptDiam_nm' in hdf:
                    cal_diams_igor = hdf['SHSL_OptDiam_nm'][:]
                    mask_igor = (particle_types_all == part_type) & ~np.isnan(cal_diams_igor)
                    if np.count_nonzero(mask_igor) > 0:
                        plot_dict[f"{part_type} (SHSL_OptDiam_nm)"] = {
                            "DMA": dma_diams[mask_igor],
                            "CAL": cal_diams_igor[mask_igor]
                        }
                        
                # For PSL or AmmSO4, also check for reconstructed peak height
                if part_type in ['PSL', 'AmmSO4'] and 'SHSL_OptDiam_reconstructed_nm' in gp:
                    cal_diams_rec = gp['SHSL_OptDiam_reconstructed_nm'][:]
                    mask_rec = (particle_types_all == part_type) & ~np.isnan(cal_diams_rec)
                    if np.count_nonzero(mask_rec) > 0:
                        plot_dict[f"{part_type} (SHSL_OptDiam_reconstructed_nm)"] = {
                            "DMA": dma_diams[mask_rec],
                            "CAL": cal_diams_rec[mask_rec]
                        }

        # --- Build plot ---
        n_panels = len(plot_dict)
        if n_panels == 0:
            print("   No valid data to plot.")
            continue

        n_cols = min(n_panels, 3)
        n_rows = int(np.ceil(n_panels / n_cols))

        fig = plt.figure(figsize=(6 * n_cols, 6 * n_rows))
        fig.suptitle(f"{os.path.basename(hdf_file)}", fontsize=16, y=0.98)
        gs = GridSpec(n_rows, n_cols, figure=fig)
        cmap = "rainbow"

        for i, (label, data) in enumerate(plot_dict.items()):
            row, col = divmod(i, n_cols)
            ax = fig.add_subplot(gs[row, col])

            x = data["DMA"]
            y = data["CAL"]

            # --- 2D histogram ---
            h = ax.hist2d(x, y, bins=100, cmap=cmap, norm=plt.matplotlib.colors.LogNorm())
            fig.colorbar(h[3], ax=ax, label="Counts")

            # --- Plot lines ---
            lims = [min(x.min(), y.min()), max(x.max(), y.max())]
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
            ax.set_xlabel("DMA Diameter (nm)")
            ax.set_ylabel("Optical Diameter (nm)")
            ax.set_title(label, fontsize=14)
            ax.legend(loc="upper left", fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

def shsl_diam_from_rec_pkht(hdf_folder, hdf_file_strings, cal_coefs, del_laser_gp=False):
    split_sat_bits = [16, 32]
   
    for hdf_file_str in hdf_file_strings:
        # --- Find matching file in folder ---
        matching_files = [
            os.path.join(hdf_folder, f)
            for f in os.listdir(hdf_folder)
            if hdf_file_str in f and f.endswith('.h5')
        ]

        if not matching_files:
            raise FileNotFoundError(f"No file found in {hdf_folder} containing '{hdf_file_str}'")

        # Take first match (or add logic if multiple)
        hdf_file = matching_files[0]
        print(f"Found matching file for {hdf_file_str}: {os.path.basename(hdf_file)}")
        
        with h5py.File(hdf_file, 'r+') as hdf: # Note r+ for writing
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
        
            particle_type_all = hdf['Particle type'][:].astype(str)
            unique_part_types = np.unique(particle_type_all)
            n_particles_total = len(particle_type_all)
            
            # Create new data sets for OptDiam_cal2_nm and fill with NaN values to start
            ds_optdiam_cal2 = _create_or_get_ds_in_hdf(
                gp, 'SHSL_OptDiam_reconstructed_nm', (n_particles_total,), dtype='f8', fillvalue=np.nan
                )
            
            # --- Load masks ---
            try:
                classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
                saturation = np.asarray(hdf['Saturation'][:])
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
            except KeyError:
                raise KeyError("HDF missing required masks: 'Classification_Higher_Threshold', 'Saturation', or 'Purely_Scat_Mask_1True'")
                
            for cal_part_type, cal_ch_dict in cal_coefs.items():
                if cal_part_type not in unique_part_types:
                    print(f'{cal_part_type} is not in particle types for this hdf {hdf_file_str}')
                    continue
                
                ch3_coefs = cal_ch_dict['ch3']
                ch7_coefs = cal_ch_dict['ch7']
                
                ch3_rec_pkht = gp['Rec_Pkht_ch3'][:]
                ch7_rec_pkht = gp['Rec_Pkht_ch7'][:]
                
                part_type_mask = (particle_type_all == cal_part_type)
                opt_diam_mask = part_type_mask & purely_scat_mask
                
                use_ch3_mask = (
                    opt_diam_mask & 
                    ((saturation & split_sat_bits[0]) == 0)
                    )
                
                use_ch7_mask = (
                    opt_diam_mask & 
                    ((saturation & split_sat_bits[0]) > 0) &
                    ((saturation & split_sat_bits[1]) == 0)
                    )
                
                # Check for mask overlap
                overlap_mask = use_ch3_mask & use_ch7_mask
                n_overlap = np.count_nonzero(overlap_mask)
                if n_overlap > 0:
                    print(f"❌ WARNING: {n_overlap} particles are True for BOTH ch0 and ch4 — this should not happen.")
                    # optional: zero them out to avoid double-assignment
                    use_ch3_mask[overlap_mask] = False
                    use_ch7_mask[overlap_mask] = False
                    
                n_ch3 = np.count_nonzero(use_ch3_mask)
                n_ch7 = np.count_nonzero(use_ch7_mask)

                print(f"   {cal_part_type}: using ch3 for {n_ch3} particles, ch7 for {n_ch7} particles")
                
                # --- Apply conversion ---
                if n_ch3 > 0:
                    log10_pkht_ch3 = np.log10(ch3_rec_pkht[use_ch3_mask])
                    ds_optdiam_cal2[use_ch3_mask] = peak_height_to_diam(log10_pkht_ch3, ch3_coefs)
                    
                if n_ch7 > 0:
                    log10_pkht_ch7 = np.log10(ch7_rec_pkht[use_ch7_mask])
                    ds_optdiam_cal2[use_ch7_mask] = peak_height_to_diam(log10_pkht_ch7, ch7_coefs)
                    
                print(f'Finished with {cal_part_type}')
                
            print(f"✅ Finished recalculating optical diameters for {os.path.basename(hdf_file)}")                
    
             
                
            
        
        
    