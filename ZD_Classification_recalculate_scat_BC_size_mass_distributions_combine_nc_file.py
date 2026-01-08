# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 11:29:40 2025

@author: eedward5

Writing functions from scratch to: 
    1. Add 'Classification_higher_pkht' and 'Classification_lower_pkht' to all combined.nc files. Add 'Valid_Incand' and 'Valid_PurelyScattering' flags
    2. Add 'saturated' flag for all channels.
    3. Use the BBHG and BBLG calibration results (from 21360202) to calculate BC mass and diameter for BHBL.
    4. In the future, will use SCHG and SCLG calibration to calculate optical diameter.
    5. Write a function to create mass and size distributions for BC and purely scattering data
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

import W0_General_plotting_and_statistics_for_particle_traces as trace_info
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import Y_Ratio_plots_time_series_poster_prep_ARCSIX_STM_2025 as stm_plot
import ZH_Redo_Calibrations_PSL_AmmSO4_FullSoot as redo_cal
        
# %% Codes to calculate size and mass distributions, all auxillary functions are below.

def calc_size_mass_distributions_chs_0145(hdf5_folder, hk_hdf_folder, settings_dict, 
                                 target_files = None, exclude_files = None, 
                                 n_bins = 100, n_particles = 500, 
                                 lognorm_diam_range=(20,600), n_lognorm_bins=100,  
                                 type_for_n = 'Purely scattering'):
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
        hk_hdf_file = find_hk_file(hdf_file, hk_hdf_folder)
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:]
                classification_h = hdf['Classification_Higher_Threshold'][:]
                saturation = hdf['Saturation'][:]
                time_spm_utc = hdf['TimeWave'][:]
                
                purely_scat_mask = purely_scat_mask.astype(bool)
                # Precompute grouping indices using purely scattering mask
                pure_scat_groups = list(group_masked_particles(purely_scat_mask, n_particles=n_particles))
                
                for ch, info in settings_dict.items():
                    diam_range = info['diam_range']
                    bin_edges, dlogDp, bin_centers = compute_bin_edges(diam_range, n_bins)
                    
                    if ch == 'ch0' or ch == 'ch4': # Purely scattering, just make size distribution 
                        diameters = hdf[f'{ch}_OptDiam_nm'][:]  
                        masses = None
                        valid_mask = (
                            purely_scat_mask & 
                            ((classification_h & info['bit_position']) > 0) &
                            ((saturation & info['bit_position']) == 0)
                            )  

                        (
                            grouped_time_info,
                            grouped_N_per_row, 
                            grouped_size_N_per_bin,
                            grouped_mass_fg_per_bin,
                            grouped_size_distr,
                            grouped_mass_distr,
                            grouped_lognorm_size_distr,
                            grouped_lognorm_mass_distr,
                            grouped_lognorm_size_Dg,
                            grouped_lognorm_mass_Dg,
                            grouped_lognorm_size_sigmag,
                            grouped_lognorm_mass_sigmag,
                            lognorm_bin_centers
                        ) = compute_distributions(
                            diameters, masses, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std,
                            bin_edges, dlogDp, bin_centers, 
                            n_particles, purely_scat_mask, 
                            valid_mask=valid_mask,
                            lognorm_diam_range=lognorm_diam_range,
                            n_lognorm_bins=n_lognorm_bins,  
                            type_for_n = type_for_n,
                            groups_override=pure_scat_groups
                        )

                        arrays_to_add = {
                            f'{ch}_distr_Time_Start_N_{n_particles:0d}_SPM': grouped_time_info['Time_Start'],
                            f'{ch}_distr_Time_Stop_N_{n_particles:0d}_SPM': grouped_time_info['Time_Stop'],
                            f'{ch}_Purely_scat_N_{n_particles:0d}_per_row': grouped_N_per_row,
                            f'{ch}_Purely_scat_N_{n_particles:0d}_per_bin': grouped_size_N_per_bin,
                            f'{ch}_Purely_scat_size_distr_N_{n_particles:0d}_cm3': grouped_size_distr,
                            f'{ch}_Purely_scat_lognorm_size_distr_N_{n_particles:0d}_cm3': grouped_lognorm_size_distr,
                            f'{ch}_Purely_scat_lognorm_size_Dg_N_{n_particles:0d}': grouped_lognorm_size_Dg,
                            f'{ch}_Purely_scat_lognorm_size_sigma_g_N_{n_particles:0d}': grouped_lognorm_size_sigmag,
                            }                                      
                        
                    elif ch == 'ch1' or ch == 'ch5': # Incandescent, make mass and size distribution
                        diameters = hdf[f'{ch}_BCdiam_nm'][:]
                        masses = hdf[f'{ch}_BCmass_fg'][:]
                        valid_mask = (
                            ((classification_h & info['bit_position']) > 0) &
                            ((saturation & info['bit_position']) == 0)
                            )
                        try:
                            
                            (
                                grouped_time_info,
                                grouped_N_per_row,
                                grouped_size_N_per_bin,
                                grouped_mass_fg_per_bin,
                                grouped_size_distr,
                                grouped_mass_distr,
                                grouped_lognorm_size_distr,
                                grouped_lognorm_mass_distr,
                                grouped_lognorm_size_Dg,
                                grouped_lognorm_mass_Dg,
                                grouped_lognorm_size_sigmag,
                                grouped_lognorm_mass_sigmag,
                                lognorm_bin_centers
                            ) = compute_distributions(
                                diameters, masses, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std,
                                bin_edges, dlogDp, bin_centers, 
                                n_particles, purely_scat_mask, 
                                valid_mask=valid_mask,
                                lognorm_diam_range=lognorm_diam_range,
                                n_lognorm_bins=n_lognorm_bins, 
                                type_for_n = type_for_n,
                                groups_override=pure_scat_groups
                            )                       
                            
                            arrays_to_add = {
                                f'{ch}_distr_Time_Start_N_{n_particles:0d}_SPM': grouped_time_info['Time_Start'],
                                f'{ch}_distr_Time_Stop_N_{n_particles:0d}_SPM': grouped_time_info['Time_Stop'],
                                f'{ch}_BC_N_{n_particles:0d}_per_row': grouped_N_per_row,
                                f'{ch}_BCsize_N_{n_particles:0d}_per_bin': grouped_size_N_per_bin,
                                f'{ch}_BCmass_fg_per_bin_N_{n_particles:0d}': grouped_mass_fg_per_bin,
                                f'{ch}_BCsize_distr_N_{n_particles:0d}_cm3': grouped_size_distr,
                                f'{ch}_BCmass_distr_N_{n_particles:0d}_ngm3': grouped_mass_distr,
                                f'{ch}_BCsize_lognorm_distr_N_{n_particles:0d}_cm3': grouped_lognorm_size_distr,
                                f'{ch}_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3': grouped_lognorm_mass_distr,
                                f'{ch}_BCsize_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_size_Dg,
                                f'{ch}_BCmass_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_mass_Dg,
                                f'{ch}_BCsize_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_size_sigmag,
                                f'{ch}_BCmass_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_mass_sigmag,
                                }
                        
                        except Exception as e:
                            print(f"⚠️ Failed to save incandescent channel {ch} arrays_to_add: {e}")
                                                       
                    for k, v in arrays_to_add.items():
                        BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=None)
               
                    print("✅ Saved classifications to:", hdf_file)
                        
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def combine_hg_lg_size_mass_distr(hdf5_folder, hk_hdf_folder, settings_dict, 
                                 combined_channel_diam_ranges, target_files = None,
                                 exclude_files = None, n_bins = 100, 
                                 n_particles = 500, lognorm_diam_range=(20,600), 
                                 n_lognorm_bins=100,  type_for_n = 'Purely scattering',
                                 just_calc_bhbl_shsl_diam_mass=False):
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
        hk_hdf_file = find_hk_file(hdf_file, hk_hdf_folder)
        if hk_hdf_file is None:
            print(f'Did not find hk file for {hdf_file}, continuing')
            continue
        
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                classification_h = hdf['Classification_Higher_Threshold'][:]
                saturation = hdf['Saturation'][:]
                time_spm_utc = hdf['TimeWave'][:]
                
                purely_scat_mask = purely_scat_mask.astype(bool)
                
                BC_diam_dict = {ch: hdf[f'{ch}_BCdiam_nm'][:] for ch in ['ch1','ch5']}
                BC_mass_dict = {ch: hdf[f'{ch}_BCmass_fg'][:] for ch in ['ch1','ch5']}
                
                Opt_diam_dict = {ch: hdf[f'{ch}_OptDiam_nm'][:] for ch in ['ch0','ch4']}
                
                bhbl_diam = np.full_like(valid_incand_mask, np.nan, dtype=np.float32)
                bhbl_mass = np.full_like(valid_incand_mask, np.nan, dtype=np.float32)
                shsl_diam = np.full_like(valid_incand_mask, np.nan, dtype=np.float32)
                
                use_ch1_mask = (
                    (valid_incand_mask) & 
                    ((saturation & settings_dict['ch1']['bit_position']) == 0) &
                    ((classification_h & settings_dict['ch1']['bit_position']) > 0)
                    )
                use_ch5_mask_ch1_saturated = (
                    (valid_incand_mask) & 
                    ((saturation & settings_dict['ch1']['bit_position']) > 0) &
                    ((classification_h & settings_dict['ch5']['bit_position']) > 0)
                    )
                
                use_ch5_mask_ch1_unavailable = (
                    (valid_incand_mask) & 
                    ((classification_h & settings_dict['ch1']['bit_position']) == 0) &
                    ((classification_h & settings_dict['ch5']['bit_position']) > 0)
                    )
                
                use_ch5_mask = use_ch5_mask_ch1_saturated | use_ch5_mask_ch1_unavailable
                
                bhbl_diam[use_ch1_mask] = BC_diam_dict['ch1'][use_ch1_mask]
                bhbl_diam[use_ch5_mask] = BC_diam_dict['ch5'][use_ch5_mask]
                
                bhbl_mass[use_ch1_mask] = BC_mass_dict['ch1'][use_ch1_mask]
                bhbl_mass[use_ch5_mask] = BC_mass_dict['ch5'][use_ch5_mask]
                
                use_ch0_mask = (
                    (purely_scat_mask) & 
                    ((saturation & settings_dict['ch0']['bit_position']) == 0) &
                    ((classification_h & settings_dict['ch0']['bit_position']) > 0)
                    )
                use_ch4_mask = (
                    (purely_scat_mask) & 
                    ((saturation & settings_dict['ch0']['bit_position']) > 0) &
                    ((classification_h & settings_dict['ch4']['bit_position']) > 0)
                    )
                
                shsl_diam[use_ch0_mask] = Opt_diam_dict['ch0'][use_ch0_mask]
                shsl_diam[use_ch4_mask] = Opt_diam_dict['ch4'][use_ch4_mask]
                
                BC_proc.write_hdf5_dataset_send_hdf(
                    hdf, 
                    ['BHBL_BCmass_fg','BHBL_BCdiam_nm', 'SHSL_OptDiam_nm'], 
                    [bhbl_mass, bhbl_diam, shsl_diam], group_name=None)
                print("✅ Saved BHBL and SHSL diams/ masses to:", hdf_file)
                
                if just_calc_bhbl_shsl_diam_mass:
                    print('Stopping here after calculating BHBL and SHSL mass and diameters.')
                    print('Will not continue with calculating size and mass distributions.')
                    continue
                
                print('Continuing with calculating mass and size distributions')
                # Precompute grouping indices using purely scattering mask
                pure_scat_groups = list(group_masked_particles(purely_scat_mask, n_particles=n_particles))
                
                channels_to_process = {
                    'bhbl': (bhbl_diam, bhbl_mass),
                    'shsl': (shsl_diam, None)
                }                
                # Now I want to calculate size and mass distributions.
                for ch, (diam, mass) in channels_to_process.items():
                    bin_edges, dlogDp, bin_centers = compute_bin_edges(combined_channel_diam_ranges[ch], n_bins)
                    
                    (
                        grouped_time_info,
                        grouped_N_per_row,
                        grouped_size_N_per_bin,
                        grouped_mass_fg_per_bin,
                        grouped_size_distr,
                        grouped_mass_distr,
                        grouped_lognorm_size_distr,
                        grouped_lognorm_mass_distr,
                        grouped_lognorm_size_Dg,
                        grouped_lognorm_mass_Dg,
                        grouped_lognorm_size_sigmag,
                        grouped_lognorm_mass_sigmag,
                        lognorm_bin_centers
                    ) = compute_distributions(
                        diam, mass, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std,
                        bin_edges, dlogDp, bin_centers, n_particles, purely_scat_mask, 
                        lognorm_diam_range=lognorm_diam_range,
                        n_lognorm_bins=n_lognorm_bins,  type_for_n = type_for_n,
                        groups_override=pure_scat_groups
                    )
                    
                    arrays_to_add = {
                        f'{ch}_distr_Time_Start_N_{n_particles:0d}_SPM': grouped_time_info['Time_Start'],
                        f'{ch}_distr_Time_Stop_N_{n_particles:0d}_SPM': grouped_time_info['Time_Stop']
                        }
                    
                    if ch == 'bhbl':
                        arrays_to_add.update({
                            f'{ch}_BC_raw_bin_edges_nm': bin_edges,
                            f'{ch}_BC_raw_bin_centers_nm': bin_centers,
                            f'{ch}_BC_N_{n_particles:0d}_per_row': grouped_N_per_row,
                            f'{ch}_BCsize_N_{n_particles:0d}_per_bin': grouped_size_N_per_bin,
                            f'{ch}_BCmass_fg_per_bin_N_{n_particles:0d}': grouped_mass_fg_per_bin,
                            f'{ch}_BCsize_distr_N_{n_particles:0d}_cm3': grouped_size_distr,
                            f'{ch}_BCmass_distr_N_{n_particles:0d}_ngm3': grouped_mass_distr,
                            f'{ch}_BCsize_lognorm_distr_N_{n_particles:0d}_cm3': grouped_lognorm_size_distr,
                            f'{ch}_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3': grouped_lognorm_mass_distr,
                            f'{ch}_BCsize_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_size_Dg,
                            f'{ch}_BCmass_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_mass_Dg,
                            f'{ch}_BCsize_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_size_sigmag,
                            f'{ch}_BCmass_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_mass_sigmag,
                            })
                    else:
                        arrays_to_add.update({
                            f'{ch}_Purely_scat_raw_bin_edges_nm': bin_edges,
                            f'{ch}_Purely_scat_raw_bin_centers_nm': bin_centers,
                            f'{ch}_Purely_scat_N_{n_particles:0d}_per_row': grouped_N_per_row,
                            f'{ch}_Purely_scat_N_{n_particles:0d}_per_bin': grouped_size_N_per_bin,
                            f'{ch}_Purely_scat_size_distr_N_{n_particles:0d}_cm3': grouped_size_distr,
                            f'{ch}_Purely_scat_lognorm_size_distr_N_{n_particles:0d}_cm3': grouped_lognorm_size_distr,
                            f'{ch}_Purely_scat_lognorm_size_Dg_N_{n_particles:0d}': grouped_lognorm_size_Dg,
                            f'{ch}_Purely_scat_lognorm_size_sigma_g_N_{n_particles:0d}': grouped_lognorm_size_sigmag,
                            }) 
                        
                    for k, v in arrays_to_add.items():
                        BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=None)               
                    print(f"✅ Saved {ch} size and maybe mass distributions to:", hdf_file)
                    
                BC_proc.write_hdf5_dataset_send_hdf(hdf, 'Lognorm_bin_centers_nm', lognorm_bin_centers)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
           
def delete_existing_distribution_datasets(hdf5_folder, 
                                          n_particles, 
                                          target_files = None, 
                                          exclude_files = None):
    """
    Delete all of the explicitly listed datasets you provided.
    Safe to call even if some datasets don't exist.
    """

    dataset_names = [

        # --- Per-row counts ---
        'ch0_Purely_scat_N_per_row',
        'ch1_BC_N_per_row',
        'ch4_Purely_scat_N_per_row',
        'ch5_BC_N_per_row',
        'bhbl_BC_N_per_row',
        'shsl_Purely_scat_N_per_row',
    
        # --- Mode / smoothed / centroid / lognorm (BHBL) ---
        'bhbl_size_modes_65_525',
        'bhbl_mass_modes_65_525',
        'bhbl_size_smoothed_max_65_525',
        'bhbl_mass_smoothed_max_65_525',
        'bhbl_size_centroid_65_525',
        'bhbl_mass_centroid_65_525',
        'bhbl_lognorm_size_modes_20_600',
        'bhbl_lognorm_mass_modes_20_600',
    
        # dynamic N_{n_particles}
        f'bhbl_size_smoothed_raw_distr_65_525_N_{n_particles}',
        f'bhbl_mass_smoothed_raw_distr_65_525_N_{n_particles}',
        f'bhbl_size_smoothed_max_65_525_N_{n_particles}',
        f'bhbl_mass_smoothed_max_65_525_N_{n_particles}',
        f'bhbl_size_centroid_65_525_N_{n_particles}',
        f'bhbl_mass_centroid_65_525_N_{n_particles}',
        f'bhbl_lognorm_size_modes_20_600_N_{n_particles}',
        f'bhbl_lognorm_mass_modes_20_600_N_{n_particles}',
    
        # --- Detection efficiency / scaling ---
        'bhbl_det_eff',
        'bhbl_det_eff_weight',
        'bhbl_scaled_mass_fg',
        'bhbl_scaled_diam_nm',
    
        # --- Scaled distribution outputs ---
        f'bhbl_scaled_distr_Time_Start_N_{n_particles}_SPM',
        f'bhbl_scaled_distr_Time_Stop_N_{n_particles}_SPM',
        f'bhbl_scaled_BC_N_{n_particles}_per_row',
        f'bhbl_scaled_BCsize_N_{n_particles}_per_bin',
        f'bhbl_scaled_BCmass_fg_per_bin_N_{n_particles}',
        f'bhbl_scaled_BCsize_distr_N_{n_particles}_cm3',
        f'bhbl_scaled_BCmass_distr_N_{n_particles}_ngm3',
        f'bhbl_scaled_BCsize_lognorm_distr_N_{n_particles}_cm3',
        f'bhbl_scaled_BCmass_lognorm_distr_N_{n_particles}_ngm3',
        f'bhbl_scaled_BCsize_lognorm_Dg_N_{n_particles}',
        f'bhbl_scaled_BCmass_lognorm_Dg_N_{n_particles}',
        f'bhbl_scaled_BCsize_lognorm_sigma_g_N_{n_particles}',
        f'bhbl_scaled_BCmass_lognorm_sigma_g_N_{n_particles}',
        'bhbl_scaled_BC_raw_bin_edges_nm',
        'bhbl_scaled_BC_raw_bin_centers_nm',
        'bhbl_scaled_BC_raw_bin_centers_nm',
    
        # --- Extra scaled distributions ---
        f'bhbl_scaled_size_smoothed_raw_distr_65_525_N_{n_particles}',
        f'bhbl_scaled_mass_smoothed_raw_distr_65_525_N_{n_particles}',
        f'bhbl_scaled_size_smoothed_max_65_525_N_{n_particles}',
        f'bhbl_scaled_mass_smoothed_max_65_525_N_{n_particles}',
        f'bhbl_scaled_size_centroid_65_525_N_{n_particles}',
        f'bhbl_scaled_mass_centroid_65_525_N_{n_particles}',
        f'bhbl_scaled_lognorm_size_modes_20_600_N_{n_particles}',
        f'bhbl_scaled_lognorm_mass_modes_20_600_N_{n_particles}',
    
        # --- CH0 distributions ---
        f'ch0_distr_Time_Start_N_{n_particles}_SPM',
        f'ch0_distr_Time_Stop_N_{n_particles}_SPM',
        f'ch0_Purely_scat_N_{n_particles}_per_row',
        f'ch0_Purely_scat_N_{n_particles}_per_bin',
        f'ch0_Purely_scat_size_distr_N_{n_particles}_cm3',
        f'ch0_Purely_scat_lognorm_size_distr_N_{n_particles}_cm3',
        f'ch0_Purely_scat_lognorm_size_Dg_N_{n_particles}',
        f'ch0_Purely_scat_lognorm_size_sigma_g_N_{n_particles}',
    
        # --- CH1 distributions ---
        f'ch1_distr_Time_Start_N_{n_particles}_SPM',
        f'ch1_distr_Time_Stop_N_{n_particles}_SPM',
        f'ch1_BC_N_{n_particles}_per_row',
        f'ch1_BCsize_N_{n_particles}_per_bin',
        f'ch1_BCmass_fg_per_bin_N_{n_particles}',
        f'ch1_BCsize_distr_N_{n_particles}_cm3',
        f'ch1_BCmass_distr_N_{n_particles}_ngm3',
        f'ch1_BCsize_lognorm_distr_N_{n_particles}_cm3',
        f'ch1_BCmass_lognorm_distr_N_{n_particles}_ngm3',
        f'ch1_BCsize_lognorm_Dg_N_{n_particles}',
        f'ch1_BCmass_lognorm_Dg_N_{n_particles}',
        f'ch1_BCsize_lognorm_sigma_g_N_{n_particles}',
        f'ch1_BCmass_lognorm_sigma_g_N_{n_particles}',
    
        # --- CH4 distributions ---
        f'ch4_distr_Time_Start_N_{n_particles}_SPM',
        f'ch4_distr_Time_Stop_N_{n_particles}_SPM',
        f'ch4_Purely_scat_N_{n_particles}_per_row',
        f'ch4_Purely_scat_N_{n_particles}_per_bin',
        f'ch4_Purely_scat_size_distr_N_{n_particles}_cm3',
        f'ch4_Purely_scat_lognorm_size_distr_N_{n_particles}_cm3',
        f'ch4_Purely_scat_lognorm_size_Dg_N_{n_particles}',
        f'ch4_Purely_scat_lognorm_size_sigma_g_N_{n_particles}',
    
        # --- CH5 distributions ---
        f'ch5_distr_Time_Start_N_{n_particles}_SPM',
        f'ch5_distr_Time_Stop_N_{n_particles}_SPM',
        f'ch5_BC_N_{n_particles}_per_row',
        f'ch5_BCsize_N_{n_particles}_per_bin',
        f'ch5_BCmass_fg_per_bin_N_{n_particles}',
        f'ch5_BCsize_distr_N_{n_particles}_cm3',
        f'ch5_BCmass_distr_N_{n_particles}_ngm3',
        f'ch5_BCsize_lognorm_distr_N_{n_particles}_cm3',
        f'ch5_BCmass_lognorm_distr_N_{n_particles}_ngm3',
        f'ch5_BCsize_lognorm_Dg_N_{n_particles}',
        f'ch5_BCmass_lognorm_Dg_N_{n_particles}',
        f'ch5_BCsize_lognorm_sigma_g_N_{n_particles}',
        f'ch5_BCmass_lognorm_sigma_g_N_{n_particles}',
    
        # --- Raw BHBL / SHSL data ---
        'BHBL_BCmass_fg',
        'BHBL_BCdiam_nm',
        'SHSL_OptDiam_nm',
    
        # --- Raw BHBL distributions ---
        f'bhbl_distr_Time_Start_N_{n_particles}_SPM',
        f'bhbl_distr_Time_Stop_N_{n_particles}_SPM',
        'bhbl_BC_raw_bin_edges_nm',
        'bhbl_BC_raw_bin_centers_nm',
        f'bhbl_BC_N_{n_particles}_per_row',
        f'bhbl_BCsize_N_{n_particles}_per_bin',
        f'bhbl_BCmass_fg_per_bin_N_{n_particles}',
        f'bhbl_BCsize_distr_N_{n_particles}_cm3',
        f'bhbl_BCmass_distr_N_{n_particles}_ngm3',
        f'bhbl_BCsize_lognorm_distr_N_{n_particles}_cm3',
        f'bhbl_BCmass_lognorm_distr_N_{n_particles}_ngm3',
        f'bhbl_BCsize_lognorm_Dg_N_{n_particles}',
        f'bhbl_BCmass_lognorm_Dg_N_{n_particles}',
        f'bhbl_BCsize_lognorm_sigma_g_N_{n_particles}',
        f'bhbl_BCmass_lognorm_sigma_g_N_{n_particles}',
    
        # --- SHSL raw distributions ---
        f'shsl_distr_Time_Start_N_{n_particles}_SPM',
        f'shsl_distr_Time_Stop_N_{n_particles}_SPM',
        'shsl_Purely_scat_raw_bin_edges_nm',
        'shsl_Purely_scat_raw_bin_centers_nm',
        f'shsl_Purely_scat_N_{n_particles}_per_row',
        f'shsl_Purely_scat_N_{n_particles}_per_bin',
        f'shsl_Purely_scat_size_distr_N_{n_particles}_cm3',
        f'shsl_Purely_scat_lognorm_size_distr_N_{n_particles}_cm3',
        f'shsl_Purely_scat_lognorm_size_Dg_N_{n_particles}',
        f'shsl_Purely_scat_lognorm_size_sigma_g_N_{n_particles}',
    
        # --- Shared ---
        'Lognorm_bin_centers_nm',
      
        # --- Typos ---
        'bhbl_scaled_distr_Time_Start_N_{n_particles:0d}_SPM',
        'bhbl_scaled_distr_Time_Stop_N_{n_particles:0d}_SPM',
        'bhbl_scaled_BC_N_{n_particles:0d}_per_row',
        'bhbl_scaled_BCsize_N_{n_particles:0d}_per_bin',
        'bhbl_scaled_BCmass_fg_per_bin_N_{n_particles:0d}',
        'bhbl_scaled_BCsize_distr_N_{n_particles:0d}_cm3',
        'bhbl_scaled_BCmass_distr_N_{n_particles:0d}_ngm3',
        'bhbl_scaled_BCsize_lognorm_distr_N_{n_particles:0d}_cm3',
        'bhbl_scaled_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3',
        'bhbl_scaled_BCsize_lognorm_Dg_N_{n_particles:0d}',
        'bhbl_scaled_BCmass_lognorm_Dg_N_{n_particles:0d}',
        'bhbl_scaled_BCsize_lognorm_sigma_g_N_{n_particles:0d}',
        'bhbl_scaled_BCmass_lognorm_sigma_g_N_{n_particles:0d}',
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

            # Delete them if present
            for name in dataset_names:
                if name in hdf:
                    try:
                        del hdf[name]
                        print(f"🗑️ Deleted: {name}")
                    except Exception as e:
                        print(f"⚠️ Could not delete {name}: {e}")
                else:
                    pass  # silently skip non-existent names
           
# %% Helper functions to size and mass distributions

def compute_bin_edges(diam_range, n_bins):
    min_sz, max_sz = diam_range
    r = (max_sz/min_sz)**(1/n_bins)
    bin_edges = np.array([min_sz * r ** (i - 1) for i in range(1, n_bins + 2)])
    dlogDp = np.log10(bin_edges[1:] / bin_edges[:-1])  
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return bin_edges, dlogDp, bin_centers

def seconds_to_hhmm_single(x):
    hours = int(x // 3600)
    minutes = int((x % 3600) // 60)
    return f"{hours:02d}:{minutes:02d}"

def seconds_to_hhmm(x, pos):
    return seconds_to_hhmm_single(x)

def group_masked_particles(mask, n_particles=500):
    """
    Generator that yields indices of particles in `mask` in groups of `n_particles`.
    Handles scattered indices.
    
    Parameters
    ----------
    mask : 1D boolean array
        True for particles to include
    n_particles : int
        Number of particles per group
    """
    valid_indices = np.flatnonzero(mask)  # get the indices where mask is True
    n_groups = len(valid_indices) // n_particles
    
    for i in range(n_groups):
        start_idx = i * n_particles
        end_idx = (i+1) * n_particles
        yield valid_indices[start_idx:end_idx]
    
    # yield leftover particles
    leftover = len(valid_indices) % n_particles
    if leftover > 0:
        yield valid_indices[-leftover:] # Function pauses here! Keeping its state so it just moves forward in the next iteration. Very cool.        

def integrate_sample_volume(time_start, time_stop, samp_times, samp_volumes):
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

def calc_Dg_sigmag_lognorm_distr(raw_distr, 
                                 raw_diam_centers, 
                                 lognorm_diam_range=(20,600), 
                                 n_lognorm_bins = 100,
                                 distr_id=None,
                                 distr_count=None,
                                 filename=None):
    
    ln_raw_diam_centers = np.log(raw_diam_centers)
    lognorm_bin_edges, lognorm_dlogDp, lognorm_bin_centers = compute_bin_edges(lognorm_diam_range, n_lognorm_bins)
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

def compute_distributions(diam, mass, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std, 
                          bin_edges, dlogDp, bin_centers, n_particles, purely_scat_mask, 
                          valid_mask=None, lognorm_diam_range=(20,600),
                          n_lognorm_bins = 100, type_for_n = 'Purely scattering', 
                          groups_override=None):
    """
    type_for_n : TYPE, optional
        DESCRIPTION. The default is 'Purely scattering'. Can also be 'Same as valid_mask'
    """
    grouped_time_info = {'Time_Start': [], 'Time_Stop': []}
    grouped_N_per_row = []
    grouped_size_N_per_bin, grouped_mass_fg_per_bin = [], []
    grouped_size_distr, grouped_mass_distr = [], []
    grouped_lognorm_size_distr, grouped_lognorm_mass_distr = [], []
    grouped_lognorm_size_Dg, grouped_lognorm_mass_Dg = [], []
    grouped_lognorm_size_sigmag, grouped_lognorm_mass_sigmag = [], []
    
    # If external grouping is provided, use it
    if groups_override is not None:
        indices_by_n_particles = groups_override
    
    else:
        # Original behavior
        if type_for_n == 'Same as valid_mask':
            final_mask = ~np.isnan(diam) if valid_mask is None else valid_mask
    
        elif type_for_n == 'Purely scattering':
            final_mask = purely_scat_mask
    
        else:
            raise ValueError(...)
    
        indices_by_n_particles = group_masked_particles(final_mask, n_particles=n_particles)


    for idx_group in indices_by_n_particles:                 
        group_time = time_spm_utc[idx_group] # Keep full time window
        start = idx_group.min()
        stop = idx_group.max()
        full_window = np.arange(start, stop + 1)
        
        if valid_mask is None:
            local_mask = np.ones_like(full_window, dtype=bool)
        else:
            local_mask = valid_mask[full_window]
         
        group_diam = diam[full_window][local_mask]

        time_start, time_stop = group_time.min(), group_time.max()
        
        try:
            group_vol = integrate_sample_volume(time_start, time_stop, hk_time_spm, hk_samp_vol_cc_std)
        except Exception as e:
            print(f"⚠️ Failed calculating group vol: {e}")
            print(f"Time start: {time_start} to Time stop: {time_stop}")
            # pdb.set_trace() 
            group_vol = 0.0   # fallback to 0
        
        if group_vol == 0:
           #  print(f'Group volume is zero over {group_time[0]} to {group_time[-1]}.')
            # pdb.set_trace()
            grouped_time_info['Time_Start'].append(time_start)
            grouped_time_info['Time_Stop'].append(time_stop)
            grouped_N_per_row.append(np.nan)
            grouped_size_N_per_bin.append(np.full(len(bin_edges)-1, np.nan))
            grouped_mass_fg_per_bin.append(np.full(len(bin_edges)-1, np.nan))
            grouped_size_distr.append(np.full(len(bin_edges)-1, np.nan))
            grouped_mass_distr.append(np.full(len(bin_edges)-1, np.nan))
            grouped_lognorm_size_distr.append(np.full(n_lognorm_bins, np.nan))
            grouped_lognorm_mass_distr.append(np.full(n_lognorm_bins, np.nan))
            grouped_lognorm_size_Dg.append(np.nan)
            grouped_lognorm_mass_Dg.append(np.nan)
            grouped_lognorm_size_sigmag.append(np.nan)
            grouped_lognorm_mass_sigmag.append(np.nan)
            continue        

        # Bin diameters once
        bin_indices = np.digitize(group_diam, bin_edges) - 1
        valid_bin_indices = (bin_indices >= 0) & (bin_indices < len(bin_edges)-1)
        
        size_hist = np.bincount(bin_indices[valid_bin_indices], minlength=len(bin_edges)-1)
        D_g, sigma_g, lognorm_bin_centers, lognorm_dNdlogDp = calc_Dg_sigmag_lognorm_distr(size_hist, bin_centers)
        lognorm_dNdlogDp = lognorm_dNdlogDp / group_vol
        size_hist_div_vol = size_hist / group_vol
        dNdlogDp = size_hist_div_vol / dlogDp
        
        grouped_N_per_row.append(np.sum(size_hist))
        grouped_size_N_per_bin.append(size_hist)
        grouped_size_distr.append(dNdlogDp)
        
        grouped_lognorm_size_distr.append(lognorm_dNdlogDp)
        grouped_lognorm_size_Dg.append(D_g)
        grouped_lognorm_size_sigmag.append(sigma_g)
        grouped_time_info['Time_Start'].append(time_start)
        grouped_time_info['Time_Stop'].append(time_stop)

        # mass distribution (if available)
        if mass is not None:
            group_mass = mass[full_window][local_mask]
            
            mass_hist = np.bincount(bin_indices[valid_bin_indices], weights=group_mass[valid_bin_indices], minlength=len(bin_edges)-1)
            D_g, sigma_g, _, lognorm_dMdlogDp = calc_Dg_sigmag_lognorm_distr(mass_hist, bin_centers)
            lognorm_dMdlogDp = lognorm_dMdlogDp / group_vol
            mass_hist_div_vol = mass_hist / group_vol  
            dMdlogDp_ngm3 = mass_hist_div_vol / dlogDp
            
            grouped_mass_fg_per_bin.append(mass_hist)
            grouped_mass_distr.append(dMdlogDp_ngm3)
            
            grouped_lognorm_mass_distr.append(lognorm_dMdlogDp)
            grouped_lognorm_mass_Dg.append(D_g)
            grouped_lognorm_mass_sigmag.append(sigma_g)
            
    if grouped_size_distr:
        grouped_N_per_row = np.stack(grouped_N_per_row)
        grouped_size_distr = np.stack(grouped_size_distr)
        grouped_size_N_per_bin = np.stack(grouped_size_N_per_bin)
        grouped_lognorm_size_distr = np.stack(grouped_lognorm_size_distr)
        grouped_lognorm_size_Dg = np.stack(grouped_lognorm_size_Dg)
        grouped_lognorm_size_sigmag = np.stack(grouped_lognorm_size_sigmag)
    else:
        grouped_N_per_row = np.empty((0, 0))
        grouped_size_distr = np.empty((0, len(bin_edges)-1))
        grouped_size_N_per_bin = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_size_distr = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_size_Dg = np.empty((0, 0))
        grouped_lognorm_size_sigmag = np.empty((0, 0))
        
    if grouped_mass_distr:
        grouped_mass_distr = np.stack(grouped_mass_distr)
        grouped_mass_fg_per_bin = np.stack(grouped_mass_fg_per_bin)
        grouped_lognorm_mass_distr = np.stack(grouped_lognorm_mass_distr)
        grouped_lognorm_mass_Dg = np.stack(grouped_lognorm_mass_Dg)
        grouped_lognorm_mass_sigmag = np.stack(grouped_lognorm_mass_sigmag)
    else:
        grouped_mass_distr = np.empty((0, len(bin_edges)-1))
        grouped_mass_fg_per_bin = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_mass_distr = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_mass_Dg = np.empty((0, 0))
        grouped_lognorm_mass_sigmag = np.empty((0, 0))

    return (grouped_time_info, grouped_N_per_row,
            grouped_size_N_per_bin, grouped_mass_fg_per_bin, 
            grouped_size_distr, grouped_mass_distr, 
            grouped_lognorm_size_distr, grouped_lognorm_mass_distr, 
            grouped_lognorm_size_Dg, grouped_lognorm_mass_Dg, 
            grouped_lognorm_size_sigmag, grouped_lognorm_mass_sigmag, 
            lognorm_bin_centers)

def remove_datasets(hdf5_folder, channels, vars_to_remove):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        # if i > 0:
        #     return
        print(f'Processing {i+1}/{total_files} : {hdf_file}')        

        with h5py.File(hdf_file, 'r+') as hdf: # must open in read/write mode
            for ch in channels:
                for var in vars_to_remove:
                    var_to_remove = f'{ch}_{var}'
                    if var_to_remove in hdf:
                        print(f'Removing: {var_to_remove}')
                        del hdf[var_to_remove]
                    else:
                        # Optionally print or skip silently
                        print(f'  Not found: {var_to_remove}')

# %% Plotting functions

def plot_time_interval_histograms(hdf5_folder, channel_plot_ranges, tkoff_land_info,
                                  n_particles, target_files = None, exclude_files = None, 
                                  bins=50, bin_range=(0,300), save_folder=None):
    """
    Plot histograms of time intervals (Time_Stop - Time_Start) for all channels in one file.

    Parameters
    ----------
    hdf5_folder : str
        Path to the HDF5 files.
    channel_plot_ranges : dict
        Your channel settings dictionary (keys are ch0, ch1, ...).
    bins : int
        Number of histogram bins.
    save_folder : str or None
        If given, save the figure instead of showing interactively.
    """
    fs = 12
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
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        research_flight = False
        if date_str in tkoff_land_info['Date'].astype(str).values:
            research_flight = True
            flight_row = tkoff_land_info['Date'].astype(str).values == date_str
            tkoff_time = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
            land_time = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
        
        with h5py.File(hdf_file, "r") as hdf:
            fig, axes = plt.subplots(
                nrows=int(len(channel_plot_ranges)/3), ncols=int(len(channel_plot_ranges)/2),
                figsize=(8, 4*len(channel_plot_ranges)),
                constrained_layout=True
            )
    
            if len(channel_plot_ranges) == 1:
                axes = [axes]
                
            axes = axes.flatten()
    
            for ax, (ch, info) in zip(axes, channel_plot_ranges.items()):
                try:
                    time_start_all = hdf[f"{ch}_distr_Time_Start_N_{n_particles:0d}_SPM"][:]
                    time_stop_all  = hdf[f"{ch}_distr_Time_Stop_N_{n_particles:0d}_SPM"][:]
                    
                    if research_flight:
                        print(f'Saying {hdf_file} is a research flight.')
                        time_mask = ((time_stop_all > tkoff_time) & (time_stop_all < land_time))
                        time_start = time_start_all[time_mask]
                        time_stop = time_stop_all[time_mask]
                    else:
                        print(f'Saying {hdf_file} is NOT a research flight.')
                        time_start = time_start_all
                        time_stop = time_stop_all
                    
                    dt = time_stop - time_start  # time intervals
                    dt_clipped = np.clip(dt, bin_range[0], bin_range[1])
                    N = dt.size
    
                    ax.hist(dt_clipped, bins=bins, range=bin_range, alpha=0.7, edgecolor='k')
                    ax.set_title(f"{ch}: Interval length distribution", fontsize=12)
                    ax.set_xlabel("Interval (s)")
                    ax.set_ylabel("Count")
                    ax.text(0.01,0.99,f'N = {N}', transform=ax.transAxes,
                        fontsize=fs, fontweight='bold', va='top', ha='left')
    
                    ax.grid(True, linestyle="--", alpha=0.5)
                except KeyError:
                    ax.set_visible(False)
                    print(f"⚠️ {ch} missing in {hdf_file}")
    
            fig.suptitle(f"Time interval histograms\n{os.path.basename(hdf_file)}", fontsize=14)
    
            if save_folder:
                outname = os.path.join(save_folder, os.path.basename(hdf_file).replace(".h5", f"_{n_particles:0d}_interval_hist.png"))
                fig.savefig(outname, dpi=300)
                plt.close(fig)
                print(f"✅ Saved {outname}")
            else:
                plt.show()
                
def plot_N_particles_per_time_interval_histograms(hdf5_folder, channels, tkoff_land_info,
                                  n_particles, target_files = None, exclude_files = None, 
                                  bins=50, bin_end_scat=500, bin_end_incand=100, save_folder=None):
    """
    Plot histograms of N particles per distribution for all channels in one file.

    Parameters
    ----------
    hdf5_folder : str
        Path to the HDF5 files.
    channels : dict
        Each channel will be a panel.
    bins : int
        Number of histogram bins.
    save_folder : str or None
        If given, save the figure instead of showing interactively.
    """
    fs = 12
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
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        research_flight = False
        if date_str in tkoff_land_info['Date'].astype(str).values:
            research_flight = True
            flight_row = tkoff_land_info['Date'].astype(str).values == date_str
            tkoff_time = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
            land_time = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
        
        with h5py.File(hdf_file, "r") as hdf:
            fig, axes = plt.subplots(
                nrows=int(len(channels)/3), ncols=int(len(channels)/2),
                figsize=(8, 4*len(channels)),
                constrained_layout=True
            )
    
            if len(channels) == 1:
                axes = [axes]
                
            axes = axes.flatten()
    
            for ax, ch in zip(axes, channels):
                if ch in ['ch0', 'ch4', 'shsl']:
                    keyword = 'Purely_scat'
                    bin_range = (0, bin_end_scat)
                elif ch in ['ch1', 'ch5', 'bhbl']:
                    keyword = 'BC'
                    bin_range = (0, bin_end_incand)
                else:
                    raise ValueError('Do not recognize that channel')
                    
                try:
                    time_start_all = hdf[f"{ch}_distr_Time_Start_N_{n_particles:0d}_SPM"][:]
                    time_stop_all  = hdf[f"{ch}_distr_Time_Stop_N_{n_particles:0d}_SPM"][:]
                    n_per_distr_all = hdf[f"{ch}_{keyword}_N_{n_particles:0d}_per_row"][:]
                    
                    if research_flight:
                        print(f'Saying {hdf_file} is a research flight.')
                        time_mask = ((time_start_all > tkoff_time) & (time_stop_all < land_time))
                        n_per_distr = n_per_distr_all[time_mask]
                    else:
                        print(f'Saying {hdf_file} is NOT a research flight.')
                        n_per_distr = n_per_distr_all
                    
                    n_per_distr_clipped = np.clip(n_per_distr, bin_range[0], bin_range[1])
                    N = n_per_distr.size
    
                    ax.hist(n_per_distr_clipped, bins=bins, range=bin_range, alpha=0.7, edgecolor='k')
                    ax.set_title(f"{ch}", fontsize=12)
                    ax.set_xlabel("N particles")
                    ax.set_ylabel("Count")
                    ax.text(0.01,0.99,f'N = {N}', transform=ax.transAxes,
                        fontsize=fs, fontweight='bold', va='top', ha='left')
    
                    ax.grid(True, linestyle="--", alpha=0.5)
                except KeyError:
                    ax.set_visible(False)
                    print(f"⚠️ {ch} missing in {hdf_file}")
    
            fig.suptitle(f"Histograms of N particles per distribution\n{os.path.basename(hdf_file)}", fontsize=14)
    
            if save_folder:
                outname = os.path.join(save_folder, os.path.basename(hdf_file).replace(".h5", f"_{n_particles:0d}_Nperdistr_hist.png"))
                fig.savefig(outname, dpi=300)
                plt.close(fig)
                print(f"✅ Saved {outname}")
            else:
                plt.show()
                
def compare_BHBL_distr_varying_N(
        hdf5_folder, tkoff_land_info, N_bin_edges,
        n_rand_per_plot=20, 
        target_files=None, exclude_files=None, 
        save_folder=None):
    
    import matplotlib as mpl

    fs = 12
    n_bins = len(N_bin_edges) - 1  # number of panels per row
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) 
         for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )
    
    for file_idx, hdf_file in enumerate(hdf5_files):
        
        # --------------------------
        # Target/exclude filtering
        # --------------------------
        if target_files and not any(t in hdf_file for t in target_files):
            print(f"⏭️ Skipping {hdf_file} — not in target list.")
            continue

        if exclude_files and any(t in hdf_file for t in exclude_files):
            print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
            continue

        print(f"\nProcessing {file_idx+1}/{len(hdf5_files)} : {hdf_file}")
        fname = os.path.basename(hdf_file)

        # --------------------------
        # Look up flight takeoff/landing times
        # --------------------------
        date_str = fname[-11:-3]   # e.g., "20240528"
        research_flight = date_str in tkoff_land_info["Date"].astype(str).values

        if research_flight:
            row_mask = tkoff_land_info["Date"].astype(str) == date_str
            tkoff = tkoff_land_info.loc[row_mask, "Takeoff_Time_SPM"].iloc[0]
            land  = tkoff_land_info.loc[row_mask, "Landing_Time_SPM"].iloc[0]
            print("  → Research flight:", date_str)
        else:
            print("  → NOT a research flight")
            tkoff = None
            land  = None
        
        # --------------------------
        # Load HDF datasets
        # --------------------------
        with h5py.File(hdf_file, "r") as hdf:
            t_start = hdf["bhbl_distr_Time_Start_N_500_SPM"][:]
            t_stop  = hdf["bhbl_distr_Time_Stop_N_500_SPM"][:]

            n_per_row  = hdf["bhbl_BC_N_500_per_row"][:]   # particle count
            mass_distr = hdf["bhbl_BCmass_distr_N_500_ngm3"][:]  # shape (rows, bins)
            size_distr = hdf["bhbl_BCsize_distr_N_500_cm3"][:]    # shape (rows, bins)
            bin_edges  = hdf["bhbl_BC_raw_bin_edges_nm"][:]
        
        # Time mask:
        if research_flight:
            time_mask = (t_start >= tkoff) & (t_stop <= land)
        else:
            time_mask = np.ones_like(t_start, dtype=bool)

        # Normalize time for color mapping:
        if research_flight:
            norm_time = (t_start - tkoff) / (land - tkoff)
        else:
            norm_time = np.linspace(0, 1, len(t_start))

        # ---------------------------------------------
        # Create figure: 2 rows × (# N bins)
        # ---------------------------------------------

        cmap = mpl.cm.viridis
        norm = mpl.colors.Normalize(vmin=0, vmax=1)

        # Flatten axes for easier iteration
        axes_top = axes[0, :]
        axes_bot = axes[1, :]

        # ---------------------------------------------------------
        # Loop over each N-bin range
        # ---------------------------------------------------------
        for i in range(n_bins):
            n_low  = N_bin_edges[i]
            n_high = N_bin_edges[i+1]

            # Select rows that meet N-bin AND time criteria
            n_mask = (n_per_row >= n_low) & (n_per_row < n_high)
            final_mask = time_mask & n_mask
            rows = np.where(final_mask)[0]

            ax_top = axes_top[i]
            ax_bot = axes_bot[i]

            # Empty bin? Skip panel.
            if len(rows) == 0:
                ax_top.set_title(f"N ∈ [{n_low}, {n_high}) (no data)")
                ax_top.set_axis_off()
                ax_bot.set_axis_off()
                continue

            # Random subset of rows
            if len(rows) > n_rand_per_plot:
                rows = np.random.choice(rows, n_rand_per_plot, replace=False)

            # Plot each selected row
            for r in rows:
                # Color based on flight time
                c = cmap(norm(norm_time[r]))

                ax_top.plot(
                    bin_edges[:-1], 
                    size_distr[r, :], 
                    color=c, lw=1
                )

                ax_bot.plot(
                    bin_edges[:-1], 
                    mass_distr[r, :], 
                    color=c, lw=1
                )

            ax_top.set_title(f"N ∈ [{n_low}, {n_high})", fontsize=fs)
            ax_top.set_ylabel("Size Dist (cm⁻³)", fontsize=fs)
            ax_top.set_xscale("log")
            ax_top.set_yscale("log")

            ax_bot.set_ylabel("Mass Dist (ng m⁻³)", fontsize=fs)
            ax_bot.set_xlabel("Diameter (nm)", fontsize=fs)
            ax_bot.set_xscale("log")
            ax_bot.set_yscale("log")

        # Colorbar
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.02)
        if research_flight:
            cbar.set_label("Normalized Flight Time (Takeoff → Landing)")
        else:
            cbar.set_label("Normalized Row Index")

        # Save figure
        if save_folder:
            os.makedirs(save_folder, exist_ok=True)
            outname = os.path.join(save_folder, fname.replace(".h5", "_BHBL_compare.png"))
            fig.savefig(outname, dpi=300)
            print("  Saved:", outname)
        else:
            plt.show()

        plt.close(fig)
                   
def plot_time_series_mass_size_distr(hdf5_folder, png_save_folder, plot_info, 
                                     n_bins=100, n_particles = 5000, bc_density = 1.8e-6,
                                     target_files = None, exclude_files = None,
                                     just_plot_scat = False):
    fs2 = 12
    cmap = 'rainbow'
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    os.makedirs(png_save_folder, exist_ok=True)
    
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

        try:
            with h5py.File(hdf_file, 'r+') as hdf:
        
                for particle_type, type_info in plot_info.items():
                    if just_plot_scat and particle_type == 'incand_info':
                        continue
                    
                    out_png_folder = os.path.join(png_save_folder, type_info['png_folder'])
                    os.makedirs(out_png_folder, exist_ok=True)
                    fig = plt.figure(figsize=(30, 20))
                    fig.suptitle(f'RF{i+1:02d} {date_str} {type_info["fig title"]}', fontsize=14, fontweight='bold')
                    png_filename = f'{date_str}_{type_info["png file ending"]}'
                
                    png_output_path = os.path.join(out_png_folder, png_filename)
                    gs = GridSpec(type_info['n_rows'], type_info['n_cols'], figure=fig, left=0.05, right=0.95, wspace=0.5, hspace=0.5)
                    data_map = type_info['data map']
                    second_axis = type_info['second axis']
                    raw_diam_range = type_info['raw_diam_range']
                    raw_diam_bin_edges, _, _ = compute_bin_edges(raw_diam_range, type_info['raw_n_bins'])
                    lognorm_diam_bin_edges, _, _ = compute_bin_edges(type_info['lognorm_diam_range'], type_info['lognorm_n_bins'])
                    size_vmin = type_info['dNdlogDp_range'][0]
                    size_vmax = type_info['dNdlogDp_range'][1]                       
                    
                    for j, ch in enumerate(type_info['channels']):
                        data_to_plot = {}
                        time_start = hdf[f'{ch}_distr_Time_Start_N_{n_particles}_SPM'][:]
                        time_stop = hdf[f'{ch}_distr_Time_Stop_N_{n_particles}_SPM'][:]
                        data_to_plot['time_edges'] = np.append(time_start, time_stop[-1]) 
                         
                        for k, (key, hdf_key) in enumerate(data_map.items()):
                            data_to_plot['data'] = hdf[f'{ch}_{hdf_key}'][:]
                            data_to_plot['label'] = f'{ch} {hdf_key}'
                            col = k % 2

                            if col == 0: # k is even, this is for raw data:
                                data_to_plot['bin_edges'] = raw_diam_bin_edges
                            else: # k is odd, this is for lognorm data.
                                data_to_plot['bin_edges'] = lognorm_diam_bin_edges
                            
                            if k < 2: # This is for size
                                data_to_plot['vmin'] = size_vmin
                                data_to_plot['vmax'] = size_vmax
                                ax = fig.add_subplot(gs[j,col])
                            else: # This is for mass
                                data_to_plot['vmin'] = type_info['dMdlogDp_range'][0]
                                data_to_plot['vmax'] = type_info['dMdlogDp_range'][1]
                                ax = fig.add_subplot(gs[j+3,col])
                                
                            
                            tser = plot_mesh_grid_distribution(ax, data_to_plot, raw_diam_range, cmap=cmap,
                                                        second_axis=second_axis)
                    
                    plt.savefig(png_output_path,dpi=300)
                    plt.close(fig)
                    
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def plot_time_series_mass_size_distr_with_merge(hdf5_folder, merge_nc_folder, 
                                                png_save_folder, type_info,
                                                tkoff_land_info, 
                                                default_ranges, 
                                                n_bins=100, n_particles = 5000, 
                                                bc_density = 1.8e-6,
                                                target_files = None, 
                                                exclude_files = None):
    """
    Creates a 5x2 plot layout combining size/mass distributions (raw/lognorm),
    atmospheric time series from the matching .nc file, and SP2 distribution timing.
    """
    fs2 = 12
    cmap = 'rainbow'
    channel = type_info['channel']
    data_map = type_info['data map']    
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
        )
    
    total_files = len(hdf5_files)
    os.makedirs(png_save_folder, exist_ok=True)
    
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
        research_flight = False
        if date_str in tkoff_land_info['Date'].astype(str).values:
            research_flight = True
            flight_row = tkoff_land_info['Date'].astype(str).values == date_str
            tkoff_time = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
            land_time = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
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

        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                
                fig = plt.figure(figsize=(26, 22))
                fig.suptitle(
                    f'RF{i+1:02d} {date_str} Tkoff Land Filtered',
                    fontsize=16, fontweight='bold'
                )
                gs = GridSpec(5, 2, figure=fig, wspace=0.35, hspace=0.55)
                # --- Precompute bin edges ---
                raw_edges, _, _ = compute_bin_edges(type_info['raw_diam_range'],
                                                    type_info['raw_n_bins'])
                lognorm_edges, _, _ = compute_bin_edges(type_info['lognorm_diam_range'],
                                                        type_info['lognorm_n_bins'])

                # =====================================================================
                # ROW 1 — SIZE DISTRIBUTIONS (raw size / lognorm size)
                # =====================================================================
                for col, key in enumerate(["raw_size", "lognorm_size"]):
                    dataset_name = f"{channel}_{data_map[key]}"
                    ax = fig.add_subplot(gs[0, col])
    
                    data_all = hdf[dataset_name][:]
                    time_start_all = hdf[f"{channel}_distr_Time_Start_N_{n_particles}_SPM"][:]
                    time_stop_all  = hdf[f"{channel}_distr_Time_Stop_N_{n_particles}_SPM"][:]
                    time_edges_all = np.append(time_start_all, time_stop_all[-1])
                    
                    if research_flight:
                        print(f'Saying {hdf_file} is a research flight.')
                        time_mask = ((time_start_all > tkoff_time) & (time_stop_all < land_time))
                        data = data_all[time_mask]
                        time_edges = np.append(time_start_all[time_mask], time_stop_all[time_mask][-1])
                    else:
                        print(f'Saying {hdf_file} is NOT a research flight.')
                        data = data_all
                        time_edges = time_edges_all
    
                    data_to_plot = {
                        'data': data,
                        'time_edges': time_edges,
                        'bin_edges': raw_edges if "raw" in key else lognorm_edges,
                        'vmin': default_ranges['dNdlogDp_range'][0],
                        'vmax': default_ranges['dNdlogDp_range'][1],
                        'label': dataset_name
                    }
    
                    plot_mesh_grid_distribution(ax, data_to_plot,
                                                type_info['raw_diam_range'], cmap="rainbow",
                                                bc_density=bc_density, second_axis=True)
    
                    # ax.set_title(key.replace("_", " "), fontsize=12)
                    
                # =====================================================================
                # ROW 2 — MASS DISTRIBUTIONS (raw mass / lognorm mass)
                # =====================================================================
                for col, key in enumerate(["raw_mass", "lognorm_mass"]):
                    dataset_name = f"{channel}_{data_map[key]}"
                    ax = fig.add_subplot(gs[1, col])
    
                    data_all = hdf[dataset_name][:]
                    time_start_all = hdf[f"{channel}_distr_Time_Start_N_{n_particles}_SPM"][:]
                    time_stop_all  = hdf[f"{channel}_distr_Time_Stop_N_{n_particles}_SPM"][:]
                    time_edges_all = np.append(time_start_all, time_stop_all[-1])
                    
                    if research_flight:
                        print(f'Saying {hdf_file} is a research flight.')
                        time_mask = ((time_start_all > tkoff_time) & (time_stop_all < land_time))
                        data = data_all[time_mask]
                        time_edges = np.append(time_start_all[time_mask], time_stop_all[time_mask][-1])
                    else:
                        print(f'Saying {hdf_file} is NOT a research flight.')
                        data = data_all
                        time_edges = time_edges_all
    
                    data_to_plot = {
                        'data': data,
                        'time_edges': time_edges,
                        'bin_edges': raw_edges if "raw" in key else lognorm_edges,
                        'vmin': default_ranges['dMdlogDp_range'][0],
                        'vmax': default_ranges['dMdlogDp_range'][1],
                        'label': dataset_name
                    }
    
                    plot_mesh_grid_distribution(ax, data_to_plot,
                                                type_info['raw_diam_range'], cmap="rainbow",
                                                bc_density=bc_density, second_axis=True)
    
                    # ax.set_title(key.replace("_", " "), fontsize=12)
                    
                # =====================================================================
                # ROW 3 — (LEFT) Altitude + CO    (RIGHT) SP2 number counts
                # =====================================================================
                # ---- Altitude + CO ----
                ax_alt = fig.add_subplot(gs[2, 0])
    
                if nc_file is not None:
                    ds = xr.open_dataset(nc_file)
    
                    time_sec = ds['Time_Start'].values
    
                    ALT = ds['GPS_Altitude_BENNETT']
                    CO_ppb = ds['CO_ppm_DISKIN'] * 1000
    
                    ax_alt.plot(time_sec, ALT, color='black', label="Altitude")
                    ax_alt.set_ylabel("Altitude (m)", fontsize=12)
    
                    ax_alt_r = ax_alt.twinx()
                    ax_alt_r.plot(time_sec, CO_ppb, color='red', label="CO (ppb)")
                    ax_alt_r.set_ylabel("CO (ppb)", color='red', fontsize=12)
                    ax_alt_r.tick_params(axis='y', colors='red')
                    ax_alt_r.set_ylim(default_ranges['co'])
                    ax_alt_r.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
                    # ax_alt.set_title("Altitude and CO")
    
                # ---- dt and N_per_row ---- Moving this to fourth row, first column
                ax_dt = fig.add_subplot(gs[3, 0])
                
                time_start_all = hdf[f"{channel}_distr_Time_Start_N_{n_particles}_SPM"][:]
                time_stop_all  = hdf[f"{channel}_distr_Time_Stop_N_{n_particles}_SPM"][:]
                n_per_distr_all  = hdf[f"{channel}_BC_N_{n_particles}_per_row"][:]
                dt_all = np.full(len(time_start_all), np.nan)
                
                if research_flight:
                    print(f'Saying {hdf_file} is a research flight.')
                    time_mask = ((time_start_all > tkoff_time) & (time_stop_all < land_time))
                    time_mid = (time_start_all[time_mask] + time_stop_all[time_mask]) / 2                     
                    dt = time_stop_all[time_mask] - time_start_all[time_mask]
                    n_per_distr = n_per_distr_all[time_mask]
                    # to save to the hdf:
                    dt_all[time_mask] = dt
                else:
                    print(f'Saying {hdf_file} is NOT a research flight.')
                    time_mid = (time_start_all + time_stop_all) / 2
                    dt         = time_stop_all - time_start_all
                    n_per_distr = n_per_distr_all 
                    # To save to the hdf:
                    dt_all = dt
                
                dt_clipped = np.clip(dt, default_ranges['dt'][0], default_ranges['dt'][1])
                n_distr = len(time_mid)
                
                # === Save dt for this channel if not already saved ===
                dt_name = f"{channel}_BC_distr_dt"
                if dt_name in hdf:
                    del hdf[dt_name]  # overwrite safely
                hdf.create_dataset(dt_name, data=dt_all)
                
                
                n_per_distr_clipped = np.clip(n_per_distr, default_ranges['n_per_distr'][0],
                                              default_ranges['n_per_distr'][1])
                
                median_dt = np.nanmedian(dt) if len(dt) > 0 else np.nan
                median_N  = np.nanmedian(n_per_distr) if len(n_per_distr) > 0 else np.nan
    
                ax_dt.scatter(time_mid, dt_clipped, color='black', s=20)
                ax_dt.plot(time_mid, dt_clipped, color='black')
                
                # Red median dt line (left axis)
                ax_dt.axhline(median_dt, color='red', linestyle='--', linewidth=2)                
                ax_dt.text(
                    0.02, 0.85,
                    f"median dt = {median_dt:.2f} s",
                    transform=ax_dt.transAxes,
                    fontsize=12,
                    color='red',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='red')
                )                
                ax_dt.set_ylabel("Time per distr (s)", fontsize=12)
                ax_dt.set_ylim(default_ranges['dt'])
    
                ax_dt_r = ax_dt.twinx()
                ax_dt_r.plot(time_mid, n_per_distr_clipped, color='blue')
                # Blue median N line (right axis)
                ax_dt_r.axhline(median_N, color='blue', linestyle='--', linewidth=2)                
                ax_dt_r.text(
                    0.5, 0.85,
                    f"median N = {median_N:.0f}",
                    transform=ax_dt_r.transAxes,
                    fontsize=12,
                    color='blue',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='blue')
                )
                ax_dt_r.text(
                    0.8, 0.85,
                    f'N distr : {n_distr:0d}',
                    transform=ax_dt_r.transAxes,
                    fontsize=12,
                    color='black',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='black')
                    )
                ax_dt_r.tick_params(axis='y', colors='blue')
                ax_dt_r.set_ylabel("N incand per distr", color='blue')
                ax_dt_r.set_ylim(default_ranges['n_per_distr'])
                ax_dt_r.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
                # ax_dt.set_title("Distribution timing and N_per_distr")
        
                # =====================================================================
                # ROW 4 — (RIGHT) CN / CN_nonvol / ratio    (LEFT) Putting per distribution information, moved SP2 number information to third row.
                # =====================================================================
                if nc_file is not None:
                    ds = xr.open_dataset(nc_file)
    
                    time_sec = ds['Time_Start'].values
                    
                    # ---- BHBL / SHSL panel ----
                    ax_bs = fig.add_subplot(gs[2, 1])
    
                    BHBL = ds['BHBL_BCNumbConc_STP']
                    SHSL = ds['SHSL_ScatNumbConc_STP']
                    ratio_BHBL_SHSL = BHBL / SHSL
                    ratio_BHBL_SHSL = xr.where((ratio_BHBL_SHSL > 0) & np.isfinite(ratio_BHBL_SHSL), ratio_BHBL_SHSL, np.nan)
                    smoothed_BHBL = stm_plot.nan_gaussian_filter1d(BHBL.values, sigma=5)
                    smoothed_SHSL = stm_plot.nan_gaussian_filter1d(SHSL.values, sigma=5)
                    smoothed_ratio_BHBL_SHSL = stm_plot.nan_gaussian_filter1d(ratio_BHBL_SHSL.values, sigma=5)
    
                    ax_bs.plot(time_sec, smoothed_BHBL, label='Incand', color='orange')
                    ax_bs.plot(time_sec, smoothed_SHSL, label='Pure scat', color='skyblue')
                    ax_bs.set_ylabel("cm$^{-3}$")
                    ax_bs.legend(loc='upper left')
                    ax_bs.set_ylim(default_ranges['shsl'])
    
                    ax_bs_r = ax_bs.twinx()
                    ax_bs_r.plot(time_sec, smoothed_ratio_BHBL_SHSL, color='purple')
                    ax_bs_r.set_ylabel("BHBL : SHSL", color='purple')
                    ax_bs_r.tick_params(axis='y', colors='purple')
                    ax_bs_r.set_ylim(default_ranges['ratio_bhbl_shsl'])
                    ax_bs_r.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
                    # ax_bs.set_title("BHBL, SHSL and ratio")
                    # ---- CN panel ----
                    ax_cn = fig.add_subplot(gs[3, 1])
    
                    CN = ds['CNgt10nm_ZIEMBA']
                    CN_nonvol = ds['CNgt10nm_nonvol_ZIEMBA']
                    ratio_CN_nonvol = CN_nonvol / CN
                    ratio_CN_nonvol = xr.where((ratio_CN_nonvol > 0) & np.isfinite(ratio_CN_nonvol), ratio_CN_nonvol, np.nan)
    
                    ax_cn.plot(time_sec, CN, label='CN', color='blue')
                    ax_cn.plot(time_sec, CN_nonvol, label='CN_nonvol', color='red')
                    ax_cn.set_ylabel("cm$^{-3}$")
                    ax_cn.legend(loc='upper left')
                    ax_cn.set_ylim(default_ranges['cn'])
    
                    ax_cn_r = ax_cn.twinx()
                    ax_cn_r.plot(time_sec, ratio_CN_nonvol, color='xkcd:neon green', label='ratio')
                    ax_cn_r.set_ylabel("nonvol : CN", color='black')
                    ax_cn_r.tick_params(axis='y', colors='black')
                    ax_cn_r.set_ylim(default_ranges['ratio_CN_nonvol'])
                    ax_cn_r.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
                    # ax_cn.set_title("CN, CN_nonvol and ratio")
                    
                 # =====================================================================
                # ROW 5 — (LEFT) AMS stacked   (RIGHT) PRATT stacked
                # =====================================================================
                if nc_file is not None:
                    ds = xr.open_dataset(nc_file)
                    time_sec = ds['Time_Start'].values
    
                    # ---- AMS ----
                    ax_ams = fig.add_subplot(gs[4, 0])
    
                    AMS_Org = ds['Org_AMS_STP_ZIEMBA']
                    AMS_SO4 = ds['SO4_AMS_STP_ZIEMBA']
                    AMS_NO3 = ds['NO3_AMS_STP_ZIEMBA']
                    AMS_NH4 = ds['NH4_AMS_STP_ZIEMBA']
                    AMS_Chl = ds['Chl_AMS_STP_ZIEMBA']
    
                    ax_ams.stackplot(time_sec,
                                     AMS_Org, AMS_SO4, AMS_NO3, AMS_NH4, AMS_Chl,
                                     labels=['Org', 'SO4', 'NO3', 'NH4', 'Chl'],
                                     colors=['green', 'red', 'blue', 'orange', 'pink'])
                    ax_ams.set_ylabel("µg/m³")
                    ax_ams.legend(loc='upper right')
                    ax_ams.set_ylim(default_ranges['total_ams_mass'])
                    ax_ams.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
                    # ax_ams.set_title("AMS mass concentrations")
    
                    # ---- PRATT ----
                    ax_pratt = fig.add_subplot(gs[4, 1])
    
                    species = [
                        ds['NumFrac_AgedSmoke_PRATT'].values,
                        ds['NumFrac_Dust_PRATT'].values,
                        ds['NumFrac_Other_PRATT'].values,
                        ds['NumFrac_SeaSalt_PRATT'].values,
                        ds['NumFrac_Soot_PRATT'].values,
                        ds['NumFrac_SulfuricAcid_PRATT'].values,
                    ]
                    
                    # Replace NaNs with 0 so stackplot will draw them
                    species_no_nan = [np.nan_to_num(s, nan=0.0) for s in species]
                    
                    stack_data = np.stack(species_no_nan)
                    
                    # Column sums using original NaN-aware sum
                    stack_data_sum = np.nansum(species, axis=0)
                    
                    # Avoid division by zero
                    safe_sum = np.where(stack_data_sum == 0, 1, stack_data_sum)
                    
                    # Normalize
                    stack_data_norm = stack_data / safe_sum
                    
                    ax_pratt.stackplot(
                        time_sec,
                        *stack_data_norm,
                        labels=['Smoke', 'Dust', 'Other', 'SeaSalt', 'Soot', 'H2SO4'],
                        colors=['orange', 'brown', 'gray', 'blue', 'black', 'red']
                    )
                    
                    ax_pratt.set_ylabel("Number fraction")
                    ax_pratt.legend(loc='upper right')
                    ax_pratt.set_ylim(default_ranges['ATOF num frac'])
                    ax_pratt.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
                    # ax_pratt.set_title("PRATT number fractions")
                    
                # === LINK ALL X-AXES ACROSS THE ENTIRE FIGURE ===
                # Determine the overall time range
                global_time_min = None
                global_time_max = None
                
                # time_sec exists if nc_file was found
                if nc_file is not None:
                    global_time_min = float(np.nanmin(time_sec))
                    global_time_max = float(np.nanmax(time_sec))
                
                # Also include the SP2 distribution times
                global_time_min = (
                    float(min(global_time_min, np.nanmin(time_mid)))
                    if global_time_min is not None else float(np.nanmin(time_mid))
                )
                global_time_max = (
                    float(max(global_time_max, np.nanmax(time_mid)))
                    if global_time_max is not None else float(np.nanmax(time_mid))
                )
                
                # Apply to all axes in the figure
                for ax in fig.axes:
                    try:
                        ax.set_xlim(global_time_min, global_time_max)
                    except:
                        pass
    
                # =====================================================================
                # Save figure
                # =====================================================================
                png_path = os.path.join(
                    png_save_folder,
                    f"{date_str}_{type_info['png file ending']}"
                )
                plt.savefig(png_path, dpi=300)
                plt.close(fig)
    
                print(f"✅ Saved: {png_path}")
                    
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            break
            
def plot_mesh_grid_distribution(ax, data_to_plot, diam_range, cmap, bc_density=1.8e-6, fs=12, second_axis=False):
    time_edges = data_to_plot['time_edges']
    bin_edges = data_to_plot['bin_edges']
    data = data_to_plot['data']
    vmin = data_to_plot['vmin']
    vmax = data_to_plot['vmax']
    label = data_to_plot['label']
    
    tser = ax.pcolormesh(time_edges, bin_edges, data.T,
                  cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    ax.text(0.05, 0.95, label, transform=ax.transAxes,
        fontsize=fs, fontweight='bold', va='top', ha='left')
    ax.set_yscale('log')
    ax.set_ylim(diam_range)
    ax.set_ylabel('D$_p$ (nm)')
    
    if second_axis: # Add secondary y-axis for BC mass        
        secax = ax.secondary_yaxis(
            "right", 
            functions=(lambda d: bc_diam_to_mass(d, bc_density), 
                       lambda m: bc_mass_to_diam(m, bc_density))
        )
        secax.set_ylabel("BC mass (fg)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
    return tser
            
def plot_size_mass_mode_time_series(
    png_save_folder, date_str, plot_info, n_particles, bc_density=1.8e-6):
    xlim_popup = (65, 525)
    
    time_centers = plot_info['time_centers']
    
    raw_size_distr = plot_info['bhbl_size_distr']
    raw_mass_distr = plot_info['bhbl_mass_distr']    
    lognorm_size_distr = plot_info['bhbl_lognorm_size_distr']
    lognorm_mass_distr = plot_info['bhbl_lognorm_mass_distr']
    lognorm_bin_centers = plot_info['bhbl_lognorm_bin_centers']
    
    smoothed_raw_size_distr = plot_info['bhbl_smoothed_raw_size_distr']
    smoothed_raw_mass_distr = plot_info['bhbl_smoothed_raw_mass_distr']
    
    raw_size_smoothed_max = plot_info['bhbl_raw_size_smoothed_max']
    raw_mass_smoothed_max = plot_info['bhbl_raw_mass_smoothed_max'] 
    raw_size_centroid = plot_info['bhbl_raw_size_centroid']
    raw_mass_centroid = plot_info['bhbl_raw_mass_centroid']
    lognorm_size_modes = plot_info['bhbl_lognorm_size_modes']
    lognorm_mass_modes = plot_info['bhbl_lognorm_mass_modes'] 
    
    raw_bin_centers = plot_info['bhbl_raw_bin_centers']
    size_y_range = plot_info['raw_size_y_range']
    mass_y_range = plot_info['raw_mass_y_range']
    
    N_per_distr = plot_info['bhbl_BC_N_per_row']

    fs = 12
    fs2 = 14
    fig = plt.figure(figsize=(30, 20))
    fig.suptitle(f'{date_str} N = {n_particles:0d}', fontsize=14, fontweight='bold')
    png_filename = f'{date_str}_N_{n_particles:0d}_size_mass_modes.png'
    os.makedirs(png_save_folder, exist_ok=True)
    png_output_path = os.path.join(png_save_folder, png_filename)
    gs = GridSpec(2, 1, figure=fig, left=0.05, right=0.95, wspace=0.5, hspace=0.5)
    
    ax = fig.add_subplot(gs[0,0])
    sc1 = ax.scatter(time_centers, raw_size_smoothed_max, color='red', marker='o', alpha=1, picker=True, label='raw smoothed max')
    sc2 = ax.scatter(time_centers, raw_size_centroid, color='blue', marker='^', alpha=1, picker=True, label='raw centroid')
    sc3 = ax.scatter(time_centers, lognorm_size_modes, color='black', marker='s', alpha=1, picker=True, label='lognorm')
    
    if plot_info['research_flight']:
        ax.axvline(plot_info['tkoff_time'], linestyle='--', color='black')
        ax.axvline(plot_info['land_time'], linestyle='--', color='black')
    
    ax.text(0.05, 0.95, f"bhbl size modes\nN = {N_per_distr[0]:.0f}", transform=ax.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    ax.set_ylim(size_y_range)
    ax.set_ylabel('D$_p$ (nm)')
    ax.set_xlabel('Time')
    ax.legend()
    # Add secondary y-axis for BC mass
    secax = ax.secondary_yaxis(
        "right", 
        functions=(lambda d: bc_diam_to_mass(d, bc_density), 
                   lambda m: bc_mass_to_diam(m, bc_density))
    )
    secax.set_ylabel("BC mass (fg)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
    ax2 = fig.add_subplot(gs[1,0])
    sc4 = ax2.scatter(time_centers, raw_mass_smoothed_max, color='red', marker='o', alpha=1, picker=True, label='raw smoothed max')
    sc5 = ax2.scatter(time_centers, raw_mass_centroid, color='blue', marker='^', alpha=1, picker=True, label='raw centroid')
    sc6 = ax2.scatter(time_centers, lognorm_mass_modes, color='black', marker='s', alpha=1, picker=True, label='lognorm')
    
    if plot_info['research_flight']:
        ax2.axvline(plot_info['tkoff_time'], linestyle='--', color='black')
        ax2.axvline(plot_info['land_time'], linestyle='--', color='black')
        
    ax2.text(0.05, 0.95, f"bhbl mass modes", transform=ax2.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    ax2.set_ylim(mass_y_range)
    ax2.set_ylabel('D$_p$ (nm)')
    ax2.set_xlabel('Time')
    ax2.legend()
    # Add secondary y-axis for BC mass
    secax2 = ax2.secondary_yaxis(
        "right", 
        functions=(lambda d: bc_diam_to_mass(d, bc_density), 
                   lambda m: bc_mass_to_diam(m, bc_density))
    )
    secax2.set_ylabel("BC mass (fg)")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(seconds_to_hhmm))
    
    # Event handler
    def on_pick(event):
        print('Click detected!')
        artist = event.artist
        ind = event.ind[0]  # index of clicked point
        t = time_centers[ind]
        
        # Decide which distribution to plot based on which scatter was clicked
        if artist in [sc1, sc2, sc3] or artist in [sc4, sc5, sc6]:  # raw
            event_raw_size_distr = raw_size_distr[ind, :]
            event_raw_mass_distr = raw_mass_distr[ind, :]
            
            event_smoothed_raw_size_distr = smoothed_raw_size_distr[ind, :]
            event_smoothed_raw_mass_distr = smoothed_raw_mass_distr[ind, :]
            
            raw_size_smoothed_max_val = raw_size_smoothed_max[ind]
            raw_mass_smoothed_max_val = raw_mass_smoothed_max[ind]
            
            raw_size_centroid_val = raw_size_centroid[ind]
            raw_mass_centroid_val = raw_mass_centroid[ind]

            event_lognorm_size_distr = lognorm_size_distr[ind, :]
            event_lognorm_mass_distr = lognorm_mass_distr[ind, :]
            lognorm_size_mode_val = lognorm_size_modes[ind]
            lognorm_mass_mode_val = lognorm_mass_modes[ind]
            N_per_distr_val = N_per_distr[ind]
            print('Successfully gathered all values. Moving on to plotting')
        else:
            return  # clicked something else
        
        fig2, axs = plt.subplots(2,2, figsize=(10,16))
        axs = axs.flatten()
        
        distrs_to_plot = [event_raw_size_distr, event_lognorm_size_distr, event_raw_mass_distr, event_lognorm_mass_distr]
        modes_to_plot = [raw_size_smoothed_max_val, lognorm_size_mode_val, raw_mass_smoothed_max_val, lognorm_mass_mode_val]
        labels = ['Raw size smoothed max:', 'Lognorm size mode:', 'Raw mass smoothed max:', 'Lognorm mass mode:']
        
        for i, (ax, distr, mode, label) in enumerate(zip(axs, distrs_to_plot, modes_to_plot, labels)):
            if i % 2 == 0:
                x_vals = raw_bin_centers
            elif i % 2 == 1:
                x_vals = lognorm_bin_centers
                
            if i < 2:
                ylabel = "dN/dlogDp (cm$^{-3}$)"
                title = f"Size distribution at t={seconds_to_hhmm_single(t)}"
            elif i > 1:
                ylabel = "dM/dlogDp (ng m$^{-3}$)"
                title = f"Mass distribution at t={seconds_to_hhmm_single(t)}"
                
            ax.plot(x_vals, distr, marker='o')
            if i == 0:
                ax.axvline(raw_size_centroid_val, linestyle='--', color='blue', label='centroid')
                ax.plot(x_vals, event_smoothed_raw_size_distr, marker="s")
                ax.text(0.95, 0.8, f"Centroid: {raw_size_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
            if i == 2:
                ax.axvline(raw_mass_centroid_val, linestyle='--', color='blue', label='centroid')
                ax.plot(x_vals, event_smoothed_raw_mass_distr, marker="s")
                ax.text(0.95, 0.8, f"Centroid: {raw_mass_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
            
            ax.axvline(mode, linestyle='--', color='black', label=label)
            ax.set_xscale('log')
            ax.set_xlim(xlim_popup)
            ax.set_xlabel("D$_p$ (nm)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.text(0.95, 0.95, f"N = {N_per_distr_val}\n{label} {mode:.2f} nm", transform=ax.transAxes,
                fontsize=fs, fontweight='bold', va='top', ha='right')
            ax.legend(loc='center right')
    
        plt.tight_layout()
        plt.show()

    fig.canvas.mpl_connect("pick_event", on_pick)        
    
    print(f'Now saving figure for {date_str}')
    plt.savefig(png_output_path,dpi=300)
    plt.show() 
               
# %% Preliminary adjustments and additions to particle-by-particle files:
    
def convert_netcdf_to_hdf(netcdf_folder, hdf_folder):
    os.makedirs(hdf_folder, exist_ok=True)
    
    for i, nc_file in enumerate(os.listdir(netcdf_folder)):
        if nc_file.endswith(".nc"):
            print(f"Copying {nc_file}.")
            nc_path = os.path.join(netcdf_folder, nc_file)
            hdf_path = os.path.join(hdf_folder, nc_file.replace(".nc", ".h5"))
            
            shutil.copy2(nc_path, hdf_path)  # fast binary copy
            print(f"Finished copying {nc_file}.")

def add_classification_saturation_valid_to_hdf_files(hdf_folder, settings_dict, saturation_pkht):
    incand_bit_vals = 2 | 8
    
    hdf_files = sorted(
        [os.path.join(hdf_folder, f) for f in os.listdir(hdf_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf_files)
    target_files = ['20250919']  # Only process these
    
    for i, hdf_file in enumerate(hdf_files):
        # ✅ Skip files that do NOT contain any of the target substrings
        if not any(tag in hdf_file for tag in target_files):
            print(f"⏭️ Skipping {hdf_file} — not in target list.")
            continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        pkht_dict = {}
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                pkht_dict = {ch: hdf[f'PkHt_{ch}'][:] for ch in settings_dict.keys()}
                
        except Exception as e:
            print(f"⚠️ Skipping {hdf_file} due to error: {e}")
            continue
        
        try:            
            n_particles = pkht_dict['ch0'].shape[0]
            
            classification_L = np.zeros(n_particles,dtype=np.uint16)  
            classification_H = np.zeros(n_particles,dtype=np.uint16)        
            saturation = np.zeros(n_particles,dtype=np.uint16)
            
            valid_class_low_threshold = {}
            valid_class_high_threshold = {}
            
            for ch, info in settings_dict.items():
                print(f'Starting {ch}')
                this_saturation_pkht = 31000 if ch in ['ch3', 'ch7'] else saturation_pkht
                
                bit_value = info['bit_position']
                lower_threshold = info['Lower']
                higher_threshold = info['Higher']
                
                print(f'Using {this_saturation_pkht} for {ch}, bit is {bit_value}')
                print(f'for {ch}, lower_threshold is {lower_threshold} and higher_threshold is {higher_threshold}')
                
                mask_L = pkht_dict[ch] >= lower_threshold
                mask_H = pkht_dict[ch] >= higher_threshold
                mask_saturation = pkht_dict[ch] > this_saturation_pkht
                print(f'{np.sum(mask_saturation)} saturated particles for {ch}')
                
                classification_L[mask_L] |= bit_value
                classification_H[mask_H] |= bit_value
                saturation[mask_saturation] |= bit_value
                
                valid_class_low_threshold[ch] = (
                    ((classification_L & bit_value) > 0) & 
                    ((saturation & bit_value) == 0) # checks this channel for passing lower threshold and NOT being saturated.
                    )
                valid_class_high_threshold[ch] = (
                    ((classification_H & bit_value) > 0) & 
                    ((saturation & bit_value) == 0) # checks this channel for passing higher threshold and NOT being saturated.
                    )
                
            purely_scattering_mask = (
                (valid_class_high_threshold['ch0'] | valid_class_high_threshold['ch4']) & # Checks that either ch0 or ch4 has their bit set but that they are not saturated.
                ((classification_L & incand_bit_vals) == 0) # checking that neither ch1 or ch5 have their bits set for valid peak heights.
            )
            
            valid_incand_mask = (
                (valid_class_high_threshold['ch1'] | valid_class_high_threshold['ch5']) # checks if either ch1 and ch5 have valid peak heights and that they are respectively not saturated.
                )
            
            incand_scat_mask = (
                (valid_class_high_threshold['ch1'] | valid_class_high_threshold['ch5']) & # checks that at least one incandescent and one scattering channel are set, and that for the one that is set, that it is not also saturated.
                (valid_class_high_threshold['ch0'] | valid_class_high_threshold['ch4'])
            )
            
            # List of new arrays to create
            arrays_to_add = {
                "Classification_Lower_Threshold": classification_L,
                "Classification_Higher_Threshold": classification_H,
                "Saturation": saturation, 
                "Purely_Scat_Mask_1True": purely_scattering_mask.astype(np.uint16),
                "Valid_Incand_Mask_1True": valid_incand_mask.astype(np.uint16), 
                "Incand_Scat_Mask_1True": incand_scat_mask.astype(np.uint16)
            }
            
            BC_proc.write_hdf5_dataset(hdf_file, arrays_to_add.keys(), arrays_to_add.values(), group_name=None)
            
            print("✅ Saved classifications to:", hdf_file)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def find_hk_file(hdf_filename, hk_hdf_folder):
    # Extract YYYYMMDD from hdf filename
    match = re.search(r'(\d{8})', hdf_filename)
    if not match:
        return None
    date_str = match.group(1)
    hk_candidates = glob.glob(os.path.join(hk_hdf_folder, f"{date_str}*.h5"))
    return hk_candidates[0] if hk_candidates else None

def correct_cvi_iso_flag_short_sequences(excel_filepath, 
                                         merge_nc_folder, 
                                         output_nc_folder,
                                         flag_name = 'InletFlag_LARGE',
                                         corrected_flag_name = 'InletFlag_LARGE_ELECorrected'
                                         ):
    """
    Apply suggested inlet-flag changes to NetCDF files based on an Excel table
    of short-sequence corrections.

    Parameters
    ----------
    excel_file : str
        Path to the Excel file containing corrections.
    merge_nc_folder : str
        Folder containing the original NetCDF files.
    output_nc_folder : str
        Folder where corrected NetCDF copies will be saved.
    flag_name : str
        Name of the inlet flag variable inside the NetCDF.
    """

    # Load Excel corrections
    df = pd.read_excel(excel_filepath, sheet_name = 'All')

    # Ensure output folder exists
    os.makedirs(output_nc_folder, exist_ok=True)

    # Group by flight group (RF01, RF04, ...)
    grouped = df.groupby("Group")

    for group_name, table in grouped:
        print(f"\n=== Processing {group_name} ===")

        # Each group has a date string used in NC file name
        date_str = str(table["Date String"].iloc[0])

        # Find the matching NetCDF file
        nc_candidates = [
            f for f in os.listdir(merge_nc_folder)
            if date_str in f and f.endswith(".nc")
        ]

        if len(nc_candidates) == 0:
            print(f"⚠️ No NC file found for date {date_str}")
            continue

        nc_file = os.path.join(merge_nc_folder, nc_candidates[0])
        print(f"  → Matched NetCDF: {nc_file}")

        # Load dataset
        ds = xr.open_dataset(nc_file)

        # Extract flag + times
        time_arr = np.floor(ds["Time_Start"].values).astype(int)
        orig_flag = ds[flag_name].values.astype(float)  # float for NaN support

        # Make a working copy of flag
        corrected_flag = orig_flag.copy()

        # Apply each correction row
        for _, row in table.iterrows():

            suggested = row["Suggested Change"]
            num_values = row["Number of Values"]

            # Skip blank suggested changes
            if pd.isna(suggested):
                continue

            start_time = int(row["Time_at_Start"])

            # Find row indices in Time_Start
            idx_start = np.where(time_arr == start_time)[0]
            if len(idx_start) == 0:
                print(f"   ⚠️ Time {start_time} not found — skipping")
                continue

            start_idx = idx_start[0]
            stop_idx = start_idx + num_values

            print(f"   Applying change: time {start_time} → flag={suggested} "
                  f"({num_values} rows)")

            corrected_flag[start_idx : stop_idx] = suggested

        # Save a COPY (so we don’t overwrite originals)
        ds_corrected = ds.copy()
        ds_corrected[corrected_flag_name] = (('time',), corrected_flag)
        # Save output file
        output_path = os.path.join(output_nc_folder, os.path.basename(nc_file))
        ds_corrected.to_netcdf(output_path)

        print(f"  ✔ Saved corrected file → {output_path}")

    print("\nAll corrections applied.")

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
            sp2_times = np.floor(hdf['TimeWave'][:])

            # initialize mask array (float so NaN allowed)
            flag = np.full(len(sp2_times), np.nan)

            # elementwise membership tests
            cvi_mask = np.isin(sp2_times, cvi_times)
            iso_mask = np.isin(sp2_times, iso_times)

            flag[cvi_mask] = 1
            flag[iso_mask] = 0

            # save to hdf5
            if 'InletFlag_SP2_particle' in hdf:
                del hdf['InletFlag_SP2_particle']

            hdf.create_dataset('InletFlag_SP2_particle', data=flag)

            print(f"Saved inlet flag for {hdf_file}")
            
def add_flight_variables_ea_particle(hdf5_folder, merge_nc_folder,
                                     flight_varnames,
                                     target_files = None, 
                                     exclude_files = None):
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
        # Find matching NC file
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        if len(matching_nc) == 0:
            print(f"⚠️ No .nc file for {date_str}, skipping.")
            continue

        nc_file = matching_nc[0]
        print(f"🔗 Using NC file: {nc_file}")

        # --- Load NC data ---
        ds = xr.open_dataset(nc_file)
        nc_time = np.floor(ds["Time_Start"].values).astype(np.int64)

        # Create dictionary of variable → np.array values
        nc_var_arrays = {}
        for var in flight_varnames:
            if var not in ds.variables:
                print(f"⚠️ Variable {var} missing in NC file — skipping.")
                continue
            nc_var_arrays[var] = ds[var].values
        
        # Unique NC timestamps → indices
        # unique_times is sorted ascending
        unique_times, first_index = np.unique(nc_time, return_index=True)
        # first_index gives the index in the original array for each unique time
        
        # --- Load SP2 particle timestamps ---
        with h5py.File(hdf_file, 'r+') as hdf:

            # SP2 particle timestamps (already seconds)
            sp2_times = np.floor(hdf['TimeWave'][:]).astype(np.int64)
            n_particles = len(sp2_times)

            # Ensure group exists
            if "Flight_Variables" in hdf:
                del hdf["Flight_Variables"]
            g = hdf.create_group("Flight_Variables")
            
            # --- Vectorized matching ---
            # Find for each particle the matching NC index, or -1 if not found
            match_idx = np.searchsorted(unique_times, sp2_times)
            
            # FIRST: build a safe mask so we never index out of bounds
            in_bounds = match_idx < len(unique_times)
            
            # only compare values where in-bounds
            valid_mask = np.zeros(len(sp2_times), dtype=bool)
            valid_mask[in_bounds] = (unique_times[match_idx[in_bounds]] == sp2_times[in_bounds])

            # Convert match_idx → original NC index
            particle_nc_index = np.full(len(sp2_times), -1, dtype=np.int64)
            particle_nc_index[valid_mask] = first_index[match_idx[valid_mask]]
            
            g.create_dataset('Merge_File_Index', data=particle_nc_index, dtype='int64')

            # --- Assign all variables fast ---
            for var, nc_array in nc_var_arrays.items():
                out = np.full(n_particles, np.nan)

                # Only assign where we have valid timestamps
                good = particle_nc_index >= 0
                out[good] = nc_array[particle_nc_index[good]]

                g.create_dataset(var, data=out)
                print(f"   ✔ Saved {var}")
                
        print(f"✅ Done for {hdf_file}")

def add_sample_vol_ea_second_to_hk_STP_convert_hdf(hk_folder, hdf_output_folder, std_p_mbar = 1013.25, std_temp_K = 273.15):
    os.makedirs(hdf_output_folder, exist_ok=True)
    hk_files = sorted(
        [os.path.join(hk_folder, f) for f in os.listdir(hk_folder) if f.endswith(".hk")]
        )
    total_files = len(hk_files)
    target_files = ['21360201']  # Only process these

    for i, hk_file in enumerate(hk_files):
        # ✅ Skip files that do NOT contain any of the target substrings
        if not any(tag in hk_file for tag in target_files):
            print(f"⏭️ Skipping {hk_file} — not in target list.")
            continue
        print(f'Processing {i+1}/{total_files} : {hk_file}')
        
        # Output path
        base_name = os.path.splitext(os.path.basename(hk_file))[0]
        h5_path = os.path.join(hdf_output_folder, base_name + ".h5")
        
        hk_data = pysp2.io.read_hk_file(hk_file)
        sample_flow_lfe_ccm_amb = hk_data['Sample Flow LFE'].values.astype(np.float32)
        chamb_temp_c = hk_data['Chamber Temp'].values.astype(np.float32)
        chamb_p_mbar = hk_data['Chamber Pressure'].values.astype(np.float32)
        
        chamb_temp_K = chamb_temp_c + 273.15 # Convert from C to K
        factor_v_amb_to_v_std = ((std_temp_K*chamb_p_mbar)/(std_p_mbar * chamb_temp_K)).astype(np.float32)
        sample_flow_lfe_ccm_std = (sample_flow_lfe_ccm_amb * factor_v_amb_to_v_std).astype(np.float32)
        sample_flow_lfe_ccs_std = (sample_flow_lfe_ccm_std/60).astype(np.float32) # Convert from cm3/min to cm3/s
        sample_vol_cc_std = (sample_flow_lfe_ccs_std*1).astype(np.float32) # Volume = Flow Rate × Time Interval (1 sec)
        
        dataset_info = {
            "CorrVambVstd": (factor_v_amb_to_v_std, "ratio"),
            "Sample_FlowLFE_Amb_ccs": (sample_flow_lfe_ccm_amb/60, "cm^3/s"),
            "Sample_FlowLFE_STD_ccs": (sample_flow_lfe_ccs_std, "cm^3/s"),
            "Sample_Vol_STD_cm3": (sample_vol_cc_std, "cm^3"),
        }

        new_vars = {
            name: xr.DataArray(
                values,
                dims=["sample"],
                attrs={"units": unit}
            )
            for name, (values, unit) in dataset_info.items()
        }
        hk_data_out = hk_data.assign(new_vars)
        
        if "units" in hk_data_out["time"].attrs:
            del hk_data_out["time"].attrs["units"]


        hk_data_out.attrs["Std_P_mbar"] = std_p_mbar
        hk_data_out.attrs["Std_Temp_K"] = std_temp_K
        hk_data_out.to_netcdf(h5_path, engine="h5netcdf", format="NETCDF4")
        
        print(f"Saved HDF5: {h5_path}")
            
def calc_BC_diam_mass_opt_diam_IGOR_METHOD_NOT_USED(hdf5_folder, settings_dict, scat_optdiam_df):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    target_files = ['20250829', '20250909', '21360201']  # Only process these
    
    for i, hdf_file in enumerate(hdf5_files):
        # ✅ Skip files that do NOT contain any of the target substrings
        if not any(tag in hdf_file for tag in target_files):
            print(f"⏭️ Skipping {hdf_file} — not in target list.")
            continue

        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        
        with h5py.File(hdf_file, 'r+') as hdf:
            purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:]
            valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:]
            pkht_dict = {ch: hdf[f'PkHt_{ch}'][:] for ch in settings_dict.keys()}
            
            purely_scat_mask = purely_scat_mask.astype(bool)
            valid_incand_mask = valid_incand_mask.astype(bool)

        
            for ch, info in settings_dict.items():
                if ch == 'ch0' or ch == 'ch4': # Purely scattering
                    diam_interp_vals = np.full_like(purely_scat_mask, np.nan, dtype=np.float32)
                    log_pkht = np.log10(pkht_dict[ch][purely_scat_mask] / info['cal_coef'])
                    
                    diam_interp_vals[purely_scat_mask] = local_interp(
                        log_pkht,
                        scat_optdiam_df['Log_PkHt_div_CalCoef'].to_numpy(),
                        scat_optdiam_df['Diameter_nm'].to_numpy()
                    )
                    
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, f'{ch}_OptDiam_nm', diam_interp_vals, group_name=None)
                
                elif ch == 'ch1' or ch == 'ch5': # Incandescent
                    BC_mass_fg = np.full_like(valid_incand_mask, np.nan, dtype=np.float32)
                    BC_diam_nm = np.full_like(valid_incand_mask, np.nan, dtype=np.float32)
                    
                    BC_mass_fg[valid_incand_mask] = peak_height_to_mass(pkht_dict[ch][valid_incand_mask], settings_dict[ch]['cal_coef'])
                    
                    if '2025' in hdf_file or '2136' in hdf_file:
                        print(f'Treating BC diam for {hdf_file} in a special way, will use density of Aquadag and/or fullerene soot')
                        BC_diam_nm = calc_bc_mass_aquadag_fullerene_soot(hdf, BC_mass_fg, valid_incand_mask, ch)
                    else:
                        print(f'Using 1,800 kg/m3 for BC density for {hdf_file}')
                        BC_diam_nm[valid_incand_mask] = ((BC_mass_fg[valid_incand_mask]*6)/(np.pi*settings_dict[ch]['BC_density']))**(1/3)
                    
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [f'{ch}_BCmass_fg',f'{ch}_BCdiam_nm'], [BC_mass_fg, BC_diam_nm], group_name=None) 

def calc_BC_diam_mass_opt_diam_CORRECT_calibration(hdf5_folder, 
                                                   cal_coefs, 
                                                   target_files=None, 
                                                   exclude_files=None):
    bc_density = 1.8e-6 # fg/nm3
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
        fname = os.path.basename(hdf_file)
        
        with h5py.File(hdf_file, 'r+') as hdf:
            purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:]
            valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:]
            pkht_dict = {ch: hdf[f'PkHt_{ch}'][:] for ch in cal_coefs.keys()}
            
            purely_scat_mask = purely_scat_mask.astype(bool)
            valid_incand_mask = valid_incand_mask.astype(bool)
        
            for ch, coefs in cal_coefs.items():
                if ch == 'ch0' or ch == 'ch4': # Purely scattering
                    calc_scat_diams = np.full(purely_scat_mask.shape, np.nan, dtype=np.float32)
                    log10_scat_pkht = np.log10(pkht_dict[ch][purely_scat_mask])
                    
                    calc_scat_diams[purely_scat_mask] = redo_cal.peak_height_to_diam(log10_scat_pkht, coefs)
                    
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, f'{ch}_OptDiam_nm', calc_scat_diams, group_name=None)
                
                elif ch == 'ch1' or ch == 'ch5': # Incandescent
                    BC_mass_fg = np.full(valid_incand_mask.shape, np.nan, dtype=np.float32)
                    BC_diam_nm = np.full(valid_incand_mask.shape, np.nan, dtype=np.float32)
                    
                    BC_mass_fg[valid_incand_mask] = peak_height_to_mass(pkht_dict[ch][valid_incand_mask], coefs)
                    
                    if '2025' in hdf_file or '2136' in fname:
                        print(f'Treating BC diam for {hdf_file} in a special way, will use density of Aquadag and/or fullerene soot')
                        BC_diam_nm = calc_bc_mass_aquadag_fullerene_soot(hdf, BC_mass_fg, valid_incand_mask, ch)
                    else:
                        print(f'Using 1,800 kg/m3 for BC density for {hdf_file}')
                        BC_diam_nm[valid_incand_mask] = ((BC_mass_fg[valid_incand_mask]*6)/(np.pi*bc_density))**(1/3)
                    
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [f'{ch}_BCmass_fg',f'{ch}_BCdiam_nm'], [BC_mass_fg, BC_diam_nm], group_name=None) 

def calc_bc_mass_aquadag_fullerene_soot(hdf, bc_mass_fg, valid_incand_mask, ch):
    diam_to_density_coefs = { 
        'Aquadag': [1900, -25.959, 0.239644, -1.21482e-3, 3.65087e-6, -6.71352e-9, 7.41508e-12, -4.51461e-15, 1.16399e-18], # Based on Gysel (2011) www.atmos-meas-tech.net/4/2851/2011/ doi:10.5194/amt-4-2851-2011
        'Fullerene soot': [2096, -24.952, 0.191165, -8.3812e-4, 2.27956e-6, -4.00845e-9, 4.57438e-12, -3.27578e-15, 1.33853e-18, -2.3817e-22]
        }
    
    dma_diams_all = hdf['DMA diameter nm'][:]
    particle_types_all = hdf['Particle type'][:].astype(str)
    incand_particle_types = np.unique(particle_types_all[valid_incand_mask])
    
    # initialize output array
    all_diams = np.full_like(bc_mass_fg, np.nan, dtype=np.float32)
    all_densities = np.full_like(bc_mass_fg, np.nan, dtype=np.float32)
    
    for unique_type in incand_particle_types: # will be 'Aquadag' and 'Fullerene soot'
        if unique_type not in diam_to_density_coefs:
                print(f"⚠️ Skipping unknown type {unique_type}")
                continue
        specific_type_diams = np.full_like(bc_mass_fg, np.nan, dtype=np.float32)
        
        
        density_coefs = diam_to_density_coefs[unique_type]        
        type_mask = (particle_types_all == unique_type)
        incand_type_mask = valid_incand_mask & type_mask
        
        dma_diams = dma_diams_all[incand_type_mask]
        densities = np.polyval(density_coefs[::-1], dma_diams) * 1e-9
        calc_diams = (bc_mass_fg[incand_type_mask] * 6 / (np.pi * densities)) ** (1/3)
        
        all_diams[incand_type_mask] = calc_diams.astype(np.float32)
        specific_type_diams[incand_type_mask] = calc_diams.astype(np.float32)
        all_densities[incand_type_mask] = densities.astype(np.float32)
        
        # Save per-type dataset
        dataset_name = f"{ch}_BCdiam_nm_{unique_type.replace(' ', '_')}"
        BC_proc.write_hdf5_dataset_send_hdf(hdf, dataset_name, specific_type_diams, group_name=None)
        print(f"✅ Saved {dataset_name} to HDF ({np.sum(incand_type_mask)} particles)")
        
    dataset_name = f"{ch}_BCdensity_fgnm3"
    BC_proc.write_hdf5_dataset_send_hdf(hdf, dataset_name, all_densities, group_name=None)
    print(f"✅ Saved {dataset_name} to HDF")    
    
    return all_diams        

def local_interp(x_vals, x_table, y_table):
    """Vectorized linear interpolation for one or more x values."""
    return np.interp(x_vals, x_table, y_table, left=np.nan, right=np.nan)
            
def peak_height_to_mass(pkhts, coefs):
    masses = []
    if isinstance(pkhts, (int, float)):  # if someone passed a single number
        pkhts = [pkhts]
    for pkht in pkhts:
        mass = sum(c * pkht**i for i, c in enumerate(coefs))
        masses.append(mass)
    return np.array(masses)

def bc_diam_to_mass(diam, bc_density=1.8e-6):
    # diam in nm → mass in fg (check units!)
    return bc_density * (np.pi * diam**3) / 6

def bc_mass_to_diam(mass, bc_density=1.8e-6):
    # inverse of bc_diam_to_mass
    return ((6 * mass) / (np.pi * bc_density)) ** (1/3)

def seconds_to_hhmm(x, pos):
    hours = int(x // 3600)
    minutes = int((x % 3600) // 60)
    return f"{hours:02d}:{minutes:02d}"

def quick_pkht_to_diam_mass(pkht, ch, settings_dict, scat_optdiam_df):
    if ch == 'ch0' or ch == 'ch4': # purely scattering
        log_pkht = np.log10(pkht / settings_dict[ch]['cal_coef'])
        
        opt_diam = local_interp(
            log_pkht,
            scat_optdiam_df['Log_PkHt_div_CalCoef'].to_numpy(),
            scat_optdiam_df['Diameter_nm'].to_numpy()
        )
        print(f'Diam for {ch} peak height of {pkht} is {opt_diam} nm.')
    elif ch == 'ch1' or ch == 'ch5': # incandescent
        BC_mass_fg = peak_height_to_mass(pkht, settings_dict[ch]['cal_coef'])
        BC_diam_nm = ((BC_mass_fg*6)/(np.pi*settings_dict[ch]['BC_density']))**(1/3)
        print(f'Diam for {ch} peak height of {pkht} is {BC_diam_nm} nm.')
        print(f'Mass for {ch} peak height of {pkht} is {BC_mass_fg} fg.') 
        
def size_mass_mode_with_popup(hdf5_folder, png_save_folder, target_date = None, 
                              diam_range = (90,525), 
                              n_bins = 100, size_y_range=(100,300), mass_y_range=(100,300),
                              lognorm_diam_range=(20,600), n_lognorm_bins=100):
                              
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    
    # Filter based on target_date
    if target_date is not None:
        hdf5_files = [f for f in hdf5_files if target_date in os.path.basename(f)]
        if not hdf5_files:
            print(f"⚠️ No file found with {target_date} in the name.")
            return
    
    total_files = len(hdf5_files)
    bin_edges, dlogDp, bin_centers = compute_bin_edges(diam_range, n_bins)
    
    for i, hdf_file in enumerate(hdf5_files):
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        
        try:
            plot_info = {}
            with h5py.File(hdf_file, 'r+') as hdf:
                time_start = hdf['bhbl_distr_Time_Start_SPM'][:]
                time_stop = hdf['bhbl_distr_Time_Stop_SPM'][:]
                time_edges = np.append(time_start, time_stop[-1])
                plot_info['time_centers'] = 0.5 * (time_edges[:-1] + time_edges[1:])
                plot_info['bhbl_size_distr'] = hdf['bhbl_BCsize_distr_cm3'][:]
                plot_info['bhbl_mass_distr'] = hdf['bhbl_BCmass_distr_ngm3'][:]
                plot_info['bhbl_lognorm_size_distr'] = hdf['bhbl_BCsize_lognorm_distr_cm3'][:]
                plot_info['bhbl_lognorm_mass_distr'] = hdf['bhbl_BCmass_lognorm_distr_ngm3'][:]
                
                
                plot_info['bhbl_size_modes'] = hdf['bhbl_size_modes_90_525'][:]
                plot_info['bhbl_mass_modes'] = hdf['bhbl_mass_modes_90_525'][:]
                plot_info['bhbl_lognorm_size_modes'] = hdf['bhbl_lognorm_size_modes_20_600'][:]
                plot_info['bhbl_lognorm_mass_modes'] = hdf['bhbl_lognorm_mass_modes_20_600'][:]
                plot_info['bhbl_lognorm_bin_centers'] = hdf['Lognorm_bin_centers_nm']
                plot_info['bhbl_raw_bin_centers'] = bin_centers
                
            plot_size_mass_mode_time_series(
                png_save_folder, date_str, plot_info)
                
        except Exception as e:
           print(f"⚠️ Failed processing {hdf_file}: {e}") 
           
def centroid_raw_distr(raw_distr, raw_bin_centers, sigma_smoothing=8, window_bins=69):
    # raw_distr: shape (n_times, n_bins)
    # raw_bin_centers: shape (n_bins,)
    # sigma_smoothing: gauss smoothing amount (you already use this)
    # window_bins: choose odd number ~ expected peak width
    
    # 1) smooth along bins
    smoothed_distr = gaussian_filter1d(raw_distr, sigma=sigma_smoothing, axis=1)
    smoothed_max_locs = np.argmax(smoothed_distr, axis=1)
    smoothed_max = raw_bin_centers[smoothed_max_locs]    
    
    # 2) sliding-window sum to find broad-peak center    
    kernel = np.ones(window_bins)
    # convolve per row via np.apply_along_axis or using FFT-like conv for all rows
    # scipy ndimage uniform_filter1d is easier to get window-sum style:
    from scipy.ndimage import uniform_filter1d
    window_sum = uniform_filter1d(smoothed_distr, size=window_bins, axis=1, mode='nearest') * window_bins
    
    # center indices of the window-sum peak
    center_idx = np.argmax(window_sum, axis=1)   # (n_times,)
    
    # 3) define offsets for centroid window
    half = window_bins // 2
    offsets = np.arange(-half, half+1)  # length = window_bins
    
    # build index array [n_times, window_bins]
    n_times, n_bins = smoothed_distr.shape
    idxs = center_idx[:, None] + offsets[None, :]
    # clip to valid range
    idxs = np.clip(idxs, 0, n_bins-1)
    
    # gather values and centers:
    # use take_along_axis to sample smoothed and bin centers
    vals = np.take_along_axis(smoothed_distr, idxs, axis=1)           # (n_times, window_bins)
    centers = raw_bin_centers[idxs]                             # broadcasting: (n_times, window_bins)
    
    # compute weighted centroid inside window
    weights = vals
    sum_w = np.sum(weights, axis=1)
    # avoid division by zero
    sum_w[sum_w == 0] = np.nan
    centroid = np.sum(weights * centers, axis=1) / sum_w        # (n_times,)
    # fallback: if NaN, use center of window
    # centroid = np.where(np.isnan(centroid), raw_bin_centers[center_idx], centroid)
    
    return smoothed_distr, smoothed_max, centroid
    
            
def add_bhbl_size_mass_mode_to_hdf(hdf5_folder, png_save_folder, tkoff_land_info,
                                   n_particles,
                                   # size_method, mass_method, 
                                   raw_diam_range = (65,525), 
                                   n_bins = 100, size_y_range=(65,300), mass_y_range=(65,300),
                                   plot_time_series=False, lognorm_diam_range=(20,600), n_lognorm_bins=100,
                                   lognorm_size_y_range=(65,300), lognorm_mass_y_range=(65,525),
                                   sigma_smoothing=8, window_bins=69):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    bin_edges, dlogDp, raw_bin_centers = compute_bin_edges(raw_diam_range, n_bins)
    
    for i, hdf_file in enumerate(hdf5_files):
        if i != 1:
            continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        plot_info = {}
        plot_info['research_flight'] = False
        if date_str in tkoff_land_info['Date'].astype(str).values:
            plot_info['research_flight'] = True
            flight_row = tkoff_land_info['Date'].astype(str).values == date_str
            plot_info['tkoff_time'] = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
            plot_info['land_time'] = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                time_start = hdf[f'bhbl_distr_Time_Start_N_{n_particles:0d}_SPM'][:]
                time_stop = hdf[f'bhbl_distr_Time_Stop_N_{n_particles:0d}_SPM'][:]
                time_edges = np.append(time_start, time_stop[-1])
                plot_info['time_centers'] = 0.5 * (time_edges[:-1] + time_edges[1:])
                
                raw_size_distr = hdf[f'bhbl_BCsize_distr_N_{n_particles:0d}_cm3'][:]
                raw_mass_distr = hdf[f'bhbl_BCmass_distr_N_{n_particles:0d}_ngm3'][:]
                lognorm_size_distr = hdf[f'bhbl_BCsize_lognorm_distr_N_{n_particles:0d}_cm3'][:]
                lognorm_mass_distr = hdf[f'bhbl_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3'][:] 
                lognorm_bin_centers = hdf['Lognorm_bin_centers_nm'][:] 

                smoothed_raw_size_distr, raw_size_smoothed_max, raw_size_centroid = centroid_raw_distr(raw_size_distr, raw_bin_centers, sigma_smoothing=sigma_smoothing, window_bins=window_bins)
                smoothed_raw_mass_distr, raw_mass_smoothed_max, raw_mass_centroid = centroid_raw_distr(raw_mass_distr, raw_bin_centers, sigma_smoothing=sigma_smoothing, window_bins=window_bins)                                                 

                lognorm_size_mode_locs = np.argmax(lognorm_size_distr, axis=1)  # per row
                lognorm_mass_mode_locs = np.argmax(lognorm_mass_distr, axis=1)                
                
                lognorm_size_modes = lognorm_bin_centers[lognorm_size_mode_locs]
                lognorm_mass_modes = lognorm_bin_centers[lognorm_mass_mode_locs]
                
                plot_info['bhbl_size_distr'] = raw_size_distr
                plot_info['bhbl_mass_distr'] = raw_mass_distr
                plot_info['bhbl_lognorm_size_distr'] = lognorm_size_distr
                plot_info['bhbl_lognorm_mass_distr'] = lognorm_mass_distr 
                plot_info['bhbl_lognorm_bin_centers'] = lognorm_bin_centers
                
                plot_info['bhbl_smoothed_raw_size_distr'] = smoothed_raw_size_distr
                plot_info['bhbl_smoothed_raw_mass_distr'] = smoothed_raw_mass_distr
                
                plot_info['bhbl_raw_size_smoothed_max'] = raw_size_smoothed_max
                plot_info['bhbl_raw_mass_smoothed_max'] = raw_mass_smoothed_max
                plot_info['bhbl_raw_size_centroid'] = raw_size_centroid
                plot_info['bhbl_raw_mass_centroid'] = raw_mass_centroid
                plot_info['bhbl_lognorm_size_modes'] = lognorm_size_modes
                plot_info['bhbl_lognorm_mass_modes'] = lognorm_mass_modes
                
                if plot_time_series:
                    plot_info['bhbl_raw_bin_centers'] = raw_bin_centers
                    plot_info['raw_size_y_range'] = size_y_range
                    plot_info['raw_mass_y_range'] = mass_y_range
                    plot_info['lognorm_size_y_range'] = lognorm_size_y_range
                    plot_info['lognorm_mass_y_range'] = lognorm_size_y_range
                    plot_info['bhbl_BC_N_per_row'] = hdf[f'bhbl_BC_N_{n_particles:0d}_per_row'][:]
                    plot_size_mass_mode_time_series(png_save_folder, date_str, plot_info, n_particles)
                
                arrays_to_add = {
                    f"bhbl_size_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": smoothed_raw_size_distr,
                    f"bhbl_mass_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": smoothed_raw_mass_distr,
                    f"bhbl_size_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_size_smoothed_max,
                    f"bhbl_mass_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_mass_smoothed_max,
                    f"bhbl_size_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_size_centroid,
                    f"bhbl_mass_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_mass_centroid,
                    f"bhbl_lognorm_size_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}": lognorm_size_modes,
                    f"bhbl_lognorm_mass_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}": lognorm_mass_modes,
                    }
                
                for k, v in arrays_to_add.items():
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=None)
                
                print("✅ Saved bhbl raw and lognorm size and mass modes to:", hdf_file)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")  
            
# %% New functions dealing with changing inlet when building size and mass distributions

# Plan:

# Use Purely_Scat_Mask_1True (boolean) to get indices of candidate particles.

# Walk candidate indices in increasing time order.

# Track current inlet (from InletFlag_SP2_particle):

# If inlet stays the same, accumulate up to n_particles.

# If inlet changes before reaching n_particles, finalize the current distribution with whatever count you have and start a new distribution for the new inlet.

# For each finalized distribution we record:

# distribution id (global sequential),

# inlet type (0=isokinetic, 1=CVI; use values from InletFlag_SP2_particle),

# inlet_sequence (1,2,3... per-inlet),

# start_time, stop_time (particle times),

# N_pure_scat_in_distr.

# Save per-particle arrays (same length as particles in the HDF5):

# {channel}_distr_id_per_particle (int, -1 for no distribution)

# {channel}_distr_inlet_type_per_particle (int, -1 for unknown)

# {channel}_distr_inlet_seqnum_per_particle (int, -1 for not assigned)

# Save per-distribution arrays (length = number of distributions found):

# {channel}_distr_Time_Start, {channel}_distr_Time_Stop, {channel}_distr_N_pure_scat, {channel}_distr_inlet_type, {channel}_distr_inlet_seqnum

import os
import numpy as np
import h5py
import pandas as pd

def _safe_create_hdf_dataset(hdf, name, data, dtype=None):
    """Helper that deletes existing dataset and writes new."""
    if name in hdf:
        del hdf[name]
    if dtype is not None:
        hdf.create_dataset(name, data=np.asarray(data, dtype=dtype))
    else:
        hdf.create_dataset(name, data=data)

def assign_particle_distributions(
        hdf5_folder,
        n_particles=5000,
        purely_scat_mask_name='Purely_Scat_Mask_1True',
        valid_incand_mask_name='Valid_Incand_Mask_1True',
        inlet_flag_name='InletFlag_SP2_particle',
        time_name='TimeWave',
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
        out_prefix = n_particles
        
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
            if time_name not in hdf:
                raise KeyError(f"{time_name} not in {hdf5_file}")
    
            purely_scat_mask = np.asarray(hdf[purely_scat_mask_name][:], dtype=bool)
            valid_incand_mask = np.asarray(hdf[valid_incand_mask_name][:], dtype=bool)
            inlet_flag_all = np.asarray(hdf[inlet_flag_name][:])   # may contain NaN
            times_all = np.asarray(hdf[time_name][:])             # per-particle time
    
            n_particles_total = len(times_all)
    
            # Initialize per-particle outputs (int arrays; -1 means unassigned)
            distr_id_per_particle = -1 * np.ones(n_particles_total, dtype=np.int32)
            distr_inlet_type_per_particle = -1 * np.ones(n_particles_total, dtype=np.int8)
            distr_inlet_seqnum_per_particle = -1 * np.ones(n_particles_total, dtype=np.int32)
            
            # Find the first index where inlet_flag_all is not NaN
            valid_inlet_idx = np.flatnonzero(~np.isnan(inlet_flag_all))
            if valid_inlet_idx.size == 0:
                print(f"No valid inlet flags found in {hdf5_file}, skipping.")
                continue
            start_idx = valid_inlet_idx[0]
            # last valid particle before trailing NaNs start
            end_idx = valid_inlet_idx[-1]
    
            # Only consider purely scattering particles starting from first valid inlet
            pure_idx = np.flatnonzero(purely_scat_mask[start_idx:end_idx+1])  # already in index order, there are indices of JUST the purely scattering particles.
            if pure_idx.size == 0:
                print(f"No purely-scattering particles found in {hdf5_file}")
                return
            # Adjust indices to be relative to the full array
            pure_idx = pure_idx + start_idx
    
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
    
                # finalize distribution metadata
                global_distr_id += 1  # 1-based id (can be changed to 0-based if desired) Once we hit 5000 particles or an inlet switch increase this number since we are creating a new distribution.
                if inlet_code in (0,1):
                    inlet_seq_counters[inlet_code] += 1 # Increase the counter for whatever inlet this distribution belongs to.
                    inlet_seqnum = inlet_seq_counters[inlet_code] # This is the number for this distribution for this inlet
                else:
                    # unknown inlet: treat seqnum as 0
                    inlet_seqnum = 0 # If the inlet wasn't detected, this is treated as number 0 for the number of distribution per inlet
    
                start_time = float(times_all[members[0]]) # members contains all the indices of the purely scattering particles.
                stop_time = float(times_all[members[-1]])
                duration = stop_time - start_time
                
                dist_start_idx = members[0]
                dist_stop_idx = members[-1]
                incand_idx = np.flatnonzero(valid_incand_mask[dist_start_idx:dist_stop_idx+1]) + dist_start_idx
                  
                if len(incand_idx) < min_incand:
                    # Do not want to save if there are fewer than two incandescent particles.
                    continue
                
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
                return
    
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
            # Per-particle
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_id_per_particle", distr_id_per_particle, dtype=np.int32)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_inlet_type_per_particle", distr_inlet_type_per_particle, dtype=np.int8)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_inlet_seqnum_per_particle", distr_inlet_seqnum_per_particle, dtype=np.int32)
    
            # Per-distribution (arrays sized by number of distributions)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_id", distr_ids, dtype=np.int32) # Counts ALL distributions sequentially, total distributions for the entire flight. Independent of inlet type
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_inlet_type", distr_inlet_types, dtype=np.int8)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_inlet_seqnum", distr_inlet_seqnums, dtype=np.int32) # Tells me the distribution number for this inlet. ISO has its own counter and so does CVI.
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_Time_Start", distr_time_start, dtype=np.float64)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_Time_Stop", distr_time_stop, dtype=np.float64)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_N_pure_scat", distr_n_pure_scat, dtype=np.int32)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_N_incand", distr_n_incand, dtype=np.int32)
            _safe_create_hdf_dataset(hdf, f"{out_prefix}_distr_duration", distr_duration, dtype=np.int32)
    
    
            print(f"Wrote {len(distributions)} distributions to {hdf5_file} (prefix={out_prefix})")

def vary_N_bins_incand_size_mass_distr(hdf5_folder, hk_hdf_folder, png_filepath, 
                                 target_files = None, exclude_files = None, 
                                 n_bins_to_try = [20, 25, 30, 50, 100],
                                 raw_diam_range=(65,525),
                                 lognorm_diam_range=(20,600),
                                 select_n_incand_range=(1000,5000),
                                 n_figs_to_plot=5,
                                 n_particles=5000,
                                 check_n_particles_match=False):
    """
    

    Parameters
    ----------
    hdf5_folder : TYPE
        DESCRIPTION.
    hk_hdf_folder : TYPE
        DESCRIPTION.
    target_files : TYPE, optional
        DESCRIPTION. The default is None.
    exclude_files : TYPE, optional
        DESCRIPTION. The default is None.
    n_bins_to_try : TYPE, optional
        DESCRIPTION. The default is [20, 30, 50, 100].
    lognorm_diam_range : TYPE, optional
        DESCRIPTION. The default is (20,900).

    Returns
    -------
    This function tries out different numbers of bins to see what creates a useful
    size distribution while minimzing the number of bins

    """
    fs = 10
    low, high = select_n_incand_range
    print(f'Range for n incand particles considered: {low:.0f} to {high:.0f}')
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
        date_str = filename[-11:-3]  # "20240528"         
        hk_hdf_file = find_hk_file(hdf_file, hk_hdf_folder)
        
        if hk_hdf_file is None:
            print(f'Did not find hk file for {hdf_file}, continuing')
            continue
        
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                # Individual particle information
                purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                distr_id_per_part = hdf[f'{n_particles}_distr_id_per_particle'][:]
                bhbl_diam_nm = hdf['BHBL_BCdiam_nm'][:]
                bhbl_meas_mass = hdf['BHBL_BCmass_fg'][:]
                bhbl_scaled_N = hdf['bhbl_det_eff_weight'][:]
                bhbl_scaled_mass = hdf['bhbl_scaled_mass_fg'][:]
                
                # Distribution information
                n_pure_scat_all = hdf[f'{n_particles}_distr_N_pure_scat'][:]
                n_incand_all = hdf[f'{n_particles}_distr_N_incand'][:]
                time_start_all = hdf[f'{n_particles}_distr_Time_Start'][:]
                time_stop_all = hdf[f'{n_particles}_distr_Time_Stop'][:]
                distr_ids = hdf[f'{n_particles}_distr_id'][:]
                
                for dist_count, distr_id in enumerate(distr_ids):

                    id_mask = distr_id_per_part == distr_id
                    
                    final_pure_scat_mask = (purely_scat_mask & id_mask)
                    final_incand_mask = (valid_incand_mask & id_mask)
                    
                    if check_n_particles_match:
                        n_pure_scat_expected = int(n_pure_scat_all[dist_count])
                        n_incand_expected = int(n_incand_all[dist_count])
                    
                        n_pure_scat_actual = int(final_pure_scat_mask.sum())
                        n_incand_actual = int(final_incand_mask.sum())
                        
                        if n_pure_scat_actual != n_pure_scat_expected:
                            raise ValueError(
                                f"[{os.path.basename(hdf_file)}] Dist {dist_count} (ID={distr_id}): "
                                f"Pure scat mismatch! expected={n_pure_scat_expected}, "
                                f"found={n_pure_scat_actual}"
                            )
                            
                        if n_incand_actual != n_incand_expected:
                            raise ValueError(
                                f"[{os.path.basename(hdf_file)}] Dist {dist_count} (ID={distr_id}): "
                                f"Incand mismatch! expected={n_incand_expected}, "
                                f"found={n_incand_actual}"
                            )                    
                            
                        print(f"✔ Distribution {dist_count} (ID={distr_id}): counts OK.")
                        
                n_incand_rows = np.where((n_incand_all >= low) & (n_incand_all <= high))[0]
                if len(n_incand_rows) == 0:
                    print("⚠️ No distributions exceed incand threshold.")
                    continue

                if len(n_incand_rows) < n_figs_to_plot:
                    rand_rows_for_figs = np.random.choice(n_incand_rows, len(n_incand_rows), replace=False)
                else:
                    rand_rows_for_figs = np.random.choice(n_incand_rows, n_figs_to_plot, replace=False)
                
                folder_name = f'{low:.0f}_{high:.0f} incand particles'
                folder_path = os.path.join(png_filepath, folder_name)
                os.makedirs(folder_path, exist_ok=True)
                
                for distr_row in rand_rows_for_figs:
                    distr_id = distr_ids[distr_row]
                    time_start = time_start_all[distr_row]
                    time_stop = time_stop_all[distr_row]
                    
                    group_vol = integrate_sample_volume(time_start, time_stop, hk_time_spm, hk_samp_vol_cc_std)
                    if group_vol == 0:
                        print(f'Group vol is 0 for {distr_id} in {hdf_file}')
                        continue
                        
                    id_mask = distr_id_per_part == distr_id
                    final_incand_mask = (valid_incand_mask & id_mask)
                    
                    distr_diams = bhbl_diam_nm[final_incand_mask]
                    distr_meas_mass = bhbl_meas_mass[final_incand_mask]
                    distr_scaled_N = bhbl_scaled_N[final_incand_mask]
                    distr_scaled_mass = bhbl_scaled_mass[final_incand_mask]
                    
                    fig, axes = plt.subplots(
                        len(n_bins_to_try), 4,
                        figsize=(16, 12),
                        constrained_layout=True
                    )
                    
                    fig_name = f'{date_str}_distr{distr_row}.png'
                    fig.suptitle(f'{date_str} distr {distr_row}', fontweight='bold')
                    png_savepath = os.path.join(folder_path, fig_name)

                    
                    for j, n_bins in enumerate(n_bins_to_try):
                        bin_edges, dlogDp, bin_centers = compute_bin_edges(raw_diam_range, n_bins)
                        
                        # bin_diameters once
                        bin_indices = np.digitize(distr_diams, bin_edges) - 1
                        valid_bin_indices = (bin_indices >= 0) & (bin_indices < len(bin_edges)-1)
                        
                        # First create raw and lognorm size distribution of measured BC particles (not scaled)
                        size_dist_meas = np.bincount(bin_indices[valid_bin_indices], minlength=len(bin_edges)-1)
                        size_dist_meas_div_vol = size_dist_meas / group_vol
                        dNdlogDp_meas = size_dist_meas_div_vol / dlogDp
                        D_g, sigma_g, lognorm_bin_centers, lognorm_dNdlogDp_meas = calc_Dg_sigmag_lognorm_distr(size_dist_meas, bin_centers, n_lognorm_bins=n_bins)
                        lognorm_dNdlogDp_meas = lognorm_dNdlogDp_meas / group_vol
                        
                        # Second create raw and lognorm size distribution of SCALED BC particles
                        size_dist_scale = np.bincount(bin_indices[valid_bin_indices], distr_scaled_N[valid_bin_indices], minlength=len(bin_edges)-1)
                        size_dist_scale_div_vol = size_dist_scale / group_vol
                        dNdlogDp_scale = size_dist_scale_div_vol / dlogDp
                        D_g, sigma_g, lognorm_bin_centers, lognorm_dNdlogDp_scale = calc_Dg_sigmag_lognorm_distr(size_dist_scale, bin_centers, n_lognorm_bins=n_bins)
                        lognorm_dNdlogDp_scale = lognorm_dNdlogDp_scale / group_vol
                        
                        # Third create raw and lognorm mass distribution of measured (unscaled) BC particles
                        mass_dist_meas = np.bincount(bin_indices[valid_bin_indices], distr_meas_mass[valid_bin_indices], minlength=len(bin_edges)-1)
                        mass_dist_meas_div_vol = mass_dist_meas / group_vol
                        dMdlogDp_meas = mass_dist_meas_div_vol / dlogDp
                        D_g, sigma_g, lognorm_bin_centers, lognorm_dMdlogDp_meas = calc_Dg_sigmag_lognorm_distr(mass_dist_meas, bin_centers, n_lognorm_bins=n_bins)
                        lognorm_dMdlogDp_meas = lognorm_dMdlogDp_meas / group_vol
                        
                        # Fourth create raw and lognorm mass distribution of SCALED BC particles
                        mass_dist_scale = np.bincount(bin_indices[valid_bin_indices], distr_scaled_mass[valid_bin_indices], minlength=len(bin_edges)-1)
                        mass_dist_scale_div_vol = mass_dist_scale / group_vol
                        dMdlogDp_scale = mass_dist_scale_div_vol / dlogDp
                        D_g, sigma_g, lognorm_bin_centers, lognorm_dMdlogDp_scale = calc_Dg_sigmag_lognorm_distr(mass_dist_scale, bin_centers, n_lognorm_bins=n_bins)
                        lognorm_dMdlogDp_scale = lognorm_dMdlogDp_scale / group_vol
                        
                        # Plot measured and scaled together in each of the four panels.
                        ax=axes[j,0]
                        ax.plot(bin_centers, dNdlogDp_meas, color='black',label='Measured')
                        ax.plot(bin_centers, dNdlogDp_scale, color='blue',label='Scaled')
                        ax.set_xlabel('Diam (nm)')
                        ax.set_ylabel('dNdlogDp (cm3)')
                        ax.text(0.5,0.9, f'N bins = {n_bins:.0f}', transform=ax.transAxes,
                            fontsize=fs, fontweight='bold', va='top', ha='right')
                        if j == 0:
                            ax.set_title('Raw size distr', fontweight='bold')
                            ax.legend()
                        
                        ax=axes[j,1]
                        ax.plot(bin_centers, dMdlogDp_meas, color='black',label='Measured')
                        ax.plot(bin_centers, dMdlogDp_scale, color='blue',label='Scaled')
                        ax.set_xlabel('Diam (nm)')
                        ax.set_ylabel('dMdlogDp (ng/m3)')
                        if j == 0:
                            ax.set_title('Raw mass distr', fontweight='bold')
                        
                        ax=axes[j,2]
                        ax.plot(lognorm_bin_centers, lognorm_dNdlogDp_meas, color='black',label='Lognorm Measured')
                        ax.plot(lognorm_bin_centers, lognorm_dNdlogDp_scale, color='blue',label='Lognorm Scaled')
                        ax.set_xlabel('Diam (nm)')
                        ax.set_ylabel('dNdlogDp (cm3)')
                        ax.text(0.5,0.9, f'N bins = {len(lognorm_bin_centers):.0f}', transform=ax.transAxes,
                            fontsize=fs, fontweight='bold', va='top', ha='right')

                        if j == 0:
                            ax.set_title('Lognorm size distr', fontweight='bold')
                            ax.legend()
                        
                        ax=axes[j,3]
                        ax.plot(lognorm_bin_centers, lognorm_dMdlogDp_meas, color='black',label='Lognorm Measured')
                        ax.plot(lognorm_bin_centers, lognorm_dMdlogDp_scale, color='blue',label='Lognorm Scaled')
                        ax.set_xlabel('Diam (nm)')
                        ax.set_ylabel('dMdlogDp (ng/m3)')
                        if j == 0:
                            ax.set_title('Lognorm mass distr', fontweight='bold')
                  
                    fig.savefig(png_savepath, dpi=300)
                    plt.close(fig)
                    print(f"✅ Saved {png_savepath}")

        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def calc_scaled_incand_size_mass_distr_all_N_bins(hdf5_folder, hk_hdf_folder, 
                                 target_files = None, exclude_files = None, 
                                 n_bins=20,
                                 raw_diam_range=(65,525),
                                 lognorm_diam_range=(20,600),
                                 n_particles=5000):
    
    n_lognorm_bins = n_bins
    bin_edges, dlogDp, bin_centers = compute_bin_edges(raw_diam_range, n_bins)
    lognorm_bin_edges, lognorm_dlogDp, lognorm_bin_centers = compute_bin_edges(lognorm_diam_range, n_lognorm_bins)
    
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
        hk_hdf_file = find_hk_file(hdf_file, hk_hdf_folder)
        
        if hk_hdf_file is None:
            print(f'Did not find hk file for {hdf_file}, continuing')
            continue
        
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                # Individual particle information
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                distr_id_per_part = hdf[f'{n_particles}_distr_id_per_particle'][:]
                bhbl_diam_nm = hdf['BHBL_BCdiam_nm'][:]
                bhbl_meas_mass = hdf['BHBL_BCmass_fg'][:]
                bhbl_scaled_N = hdf['bhbl_det_eff_weight'][:]
                bhbl_scaled_mass = hdf['bhbl_scaled_mass_fg'][:]
                
                # Distribution information
                time_start_all = hdf[f'{n_particles}_distr_Time_Start'][:]
                time_stop_all = hdf[f'{n_particles}_distr_Time_Stop'][:]
                distr_ids = hdf[f'{n_particles}_distr_id'][:]
                
                # Preallocate arrays:
                N = len(distr_ids)
                
                incand_N_per_bin = np.zeros((N, n_bins), dtype=np.int32)
                incand_size_bin = np.full(len(bhbl_diam_nm), np.nan)
                
                scaled_size_raw = np.full((N, n_bins), np.nan)
                scaled_mass_raw = np.full((N, n_bins), np.nan)
                scaled_sigma_g = np.full(N, np.nan)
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
                    
                    group_vol = integrate_sample_volume(time_start, time_stop, hk_time_spm, hk_samp_vol_cc_std)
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
                    
                    expected = hdf[f'{n_particles}_distr_N_incand'][distr_count]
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
                        calc_Dg_sigmag_lognorm_distr(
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
                        calc_Dg_sigmag_lognorm_distr(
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
                        calc_Dg_sigmag_lognorm_distr(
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
                        calc_Dg_sigmag_lognorm_distr(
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
                    f'{n_particles}_incand_size_bin',
                    incand_size_bin,
                    dtype=np.float32  # or float64
                )
                
                # Create / overwrite output group
                out_group = f'BHBL_{n_bins}bin_distributions'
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
            
def investigate_NaN_BHBL_diams(hdf5_folder,  
                                 target_files = None, 
                                 exclude_files = None,
                                 raw_diam_range=(65,525),
                                 n_bins=20,
                                 n_particles=5000):
    
    bin_edges, dlogDp, bin_centers = compute_bin_edges(raw_diam_range, n_bins)
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    results = {}
    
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
        # Prepare per-file storage
        bad_rows = []         
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                # Individual particle information
                valid_incand_mask = hdf['Valid_Incand_Mask_1True'][:].astype(bool)
                distr_id_per_part = hdf[f'{n_particles}_distr_id_per_particle'][:]
                bhbl_diam_nm = hdf['BHBL_BCdiam_nm'][:]
                distr_ids = hdf[f'{n_particles}_distr_id'][:]

                for distr_count, distr_id in enumerate(distr_ids):

                    id_mask = distr_id_per_part == distr_id
                    final_incand_mask = (valid_incand_mask & id_mask)
                    
                    if np.sum(final_incand_mask) == 0:
                        # Nothing to fill—leave this row as NaNs
                        continue
                    
                    # particle indices into the big arrays
                    part_indices = np.flatnonzero(final_incand_mask)
                    
                    distr_diams = bhbl_diam_nm[final_incand_mask]
                    # detect NaNs
                    nan_mask = np.isnan(distr_diams)
                    if np.any(nan_mask):
                        for pidx, dval in zip(part_indices[nan_mask], distr_diams[nan_mask]):
                            bad_rows.append({
                                "distr_id": int(distr_id),
                                "distr_index": int(distr_count),
                                "particle_index": int(pidx),
                                "diam_nm": np.nan,
                                "reason": "NaN"
                            })
                            
                    # now check out-of-range using digitize
                    bin_indices = np.digitize(distr_diams, bin_edges) - 1
                    valid_bin_indices = (bin_indices >= 0) & (bin_indices < n_bins)

                    oor_mask = ~valid_bin_indices & ~nan_mask  # avoid double counting NaNs

                    if np.any(oor_mask):
                        for pidx, dval in zip(part_indices[oor_mask], distr_diams[oor_mask]):
                            bad_rows.append({
                                "distr_id": int(distr_id),
                                "distr_index": int(distr_count),
                                "particle_index": int(pidx),
                                "diam_nm": float(dval),
                                "reason": "out_of_range"
                            })

                # Convert to DataFrame for this flight
                flight_key = os.path.basename(hdf_file)
    
                if bad_rows:
                    results[flight_key] = pd.DataFrame(bad_rows)
                else:
                    results[flight_key] = pd.DataFrame(columns=[
                        "distr_id", "distr_index", "particle_index", "diam_nm", "reason"
                    ])

        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
    return results