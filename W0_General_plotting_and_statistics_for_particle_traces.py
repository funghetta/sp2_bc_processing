# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 13:29:11 2025

@author: eedward5

Using PySP2 functions and other handwritten functions to 
calculate coating thickness.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import holoviews as hv
import panel as pn
import h5py
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import tempfile
import glob
from datetime import datetime, timedelta

import W0_Scattering_cross_section_calculations_plotting as cross_section

# %% Create valid scattering and incandescent flags

def valid_scat_incand_flag(plot_config):
    hdf5_folder = plot_config['hdf5_folder']
    validating_parameters = plot_config['validating_parameters']
    channel_bit_vals = plot_config['channel_bit_vals']
    
    subfolders = os.listdir(hdf5_folder)
    
    for idx, subfolder in enumerate(subfolders):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
            
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            # Search for any file containing '_SP2_PBP' in its name
            matching_file = first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        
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

            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                n_rows = len(hdf['Classification'])
                classification = hdf['Classification'][:].astype(np.int64)
                # Grab all required datasets into dicts
                group_data = {
                    'SCHG': {var: hdf[f'SCHG_{var}'][:] for var in validating_parameters['Scat']},
                    'SCLG': {var: hdf[f'SCLG_{var}'][:] for var in validating_parameters['Scat']},
                    'BBHG': {var: hdf[f'BBHG_{var}'][:] for var in validating_parameters['Incand']},
                    'BBLG': {var: hdf[f'BBLG_{var}'][:] for var in validating_parameters['Incand']},
                    'NBHG': {var: hdf[f'BBLG_{var}'][:] for var in validating_parameters['Incand']} # Haven't run this, but it's here if I need it.
                }
                
            # Build flags
            flags = {}
            for group, datasets in group_data.items():
                valid = np.ones(n_rows, dtype=bool)
            
                # 1. Check NaNs for all vars except 'saturated'
                for var, arr in datasets.items():
                    if var != 'saturated':
                        valid &= ~np.isnan(arr)
            
                # 2. Check classification bit
                valid &= (classification & channel_bit_vals[group]) > 0
            
                # 3. Check saturation flag
                if 'saturated' in datasets:
                    valid &= ~datasets['saturated'].astype(bool)
            
                flags[f'{group}_valid'] = valid
                print(f'Total valid for {group}_valid: {np.sum(valid)}')
            
            # Optionally write back into file
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                for name, flag in flags.items():
                    if name in hdf:
                        del hdf[name]
                    hdf.create_dataset(name, data=flag, compression="gzip")
            
            print(f"Created flags: {list(flags.keys())} for {subfolder}")
    

# %% Particle trace statistics

def particle_stats_each_flight(hdf5_folder, merge_iso_folder, excel_filepath, time_lags):
    def count_particles_by_condition(classification_subset):
        n_triggered = len(classification_subset)
        n_at_least_one_bit = np.sum(classification_subset > 0)
        n_incand = np.sum((classification_subset & incand_sum_no_nblg ) > 0)
        n_pure_scat = np.sum(((classification_subset & scat_sum) > 0) & ~((classification_subset & incand_sum_all) > 0))
        n_incand_scat = np.sum(((classification_subset & scat_sum) > 0) & ((classification_subset & incand_sum_no_nblg) > 0))
        
        return [n_triggered, n_at_least_one_bit, n_pure_scat, n_incand, n_incand_scat]
    
    incand_sum_all = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values - If allowing NBLG
    incand_sum_no_nblg = 2 | 4 | 32 # NOT allowing NBLG
    scat_sum = 1 | 16
    
    all_rows= []
    
    for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder)), start=1):  # ensure consistent order        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        time_lag = time_lags[j-1]
        
        if os.path.isdir(hdf5_subfolder_path) and os.path.isdir(merge_iso_folder) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
            
            merge_iso_file = os.path.join(merge_iso_folder, f"RF{j:02d}_{subfolder}_ISO.nc")

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                time_stamp_pbp = hdf['TimeStamp_EachParticle'][:]
                shifted_times = time_stamp_pbp + time_lag # Need to shift times associated with each particle by the time lag so that it lines up with the CVI and isokinetic periods.    
                
                with xr.open_dataset(merge_iso_file) as ds:
                    ds = ds.load()  # load everything into memory so we can modify
                
                    time_1hz = ds['Time_Start'].values
                    inlet_flag = ds['InletFlag_LARGE'].values
                    icing_flag = ds['icing_flag'].values
                
                    if 'lwc_flag' in ds:
                        lwc_flag = ds['lwc_flag'].values
                    else:
                        # Create lwc_flag filled with zeros, same shape as icing_flag
                        lwc_flag = np.zeros_like(icing_flag, dtype=np.float64)
                    
                good_iso_mask = (inlet_flag == 0) & (icing_flag == 0) & (lwc_flag == 0)
                cvi_mask = inlet_flag == 1
                
                # STEP 1: Map each floored second in shifted_times to index in time_1hz
                pbp_shifted_times = np.floor(shifted_times).astype(np.int64) # timestamps for particles
                time_1hz = np.floor(time_1hz).astype(np.int64)
                
                # Step 2: Get seconds that are flagged as CVI and good isokinetic
                cvi_times = time_1hz[cvi_mask]
                iso_times = time_1hz[good_iso_mask]
                
                # Step 3: Classify each particle
                inlet_classifier = np.zeros_like(pbp_shifted_times, dtype=np.uint8)
                is_cvi = np.isin(pbp_shifted_times, cvi_times)
                is_iso = np.isin(pbp_shifted_times, iso_times)
                is_flight = np.isin(pbp_shifted_times, time_1hz)
                
                inlet_classifier[is_iso] = 1
                inlet_classifier[is_cvi] = 2 
                
                BC_proc.write_hdf5_dataset_send_hdf(hdf, 'Inlet_Classifier_1ISO_2CVI', inlet_classifier, group_name=None)
            
            classifications_all = classifications
            classifications_flight = classifications[is_flight]
            classifications_cvi = classifications[is_cvi]
            classifications_iso = classifications[is_iso]
            
            counts_all = count_particles_by_condition(classifications_all)
            counts_flight = count_particles_by_condition(classifications_flight)
            counts_iso = count_particles_by_condition(classifications_iso)
            counts_cvi = count_particles_by_condition(classifications_cvi)
            row = [f"{j:02d}"] + counts_all + counts_flight + counts_iso + counts_cvi
            
            all_rows.append(row)
    
    # Convert your list of rows into a DataFrame
    df = pd.DataFrame(all_rows)
    
    # Write to Excel starting on row 3 (startrow=2)
    with pd.ExcelWriter(excel_filepath, engine='openpyxl', mode='w') as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False, header=False, startrow=2)
        
def create_during_flight_flag(hdf5_folder, take_off_landing_times, time_lags):
    for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder)), start=1):  # ensure consistent order
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        time_lag = np.squeeze(time_lags)[j-1]
        
        # Need to get take off and landing times
        match_row = take_off_landing_times[take_off_landing_times['Date'] == subfolder]
    
        if not match_row.empty:
            # Use .iloc[0] to access the row as a Series (if there's exactly one match)
            row = match_row.iloc[0]
            # For example:
            takeoff_time = row['Takeoff_Time_SPM']
            landing_time = row['Landing_Time_SPM']
        else:
            print(f"No match found for subfolder {subfolder}")

        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                time_stamp_pbp = hdf['TimeStamp_EachParticle'][:]
                shifted_times = time_stamp_pbp + time_lag # Need to shift times associated with each particle by the time lag so that it lines up with the CVI and isokinetic periods.
                
    
            # Create a mask for times during flight
                during_flight_mask = (shifted_times >= takeoff_time) & (shifted_times <= landing_time)
                
                # Apply the mask to set the flag
                during_flight_flag = np.zeros_like(shifted_times, dtype=int)
                during_flight_flag[during_flight_mask] = 1
                
                # Save this flag to the HDF5 file
                BC_proc.write_hdf5_dataset_send_hdf(hdf, 'During_Flight_Flag', during_flight_flag, group_name=None)
    
        
def frac_scat_incand_to_incand(hdf5_folder, merge_iso_folder, merge_cvi_folder, time_lags):
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values - If allowing NBLG
    scat_sum = 1 | 16
    
    # for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder)), start=1):  # ensure consistent order
    for j, subfolder in enumerate(['20240816'], start=20):
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        time_lag = time_lags[j-1]
        
        if os.path.isdir(hdf5_subfolder_path) and os.path.isdir(merge_iso_folder) and os.path.isdir(merge_cvi_folder) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
            
            merge_iso_file = os.path.join(merge_iso_folder, f"RF{j:02d}_{subfolder}_ISO.nc")
            merge_cvi_file = os.path.join(merge_cvi_folder, f"RF{j:02d}_{subfolder}_CVI.nc")

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                time_stamp_pbp = hdf['TimeStamp_EachParticle'][:]
                shifted_times = time_stamp_pbp + time_lag # Need to shift times associated with each particle by the time lag so that it lines up with the CVI and isokinetic periods.    
                
                with xr.open_dataset(merge_iso_file, engine='netcdf4') as ds:
                    ds = ds.load()  # load everything into memory so we can modify
                
                    time_1hz = ds['Time_Start'].values
                    inlet_flag = ds['InletFlag_LARGE'].values
                    icing_flag = ds['icing_flag'].values
                
                    if 'lwc_flag' in ds:
                        lwc_flag = ds['lwc_flag'].values
                    else:
                        # Create lwc_flag filled with zeros, same shape as icing_flag
                        lwc_flag = np.zeros_like(icing_flag, dtype=np.float64)
                        
                        # Assign it as a new DataArray to the dataset
                        ds['lwc_flag'] = xr.DataArray(
                            lwc_flag,
                            dims=['time'],  # assumes same dimension name
                            coords={'time': ds['Time_Start']},
                            attrs={'long_name': 'Liquid Water Content Flag', 'units': '1'}
                        )
                        safe_add_to_netcdf(ds, merge_iso_file)
                    
                good_iso_mask = (inlet_flag == 0) & (icing_flag == 0) & (lwc_flag == 0)
                iso_basic_mask = inlet_flag == 0
                cvi_mask = inlet_flag == 1
                
                # Get particles within each second to have the same floor time.
                pbp_shifted_times = np.floor(shifted_times).astype(np.int64) # timestamps for particles
                time_1hz = np.floor(time_1hz).astype(np.int64)
                
                # Initiate bin counts for cvi and isokinetic files
                n_incand_iso = np.full_like(time_1hz, np.nan, dtype=np.float64)
                n_incand_scat_iso = np.full_like(time_1hz, np.nan, dtype=np.float64)
                frac_iso = np.full_like(time_1hz, np.nan, dtype=np.float64)
                
                n_incand_cvi = np.full_like(time_1hz, np.nan, dtype=np.float64)
                n_incand_scat_cvi = np.full_like(time_1hz, np.nan, dtype=np.float64)
                frac_cvi = np.full_like(time_1hz, np.nan, dtype=np.float64)
                
                # Map each particle's timestamp to its index in time_1hz (per_second_bins)
                # Create mapping: time value -> index in time_1hz
                # Vectorized bin index: assumes time_1hz starts at time_1hz[0] and is 1 Hz
                t0 = time_1hz[0]
                particle_bin_indices = (pbp_shifted_times - t0).astype(int)
                
                # Mask to keep only valid indices
                valid_idx_mask = (particle_bin_indices >= 0) & (particle_bin_indices < len(time_1hz))
                
                # Apply masks
                incand_mask = (classifications & incand_sum) > 0
                scat_incand_mask = incand_mask & ((classifications & scat_sum) > 0)
                
                # Get bin counts
                n_incand_per_sec = np.bincount(
                    particle_bin_indices[valid_idx_mask & incand_mask],
                    minlength=len(time_1hz)
                )
                
                n_incand_scat_per_sec = np.bincount(
                    particle_bin_indices[valid_idx_mask & scat_incand_mask],
                    minlength=len(time_1hz)
                )
                
                frac = np.divide(
                    n_incand_scat_per_sec, # numerator
                    n_incand_per_sec, # denominator
                    out=np.full_like(n_incand_per_sec, np.nan, dtype=float),
                    where=n_incand_per_sec != 0
                )
                
                # Get indices for seconds that are flagged as CVI and isokinetic (not worrying about icing and lwc)
                cvi_indices = np.where(cvi_mask)[0]
                iso_indices = np.where(iso_basic_mask)[0]                

                
                n_incand_iso[iso_indices] = n_incand_per_sec[iso_indices]                
                n_incand_scat_iso[iso_indices] = n_incand_scat_per_sec[iso_indices]
                frac_iso[iso_indices] = frac[iso_indices]
                

                n_incand_cvi[cvi_indices] = n_incand_per_sec[cvi_indices]                
                n_incand_scat_cvi[cvi_indices] = n_incand_scat_per_sec[cvi_indices]
                frac_cvi[cvi_indices] = frac[cvi_indices]
                
                with xr.open_dataset(merge_iso_file, engine='netcdf4') as ds:
                    ds = ds.load()  # load everything into memory so we can modify
                    ds['n_incand_bbhg_bblg_nbhg_nblg'] = xr.DataArray(
                        n_incand_iso,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Number of incandescent particles each second based on BBHG, BBLG, NBHG, NBLG peak heights', 'units': '1'}
                        )
                    
                    ds['n_incand_scat_bbhg_bblg_nbhg_nblg_schg_sclg'] = xr.DataArray(
                        n_incand_scat_iso,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Number of incandescent AND scattering particles each second based on BBHG, BBLG, NBHG, NBLG, SCHG, SCLG peak heights', 'units': '1'}
                        )
                    
                    ds['frac_incand_scat_incand'] = xr.DataArray(
                        frac_iso,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Fraction of number of incandescent AND scattering particles to number of incandescent particles each second based on BBHG, BBLG, NBHG, NBLG, SCHG, SCLG peak heights', 'units': '1'}
                        )
                    safe_add_to_netcdf(ds, merge_iso_file)
                    
                with xr.open_dataset(merge_cvi_file, engine='netcdf4') as ds:
                    ds = ds.load()  # load everything into memory so we can modify
                    ds['n_incand_bbhg_bblg_nbhg_nblg'] = xr.DataArray(
                        n_incand_cvi,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Number of incandescent particles each second based on BBHG, BBLG, NBHG, NBLG peak heights', 'units': '1'}
                        )
                    
                    ds['n_incand_scat_bbhg_bblg_nbhg_nblg_schg_sclg'] = xr.DataArray(
                        n_incand_scat_cvi,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Number of incandescent AND scattering particles each second based on BBHG, BBLG, NBHG, NBLG, SCHG, SCLG peak heights', 'units': '1'}
                        )
                    
                    ds['frac_incand_scat_incand'] = xr.DataArray(
                        frac_cvi,
                        dims=['time'],
                        coords={'time': ds['Time_Start']},
                        attrs={'long_name': 'Fraction of number of incandescent AND scattering particles to number of incandescent particles each second based on BBHG, BBLG, NBHG, NBLG, SCHG, SCLG peak heights', 'units': '1'}
                        )
                    safe_add_to_netcdf(ds, merge_cvi_file) 
                    
def safe_add_to_netcdf(ds, target_file):
    """
    Write xarray Dataset `ds` to `target_file` safely using a temporary file and copying.
    This prevents file corruption if something goes wrong during the write.
    """
    # Create temp file in same directory to avoid cross-device errors
    target_dir = os.path.dirname(target_file)
    with tempfile.NamedTemporaryFile(suffix=".nc", dir=target_dir, delete=False) as tmp:
        temp_path = tmp.name

    try:
        ds.to_netcdf(temp_path, format='NETCDF4', engine='netcdf4')
        ds.close() # Ensure the dataset is closed before file operations
        os.replace(temp_path, target_file)  # Overwrites target_file safely
        print(f"✅ NetCDF safely written to: {target_file}")
    except Exception as e:
        print(f"❌ Failed to write {target_file}: {e}")
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass  # Skip error if file already replaced 
    
# %% Plotting functions
   
def plot_particle_trace_with_key_locations(plot_config,                                             
                                           row_filter = None,
                                           type_row_filter = 'exclusive',
                                           saturated_filtering = False,
                                           rows_to_plot=None,
                                           num_rows_to_plot = 1,                                           
                                           plot_all_channels = False,
                                           plot_type = 'matplotlib',
                                           invert_SPLG = True,
                                           purely_scattering = False,
                                           specific_subfolder = None,
                                           consider_takeoff_landing = True,
                                           calibration_or_field_campaign = None,
                                           
                                           plot_cross_section_info = False,
                                           shift_by = 'Unperturbed scat',
                                           method_str = 'method_4_str',
                                           
                                           leo_range=[0.01, 0.9],
                                           flexible_mu=False,
                                           flexible_B=False): 
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    
    raw_particle_trace_png_save_folder = plot_config['raw_particle_trace_png_save_folder']
    cross_section_png_save_folder = plot_config['cross_section_png_save_folder']
    
    takeoff_landing_excel_filepath = plot_config['takeoff_landing_excel_filepath']
    takeoff_landing_excel_sheet = plot_config['takeoff_landing_excel_sheet']
    
    igor_detector_info = plot_config['igor_detector_info']
    igor_varnames = plot_config['igor_varnames']
    pysp2_detector_info = plot_config['pysp2_detector_info']
    pysp2_varnames = plot_config['pysp2_varnames']
    pysp2_varnames_rename = plot_config['pysp2_varnames_rename']
    channel_bit_vals = plot_config['channel_bit_vals']
    
    exclude_folders = {'20240315','21360201'}
    
    
    hv.extension('bokeh')
    pn.extension()
    # incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    
    # Map RF to subfolder
    all_subfolders_sorted = sorted(os.listdir(hdf5_folder))  # Assumes consistent sort order
    
    # Get take off and landing times
    df_tkoff_landing = pd.read_excel(takeoff_landing_excel_filepath, sheet_name=takeoff_landing_excel_sheet) if consider_takeoff_landing else None
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # in ['20240528']:
    # for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder))[2:19]):
        if consider_takeoff_landing:
            if subfolder in exclude_folders:
                continue
            rf_index = all_subfolders_sorted.index(subfolder)  # 0-based
            rf_number = rf_index
            rf_number_str = f'RF{rf_number:02d}'  # If you want it to be 1-based
        elif calibration_or_field_campaign is not None:
            if calibration_or_field_campaign == 'Aquadag': 
                rf_number_str = 'Aquadag cal'
            else: 
                rf_number_str = calibration_or_field_campaign
        
        print(f"Subfolder {subfolder} is {rf_number_str}")
        
        netcdf_filename = f"combined_sp2b_{subfolder}.nc"
        netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
        
        igor_grouped_ds = None
        try:
            if os.path.exists(os.path.join(hdf5_folder, subfolder)):
                igor_grouped_ds = hdf5_to_xarray(hdf5_folder, subfolder, igor_detector_info, igor_varnames)
            else:
                print(f"HDF5 subfolder {subfolder} not found in {hdf5_folder}. Proceeding without Igor data.")
        except Exception as e:
            print(f"Could not load igor_grouped_ds for {subfolder}: {e}")

        pysp2_grouped_ds = netcdf_to_xarray(netcdf_filepath, pysp2_detector_info, pysp2_varnames, pysp2_varnames_rename) # PySP2 variables come back from here renamed.
        
        classifications_min_cut = igor_grouped_ds['Classification_MinCut_Spyd'][:]
        classifications_detect_cut = igor_grouped_ds['Classification_DetectCut_Spyd'][:]
        
        classifications_min_cut_int = classifications_min_cut.astype(int)
        classifications_detect_cut_int = classifications_detect_cut.astype(int)
        sphg_peak_ht_pysp2 = pysp2_grouped_ds['SPHG']['PeakHt'][:]
        bblg_bcdiam = igor_grouped_ds['BBLG']['BCdiam'][:]
        
        print("sphg_peak_ht_pysp2 shape:", sphg_peak_ht_pysp2.shape)

        # Filter to rows that match the current flight (subfolder like '20240528')
        if consider_takeoff_landing:
            time_stamp_ea_particle = igor_grouped_ds['TimeStamp_EachParticle'][:]
            df_relevant = df_tkoff_landing[df_tkoff_landing['Date'].astype(str) == subfolder]
            if df_relevant.empty:
                print(f"No matching entry for date {subfolder} in takeoff/landing sheet.")
                return
        
            takeoff_time = df_relevant['Takeoff_Time_SPM'].values[0]
            landing_time = df_relevant['Landing_Time_SPM'].values[0]
            
            if pd.isnull(takeoff_time) or pd.isnull(landing_time):
                print(f"Missing takeoff or landing time for {subfolder}. Skipping.")
                continue
            
            flight_mask = (time_stamp_ea_particle >= takeoff_time) & (time_stamp_ea_particle <= landing_time)
        
        else:
            flight_mask = np.ones(len(classifications_min_cut), dtype=bool)
              
        for var_name, var in zip(
            ['classifications_min_cut', 'incand_sum', 'scat_sum', 'flight_mask'],
            [classifications_min_cut_int, incand_sum, scat_sum, flight_mask]
        ):
            print(f"{var_name}: type={type(var)}")
            if hasattr(var, 'dtype'):
                print(f"    dtype={var.dtype}")
            else:
                print(f"    value={var} (scalar)")
        
        if row_filter is None:
            passed_rows = np.ones(len(classifications_min_cut), dtype=bool)
        else:
            classifications_min_cut_int = np.asarray(classifications_min_cut_int)
            sphg_peak_ht_pysp2 = np.asarray(sphg_peak_ht_pysp2)
            bblg_bcdiam = np.asarray(bblg_bcdiam)
            flight_mask = np.asarray(flight_mask)

            # Handle row_filter as either a string or list
            if isinstance(row_filter, str):
                row_filter = [row_filter]  # convert to list for consistent handling
            
            bit_value_combined = 0
            for ch in row_filter:
                bit_value_combined |= channel_bit_vals[ch]  # Bitwise OR of all selected channels           
            
            if type_row_filter == 'exclusive': # checking that the particle only passed the exact combination of bits defined by bit_value_combined, want only particles that passed exactly a specific combination of channels and optionally filter to only particles that did not trigger incandescence if purely_scattering == 'On'
                if purely_scattering:
                    passed_rows = ((classifications_min_cut_int & bit_value_combined) == bit_value_combined) & ~((classifications_detect_cut_int & incand_sum) > 0) & flight_mask
                else:
                    passed_rows = ((classifications_min_cut_int & bit_value_combined) == bit_value_combined) & flight_mask
            elif type_row_filter == 'any_incand_scat': # selecting any particle that triggered at least one incandescence channel and at least one scattering channel
                passed_rows = ((classifications_min_cut_int & incand_sum) > 0) & ((classifications_min_cut_int & scat_sum) > 0) & (sphg_peak_ht_pysp2 > 1000) & (bblg_bcdiam > 190) & flight_mask
                # passed_rows = ((classifications_detect_cut_int & incand_sum) > 0) & ((classifications_detect_cut_int & scat_sum) > 0) & (sphg_peak_ht_pysp2 > 1000) & flight_mask
            
            # Add filtering for saturated traces (SPHG, SPLG, SCHG, SCLG)
            if saturated_filtering:
                saturated_filter_channels = {'SPHG', 'SPLG', 'SCHG', 'SCLG'}
                for ch in row_filter:
                    if ch in saturated_filter_channels and 'saturated' in igor_grouped_ds[ch]:
                        saturated_vals = igor_grouped_ds[ch]['saturated'][:]
                        passed_rows &= (saturated_vals != 1)
        
        # Get the indices of the True values in passed_rows
        valid_indices = np.flatnonzero(passed_rows)
        
        # Define max_valid_index based on the length of the dataset (ensure it does not exceed the dataset size)
        max_valid_index = len(pysp2_grouped_ds['SCHG']['PartTrace']) - 1  # Replace `ch` with the appropriate key if needed
        
        # Filter valid indices to ensure none exceed max_valid_index
        valid_indices = valid_indices[valid_indices <= max_valid_index]
        
        if rows_to_plot is not None:
           # Use provided indices, but ensure they are in the list of valid indices
           rows_to_plot = np.array(rows_to_plot)
           random_n_rows = rows_to_plot[np.isin(rows_to_plot, valid_indices)]
           if len(random_n_rows) == 0:
               raise ValueError("None of the provided rows_to_plot are valid according to the filters.") 
        else:        
            # Ensure there are enough valid indices to randomly sample
            num_rows_to_plot = min(num_rows_to_plot, len(valid_indices))        
            # Now choose random indices from the valid indices
            random_n_rows = np.random.choice(valid_indices, size=num_rows_to_plot, replace=False)
       
        if plot_all_channels:
            if plot_type == 'hvplot':
                grid= create_trace_plot(random_n_rows, igor_grouped_ds, pysp2_grouped_ds)
                # pn.serve(grid)
                # Show it in browser directly without server
                # pn.panel(grid).show()
                grid.save('trace_plot.html', embed=True)
                print("Saved static HTML plot to 'trace_plot.html'")
            else:
                plot_particle_trace_matplotlib(random_n_rows, 
                                               rf_number_str, 
                                               subfolder, 
                                               igor_grouped_ds, 
                                               pysp2_grouped_ds, 
                                               png_save_folder = raw_particle_trace_png_save_folder, 
                                               row_filter= row_filter, 
                                               type_row_filter = type_row_filter, 
                                               invert_SPLG = invert_SPLG,
                                               save_figure = True,
                                               show_figure = False)
        print('Finished plotting particle traces for all channels')    
        # Now call scat_cross_section_pbp to plot the rows
        if plot_cross_section_info:
            print('Plotting cross sections now')
            cross_section.scat_cross_section_pbp(plot_config, subfolder, random_n_rows, shift_by=shift_by, method_str=method_str, leo_range=leo_range, flexible_mu=flexible_mu, flexible_B=flexible_B)
            
def plot_single_particle_trace(plot_config, subfolder, row):                                        
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    
    igor_detector_info = plot_config['igor_detector_info']
    igor_varnames = plot_config['igor_varnames']
    pysp2_detector_info = plot_config['pysp2_detector_info']
    pysp2_varnames = plot_config['pysp2_varnames']
    pysp2_varnames_rename = plot_config['pysp2_varnames_rename']
    channel_bit_vals = plot_config['channel_bit_vals']    
    
    if subfolder == '20240315':
        rf_number_str = 'ASIA-AQ'
    elif subfolder == '21360201':
        rf_number_str = 'Aquadag'
    else:
        # Map RF to subfolder
        all_subfolders_sorted = sorted(os.listdir(hdf5_folder))  # Assumes consistent sort order
        rf_index = all_subfolders_sorted.index(subfolder)  # 0-based
        rf_number = rf_index
        rf_number_str = f'RF{rf_number:02d}'  # If you want it to be 1-based
    
    print(f"Plotting particle {row} for {subfolder} which is {rf_number_str}")
    netcdf_filename = f"combined_sp2b_{subfolder}.nc"
    netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
        
    igor_grouped_ds = None
    try:
        if os.path.exists(os.path.join(hdf5_folder, subfolder)):
            igor_grouped_ds = hdf5_to_xarray(hdf5_folder, subfolder, igor_detector_info, igor_varnames)
        else:
            print(f"HDF5 subfolder {subfolder} not found in {hdf5_folder}. Proceeding without Igor data.")
    except Exception as e:
        print(f"Could not load igor_grouped_ds for {subfolder}: {e}")

    pysp2_grouped_ds = netcdf_to_xarray(netcdf_filepath, pysp2_detector_info, pysp2_varnames, pysp2_varnames_rename) # PySP2 variables come back from here renamed.
        
    plot_particle_trace_matplotlib(row, 
                                   rf_number_str, 
                                   subfolder, 
                                   igor_grouped_ds, 
                                   pysp2_grouped_ds, 
                                   png_save_folder = None, 
                                   row_filter = None,
                                   type_row_filter = None,
                                   invert_SPLG = True,
                                   save_figure = False,
                                   show_figure = True)
    print(f'Finished plotting particle {row} trace for {subfolder}')
    
def plot_coincident_concavity_particles(plot_config, specific_subfolder = None, type_flag = 'concavity', scat_var = None, n_to_plot = 30):                                            
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    png_save_folder = plot_config['raw_particle_trace_png_save_folder']
    
    igor_detector_info = plot_config['igor_detector_info']
    igor_varnames = plot_config['igor_varnames']
    pysp2_detector_info = plot_config['pysp2_detector_info']
    pysp2_varnames = plot_config['pysp2_varnames']
    pysp2_varnames_rename = plot_config['pysp2_varnames_rename']
    channel_bit_vals = plot_config['channel_bit_vals']

    hdf5_folder = plot_config['hdf5_folder']
    exclude_folders = {'20240315','21360201'}
    
    subfolders = [specific_subfolder] if specific_subfolder else sorted(os.listdir(hdf5_folder))
    
    for idx, subfolder in enumerate(subfolders):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if subfolder not in exclude_folders:
            # Map RF to subfolder
            rf_index = subfolders.index(subfolder)  # 0-based
            rf_number = rf_index
            rf_number_str = f'RF{rf_number:02d}'  # If you want it to be 1-based
        elif subfolder == '20240315':
            rf_number_str = 'ASIA-AQ 20240315'
        elif subfolder == '21360201':
            rf_number_str = 'Aquadag'
            
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            # Search for any file containing '_SP2_PBP' in its name
            matching_file = first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        
            if matching_file:
                hdf5_filepath_PBP = matching_file  # use the first match
                hdf5_filename_PBP = os.path.basename(hdf5_filepath_PBP)
                print(f'Using {hdf5_filename_PBP} for {subfolder}')
            else:
                print(f'No _SP2_PBP file found for {subfolder}')
        
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            netcdf_filename = f"combined_sp2b_{subfolder}.nc"
            netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
            
            igor_grouped_ds = None
            try:
                if os.path.exists(os.path.join(hdf5_folder, subfolder)):
                    igor_grouped_ds = hdf5_to_xarray(hdf5_folder, subfolder, igor_detector_info, igor_varnames)
                else:
                    print(f"HDF5 subfolder {subfolder} not found in {hdf5_folder}. Proceeding without Igor data.")
            except Exception as e:
                print(f"Could not load igor_grouped_ds for {subfolder}: {e}")

            pysp2_grouped_ds = netcdf_to_xarray(netcdf_filepath, pysp2_detector_info, pysp2_varnames, pysp2_varnames_rename) # PySP2 variables come back from here renamed.
            
            # Want to get variables for filtering. Will send igor_grouped_ds and pysp2_grouped_ds to plotting function.
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                classification = hdf['Classification'][:].astype(np.int64)
                scat_concavity_classification = hdf[f'Classification_DoublePeak_Concavity_Scat'][:].astype(np.int64)
                coincidence_flag = hdf[f'Scat_Incand_Coincidence_Flag'][:].astype(bool)
                scat_saturated = hdf[f'{scat_var}_saturated'][:].astype(bool)
                schg_valid  = hdf['SCHG_valid'][:].astype(bool)
                sclg_valid  = hdf['SCLG_valid'][:].astype(bool)
                bbhg_valid  = hdf['BBHG_valid'][:].astype(bool)
                bblg_valid  = hdf['BBLG_valid'][:].astype(bool)
                
                try: # For ARCSIX flights
                    during_flight_flag = hdf['During_Flight_Flag'][:].astype(bool)
                except Exception as e: # For aquadag and ASIA_AQ data
                    print(f'Assuming {subfolder} is not for an ARCSIX flight')               
                    during_flight_flag = np.ones(len(classification), dtype=bool)
            
            scat_ok = schg_valid | sclg_valid
            incand_ok = bbhg_valid | bblg_valid    
            universal_flag = ((classification & incand_sum) > 0) & ((classification & scat_sum) > 0) & (~scat_saturated) & during_flight_flag & scat_ok & incand_ok
            
            if type_flag == 'concavity':
                additional_flag = (scat_concavity_classification > 0)            
            elif type_flag == 'coincidence':
                additional_flag = coincidence_flag == 1
            elif type_flag == 'coincidence and concavity':
                additional_flag = (scat_concavity_classification > 0) & (coincidence_flag == 1)
            else:
                print(f'Do not recognize {type_flag} as a valid option.')
                break
                
            final_flag = (universal_flag) & (additional_flag)
            passed_indices = np.where(final_flag)[0]
            
            num_rows_to_plot = min(n_to_plot, len(passed_indices))        
            # Now choose random indices from the valid indices
            random_n_rows = np.random.choice(passed_indices, size=num_rows_to_plot, replace=False)
            
            plot_particle_trace_matplotlib(random_n_rows, 
                                           rf_number_str,
                                           subfolder, 
                                           igor_grouped_ds, 
                                           pysp2_grouped_ds, 
                                           png_save_folder = png_save_folder, 
                                           row_filter = type_flag,
                                           type_row_filter = None,
                                           invert_SPLG = True,
                                           save_figure = True,
                                           show_figure = False)

            print(f'Finished plotting particle traces for {subfolder}') 

def first_match(pattern):
    matches = glob.glob(pattern)
    
    if len(matches) > 1:
        # Keep only files that contain 'shortened'
        shortened_matches = [m for m in matches if 'shortened' in m]
        if shortened_matches:
            matches = shortened_matches
    
    return matches[0] if matches else None            

def hdf5_to_xarray(hdf5_folder, subfolder, detector_info, varnames):
    subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(subfolder_path) and subfolder.isdigit():
        # Search for any file containing '_SP2_PBP' in its name
        matching_file = first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
    
        if matching_file:
            hdf5_filepath_PBP = matching_file  # use the first match
            hdf5_filename_PBP = os.path.basename(hdf5_filepath_PBP)
            print(f'Using {hdf5_filename_PBP} for {subfolder}')
        else:
            print(f'No _SP2_PBP file found for {subfolder}')
    
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 files.")
            return
        grouped_out = {}
        with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
            # print("Top-level keys in HDF file:", list(hdf.keys()))
            # Want to get classification values.
            try:
                classification_min_cut = hdf['ClassificationMinCut_Spyd'][:]
                classification_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
            except:
                classification_min_cut = hdf['ClassificationByMinCut'][:]
                classification_detect_cut = hdf['Classification'][:]
            if 'TimeStamp_EaPart_Floor' in hdf:
                time_stamp_ea_particle = hdf['TimeStamp_EaPart_Floor'][:]
            elif 'TimeStamp_EachParticle' in hdf:
                time_stamp_ea_particle = hdf['TimeStamp_EachParticle'][:]
            else:
                default_length = len(hdf['BBHG_BCdiam'][:]) if 'BBHG_BCdiam' in hdf else 414850
                time_stamp_ea_particle = np.ones(default_length)
            
            for detector_type, channel_names in detector_info.items():
                for channel in channel_names:
                    out = {}
                    for varname in varnames[detector_type]:
                        key = f'{channel}_{varname}'
                        if key in hdf:
                            data = hdf[key][:]
                            out[varname] = xr.DataArray(data, dims=["index"])
                        else:
                            print(f"Warning: '{key}' not found in file.")
                            continue
                    grouped_out[channel] = xr.Dataset(out)
          
            grouped_out['Classification_MinCut_Spyd'] = xr.DataArray(classification_min_cut, dims=["index"])
            grouped_out['Classification_DetectCut_Spyd'] = xr.DataArray(classification_detect_cut, dims=["index"])
            grouped_out['TimeStamp_EachParticle'] = xr.DataArray(time_stamp_ea_particle, dims=['index'])
            print("Done reading HDF file")

    return grouped_out

def netcdf_to_xarray(filepath, detector_info, varnames, varnames_rename):
    grouped_out = {}
    with xr.open_dataset(filepath, chunks={}) as ds:
        for detector_type, channels in detector_info.items():
            for pysp2_channel_name, igor_channel_name in channels.items():
                out = {}
                for varname, varname_rename in zip(varnames[detector_type],varnames_rename[detector_type]):
                    key = f'{varname}_{pysp2_channel_name}'
                    if key in ds:
                        out[varname_rename] = ds[key]
                    else:
                        print(f"Warning: '{key}' not found in file.")
                        continue
                grouped_out[igor_channel_name] = xr.Dataset(out)
    return grouped_out

def plot_particle_trace_matplotlib(rows, 
                                   rf_number_str, 
                                   date_str, 
                                   igor_grouped_ds, 
                                   pysp2_grouped_ds, 
                                   png_save_folder = None, 
                                   row_filter=None, 
                                   type_row_filter=None, 
                                   invert_SPLG = True, 
                                   save_figure = True, 
                                   show_figure = False):
    #  Plot particle traces and label where PySP2 and Igor are putting:
        # The offset, peak start and end, peak position, peak height, Pk FWHM
        # For the split detector, I want to plot where each is putting the negative peak, split center (where it crosses x axis), positive peak
    # Want to provide time stamp of each particle in title
    time_stamp_ea_particle = igor_grouped_ds['TimeStamp_EachParticle'][:]
    classification_min_cut = igor_grouped_ds['Classification_MinCut_Spyd'][:]
    classification_detect_cut = igor_grouped_ds['Classification_DetectCut_Spyd'][:]
    
    if save_figure:
        # Make sure the directory exists before saving
        if type_row_filter == 'exclusive':
            if isinstance(row_filter, list):
                row_filter_str = '_'.join(row_filter)
            else:
                row_filter_str = str(row_filter)
        elif type_row_filter == 'any_incand_scat':
            row_filter_str = 'Incandescence and Scattering'
        elif type_row_filter == 'concavity_pattern':
            row_filter_str = 'Concavity Pattern'
        else:
            row_filter_str = str(row_filter)
        
        output_dir = os.path.join(png_save_folder, f"Filtered by {row_filter_str}", date_str) #), 'with BC diam')
        os.makedirs(output_dir, exist_ok=True)
    
    channel_order = [
        ['SCHG', 'SCLG'],
        ['BBHG', 'BBLG'],
        ['NBHG', 'NBLG'],
        ['SPLG', 'SPHG']
    ]   
    x_vals = np.linspace(0, 100, 100)
    box_alpha = 0.9
    text_color = 'black'
    text_x_1 = 0.01
    text_x_2 = 0.18
    text_y = 0.98
    fs = 8
    
    if isinstance(rows, int):
        rows = [rows ] # wrap single row in a list
    
    for row in rows:
        time_stamp = time_stamp_ea_particle[row]
        formatted_time = (datetime.min + timedelta(seconds=float(time_stamp))).strftime('%H:%M:%S')
        fig, axes = plt.subplots(len(channel_order), 2, figsize=(20, 4 * len(channel_order)), constrained_layout=True)
        
        title = f'{rf_number_str} {date_str}-Particle #{row}-{time_stamp.item()} SPM-{formatted_time}'

        fig.suptitle(title, fontsize=20, fontweight='bold')
        for i, row_channels in enumerate(channel_order):
            for j, ch in enumerate(row_channels):
                ax = axes[i, j]
                if ch not in pysp2_grouped_ds or ch not in igor_grouped_ds:
                    ax.text(0.5, 0.5, f"No data for {ch}", ha='center', va='center')
                    continue
                
                trace = pysp2_grouped_ds[ch]['PartTrace'][row].values
                if ch == 'SPLG' and invert_SPLG:
                    trace = -trace
                    
                ax.plot(x_vals, trace, color='black', label=f'{ch} Particle Trace')
                ax.set_title(ch)
                ax.set_xlabel('Time')
                ax.set_ylabel('Signal')
                
                # Add Igor and PySP2 lines (red)
                igor = igor_grouped_ds[ch]
                pysp2 = pysp2_grouped_ds[ch]

                def safe_add(varname, color, style, label, vertical=False, offset_varname=None):
                    # Handle Igor
                    if varname in igor:
                        val = igor[varname][row].values.item()
                        if offset_varname and offset_varname in igor:
                            val += igor[offset_varname][row].values.item()
                        if vertical:
                            ax.axvline(x=val, color=color, linestyle=style, linewidth=2, alpha=0.5, label=f'Igor: {label}')
                        else:
                            ax.axhline(y=val, color=color, linestyle=style, linewidth=2, alpha=0.5, label=f'Igor: {label}')
                
                    # Handle PySP2
                    if varname in pysp2:
                        val = pysp2[varname][row].values.item()
                        if offset_varname and offset_varname in pysp2:
                            val += pysp2[offset_varname][row].values.item()
                        if vertical:
                            ax.axvline(x=val, color='blue', linestyle=style, linewidth=2, alpha=0.5, label=f'PySP2: {label}')
                        else:
                            ax.axhline(y=val, color='blue', linestyle=style, linewidth=2, alpha=0.5, label=f'PySP2: {label}')

                if ch in ['SCHG', 'SCLG']:
                    safe_add('FitOffset', 'red', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt', offset_varname='FitOffset')
                    safe_add('FitPeakPos', 'red', 'dotted', 'PeakPos', vertical=True)
                    # Add amplitude and fit position from PySP2
                    safe_add('FitAmpl','blue','solid','FitAmpl', offset_varname='FitOffset')
                    safe_add('FitPos','blue','dashed','FitPos', vertical=True)
                    
                    text_str_igor = f"Igor:\n"
                    try:
                        text_str_igor += f"FitOffset: {igor['FitOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHt: {igor['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakPos: {igor['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakFWHM: {igor['FitPeakFWHM'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakStart: {igor['FitPeakStart'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakEnd: {igor['FitPeakEnd'][row].values.item():.2f}\n"
                        text_str_igor += f"FitSigAtIncand: {igor['FitSigAtIncand'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxB4IncPeakHt: {igor['MaxB4IncPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxB4IncPos: {igor['MaxB4IncPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfRise: {igor['FitPeakHalfRise'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfDecay: {igor['FitPeakHalfDecay'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxPeakHt: {igor['MaxPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxPeakPos: {igor['MaxPos'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        text_str_igor += f"Valid: {igor['valid'][row].values.item():.0f}\n"
                        
                    except:
                        pass
                    text_str_pysp2 = f"PySP2:\n"
                    try:
                        text_str_pysp2 += f"FitOffset: {pysp2['FitOffset'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitAmpl: {pysp2['FitAmpl'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPos: {pysp2['FitPos'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakHt: {pysp2['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakPos: {pysp2['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakFWHM: {pysp2['FitPeakFWHM'][row].values.item():.2f}\n"
                    
                    except:
                        pass
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    ax.text(text_x_2, text_y, text_str_pysp2, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    

                elif ch in ['BBHG', 'BBLG', 'NBHG']:
                    for name, style, orientation in zip(['FitOffset','FitPeakPos','FitPeakEnd', 
                                            'FitPeakHalfDecay', 'FitPeakHalfRise', 'FitPeakStart'], 
                                           ['solid', 'dashed', 'dotted', 'dashdot',
                                            'solid', 'dashed'],
                                           [False, True, True, True, True, True]):
                        safe_add(name, 'red', style, name, vertical=orientation)
                    # For BBHG/BBLG/NBHG
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt', offset_varname='FitOffset')

                    
                    text_str_igor = f"Igor:\n"
                    try:
                        text_str_igor += f"FitOffset: {igor['FitOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHt: {igor['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakPos: {igor['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakStart: {igor['FitPeakStart'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakEnd: {igor['FitPeakEnd'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfRise: {igor['FitPeakHalfRise'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfDecay: {igor['FitPeakHalfDecay'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        text_str_igor += f"BCdiam: {igor['BCdiam'][row].values.item():.0f}\n"
                        text_str_igor += f"Valid: {igor['valid'][row].values.item():.0f}\n"
                        
                    except:
                        pass
                    text_str_pysp2 = f"PySP2:\n"
                    try:
                        text_str_pysp2 += f"FitOffset: {pysp2['FitOffset'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakHt: {pysp2['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakPos: {pysp2['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakStart: {pysp2['FitPeakStart'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakEnd: {pysp2['FitPeakEnd'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakHalfRise: {pysp2['FitPeakHalfRise'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"FitPeakHalfDecay: {pysp2['FitPeakHalfDecay'][row].values.item():.2f}\n"
                    
                    except:
                        pass
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    ax.text(text_x_2, text_y, text_str_pysp2, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))

                elif ch in ['SPHG', 'SPLG']:
                    # Plot Igor-specific locations
                    for name, style, orientation in zip(['CentreSplitPos','FilteredSplitPos','FirstSplitPos','LastSplitPos',
                                            'NegPeakPos','PosPeakPos'],
                                           ['solid', 'dashed', 'dotted', 'dashdot',
                                            'solid', 'dashed'],
                                           [True, True, True, True, True, True]):
                        safe_add(name, 'red', style,name, vertical=orientation)
                    safe_add('NegPeakHt', 'red', 'solid', 'NegPeakHt', offset_varname='BasicOffset')
                    safe_add('PosPeakHt', 'red', 'dotted', 'PosPeakHt', offset_varname='BasicOffset')
                    # Plot PySP2-specific locations
                    for name, style, orientation in zip(['PeakPos','PeakSplitPos'],
                                                                 ['solid', 'dashed'],
                                                                 [True, True]):
                        safe_add(name, 'blue', style, name, vertical=orientation)
                    
                    safe_add('BasicOffset', 'red', 'solid', 'Offset')
                    safe_add('PeakHt', 'blue', 'solid', 'PeakHt', offset_varname='BasicOffset')
                    
                    text_str_igor = f"Igor:\n"
                    try:
                        text_str_igor += f"BasicOffset: {igor['BasicOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"NegPeakHt: {igor['NegPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"NegPeakPos: {igor['NegPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"PosPeakHt: {igor['PosPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"PosPeakPos: {igor['PosPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"CentreSplitPos: {igor['CentreSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FilteredSplitPos: {igor['FilteredSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FirstSplitPos: {igor['FirstSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"LastSplitPos: {igor['LastSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        
                    except:
                        pass
                    text_str_pysp2 = f"PySP2:\n"
                    try:
                        text_str_pysp2 += f"BasicOffset: {pysp2['BasicOffset'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"PeakHt: {pysp2['PeakHt'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"PeakPos: {pysp2['PeakPos'][row].values.item():.2f}\n"
                        text_str_pysp2 += f"PeakSplitPos: {pysp2['PeakSplitPos'][row].values.item():.2f}\n"
                    
                    except:
                        pass
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    ax.text(text_x_2, text_y, text_str_pysp2, color=text_color, fontsize=fs, ha='left', va='top',
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    
                # Add legends
                ax.legend(loc='upper right', fontsize=fs, ncol=2)
                
        # Now need to add the third column, which is for the scattering cross section information.
        
        try:
            # Maximize in Spyder, but only doing this if plot type is 'automatic'
            manager = plt.get_current_fig_manager()
            manager.window.showMaximized()
        except AttributeError:
            pass
        
        if save_figure:
            # Save the figure as PNG with a filename based on the suptitle
            # png_filename = f"RF{rf:02d} {date_str}-Prtcl #{row}-Fltrd {row_filter_str}.png".replace(" ", "_").replace(":", "").replace("-", "_")  # Clean filename
            png_filename = f"Prtcl {row}.png" # Clean filename
            full_path = os.path.join(output_dir, png_filename)
            plt.savefig(full_path, dpi=300)
        
        if show_figure:
            plt.show()
        elif not show_figure:
            plt.close(fig)       
    
def create_trace_plot(rows, igor_grouped_ds, pysp2_grouped_ds):
    channel_order = [
        ['SCHG', 'SCLG'],
        ['BBHG', 'BBLG'],
        ['NBHG', 'NBLG'],
        ['SPHG', 'SPLG']
    ]   
    x_vals = np.linspace(0, 100, 100)
    
    for row in rows:   
        plots = []
        for row_channels in channel_order:
            row_plots = []
            for ch in row_channels:
                if ch not in pysp2_grouped_ds or ch not in igor_grouped_ds:
                    row_plots.append(hv.Text(0, 0, f"No data for {ch}"))
                    continue
                
                trace = pysp2_grouped_ds[ch]['PartTrace'][row].values
                df = pd.DataFrame({'x': x_vals, 'y': trace})
                base_plot = df.hvplot.line(x='x', y='y', color='black', line_width=1, label=f'{ch} Particle Trace').opts(height=200, width=300, title=ch)
    
                overlays = [base_plot]
    
                # Add Igor lines (red)
                igor = igor_grouped_ds[ch]
                pysp2 = pysp2_grouped_ds[ch]
    
                def add_line(data, color, style, label, vertical=False):
                    try:
                        val = data[row].values.item()
                        if vertical:
                            return hv.VLine(val).opts(color=color, line_dash=style, line_width=2, tools=['hover'], tooltip=label)
                        else:
                            return hv.HLine(val).opts(color=color, line_dash=style, line_width=2, tools=['hover'], tooltip=label)
                    except Exception as e:
                        return None
    
                def safe_add(varname, color, style, label, vertical=False):
                    line = add_line(igor.get(varname), color, style, f'Igor: {label}', vertical) if varname in igor else None
                    if line: overlays.append(line)
                    line = add_line(pysp2.get(varname), 'blue', style, f'PySP2: {label}', vertical) if varname in pysp2 else None
                    if line: overlays.append(line)
    
                if ch in ['SCHG', 'SCLG']:
                    safe_add('FitOffset', 'red', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt')
                    safe_add('FitPeakPos', 'red', 'dotted', 'PeakPos', vertical=True)
                    # Add FWHM text box
                    try:
                        igor_fwhm = igor['FitPeakFWHM'][row].values.item()
                        pysp2_fwhm = pysp2['FitPeakFWHM'][row].values.item()
                        text = f"Row {row}\nIgor FWHM: {igor_fwhm:.2f}\nPySP2 FWHM: {pysp2_fwhm:.2f}"
                        overlays.append(hv.Text(5, max(trace)*0.9, text).opts(text_color='gray', fontsize=8))
                    except: pass
    
                elif ch in ['BBHG', 'BBLG', 'NBHG']:
                    for name, style in zip(['FitPeakEnd', 'FitPeakHalfDecay', 'FitPeakHalfRise', 'FitPeakStart'],
                                           ['solid', 'dashed', 'dotted', 'dashdot']):
                        safe_add(name, 'red', style, name, vertical=True)
                    safe_add('FitOffset', 'red', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt')
                    safe_add('FitPeakPos', 'red', 'dotted', 'PeakPos', vertical=True)
                    safe_add('FitOffset', 'blue', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'blue', 'dashed', 'PeakHt')
                    safe_add('FitPeakPos', 'blue', 'dotted', 'PeakPos', vertical=True)
                    for name, style in zip(['FitPeakEnd', 'FitPeakHalfDecay', 'FitPeakHalfRise', 'FitPeakStart'],
                                           ['solid', 'dashed', 'dotted', 'dashdot']):
                        safe_add(name, 'blue', style, name, vertical=True)
    
                elif ch in ['SPHG', 'SPLG']:
                    safe_add('FitOffset', 'red', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt')
                    safe_add('FitPeakPos', 'red', 'dotted', 'PeakPos', vertical=True)
                    safe_add('FilteredSplitPos', 'red', 'dashdot', 'FilteredSplitPos', vertical=True)
                    safe_add('FitOffset', 'blue', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'blue', 'dashed', 'PeakHt')
                    safe_add('FitPeakPos', 'blue', 'dotted', 'PeakPos', vertical=True)
                    safe_add('FilteredSplitPos', 'blue', 'dashdot', 'FilteredSplitPos', vertical=True)
    
                row_plots.append(hv.Overlay(overlays).opts(legend_position='top_left'))
    
            plots.append(row_plots)
    
        grid = pn.GridBox(*[plot for row in plots for plot in row], ncols=2)
    return grid
# %% Create nested folder
def create_nested_folder_flight_dates(file_list_dir, destination_dir):
    # Get all folder names in the source directory
    folder_names = [f for f in os.listdir(file_list_dir) if os.path.isdir(os.path.join(file_list_dir, f))]

    for folder_name in folder_names:
        # Path to the new main folder
        new_flight_folder = os.path.join(destination_dir, folder_name)
        
        # Skip if folder already exists
        if os.path.exists(new_flight_folder):
            print(f"Skipping '{folder_name}' — folder already exists.")
            continue
        os.makedirs(new_flight_folder, exist_ok=True)
        print(f"Created: {new_flight_folder}")

# %% Plot color ratio of BBHG to NBHG to try and see if we can see differences between dust and black carbon
def plot_color_ratio(hdf5_folder, color_ratio_lim):
    fs = 12
    n_cols, n_rows = 5, 4
    max_panels = n_cols * n_rows

    fig1, axs1 = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    fig2, axs2 = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    axs1 = axs1.flatten()
    axs2 = axs2.flatten()

    panel_index = 0

    for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder)), start=1):  # ensure consistent order
        if panel_index >= max_panels:
            break

        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)

        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                color_ratio_hg = hdf['BandRatioHG'][:]
                color_ratio_lg = hdf['BandRatioLG'][:]
                bbhg_peak_ht = hdf['BBHG_FitPeakHt'][:]
                bblg_peak_ht = hdf['BBLG_FitPeakHt'][:]

            # BBHG vs BandRatioHG
            ax1 = axs1[panel_index]
            ax1.scatter(color_ratio_hg, bbhg_peak_ht, c='black', s=2)
            ax1.set_yscale('log')
            ax1.set_xlim(color_ratio_lim[0])
            ax1.set_title(f'RF{j:02d} {subfolder}', fontsize=fs)
            ax1.set_xlabel('HG band ratio')
            ax1.set_ylabel('BBHG peak height')

            # BBLG vs BandRatioLG
            ax2 = axs2[panel_index]
            ax2.scatter(color_ratio_lg, bblg_peak_ht, c='black', s=2)
            ax2.set_yscale('log')
            ax2.set_xlim(color_ratio_lim[1])
            ax2.set_title(f'RF{j:02d} {subfolder}', fontsize=fs)
            ax2.set_xlabel('LG band ratio')
            ax2.set_ylabel('BBLG peak height')

            panel_index += 1

    fig1.suptitle('BBHG Peak Ht vs. HG Band Ratio', fontsize=fs + 4, fontweight='bold')
    fig2.suptitle('BBLG Peak Ht vs. LG Band Ratio', fontsize=fs + 4, fontweight='bold')
    fig1.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig2.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    
def plot_aquadag_color_ratio(aquadag_folder_path, color_ratio_lim):
    fs = 12
    n_cols, n_rows = 2, 1
    max_panels = n_cols * n_rows

    fig1, axs1 = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    axs1 = axs1.flatten()

    hdf5_filename_PBP = f"21360201x002_SP2_PBP.h5"
    hdf5_filepath_PBP = os.path.join(aquadag_folder_path, hdf5_filename_PBP)

    if not os.path.exists(hdf5_filepath_PBP):
        print(f"Skipping {hdf5_filepath_PBP}, missing HDF5 file.")
        return

    with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
        color_ratio_hg = hdf['BandRatioHG'][:]
        color_ratio_lg = hdf['BandRatioLG'][:]
        bbhg_peak_ht = hdf['BBHG_FitPeakHt'][:]
        bblg_peak_ht = hdf['BBLG_FitPeakHt'][:]

    # BBHG vs BandRatioHG
    ax1 = axs1[0]
    ax1.scatter(color_ratio_hg, bbhg_peak_ht, c='black', s=2)
    ax1.set_yscale('log')
    ax1.set_xlim(color_ratio_lim[0])
    ax1.set_xlabel('HG band ratio')
    ax1.set_ylabel('BBHG peak height')

    # BBLG vs BandRatioLG
    ax2 = axs1[1]
    ax2.scatter(color_ratio_lg, bblg_peak_ht, c='black', s=2)
    ax2.set_yscale('log')
    ax2.set_xlim(color_ratio_lim[1])
    ax2.set_xlabel('LG band ratio')
    ax2.set_ylabel('BBLG peak height')

    fig1.suptitle('Aquadag Color Ratio', fontsize=fs + 4, fontweight='bold')    
    fig1.tight_layout(rect=[0, 0.03, 1, 0.95])

    plt.show()

# %% Provide info for any particle (given subfolder and row number and property of interest)
    
def provide_BCdiam(plot_config, subfolder, row):
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    
    if os.path.exists(os.path.join(hdf5_folder, subfolder)):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            # Search for any file containing '_SP2_PBP' in its name
            matching_file = first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        
            if matching_file:
                hdf5_filepath_PBP = matching_file  # use the first match
                hdf5_filename_PBP = os.path.basename(hdf5_filepath_PBP)
                print(f'Using {hdf5_filename_PBP} for {subfolder}')
            else:
                print(f'No _SP2_PBP file found for {subfolder}')
        
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                return
            
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                bbhg_peak_ht = hdf['BBHG_FitPeakHt'][row]
                bhbl_diam = hdf['BHBL_BCdiam'][row]
                
            print(f'BC diam is {bhbl_diam:.2f} nm for particle {row} on {subfolder}\nBBHG peak height is {bbhg_peak_ht:.2f}')
        
def any_particle_property(plot_config, subfolder, row, desired_property):
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    
    if os.path.exists(os.path.join(hdf5_folder, subfolder)):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            # Search for any file containing '_SP2_PBP' in its name
            matching_file = first_match(os.path.join(subfolder_path, '*_SP2_PBP*.h5'))
        
            if matching_file:
                hdf5_filepath_PBP = matching_file  # use the first match
                hdf5_filename_PBP = os.path.basename(hdf5_filepath_PBP)
                print(f'Using {hdf5_filename_PBP} for {subfolder}')
            else:
                print(f'No _SP2_PBP file found for {subfolder}')
        
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                return
            
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
                value = hdf[desired_property][row]
                
            print(f'{desired_property} for particle {row} on {subfolder}: {value:.2f}')    
    