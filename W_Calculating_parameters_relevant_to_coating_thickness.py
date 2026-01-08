# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 13:29:11 2025

@author: eedward5

Using PySP2 functions and other handwritten functions to 
calculate coating thickness.
"""
import pysp2
from pysp2.util.peak_fit import _gaus  # ✅ Use absolute import
from pysp2.util import DMTGlobals
from pysp2.util import leo_fit

from scipy.optimize import curve_fit, minimize_scalar, minimize
from scipy.ndimage import gaussian_filter1d

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import hvplot.xarray # # required for xarray + hvplot
import hvplot.pandas  # This enables df.hvplot
import holoviews as hv
import panel as pn
import h5py
import h5netcdf
import copy
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import miepython as mie
import tempfile
import shutil
import psutil
from datetime import datetime, timedelta
import gc
from openpyxl import load_workbook
import W0_Calculating_laser_beam_intensity_profiles as laser

import Y_Ratio_plots_time_series_poster_prep_ARCSIX_STM_2025 as stm_plot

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

# %% Moving data around to different types for reading, working with, and saving that data.
        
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
    

            



    

    
def hdf5_to_xarray(hdf5_folder, subfolder, detector_info, varnames):
    subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(subfolder_path) and subfolder.isdigit():
        
        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 files.")
            return
        grouped_out = {}
        with h5py.File(hdf5_filepath_PBP, 'r') as hdf:   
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
            # Want to also get classification values.
            classification_min_cut = hdf['ClassificationMinCut_Spyd'][:]
            classification_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
            try:
                time_stamp_ea_particle = hdf['TimeStamp_EaPart_Floor'][:]
            except:
                time_stamp_ea_particle = hdf['TimeStamp_EachParticle'][:]
            
            grouped_out['Classification_MinCut_Spyd'] = xr.DataArray(classification_min_cut, dims=["index"])
            grouped_out['Classification_DetectCut_Spyd'] = xr.DataArray(classification_detect_cut, dims=["index"])
            grouped_out['TimeStamp_EachParticle'] = xr.DataArray(time_stamp_ea_particle, dims=['index'])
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
                                           saturated_filtering = 'off',
                                           rows_to_plot=None,
                                           num_rows_to_plot = 1,                                           
                                           plot_type = 'matplotlib',
                                           invert_SPLG = 'On',
                                           purely_scattering = 'Off',
                                           specific_subfolder = None,
                                           rf_numbers=None,
                                           shift_by = 'Unperturbed scat',
                                           method_str = 'method_4_str'): 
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
    
    
    hv.extension('bokeh')
    pn.extension()
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    scat_sum = 1 | 16
    
    # Map RF to subfolder
    all_subfolders_sorted = sorted(os.listdir(hdf5_folder))  # Assumes consistent sort order
    
    # Get take off and landing times
    df_tkoff_landing = pd.read_excel(takeoff_landing_excel_filepath, sheet_name=takeoff_landing_excel_sheet)
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders:
    # for j, subfolder in enumerate(sorted(os.listdir(hdf5_folder))[2:19]): 
        rf_index = all_subfolders_sorted.index(subfolder)  # 0-based
        rf_number = rf_index + 1  # If you want it to be 1-based
        print(f"Subfolder {subfolder} is RF number {rf_number}")
        
        netcdf_filename = f"combined_sp2b_{subfolder}.nc"
        netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
        igor_grouped_ds = hdf5_to_xarray(hdf5_folder, subfolder, igor_detector_info, igor_varnames)
        pysp2_grouped_ds = netcdf_to_xarray(netcdf_filepath, pysp2_detector_info, pysp2_varnames, pysp2_varnames_rename) # PySP2 variables come back from here renamed.
        
        # Filter to rows that match the current flight (subfolder like '20240528')
        df_relevant = df_tkoff_landing[df_tkoff_landing['Date'].astype(str) == subfolder]
        if df_relevant.empty:
            print(f"No matching entry for date {subfolder} in takeoff/landing sheet.")
            return
        
        takeoff_time = df_relevant['Takeoff_Time_SPM'].values[0]
        landing_time = df_relevant['Landing_Time_SPM'].values[0]
        
        time_stamp_ea_particle = igor_grouped_ds['TimeStamp_EachParticle'][:]
        
        flight_mask = (time_stamp_ea_particle >= takeoff_time) & (time_stamp_ea_particle <= landing_time)
        
        classifications_min_cut = igor_grouped_ds['Classification_MinCut_Spyd'][:]
        classifications_detect_cut = igor_grouped_ds['Classification_DetectCut_Spyd'][:]       
        
        if row_filter is None:
            passed_rows = np.ones(len(classifications_min_cut), dtype=bool)
        else:
            # Handle row_filter as either a string or list
            if isinstance(row_filter, str):
                row_filter = [row_filter]  # convert to list for consistent handling
            
            bit_value_combined = 0
            for ch in row_filter:
                bit_value_combined |= channel_bit_vals[ch]  # Bitwise OR of all selected channels           
            
            if type_row_filter == 'exclusive': # checking that the particle only passed the exact combination of bits defined by bit_value_combined, want only particles that passed exactly a specific combination of channels and optionally filter to only particles that did not trigger incandescence if purely_scattering == 'On'
                if purely_scattering == 'On':
                    passed_rows = ((classifications_min_cut & bit_value_combined) == bit_value_combined) & ~((classifications_detect_cut & incand_sum) > 0) & flight_mask
                else:
                    passed_rows = ((classifications_min_cut & bit_value_combined) == bit_value_combined) & flight_mask
            elif type_row_filter == 'any_incand_scat': # selecting any particle that triggered at least one incandescence channel and at least one scattering channel
                passed_rows = ((classifications_min_cut & incand_sum) > 0) & ((classifications_min_cut & scat_sum) > 0) & flight_mask
            
            # Add filtering for saturated traces (SPHG, SPLG, SCHG, SCLG)
            if saturated_filtering == 'on':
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
        
        if plot_type == 'hvplot':
            grid= create_trace_plot(random_n_rows, igor_grouped_ds, pysp2_grouped_ds)
            # pn.serve(grid)
            # Show it in browser directly without server
            # pn.panel(grid).show()
            grid.save('trace_plot.html', embed=True)
            print("Saved static HTML plot to 'trace_plot.html'")
        else:
            plot_particle_trace_matplotlib(random_n_rows, rf_number, subfolder, igor_grouped_ds, pysp2_grouped_ds, raw_particle_trace_png_save_folder, row_filter, type_row_filter, invert_SPLG = invert_SPLG)
            
        # Now call scat_cross_section_pbp to plot the rows
        scat_cross_section_pbp(plot_config, subfolder, random_n_rows, shift_by=shift_by, method_str=method_str)

def plot_particle_trace_matplotlib(rows, rf_number, date_str, igor_grouped_ds, pysp2_grouped_ds, png_save_folder, row_filter=None, type_row_filter=None, invert_SPLG = 'On'):
    #  Plot particle traces and label where PySP2 and Igor are putting:
        # The offset, peak start and end, peak position, peak height, Pk FWHM
        # For the split detector, I want to plot where each is putting the negative peak, split center (where it crosses x axis), positive peak
    # Want to provide time stamp of each particle in title
    time_stamp_ea_particle = igor_grouped_ds['TimeStamp_EachParticle'][:]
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
    
    output_dir = os.path.join(png_save_folder, f"Filtered by {row_filter_str}", date_str)
    os.makedirs(output_dir, exist_ok=True)
    channel_order = [
        ['SCHG', 'SCLG'],
        ['BBHG', 'BBLG'],
        ['NBHG', 'NBLG'],
        ['SPHG', 'SPLG']
    ]   
    x_vals = np.linspace(0, 100, 100)
    box_alpha = 0.9
    text_color = 'black'
    text_x_1 = 0.01
    text_x_2 = 0.18
    text_y = 0.98
    fs = 8
    
    for row in rows:
        time_stamp = time_stamp_ea_particle[row]
        formatted_time = (datetime.min + timedelta(seconds=float(time_stamp))).strftime('%H:%M:%S')
        fig, axes = plt.subplots(len(channel_order), 2, figsize=(20, 4 * len(channel_order)), constrained_layout=True)
        
        title = f'RF{rf_number:02d} {date_str}-Particle #{row}-{time_stamp.item()} SPM-{formatted_time}'
        fig.suptitle(title, fontsize=20, fontweight='bold')
        for i, row_channels in enumerate(channel_order):
            for j, ch in enumerate(row_channels):
                ax = axes[i, j]
                if ch not in pysp2_grouped_ds or ch not in igor_grouped_ds:
                    ax.text(0.5, 0.5, f"No data for {ch}", ha='center', va='center')
                    continue
                
                trace = pysp2_grouped_ds[ch]['PartTrace'][row].values
                if ch == 'SPLG':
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
        # Save the figure as PNG with a filename based on the suptitle
        # png_filename = f"RF{rf:02d} {date_str}-Prtcl #{row}-Fltrd {row_filter_str}.png".replace(" ", "_").replace(":", "").replace("-", "_")  # Clean filename
        png_filename = f"Prtcl {row}.png" # Clean filename
        full_path = os.path.join(output_dir, png_filename)
        plt.savefig(full_path, dpi=300)
        plt.close(fig)
        # plt.show()        
    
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
    
def plot_cross_section_info(output_png_full_filepath, cross_section_dict, 
                            purely_scattering,
                            m, wavelength, 
                            zero_deriv_intervals = None, best_N = None):
    lw = 4
    lw2 = 2
    fs = 14
    fs2 = 10
    xlim = [0, 100]
    colors = ['gray','pink','blue','purple','green']
    
    scat_cross_sect_theory = cross_section_dict['theoretical_cross_section_based_on_igor_diameter']
    diam = cross_section_dict['diam_from_igor']
    
    shifted_beam_profile = cross_section_dict['laser_panel_params']['shifted_profile']
    
    incand_trace = cross_section_dict['incand_split_panel_params']['incand_trace']
    split_trace = cross_section_dict['incand_split_panel_params']['split_trace']
    
    scat_trace = cross_section_dict['scat_panel_params']['scat_trace_original']
    unperturbed_scat_profile = cross_section_dict['scat_panel_params']['unperturbed_scat_profile']
    
    scat_cross_section = cross_section_dict['scat_cross_section']
    
    time_stamp = cross_section_dict['time_stamp']
    fig_title = cross_section_dict['fig_title']
    
    if best_N is not None:
        unperturbed_at_N = unperturbed_scat_profile[best_N]
        unperturbed_at_max = np.nanmax(unperturbed_scat_profile)
    
    # If purely scattering, find the cross section at the center of the center of the scattering profile and use this to find diameter.
    if purely_scattering is True:
        max_idx = np.argmax(scat_trace)
        scat_cross_sect_at_max = scat_cross_section[max_idx]
        
        d, r = find_r_given_scat_cross_sect(scat_cross_sect_at_max, wavelength, m, d_guess = diam)
    
    # scat_trace_range = [(np.nanmin(unperturbed_scat_profile)-1), (np.nanmax(unperturbed_scat_profile)+50)]
    scat_trace_range = [(np.nanmin(scat_trace)-1), (np.nanmax(scat_trace)+50)]
    cross_section_range = [np.nanpercentile(scat_cross_section,5), 
                            np.nanpercentile(scat_cross_section,95)]
    if purely_scattering is False:
        incand_split_range = [min(np.nanmin(incand_trace), np.nanmin(split_trace))-10,
                         max(np.nanmax(incand_trace), np.nanmax(split_trace))+10]
    else:
        incand_split_range = [np.nanmin(split_trace)-10, np.nanmax(split_trace)+10]
    
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), constrained_layout=True)
    fig.suptitle(fig_title, fontsize=fs, fontweight='bold')
    axs = axes.flatten()
    
    axs[0].plot(time_stamp, np.squeeze(shifted_beam_profile), color='red', linewidth=lw)
    axs[0].set_ylim([0,1.01])
    axs[0].set_xlim(xlim)
    axs[0].set_xlabel('Time (relative)')
    axs[0].set_ylabel('Intensity')
    
    axs[1].plot(time_stamp, incand_trace, color='black', linewidth=lw)
    axs[1].plot(time_stamp, split_trace, color='green', linewidth=lw)
    axs[1].set_ylim(incand_split_range)
    axs[1].set_xlim(xlim)
    axs[1].set_xlabel('Time (relative)')
    axs[1].set_ylabel('Signal')
    axs[1].text(0.02,0.9, f"Purely scattering: {purely_scattering}\nDiam from Igor: {diam:.2f} nm", transform=axs[1].transAxes, ha='left', va='top', fontsize=fs2)
    
    axs[2].plot(time_stamp, scat_trace, color='blue', linewidth=lw)
    axs[2].plot(time_stamp, unperturbed_scat_profile, color='orange', linewidth=lw, linestyle = '--')
    axs[2].set_ylim(scat_trace_range)
    axs[2].set_xlim(xlim)
    axs[2].set_xlabel('Time (relative)')
    axs[2].set_ylabel('Scattering signal')
    if best_N is not None:
        axs[2].axvline(x=best_N, color='black', linewidth=lw2, linestyle='--')
        axs[2].text(0.9, 0.9, f'LEO fit to N = {best_N}\nUnperturbed profile at N = {unperturbed_at_N:.2f}\nUnperturbed profile at max = {unperturbed_at_max:.2f}',
                transform=axs[2].transAxes, ha='right', va='top', fontsize=fs2)        
    
    axs[3].plot(time_stamp, np.squeeze(scat_cross_section), color='cyan', linewidth=lw)
    axs[3].set_ylim(cross_section_range)
    axs[3].set_xlim(xlim)
    axs[3].set_xlabel('Time (relative)')
    axs[3].set_ylabel('Scattering cross section')
    axs[3].axhline(y=scat_cross_sect_theory, color='black', linewidth=lw2, label=f"Purely scattering: {purely_scattering}\nTheoretical scattering cross section: {scat_cross_sect_theory:.2f}")
    if purely_scattering is True:
        axs[3].text(0.25,0.9, f'Diam = {d:.2f} based on cross section of {scat_cross_sect_at_max:.0f} and RI of {m}.', transform=axs[3].transAxes, ha='left',va='top', fontsize=fs2)
    # axs[3].legend()
    
    if zero_deriv_intervals:
        for i, interval in enumerate(zero_deriv_intervals):
            color = colors[i % len(colors)] # cycle if more than len(colors)
            start = interval[0].item() if hasattr(interval[0], "item") else interval[0]
            end = interval[-1].item() if hasattr(interval[-1], "item") else interval[-1]
            axs[3].axvspan(start, end, color=color, alpha=0.3)
            
    plt.savefig(output_png_full_filepath, dpi=300)
    plt.close(fig)
            
          
    
# %% Functions to calculate scattering cross sections.
# Written on 6/4/2025

def stored_sigma_calculated_sigma(plot_config):
    import pandas as pd
    import xarray as xr
    import numpy as np
    import os
    import re

    beam_folder = plot_config['beam_folder']
    subfolders = sorted(os.listdir(beam_folder))

    sigma_rows = []

    for j, subfolder in enumerate(subfolders, start=1):  # j is RF number
        subfolder_path = os.path.join(beam_folder, subfolder)

        row = {'RF': j}

        for method in ['SCHG', 'SCLG']:
            channel_path = os.path.join(subfolder_path, method)
            if not os.path.isdir(channel_path):
                continue

            nc_files = sorted(
                [f for f in os.listdir(channel_path) if f.endswith(".nc")],
                key=lambda x: int(re.search(r'_(\d+)\.nc$', x).group(1))
            )

            for idx, nc_file in enumerate(nc_files, start=1):  # idx: Method_1, Method_2, ...
                nc_filepath = os.path.join(channel_path, nc_file)

                sigma_stored = np.nan
                sigma_calculated = np.nan

                try:
                    with xr.open_dataset(nc_filepath, decode_times=False) as ds:
                        if 'Median_coefs' in ds:
                            sigma_stored = np.squeeze(ds['Median_coefs'].values)[2]
                            med_beam_profile = ds['Median_trace'].values
                            time_stamp = ds['columns'].values
                        elif 'coefs' in ds: # Dealing with Method 4, ally from PySP2
                            sigma_stored = np.squeeze(ds['coefs'].values)[2]
                            med_beam_profile = np.squeeze(ds['beam_profile'].values)
                            time_stamp = ds['column'].values
                            
                        sigma_calculated = compute_sigma_weighted(time_stamp, med_beam_profile)

                except Exception as e:
                    print(f"Failed to read {nc_filepath}: {e}")

                # Add to row with a unique method ID
                row[f'{method}_Method_{idx}_Stored'] = sigma_stored
                row[f'{method}_Method_{idx}_Calculated'] = sigma_calculated

        sigma_rows.append(row)

    # Final DataFrame
    df = pd.DataFrame(sigma_rows)
    return df

def compute_sigma_weighted(x, fx, mu=None):
    try:
        fx = fx / np.sum(fx)  # Ensure normalization (just in case)
        
        if mu is None:
            mu = x[np.argmax(fx)]  # Estimate mu as the location of peak
        
        sigma_squared = np.sum(fx * (x - mu)**2)
        sigma = np.sqrt(sigma_squared)
        return sigma
    except Exception as e:
        print(f"Could not calculate sigma for beam profile.\nError: {e}\n")
        print(f"Beam profile: {fx}")
        return None

def gaussian_fixed_B_sigma(t, A, mu, B, sigma): # Redundant with 'gaussian_with_offset' above on line ~812
    return B + A * np.exp(-((t - mu) ** 2) / (2 * sigma **2))

def replace_with_gaussian_fixed_sigma(smoothed_trace, time_stamp, sigma, N=20):
    t_fit = time_stamp[:N]
    y_fit = smoothed_trace[:N]

    # Rough guess: set A from max, mu just outside range, small sigma
    A0 = np.nanmax(smoothed_trace)
    mu0 = time_stamp[np.argmax(smoothed_trace)]  # Peak is beyond the first 20
    B = smoothed_trace[0]

    try:
        # Fit A and mu, with fixed B and sigma
        popt, _ = curve_fit(
            lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
            t_fit,
            y_fit,
            p0=[A0, mu0],
            bounds=([0, time_stamp[0]], [np.inf, time_stamp[-1]])  # Optional bounds first set are lower bounds for A and mu, respectively, second set are for upper bounds, respectively
            )
        A_fit, mu_fit = popt

        y_model = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
        new_trace = smoothed_trace.copy()
        new_trace[:N] = y_fit
        return new_trace
    except RuntimeError:
        print("Gaussian fit failed for leading edge")
        return smoothed_trace

def fit_leading_edge(scat_trace, med_beam_profile, time_stamp, leo_end_guess = None, max_points=60):
    target_threshold = 0.5 # 0.01
    B = scat_trace[0]
    # Note scat_trace is alreayd adjusted to start at y=0. B = 0.
    # First step is to calculate width of med_beam_profile
    sigma = compute_sigma_weighted(time_stamp, med_beam_profile) # On 6/13/2025: I do not like this compute sigma funciton, recommend not using it!
    
    # smoothed_trace = gaussian_filter1d(scat_trace, sigma=sigma) # Use the sigma value I just calculated.  
    # # Clean up first 20 points to be Gaussian
    # smoothed_trace_gaussian_20 = replace_with_gaussian_fixed_sigma(smoothed_trace, time_stamp, sigma, N=20)
    # final_scat_trace = smoothed_trace_gaussian_20
    
    final_scat_trace = scat_trace
    
    A0 = np.nanmax(final_scat_trace) # Initialize guess as the max of the scattering trace
    mu0 = time_stamp[np.argmax(final_scat_trace)] # Initialize guess for location of the max as the max location of the scattering trace.
    print(f"Initial guess (from smoothed trace gaussian first 20 points): A0 = {A0:.2f}, mu0 = {mu0:.2f}")    
    
    # Determine start_pos_guess automatically if not given:
    if leo_end_guess is None:
        threshold = 0.005 * A0 # Initialize guess at 0.5% of max of smoothed scattering trace set at zero.
        print(f"Initial for 1% of A = {threshold}")
        indices_above_threshold = np.where(final_scat_trace > threshold)[0]
        leo_end_guess = indices_above_threshold[0] if len(indices_above_threshold) > 0 else 18
    print(f"Initial LEO end of fit position: {leo_end_guess}\nFinal scat trace at {leo_end_guess} is {final_scat_trace[leo_end_guess]}")
    
    best_fit = None
    best_diff = np.inf
    
    for N in range(leo_end_guess + 1, max_points + 1):
        t_fit = time_stamp[:N]
        y_fit = final_scat_trace[:N]
        
        try:
           # Fit A and mu, with fixed B and sigma
            popt, _ = curve_fit(
                lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
                t_fit,
                y_fit,
                p0=[A0, mu0],
                bounds=([A0, time_stamp[0]], [np.inf, mu0 + 5])  # Optional bounds first set are lower bounds for A and mu, respectively, second set are for upper bounds, respectively
            )
            A_fit, mu_fit = popt
            
            # Skip if this N extends past the peak
            if N >= np.searchsorted(time_stamp, mu_fit):
                print(f"Skipping N={N}: exceeds mu_fit = {mu_fit:.2f}")
                continue
            elif mu_fit > mu0 + 15:
                print(f"Skipping N={N}: mu_fit = {mu_fit:.2f} exceeds mu0 + 15 (mu0 = {mu0}")
                continue
                
            # Evaluate the fit curve
            y_model = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
            
            # Check if the last point in the model is <=1% of A
            tail_val = y_model[-1]
            target = target_threshold * A_fit
            diff = abs(tail_val - target)
            print(f"N={N}: A = {A_fit:.2f}, mu = {mu_fit:.2f}, tail = {tail_val:.4f}, diff = {diff:.6f}")
            
            if diff < best_diff:
                best_diff = diff
                best_fit = (A_fit, mu_fit, sigma)
                best_N = N
                
        except RuntimeError:
            print(f"Fit failed at N={N}")
            
    if best_fit is not None:
        A_best, mu_best, sigma_best = best_fit
        print(f"\nBest fit found: A = {A_best:.2f}, mu = {mu_best:.2f}, sigma = {sigma_best:.2f}, tail ~ {0.01*A_best:.4f}\nN used: {best_N}")
        return best_N, A_best, mu_best, sigma_best, B
    else:
        print(f"No acceptable fit found within max points = {max_points}.")
        return None, None, None, sigma, B
    
def plot_gaussian_fits(plot_info, title=None):
    """
    Plots the scattering trace, the portion of the Gaussian over the masked leading edge (bold black),
    and the full fitted Gaussian (orange dashed).
    """
    plt.figure(figsize=(8, 5))

    # Plot the full scattering trace
    plt.plot(plot_info['Full_scat_trace']['x_vals'],
             plot_info['Full_scat_trace']['y_vals'],
             color='blue', label='Scattering Trace')

    # Plot the Gaussian fit over the masked region
    plt.plot(plot_info['Gaussian_over_masked_period']['x_vals'],
             plot_info['Gaussian_over_masked_period']['y_vals'],
             color='black', linewidth=2.5, label='Gaussian Fit (masked region)')

    # Plot the full Gaussian
    plt.plot(plot_info['Gaussian_fitted_to_leading_edge']['x_vals'],
             plot_info['Gaussian_fitted_to_leading_edge']['y_vals'],
             color='orange', linestyle='--', label='Gaussian Fit (full)')

    plt.xlabel("Time (µs)")
    plt.ylabel("Scattering Signal (arb. units)")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    

def fit_leading_edge_prioritize_trace_alignment(scat_trace, laser_params, start_threshold=0.01, end_threshold=0.2, visualize_fit=False):
    sigma = laser_params['sigma']
    B = laser_params['B']
    time_stamp = laser_params['time_stamp']
    
    if not np.isfinite(sigma) or sigma <= 0:
        print("Warning: Invalid sigma from beam profile.")
        return None
    
    A0 = np.nanmax(scat_trace) # Initialize guess as the max of the scattering trace
    if not np.isfinite(A0) or A0 <= 0:
        print("Warning: Invalid A0 (max of scattering trace).")
        return None
    
    mu0_index = np.nanargmax(scat_trace)
    mu0 = time_stamp[mu0_index] 
    
    print(f"Initial guess: A0 = {A0:.2f}, mu0 = {mu0:.2f}")
    
    # Create a mask for values between 5% and 20% of max, **AND** before the peak
    trace_before_peak = scat_trace[:mu0_index]
    time_before_peak = time_stamp[:mu0_index]
    
    # Define leading edge cutoff
    leading_edge_mask = (
        (trace_before_peak >= A0 * start_threshold) & 
        (trace_before_peak <= A0 * end_threshold)
        )
        
    t_fit = time_before_peak[leading_edge_mask]
    y_fit = trace_before_peak[leading_edge_mask]
    
    if len(t_fit) < 4:
        print("Not enough points for fitting (need at least 4). Skipping.")
        print(f"Scat trace: {scat_trace}")
        print(f"Scat trace max: {np.nanmax(scat_trace)}, Time of scat trace max: {time_stamp[np.argmax(scat_trace)]}")
        print(f"Laser sigma: {sigma}")
        print(f"Trace before peak: {trace_before_peak}")
        print(f"t_fit: {t_fit}, y_fit: {y_fit}")
        return None
    
    # B = scat_trace[0] # Have decided to work with B of laser trace on 6/13/2025, I can always go back to what I had before here.
    if not np.isfinite(B) or B < 0:
        print(f"Correcting B = {B} to 0.")
        B = 0  
    
    print(f"Considering {len(t_fit)} values for gaussian fit.\nTimes: {t_fit}\nScat values: {y_fit}\nB = {B}")
        
    try:
       # Fit A and mu, with fixed B and sigma
        popt, _ = curve_fit(
            lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
            t_fit,
            y_fit,
            p0=[A0, mu0],
            bounds=([A0 * 0.3, time_stamp[0]], [np.inf, mu0 + 5])  # Optional bounds first set are lower bounds for A and mu, respectively, second set are for upper bounds, respectively
        )
        A_fit, mu_fit = popt
        gaussian_over_masked_period = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
        gaussian_fitted_to_leading_edge = gaussian_fixed_B_sigma(time_stamp, A_fit, mu_fit, B, sigma)
        print(f"A_fit = {A_fit}\nMu_fit = {mu_fit}")
        
        return_dict = {
            'A_fit': A_fit,
            'mu_fit': mu_fit,
            'sigma_fit': sigma,
            'B_fit': B,
            'unperturbed_scat_profile': gaussian_fitted_to_leading_edge
            }
        
        plot_info = {
            'Full_scat_trace': {'x_vals': time_stamp, 'y_vals': scat_trace},
            'Gaussian_over_masked_period': {'x_vals': t_fit, 'y_vals': gaussian_over_masked_period},
            'Gaussian_fitted_to_leading_edge': {'x_vals': time_stamp, 'y_vals': gaussian_fitted_to_leading_edge}
            }
        
        if visualize_fit:
            plot_gaussian_fits(plot_info)
        
        return return_dict
            
    except Exception as e:
        print(f"Fitting failed: {e}")
        return None, None, None 
    
def fit_leading_edge_variable_offset(scat_trace, med_beam_profile, time_stamp):
    def loss_func_slope_weighted(params, t, y, sigma):
        A, mu, B = params
        model = B + A * np.exp(-((t - mu) ** 2) / (2 * sigma ** 2))
        slope_weight = np.abs(np.gradient(y, t))
        return np.sum(slope_weight * (model - y)**2)
    
    # Here I optimize based on total error between scattering trace and gaussian profile based on the scattering trace for the first N values up to 20% of the max scattering value.
    start_threshold = 0.5 # Instead of considering the whole left tail of the scattering shape, start when the scattering values are X% of the max.
    end_threshold = 0.9
    # First step is to calculate width of med_beam_profile
    sigma = compute_sigma_weighted(time_stamp, med_beam_profile)
    
    A0 = np.nanmax(scat_trace) # Initialize guess as the max of the scattering trace
    mu0_index = np.nanargmax(scat_trace)
    mu0 = time_stamp[mu0_index] 
    
    print(f"Initial guess: A0 = {A0:.2f}, mu0 = {mu0:.2f}")
    
    # Create a mask for values between 5% and 20% of max, **AND** before the peak
    trace_before_peak = scat_trace[:mu0_index]
    time_before_peak = time_stamp[:mu0_index]
    
    # Define leading edge cutoff
    leading_edge_mask = (trace_before_peak >= A0 * start_threshold) & (trace_before_peak <= A0 * end_threshold)
        
    t_fit = time_before_peak[leading_edge_mask]
    y_fit = trace_before_peak[leading_edge_mask]
    B0 = y_fit[0]
    
    print(f"Considering {len(t_fit)} values for gaussian fit.\nTimes: {t_fit}\nScat values: {y_fit}")
    
    try:
       # Fit A and mu, with fixed B and sigma
        result = minimize(
            loss_func_slope_weighted,
            x0=[A0, mu0, B0],
            args=(t_fit, y_fit, sigma),
            bounds=[(A0 * 0.3, A0 * 2), (time_stamp[0], mu0 + 5), (-A0*0.3, A0*0.3)]
            )
        
        if not result.success:
            print("Optimization failed:", result.message)
            return None, None, None

        A_fit, mu_fit, B =  result.x
        gaussian_over_masked_period = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
        gaussian_fitted_to_leading_edge = gaussian_fixed_B_sigma(time_stamp, A_fit, mu_fit, B, sigma)
        print(f"A_fit = {A_fit}\nMu_fit = {mu_fit}\nSigma = {sigma}")
        
        plot_info = {
            'Full_scat_trace': {'x_vals': time_stamp, 'y_vals': scat_trace},
            'Gaussian_over_masked_period': {'x_vals': t_fit, 'y_vals': gaussian_over_masked_period},
            'Gaussian_fitted_to_leading_edge': {'x_vals': time_stamp, 'y_vals': gaussian_fitted_to_leading_edge}
            }
        
        plot_gaussian_fits(plot_info)
        
        return A_fit, mu_fit, gaussian_fitted_to_leading_edge
            
    except Exception as e:
        print(f"Fitting failed: {e}")
        return None, None, None

def find_r_given_scat_cross_sect(scat_cross_section, wavelength, m, d_guess=113, difference_threshold=0.1):
    def objective(d):
        r = d / 2
        _, qsca, _, _ = mie.efficiencies(m, d, wavelength)  
        sigma = np.pi * r**2 * qsca
        return abs(sigma - scat_cross_section)

    result = minimize_scalar(objective, bounds=(10, 1000), method='bounded')
    
    if result.success and result.fun < difference_threshold:
        d_optimized = result.x
        return d_optimized, d_optimized / 2  # return both diameter and radius
    else:
        raise RuntimeError("Optimization failed or did not meet threshold.")    

def find_zero_derivative_intervals(scat_cross_section, time_stamp, min_length=8, max_length=100, threshold=0.1):
    deriv = np.gradient(scat_cross_section)
    is_flat = np.abs(deriv) < threshold # This creates a Boolean array (same length), with True where the absolute derivative is below the threshold (i.e., flat), and False elsewhere.

    intervals = []
    start_idx = None
    for i, val in enumerate(is_flat): # loops through is_flat, marking where a flat region starts and ends.
        if val and start_idx is None: # If val = True and start_idx is not None, i increments and nothing else happens.
            start_idx = i
        elif not val and start_idx is not None: # i increases until we get a 'False' in val 
            length = i - start_idx
            if min_length <= length <= max_length:
                intervals.append(time_stamp[start_idx:i])
            start_idx = None
    # Check if a flat interval continues to the end
    if start_idx is not None and min_length <= len(is_flat) - start_idx <= max_length: # If the run of True values is between min_length and max_length, the corresponding time window is saved.
        intervals.append(time_stamp[start_idx:])

    if not intervals:
        print("No stable scattering cross-section regions found (derivative ~ 0 for 8-100 time steps).")
    return intervals

def fit_scat_trace_to_gaussian(scat_trace, time_stamp, I_sigma):
    amp_guess = np.nanmax(scat_trace)
    mu_guess = time_stamp[np.nanargmax(scat_trace)]
    sigma_guess = I_sigma
    B_guess = scat_trace[0]
    
    x = time_stamp
    y = scat_trace
    
    initial_guess = [amp_guess, mu_guess, sigma_guess, B_guess]
    
    try:
        popt, _ = curve_fit(laser.gaussian_with_offset, x, y, p0=initial_guess)
        fitted_curve = laser.gaussian_with_offset(time_stamp, *popt)
    except RuntimeError:
        print("Fit failed. Returning NaNs.")
        popt = [np.nan, np.nan, np.nan, np.nan]
        fitted_curve = np.full_like(time_stamp, np.nan)
        
    return_dict = {
        'coefs': np.array(popt),
        'gaussian_profile': fitted_curve
        }

    return return_dict  # [amplitude, peakpos, width, base] and gaussian profile


def scat_cross_section_pbp(plot_config, 
                           subfolder, 
                           rows,
                           shift_by='Unperturbed scat',
                           method_str = 'method_4_str'):
    
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    beam_folder = plot_config['beam_folder']
    beam_str = plot_config['beam_str_all_methods']

    cross_section_png_save_folder = plot_config['cross_section_png_save_folder']
    
    min_peak_heights = plot_config['min_peak_heights']
    ref_idx_bc = plot_config['ref_idx_bc']
    ref_idx_coating = plot_config['ref_idx_coating']
    method_str = plot_config[method_str]

    # netcdf_folder has all the combined pysp2 information
    min_schg_peakht = min_peak_heights['DetectCutSCHG']
    min_sclg_peakht = min_peak_heights['DetectCutSCLG']
    min_bbhg_peakht = min_peak_heights['DetectCutBBHG']
    min_bblg_peakht = min_peak_heights['DetectCutBBLG']
    min_nbhg_peakht = min_peak_heights['DetectCutNBHG']
    
    incand_sum = 2 | 4 | 32 # Cannot use NBLG because I will want to compate to diameter from calibration.
    schg_bit = 1
    sclg_bit = 16
    bbhg_bit = 2
    bblg_bit = 32
    wavelength = 1064
    time_stamp = np.arange(100)
    
    min_deriv_length = 8
    max_deriv_length = 100
    
    bc_mre = ref_idx_bc[0]
    bc_mim = ref_idx_bc[1]
    m_bc = bc_mre - 1.0j * bc_mim
    
    coating_mre = ref_idx_coating[0]
    coating_mim = ref_idx_coating[1]
    m_coating = coating_mre - 1.0j * coating_mim
    
    hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
    netcdf_filepath = os.path.join(combined_netcdf_folder, f"combined_sp2b_{subfolder}.nc")
    output_png_subfolder = os.path.join(cross_section_png_save_folder, subfolder)
    os.makedirs(output_png_subfolder, exist_ok=True)  # Create the folder if it doesn't exist
    
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(hdf5_subfolder_path) and os.path.isfile(netcdf_filepath) and subfolder.isdigit():
        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            return
        
        for row in rows:        
            fig_title = f"{subfolder}-Particle {row}"
            output_png_filename = f'Particle_{row}.png'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # First thing I need to do is get the classification for this particle to tell me which beam profile to use
                classification = hdf['ClassificationDetectCut_Spyd'][:][row]
                schg_saturated = hdf['SCHG_saturated'][:][row]
                bbhg_saturated = hdf['BBHG_saturated'][:][row]
                
                if ((classification & schg_bit) > 0) and (schg_saturated == 0):
                    scat_var = 'SCHG'
                    print('Using SCHG for scattering')
                elif (schg_saturated == 1) and ((classification & sclg_bit) > 0):
                    scat_var = 'SCLG'
                    print('Using SCLG for scattering')
                else:
                    print("Warning: No valid scattering channel found.")
                    return
                
                beam_filepath = os.path.join(beam_folder, subfolder, scat_var, beam_str)
                print(f"Using {beam_filepath} for laser intensity.")
                    
                if ((classification & bbhg_bit) > 0) and (bbhg_saturated == 0):
                    purely_scattering = False
                    incand_var = 'BBHG'
                    incand_ch = 'ch1'
                    print('Using BBHG for incandescence')
                    scat_incand_folder = 'Incand'
                elif (bbhg_saturated == 1) and ((classification & bblg_bit) > 0):
                    purely_scattering = False
                    incand_var = 'BBLG'
                    incand_ch = 'ch5'
                    print('Using BBLG for incandescence')
                    scat_incand_folder = 'Incand'
                else: # There is no incandescence
                    purely_scattering = True
                    incand_var = None
                    incand_ch = 'ch1'
                    print("Warning: No valid incandescence channel found.")
                    scat_incand_folder = 'Purely Scat'
                
                output_dir = os.path.join(output_png_subfolder, scat_incand_folder)
                os.makedirs(output_dir, exist_ok=True)
                output_png_full_filepath = os.path.join(output_dir, output_png_filename)                
                
                scat_peak_pos_str = f"{scat_var}_FitPeakPos"
                scat_offset_str = f"{scat_var}_FitOffset"
                scat_data_str = f"{scat_var}_Data_PySP2"
                
                # Get scat_var info:
                scat_peak_pos = hdf[scat_peak_pos_str][:][row]
                scat_offset = hdf[scat_offset_str][:][row]
                scat_trace = hdf[scat_data_str][:][row]
                
                if incand_var:
                    # Want to get BC diameter for this particle
                    diam = hdf[f"{incand_var}_BCdiam"][:][row]
                    m = m_bc
                    print(f"BC diameter based on Igor calibraton: {diam:.2f} nm\nUsing refractive index of {m}")
                    
                else:
                    # Want to get scattering diameter for this particle
                    diam = hdf[f"{scat_var}_OptDiam"][:][row]
                    m = m_coating
                    print(f"Scatt diameter based on Igor calibraton: {diam:.2f} nm")
                
                r = diam/2
                x = (2 * np.pi * r)/wavelength
                _, qsca, _, _ = mie.efficiencies(m, diam, wavelength)
                scat_cross_sect_theory = np.pi * r**2 * qsca
                    
            # Get incandescent and split trace
            with xr.open_dataset(netcdf_filepath, decode_times=False) as ds:
                incand_trace = ds[f'Data_{incand_ch}'].values[row]
                incand_offset = ds[f'Base_{incand_ch}'].values[row]
                
                split_trace = ds['Data_ch7'].values[row]
                split_pos = ds['PkSplitPos_ch7'].values[row]
            
            # Before gaussian calculations, deal with offset
            incand_trace = incand_trace - incand_offset
            scat_trace = scat_trace - scat_offset
            
            # Get beam profile
            with xr.open_dataset(beam_filepath, decode_times=False) as ds:
                gaussian = ds['median_trace_forced_gaussian'].isel(method=method_str).values  # shape (method, columns)
                coefs = ds['median_coefs'].isel(method=method_str).values                      # shape (method, 4)
                r2 = ds['r_squared_gaussian_fit'].isel(method=method_str).values              # shape (method,)
                split2center = ds['median_split2center'].isel(method=method_str).values                            
            
            laser_dict = {
                'amp': coefs[0].item(),
                'original_mu': coefs[1].item(),
                'sigma': coefs[2].item(),
                'B': coefs[3].item(),
                'original_profile': gaussian,
                }

            # Fit scat trace to a gaussian shape.
            scat_params_dict = fit_scat_trace_to_gaussian(scat_trace, time_stamp, coefs[2].item()) # coefs[2].item() gives me sigma from the laser intensity profile
            
            scat_dict = {
                'amp': scat_params_dict['coefs'][0],
                'mu': scat_params_dict['coefs'][1],
                'sigma': scat_params_dict['coefs'][2],
                'B': scat_params_dict['coefs'][3],
                'scat_trace_original': scat_trace,
                'scat_trace_gaussian': scat_params_dict['gaussian_profile']
                }
            
            try:
                # best_N, A_fit, mu_fit, sigma, B = fit_leading_edge(scat_trace, med_beam_profile, time_stamp)
                # unperturbed_scat_profile = gaussian_fixed_B_sigma(time_stamp, A_fit, mu_fit, B, sigma) # sigma comes from beam shape profile
                fit_info = fit_leading_edge_prioritize_trace_alignment(scat_trace, laser_dict)
                # A_fit, mu_fit, unperturbed_scat_profile = fit_leading_edge_variable_offset(scat_trace, med_beam_profile, time_stamp)
            except Exception as e:
                print(f"Fitting failed: {e}")
                continue
            
            if fit_info is None:
                print("Warning: unperturbed_scat_profile is None!")
                print(f"fig_title = {fig_title}")
                continue
            else:
                unperturbed_scat_profile = fit_info['unperturbed_scat_profile']
            
            if shift_by == 'Unperturbed scat' and purely_scattering is False: # If there is incandescence, there will presumably be a change to the scattering profile
                desired_beam_max_loc = np.argmax(unperturbed_scat_profile)
                print(f"Max of unperturbed scat profile (now desired loc for max of intensity beam): {desired_beam_max_loc}")
            elif shift_by == 'Scat trace max' and purely_scattering is True: # If there is no incandescence, then this should be a purely scattering particle.
                desired_beam_max_loc = np.argmax(scat_trace)
            elif shift_by == 'Split2Center': # shift by == 'Split2Center':
                desired_beam_max_loc = split_pos + split2center.item()
                print(f"Split pos: {split_pos:.2f}\nMedian split2center: {split2center.item():.2f}\nDesired max of beam intensity profile: {desired_beam_max_loc}")
            else:
                print(f"{shift_by} not recognized as a way to shift. Options are: Unperturbed scat, Scat trace max, and Split2Center")
                return
            
            shift_needed = coefs[1].item() - desired_beam_max_loc # Positive number means laser intensity profile needs to get pushed to the left. coefs[1] gives mu of laser intensity profile.
            shifted_beam_profile = laser.shift_trace(gaussian, shift_needed)
            print(f"Shifted beam max: {np.argmax(shifted_beam_profile)}")
            
            scat_cross_section = scat_trace/shifted_beam_profile * coefs[0].item() # coefs[0] gives me amplitude of laser intensity profile.
            scat_cross_section = np.squeeze(scat_cross_section)
            incand_trace = np.squeeze(incand_trace)
            
            # Now want to calculate derivative
            zero_deriv_intervals = find_zero_derivative_intervals(scat_cross_section, time_stamp, min_deriv_length, max_deriv_length)
            
            laser_dict['shifted_profile'] = shifted_beam_profile
            laser_dict['shifted_mu'] = np.argmax(shifted_beam_profile)
            
            scat_dict['unperturbed_scat_profile'] = unperturbed_scat_profile
                    
            print(f"Location of max of beam intensity profile:\nOriginally: {coefs[1].item():.2f}\nCurrently: {np.argmax(shifted_beam_profile)}") # Should be around 40.
            
            cross_section_dict = {
                'theoretical_cross_section_based_on_igor_diameter': scat_cross_sect_theory,
                'diam_from_igor': diam,
                'laser_panel_params': {laser_dict},
                'incand_split_panel_params': {
                    'incand_trace': incand_trace,
                    'split_trace': split_trace,
                    'split_point': split_pos,
                    'med_split2center': split2center
                    },
                'scat_panel_params': {scat_dict},
                'scat_cross_section': scat_cross_section,
                'time_stamp': time_stamp,
                'fig_title': fig_title
                }
                           
            # Commenting this out as we decided the scattering profiles are not purely scattering and there is probably a core, but it is not being detected by the SCHG detector.
            # # Use optimizaton to find r for this particle based on scattering alone.
            # max_scat_val = np.nanmax(scat_trace)
            
            # bc_diam_optimized, radius_optimized = find_r_given_scat_cross_sect(max_scat_val, wavelength, m_bc)
            # print(f"Optimized BC diameter = {bc_diam_optimized:.2f} based on BC RI of: {m_bc}, assuming BC caused gaussian scattering.")
            # coating_diam_optimized, radius_optimized = find_r_given_scat_cross_sect(max_scat_val, wavelength, m_coating)
            # print(f"Optimized coating diameter = {coating_diam_optimized:.2f} based on coating RI of: {m_coating}, assuming coated particle caused gaussian scattering.")        
            
            # plot_cross_section_info(med_beam_profile, scat_trace_shifted_offset, scat_cross_section, time_stamp, fig_title)
            # Update below to send best_N if wanted.
            plot_cross_section_info(output_png_full_filepath,
                                    cross_section_dict,
                                    purely_scattering,
                                    m, 
                                    wavelength, 
                                    zero_deriv_intervals = zero_deriv_intervals if zero_deriv_intervals else None
                                )
 
def find_concavity_pattern(second_deriv, pattern=[-1, 1, -1]):
    signs = np.sign(second_deriv)  # shape: (n_particles, n_points)
    signs[np.isnan(second_deriv)] = 0  # Ignore np.nan by treating them as 0 (won’t match [-1,1,-1])

    n_particles, n_times = signs.shape
    pattern = np.array(pattern)
    plen = len(pattern)

    strided = np.lib.stride_tricks.sliding_window_view(signs, window_shape=plen, axis=1)
    matches = np.all(strided == pattern, axis=-1)
    match_mask = np.any(matches, axis=1)

    return match_mask

def concavity_of_scattering_traces(hdf5_folder, output_nc_path, concavity_excel_path, concavity_excel_sheet='Scattering Concavity Changes'):
    incand_sum_all = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values - If allowing NBLG
    incand_sum_no_nblg = 2 | 4 | 32 # NOT allowing NBLG
    scat_sum = 1 | 16
    threshold_fraction = 0.2 # Minimum fraction of max scattering peak height to consider second derivative.
    num_to_print = 20
    num_bins = 20
    max_height = 64000
    
    # Setup figures
    fig1, axs1 = plt.subplots(nrows=10, ncols=5, figsize=(20, 20), constrained_layout=True)
    fig2, axs2 = plt.subplots(nrows=10, ncols=5, figsize=(20, 20), constrained_layout=True)
    axs_all = [axs1, axs2]  # to switch after 10 flights
    
    results = []
    final_mask_indices = {}
    
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
    # for subfolder in [sorted(os.listdir(hdf5_folder))[0]]: # Just work on first flight to start.
        # j = 1
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
                continue
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:].astype(bool)
                    classifications = hdf['ClassificationMinCut_Spyd'][:]
                    schg_data = hdf['SCHG_Data_PySP2'][:]
                    schg_saturated = hdf['SCHG_saturated'][:].astype(bool)
                    sclg_data = hdf['SCLG_Data_PySP2'][:]
                    
                    bbhg_peak_ht = hdf['BBHG_FitPeakHt'][:]
                    bblg_peak_ht = hdf['BBLG_FitPeakHt'][:]
                    nbhg_peak_ht = hdf['NBHG_FitPeakHt'][:]
                    schg_peak_ht = hdf['SCHG_FitPeakHt'][:]
                    sclg_peak_ht = hdf['SCLG_FitPeakHt'][:]
                    
                    schg_offset = hdf['SCHG_FitOffset'][:]
                    sclg_offset = hdf['SCLG_FitOffset'][:]
                    
                    if schg_data.shape[0] != schg_offset.shape[0] or sclg_data.shape[0] != sclg_offset.shape[0]:
                        raise ValueError("Offset array lengths do not match data shape")                    
                    
                    schg_data = schg_data - schg_offset[:, np.newaxis]
                    sclg_data = sclg_data - sclg_offset[:, np.newaxis]
                    
                    try:
                        time_stamps = hdf['TimeStamp_EaPart_Floor'][:]
                    except:
                        print("TimeStamp_EaPart_Floor not found; creating it from TimeStamp_EachParticle...")
                        time_stamps = hdf['TimeStamp_EachParticle'][:]
                        time_stamps = np.floor(time_stamps)
                        BC_proc.write_hdf5_dataset_send_hdf(hdf, 'TimeStamp_EaPart_Floor', time_stamps, group_name=None)
                    
                    mask_incand = (classifications & incand_sum_all) > 0
                    mask_scat = (classifications & scat_sum) > 0
                    valid_mask = during_flight_flag & mask_incand & mask_scat
                    
                    valid_indices = np.where(valid_mask)[0] # Without [0], you’re just getting the whole tuple — which can be confusing or unusable if you just want the index array.
                    schg_valid = schg_data[valid_mask]
                    sclg_valid = sclg_data[valid_mask]
                    
                    bbhg_peak_ht_valid = bbhg_peak_ht[valid_mask]
                    bblg_peak_ht_valid = bblg_peak_ht[valid_mask]
                    nbhg_peak_ht_valid = nbhg_peak_ht[valid_mask]
                    schg_peak_ht_valid = schg_peak_ht[valid_mask]
                    sclg_peak_ht_valid = sclg_peak_ht[valid_mask]
                    
                    ts_valid = time_stamps[valid_mask]
                    
                    trace_mask_schg = schg_valid >= (threshold_fraction * schg_peak_ht_valid[:, np.newaxis]) # shape (n_particles, n_points)
                    trace_mask_sclg = sclg_valid >= (threshold_fraction * sclg_peak_ht_valid[:, np.newaxis]) # shape (n_particles, n_points)
                    
                    # Second derivative
                    schg_2nd = np.gradient(np.gradient(schg_valid, axis=1), axis=1)
                    sclg_2nd = np.gradient(np.gradient(sclg_valid, axis=1), axis=1)
                    
                    schg_2nd_masked = np.where(trace_mask_schg, schg_2nd, np.nan) # This will allow a different number of columns to be considered for each particle!
                    sclg_2nd_masked = np.where(trace_mask_sclg, sclg_2nd, np.nan)
                    
                    schg_pattern_match = find_concavity_pattern(schg_2nd_masked)
                    sclg_pattern_match = find_concavity_pattern(sclg_2nd_masked)
                    
                    final_mask = schg_pattern_match | sclg_pattern_match
                    final_indices = valid_indices[final_mask]
                    
                    final_mask_indices[f"RF{j:02d}"] = final_indices
                    
                    count = np.sum(final_mask)
                    first10_idx = valid_indices[final_mask][:num_to_print]
                    first10_ts = ts_valid[final_mask][:num_to_print]
                    
                    results.append({
                        'RF': f'RF{j:02d}',
                        'Count': int(count),
                        'First 10 Indices': ', '.join(map(str, first10_idx)),
                        'First 10 Timestamps': ', '.join(map(str, first10_ts))
                        })
                    
                    print(f"{results[-1]['RF']}: Found {count} / {len(valid_indices)} particles with concavity pattern.")
                    
                    # Plot histograms
                    # Plot histograms
                    fig_idx = 0 if j <= 10 else 1
                    row_idx = (j - 1) % 10
                    axs = axs_all[fig_idx]
    
                    peak_dict = {
                        'BBHG': bbhg_peak_ht_valid[final_mask],
                        'BBLG': bblg_peak_ht_valid[final_mask],
                        'NBHG': nbhg_peak_ht_valid[final_mask],
                        'SCHG': schg_peak_ht_valid[final_mask],
                        'SCLG': sclg_peak_ht_valid[final_mask],
                    }
    
                    for col_idx, (label, data) in enumerate(peak_dict.items()):
                        ax = axs[row_idx][col_idx]
                        ax.hist(data, bins=num_bins, range=(0, max_height), color='gray', edgecolor='black')
                        ax.set_xlim(0, max_height)
                        ax.set_yticks([])
                        if row_idx == 0:
                            ax.set_title(label)
                        if col_idx == 0:
                            ax.set_ylabel(subfolder)
                        ax.text(0.95, 0.95, f"N={len(data)}", transform=ax.transAxes,
                                ha='right', va='top', fontsize=8)
                except Exception as e:
                    print(f"Could not work with RF{j:02d} due to Error: {e}.")
                    results.append({
                        'RF': f'RF{j:02d}',
                        'Count': 'Error',
                        'First 10 Indices': 'Error',
                        'First 10 Timestamps': 'Error'
                        })
                                    
    ds_dict = {}
    for rf, indices in final_mask_indices.items():
        dim_name = f"{rf}_index"
        ds_dict[rf] = xr.DataArray(indices, dims=[dim_name],
                                   attrs={'description': 'Indices of particles with [-1, 1, -1] second derivative pattern'})
    
    final_ds = xr.Dataset(ds_dict)
    
    # Save to NetCDF file
    output_nc_filepath = os.path.join(output_nc_path, 'Indices_Potentially_Coated.nc')
    final_ds.to_netcdf(output_nc_filepath)
    
    print(f"Saved final_mask indices to {output_nc_filepath}")
    
    # Write to Excel
    df = pd.DataFrame(results)
    with pd.ExcelWriter(concavity_excel_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df.to_excel(writer, sheet_name=concavity_excel_sheet, index=False)
        
    print(f"Saved indices count information to {concavity_excel_path}.")
    
def interesting_concavity_to_plot(concave_nc_filepath, plot_config, 
                                  num_rows_per_flight, type_row_filter='concavity_pattern', 
                                  invert_SPLG='on', specific_subfolder=None):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['png_save_folder']

    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    igor_detector_info = plot_config['igor_detector_info']
    igor_varnames = plot_config['igor_varnames']
    pysp2_detector_info = plot_config['pysp2_detector_info']
    pysp2_varnames = plot_config['pysp2_varnames']
    pysp2_varnames_rename = plot_config['pysp2_varnames_rename']

    
    all_subfolders_sorted = sorted(os.listdir(hdf5_folder))
    subfolders = [specific_subfolder] if specific_subfolder else all_subfolders_sorted
    for subfolder in subfolders:
        rf_index = all_subfolders_sorted.index(subfolder)  # 0-based
        rf_number = rf_index + 1  # If you want it to be 1-based
        rf_key = f'RF{rf_number:02d}'
        print(f"Use {rf_key} as dataset name for {subfolder}")
        
        netcdf_filename = f"combined_sp2b_{subfolder}.nc"
        netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
        igor_grouped_ds = hdf5_to_xarray(hdf5_folder, subfolder, igor_detector_info, igor_varnames)
        pysp2_grouped_ds = netcdf_to_xarray(netcdf_filepath, pysp2_detector_info, pysp2_varnames, pysp2_varnames_rename) # PySP2 variables come back from here renamed.
        
        with xr.open_dataset(concave_nc_filepath, decode_times=False) as ds:
            valid_indices = ds[rf_key].values # Gives me indices of particles with concavity pattern of interest
            
        random_n_rows = np.random.choice(valid_indices, size=num_rows_per_flight, replace=False)
        
        plot_particle_trace_matplotlib(random_n_rows, rf_number, subfolder, 
                                       igor_grouped_ds, pysp2_grouped_ds, png_save_folder,
                                       type_row_filter=type_row_filter,
                                       invert_SPLG=invert_SPLG)
    