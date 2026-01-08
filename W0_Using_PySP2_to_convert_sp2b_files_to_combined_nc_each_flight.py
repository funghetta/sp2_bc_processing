# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 08:56:28 2025

@author: eedward5

Using PySP2 to create netcdf files with particle trace information for each channel.

They are called from main script in this order:
1. convert_sp2b_to_netcdf
2. import_global_settings
3. process_netcdf_with_pysp2
4. combine_netcdf_files_to_one_file
"""
import pysp2
from pysp2.util import DMTGlobals

import numpy as np
import os
import xarray as xr
import pandas as pd
import psutil
import gc
import h5py
import re

# %%
def create_nested_folder(file_list_dir, destination_dir, specific_folder=None):
    if specific_folder is None:
        # Get all folder names in the source directory
        folder_names = [f for f in os.listdir(file_list_dir) if os.path.isdir(os.path.join(file_list_dir, f))]
    else:
        folder_names = [specific_folder]

    for folder_name in folder_names:
        # Path to the new main folder
        new_main_folder = os.path.join(destination_dir, folder_name)
        
        # Skip if folder already exists
        if os.path.exists(new_main_folder):
            print(f"Skipping '{folder_name}' — folder already exists.")
            continue
        
        # Paths to subfolders
        netcdf_folder = os.path.join(new_main_folder, 'NetCDF')
        raw_sp2b_folder = os.path.join(new_main_folder, 'Raw sp2b files')
        
        # Paths to subfolders in netcdf folder
        gaussian_folder = os.path.join(netcdf_folder, 'Fit with Gaussian parameters')
        raw_trace_folder = os.path.join(netcdf_folder, 'Raw trace data')
        
        # Create folders
        os.makedirs(netcdf_folder, exist_ok=True)
        os.makedirs(raw_sp2b_folder, exist_ok=True)
        os.makedirs(gaussian_folder, exist_ok=True)
        os.makedirs(raw_trace_folder, exist_ok=True)
        
        print(f"Created: {netcdf_folder}")
        print(f"Created: {raw_sp2b_folder}")
        print(f"Created: {gaussian_folder}")
        print(f"Created: {raw_trace_folder}")

def convert_sp2b_to_netcdf(main_folder_path, specific_folder=None):
    if specific_folder is None:
        subfolders = sorted(os.listdir(main_folder_path))
    elif isinstance(specific_folder, (list, tuple)):
        subfolders = specific_folder
    else:
        subfolders = [specific_folder]
        
    for subfolder in subfolders:  # iterate through flights one at a time, ensure correct order
        subfolder_path = os.path.join(main_folder_path, subfolder)
    
        if os.path.isdir(subfolder_path):
            sp2b_candidate = os.path.join(subfolder_path, "Raw sp2b files")
            if os.path.isdir(sp2b_candidate):
                sp2b_folder_path = sp2b_candidate
            else:
                sp2b_folder_path = subfolder_path  # Use this for PSLs as they are not in an 'Raw sp2b files' folder
            
            netcdf_output_folder = os.path.join(subfolder_path, "NetCDF", "Raw trace data")
            os.makedirs(netcdf_output_folder, exist_ok=True)

            # Get all .sp2b files
            sp2b_files = [os.path.join(sp2b_folder_path, f) for f in os.listdir(sp2b_folder_path) if f.endswith(".sp2b")]
            sp2b_files.sort()  # keep natural order
            # Iterate over files, reading each into a dataset
            for idx, file in enumerate(sp2b_files):
                print(f"Processing file {idx+1}/{len(sp2b_files)}: {file}")
                
                base_name = os.path.splitext(os.path.basename(file))[0] # Gives me everything before .sp2b
                output_path = os.path.join(netcdf_output_folder, f"sp2b_file_{base_name}.nc")
        
                ds = pysp2.io.read_sp2(file, arm_convention=False)  # Read file
               
                if ds is not None:
                    # Assign a new coordinate `file_index` to distinguish each file
                    ds.to_netcdf(output_path)
                    print(f"Saved: {output_path}")
                    
def import_global_settings(calibration_filepath):
    dmt_globals = DMTGlobals(calibration_filepath)
    # Read the TSV file directly
    df = pd.read_csv(calibration_filepath, sep='\t')

    # Iterate through CalName and CalValue columns
    for name, val in zip(df['CalName'], df['CalValue']):
        try:
            # Handle 'np.inf' and other string edge cases
            if isinstance(val, str):
                val = val.strip()
                if val.lower() == 'np.inf':
                    val = np.inf
                else:
                    val = float(val)
            setattr(dmt_globals, name, val)
        except Exception as e:
            print(f"Warning: Could not convert {name}='{val}' to float. Error: {e}")
    return dmt_globals

def process_netcdf_with_pysp2(main_folder, dmt_globals, hk_ini_path = None, resume_subfolder=None, resume_file=None, specific_folder=None):
    """Processes NetCDF files with PySP2, saves modified versions. Supports resuming."""
    resume_subfolder_reached = resume_subfolder is None # Returns 'True' if None is entered
    resume_file_reached = resume_file is None
    
    if specific_folder is None:
        subfolders = sorted(os.listdir(main_folder))
    elif isinstance(specific_folder, (list, tuple)):
        subfolders = specific_folder
    else:
        subfolders = [specific_folder]
        
    for subfolder in subfolders:  # iterate through flights one at a time, ensure correct order   
        # if not subfolder.isdigit(): # Taking this out for working with PSL and lab scattering data where I do not want to name folders with just digits.
        #     continue
        
        if not resume_subfolder_reached:
            if subfolder == resume_subfolder:
                resume_subfolder_reached = True
            else:
                continue  # Skip until we reach the resume subfolder
        
        flight_folder_path = os.path.join(main_folder, subfolder)        
        raw_trace_path = os.path.join(flight_folder_path, "NetCDF", "Raw trace data")
        os.makedirs(raw_trace_path, exist_ok=True)
        
        if not hk_ini_path:
            hk_ini_path = os.path.join(flight_folder_path, "Raw sp2b files") # This is the location by default
        
        output_path = os.path.join(flight_folder_path, "NetCDF", "Fit with Gaussian parameters")
        os.makedirs(output_path, exist_ok=True)

        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)

        # Find housekeeping (.hk) and initialization (.ini) files - may be more than 1.
        if os.path.exists(hk_ini_path) and os.path.isdir(hk_ini_path):
            hk_filepath = [os.path.join(hk_ini_path, f) for f in os.listdir(hk_ini_path) if f.endswith(".hk")]
            ini_filepath = [os.path.join(hk_ini_path, f) for f in os.listdir(hk_ini_path) if f.endswith(".ini")]
        else:
            print('hk and ini files not found in {hk_ini_path}.')

        print(f'hk filepath(s) are {hk_filepath}')
        print(f'ini filepath(s) are {ini_filepath}')
    
        # Loop over NetCDF files
        for netcdf_file in sorted(os.listdir(raw_trace_path)):
            if not netcdf_file.endswith(".nc"):
                continue
            if not resume_file_reached:
                if subfolder == resume_subfolder and netcdf_file == resume_file:
                    resume_file_reached = True
                else:
                    continue  # Skip this file
            date_prefix = netcdf_file[10:18]        
            
            matching_hk = [f for f in hk_filepath if os.path.basename(f).startswith(date_prefix)]
            matching_ini = [f for f in ini_filepath if os.path.basename(f).startswith(date_prefix)]
            
            if not matching_hk or not matching_ini:
                print(f"⚠️ No matching hk/ini for {netcdf_file} (date {date_prefix})")
                continue
            
            rf_hk = pysp2.io.read_hk_file(matching_hk[0])
            rf_ini = pysp2.io.read_config(matching_ini[0])
            
            netcdf_path = os.path.join(raw_trace_path, netcdf_file)
            output_filename = os.path.join(output_path, netcdf_file)
    
            print(f"Processing {subfolder} {netcdf_file}...")
    
            with xr.open_dataset(netcdf_path) as ds:
                # Apply PySP2 functions
                ds = pysp2.util.gaussian_fit(ds, rf_ini)
                ds = pysp2.util.calc_diams_masses(ds, Globals=dmt_globals)
    
                # Ensure integer variables are converted to float to handle NaNs
                for var in ds.data_vars:
                    if ds[var].dtype.kind in 'iu':  # 'i' for integer, 'u' for unsigned integer
                        ds[var] = ds[var].astype(float)  # Convert integer to float
    
                # Save the processed NetCDF file
                print(f"Saving {netcdf_file} to {output_filename}.")
                ds.to_netcdf(output_filename)
    
        print("✅ All files processed successfully.")
        
def combine_netcdf_files_to_one_file(main_folder, output_folder, specific_folder=None, 
                                     gaussian_trace_path = True, diam_to_file_map=None,
                                     combining_multiple_dates = False):
    if specific_folder is None:
        subfolders = sorted(os.listdir(main_folder))
    else:
        subfolders = [specific_folder]
        
    for subfolder in subfolders:  # iterate through flights one at a time, ensure correct order 
        flight_folder_path = os.path.join(main_folder, subfolder) 
        
        if gaussian_trace_path:
            gaussian_trace_path = os.path.join(flight_folder_path, "NetCDF", "Fit with Gaussian parameters")
        else:
            gaussian_trace_path = flight_folder_path
    
        if os.path.isdir(gaussian_trace_path): # and subfolder.isdigit():
            # Want to concatenate netcdf files after PySP2 performed peak_fit calculations on the files.
            netcdf_files = sorted([os.path.join(gaussian_trace_path, f) for f in os.listdir(gaussian_trace_path) if f.endswith(".nc")])
            output_filepath = os.path.join(output_folder, f"combined_sp2b_{subfolder}.nc")
            
            combined_ds_list = []
            current_start_index = 0  # initialize outside the loop
            print(f"Processing {subfolder}")
        
            for j, file in enumerate(netcdf_files):
                print(f"File {j}\nAvailable RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
                with xr.open_dataset(file, decode_times=False) as ds:
                    num_rows = ds.sizes["event_index"]
            
                    global_event_index = np.arange(current_start_index, current_start_index + num_rows)
            
                    # Assign the global index to both dimensions if both exist and are the same length
                    coord_dims = {}
                    if "event_index" in ds.dims:
                        coord_dims["event_index"] = global_event_index
                    if "index" in ds.dims and ds.sizes["index"] == num_rows:
                        coord_dims["index"] = global_event_index
                        
                    ds = ds.assign_coords(global_event_index=("event_index", global_event_index))  # main assign            
                    ds = ds.swap_dims({"event_index": "global_event_index"})
            
                    # Optional: drop the now-obsolete 'index' dim if it matches 'event_index'
                    if "index" in ds.dims and ds.sizes["index"] == num_rows:
                        ds = ds.drop_dims("index")
                        
                    # --- Add particle diameter and type (if map is provided) ---
                    if diam_to_file_map is not None:
                        fname = os.path.basename(file)  # "sp2b_file_01.nc" or 'sp2b_file_YYYYMMDDxXXX.nc
                        # Case 1: Multiple dates in file map → use full prefix+run
                        if combining_multiple_dates:
                            match = re.match(r"sp2b_file_(\d{8}x\d+)", fname)  # full date + run, e.g. "20090211x013"
                            if match:
                                file_key = match.group(1)  # "20090211x013"
                                print(f"Searching for {file_key} in diam_to_file_map...")
                            else:
                                file_key = None
                        
                        # Case 2: Single date in file map → just run number
                        else:
                            match = re.search(r"x(\d+)\.nc$", fname)  # e.g. "013" from "20090211x013.nc"
                            if match:
                                file_key = match.group(1).zfill(3)  # "013"
                                print(f"Searching for {file_key} in diam_to_file_map...")
                            else:
                                file_key = None
                        
                        if file_key in diam_to_file_map:
                            print(f'{file_key} found in diam_to_file_map. Saving DMA diameter, particle type, and run to combined nc file')
                            diam_value = diam_to_file_map[file_key]['diam']
                            particle_type = diam_to_file_map[file_key]['particle_type']
                            
                            ds["DMA diameter nm"] = ("global_event_index", np.full(num_rows, diam_value))
                            ds["Particle type"] = ("global_event_index", np.full(num_rows, particle_type))
                            
                            if 'run' in diam_to_file_map[file_key]:
                                run_num = diam_to_file_map[file_key]['run']
                                ds["Run"] = ("global_event_index", np.full(num_rows, run_num))
                                
                            if 'Laser_V' in diam_to_file_map[file_key]:
                                laser_v = diam_to_file_map[file_key]['Laser_V']
                                ds["Laser_V"] = ("global_event_index", np.full(num_rows, laser_v))
            
                    combined_ds_list.append(ds.load())
                    current_start_index += num_rows
        
            combined_ds = xr.concat(combined_ds_list, dim="global_event_index")
            combined_ds.to_netcdf(output_filepath)
            
            print(f"✅ Combined dataset for {subfolder} saved to: {output_filepath}")
            # 🧹 Cleanup
            del combined_ds
            del combined_ds_list
            gc.collect()
            
def create_shortened_hdf_rf20(plot_config):
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    
    subfolder = '20240816'
    
    hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
    hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder, hdf5_filename_PBP)
    
    netcdf_filename = f"combined_sp2b_{subfolder}.nc"
    netcdf_filepath = os.path.join(combined_netcdf_folder, netcdf_filename)
    
    # Output path
    shortened_hdf5_filename = hdf5_filename_PBP.replace(".h5", "_shortened.h5")
    shortened_hdf5_path = os.path.join(hdf5_folder, subfolder, shortened_hdf5_filename)
    
    with xr.open_dataset(netcdf_filepath) as ds:
        n_rows_to_keep = np.squeeze(ds['Base_ch0'].values).shape[0]
    
    # Create shortened copy
    with h5py.File(hdf5_subfolder_path, 'r') as hdf_in, \
         h5py.File(shortened_hdf5_path, 'w') as hdf_out:

        def recursively_copy_and_trim(name, obj):
            if isinstance(obj, h5py.Dataset):
                data = obj[()]
                # Only shorten if it has rows (axis 0) and enough of them
                if data.ndim > 0 and data.shape[0] >= n_rows_to_keep:
                    trimmed_data = data[:n_rows_to_keep]
                else:
                    trimmed_data = data  # leave unchanged

                if trimmed_data.ndim == 0:
                    dset = hdf_out.create_dataset(name, data=trimmed_data)  # No compression for scalars
                else:
                    dset = hdf_out.create_dataset(name, data=trimmed_data, compression="gzip")

                # Copy dataset attributes
                for key, value in obj.attrs.items():
                    dset.attrs[key] = value

            elif isinstance(obj, h5py.Group):
                group = hdf_out.create_group(name)
                # Copy group attributes
                for key, value in obj.attrs.items():
                    group.attrs[key] = value

        hdf_in.visititems(recursively_copy_and_trim)

    print(f"Shortened file saved to: {shortened_hdf5_path}")