# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 08:14:04 2025

@author: eedward5

Functions used for creating beam profile information
"""
from pysp2.util.peak_fit import _gaus  # ✅ Use absolute import

from scipy.optimize import curve_fit, minimize_scalar, minimize

import numpy as np
import os
import xarray as xr
import h5py
import copy
import matplotlib.pyplot as plt
import psutil
import glob
from collections import deque

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import W0_Particle_trace_concavity_pattern_recognition as concavity
# %% Main beam profile functions
# Getting beam profile in the SP2:
    
def beam_shape_profile_4_ways(hdf5_folder, netcdf_folder, beam_output_folder, 
                              SP2_Globals_Match_Igor, SP2_Globals_Match_PySP2, 
                              igor_varnames, pysp2_varnames, pysp2_varnames_rename, 
                              pysp2_derived_varnames, method='All', scattering_gain='SCHG', 
                              split_gain='SPHG', specific_folder = None, 
                              return_beam_shape_all_flights=False): 
    """ Calculate beam intensity profile four different ways:
    # 1. Using Igor peak position and PySP2 split position values to get beam profile the same way Igor does using SPHG.
    # 2. Using PySP2 peak positions and split position values to get beam profile the same way Igor does using SPHG.
    # 3. Using Igor peak position and following Igor code for using SCHG to determine beam profile
    # 4. Using PySP2 peak positions and following PySP2 code for getting beam profile """
    
    # hdf5_folder = plot_config['hdf5_folder']
    # combined_netcdf_folder = plot_config['combined_netcdf_folder']
    # beam_folder = plot_config['beam_folder']
    # igor_varnames= plot_config['igor_varnames']
    # pysp2_varnames = plot_config['pysp2_varnames']
    # pysp2_varnames_rename = plot_config['pysp2_varnames_rename']    
    
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    
    pysp2_rename_dict = dict(zip(pysp2_varnames_rename, pysp2_varnames)) # Does not include derived variables like saturation.
    all_varnames = igor_varnames + pysp2_varnames_rename + pysp2_derived_varnames # Variables to look for in the hdf5 file.
    
    scat_var = scattering_gain  # 'SCHG' or 'SCLG'
    scat_data_var = f"{scat_var}_Data_PySP2"
    scat_peakpos_igor = f"{scat_var}_FitPeakPos"
    scat_peakht_igor = f"{scat_var}_FitPeakHt"
    scat_offset_igor = f"{scat_var}_FitOffset"
    scat_saturated_igor = f"{scat_var}_saturated"
    
    scat_peakpos_pysp2 = f"{scat_var}_FitPeakPos_PySP2"
    scat_peakht_pysp2 = f"{scat_var}_FitPeakHt_PySP2"
    scat_offset_pysp2 = f"{scat_var}_FitOffset_PySP2"
    scat_saturated_pysp2 = f"{scat_var}_saturated_PySP2"
    
    split_var = split_gain
    split_saturated_pysp2 = f"{split_var}_saturated_PySP2"
    split_peakht_pysp2 = f"{split_var}_FitPeakHt_PySP2"
    split_peakpos_pysp2 = f"{split_var}_SplitPos_PySP2"
    
    # Global strings
    global_scat_max_pkht = getattr(SP2_Globals_Match_Igor, f"{scat_var}_Max_PkHt")
    global_split_max_pkht = getattr(SP2_Globals_Match_Igor, f"{split_var}_Max_PkHt")
    global_scat_min_beamshape = getattr(SP2_Globals_Match_Igor, f"{scat_var}_MinScat_BeamShape")
    
    beam_shape_stats_per_flight = {
        'Igor_PeakPos_PySP2_SplitPos_Igor_Method_1': 
            {'median_split2center': [],
             'median_trace_not_forced': [],
             'median_trace_forced_gaussian': [],
             'median_coefs': [], 
             'residuals_gaussian_fit': [],
             'r_squared_gaussian_fit': [],
             'p10_not_forced': [],
             'p25_not_forced': [],
             'p75_not_forced': [],
             'p90_not_forced': []}, 
        'PySP2_PeakPos_SplitPos_Igor_Method_2': 
            {'median_split2center': [],
             'median_trace_not_forced': [],
             'median_trace_forced_gaussian': [],
             'median_coefs': [], 
             'residuals_gaussian_fit': [],
             'r_squared_gaussian_fit': [],
             'p10_not_forced': [],
             'p25_not_forced': [],
             'p75_not_forced': [],
             'p90_not_forced': []}, 
         'Igor_PeakPos_Igor_Method_3': 
            {'median_trace_not_forced': [],
             'median_trace_forced_gaussian': [],
             'median_coefs': [], 
             'residuals_gaussian_fit': [],
             'r_squared_gaussian_fit': [],
             'p10_not_forced': [],
             'p25_not_forced': [],
             'p75_not_forced': [],
             'p90_not_forced': []}, 
         'PySP2_PeakPos_PySP2_Method_4': 
             {'median_trace_not_forced': [],
              'median_trace_forced_gaussian': [],
              'median_coefs': [], 
              'residuals_gaussian_fit': [],
              'r_squared_gaussian_fit': [],
              'p10_not_forced': [],
              'p25_not_forced': [],
              'p75_not_forced': [],
              'p90_not_forced': []},
     }    
    beam_shape_stats_all_flights = {}
    
    # Determine which methods to run
    if method == 'All':
        methods_to_run = {1, 2, 3, 4}
    elif isinstance(method, int):
        methods_to_run = {method}
    elif isinstance(method, str):
        methods_to_run = {int(m) for m in method if m.isdigit()}
    elif isinstance(method, (list, set, tuple)):
        methods_to_run = set(method)
    else:
        raise ValueError(f"Invalid method input: {method}")
        
    # May not want to run for all folders all the time:
    if specific_folder is None:
        # Get all folder names in the source directory
        folder_names = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f))]
    else:
        # Use the provided list directly
        if isinstance(specific_folder, list): # If sending two folders
            folder_names = specific_folder
        else: # For sending one folder
            folder_names = [specific_folder]

    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(folder_names, start=1): # rf = j, date_str = subfolder
        # if j < 9: Use this if I already processesed some flights.
        #     continue
    
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        beam_subfolder_path = os.path.join(beam_output_folder, subfolder, scattering_gain)
        os.makedirs(beam_subfolder_path, exist_ok=True)
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(hdf5_subfolder_path) and os.path.isdir(netcdf_folder) and subfolder.isdigit():
            
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                # Search for any file containing '_SP2_PBP' in its name
                matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
            
                if matching_files:
                    # Look for a file that includes '_SP2_PBP_shortened'
                    shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                    
                    if shortened_files:
                       hdf5_filepath_PBP = shortened_files[0]
                    else:
                       hdf5_filepath_PBP = matching_files[0]  # fallback to first available
            
            netcdf_filename = f"combined_sp2b_{subfolder}.nc"
            netcdf_filepath = os.path.join(netcdf_folder, netcdf_filename)
            
            if not os.path.exists(hdf5_filepath_PBP) or not os.path.exists(netcdf_filepath):
                print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
                continue
            
            beam_shape_stats = copy.deepcopy(beam_shape_stats_per_flight)
            
            try:
                with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                    combined_ds = hdf5_to_xarray_just_varnames(hdf, all_varnames)
                    
                    updated_hdf = False
                    
                    # Check if all renamed pysp2 variables are in hdf5_ds
                    missing_raw_vars = [v for v in pysp2_varnames_rename if v not in combined_ds]
                    missing_derived_vars = [v for v in pysp2_derived_varnames if v not in combined_ds]
                    
                    if missing_raw_vars:
                       print(f"🟡 Missing raw variables in HDF5: {missing_raw_vars} — loading from NetCDF.")
                       # Map renamed (PySP2) variables to their NetCDF raw variable names
                       missing_raw_vars_pysp2_format = [pysp2_rename_dict[v] for v in missing_raw_vars]
                       
                       pysp2_ds_missing_raw_vars = netcdf_to_xarray_just_varnames(
                           netcdf_filepath, 
                           varnames = missing_raw_vars_pysp2_format,
                           varnames_rename = missing_raw_vars)
                       
                       # Check that lengths match, and they won't for RF20. Need to make a copy of the hdf file that is shortened to the length of pysp2ds.
                       
                       add_pysp2_xarray_to_hdf5(hdf, pysp2_ds_missing_raw_vars)
                       updated_hdf = True
                        
                    if missing_derived_vars: 
                       print(f"🟡 Missing derived variables in HDF5: {missing_derived_vars} — may calculate them if looking at that type of gain.")
                       dataset_names = []
                       dataset_values = []
                       
                       if scat_saturated_pysp2 in missing_derived_vars:
                           # Want to calculate saturation for scattering peak height
                           scat_saturation_flag = (hdf[scat_peakht_pysp2][:] > global_scat_max_pkht).astype(int)
                           
                           dataset_names.append(scat_saturated_pysp2)
                           dataset_values.append(scat_saturation_flag)
      
                       if split_saturated_pysp2 in missing_derived_vars:
                           split_saturation_flag = (hdf[split_peakht_pysp2][:] > global_split_max_pkht).astype(int)
                           
                           dataset_names.append(split_saturated_pysp2)
                           dataset_values.append(split_saturation_flag)
                       
                       if "No_incand_as_1_PySP2" in missing_derived_vars:
                           no_incand_flag = (
                                   (hdf['BBHG_FitPeakHt_PySP2'][:] < SP2_Globals_Match_Igor.BBHG_DetectCut_PkHt) &
                                   (hdf['NBHG_FitPeakHt_PySP2'][:] < SP2_Globals_Match_Igor.NBHG_DetectCut_PkHt) &
                                   (hdf['BBLG_FitPeakHt_PySP2'][:] < SP2_Globals_Match_Igor.BBLG_DetectCut_PkHt) &
                                   (hdf['NBLG_FitPeakHt_PySP2'][:] < SP2_Globals_Match_Igor.NBLG_DetectCut_PkHt)
                               ).astype(int)
                           
                           dataset_names.append("No_incand_as_1_PySP2")
                           dataset_values.append(no_incand_flag)
      
                       if dataset_names and dataset_values and len(dataset_names) == len(dataset_values):
                           BC_proc.write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=None)
                           updated_hdf = True
                       else:
                           print("Did not need to add derived vars as we are not working on that gain.")
                       
                    # Only reload if updates were made
                    if updated_hdf:
                       combined_ds = hdf5_to_xarray_just_varnames(hdf, all_varnames)
                       
                    # Ensure Classification is integer so we can use bitwise ops
                    for var in ['Classification', 'ClassificationByMinCut']:
                        if var in combined_ds:
                            cls = combined_ds[var]
                            # xarray-safe NaN handling + cast
                            try:
                                cls_int = xr.where(xr.ufuncs.isnan(cls), 0, cls).astype(np.int64)
                            except Exception:
                                # fallback for older xarray / numpy
                                cls_int = np.nan_to_num(cls.values, nan=0).astype(np.int64)
                                cls_int = xr.DataArray(cls_int, dims=cls.dims, coords=cls.coords)
                        
                            # Correct use of assign with dynamic name
                            combined_ds = combined_ds.assign({f'{var}_int': cls_int})
                        else:
                            raise KeyError(f"{var} not found in combined_ds")
                            
                        print(f"{var} dtype after cast:", combined_ds[f'{var}_int'].dtype)
                        assert np.issubdtype(combined_ds[f'{var}_int'].dtype, np.integer)
                        
                        cls_da = combined_ds[f'{var}_int']
                        print("{var}_int -> type:", type(cls_da), 
                              "xarray dtype:", getattr(cls_da, "dtype", None),
                              "numpy dtype:", cls_da.values.dtype,
                              "incand_sum type:", type(incand_sum))
                    
                    def bitmask_zero(xarr, mask):
                        a = np.asarray(xarr.values, dtype=np.int64)   # guarantee numpy int64
                        m = np.int64(mask)
                        return (np.bitwise_and(a, m) == 0)
                
                    if 1 in methods_to_run:
                        # Method 1: Using Igor peak position and PySP2 split position values.
                        # Identify particle indices where scattering peak height exceeds SP2_globals.SCHG_MinScat_BeamShape and incand_sum is not set (i.e., all bits for incandescent detectors are not set), yet SCHG and SPHG are not saturated.  
                        method_key = 'Igor_PeakPos_PySP2_SplitPos_Igor_Method_1'
                        no_incand = bitmask_zero(combined_ds['ClassificationByMinCut_int'], incand_sum)
                        
                        print("Dtypes:",
                          combined_ds[scat_peakht_igor].dtype,
                          combined_ds[scat_saturated_igor].dtype,
                          combined_ds[split_saturated_pysp2].dtype)
                        print("Unique scat_saturated_igor:", np.unique(combined_ds[scat_saturated_igor]))
                        print("Unique split_saturated_pysp2:", np.unique(combined_ds[split_saturated_pysp2]))

                        
                        unsat_scat = np.logical_and.reduce((
                            (combined_ds[scat_peakht_igor] > global_scat_min_beamshape).values, # This value is oddly 500, but will probably change in the future
                            no_incand,
                            (combined_ds[scat_saturated_igor] == 0),
                            (combined_ds[split_saturated_pysp2] == 0)
                        ))
                        print(f"Method 1 mask count: {np.count_nonzero(unsat_scat)} / {unsat_scat.size}")
                        valid_idx = unsat_scat.nonzero()[0] if hasattr(unsat_scat, 'nonzero') else np.where(unsat_scat)[0]
                        if len(valid_idx) == 0:
                            print(f"⚠️ No valid particles for Method 1 in {subfolder} — skipping.")
                            continue

                        # Now that I have a filtered dataset, I want to get the median time delta between the split point and the igor SCHG peak position, the median Igor SCHG peak position, and the median Igor SCHG FWHM value.
                        timedelta_split_to_scat_peakpos = (
                            combined_ds[scat_peakpos_igor].where(unsat_scat)
                            - combined_ds[split_peakpos_pysp2].where(unsat_scat)
                        )
                        timedelta_split_to_scat_peakpos = timedelta_split_to_scat_peakpos.dropna(dim='global_event_index')
                        med_split2center = np.nanmedian(timedelta_split_to_scat_peakpos.values)
                        
                        print(f"{subfolder}\nMethod 1\nAvailable RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
                        result = igor_method_beam_shape(
                            combined_ds, 
                            SP2_Globals_Match_Igor, 
                            incand_sum,
                            med_split2center = med_split2center,
                            scat_from='Igor', 
                            center_determination='split2center')
                        # Set values in the right sub-dictionary
                        beam_shape_stats[method_key]['median_split2center'].append(med_split2center)                        
                        beam_shape_stats[method_key]['median_trace_not_forced'].append(result['median_trace_not_forced'])
                        beam_shape_stats[method_key]['median_trace_forced_gaussian'].append(result['median_trace_forced_gaussian'])
                        beam_shape_stats[method_key]['median_coefs'].append(result['median_coefs'])
                        beam_shape_stats[method_key]['residuals_gaussian_fit'].append(result['residuals_gaussian_fit'])
                        beam_shape_stats[method_key]['r_squared_gaussian_fit'].append(result['r_squared_gaussian_fit'])
                        beam_shape_stats[method_key]['p10_not_forced'].append(result['percentiles_not_forced']['p10'])
                        beam_shape_stats[method_key]['p25_not_forced'].append(result['percentiles_not_forced']['p25'])
                        beam_shape_stats[method_key]['p75_not_forced'].append(result['percentiles_not_forced']['p75'])
                        beam_shape_stats[method_key]['p90_not_forced'].append(result['percentiles_not_forced']['p90'])
                        
                        # Save immediately after method finishes
                        save_method_result(
                            output_folder=
                            beam_subfolder_path,
                            flight_date=subfolder,
                            method_key=method_key,
                            result_dict=beam_shape_stats[method_key]
                        )
                    if 2 in methods_to_run:  
                        # Method 2: Using PySP2 SCHG peak position, PySP2 SCHG peak height and PySP2 SPHG split position values.
                        # Identify particle indices where scattering peak height exceeds SP2_globals.SCHG_MinScat_BeamShape and incand_sum is not set (i.e., all bits for incandescent detectors are not set), yet SCHG and SPHG are not saturated.  
                        method_key = 'PySP2_PeakPos_SplitPos_Igor_Method_2'
                        unsat_scat = np.logical_and.reduce(( 
                                                           combined_ds[scat_peakht_pysp2] > global_scat_min_beamshape,
                                                           combined_ds['No_incand_as_1_PySP2'] == 1,
                                                           combined_ds[scat_saturated_pysp2] == 0,
                                                           combined_ds[split_saturated_pysp2] == 0))
                        print(f"Method 2 mask count: {np.count_nonzero(unsat_scat)} / {unsat_scat.size}")
                        valid_idx = unsat_scat.nonzero()[0] if hasattr(unsat_scat, 'nonzero') else np.where(unsat_scat)[0]
                        if len(valid_idx) == 0:
                            print(f"⚠️ No valid particles for Method 1 in {subfolder} — skipping.")
                            continue
                        
                        timedelta_split_to_scat_peakpos = (
                            combined_ds[scat_peakpos_pysp2].where(unsat_scat)
                            - combined_ds[split_peakpos_pysp2].where(unsat_scat)
                        )
                        timedelta_split_to_scat_peakpos = timedelta_split_to_scat_peakpos.dropna(dim='global_event_index')
                        med_split2center = np.nanmedian(timedelta_split_to_scat_peakpos.values)
                        
                        print(f"{subfolder}\nMethod 2\nAvailable RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
                        result = igor_method_beam_shape(
                            combined_ds, 
                            SP2_Globals_Match_Igor, 
                            incand_sum,
                            med_split2center = med_split2center,
                            scat_from='PySP2', 
                            center_determination='split2center')
                        
                        beam_shape_stats[method_key]['median_split2center'].append(med_split2center)                        
                        beam_shape_stats[method_key]['median_trace_not_forced'].append(result['median_trace_not_forced'])
                        beam_shape_stats[method_key]['median_trace_forced_gaussian'].append(result['median_trace_forced_gaussian'])
                        beam_shape_stats[method_key]['median_coefs'].append(result['median_coefs'])
                        beam_shape_stats[method_key]['residuals_gaussian_fit'].append(result['residuals_gaussian_fit'])
                        beam_shape_stats[method_key]['r_squared_gaussian_fit'].append(result['r_squared_gaussian_fit'])
                        beam_shape_stats[method_key]['p10_not_forced'].append(result['percentiles_not_forced']['p10'])
                        beam_shape_stats[method_key]['p25_not_forced'].append(result['percentiles_not_forced']['p25'])
                        beam_shape_stats[method_key]['p75_not_forced'].append(result['percentiles_not_forced']['p75'])
                        beam_shape_stats[method_key]['p90_not_forced'].append(result['percentiles_not_forced']['p90'])
                        
                        # Save immediately after method finishes
                        save_method_result(
                            output_folder=beam_subfolder_path,
                            flight_date=subfolder,
                            method_key=method_key,
                            result_dict=beam_shape_stats[method_key]
                        )
                    if 3 in methods_to_run:
                        # Method 3: Just using Igor SCHG peak position and shifting all valid traces to the 40th point.
                        method_key = 'Igor_PeakPos_Igor_Method_3'
                        print(f"{subfolder}\nMethod 3\nAvailable RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
                        result = igor_method_beam_shape(
                            combined_ds, 
                            SP2_Globals_Match_Igor, 
                            incand_sum,
                            med_split2center = None,
                            scat_from='Igor', 
                            center_determination='peakpos')
                        
                        beam_shape_stats[method_key]['median_trace_not_forced'].append(result['median_trace_not_forced'])
                        beam_shape_stats[method_key]['median_trace_forced_gaussian'].append(result['median_trace_forced_gaussian'])
                        beam_shape_stats[method_key]['median_coefs'].append(result['median_coefs'])
                        beam_shape_stats[method_key]['residuals_gaussian_fit'].append(result['residuals_gaussian_fit'])
                        beam_shape_stats[method_key]['r_squared_gaussian_fit'].append(result['r_squared_gaussian_fit'])
                        beam_shape_stats[method_key]['p10_not_forced'].append(result['percentiles_not_forced']['p10'])
                        beam_shape_stats[method_key]['p25_not_forced'].append(result['percentiles_not_forced']['p25'])
                        beam_shape_stats[method_key]['p75_not_forced'].append(result['percentiles_not_forced']['p75'])
                        beam_shape_stats[method_key]['p90_not_forced'].append(result['percentiles_not_forced']['p90'])
                        
                        # Save immediately after method finishes
                        save_method_result(
                            output_folder=beam_subfolder_path,
                            flight_date=subfolder,
                            method_key=method_key,
                            result_dict=beam_shape_stats[method_key]
                        )
                    
                    if 4 in methods_to_run:
                        # Method 4: Use PySP2
                        method_key = 'PySP2_PeakPos_PySP2_Method_4'
                        
                        result = my_pysp2_beam_shape(combined_ds, 
                                                    beam_position_from='peak maximum', 
                                                    Globals=SP2_Globals_Match_PySP2,
                                                    scattering_gain=scattering_gain)
                        
                        beam_shape_stats[method_key]['median_trace_not_forced'].append(result['median_trace_not_forced'])
                        beam_shape_stats[method_key]['median_trace_forced_gaussian'].append(result['median_trace_forced_gaussian'])
                        beam_shape_stats[method_key]['median_coefs'].append(result['median_coefs'])
                        beam_shape_stats[method_key]['residuals_gaussian_fit'].append(result['residuals_gaussian_fit'])
                        beam_shape_stats[method_key]['r_squared_gaussian_fit'].append(result['r_squared_gaussian_fit'])
                        beam_shape_stats[method_key]['p10_not_forced'].append(result['percentiles_not_forced']['p10'])
                        beam_shape_stats[method_key]['p25_not_forced'].append(result['percentiles_not_forced']['p25'])
                        beam_shape_stats[method_key]['p75_not_forced'].append(result['percentiles_not_forced']['p75'])
                        beam_shape_stats[method_key]['p90_not_forced'].append(result['percentiles_not_forced']['p90'])
                        
                        print(f"{subfolder}\nMethod 4\nAvailable RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
                        # Save immediately after method finishes
                        save_method_result(
                            output_folder=beam_subfolder_path,
                            flight_date=subfolder,
                            method_key=method_key,
                            result_dict=beam_shape_stats[method_key]
                        )
                    flight_beam_output_path = os.path.join(beam_subfolder_path,'Beam_stats_all_methods.nc')
                    ds = convert_beam_shape_stats_to_xarray(beam_shape_stats)
                    ds.to_netcdf(flight_beam_output_path)
                    
                    if return_beam_shape_all_flights:
                        beam_shape_stats_all_flights[f'RF{j:02d}'] = beam_shape_stats.copy()
    
            except Exception as e:
                print(f"❌ Failed to open or process {hdf5_filepath_PBP}: {e}")
                continue
            
    return beam_shape_stats_all_flights if return_beam_shape_all_flights else None

def igor_method_beam_shape(combined_ds, SP2_Globals_Match_Igor, incand_sum, 
                           med_split2center=None, scat_from = 'Igor', 
                           center_determination = 'split2center', scattering_gain='SCHG', 
                           split_gain='SPHG'):
    scat_var = scattering_gain
    split_var = split_gain
    
    global_scat_min_beamstats = getattr(SP2_Globals_Match_Igor, f"{scat_var}_MinScat_BeamStatistics")
    global_peak_loc = getattr(SP2_Globals_Match_Igor, f"{scat_var}_PkLoc")
    
    split_pos_pysp2 = f"{split_var}_SplitPos_PySP2"
    scat_peakpos_igor = f"{scat_var}_FitPeakPos"
    scat_peakpos_pysp2 = f"{scat_var}_FitPeakPos_PySP2"
    scat_data = f"{scat_var}_Data_PySP2"
    scat_offset_igor = f"{scat_var}_FitOffset"
    scat_offset_pysp2 = f"{scat_var}_FitOffset_PySP2"
    
    if scat_from == 'Igor': 
        scat_peakht   = f"{scat_var}_FitPeakHt"
        scat_saturated = f"{scat_var}_saturated"
    
        # Make a safe integer copy of Classification (or reuse Classification_int if you already created it)
        cls = combined_ds['Classification']
        cls_i64 = xr.DataArray(
            np.nan_to_num(cls.values, nan=0).astype(np.int64),
            dims=cls.dims, coords=cls.coords
        )
    
        filter_condition = (cls_i64 & incand_sum) == 0

    else:
        scat_peakht = f"{scat_var}_FitPeakHt_PySP2"
        scat_saturated = f"{scat_var}_saturated_PySP2"
        scat_filter = 'No_incand_as_1_PySP2'
        filter_condition = combined_ds[scat_filter] == 1

    unsat_scat = np.logical_and.reduce((
        (combined_ds[scat_peakht].values > global_scat_min_beamstats), # This value is oddly 1600, will probably change in the future
        filter_condition.values,
        combined_ds[scat_saturated].values == 0))
    
    unsat_scat_da = xr.DataArray(
        unsat_scat,
        dims=['global_event_index'],
        coords={'global_event_index': combined_ds['global_event_index']}
    )
    
    if center_determination == 'split2center':
        current_center = combined_ds[split_pos_pysp2].where(unsat_scat_da, drop=True) + med_split2center
    elif center_determination == 'peakpos':
        current_center = combined_ds[scat_peakpos_igor].where(unsat_scat_da, drop=True) if scat_from == 'Igor' else combined_ds[scat_peakpos_pysp2].where(unsat_scat_da, drop=True)
    else:
        raise ValueError("Invalid method for center_determination! Please use 'split2center' or 'peakpos'.")
    
    current_shift = current_center - global_peak_loc
    
    # decided to subsample so for loop doesn't take so long
    # current_shift_values = current_shift.values
    # scat_trace = combined_ds[scat_data].where(unsat_scat_da, drop=True)
    
    # Shift traces
    # shifted_traces = np.array([shift_trace(trace, shift) for trace, shift in zip(scat_trace, current_shift_values)])
    
    # Now subsampling only 1% of the data to speed things up
    # Subsample 1% of valid particles
    valid_indices = current_shift.global_event_index.values
    n_sample = max(1, int(0.01 * len(valid_indices)))
    sampled_indices = np.random.choice(valid_indices, size=n_sample, replace=False)
    available_indices = np.intersect1d(sampled_indices, combined_ds['global_event_index'].values)
    
    # Select traces and shifts for sampled indices
    scat_trace = combined_ds[scat_data].sel(global_event_index=available_indices)
    current_shift_values = current_shift.sel(global_event_index=available_indices).values
    
    # Apply shift on sampled subset
    shifted_traces = np.array([shift_trace(trace, shift) for trace, shift in zip(scat_trace, current_shift_values)])    
    
    shifted_da = xr.DataArray(
    shifted_traces,
        dims=("global_event_index", "columns"),
        coords={
            "global_event_index": 
                scat_trace.coords["global_event_index"],
            "columns": np.arange(shifted_traces.shape[1])  # assuming it's 100
        }
    )    
    # Select offsets for sampled indices
    offsets_da = combined_ds[scat_offset_igor].sel(global_event_index=available_indices) \
        if scat_from == 'Igor' \
        else combined_ds[scat_offset_pysp2].sel(global_event_index=available_indices)
    
    # Broadcast offsets to subtract per column
    shifted_da_offset = shifted_da - offsets_da.expand_dims({"columns": shifted_da["columns"]})
    
    print("shifted_da shape:", shifted_da.shape)
    print("offsets_da shape:", offsets_da.shape)
    print("shifted_da_offset shape:", shifted_da_offset.shape)
    
    # Normalize each trace by area
    areas = xr.apply_ufunc(
        area_nan,
        shifted_da_offset,
        input_core_dims=[["columns"]],
        vectorize=True
    )
    normalized_da = shifted_da_offset / areas
    
    # Calculate statistics across particles
    median_trace = normalized_da.median(dim="global_event_index")
    percentiles = normalized_da.quantile(q=[0.10, 0.25, 0.75, 0.90], dim="global_event_index")
    
    # Renormalize median to unity
    median_peak = median_trace.max()
    normalized_median = median_trace / median_peak
    normalized_percentiles = percentiles / median_peak
    
    median_coefs, fitted_profile, residuals, r_squared = fit_median_beam_profile(normalized_median)
    
    return {
        "median_trace_not_forced": normalized_median,
        "median_trace_forced_gaussian": fitted_profile,
        "median_coefs": median_coefs,
        "residuals_gaussian_fit": residuals,
        "r_squared_gaussian_fit": r_squared,
        "percentiles_not_forced": {
            "p10": percentiles.sel(quantile=0.10),
            "p25": percentiles.sel(quantile=0.25),
            "p75": percentiles.sel(quantile=0.75),
            "p90": percentiles.sel(quantile=0.90),
        }
    }

def save_method_result(output_folder, flight_date, method_key, result_dict):
    """
    Save individual method result to NetCDF file.
    Print shapes and types to debug.
    """

    os.makedirs(output_folder, exist_ok=True)
    ds = xr.Dataset()

    print(f"\n--- Saving result for {flight_date} ({method_key}) ---")
    for k, v in result_dict.items():
        print(f"\nKey: {k}")
        print(f"Type: {type(v)}")
        
        # If it's a list with a single item, extract it for easier handling
        if isinstance(v, list) and len(v) == 1:
            v = v[0]
            
        if isinstance(v, xr.DataArray):
            print(f"Shape: {v.shape}")
            print(f"Dims: {v.dims}")
            ds[k] = v # Keep dimensions as-is
        elif isinstance(v, np.ndarray):
            print(f"NDArray shape: {v.shape}")
            if v.ndim == 1:
                if len(v) == 100:
                    ds[k] = xr.DataArray(v, dims=['columns'])
                else:
                    ds[k] = xr.DataArray(v, dims=[f'{k}_dim'])
            else:
                ds[k] = xr.DataArray(v)  # Let xarray handle multidim arrays
        elif isinstance(v, (float, int)):
            ds[k] = xr.DataArray([v], dims=[f'{k}_dim'])  # wrap scalar as 1D
        elif isinstance(v, list) and all(isinstance(item, xr.DataArray) for item in v):
            print("List of DataArrays, attempting concat along 'trace'")
            try:
                arr = xr.concat(v, dim='trace')
                print(f"  Concatenated shape: {arr.shape}")
                ds[k] = arr
            except Exception as e:
                print(f"  ERROR concatenating {k}: {e}")
        elif isinstance(v, list) and all(isinstance(item, (float, int, np.number)) for item in v):
            ds[k] = xr.DataArray(v, dims=[f'{k}_dim'])
        else:
            print(f"Skipping unsupported type for key: {k}")

    output_filename = f"Beamshape_results_{flight_date}_{method_key}.nc"
    ds.to_netcdf(os.path.join(output_folder, output_filename))
    print(f"Saved {output_filename} to {output_folder}.")

def my_pysp2_beam_shape(combined_ds, beam_position_from='peak maximum', Globals=None, scattering_gain='SCHG'):
    """    
    Decided on 4/17/2025 to not use PySP2 code for getting the beam shape because I was running
    into error after error.
    This code follows the same logic as leo_fit.py, but I did not use the code from pysp2.
    
    Calculates the beam shape needed to determine the laser intensity profile
    used for leading-edge-only fits. The beam position is first determined
    from the position of the peak. The beam profile is then calculated by
    positioning all the peaks to that position. The beam shape is then the mean
    of all the normalized profiles arround that position.
    
    Parameters
    ----------
    combined_ds : xarray Dataset
            Dataset with gaussian fits. The input data set is retuned by 
            pysp2.util.gaussian_fit().

    Globals: DMTGlobals structure or None
        DMTGlobals structure containing calibration coefficients and detector 
        signal limits.
        
    beam_position_from : str
           'peak maximum' = construct the beam profile arround the maximum peak
           poistion. The maximum peak position is determied from the peak-height
           weighted average peak position.
           'split detector' = construct the beam profile around the split position.
           The split position is taken from the split detector. Not working yet.
           
    Returns
    -------
    coeff : numpy array with gaussian fit [amplitude, peakpos, width, base] 
            of the beam shape profile.
    beam_profile : numpy array with the beam profile calculated from the mean
                   of all the profiles. The array has as many data points as 
                   the input data.

    """        
    num_base_pts_2_avg = 5
    bins=combined_ds['column']
    
    scat_var = scattering_gain # SCHG or SCLG
    scat_peakfwhm_pysp2 = f"{scat_var}_FitPeakFWHM_PySP2"
    scat_peakht_pysp2 = f"{scat_var}_FitPeakHt_PySP2"
    scat_peakpos_pysp2 = f"{scat_var}_FitPeakPos_PySP2"
    scat_data_pysp2 = f"{scat_var}_Data_PySP2"
    
    #boolean array for ok particles in the high gain channel
    # All boolean filters
    only_scattering = xr.DataArray(
        np.logical_and.reduce((
            combined_ds[scat_peakfwhm_pysp2] > Globals.ScatMinWidth,
            combined_ds[scat_peakfwhm_pysp2] < Globals.ScatMaxWidth,
            combined_ds[scat_peakht_pysp2] > Globals.ScatMinPeakHt1,
            combined_ds[scat_peakht_pysp2] < Globals.ScatMaxPeakHt1,
            combined_ds[scat_peakpos_pysp2] < Globals.ScatMaxPeakPos,
            combined_ds[scat_peakpos_pysp2] > Globals.ScatMinPeakPos,
            combined_ds['BBHG_FitPeakHt_PySP2'] < Globals.IncanMinPeakHt1,
        )),
        dims=['global_event_index'],
        coords={'global_event_index': combined_ds['global_event_index']}
    )
    
    # Use .where with drop=True to filter
    my_scatterers = combined_ds.where(only_scattering, drop=True)
        
    print('Purely scattering particles for beam analysis ::',
      only_scattering.sum().item())
    
    #weighted mean of beam peak position. Weight is scattering amplitude. Do not load in .values like pysp2 code does.
    peak_pos = int(
        (my_scatterers[scat_peakpos_pysp2] * my_scatterers[scat_peakht_pysp2]).sum().item()
        / my_scatterers[scat_peakht_pysp2].sum().item()
    )
        
    # Step 2: Apply the normalization and shifting
    shifted_profiles = xr.apply_ufunc(
        normalize_and_shift,
        my_scatterers[scat_data_pysp2],
        input_core_dims=[["column"]],
        output_core_dims=[["column"]],
        kwargs=dict(peak_target_idx=peak_pos, num_base_pts=num_base_pts_2_avg),
        vectorize=True,
        dask="parallelized",
        output_dtypes=[my_scatterers[scat_data_pysp2].dtype]
    )

    #get the beam profile
    beam_profile_not_forced = shifted_profiles.median(dim="global_event_index", skipna=True)
    percentiles = shifted_profiles.quantile(q=[0.10, 0.25, 0.75, 0.90], dim="global_event_index")
    
    y = np.squeeze(beam_profile_not_forced.values)
    x = np.squeeze(beam_profile_not_forced["column"].values)
    #find values that are lower than 5% of the max value.
    low_values = np.where(y < 0.05)[0] # Provides me the indices meeting the condition
    #fit the gaussian curve to the beginning of the profile only. The tail 
    #can deviate from zero substantially and is not of interest.
    fit_candidates = low_values[low_values > peak_pos]
    if fit_candidates.size > 0:
        fit_to = fit_candidates.min()
    else:
        fit_to = len(x)  # Fallback: fit to full profile
    
    #initial guess: p0 = [amplitude, peak_position, width, baseline]
    p0 = np.array([(np.nanmax(y) - np.nanmin(y)), 
                   np.nanargmax(y), 
                   10, # Matches the guess I send in igor beam profile guess. 
                   np.nanmin(y)
                   ], dtype=float)
    #fit gaussian curve
    #coeff[amplitude, peakpos, width , baseline]
    median_coefs, var_matrix = curve_fit(_gaus, 
                                  x[:fit_to],
                                  y[:fit_to], 
                                  p0=p0, method='lm', maxfev=40, ftol=1e-3)
    fitted_profile = gaussian_with_offset(x, *median_coefs)
    residuals = beam_profile_not_forced.values - fitted_profile
    
    # Compute R²
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - (ss_res / ss_tot)
    
    result_dict = {
        "median_trace_not_forced": y,
        "median_trace_forced_gaussian": fitted_profile,
        "median_coefs": median_coefs,
        "residuals_gaussian_fit": residuals,
        "r_squared_gaussian_fit": r_squared,
        "percentiles_not_forced": {
            "p10": percentiles.sel(quantile=0.10),
            "p25": percentiles.sel(quantile=0.25),
            "p75": percentiles.sel(quantile=0.75),
            "p90": percentiles.sel(quantile=0.90),
            }
        }
    
    return result_dict 

# %% Functions to reformat data and prepare it for beam profile calculation

def hdf5_to_xarray_just_varnames(hdf, varnames):
    data_vars = {}
    for varname in varnames:
        if varname not in hdf:
            print(f"Warning: '{varname}' not found in file.")
            continue

        data = hdf[varname][:]
        if data.ndim == 1:
            data_vars[varname] = xr.DataArray(data, dims=["global_event_index"])
        elif data.ndim == 2:
            data_vars[varname] = xr.DataArray(
                data,
                dims=["global_event_index", "column"],
                coords={"column": np.arange(data.shape[1])}
            )
        else:
            print(f"Skipping '{varname}' due to unexpected shape: {data.shape}")
            continue

    return xr.Dataset(data_vars)

def netcdf_to_xarray_just_varnames(filepath, varnames, varnames_rename):
    with xr.open_dataset(filepath, engine='h5netcdf', decode_cf=False) as ds:
        ds = ds[varnames]
    return ds.rename(dict(zip(varnames, varnames_rename)))

def add_pysp2_xarray_to_hdf5(hdf, pysp2_ds, group_name=None):
    dataset_names = list(pysp2_ds.data_vars)
    dataset_values = [pysp2_ds[var].values for var in dataset_names]
    BC_proc.write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name)
    
def convert_beam_shape_stats_to_xarray(stats_dict):
    data_vars = {}
    max_lengths = {}

    # First pass: determine max lengths for padding
    for method, result in stats_dict.items():
        for key, val in result.items():
            if isinstance(val, (list, np.ndarray)):
                val = np.array(val).squeeze()
            elif np.isscalar(val):  # handle single values like floats or ints
                val = np.array([val])
            else:
                continue  # skip unsupported types
                
            if val.ndim > 1:
                raise ValueError(f"Value for key '{key}' has unexpected shape {val.shape} after squeeze.")
            
            val_len = 1 if val.ndim == 0 else len(val)    
            
            if key not in max_lengths or val_len > max_lengths[key]:
                max_lengths[key] = val_len

    # Second pass: collect padded arrays
    for key in max_lengths:
        data_vars[key] = []

    method_names = []

    for method, result in stats_dict.items():
        method_names.append(method)
        for key in max_lengths:
            val = np.array(result.get(key, []))
            # Always convert to flat 1D array
            val = np.atleast_1d(val).flatten() # ensures a true 1D array, regardless of input type.

            if val.ndim > 1:
                raise ValueError(f"Value for key '{key}' has unexpected shape {val.shape} after squeeze.")
            
            padded = np.full((max_lengths[key],), np.nan)
            # Check if val can be broadcast into padded[:len(val)]
            if val.ndim != 1:
                raise ValueError(f"Value for key '{key}' has unexpected shape {val.shape} after flattening.")
    
            padded[:len(val)] = val
            data_vars[key].append(padded)

    # Convert to xarray Dataset
    coords = {
        "method": method_names,
    }

    dataset_vars = {
        key: (["method", f"{key}_dim"], np.stack(val_list))
        for key, val_list in data_vars.items()
    }

    return xr.Dataset(dataset_vars, coords=coords)


    
# %% Intermediate calculations to determine beam profile

def shift_trace(trace: np.ndarray, shift: int) -> np.ndarray:
    """
    Shifts a 1D NumPy array left or right depending on the shift value.
    Positive shift -> left
    Negative shift -> right
    Output has the same length as input.
    New entries are filled with the last valid value.
    """
    trace = trace.copy()
    n = len(trace)

    if np.isnan(shift) or not np.isfinite(shift):
        return np.full_like(trace, np.nan)

    shift = int(round(shift))
    
    if shift == 0:
        return trace

    if shift > 0:
        # Left shift
        shifted = np.empty_like(trace)
        if shift >= n:
            shifted[:] = trace[-1]
        else:
            shifted[:-shift] = trace[shift:]
            shifted[-shift:] = trace[-1]
    else:
        # Right shift
        shift = abs(shift)
        shifted = np.empty_like(trace)
        if shift >= n:
            shifted[:] = trace[0]
        else:
            shifted[shift:] = trace[:-shift]
            shifted[:shift] = trace[0]

    return shifted

def area_nan(trace: np.ndarray) -> float:
    """Compute area under curve, ignoring NaNs, using trapezoidal rule."""
    if np.all(np.isnan(trace)):
        return np.nan
    not_nan = ~np.isnan(trace)
    x = np.arange(len(trace))
    return np.trapz(trace[not_nan], x[not_nan])

def fit_median_beam_profile(median_trace):
    # Fit the normalized median trace
    x = median_trace.coords["columns"].values
    y = median_trace.values

    # Initial guess: amplitude=1, peakpos at max y or mu, width=10, base=0
    initial_guess = [1, x[np.argmax(y)], 10, 0]

    try:
        popt, _ = curve_fit(gaussian_with_offset, x, y, p0=initial_guess)
        fitted_profile = gaussian_with_offset(x, *popt) # compute fitted curve
        residuals = y - fitted_profile
        
        # Compute R²
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
    except RuntimeError:
        print("Fit failed. Returning NaNs.")
        popt = [np.nan, np.nan, np.nan, np.nan]
        fitted_profile = np.full_like(x, np.nan)
        residuals = np.full_like(x, np.nan)
        r_squared = np.nan

    return np.array(popt), fitted_profile, residuals, r_squared  # popt will have [amplitude, peakpos, width, base]

def gaussian_with_offset(x, amplitude, peakpos, width, base):
    # Define a Gaussian with a base offset
    return amplitude * np.exp(-0.5 * ((x - peakpos) / width) ** 2) + base

def normalize_and_shift(trace, peak_target_idx, num_base_pts=5):
    base = np.mean(trace[:num_base_pts])
    peak_height = trace.max() - base
    if peak_height == 0:
        return np.full_like(trace, np.nan)
    
    norm_profile = (trace - base) / peak_height
    peak_pos = np.argmax(trace)
    shift = peak_target_idx - peak_pos
    
    if shift > 0:
        return np.pad(norm_profile[:len(trace)-shift], (shift, 0), mode='constant', constant_values=np.nan)
    elif shift < 0:
        return np.pad(norm_profile[-shift:], (0, -shift), mode='constant', constant_values=np.nan)
    else:
        return norm_profile
    
# %% Plot laser gaussian profiles

def plot_laser_gaussian_profiles(plot_config, scat_channel):
    fs = 12
    fs = 6
    lw = 2
    n_cols, n_rows = 5, 4
    max_panels = n_cols * n_rows
    colors = ['blue', 'red', 'black', 'orange']
    x = np.arange(100)
    
    text_coords = [
        (0.05, 0.95),  # top left
        (0.95, 0.90),  # top right
        (0.05, 0.3),   # bottom left
        (0.95, 0.25),   # bottom right
    ]

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    axs = axs.flatten()
    
    beam_folder = plot_config['beam_folder']    
    subfolders = sorted(os.listdir(beam_folder))
    panel_index = 0
    
    for j, subfolder in enumerate(subfolders, start=1):  # j is RF number
        if panel_index >= max_panels:
            break
        
        subfolder_path = os.path.join(beam_folder, subfolder, scat_channel)        
        beam_filepath = os.path.join(subfolder_path, 'Beam_stats_all_methods.nc')
        
        if not os.path.isfile(beam_filepath):
            continue
        
        with xr.open_dataset(beam_filepath, decode_times=False) as ds:
            forced_gaussians = ds['median_trace_forced_gaussian']  # shape (method, columns)
            median_coefs = ds['median_coefs']                      # shape (method, 4)
            median_r2 = ds['r_squared_gaussian_fit']               # shape (method,)
            split2center = ds['median_split2center']               # shape (method,)
            methods = ds['method'].values                          # list of method names (strings)
        
        ax = axs[panel_index]        
        
        for i, method_name in enumerate(methods):
            if i >= len(colors):
                break  # avoid index error

            gaussian = forced_gaussians.isel(method=i).values
            coefs = median_coefs.isel(method=i).values
            r2 = median_r2.isel(method=i).values
            split = split2center.isel(method=i).values
            color = colors[i]
            
            method_str = str(method_name.item()) if hasattr(method_name, "item") else str(method_name)
            
            text = (
                f"{method_str}\n"
                f"A = {coefs[0].item():.3f}, μ = {coefs[1].item():.1f}\nσ = {coefs[2].item():.1f}, B = {coefs[3].item():.3f}\n"
                f"R² = {r2.item():.3f}, Split2Center = {split.item():.2f}"
            )
            
            x_text, y_text = text_coords[i]
            
            ax.plot(x, gaussian, color=color, linewidth=lw, label=method_name)
            ax.text(x_text, y_text, text, color=color, fontsize=fs, fontweight='bold', 
                    ha='left' if x_text < 0.5 else 'right',
                    va='top', transform=ax.transAxes) # << key part: use axes coords
                    
        ax.set_xlim([0, 100])
        ax.set_ylim([0, 1.1])
        ax.set_title(f'RF{j:02d} - {subfolder}', fontsize=fs, fontweight='bold')
        panel_index += 1
            
    plt.tight_layout()  
    plt.show() 
    
def histogram_of_laser_beam_widths(beam_shape_folder):
    num_bins = 15
    subfolders = sorted(os.listdir(beam_shape_folder))

    schg_gaussian_widths = []
    sclg_gaussian_widths = []
    
    for subfolder in subfolders:
        subfolder_path = os.path.join(beam_shape_folder, subfolder)
        
        for array, channel in zip([schg_gaussian_widths, sclg_gaussian_widths], ['SCHG', 'SCLG']):
            channel_path = os.path.join(subfolder_path, channel)
            if not os.path.isdir(channel_path):
                continue
                
            nc_files = sorted(f for f in os.listdir(channel_path) if f.endswith(".nc"))
            
            for nc_file in nc_files:
                nc_filepath = os.path.join(channel_path, nc_file)
                try:
                    with xr.open_dataset(nc_filepath, decode_times=False) as ds:
                        if 'Median_coefs' in ds:
                            width = np.squeeze(ds['Median_coefs'].values)[2]
                            array.append(width)
                        elif 'coefs' in ds:
                            width = np.squeeze(ds['coefs'].values)[2]
                            array.append(width)
                            
                except Exception as e:
                    print(f"Failed to read {nc_filepath}: {e}")
    
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    
    for ax, data, title in zip(axs, [schg_gaussian_widths, sclg_gaussian_widths], ['SCHG', 'SCLG']):
        ax.hist(data, bins=num_bins, color='gray', edgecolor='black')
        ax.set_title(f"{title} Beam Widths (σ)")
        ax.set_xlabel("σ (timesteps)")
        ax.set_ylabel("Frequency")
        ax.grid(True, linestyle='--', alpha=0.5)
        if data:
            ax.text(0.95, 0.95, f"N points = {len(data)}\nMean = {np.mean(data):.2f}\nStd = {np.std(data):.2f}", 
                    transform=ax.transAxes, ha='right', va='top', fontsize=9, bbox=dict(facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    plt.show()
    
def calc_running_avg_split2center(plot_config, specific_subfolder=None, window=200):
    incand_sum_no_nb = 2 | 32 # NOT allowing NBLG or NBHG
    scat_sum = 1 | 16
    hdf5_folder = plot_config['hdf5_folder']
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # Do not want to work with other flights besides ARCSIX right now. 
        if subfolder == '20240315':
            continue
        elif subfolder == '21360201':
            continue
        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_SP2 = concavity.first_match(os.path.join(hdf5_subfolder_path, '*_SP2.h5*'))
            hdf5_filepath_PBP = concavity.first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        print(f"SP2 file for {subfolder}: {hdf5_filepath_SP2}")
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
            
        if hdf5_filepath_PBP is None or not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            continue
        
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
            classification = hdf['Classification'][:].astype(np.int64)
            schg_saturated_all = hdf['SCHG_saturated'][:].astype(bool)
            sclg_saturated_all = sclg_saturated_all = hdf['SCLG_saturated'][:].astype(bool)
            
            schg_pkpos_all = hdf['SCHG_FitPeakPos'][:]
            sclg_pkpos_all = hdf['SCLG_FitPeakPos'][:]
            
            sphg_split_point_all = hdf['SPHG_SplitPos_PySP2'][:]
            splg_split_point_all = hdf['SPHG_SplitPos_PySP2'][:]
            
        n_particles = classification.size()
        split2center_avg = np.full(n_particles,np.nan)
        
        # Define masks
        purely_scat_mask = ((classification & scat_sum) > 0) & ((classification & incand_sum_no_nb) == 0)
        scat_incand_mask = ((classification & scat_sum) > 0) & ((classification & incand_sum_no_nb) > 0)
        
        buffer = deque(maxlen=window) # double-ended queue
        
        
        
        
            
            
    