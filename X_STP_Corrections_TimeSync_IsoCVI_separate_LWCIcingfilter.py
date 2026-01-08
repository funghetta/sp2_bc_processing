# -*- coding: utf-8 -*-
"""
Created on Tue Apr 22 08:56:51 2025

@author: eedward5

These functions help to massage the raw SP2 data into 'final output' type data.
Mass concentrations, number and mass distributions are all converted to values at STP.
I then bring in merge file data and specifically pay attention to the CVI flag.
I separate the SP2 data based on the inlet (CVI versus isokinetic).
I apply the relevant time shift in the SP2 data for each flight for both the isokinetic inlet and CVI.
Then I filter the SP2 data on the isokinetic inlet for icing.
"""
import os
import h5py
import xarray as xr
import numpy as np
import copy
import pandas as pd
from my_logger import Logger

def process_SP2_STP_CVI_timesync_icing(hdf5_folder, merge_data_folder, takeoff_landing_excel_filepath, takeoff_landing_excel_sheet, icing_excel_filepath, cvi_outpath, iso_outpath, T0, P0, subgroup_ds_names, dim_name_map, concentration_vars_to_stp, time_lags, preserved_vars):
    log_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Console Log'
    log_filename = 'STP_CVI_timesync_icing_console_output.txt'
    log_filepath = os.path.join(log_folder, log_filename)
    logger = Logger(log_filepath)
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):# ['20240531'], start=1):
    # for j, subfolder in enumerate(['20240816'], start=1): #(os.listdir(hdf5_folder), start=1):
        # j = 20
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        merge_filepath = os.path.join(merge_data_folder, f"{subfolder}.nc")
        flight_key = f"RF{j:02d}_{subfolder}"  # e.g., RF01_20240531
        time_lag = time_lags[j-1] # j indexing starts at 1, so need to subtract an index to get the right time lag.
        
        # First create dataset that has SP2 concentrations corrected to standard temperature and pressure
        output_ds_sp2_stp = create_STP_ds(T0, P0, subgroup_ds_names, dim_name_map, concentration_vars_to_stp, subfolder, subfolder_path)
        if output_ds_sp2_stp is None:
            print(f"Skipping {subfolder} because STP dataset was not created.")
            continue  # Skip to next subfolder
        # Now I need to shift the SP2 data by time_lag.
        output_ds_sp2_time_shift = shift_SP2_data_by_time_lag(output_ds_sp2_stp, time_lag, subfolder)
        # Next I need to bring in the merge data and create a larger dataset that combines the time-shifted SP2 (at STP) data with the rest of the merge data.
        merge_sp2_ds = combine_sp2_and_merge_file_data(output_ds_sp2_time_shift, merge_filepath, subfolder)
        # Cut off this data set by take off and landing.
        merge_sp2_ds = cutoff_takeoff_landing(merge_sp2_ds,takeoff_landing_excel_filepath, takeoff_landing_excel_sheet, subfolder)
        # Now need to divide the merge_sp2_ds data based on InletFlag.
        merge_sp2_iso_ds, merge_sp2_cvi_ds = separate_ds_by_inlet_flag(merge_sp2_ds, preserved_vars)
        # Need to filter merge_sp2_iso_ds for inlet icing and LWC.
        merge_sp2_iso_ds = filter_iso_ds_for_icing(merge_sp2_iso_ds, icing_excel_filepath, subfolder)
        # And finally just need to identify periods where LWC is > 0.02 g/m3 for any of the probes of interest.
        merge_sp2_iso_ds = filter_iso_for_lwc(merge_sp2_iso_ds)
        
        # Save CVI datasets as NetCDF files for each flight
        cvi_output_filename = f"{flight_key}_CVI.nc"
        if merge_sp2_cvi_ds.sizes.get('time', 0) > 0:
            merge_sp2_cvi_ds.to_netcdf(os.path.join(cvi_outpath, cvi_output_filename))
            print(f"Saved {cvi_output_filename} to {cvi_outpath}.")
        else:
            print(f"Skipped saving {cvi_output_filename} because dataset is empty.")
        
        # Save isokinetic datasets as NetCDF files for each flight
        iso_output_filename = f"{flight_key}_ISO.nc"
        if merge_sp2_iso_ds.sizes.get('time', 0) > 0:
            merge_sp2_iso_ds.to_netcdf(os.path.join(iso_outpath, iso_output_filename))
            print(f"Saved {iso_output_filename} to {iso_outpath}.")
        else:
            print(f"Skipped saving {iso_output_filename} because dataset is empty.")

            
def create_STP_ds(T0, P0, subgroup_ds_names, dim_name_map, concentration_vars_to_stp, subfolder, subfolder_path):
    output_dict = {} # There will be one of these for each flight. Probably best to save them each individually in an output folder.
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if not (os.path.isdir(subfolder_path) and subfolder.isdigit()):
        return None
        
    hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
    hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
    
    if not os.path.exists(hdf5_filepath_PBP):
        print(f"Skipping {subfolder}, missing HDF5 PBP file.")
        return None
    
    with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
        # Create mapping from group key to actual h5py group
        group_mapping = {
            'root': hdf,
            'ConcTser': hdf.require_group('ConcTser'),
            'SizeMassDist_1s_Resolution': hdf.require_group('SizeMassDist_1s_Resolution'),
            'SizeDistrPython_DontMatchIgor': hdf.require_group('SizeMassDist_1s_Resolution/SizeDistrPython_DontMatchIgor'),
            'LognormDistrPython_DontMatchIgor': hdf.require_group('SizeMassDist_1s_Resolution/LognormDistrPython_DontMatchIgor'),
        }

        for group_key, dataset_names in subgroup_ds_names.items():
            group = group_mapping[group_key]
            for var in dataset_names:
                if var in group:
                    output_dict[var] = group[var][:]
                else:
                    print(f"Dataset '{var}' not found in group '{group_key}' of {subfolder}")   
    
    # Separate out chamber variables first
    chamber_vars = ['ChamberP', 'ChamberT', 'ChamberTime']
    chamber_dict = {k: output_dict[k] for k in chamber_vars if k in output_dict}
    # Remaining vars that share time with 'Time_bin_centers'
    time_synced_dict = {k: v for k, v in output_dict.items() if k not in chamber_vars}
    
    # Now safely build the dataset
    output_ds = squeeze_singleton_dims(convert_to_xarray_with_time(time_synced_dict, time_var='Time_bin_centers', dim_name_map=dim_name_map))
    chamber_ds = squeeze_singleton_dims(convert_to_xarray_with_time(chamber_dict, time_var='ChamberTime', dim_name_map=dim_name_map))
    chamber_interp = chamber_ds.interp(time=output_ds.time)
    
    T = chamber_interp['ChamberT']  # Already converted to K by processing done to make SP2 mass concentration files
    P = chamber_interp['ChamberP']  # Already in mbar or hPa            
    V_sp2_V_std = (T / T0) * (P0 / P) # Multiply by this to get STP concentrations
    output_ds['STP_correction_factor'] = ('time', V_sp2_V_std.data)
    
    output_ds_stp = copy.deepcopy(output_ds)            
    output_ds_stp = convert_sp2_conc_to_stp(output_ds_stp, concentration_vars_to_stp, subfolder, stp_factor_var='STP_correction_factor') 
    return output_ds_stp       

def squeeze_singleton_dims(ds):
    """Remove unnecessary singleton dimensions from dataset variables."""
    for var in ds.data_vars:
        if 1 in ds[var].shape and ds[var].ndim > 1:
            squeezed = ds[var].squeeze()
            # Only replace if shape changed to avoid unintentional loss
            if squeezed.shape != ds[var].shape:
                ds[var] = squeezed
    return ds

def convert_to_xarray_with_time(var_dict, time_var='Time_bin_centers', dim_name_map=None):
    time_array = var_dict[time_var]
    time_len = len(time_array)
    dim_name_map = dim_name_map or {}
    data_vars = {}
    coords = {'time': time_array}

    for var_name, data_array in var_dict.items():
        if data_array.shape[0] == time_len and data_array.ndim > 1 and data_array.shape[1] == 1:
            data_array = data_array.squeeze()  # <- squeeze singleton dims

        if var_name == time_var:
            continue

        # Case 1: matches time length — treat as time series
        if data_array.shape[0] == time_len:
            if data_array.ndim == 1:
                dims = dim_name_map.get(var_name, ('time',))
            else:
                dims = dim_name_map.get(var_name, ('time', f"{var_name}_col"))
            data_vars[var_name] = (dims, data_array)
        # Case 2: Static / bin-only arrays
        else:
            if data_array.ndim == 1:
                dims = (dim_name_map.get(var_name, f"{var_name}_dim"),) # the comma is intentional and necessary. It creates a tuple with one element, which is required by xarray to correctly interpret dimension names.
            elif data_array.ndim == 2:
                dim1 = dim_name_map.get(f"{var_name}_dim0", f"{var_name}_dim0")
                dim2 = dim_name_map.get(f"{var_name}_dim1", f"{var_name}_dim1")
                dims = (dim1, dim2)
            else:
                raise ValueError(f"Unsupported shape for {var_name}: {data_array.shape}")

            data_vars[var_name] = (dims, data_array)

    return xr.Dataset(data_vars, coords=coords)

def convert_sp2_conc_to_stp(ds, conc_vars, subfolder, stp_factor_var='STP_correction_factor'):
    vars_to_drop = []
    for var in conc_vars:
        if var in ds:
            corrected_name = f"{var}_STP"
            ds[corrected_name] = ds[var] * ds[stp_factor_var]
            vars_to_drop.append(var)
        else:
            print(f"Warning: {var} not found in dataset for STP correction.")
    # Just for peace of mind, I'll print out a few lines of change to confirm conversion worked properly.
    print(f"{subfolder}\nBHBL_BCMass_Conc\nBefore conversion:", ds['BHBL_BCMassConc'].values[:5])
    print("After conversion: ", ds['BHBL_BCMassConc_STP'].values[:5]) 
    print("STP correction factor", ds[stp_factor_var].values[:5])     
    return ds.drop_vars(vars_to_drop)
    
def shift_SP2_data_by_time_lag(ds, time_lag, subfolder):
    # Assume 'Time1Hz_SPM' is in seconds since some epoch (e.g., MATLAB datenum or similar)
    ds_shifted = ds.copy()
    
    if 'Time1Hz_SPM' in ds_shifted:
        # Apply the lag to the time variable
        ds_shifted['Time1Hz_SPM'] = ds_shifted['Time1Hz_SPM'] + time_lag

    # Also shift the time coordinate itself if needed
    if 'time' in ds_shifted.coords:
        ds_shifted = ds_shifted.assign_coords(time=ds_shifted['time'] + time_lag)
        
    # Want to print out the time shift to ensure it worked properly:
    print(f"{subfolder}\nTime before shift:", ds.time.values[:5].astype(int))
    print("Time after shift: ", ds_shifted.time.values[:5].astype(int))
    
    return ds_shifted

def combine_sp2_and_merge_file_data(sp2_ds, merge_filepath, subfolder, sp2_time_coord='time'): 
    # Round and convert to integers
    sp2_ds['time'] = sp2_ds['time'].round().astype('int64')
    merge_ds = xr.open_dataset(merge_filepath) 
    # Want to compress and merge size distribution data.
    merge_ds = compress_merge_ds(merge_ds)
    
    # Separate time-independent variables (assumes they don't have 'time' as a dimension)
    time_indep_vars = {k: v for k, v in sp2_ds.data_vars.items() if 'time' not in v.dims}
    sp2_ds_time_dependent = sp2_ds.drop_vars(time_indep_vars.keys())
    
    # Align only the time-dependent parts
    sp2_ds_aligned, merge_ds_aligned = xr.align(sp2_ds_time_dependent, merge_ds, join='right')
    
    # Merge aligned datasets
    combined_ds = merge_ds_aligned.merge(sp2_ds_aligned)
    
    # Re-add the time-independent variables without broadcasting them
    for varname, var in time_indep_vars.items():
        combined_ds[varname] = var
    
    # Printing out information to confirm merge worked properly
    # Get the first 5 time values from merge_ds
    merge_times = merge_ds['time'].isel(time=slice(0, 5))
    
    # Print the corresponding values from sp2_ds for those times
    print(f"{subfolder}")
    print("sp2_ds['BHBL_BCMassConc_STP'] values for the first 5 times in sp2_ds:")
    print(sp2_ds.sel(time=merge_times.values)['BHBL_BCMassConc_STP'])
    
    print("\nsp2_ds['Time1Hz_SPM'] values for the first 5 times in sp2_ds:")
    print(sp2_ds.sel(time=merge_times.values)['Time1Hz_SPM'])
    
    # Print the first 5 values from combined_ds
    print("\ncombined_ds['time'] values at first 5 time indices in combined_ds:")
    print(combined_ds['time'].isel(time=slice(0, 5)))
    
    print("\ncombined_ds['BHBL_BCMassConc_STP'] values at first 5 time indices in combined_ds:")
    print(combined_ds['BHBL_BCMassConc_STP'].isel(time=slice(0, 5)))
    
    return combined_ds

def compress_merge_ds(merge_ds):
    try:
        APS_ZIEMBA = xr.concat([
            merge_ds[resolve_bin_var(merge_ds, "APS_Bin", i, suffixes=["_ZIEMBA", ""])]
            for i in range(1, 14)
        ], dim="APS_bin_dim")
        for i in range(1, 14):
            del merge_ds[resolve_bin_var(merge_ds, "APS_Bin", i, suffixes=["_ZIEMBA", ""])]
        merge_ds['APS_ZIEMBA'] = APS_ZIEMBA
    except KeyError:
        pass

    try:
        POPS_BROWN = xr.concat([
            merge_ds[resolve_bin_var(merge_ds, "POPS_Bin", i, suffixes=["_BROWN", ""])]
            for i in range(0, 16)
        ], dim="POPS_bin_dim")
        for i in range(0, 16):
            del merge_ds[resolve_bin_var(merge_ds, "POPS_Bin", i, suffixes=["_BROWN", ""])]
        merge_ds['POPS_BROWN'] = POPS_BROWN
    except KeyError:
        pass

    try:
        UHSAS_BROWN = xr.concat([
            merge_ds[resolve_bin_var(merge_ds, "UHSAS_Bin", i, suffixes=["_BROWN", ""])]
            for i in range(1, 100)
        ], dim="UHSAS_bin_dim")
        for i in range(1, 100):
            del merge_ds[resolve_bin_var(merge_ds, "UHSAS_Bin", i, suffixes=["_BROWN", ""])]
        merge_ds['UHSAS_BROWN'] = UHSAS_BROWN
    except KeyError:
        pass

    try:
        F2DS10H_area_LAWSON = xr.concat([merge_ds[f"abin{i:02d}"] for i in range(1, 62)], dim="abin_dim")
        for i in range(1, 62):
            del merge_ds[f"abin{i:02d}"]
        merge_ds['F2DS10H_area_LAWSON'] = F2DS10H_area_LAWSON
    except KeyError:
        pass

    try:
        F2DS10H_numbconc_LAWSON = xr.concat([merge_ds[f"cbin{i:02d}"] for i in range(1, 62)], dim="cbin_dim")
        for i in range(1, 62):
            del merge_ds[f"cbin{i:02d}"]
        merge_ds['F2DS10H_numbconc_LAWSON'] = F2DS10H_numbconc_LAWSON
    except KeyError:
        pass

    try:
        F2DS10H_mass_LAWSON = xr.concat([merge_ds[f"mbin{i:02d}"] for i in range(1, 62)], dim="mbin_dim")
        for i in range(1, 62):
            del merge_ds[f"mbin{i:02d}"]
        merge_ds['F2DS10H_mass_LAWSON'] = F2DS10H_mass_LAWSON
    except KeyError:
        pass

    try:
        F2DS10H_numb_LAWSON = xr.concat([merge_ds[f"nbin{i:02d}"] for i in range(1, 62)], dim="nbin_dim")
        for i in range(1, 62):
            del merge_ds[f"nbin{i:02d}"]
        merge_ds['F2DS10H_numb_LAWSON'] = F2DS10H_numb_LAWSON
    except KeyError:
        pass

    try:
        FIMS_WANG = xr.concat([
            merge_ds[resolve_bin_var(merge_ds, "n_Dp_", i, suffixes=["_WANG", ""], zero_pad=False)]
            for i in range(1, 31)
        ], dim="WANG_bin_dim")
        for i in range(1, 31):
            del merge_ds[resolve_bin_var(merge_ds, "n_Dp_", i, suffixes=["_WANG", ""], zero_pad=False)]
        merge_ds['FIMS_WANG'] = FIMS_WANG
    except KeyError:
        pass

    return merge_ds


def resolve_bin_var(ds, base, index, suffixes=["_BROWN", "_ZIEMBA", "_LAWSON", "_WANG", ""], zero_pad=True):
    """
    Resolves the correct variable name by trying suffixed versions of a base name with an index.
    If zero_pad is False, the index will not be zero-padded.
    """
    index_str = f"{index:02d}" if zero_pad else str(index)
    for suffix in suffixes:
        var_name = f"{base}{index_str}{suffix}"
        if var_name in ds:
            return var_name
    raise KeyError(f"No variable found for base '{base}{index_str}' with suffixes {suffixes}")


def cutoff_takeoff_landing(ds, excel_filepath, sheet_name, rf_date):
    # Read the Excel sheet
    df = pd.read_excel(excel_filepath, sheet_name=sheet_name)
    # Filter to rows that match the current flight (subfolder like '20240528')
    df_relevant = df[df['Date'].astype(str) == str(rf_date)]
    if df_relevant.empty:
        print(f"No matching entry for date {rf_date} in takeoff/landing sheet.")
        return ds
    
    takeoff_time = df_relevant['Takeoff_Time_SPM'].values[0]
    landing_time = df_relevant['Landing_Time_SPM'].values[0]
    
    flight_time_mask = (ds['time'] >= takeoff_time) & (ds['time'] <= landing_time)
    removed_rows = (~flight_time_mask).sum().item()
    print(f"Removed {removed_rows} rows for take off and landing from {rf_date}")
    
    # Separate time-dependent and time-independent variables
    time_dependent_vars = {k: v for k, v in ds.data_vars.items() if 'time' in v.dims}
    time_independent_vars = {k: v for k, v in ds.data_vars.items() if 'time' not in v.dims}
    
    # Apply mask only to time-dependent variables
    ds_time_dependent = xr.Dataset(time_dependent_vars, coords=ds.coords)
    ds_time_filtered = ds_time_dependent.where(flight_time_mask, drop=True)
    
    # Reconstruct the full dataset
    ds_filtered = ds_time_filtered
    for varname, var in time_independent_vars.items():
        ds_filtered[varname] = var

    return ds_filtered

def separate_ds_by_inlet_flag(ds, preserved_vars):
    # check_consecutive_nans(ds['InletFlag_LARGE_ZIEMBA']) # Techinically do not need to run this becaue I am using a direct data flag, and not one from the merge files.
    flag = ds['InletFlag_LARGE'].copy(deep=True) # Can rid of 'ZIEMBA' at the end because I can use ICARTT files directly downloaded from the ARCSIX website to reflect the changes Michael made to the flag. I am running with the originial flag for now. 
    time_vals = ds['time'].values
    # Identify CVI indices where flag == 1
    cvi_mask = (flag == 1)
    iso_mask = (flag == 0)

    # # Find NaN positions
    # nan_mask = flag.isnull()

    # # Extend CVI mask: if a NaN is preceded by 1, it's also CVI
    # nan_indices = np.where(nan_mask)[0]
    # for idx in nan_indices:
    #     if idx > 0 and cvi_mask[idx - 1]: # Checks if it's not the first index and that the preceeding inlet flag was 1. This means this NaN value should be considered as CVI on.
    #         cvi_mask[idx] = True
            
    # Print out CVI periods
    cvi_mask_np = cvi_mask.values
    in_cvi = False
    start_time = None
    
    if flag.isnull().any():
        print(f"Warning: {flag.isnull().sum().item()} NaN values found in 'InletFlag_LARGE' — ignored in classification.")

    for i, val in enumerate(cvi_mask_np):
        if val and not in_cvi:
            in_cvi = True
            start_time = time_vals[i]
        elif not val and in_cvi:
            in_cvi = False
            end_time = time_vals[i - 1]
            print(f"CVI period from {start_time} to {end_time}")
    
    # If CVI was still active at the end
    if in_cvi:
        print(f"CVI period from {start_time} to {time_vals[-1]}")

    # # All else (including NaNs not preceded by 1) = isokinetic
    # iso_mask = ~cvi_mask

    # Create datasets
    cvi_ds = xr.Dataset()
    iso_ds = xr.Dataset()

    # Now, add non-time-dependent variables to both datasets
    for var in ds.data_vars:
        dims = ds[var].dims
        if var in preserved_vars:
            cvi_ds[var] = ds[var]
            iso_ds[var] = ds[var]
        elif 'time' not in dims:
            cvi_ds[var] = ds[var]
            iso_ds[var] = ds[var]
        else:
            cvi_ds[var] = ds[var].where(cvi_mask)
            iso_ds[var] = ds[var].where(iso_mask)

    assert iso_ds.dims['time'] == ds.dims['time']
    assert cvi_ds.dims['time'] == ds.dims['time']

    return iso_ds, cvi_ds

def check_consecutive_nans(flag_array):
    is_nan = flag_array.isnull()
    # Find where two consecutive values are NaN
    consecutive_nans = is_nan[:-1] & is_nan[1:]
    nan_indices = np.where(consecutive_nans)[0]
    
    if nan_indices.size > 0:
        print("Found consecutive NaNs at these indices:")
        for idx in nan_indices:
            context = flag_array[max(0, idx-2):idx+3]
            print(f"\nIndex {idx}-{idx+1}:")
            print(context)
    else:
        print("No consecutive NaNs found.")
        
def filter_iso_ds_for_icing(merge_sp2_iso_ds, icing_excel_filepath, subfolder):
    df = pd.read_excel(icing_excel_filepath, sheet_name='Relevant to SP2')
    
    # Filter to rows that match the current flight (subfolder like '20240528')
    df_relevant = df[df['Flight Date'].astype(str) == str(subfolder)]
    # Create a new flag array initialized to 0
    icing_flag = xr.zeros_like(merge_sp2_iso_ds['time'], dtype=int)
    total_flagged_rows = 0 # Counter for reporting
    # Loop over relevant rows and mask data
    for _, row in df_relevant.iterrows():
        start_time = row['Start Time']
        stop_time = row['Stop Time']
        # Find the mask for the time range
        time_mask = (merge_sp2_iso_ds['time'] >= start_time) & (merge_sp2_iso_ds['time'] <= stop_time)
        # Count how many time points are affected
        count = time_mask.sum().item()
        total_flagged_rows += count
        icing_flag = icing_flag + time_mask.astype(int)  # Set to 1 where time_mask is True

        print(f"Flagged {count} rows for icing from {start_time} to {stop_time}")
        
    # Add the new flag to the dataset
    merge_sp2_iso_ds['icing_flag'] = icing_flag
    print(f"Total rows flagged due to icing: {total_flagged_rows}")
    return merge_sp2_iso_ds
    
def filter_iso_for_lwc(merge_sp2_iso_ds):
    try:
        # Resolve variable names
        lwc_var = resolve_var(merge_sp2_iso_ds, 'lwc')
        iwc_var = resolve_var(merge_sp2_iso_ds, 'iwc')
        twc_var = resolve_var(merge_sp2_iso_ds, 'TWC_wcm42')
        
        # Logical mask: any LWC/IWC/TWC > 0.02 g/m³
        lwc_mask = (
            (merge_sp2_iso_ds[lwc_var] > 0.02) |   # This is for the FCDP
            (merge_sp2_iso_ds[iwc_var] > 0.02) |          # This is for the 2DS
            (merge_sp2_iso_ds[twc_var] > 0.02)      # This is for the Nevzeroz probe
        )
        # Create the flag array (1 where mask is True, 0 otherwise)
        merge_sp2_iso_ds['lwc_flag'] = xr.where(lwc_mask, 1, 0)
        
        # Print how many rows are flagged
        flagged_count = lwc_mask.sum().item()
        print(f"{flagged_count} rows flagged due to LWC/IWC/TWC > 0.02 g/m³")
        
        if flagged_count > 0:
            # Select the flagged rows
            flagged_rows = merge_sp2_iso_ds[['time', lwc_var, iwc_var, twc_var]].sel(time=lwc_mask)
    
            # Print the flagged rows
            print(flagged_rows.to_dataframe())  # or .print() if you prefer xarray output    
    except KeyError as e:
       print(f"Skipping LWC filtering: {e}") 
    
    return merge_sp2_iso_ds

def resolve_var(ds, base_name, possible_suffixes=["", "_LAWSON"]):
    """Return the first matching variable name found in the dataset."""
    for suffix in possible_suffixes:
        var_name = base_name + suffix
        if var_name in ds:
            return var_name
    raise KeyError(f"No variable found for base name '{base_name}' with suffixes {possible_suffixes}")


def add_new_inlet_flag_to_netcdf(merge_data_folder, inletflag_dict, rf_to_filename):
    for rf_key, content in inletflag_dict.items():
        df = content['data']
        nc_filename = rf_to_filename.get(rf_key)
        
        if not nc_filename:
            print(f"Skipping {rf_key}: No filename mapping found.")
            continue
        
        nc_filepath = os.path.join(merge_data_folder, nc_filename)
        temp_path = nc_filepath + ".temp"
    
        if not nc_filepath or not os.path.exists(nc_filepath):
            print(f"Skipping {rf_key}: NetCDF file not found at {nc_filepath}.")
            continue
        
        try:
            # Load NetCDF as xarray dataset
            ds_original = xr.open_dataset(nc_filepath)
            ds = ds_original.copy()
            
            # Extract time values (as integers/floats)
            netcdf_times = ds['Time_Start'].values  # 1D numpy array
            df_times = df['Time_Mid'].values        # 1D numpy array
            
            # Set df index to Time_Mid for alignment
            df = df.set_index('Time_Mid')   
            # Create DataFrame aligned to netcdf_times
            aligned_df = pd.DataFrame(index=netcdf_times)
            # Reindex and align: insert NaNs where no match
            aligned_df = aligned_df.join(df, how='left')
            
            # Check for success
            if not np.array_equal(aligned_df.index.values, netcdf_times):
                raise ValueError("Alignment failed — indexes still don’t match.")
            
            # Now aligned_df is ready to convert to xarray and insert back to ds
            # Convert to xarray Dataset (matching 'time' dimension of ds)
            aligned_xr = aligned_df.reset_index(drop=True).to_xarray()
    
            # Add each variable to ds
            for var in aligned_xr.data_vars:
                ds[var] = (('time',), aligned_xr[var].values)
            
            # Save with compression and netCDF4 format
            ds.to_netcdf(temp_path, format='NETCDF4', engine='netcdf4')
            print(f'Saved updated {temp_path} to {merge_data_folder}.')
            ds.close()
            ds_original.close()
            
            # Replace original file
            os.replace(temp_path, nc_filepath)    
            print(f"Updated file saved: {nc_filepath}")
            
        except Exception as e:
            print(f"Error processing {rf_key}: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
def print_negative_inlet_flags(nc_folder):
    for filename in sorted(os.listdir(nc_folder)):
        if filename.endswith('.nc'):
            filepath = os.path.join(nc_folder, filename)
            try:
                ds = xr.open_dataset(filepath)
                
                if 'InletFlag_LARGE' not in ds or 'Time_Start' not in ds:
                    print(f"Skipping {filename} — required variables not found.")
                    continue

                # Find where InletFlag_LARGE < 0
                bad_mask = ds['InletFlag_LARGE'] < 0
                if bad_mask.any():
                    print(f"\n{filename} — {bad_mask.sum().item()} rows with InletFlag_LARGE < 0:")
                    bad_times = ds['Time_Start'].where(bad_mask, drop=True)
                    print(bad_times.values)

                ds.close()

            except Exception as e:
                print(f"Error processing {filename}: {e}")