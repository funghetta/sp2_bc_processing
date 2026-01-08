# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 10:32:32 2025

@author: eedward5

Functions for processing the SP2 data from IGOR

I want to get the size distribution for each second.
I also want to get the size distributions for the scattering.
"""

# This first function will get the seconds assigned to each particle and 
# create a variable with the floor value of the seconds so that they can easily be grouped
# by time.
import os
import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, minimize
from scipy.stats import linregress
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import matplotlib.cm as cm
import mplcursors
from matplotlib.collections import LineCollection
import matplotlib.patches as mpatches  # Import Patch for custom legend
from my_logger import Logger

log_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU SP2 Processing\Console Log'

# %% Functions to write data to HDF5 file.
def write_hdf5_dataset(file_path, dataset_names, dataset_values, group_name=None):
    """Helper function to write datasets to an HDF5 file.
    
    If group_name is provided, datasets are stored in that group.
    Otherwise, datasets are stored at the root level of the file.
    """
    
    # Ensure inputs are lists to handle both single and multiple datasets
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
        dataset_values = [dataset_values]
        
    with h5py.File(file_path, 'a') as hdf:
        write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=group_name)
               
def write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=None):
    """Helper function to write datasets to an already open HDF5 file.
    
    If group_name is provided, datasets are stored in that group.
    Otherwise, datasets are stored at the root level of the file.
    
    Parameters:
        hdf (h5py.File): Open HDF5 file object.
        dataset_names (str or list of str): Name(s) of the datasets.
        dataset_values (array-like or list of array-like): Corresponding dataset values.
        group_name (str, optional): Group name where datasets will be stored. Defaults to root.
    """

    # Ensure inputs are lists to handle both single and multiple datasets
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
        dataset_values = [dataset_values]

    # Determine where to store the datasets (either a group or the root)
    group = hdf if group_name is None else hdf.require_group(group_name)

    for dataset_name, data in zip(dataset_names, dataset_values):
        try:
            if dataset_name in group and isinstance(group[dataset_name], h5py.Dataset):
                try:
                    del group[dataset_name]  # Delete existing dataset
                    print(f"Deleting {dataset_name} from {group} in {hdf.filename}.\n")
                except Exception as e:
                    print(f"Warning: Unable to delete {dataset_name} in {hdf.filename} due to {e}")
                    continue  # Skip this dataset and move to the next

            # Attempt to create the dataset
            group.create_dataset(dataset_name, data=data)
            print(f"Successfully written: {dataset_name} in {hdf.filename} (Group: {group_name if group_name else 'Root'})\n")

        except Exception as e:
            print(f"Error writing {dataset_name} in {hdf.filename}: {e}")
            continue  # Skip to the next dataset instead of failing completely
 
# %% Functions to calculate parameters and distributions                
def calculate_classification(hdf5_filepath, settings_dict):
    """
    Reads peak height datasets from an HDF5 file and generates 8-bit binary numbers using vectorized operations.

    Parameters:
    - hdf5_filepath (str): Path to the HDF5 file.
    - settings_dict (dict): Dictionary with min peak values for each channel.
    - cutstyle (str): 'mincut' or 'detectcut' to determine which threshold to use.

    Returns:
    - binary_flags (numpy array): Array of 8-bit binary numbers representing the flag for each entry.
    """
    # Define bit positions
    bit_positions = np.array([1, 2, 4, 8, 16, 32, 64, 128])

    # Dataset names corresponding to each channel
    pkht_names = ["SCHG_FitPeakHt", "BBHG_FitPeakHt", "NBHG_FitPeakHt", "SPHG_NegPeakHt",
                     "SCLG_FitPeakHt", "BBLG_FitPeakHt", "NBLG_FitPeakHt", "SPLG_NegPeakHt"]
    

    threshold_keys_mincut = ["MinCutSCHG", "MinCutBBHG", "MinCutNBHG", "MinCutSPHG",
                          "MinCutSCLG", "MinCutBBLG", "MinCutNBLG", "MinCutSPLG"]
    threshold_keys_detectcut = ["DetectCutSCHG", "DetectCutBBHG", "DetectCutNBHG", "DetectCutSPHG",
                      "DetectCutSCLG", "DetectCutBBLG", "DetectCutNBLG", "DetectCutSPLG"]

    # Read data from HDF5 file
    with h5py.File(hdf5_filepath, 'r') as hdf:
        # Ensure all datasets exist before proceeding
        missing_datasets = [name for name in pkht_names if name not in hdf]
        if missing_datasets:
            raise KeyError(f"Missing datasets in {hdf5_filepath}: {missing_datasets}")
        # Load datasets into a 2D NumPy array (shape: [num_entries, 8])
        peak_data = np.column_stack([np.array(hdf[name]) for name in pkht_names])

    # Convert SPHG & SPLG to positive (negate their peak values)
    peak_data[:, 3] *= -1  # SPHG_NegPeakHt
    peak_data[:, 7] *= -1  # SPLG_NegPeakHt

    # Convert settings_dict thresholds into a NumPy array for broadcasting
    thresholds_mincut = np.array([settings_dict[key] for key in threshold_keys_mincut])
    thresholds_detectcut = np.array([settings_dict[key] for key in threshold_keys_detectcut])

    # Compare peak heights with thresholds (produces a boolean matrix)
    comparison_result_mincut = peak_data >= thresholds_mincut  # Shape: (num_entries, 8), dtype: bool
    comparison_result_detectcut = peak_data >= thresholds_detectcut  # Shape: (num_entries, 8), dtype: bool

    # Convert boolean matrix to integer and multiply by bit positions
    binary_flags_mincut = np.dot(comparison_result_mincut.astype(int), bit_positions)
    binary_flags_detectcut = np.dot(comparison_result_detectcut.astype(int), bit_positions)
    
    dataset_names = ['ClassificationMinCut_Spyd', 'ClassificationDetectCut_Spyd']
    dataset_values = [binary_flags_mincut, binary_flags_detectcut]
    
    write_hdf5_dataset(hdf5_filepath, dataset_names, dataset_values)

def get_sample_vol_ea_second_STP(hdf5_folder, std_p_mbar, std_temp_K):    
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_SP2 = f"{subfolder}x001_SP2.h5"
            hdf5_filepath_SP2 = os.path.join(subfolder_path, hdf5_filename_SP2)
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            # Find the file that ends with "_HK.h5"
            hdf5_filename_HK = None
            for file in os.listdir(subfolder_path):
                if file.endswith("_HK.h5"):
                    hdf5_filename_HK = file
                    break  # Stop once we find the first match
            
            if hdf5_filename_HK:
                hdf5_filepath_HK = os.path.join(subfolder_path, hdf5_filename_HK)
            else:
                hdf5_filepath_HK = None  # Handle cases where no matching file is found
                
            if os.path.exists(hdf5_filepath_HK):    
                print(f"Processing HDF5 files: {hdf5_filepath_HK}")
                with h5py.File(hdf5_filepath_HK, 'r') as hdf:
                    chamb_temp_c = hdf['ChamberTemp_C'][:]
                    chamb_p_mbar = hdf['ChamberPressure_mBar'][:]
                    duty_cycle_perc = hdf['DutyCycle_perc'][:]
                    sample_flow_lfe_ccm_amb = hdf['SampleFlowLFE_vccm'][:]
                    time_spm = hdf['TimeStamp_SPM'][:]
                    
                # Make a function here to produce a histogram of duty cycle
                # Calculate sample flow rate at standard temperature and pressure
                chamb_temp_K = chamb_temp_c + 273.15 # Convert from C to 
                c_v_amb_to_v_std = (std_temp_K*chamb_p_mbar)/(std_p_mbar * chamb_temp_K)
                sample_flow_lfe_ccm_std = sample_flow_lfe_ccm_amb * c_v_amb_to_v_std
                sample_flow_lfe_ccs_std = sample_flow_lfe_ccm_std/60
                
                # Take sample_flow_lfe_ccs and time_spm and interpolate sample_flow_lfe_ccs to every half second.
                # Define the new time grid at (0.5, 1.5, 2.5, ...) seconds
                time_half_sec = np.arange(np.floor(time_spm[0]) + 0.5, np.floor(time_spm[-1]) + 0.5, 1)
                # Create interpolation function
                interp_func = interp1d(time_spm, sample_flow_lfe_ccs_std, kind='linear', bounds_error=False, fill_value="extrapolate")
                # Interpolate sample flow to half-second intervals
                sample_flow_interp_ccs_std = interp_func(time_half_sec)
                sample_vol_cc_std = sample_flow_interp_ccs_std*1 # Volume = Flow Rate × Time Interval (1 sec)
                
                dataset_names = ['TimeStamp_HK', 'TimeStamp_Flow05sec','CorrVambVstd',
                                 'Sample_FlowLFE_Amb_ccs', 'Sample_FlowLFE_STD_ccs',
                                 'Sample_Vol_STD_interp_cm3']
                dataset_values = [time_spm, time_half_sec, c_v_amb_to_v_std, 
                                  sample_flow_lfe_ccm_amb/60, sample_flow_lfe_ccs_std, 
                                  sample_vol_cc_std]
                
                write_hdf5_dataset(hdf5_filepath_HK,dataset_names,dataset_values)
                write_hdf5_dataset(hdf5_filepath_PBP,dataset_names,dataset_values)
                
                print(f"First few rows of {hdf5_filename_HK} sample vol std cm3")
                print(sample_vol_cc_std[:5]) # Display the first 5 elements
        
def floor_time_assoc_ea_particle(hdf5_folder):    
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():

            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if os.path.exists(hdf5_filepath_PBP):
                print(f"Processing HDF5 files: {hdf5_filepath_PBP}")
                
                # Open the HDF5 file and extract required variables
                # Get DateVar first
                with h5py.File(hdf5_filepath_PBP, 'r') as hdf:                        
                        timestamp_ea_particle = hdf['TimeStamp_EachParticle'][:]                        
                
                timestamp_floor = np.floor(timestamp_ea_particle)
       
                # Write the calculated datasets back to their respective files
                write_hdf5_dataset(hdf5_filepath_PBP, 'TimeStamp_EaPart_Floor', timestamp_floor) 

                
                print(f"First few rows of {hdf5_filename_PBP}")
                print(timestamp_floor[:5]) # Display the first 5 elements                                                                      
    return

def calculate_mass_diam_from_peak_height(hdf5_folder, excel_filepath, sheet_name_for_table, channel_info):
    """
    Found out there was in issue with Igor calculating the masses and diameters of particles for all channels in RF08 on 20240610.
    I will write a function to manually calculate these diameters and then make a plot to compare them for each channel.

    Parameters
    ----------
    hdf5_folder : Folder containing subfolders withe the PBP HDF5 files that contain the peak heights for each channel.
    excel_filepath: Path to excel file with the look up tabel for scattering optical diameters
    sheet_name_for_table: Sheet name where the table can be found in the excel file
    channel_info: Helps code know which channels are incandescing and which are scattering as well as the calibration coefficients and bit values for that channel

    Returns: Nothing, but does save calculated diameters and masses in a new group in the HDF5 file.
    -------
    """
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    BC_density = 1.8e-6 # fg/nm3
    parent_group_str = 'Python_Calculated_Mass_Diams'
    
    scat_df = pd.read_excel(excel_filepath, sheet_name=sheet_name_for_table)
    log_table = scat_df['Log_PkHt_div_CalCoef'].values
    diam_table = scat_df['Diameter_nm'].values
    
    sort_idx = np.argsort(log_table)
    log_table = log_table[sort_idx]
    diam_table = diam_table[sort_idx]
    
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 files.")
            continue
        
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
            # Extract required datasets
            classification_min_cut = hdf['ClassificationMinCut_Spyd'][:]
            classification_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
            
            for channel, info in channel_info.items():
                bit_val = info['bit']
                cal_coef = info['cal_coef']
                
                if f"{channel}_FitPeakHt" not in hdf:
                    print(f"Channel {channel} missing in {subfolder}, skipping.")
                    continue
                
                peak_hts = hdf[f"{channel}_FitPeakHt"][:]
                
                if info['type'] == 'Incand':
                    mask = (classification_min_cut & bit_val) > 0
                    mass = np.full_like(classification_min_cut, np.nan, dtype=np.float32)
                    diam = np.full_like(classification_min_cut, np.nan, dtype=np.float32)
                    mass[mask] = cal_coef[0] + cal_coef[1]*peak_hts[mask] + cal_coef[2]*peak_hts[mask]**2
                    diam[mask] = ((mass[mask]*6)/(np.pi*BC_density))**(1/3)
                    write_hdf5_dataset_send_hdf(hdf, [f'{channel}_BCmass', f'{channel}_BCdiam'], [mass, diam], group_name=parent_group_str)
                
                elif info['type'] == 'Scatt':
                    mask = ((classification_min_cut & bit_val) > 0) & ((classification_detect_cut & incand_sum) == 0)
                    diam_interp_vals = np.full_like(classification_min_cut, np.nan, dtype=np.float32)
                    log_pkht = np.log10(peak_hts[mask] / cal_coef)
                    
                    for i, log_val in zip(np.where(mask)[0], log_pkht):
                        diam_interp_vals[i] = local_interp(log_val, log_table, diam_table)
                    
                    diam = diam_interp_vals
                    write_hdf5_dataset_send_hdf(hdf, f'{channel}_OptDiam', diam, group_name=parent_group_str)                    
            
            # Want to combine SCHG and SCLG to make SHSL, as well as BBHG and BBLG to make BHBL
            combine_channels(
                hdf, output_name='BHBL', ch1='BBHG', ch2='BBLG', 
                sat_suffix='saturated', group_name=parent_group_str,
                diam_suffix='BCdiam', mass_suffix='BCmass'
            )
            
            combine_channels(
                hdf, output_name='SHSL', ch1='SCHG', ch2='SCLG', 
                sat_suffix='saturated', group_name=parent_group_str,
                diam_suffix='OptDiam', diam_output_name='SHSL_OptDiam'
            )

def local_interp(x_val, x_table, y_table):
    # Find indices surrounding x_val
    idx = np.searchsorted(x_table, x_val)
    if idx == 0 or idx == len(x_table):
        return np.nan  # Outside interpolation range
    x0, x1 = x_table[idx - 1], x_table[idx]
    y0, y1 = y_table[idx - 1], y_table[idx]
    # Linear interpolation
    return y0 + (y1 - y0) * (x_val - x0) / (x1 - x0)
            
def combine_channels(hdf, output_name, ch1, ch2, sat_suffix, group_name,
                     diam_suffix=None, mass_suffix=None, diam_output_name=None, mass_output_name=None):
    """
    Combines two channels into one based on saturation status and writes to HDF5.
    Supports cases where only diameter or both diameter and mass are needed.

    Parameters:
    - hdf: Open HDF5 file handle
    - output_name: Base name for output (e.g., 'BHBL' or 'SHSL')
    - ch1, ch2: Names of the two channels to combine
    - sat_suffix: Suffix for saturation dataset (e.g., 'saturated')
    - group_name: Name of the HDF5 group where the masses and diameters of BBHG and BBLG (or SCHG and SCLG) can be found. 
        This is also the group where BHBL and SHSL parameters will be written to.
    - diam_suffix: Suffix for diameter datasets (e.g., 'BCdiam', 'OptDiam')
    - mass_suffix: Suffix for mass datasets (e.g., 'BCmass')
    - diam_output_name: Custom output dataset name for diameter (overrides default)
    - mass_output_name: Custom output dataset name for mass (overrides default)
    """
    classification_min_cut = hdf['ClassificationMinCut_Spyd'][:]
    ch1_sat = hdf[f'{ch1}_{sat_suffix}'][:].astype(bool)

    if diam_suffix:
        ch1_diam = hdf[group_name][f'{ch1}_{diam_suffix}'][:]
        ch2_diam = hdf[group_name][f'{ch2}_{diam_suffix}'][:]
        diam = np.full_like(classification_min_cut, np.nan, dtype=np.float32)
        use_ch1 = ~ch1_sat & np.isfinite(ch1_diam)
        use_ch2 = ch1_sat & np.isfinite(ch2_diam)
        diam[use_ch1] = ch1_diam[use_ch1]
        diam[use_ch2] = ch2_diam[use_ch2]
        diam_name = diam_output_name or f'{output_name}_{diam_suffix}'

    if mass_suffix:
        ch1_mass = hdf[group_name][f'{ch1}_{mass_suffix}'][:]
        ch2_mass = hdf[group_name][f'{ch2}_{mass_suffix}'][:]
        mass = np.full_like(classification_min_cut, np.nan, dtype=np.float32)
        use_ch1 = ~ch1_sat & np.isfinite(ch1_mass)
        use_ch2 = ch1_sat & np.isfinite(ch2_mass)
        mass[use_ch1] = ch1_mass[use_ch1]
        mass[use_ch2] = ch2_mass[use_ch2]
        mass_name = mass_output_name or f'{output_name}_{mass_suffix}'

    # Write datasets
    datasets = []
    names = []
    if mass_suffix:
        datasets.append(mass)
        names.append(mass_name)
    if diam_suffix:
        datasets.append(diam)
        names.append(diam_name)

    write_hdf5_dataset_send_hdf(hdf, names, datasets, group_name=group_name)

def compute_and_store_dNdlogDp(hdf5_folder, bin_edges, dlogDp):
    """
    Compute dN/dlogDp for each second and each bin, and store the results in the HDF5 file.

    Parameters:
    - hdf5_folder (str): Path to the HDF5 folders adn then I will iterate through the folders to get to all the files.
    - bin_edges (array): Array of bin edges for binning particle diameters.
    - dlogDp (array): Log difference between adjacent bin edges.
    - num_seconds (int): Total number of seconds in the research flight - will have to manually get this for each RF.
    """
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():

            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if os.path.exists(hdf5_filepath_PBP):
                print(f"Processing HDF5 files: {hdf5_filepath_PBP}")
                
                # Now go into the PBP HDF5 file for this RF
                with h5py.File(hdf5_filepath_PBP, 'a') as hdf:  # Open file in append mode
                    
                    channels = ["BBHG_BCdiam", "BBLG_BCdiam", "NBHG_BCdiam"]
                    dataset_names = ["BBHG_BCdNdlogDp", "BBLG_BCdNdlogDp", "NBHG_BCdNdlogDp"]
            
                    for channel, dataset_name in zip(channels, dataset_names):
                        
                        timestamps = hdf['TimeStamp_EaPart_Floor'][:]  # Floored timestamps
                        diameters = hdf[channel][:]  # Get particle diameters                        
                        
                        seconds_this_RF = hdf['Time1Hz_SPM'][:] # Seconds past midnight from start of file to end
                        num_seconds = len(seconds_this_RF) # Dynamically determine number of seconds
                        
                        # Need to also get the sample volume at each second.
                        timestamp_sampvol = hdf['TimeStamp_Flow05sec'][:]
                        timestamp_sampvol_floor = np.floor(timestamp_sampvol)
                        samp_vol_std_cm3 = hdf['Sample_Vol_STD_interp_cm3'][:]
                        
                        # Get the timestamp and samp vol at the seconds for each RF
                        valid_timestamps_sampvol_mask = (timestamp_sampvol_floor >= seconds_this_RF[0]) & (timestamp_sampvol_floor <= seconds_this_RF[-1]) # seconds_this_RF[-1] returns last value
                        timestamp_sampvol = timestamp_sampvol[valid_timestamps_sampvol_mask]
                        samp_vol_std_cm3 = samp_vol_std_cm3[valid_timestamps_sampvol_mask]
                        
                        # Exclude timestamps and diameters before first valid second
                        valid_timestamps_mask = (timestamps >= seconds_this_RF[0]) & (timestamps <= seconds_this_RF[-1]) # seconds_this_RF[-1] returns last value in array.
                        timestamps = timestamps[valid_timestamps_mask]
                        diameters = diameters[valid_timestamps_mask]
                        # At this point timestamp_sampvol and timestamps (for each particle should be within the same range of seconds, although not necessarily the same size)
                        # timestamp_sampvol and samp_vol_std_cm3 and seconds_this_RF should be the same size at this point.
                        
                        # Exclude timestamps and diameters where diameters are NaN
                        nan_mask = ~np.isnan(diameters) # keep only valid (non-NaN) values
                        diameters = diameters[nan_mask]
                        timestamps = timestamps[nan_mask]

                        second_indices = np.searchsorted(seconds_this_RF, timestamps) # Map timestamps to indices in `seconds_this_RF`, size of second_indices is same as timestamps of each particle
                        
                        # Ensure valid mapping (ignore timestamps outside range)
                        # Size of valid_mask is same as timestamps for each particle
                        valid_mask = (second_indices >= 0) & (second_indices < num_seconds)
                        second_indices = second_indices[valid_mask]
                        diameters = diameters[valid_mask] # Apply valid mask, only keep the diameters that have a corresponding second value in the 1 Hz time values
                        
                        # Bin diameters into predefined size bins
                        # np.digitize() is a NumPy function that assigns values to bins based on predefined bin edges. It determines which bin each value belongs to.
                        # bin_indices has the same number of rows as the number of particles.
                        # Tells me which bin the particle belongs to based on its size.
                        bin_indices = np.digitize(diameters, bin_edges, right=False) - 1
                        
                        # Ensure valid bin assignments
                        # valid bins is a true or false array that is the same number of rows as the total number of individual particles
                        valid_bins = (bin_indices >= 0) & (bin_indices < len(bin_edges) - 1)
                        # Only keep the rows that have a corresponding bin assignment
                        bin_indices = bin_indices[valid_bins]
                        # Additionally get rid of the time assignments for each row if that size of that particle does not correspond to any size bin.
                        second_indices = second_indices[valid_bins]
                        
                        # Initialize array for results
                        dNdlogDp_values = np.zeros((num_seconds, len(bin_edges) - 1))
            
                        # Use `np.add.at()` for efficient binning
                        np.add.at(dNdlogDp_values, (second_indices, bin_indices), 1)
                        
                        # divide all values for each bin by the sample volume at that second
                        # Units of distribution are now number of particles/cm3 sampled air at STP
                        dNdlogDp_values /= samp_vol_std_cm3[:, np.newaxis]
                            
                        # Normalize by dlogDp
                        dNdlogDp_values /= dlogDp
            
                        # Save results to this HDF5 file
                        if dataset_name in hdf:
                            del hdf[dataset_name]  # Remove existing dataset
                        hdf.create_dataset(dataset_name, data=dNdlogDp_values)
            
                print(f"Added dN/dlogDp datasets to {hdf5_filepath_PBP}")
                              
def meas_size_mass_distributions(hdf5_folder, settings_dict, match_igor = 'Off', type_distr = 'Incand'):  
    """
    There was an error in Igor when calculating particle diameters and masses for RF08.
    Changing the code to use the masses and diameters I calculated in Python using
    'calculate_mass_diam_from_peak_height' above.

    Parameters
    ----------
    hdf5_folder : TYPE
        DESCRIPTION.
    settings_dict : TYPE
        DESCRIPTION.
    match_igor : TYPE, optional
        DESCRIPTION. The default is 'Off'.
    type_distr : TYPE, optional
        DESCRIPTION. The default is 'Incand'.

    Returns
    -------
    None.

    """
    channels = settings_dict['channels']
    channel_bit_vals = settings_dict['channel_bit_vals']
    channel_diam_ranges = settings_dict['channel_diam_ranges'] if match_igor == 'Off' else None
    BC_density = settings_dict['BC_density']
    SDinterval = settings_dict['SDinterval'] # units are in s
    min_coverage_sd = settings_dict['MinCoverageSD']
    fractsaveloadfact = settings_dict['fractsaveloadfact']
    num_bins_sz = settings_dict['n_size_bins']
    size_bin_edge_adjust = settings_dict['adjust_end_bins']
    log_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU SP2 Processing\Console Log'
    log_filename = 'Meas_size_mass_distributions_console_output.txt'
    log_filepath = os.path.join(log_folder, log_filename)
    logger = Logger(log_filepath)
    
    incand_str = 'Incand'
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    diam_mass_group_str = 'Python_Calculated_Mass_Diams'
    
    # Loop through all subfolders in root_folder
    # subfolders = sorted(os.listdir(hdf5_folder))  # list all subfolders, sorted by name
    # start_index = subfolders.index('20240531')     # find the index where you want to start
    # for j, subfolder in enumerate(subfolders[start_index:], start=start_index+1):
    # for j, subfolder in enumerate(['20240610'], start=1):#os.listdir(hdf5_folder), start=1):
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_SP2 = f"{subfolder}x001_SP2.h5"
            hdf5_filepath_SP2 = os.path.join(subfolder_path, hdf5_filename_SP2)
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_SP2) or not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            with h5py.File(hdf5_filepath_SP2, 'r') as hdf:                
                sample_interval = hdf['SampleInterval'][:]
                sample_volume = hdf['SampleVolume'][:]
                time_elapsed_eff = hdf['TimeElapsedEff'][:]
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                diam_mass_grp = hdf[diam_mass_group_str] # Added this since I am not hand-calculating all masses and diameters.
                # Extract required datasets
                time_stamps = hdf['TimeStamp_EachParticle'][:]
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                classifications_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
                
                # Define time bins
                time_start = time_stamps[0]
                time_end = time_stamps[-1]
                time_bin_edges = np.arange(time_start, time_end + SDinterval, SDinterval)
                time_bin_centers = (time_bin_edges[:-1] + time_bin_edges[1:]) / 2
                # num_bins_sz = len(midpoint_diam)
                num_bins_time = len(time_bin_centers) 
                
                parent_group_str = f'SizeMassDist_{SDinterval}s_Resolution'
                out_group_str = 'SizeDistrPython_MatchIgor' if match_igor == 'On' else 'SizeDistrPython_DontMatchIgor'
                
                # Ensure the parent group exists, create if necessary
                parent_group = hdf.require_group(parent_group_str)                                
                # Ensure the output group exists within the parent group, create if necessary
                out_group = parent_group.require_group(out_group_str)  # This ensures existence or creates if missing       
                    
                # Initialize arrays to zero instead of NaN
                tot_trig_particles = np.zeros(num_bins_time) 
                tot_trig_particles_conc = np.zeros((num_bins_time,1)) # initialize differently because I will not be using bincount.
                
                # Binning particles by timestamp
                time_bin_indices = np.digitize(time_stamps, time_bin_edges) - 1  
                
                # Sum SampleVolume and SampleInterval for each time bin
                sample_volume_sum = np.bincount(time_bin_indices, weights=sample_volume, minlength=num_bins_time) # Units are m3
                safe_sample_volume_sum = np.where(sample_volume_sum > 0, sample_volume_sum, np.nan)  # Avoid division by zero
                safe_sample_volume_sum = safe_sample_volume_sum[:, np.newaxis]  # Convert from (num_bins_time),) → (num_bins_time, 1) # Units are m3

                sample_interval_sum = np.bincount(time_bin_indices, weights=sample_interval, minlength=num_bins_time)
                coverage = sample_interval_sum / (fractsaveloadfact * SDinterval)
                coverage_mask = coverage >= min_coverage_sd  # True where coverage is sufficient
                
                # Compute total triggered particles and normalize
                tot_trig_particles[:] = np.bincount(time_bin_indices, minlength=num_bins_time)
                tot_trig_particles = tot_trig_particles[:, np.newaxis] # making tot_trig_particles have dimensions (n_time_bins, 1)
                tot_trig_particles_conc[:] = tot_trig_particles / (safe_sample_volume_sum * 1e6)  # Unit: #/cm3
                
                # Apply mask: Set low-coverage bins to NaN
                tot_trig_particles[~coverage_mask] = np.nan
                tot_trig_particles_conc[~coverage_mask] = np.nan
                
                # Use this when having different bin edges for different channels and flights.
                dataset_names = ['Coverage','TotTrig','numbConcTotTrig']
                dataset_values = [coverage, tot_trig_particles, tot_trig_particles_conc]
                write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=parent_group_str)
                
                # Write time information to SizeDistrPython
                dataset_names = ['Time_bin_boundaries','Time_bin_centers','N_bins_time']
                dataset_values = [time_bin_edges, time_bin_centers, num_bins_time]
                write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=parent_group_str)                  
                
                # Process particles
                for channel in channels:
                    bit_value_this_channel = channel_bit_vals[channel]
                    results = {}
                    if type_distr == incand_str:
                        results = {
                                f'{channel}_BCNumb': np.full(num_bins_time, np.nan),
                                f'{channel}_BCNumbConc': np.full(num_bins_time, np.nan),
                                f'{channel}_BCMassConc_calc': np.full(num_bins_time, np.nan),
                                f'{channel}_BCNumbDistr_no_dlogDp': np.full((num_bins_time, num_bins_sz), np.nan),
                                f'{channel}_BCNumbDistr': np.full((num_bins_time, num_bins_sz), np.nan),
                                f'{channel}_BCMassDistr_calcmass':np.full((num_bins_time, num_bins_sz), np.nan),
                                f'{channel}_BCMassDistr_realmass': np.full((num_bins_time, num_bins_sz), np.nan),
                            }
                            
                    else:
                        results[channel] = {
                                f'{channel}_ScatNumb': np.full(num_bins_time, np.nan),
                                f'{channel}_ScatNumbConc': np.full(num_bins_time, np.nan),
                                f'{channel}_ScatNumbDistr_no_dlogDp': np.full((num_bins_time, num_bins_sz), np.nan),
                                f'{channel}_ScatNumbDistr': np.full((num_bins_time, num_bins_sz), np.nan),
                            }
                    
                    if type_distr == incand_str:                    
                        diams = diam_mass_grp[f'{channel}_BCdiam'][:]
                        BCmass = diam_mass_grp[f'{channel}_BCmass'][:]
                    else:
                        diams = diam_mass_grp[f'{channel}_OptDiam'][:]
                    
                    if match_igor == 'On':
                        min_diam = np.nanmin(diams)
                        max_diam = np.nanmax(diams)
                    else: 
                        min_diam, max_diam = channel_diam_ranges.get(channel, (None, None))

                    r = (max_diam/min_diam)**(1/num_bins_sz)

                    # Compute bin edges
                    size_bin_edges = np.array([min_diam * r ** (i - 1) for i in range(1, num_bins_sz + 2)])
                    size_bin_edges[-1] = max_diam

                    size_bin_edges[0] -= size_bin_edge_adjust  
                    size_bin_edges[-1] += size_bin_edge_adjust
                    
                    midpoint_diam = (size_bin_edges[:-1] + size_bin_edges[1:]) / 2
                    mass_calc = (np.pi / 6) * (midpoint_diam ** 3) * BC_density * 1e-12 if type_distr == incand_str else None
                    
                    dlogDp = np.log10(size_bin_edges[1:] / size_bin_edges[:-1])  # Compute dlogDp
                    dlogDp = dlogDp[np.newaxis, :]  # Convert from (n_bins,) → (1, n_bins)
                        
                    dataset_names = [f'{channel}_BCMeasDiamBoundaries_nm', f'{channel}_BCMeasMidptDiam_nm', f'{channel}_BCdlogDp'] if type_distr == incand_str else [f'{channel}_ScatMeasDiamBoundaries_nm', f'{channel}_ScatMeasMidptDiam_nm', f'{channel}_ScatdlogDp'] 
                    dataset_values = [size_bin_edges, midpoint_diam, dlogDp]
                    
                    write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name=f"{parent_group_str}/{out_group_str}") 
                           
                    size_bin_indices = np.digitize(diams, size_bin_edges) - 1 # This gives the bin index for each particle based on its size
                    
                    # Ensure that bit_value_this_channel is greater than zero
                    if bit_value_this_channel > 0:
                        if type_distr == incand_str:
                            # Check if the classification contains the required bit
                            passed_mask = (classifications & bit_value_this_channel) > 0
                        else:
                            # Similar logic as before but ensures the additional constraint for incand_sum
                            passed_mask = ((classifications & bit_value_this_channel) > 0) & ~((classifications_detect_cut & incand_sum) > 0)
                    else:
                        passed_mask = np.zeros_like(classifications, dtype=bool)  # Ensure invalid bit values result in False

                    
                    # Mask for valid particles
                    valid_particles = passed_mask
                    valid_size_bin = size_bin_indices >= 0  # Only keep valid indices, mask to make sure all bin indices are 0 or greater. If they are -1, they will get placed in the last bin.
                    valid_diams = np.isnan(diams)
                                        
                    combined_mask = valid_particles & valid_size_bin & ~valid_diams
                    
                    print(f'{channel}')
                    if np.sum(combined_mask) == 0:
                        print(f"Warning: No valid particles found for {channel} in {subfolder}") # This is figuring out if there are *any* particles for the whole channel.
                        continue
                    if np.any(size_bin_indices[combined_mask] >= num_bins_sz):
                        print(f"Skipping {channel} in {subfolder} because of invalid size bin index >= {num_bins_sz}")
                        continue  # This will skip to the next iteration of your FOR loop
                    print(f'Total particles valid for {channel}: {np.sum(combined_mask)}')
                    # Count number of valid particles per time bin, this will put 0s where there is no data. Applying the coverage mask later should get rid of time bins that did not have any data.
                    Numb_per_time = np.bincount(
                        time_bin_indices[combined_mask],  # Time bin index for valid particles
                        minlength=num_bins_time
                    )
                    Numb_per_time = Numb_per_time[:, np.newaxis]  # Convert from (num_bins_time,) → (num_bins_time, 1)
                    NumbConc_per_time = Numb_per_time/(safe_sample_volume_sum * 1e6) # Units are #/cm3

                    # First, initialize empty arrays for the number and mass distributions
                    NumbDistr = np.zeros((num_bins_time, num_bins_sz), dtype=int)

                    # Use np.add.at to sum counts and masses for valid particles in their corresponding bins
                    np.add.at(NumbDistr, (time_bin_indices[combined_mask], size_bin_indices[combined_mask]), 1)  # Count of particles in each size bin for each time interval
                    NumbDistr_nodiv_dlogDp = NumbDistr/(safe_sample_volume_sum * 1e6)
                    NumbDistr_dlogDp = NumbDistr/(safe_sample_volume_sum * 1e6 * dlogDp) # units are #/cm3
                    
                    Numb_per_time = Numb_per_time.astype(float) # Have to convert to float so I can add nan values.
                    NumbConc_per_time = NumbConc_per_time.astype(float)
                    NumbDistr_nodiv_dlogDp = NumbDistr_nodiv_dlogDp.astype(float)
                    NumbDistr_dlogDp = NumbDistr_dlogDp.astype(float)
                    
                    Numb_per_time[~coverage_mask] = np.nan # Was not divided by volumne, just the total number of BC or scattering particles counted in each time interval
                    NumbConc_per_time[~coverage_mask] = np.nan   # 3/cm3, was divided by sample volume 
                    NumbDistr_nodiv_dlogDp[~coverage_mask] = np.nan # units are #/cm3 and we did not divide by dlogDp, but we did divide by the sample volume.
                    NumbDistr_dlogDp[~coverage_mask, :] = np.nan # units are #/cm3, was divided by sample_volume for that time interval and dlogDp
                    
                    if type_distr == incand_str:
                        # Compute total mass of valid particles per time bin
                        BCMass_per_time = np.bincount(      # Units are fg
                            time_bin_indices[combined_mask],  # Time bin index for valid particles
                            weights=BCmass[combined_mask],    # Sum valid particle masses in each bin
                            minlength=num_bins_time
                        )
                        BCMass_per_time = BCMass_per_time[:, np.newaxis]  # Convert from (num_bins_time,) → (num_bins_time, 1)
                        BCMassConc_per_time = BCMass_per_time * 1e-9/safe_sample_volume_sum # Units are ug/m3
                        
                        MassDistr_realmass = np.zeros_like(NumbDistr)
                        # Convert to float64
                        MassDistr_realmass = MassDistr_realmass.astype(np.float64)
                        
                        np.add.at(MassDistr_realmass, (time_bin_indices[combined_mask], size_bin_indices[combined_mask]), BCmass[combined_mask])  # Sum of masses in each size bin at each interval, units are fg
                        MassDistr_realmass = MassDistr_realmass * 1e-9/(safe_sample_volume_sum * dlogDp) # Units are ug/m3 and we divided by dlogDp
                        MassDistr_calcmass = NumbDistr_dlogDp * mass_calc # Units are ug/m3
                        
                        BCMassConc_per_time = BCMassConc_per_time.astype(float)
                        MassDistr_calcmass = MassDistr_calcmass.astype(float)
                        MassDistr_realmass = MassDistr_realmass.astype(float)                    
                
                        BCMassConc_per_time[~coverage_mask] = np.nan # Keep only time bins with sufficient coverage. # units are ug/m3
                        MassDistr_calcmass[~coverage_mask, :] = np.nan # multiplied NumbDistr by a factor to convert units to ug/m3 and using density of BC and assuming all particles in a bin have the midpoint diameter.
                        MassDistr_realmass[~coverage_mask, :] = np.nan # units of ug/m3, total mass in each time and size bin for valid particles divided by sample volume for that time interval and divdied by dlogDp

                    
                    if type_distr == incand_str:
                        results[f'{channel}_BCNumb'] = Numb_per_time
                        results[f'{channel}_BCNumbConc'] = NumbConc_per_time # Units are #/cm3, was divided by sample volume for each row and dlogDp
                        results[f'{channel}_BCMassConc'] = BCMassConc_per_time # units are ug/m3
                        results[f'{channel}_BCNumbDistr_no_dlogDp'] = NumbDistr_nodiv_dlogDp # units are #/cm3
                        results[f'{channel}_BCNumbDistr'] = NumbDistr_dlogDp
                        results[f'{channel}_BCMassDistr_calcmass'] = MassDistr_calcmass
                        results[f'{channel}_BCMassDistr_realmass'] = MassDistr_realmass
                    else:
                        results[f'{channel}_ScatNumb'] = Numb_per_time
                        results[f'{channel}_ScatNumbConc'] = NumbConc_per_time # Units are #/cm3, was divided by sample volume for each row and dlogDp
                        results[f'{channel}_ScatNumbDistr_no_dlogDp'] = NumbDistr_nodiv_dlogDp # units are #/cm3
                        results[f'{channel}_ScatNumbDistr'] = NumbDistr_dlogDp
                        
                    for dataset_name, data in results.items():
                        write_hdf5_dataset_send_hdf(hdf, dataset_name, data, group_name=f"{parent_group_str}/{out_group_str}")            
        
                print(f"Processing complete for {hdf5_filename_PBP}. Data saved in {parent_group_str}/{out_group_str}.")

def lognormal_size_mass_distributions(hdf5_folder, lognormal_settings_dict, optimize='No', restrict_diameters='No', match_igor = 'Off', type_distr = 'Incand'):        
    channels = lognormal_settings_dict['channels'] 
    channel_diam_ranges = lognormal_settings_dict['channel_diam_ranges']
    SDinterval = lognormal_settings_dict['SDinterval']
    lognorm_n_size_bins = lognormal_settings_dict['lognorm_n_size_bins']   
    lognorm_sz_bin_edges = lognormal_settings_dict['lognorm_sz_bin_edges']
    lognorm_dlogDp = lognormal_settings_dict['lognorm_dlogDp']
    lognorm_midpt_diam_nm = lognormal_settings_dict['lognorm_midpt_diam_nm']
    incand_str = 'Incand'
    
    log_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU SP2 Processing\Console Log'
    log_filename = 'Lognorm_size_mass_distributions_console_output.txt'
    log_filepath = os.path.join(log_folder, log_filename)
    logger = Logger(log_filepath)
    
    def calc_Dg_sigmag_lognormdistr(lognorm_stats, D_i, lognorm_midpt_diam_nm, optimize='No'):
        # Geometric mean diameter (D_g) - vectorized
        log_D_i = np.log(D_i)  # Precompute log(D_i) (Shape: (50,)) # Calculate the natural log of each diameter
        
        def chi_squared(lognorm_params, val_i, log_D_i):
            D_g, sigma_g, tot_amnt = np.exp(lognorm_params)
            # Print debugging info
            print(f"Trying D_g={D_g:.2f}, sigma_g={sigma_g:.4f}, tot_amnt={tot_amnt:.6f}")
            lognorm_distr_over_D_i = (
                tot_amnt / (np.sqrt(2 * np.pi) * np.log10(sigma_g)) *
                np.exp(-(np.log10(D_i) - np.log10(D_g))**2 / (2 * np.log10(sigma_g)**2))
            )
            chi_sq_value = np.nansum((val_i - lognorm_distr_over_D_i)**2 / (lognorm_distr_over_D_i + 1e-10))  # Avoid division by zero
            print(f"Chi squared value is {chi_sq_value}.")
            return chi_sq_value
        
        def optimize_single(i, D_g, sigma_g, val_i, log_D_i, tot_amnt, bounds):
            if np.isnan(D_g[i]) or np.isnan(sigma_g[i]) or tot_amnt[i] == 0 or sigma_g[i] <= 1:
                return D_g[i], sigma_g[i], tot_amnt[i]  # Skip invalid points

            # Ensure x0 is a 1D array
            x0 = np.array([D_g[i], sigma_g[i], tot_amnt[i]], dtype=float).flatten()
            res = minimize(chi_squared, np.log(x0), args=(val_i[i, :], log_D_i), method='L-BFGS-B', bounds=bounds)
            return np.exp(res.x)  # Convert back from log-space

        def optimize_lognorm(D_g, sigma_g, val_i, log_D_i, tot_amnt, n_jobs=-1):
            # optimized_results = Parallel(n_jobs=n_jobs)(
            #     delayed(optimize_single)(i, D_g, sigma_g, val_i, log_D_i, tot_amnt)
            #     for i in range(len(D_g))
            # )
            # For debugging:
            # optimized_results = Parallel(n_jobs=n_jobs)(
            #     delayed(optimize_single)(i, D_g, sigma_g, val_i, log_D_i, tot_amnt)
            #     for i in range(len(D_g))
            #     )
            for i in range(0,11):
                bounds = [(np.log(D_i[0]), np.log(D_i[-1])), (np.log(1 + 1e-16), np.log(2.0)), (np.log(0.2), np.log(6000))]
                debug_result = optimize_single(i, D_g, sigma_g, val_i, log_D_i, tot_amnt, bounds)
            return debug_result # np.array(optimized_results).T # Transpose to separate D_g, sigma_g, tot_amnt
                
        for key in lognorm_stats.keys():
            tot_amnt = lognorm_stats[key]['total_amount']
            val_i = lognorm_stats[key]['val_i']
            
            valid_indices = (tot_amnt > 0).reshape(-1)  # Ensure it's a 1D boolean array
            tot_amnt[~valid_indices] = np.nan # Assign NaN where N_total is zero
            
            D_g = np.full_like(tot_amnt, np.nan)  # Initialize with NaN
            sigma_g = np.full_like(tot_amnt, np.nan)  # Initialize with NaN            
            D_g[valid_indices] = np.exp(np.sum(val_i[valid_indices, :] * log_D_i[None, :], axis=1) / tot_amnt[valid_indices].flatten())  # Shape: (n_time_bins,) 
                   
            # Geometric standard deviation (σ_g) - vectorized (computed only for valid indices)
            sigma_g[valid_indices] = np.exp(
                np.sqrt(np.nansum(val_i[valid_indices,:] * (log_D_i[None, :] - np.log(D_g[valid_indices, None]))**2, axis=1) / tot_amnt[valid_indices])).flatten() # .flatten()))[:, None]
           
            valid_sigma_g = (sigma_g > 1) & np.isfinite(sigma_g)  # Ensure σ_g is valid and 
            # Ensure that valid_indices and valid_sigma_g have the correct shape for broadcasting
            valid_mask = valid_indices & valid_sigma_g.ravel()  # Shape: (n_time_bins,), ravel converts (22087,1) -> (22087,)
            sigma_g[~valid_mask] = np.nan
            
            lognorm_stats[key]['geomean_diam_original'] = D_g.copy()
            lognorm_stats[key]['geom_stdv_original'] = sigma_g.copy()
            
            if optimize == 'Yes':
                D_g = D_g.ravel()
                sigma_g = sigma_g.ravel()
                tot_amnt = tot_amnt.ravel()
                D_g, sigma_g, tot_amnt = optimize_lognorm(D_g, sigma_g, val_i, log_D_i, tot_amnt, n_jobs=-1) # n_jobs=-1 → Uses all available CPU cores
                valid_sigma_g = (sigma_g > 1) & np.isfinite(sigma_g)
                # Ensure that valid_indices and valid_sigma_g have the correct shape for broadcasting
                valid_mask = valid_indices & valid_sigma_g.ravel()  # Shape: (n_time_bins,), ravel converts (22087,1) -> (22087,)
                sigma_g[~valid_mask] = np.nan
            
            lognorm_distr = np.full((tot_amnt.shape[0], lognorm_midpt_diam_nm.shape[0]), np.nan)  # Initialize, # Shape: (n_time_bins, n_size_bins)
            lognorm_distr_div_tot = np.full((tot_amnt.shape[0], lognorm_midpt_diam_nm.shape[0]), np.nan)  # Initialize, # Shape: (n_time_bins, n_size_bins)
            # Apply the valid mask
            computed_shape = (
                tot_amnt[valid_mask, None] /  # Broadcasting the valid_mask over N_total (shape: (n_time_bins, 1))
                (np.sqrt(2 * np.pi) * np.log10(sigma_g[valid_mask, None])) *  # Broadcasting the valid_mask over sigma_g
                np.exp(-(np.log10(lognorm_midpt_diam_nm) - np.log10(D_g[valid_mask, None]))**2 /  # Broadcasting the valid_mask over D_g
                       (2 * np.log10(sigma_g[valid_mask, None])**2))
            )
            lognorm_distr[valid_mask, :] = computed_shape.squeeze()
           
            lognorm_distr_div_tot[valid_mask, :] = lognorm_distr[valid_mask, :]/tot_amnt[valid_mask][:, None]
            
            lognorm_stats[key]['geomean_diam'] = D_g
            lognorm_stats[key]['geom_stdv'] = sigma_g
            lognorm_stats[key]['lognorm_distr'] = lognorm_distr
            lognorm_stats[key]['lognorm_distr_div_tot'] = lognorm_distr_div_tot
            
        return lognorm_stats
    
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            parent_group_str = f'SizeMassDist_{SDinterval}s_Resolution'
            size_distr_group_str = 'SizeDistrPython_MatchIgor' if match_igor == 'On' else 'SizeDistrPython_DontMatchIgor'
            lognorm_out_group_str = 'LognormDistrPython_MatchIgor' if match_igor == 'On' else 'LognormDistrPython_DontMatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf: 
                # Ensure the parent group exists, create if necessary
                parent_group = hdf.require_group(parent_group_str)
                
                if size_distr_group_str in parent_group:  # Check if group exists
                    hdf_size_group = parent_group[size_distr_group_str]  # Access 'SizeDistrPython' either matching or not matching Igor
                else:
                    print(f"Group '{size_distr_group_str}' not found in {hdf5_filepath_PBP}/{parent_group_str}")
                    continue
                num_bins_time = parent_group['N_bins_time'][()]
                
                # Potentially create output group
                if lognorm_out_group_str not in parent_group:
                    lognorm_out_group = parent_group.create_group(lognorm_out_group_str)
                else:
                    lognorm_out_group = parent_group[lognorm_out_group_str]
                    
                # Save parameters that apply to all channels - this also does not change for incandescence or scattering
                dataset_names = ['Lognorm_diam_bdr_nm','Lognorm_diam_midpts_nm']
                dataset_values = [lognorm_sz_bin_edges, lognorm_midpt_diam_nm]
                 
                write_hdf5_dataset_send_hdf(hdf, dataset_names, dataset_values, group_name = parent_group_str)
                        
                # Initialize output datasets
                results = {}
                for channel in channels:
                    # To store parameters necessary for lognormal size distribution calculations 
                    results = {}
                    if type_distr == incand_str:
                        results = {
                            f'{channel}_BCNumb_geomean_diam_original_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCNumb_geomean_diam_optimized_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCNumb_geomean_sigma_original': np.full(num_bins_time, np.nan),
                            f'{channel}_BCNumb_geomean_sigma_optimized': np.full(num_bins_time, np.nan),
                            f'{channel}_BCNumb_lognorm_distr_cm3':np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            f'{channel}_BCNumb_lognorm_distr_div_tot_cm3':np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            
                            f'{channel}_BCMass_calc_geomean_diam_original_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_calc_geomean_diam_optimized_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_calc_geomean_sigma_original': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_calc_geomean_sigma_optimized': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_calc_lognorm_distr_ugm3': np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            f'{channel}_BCMass_calc_lognorm_distr_div_tot_ugm3': np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            
                            f'{channel}_BCMass_real_geomean_diam_original_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_real_geomean_diam_optimized_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_real_geomean_sigma_original': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_real_geomean_sigma_optimized': np.full(num_bins_time, np.nan),
                            f'{channel}_BCMass_real_lognorm_distr_ugm3': np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            f'{channel}_BCMass_real_lognorm_distr_div_tot_ugm3': np.full((num_bins_time, lognorm_n_size_bins), np.nan),                        
                        }
                    else:
                        results = {
                            f'{channel}_ScatNumb_geomean_diam_original_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_ScatNumb_geomean_diam_optimized_nm': np.full(num_bins_time, np.nan),
                            f'{channel}_ScatNumb_geomean_sigma_original': np.full(num_bins_time, np.nan),
                            f'{channel}_ScatNumb_geomean_sigma_optimized': np.full(num_bins_time, np.nan),
                            f'{channel}_ScatNumb_lognorm_distr_cm3':np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            f'{channel}_ScatNumb_lognorm_distr_div_tot_cm3':np.full((num_bins_time, lognorm_n_size_bins), np.nan),
                            }
                    if type_distr == incand_str:
                        meas_diam_midpts = hdf_size_group[f'{channel}_BCMeasMidptDiam_nm'][:] # units are nm
                        dlogDp = hdf_size_group[f'{channel}_BCdlogDp'][:]
                        meas_numb_conc = hdf_size_group[f'{channel}_BCNumbConc'][:] # Units are #/cm3 at each second, this is the total number concentration for that second.
                        meas_mass_conc_real = hdf_size_group[f'{channel}_BCMassConc'][:] # Units are ug/m3 at each second, this is the total mass concentration for that second. This only applies to real mass distribution calculations.
                        meas_numb_distr_dlogDp = hdf_size_group[f'{channel}_BCNumbDistr'][:]
                        meas_numb_distr_no_dlogDp = hdf_size_group[f'{channel}_BCNumbDistr_no_dlogDp'][:]
                        meas_mass_distr_calc = hdf_size_group[f'{channel}_BCMassDistr_calcmass'][:]
                        meas_mass_distr_real = hdf_size_group[f'{channel}_BCMassDistr_realmass'][:]
                    else:
                        meas_diam_midpts = hdf_size_group[f'{channel}_ScatMeasMidptDiam_nm'][:] # units are nm
                        dlogDp = hdf_size_group[f'{channel}_ScatdlogDp'][:]
                        meas_numb_conc = hdf_size_group[f'{channel}_ScatNumbConc'][:] # Units are #/cm3 at each second, this is the total number concentration for that second.
                        meas_numb_distr_dlogDp = hdf_size_group[f'{channel}_ScatNumbDistr'][:]
                        meas_numb_distr_no_dlogDp = hdf_size_group[f'{channel}_ScatNumbDistr_no_dlogDp'][:]                      
                    
                    if restrict_diameters == 'No':
                        # Convert to NumPy arrays
                        D_i = np.array(meas_diam_midpts)  # Shape: (n_size_bins,)
                        N_i = np.array(meas_numb_distr_no_dlogDp)    # Shape: (n_time_bins, n_size_bins)
                        M_i_calc = np.array(meas_mass_distr_calc * dlogDp) if type_distr == incand_str else None      # Shape: (n_time_bins, n_size_bins)
                        M_i_real = np.array(meas_mass_distr_real * dlogDp) if type_distr == incand_str else None      # Shape: (n_time_bins, n_size_bins)
                    
                        # Total number and mass concentrations (sum over bins)
                        N_total = np.nansum(N_i, axis=1) # np.array(meas_numb_conc)  # Shape: (n_time_bins,) # Units #/cm3
                        M_total_real = np.nansum(M_i_real, axis=1) if type_distr == incand_str else None # np.array(meas_mass_conc_real)  # Shape: (n_time_bins,) # Units ug/m3
                        M_total_calc = np.nansum(M_i_calc, axis=1) if type_distr == incand_str else None # np.sum(meas_mass_distr_calc * dlogDp, axis=1)
                        # Add line below back if I get rid of the np.sum technique
                        # M_total_calc = M_total_calc[:, np.newaxis]  # Adds an extra dimension
                    elif restrict_diameters == 'Yes':
                        meas_lower_size_DL, meas_upper_size_DL = channel_diam_ranges.get(channel, (None, None))
                        # Create index for diameters in range of SP2
                        diam_mask = (meas_diam_midpts >= meas_lower_size_DL) & (meas_diam_midpts <= meas_upper_size_DL)
                        
                        # Convert to NumPy arrays
                        D_i = np.array(meas_diam_midpts[diam_mask])  # Shape: (n_size_bins,)
                        N_i = np.array(meas_numb_distr_no_dlogDp[:, diam_mask])    # Shape: (n_time_bins, n_size_bins)
                        M_i_calc = np.array(meas_mass_distr_calc[:, diam_mask] * dlogDp[:, diam_mask]) if type_distr == incand_str else None # Shape: (n_time_bins, n_size_bins)
                        M_i_real = np.array(meas_mass_distr_real[:, diam_mask] * dlogDp[:, diam_mask]) if type_distr == incand_str else None # Shape: (n_time_bins, n_size_bins)
                    
                        # Total number and mass concentrations (sum over bins)
                        N_total = np.nansum(N_i, axis=1)  # Shape: (n_time_bins,) # Units #/cm3
                        M_total_real = np.nansum(M_i_real, axis=1) if type_distr == incand_str else None  # Shape: (n_time_bins,) # Units ug/m3
                        M_total_calc = np.nansum(M_i_calc, axis=1) if type_distr == incand_str else None                       
                    
                    if type_distr == incand_str:
                        lognorm_stats = {
                            'Numb': {'total_amount': N_total, 
                                     'val_i': N_i, 
                                     'geomean_diam_original': [],
                                     'geom_stdv_original': [],
                                     'geomean_diam': [], 
                                     'geom_stdv': [], 
                                     'lognorm_distr': [], 
                                     'lognorm_distr_div_tot': []},
                            'Mass_calc': {'total_amount': M_total_calc, 
                                          'val_i': M_i_calc,
                                          'geomean_diam_original': [],
                                          'geom_stdv_original': [],
                                          'geomean_diam': [], 
                                          'geom_stdv': [], 
                                          'lognorm_distr': [], 
                                          'lognorm_distr_div_tot': []},
                            'Mass_real': {'total_amount': M_total_real, 
                                          'val_i': M_i_real, 
                                          'geomean_diam_original': [],
                                          'geom_stdv_original': [],
                                          'geomean_diam': [], 
                                          'geom_stdv': [], 
                                          'lognorm_distr': [], 
                                          'lognorm_distr_div_tot': []}
                                }
                    else:
                        lognorm_stats = {
                            'Numb': {'total_amount': N_total, 
                                     'val_i': N_i, 
                                     'geomean_diam_original': [],
                                     'geom_stdv_original': [],
                                     'geomean_diam': [], 
                                     'geom_stdv': [], 
                                     'lognorm_distr': [], 
                                     'lognorm_distr_div_tot': []}
                            }
                        
                    lognorm_stats = calc_Dg_sigmag_lognormdistr(lognorm_stats, D_i, lognorm_midpt_diam_nm, optimize=optimize) 
                    
                    if type_distr == incand_str:
                    
                        results[f'{channel}_BCNumb_geomean_diam_original_nm'] = lognorm_stats['Numb']['geomean_diam_original']
                        results[f'{channel}_BCNumb_geomean_diam_optimized_nm'] = lognorm_stats['Numb']['geomean_diam']
                        results[f'{channel}_BCNumb_geomean_sigma_original'] = lognorm_stats['Numb']['geom_stdv_original']
                        results[f'{channel}_BCNumb_geomean_sigma_optimized'] = lognorm_stats['Numb']['geom_stdv']
                        results[f'{channel}_BCNumb_lognorm_distr_cm3'] = lognorm_stats['Numb']['lognorm_distr']
                        results[f'{channel}_BCNumb_lognorm_distr_div_tot_cm3'] = lognorm_stats['Numb']['lognorm_distr_div_tot']
                        
                        results[f'{channel}_BCMass_calc_geomean_diam_original_nm'] = lognorm_stats['Mass_calc']['geomean_diam_original']
                        results[f'{channel}_BCMass_calc_geomean_diam_optimized_nm'] = lognorm_stats['Mass_calc']['geomean_diam']
                        results[f'{channel}_BCMass_calc_geomean_sigma_original'] = lognorm_stats['Mass_calc']['geom_stdv_original']
                        results[f'{channel}_BCMass_calc_geomean_sigma_optimized'] = lognorm_stats['Mass_calc']['geom_stdv']
                        results[f'{channel}_BCMass_calc_lognorm_distr_ugm3'] = lognorm_stats['Mass_calc']['lognorm_distr']
                        results[f'{channel}_BCMass_calc_lognorm_distr_div_tot_ugm3'] = lognorm_stats['Mass_calc']['lognorm_distr_div_tot']
                        
                        results[f'{channel}_BCMass_real_geomean_diam_original_nm'] = lognorm_stats['Mass_real']['geomean_diam_original']
                        results[f'{channel}_BCMass_real_geomean_diam_optimized_nm'] = lognorm_stats['Mass_real']['geomean_diam']
                        results[f'{channel}_BCMass_real_geomean_sigma_original'] = lognorm_stats['Mass_real']['geom_stdv_original']
                        results[f'{channel}_BCMass_real_geomean_sigma_optimized'] = lognorm_stats['Mass_real']['geom_stdv']
                        results[f'{channel}_BCMass_real_lognorm_distr_ugm3'] = lognorm_stats['Mass_real']['lognorm_distr']
                        results[f'{channel}_BCMass_real_lognorm_distr_div_tot_ugm3'] = lognorm_stats['Mass_real']['lognorm_distr_div_tot']
                    else:
                        results[f'{channel}_ScatNumb_geomean_diam_original_nm'] = lognorm_stats['Numb']['geomean_diam_original']
                        results[f'{channel}_ScatNumb_geomean_diam_optimized_nm'] = lognorm_stats['Numb']['geomean_diam']
                        results[f'{channel}_ScatNumb_geomean_sigma_original'] = lognorm_stats['Numb']['geom_stdv_original']
                        results[f'{channel}_ScatNumb_geomean_sigma_optimized'] = lognorm_stats['Numb']['geom_stdv']
                        results[f'{channel}_ScatNumb_lognorm_distr_cm3'] = lognorm_stats['Numb']['lognorm_distr']
                        results[f'{channel}_ScatNumb_lognorm_distr_div_tot_cm3'] = lognorm_stats['Numb']['lognorm_distr_div_tot']

               
                    for dataset_name, data in results.items():
                        write_hdf5_dataset_send_hdf(hdf, dataset_name, data, group_name=f"{parent_group_str}/{lognorm_out_group_str}")            
        
                print(f"Processing complete for {hdf5_filename_PBP}. Data saved in {parent_group_str}{lognorm_out_group_str}.")
                
def calculate_fraction_in_diam_range(hdf5_folder, BC_beyond_range_settings, match_igor = 'Off'):
    channels = BC_beyond_range_settings['channels']
    channel_diam_ranges = BC_beyond_range_settings['channel_diam_ranges']
    SDinterval = BC_beyond_range_settings['SDinterval']
    
    log_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU SP2 Processing\Console Log'
    log_filename = 'Calculate_fraction_in_diam_range_console_output.txt'
    log_filepath = os.path.join(log_folder, log_filename)
    logger = Logger(log_filepath)
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            parent_group_str = f'SizeMassDist_{SDinterval}s_Resolution'
            BC_beyond_range_group_str = 'BCBeyondRange_MatchIgor' if match_igor == 'On' else 'BCBeyondRange_DontMatchIgor'
            lognorm_group_str = 'LognormDistrPython_MatchIgor' if match_igor == 'On' else 'LognormDistrPython_DontMatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf: 
                # Ensure the parent group exists, create if necessary
                parent_group = hdf.require_group(parent_group_str)
                
                if lognorm_group_str in parent_group:  # Check if group exists
                    hdf_lognorm_group = parent_group[lognorm_group_str]  # Access 'SizeDistrPython' either matching or not matching Igor
                else:
                    print(f"Group '{lognorm_group_str}' not found in {hdf5_filepath_PBP}/{parent_group_str}")
                    continue
                
                # Potentially create output group
                if BC_beyond_range_group_str not in parent_group:
                    BC_beyond_range_group = parent_group.create_group(BC_beyond_range_group_str)
                else:
                    BC_beyond_range_group = parent_group[BC_beyond_range_group_str]
                
                # Need to get lognormal bin boundaries to know which bins are considered below and above the diameter range of the measurement.
                lognorm_bin_edges = parent_group['Lognorm_diam_bdr_nm'][:]
                for channel in channels:
                    min_meas_diam, max_meas_diam = channel_diam_ranges.get(channel, (None, None))
                    
                    # Find indices where bin edges fall outside the diameter range
                    below_idx = (lognorm_bin_edges[:-1] < min_meas_diam) & (lognorm_bin_edges[1:] < min_meas_diam) # Check both left and right bin edges to make sure the ENTIRE bin is outside of the measurement range.
                    above_idx = (lognorm_bin_edges[:-1] > max_meas_diam) & (lognorm_bin_edges[1:] > max_meas_diam)
                    
                    # Get lognormal distributions
                    lognorm_numb_distr = hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_div_tot_cm3'][:]
                    lognorm_mass_real_distr = hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_div_tot_ugm3'][:]
                    lognorm_mass_calc_distr = hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_div_tot_ugm3'][:]

                    # Initialize the fractions
                    Numb_frac_below = 0
                    Numb_frac_above = 0
                    Total_numb_fract_out_of_diam_range = 0
                    Mass_real_frac_below = 0
                    Mass_real_frac_above = 0
                    Total_mass_fract_out_of_diam_range = 0
                    
                    # Compute fractions for number distribution
                    Numb_frac_below = np.sum(lognorm_numb_distr[:, below_idx], axis=1) / np.sum(lognorm_numb_distr, axis=1)
                    Numb_frac_above = np.sum(lognorm_numb_distr[:, above_idx], axis=1) / np.sum(lognorm_numb_distr, axis=1)
                    Total_numb_frac_out_of_diam_range = Numb_frac_below + Numb_frac_above
                    
                    # Compute fractions for real mass distribution
                    Mass_real_frac_below = np.sum(lognorm_mass_real_distr[:, below_idx], axis=1) / np.sum(lognorm_mass_real_distr, axis=1)
                    Mass_real_frac_above = np.sum(lognorm_mass_real_distr[:, above_idx], axis=1) / np.sum(lognorm_mass_real_distr, axis=1)
                    Total_mass_real_frac_out_of_diam_range = Mass_real_frac_below + Mass_real_frac_above
                    
                    # Compute fractions for calculated mass distribution
                    Mass_calc_frac_below = np.sum(lognorm_mass_calc_distr[:, below_idx], axis=1) / np.sum(lognorm_mass_calc_distr, axis=1)
                    Mass_calc_frac_above = np.sum(lognorm_mass_calc_distr[:, above_idx], axis=1) / np.sum(lognorm_mass_calc_distr, axis=1)
                    Total_mass_calc_frac_out_of_diam_range = Mass_calc_frac_below + Mass_calc_frac_above
                    
                    BC_beyond_range_dict = {
                        f'{channel}_BCNumb_frac_below': Numb_frac_below,
                        f'{channel}_BCNumb_frac_above': Numb_frac_above,
                        f'{channel}_BCNumb_total_frac_beyond_range': Total_numb_frac_out_of_diam_range,
                        f'{channel}_BCMass_real_frac_below': Mass_real_frac_below,
                        f'{channel}_BCMass_real_frac_above': Mass_real_frac_above,
                        f'{channel}_BCMass_real_total_frac_beyond_range': Total_mass_real_frac_out_of_diam_range,
                        f'{channel}_BCMass_calc_frac_below': Mass_real_frac_below,
                        f'{channel}_BCMass_calc_frac_above': Mass_real_frac_above,
                        f'{channel}_BCMass_calc_total_frac_beyond_range': Total_mass_real_frac_out_of_diam_range
                        }
                    
                    
                    for dataset_name, data in BC_beyond_range_dict.items():
                        write_hdf5_dataset_send_hdf(hdf, dataset_name, data, group_name=f"{parent_group_str}/{BC_beyond_range_group_str}")
                    print(f"Processing complete for {hdf5_filename_PBP}. Data saved in {parent_group_str}/{BC_beyond_range_group_str}.")


def count_scat_and_incand(hdf5_folder, settings_dict, match_igor='Off'):
    """
    On 6/2/2025 I decided to not run this code as it will force me to have to refilter for CVI, isokinetic, icing, and LWC
    Instead, the scattering and incandescence information can be derived from existing variables in the dataset and I think it 
    is best to just use those in the already-filtered data.
    On 5/30/2025 I realized it is important to record the number of particles each second having both detectable scattering and incandescence as this is what will allow me to potentially look at coating thickness.

    Parameters
    ----------
    hdf5_folder : TYPE
        Location to find HDF5 files.
    settings_dict : TYPE
        Provides information on time interval I'm considering, the minimum coverage during that time interval to be included in the processed data.
    match_igor : TYPE, optional
        DESCRIPTION. The default is 'Off'.

    Returns
    -------
    None.
    
    This code should just add variables to the HDF5 file that describe the number of particles each second that have both incandescent and scattering peak heights that are considered meaningful.
    This is important for statistics related to being able to calculate coating thickness.
    I want to add these numbers and number concentrations to the HDF5 file for each flight.
    I will then need to process the flight data to allow filtering for CVI, isokinetic, icing, LWC periods.

    """
    SDinterval = settings_dict['SDinterval'] # units are in s
    min_coverage_sd = settings_dict['MinCoverageSD']
    fractsaveloadfact = settings_dict['fractsaveloadfact']
    
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    scat_sum = 1 | 16
    
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_SP2 = f"{subfolder}x001_SP2.h5"
            hdf5_filepath_SP2 = os.path.join(subfolder_path, hdf5_filename_SP2)
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_SP2) or not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            with h5py.File(hdf5_filepath_SP2, 'r') as hdf:                
                sample_interval = hdf['SampleInterval'][:]
                sample_volume = hdf['SampleVolume'][:]
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                results = {}
                # Extract required datasets
                time_stamps = hdf['TimeStamp_EachParticle'][:]
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                classifications_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
                
                # Define time bins
                time_start = time_stamps[0]
                time_end = time_stamps[-1]
                time_bin_edges = np.arange(time_start, time_end + SDinterval, SDinterval)
                time_bin_centers = (time_bin_edges[:-1] + time_bin_edges[1:]) / 2
                # num_bins_sz = len(midpoint_diam)
                num_bins_time = len(time_bin_centers) 
                
                parent_group_str = f'SizeMassDist_{SDinterval}s_Resolution'
                out_group_str = 'SizeDistrPython_MatchIgor' if match_igor == 'On' else 'SizeDistrPython_DontMatchIgor'
                
                # Ensure the parent group exists, create if necessary
                parent_group = hdf.require_group(parent_group_str)                                
                # Ensure the output group exists within the parent group, create if necessary
                out_group = parent_group.require_group(out_group_str)  # This ensures existence or creates if missing       
                    
                # Binning particles by timestamp
                time_bin_indices = np.digitize(time_stamps, time_bin_edges) - 1  
                
                # Sum SampleVolume and SampleInterval for each time bin
                sample_volume_sum = np.bincount(time_bin_indices, weights=sample_volume, minlength=num_bins_time) # Units are m3
                safe_sample_volume_sum = np.where(sample_volume_sum > 0, sample_volume_sum, np.nan)  # Avoid division by zero
                safe_sample_volume_sum = safe_sample_volume_sum[:, np.newaxis]  # Convert from (num_bins_time),) → (num_bins_time, 1) # Units are m3
                
                sample_interval_sum = np.bincount(time_bin_indices, weights=sample_interval, minlength=num_bins_time)
                coverage = sample_interval_sum / (fractsaveloadfact * SDinterval)
                coverage_mask = coverage >= min_coverage_sd  # True where coverage is sufficient
                
                # Need to create a mask for particles containing both detectable scattering and incandescence.
                passed_mask = ((classifications & incand_sum) > 0) & ((classifications & scat_sum) > 0) # Particle must have at least one incandescence AND one scattering bit set
                
                Numb_per_time = np.bincount(
                    time_bin_indices[passed_mask],  # Time bin index for valid particles
                    minlength=num_bins_time
                )
                Numb_per_time = Numb_per_time[:, np.newaxis]  # Convert from (num_bins_time,) → (num_bins_time, 1)
                NumbConc_per_time = Numb_per_time/(safe_sample_volume_sum * 1e6) # Units are #/cm3
                
                Numb_per_time[~coverage_mask] = np.nan # Was not divided by volumne, just the total number of BC or scattering particles counted in each time interval
                NumbConc_per_time[~coverage_mask] = np.nan   # #/cm3, was divided by sample volume
                
                results['Scat_and_incand_numb'] = Numb_per_time
                results['Scat_and_incand_numb_conc'] = NumbConc_per_time
                
                for dataset_name, data in results.items():
                    write_hdf5_dataset_send_hdf(hdf, dataset_name, data, group_name=f"{parent_group_str}/{out_group_str}")
                    
                # I want to also save the mask telling me if a particle had both incandescence and scattering:
                write_hdf5_dataset_send_hdf(hdf, 'Scat_and_Incand_Mask', passed_mask, group_name=None) # I want to save this at the root location with other PBP information
    
            print(f"Processing complete for {hdf5_filename_PBP}. Data saved in {parent_group_str}/{out_group_str}.")
        
# %% Functions to delete items
def delete_single_letter_datasets(hdf5_folder):
    """Deletes all single-letter datasets from HDF5 files in the given folder structure."""
    
    # Loop through all subfolders
    for subfolder in os.listdir(hdf5_folder):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        # Check if it's a valid folder with a numeric name (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if os.path.exists(hdf5_filepath_PBP):
                print(f"Processing HDF5 file: {hdf5_filepath_PBP}")
                
                with h5py.File(hdf5_filepath_PBP, 'a') as hdf:  # Open file in append mode
                    # Identify single-letter datasets
                    single_letter_datasets = [name for name in hdf.keys() if len(name) == 1]
                    
                    for dataset in single_letter_datasets:
                        try:
                            del hdf[dataset]  # Delete the dataset
                            print(f"Deleted dataset: {dataset} in {hdf5_filepath_PBP}")
                        except Exception as e:
                            print(f"Warning: Unable to delete {dataset} in {hdf5_filepath_PBP} due to {e}")

def delete_datasets_and_groups(hdf5_filepath, paths_to_delete):
    with h5py.File(hdf5_filepath, "r+") as hdf:
        for path in paths_to_delete:
            if path in hdf:
                try:
                    del hdf[path]  # Works for both datasets and empty groups
                    print(f"Deleted: {path}")
                except Exception as e:
                    print(f"Failed to delete {path}: {e}")
            else:
                print(f"Path not found: {path}")
                
def delete_group_from_all_files(hdf5_folder, group_to_delete):
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                if group_to_delete in hdf:
                    try:
                        del hdf[group_to_delete]
                        print(f"Deleted {group_to_delete} for RF{j:02d} on {subfolder}.")
                    except Exception as e:
                        print(f"Failed to delete {group_to_delete} for RF{j:02d} on {subfolder}: {e}.")
                else:
                    print(f'Group not found {group_to_delete}')
    

# %% Functions to check and compare  
def check_bits_with_condition(hdf5_filepath, channel_one, channel_two):
    """Channel 1 - we are looking where this is a one.
        Channel 2 - we are looking where this is a zero
        """
    with h5py.File(hdf5_filepath, 'r') as hdf:
        channel_bit_vals = {'SCHG': 1, 'BBHG': 2, 'NBHG': 4, 'SPHG': 8, 'SCLG': 16,
                            'BBLG': 32, 'NBLG': 64, 'SPLG': 128}
        
        bit_one = channel_bit_vals[channel_one]
        bit_two = channel_bit_vals[channel_two]        
        
        bit_values = hdf['ClassificationMinCut_Spyd'][:]
        mask = ((bit_values & bit_one) > 0) & ((bit_values & bit_two) == 0) # Look for where channel_one is 1, but channel_two is a 0.

        # Get the row indices where the condition is met
        rows_with_condition = np.where(mask)[0]
        print(f'Rows where {channel_two} is 0 and {channel_one} is 1:\n{rows_with_condition}')
        
def check_bit_combined_mass(hdf5_filepath):
    with h5py.File(hdf5_filepath, 'r') as hdf:
        
        bit_values = hdf['ClassificationMinCut_Spyd'][:]
        BHBL_BCmass = hdf['BHBL_BCmass'][:]
        # Condition: BBHG (Bit1 = 2) is NOT set (i.e., bitwise AND with 2 is 0)
        bbhg_not_set = (bit_values & 2) == 0
        
        # Condition: BHBL_BCmass is NOT NaN
        bhbl_bc_non_nan = ~np.isnan(BHBL_BCmass)
        
        # Find rows where BBHG bit is 0 AND BHBL_BCmass has a valid value
        mask = bbhg_not_set & bhbl_bc_non_nan
        
        # Get row indices that satisfy the condition
        rows_with_condition = np.where(mask)[0]

        # Print results
        if len(rows_with_condition) > 0:
            print(f"Rows where BBHG bit is 0 and BHBL_BCmass is non-NaN:\n{rows_with_condition}")
        else:
            print("No rows found where BBHG bit is 0 and BHBL_BCmass is non-NaN.")


def compare_igor_handcalc_szdist(excel_filepath, sheet_name, hdf5_filepath, bin_midpts):
    BBHG_szdist_igor = pd.read_excel(excel_filepath,sheet_name=sheet_name, header=None)
    
    with h5py.File(hdf5_filepath, 'r') as hdf:
        BBHG_szdist_hand = hdf['BBHG_BCdNdlogDp']
                            
# %% Functions to plot BC and scattering results
def plot_distributions_measured_lognormal_line_collection(hdf5_folder, distr_plot_settings, 
                                          excel_path = None, excel_sheet = None, 
                                          match_igor = 'Off', type_distr = 'Incand',
                                          restrict_tkoffland = 'Off'):
    incand_str = 'Incand'
    num_subplots_per_figure = 6 if type_distr == incand_str else 2
    channels = distr_plot_settings['channels']
    x_range = distr_plot_settings['x_range']
    y_range = distr_plot_settings['y_range']
    fs = distr_plot_settings['fontsize']
    plot_labels = distr_plot_settings['plot_labels']
    min_meas_diam = distr_plot_settings['LogNormFitDmeasMin']
    max_meas_diam = distr_plot_settings['LogNormFitDmeasMax']
    temp_resol = distr_plot_settings['SDinterval']
    cmap = plt.cm.rainbow
    
    # Get take off and landing time
    takeoff_landing_info = retrieve_takeoff_landing_info(excel_path, excel_sheet)
    
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        every_n_distribution = 100
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        takeoff_landing_dict = return_flight_info_dict(takeoff_landing_info, subfolder)
        takeoff_spm = takeoff_landing_dict['Takeoff_Time_SPM']
        landing_spm = takeoff_landing_dict['Landing_Time_SPM']
        norm = plt.Normalize(vmin=takeoff_spm, vmax=landing_spm) # Define color scale for colorbar
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            size_distr_group_str = 'SizeDistrPython_MatchIgor' if match_igor == 'On' else 'SizeDistrPython_DontMatchIgor'
            lognorm_group_str = 'LognormDistrPython_MatchIgor' if match_igor == 'On' else 'LognormDistrPython_DontMatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:               
                if size_distr_group_str in hdf and lognorm_group_str in hdf:  # Check if groups exist
                    hdf_size_group = hdf[size_distr_group_str]  # Access 'SizeDistrPython'
                    hdf_lognorm_group = hdf[lognorm_group_str]
                else:
                    print(f"Group '{size_distr_group_str}' or '{lognorm_group_str}' not found in {hdf5_filepath_PBP}")
                    continue
            
                lognorm_diam_midpts_nm = hdf_lognorm_group['Lognorm_diam_midpts_nm'][:] # Contains 100 diameters between 100 and 1000 nm.
                time_bin_centers = hdf_size_group['Time_bin_centers'][:]
                # Create mask for times based on take off and landing
                time_mask = (
                    (time_bin_centers > takeoff_landing_dict.get('Takeoff_Time_SPM', float('inf'))) &
                    (time_bin_centers < takeoff_landing_dict.get('Landing_Time_SPM', float('-inf')))
                ) if restrict_tkoffland == 'On' and takeoff_landing_dict else None
                
                for channel in channels:
                    if type_distr == incand_str:
                        distr_meas_midpts_nm = hdf_size_group[f'{channel}_BCMeasMidptDiam_nm'][:] if match_igor == 'On' else hdf_size_group['All_BCMeasMidptDiam_nm'][:]               
                        numb_distr_meas_cm3 = hdf_size_group[f'{channel}_BCNumbDistr'][:]
                        numb_distr_lognorm_cm3 = hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_cm3'][:]
                        numb_distr_lognorm_normalized_cm3 = hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_div_tot_cm3'][:]
                    
                        # Now get information for mass_real
                        mass_real_distr_meas_ugm3 = hdf_size_group[f'{channel}_BCMassDistr_realmass'][:]
                        mass_real_distr_lognorm_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_ugm3'][:]
                        mass_real_distr_lognorm_normalized_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_div_tot_ugm3'][:]
                        
                        # Now get information for mass_calc
                        mass_calc_distr_meas_ugm3 = hdf_size_group[f'{channel}_BCMassDistr_calcmass'][:]
                        mass_calc_distr_lognorm_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_ugm3'][:]
                        mass_calc_distr_lognorm_normalized_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_div_tot_ugm3'][:]
                                           
                        distributions = [numb_distr_meas_cm3, numb_distr_lognorm_normalized_cm3, mass_real_distr_meas_ugm3,
                                      mass_real_distr_lognorm_normalized_ugm3, mass_calc_distr_meas_ugm3, mass_calc_distr_lognorm_normalized_ugm3] 
                        
                    else:
                        distr_meas_midpts_nm = hdf_size_group[f'{channel}_ScatMeasMidptDiam_nm'][:] if match_igor == 'On' else hdf_size_group['All_ScatMeasMidptDiam_nm'][:]               
                        numb_distr_meas_cm3 = hdf_size_group[f'{channel}_ScatNumbDistr'][:]
                        numb_distr_lognorm_cm3 = hdf_lognorm_group[f'{channel}_ScatNumb_lognorm_distr_cm3'][:]
                        numb_distr_lognorm_normalized_cm3 = hdf_lognorm_group[f'{channel}_ScatNumb_lognorm_distr_div_tot_cm3'][:]
                        
                        distributions = [numb_distr_meas_cm3, numb_distr_lognorm_normalized_cm3]
                    
                    if restrict_tkoffland == 'On' and time_mask is not None and np.any(time_mask):
                        if len(time_bin_centers) == distributions[0].shape[0]:
                            time_bin_centers = time_bin_centers[time_mask]
                            for i, distr in enumerate(distributions):
                                distributions[i] = distr[time_mask, :]
                        else:
                            print(f"Shape mismatch: time_bin_centers ({len(time_bin_centers)}) vs distributions ({distributions[0].shape[0]})")

                    
                    plot_info_text = f'{channel}\nTemporal resolution: {temp_resol}\nMatch Igor: {match_igor}\nRestrict Takeoff and Landing: {restrict_tkoffland}\nTakeoff time (SPM): {takeoff_spm:.2f}\nLanding time (SPM): {landing_spm:.2f}'
                    # Even axes have measured diameter values, odd axes have lognormal diameter values
                    # Now prepare figure
                    num_rows = int(num_subplots_per_figure/2)              
                    fig, axs = plt.subplots(num_rows, 2, figsize=(10,6), sharex=True, sharey=True)
                    axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
                    
                    # Set a main title for the figure
                    fig.suptitle(f'RF{j:02d} {subfolder}\n{channel} measured and lognormal distributions', fontsize=20, fontweight='bold')
                    
                    for i in range(num_subplots_per_figure):
                        ax = axs[i]
                        
                        # y_range = distr_plot_settings['y_range'][row_index]
                        y_range = distr_plot_settings['y_range'][i]
                    
                        if i % 2 == 0:  # Even
                            x_vals = distr_meas_midpts_nm
                        else:  # Odd
                            x_vals = lognorm_diam_midpts_nm
                    
                        # Select every 100th row
                        y_vals = distributions[i][::every_n_distribution]
                        time_vals = time_bin_centers[::every_n_distribution]
                        
                        # Create line segments for LineCollection
                        segments = [np.column_stack([x_vals, row]) for row in y_vals]
                        line_collection = LineCollection(segments, cmap=cmap, norm=norm, array=time_vals, linewidth=1)
                        
                        # Add LineCollection to axis
                        ax.add_collection(line_collection)
                        
                        # Adjust x and y limits
                        ax.set_xlim(x_range)
                        ax.set_ylim(y_range)
                        
                        # Add colorbar
                        fig.colorbar(line_collection, ax=ax, label='Time (s)')
                        
                        # Create cursor for interactive datatips
                        cursor = mplcursors.cursor(line_collection, multiple=True, hover=False) 
                        annotations = []

                        def on_add(sel, x_vals=x_vals, y_vals=y_vals, time_vals=time_vals):
                            """ Callback function for cursor interaction. """
                            print("on_add event triggered!")
                            print(f"Selection index raw: {sel.index}")  # Debug output
                        
                            try:
                                segment_index = int(round(sel.index[0]))  # Ensure it's an integer
                            except (TypeError, ValueError, IndexError):
                                print("Invalid selection index format. Skipping annotation.")
                                sel.annotation.set_text("Invalid index")
                                return
                            
                            # Ensure index is within bounds
                            if not (0 <= segment_index < len(time_vals)):
                                print(f"Invalid segment index: {segment_index}, skipping annotation.")
                                sel.annotation.set_text("Invalid index")
                                return
                        
                            # Get the actual data for the selected segment
                            selected_time = time_vals[segment_index]
                            selected_y = y_vals[segment_index]  # Full Y row for the selected segment
                        
                            # Find the X and Y coordinates closest to the cursor position
                            mouse_x, mouse_y = sel.target  # Cursor position
                            nearest_idx = np.argmin(np.abs(x_vals - mouse_x))  # Closest X index
                            selected_x = x_vals[nearest_idx]
                            selected_y_value = selected_y[nearest_idx]
                            sel.annotation.set_visible(True)
                            annotations.append(sel.annotation) # Store annotation to keep it on click
                        
                            # Update annotation
                            sel.annotation.set_text(
                                f"Time: {selected_time:.2f} s\n"
                                f"X: {selected_x:.2f} nm\n"
                                f"Y: {selected_y_value:.2f}"
                            )
                        
                        cursor.connect("add", on_add)
                        ax.axvline(min_meas_diam, color='black', linestyle='dashed', linewidth=1.5, alpha=0.7)
                        ax.axvline(max_meas_diam, color='black', linestyle='dashed', linewidth=1.5, alpha=0.7)
                        
                        # **Add text in the upper left corner**
                        ax.text(0.05, 0.95, plot_labels[i], transform=ax.transAxes, # transAxes means coordinates are relative to plot, not with plotted data.
                                fontsize=fs, fontweight='bold', va='top', ha='left',
                                bbox=dict(facecolor='white', alpha=0.6, edgecolor='black'))
                        
                        if i == 0:
                            ax.text(0.05, 0.85, plot_info_text, transform=ax.transAxes,
                                    fontsize=fs, fontweight='bold', va='top', ha='left',
                                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='black'))
                        
                        ax.set_xlim(x_range)
                        ax.set_ylim(y_range)  # Apply y-range by row
                        ax.set_xscale('log')
                        # ax.set_yscale('log')
                        ax.tick_params(axis='both', which='major', labelsize=fs)
                    
                    plt.tight_layout()                    
                    plt.show()
                    
def plot_distributions_measured_lognormal_plt(hdf5_folder, fig_output_path, distr_plot_settings, 
                                          excel_path = None, excel_sheet = None, 
                                          match_igor = 'Off', type_distr = 'Incand',
                                          restrict_tkoffland = 'Off'):
    incand_str = 'Incand'
    num_subplots_per_figure = 6 if type_distr == incand_str else 2
    channels = distr_plot_settings['channels']
    channel_diam_ranges = distr_plot_settings['channel_diam_ranges']
    SDinterval = distr_plot_settings['SDinterval']
    x_range = distr_plot_settings['x_range']
    y_range = distr_plot_settings['y_range']
    fs = distr_plot_settings['fontsize']
    plot_labels = distr_plot_settings['plot_labels']
    cmap = cm.rainbow
    every_n_distribution = 100
    
    # Get take off and landing time
    takeoff_landing_info = retrieve_takeoff_landing_info(excel_path, excel_sheet)
    
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        takeoff_landing_dict = return_flight_info_dict(takeoff_landing_info, subfolder)
        takeoff_spm = takeoff_landing_dict['Takeoff_Time_SPM']
        landing_spm = takeoff_landing_dict['Landing_Time_SPM']
        norm = plt.Normalize(vmin=takeoff_spm, vmax=landing_spm) # Define color scale for colorbar
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            parent_group_str = f'SizeMassDist_{SDinterval}s_Resolution'
            size_distr_group_str = 'SizeDistrPython_MatchIgor' if match_igor == 'On' else 'SizeDistrPython_DontMatchIgor'
            BC_beyond_range_group_str = 'BCBeyondRange_MatchIgor' if match_igor == 'On' else 'BCBeyondRange_DontMatchIgor'
            lognorm_group_str = 'LognormDistrPython_MatchIgor' if match_igor == 'On' else 'LognormDistrPython_DontMatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # Ensure the parent group exists, create if necessary
                parent_group = hdf.require_group(parent_group_str)
                
                if size_distr_group_str in parent_group and lognorm_group_str in parent_group:  # Check if groups exist
                    hdf_size_group = parent_group[size_distr_group_str]  # Access 'SizeDistrPython'
                    hdf_lognorm_group = parent_group[lognorm_group_str]
                    hdf_beyond_group = parent_group[BC_beyond_range_group_str] if type_distr == incand_str else None
                else:
                    print(f"Group '{size_distr_group_str}' or '{lognorm_group_str}' not found in {hdf5_filepath_PBP}/{parent_group_str}")
                    continue
            
                lognorm_diam_midpts_nm = parent_group['Lognorm_diam_midpts_nm'][:] # Contains 100 diameters between 100 and 1000 nm.
                time_bin_centers = parent_group['Time_bin_centers'][:]
                # Create mask for times based on take off and landing
                time_mask = (
                    (time_bin_centers > takeoff_landing_dict.get('Takeoff_Time_SPM', float('inf'))) &
                    (time_bin_centers < takeoff_landing_dict.get('Landing_Time_SPM', float('-inf')))
                ) if restrict_tkoffland == 'On' and takeoff_landing_dict else None
                
                for channel in channels:
                    min_meas_diam, max_meas_diam = channel_diam_ranges.get(channel, (None, None))
                    D_g_stats = {}
                    BC_beyond_stats = {}
                    if type_distr == incand_str:
                        distr_meas_midpts_nm = hdf_size_group[f'{channel}_BCMeasMidptDiam_nm'][:]               
                        numb_distr_meas_cm3 = hdf_size_group[f'{channel}_BCNumbDistr'][:]
                        numb_distr_lognorm_cm3 = hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_cm3'][:]
                        numb_distr_lognorm_normalized_cm3 = hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_div_tot_cm3'][:]                       
                    
                        # Now get information for mass_real
                        mass_real_distr_meas_ugm3 = hdf_size_group[f'{channel}_BCMassDistr_realmass'][:]
                        mass_real_distr_lognorm_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_ugm3'][:]
                        mass_real_distr_lognorm_normalized_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_div_tot_ugm3'][:]
                        
                        # Now get information for mass_calc
                        mass_calc_distr_meas_ugm3 = hdf_size_group[f'{channel}_BCMassDistr_calcmass'][:]
                        mass_calc_distr_lognorm_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_ugm3'][:]
                        mass_calc_distr_lognorm_normalized_ugm3 = hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_div_tot_ugm3'][:]
                        
                        D_g_numb = hdf_lognorm_group[f'{channel}_BCNumb_geomean_diam_optimized_nm'][:]
                        D_g_mass_real = hdf_lognorm_group[f'{channel}_BCMass_real_geomean_diam_optimized_nm'][:]
                        D_g_mass_calc = hdf_lognorm_group[f'{channel}_BCMass_calc_geomean_diam_optimized_nm'][:]
                        
                        BCNumb_frac_beyond_range = hdf_beyond_group[f'{channel}_BCNumb_total_frac_beyond_range'][:]
                        BCMass_real_frac_beyond_range = hdf_beyond_group[f'{channel}_BCMass_real_total_frac_beyond_range'][:]
                        BCMass_calc_frac_beyond_range = hdf_beyond_group[f'{channel}_BCMass_calc_total_frac_beyond_range'][:]
                                           
                        distributions = [numb_distr_meas_cm3, numb_distr_lognorm_normalized_cm3, mass_real_distr_meas_ugm3,
                                      mass_real_distr_lognorm_normalized_ugm3, mass_calc_distr_meas_ugm3, mass_calc_distr_lognorm_normalized_ugm3] 
                        
                    else:
                        distr_meas_midpts_nm = hdf_size_group[f'{channel}_ScatMeasMidptDiam_nm'][:]               
                        numb_distr_meas_cm3 = hdf_size_group[f'{channel}_ScatNumbDistr'][:]
                        numb_distr_lognorm_cm3 = hdf_lognorm_group[f'{channel}_ScatNumb_lognorm_distr_cm3'][:]
                        numb_distr_lognorm_normalized_cm3 = hdf_lognorm_group[f'{channel}_ScatNumb_lognorm_distr_div_tot_cm3'][:]
                        
                        D_g_numb = hdf_lognorm_group[f'{channel}_ScatNumb_geomean_diam_optimized_nm'][:]
                        
                        distributions = [numb_distr_meas_cm3, numb_distr_lognorm_normalized_cm3]
                    
                    if restrict_tkoffland == 'On' and time_mask is not None and np.any(time_mask):
                        if len(time_bin_centers) == distributions[0].shape[0]:
                            time_bin_centers = time_bin_centers[time_mask]
                            for i, distr in enumerate(distributions):
                                distributions[i] = distr[time_mask, :]
                            if type_distr == incand_str:
                                D_g_numb = D_g_numb[time_mask]
                                D_g_mass_real = D_g_mass_real[time_mask]
                                D_g_mass_calc = D_g_mass_calc[time_mask]
                                
                                BCNumb_frac_beyond_range = BCNumb_frac_beyond_range[time_mask]
                                BCMass_real_frac_beyond_range = BCMass_real_frac_beyond_range[time_mask]
                                BCMass_calc_frac_beyond_range = BCMass_calc_frac_beyond_range[time_mask]
                            else:
                                D_g_numb = D_g_numb[time_mask]
                                
                        else:
                            print(f"Shape mismatch: time_bin_centers ({len(time_bin_centers)}) vs distributions ({distributions[0].shape[0]})")
                    
                    # Want to get statistics for D_g_vals
                    if type_distr == incand_str:
                        D_g_stats[f'{channel}_BCNumb_mean_Dg'] = np.nanmean(D_g_numb)
                        D_g_stats[f'{channel}_BCMass_real_mean_Dg'] = np.nanmean(D_g_mass_real)
                        D_g_stats[f'{channel}_BCMass_calc_mean_Dg'] = np.nanmean(D_g_mass_calc)
                        
                        D_g_stats[f'{channel}_BCNumb_std_Dg'] = np.nanstd(D_g_numb)
                        D_g_stats[f'{channel}_BCMass_real_std_Dg'] = np.nanstd(D_g_mass_real)
                        D_g_stats[f'{channel}_BCMass_calc_std_Dg'] = np.nanstd(D_g_mass_calc)
                        
                        D_g_stats[f'{channel}_BCNumb_med_Dg'] = np.nanmedian(D_g_numb)
                        D_g_stats[f'{channel}_BCMass_real_med_Dg'] = np.nanmedian(D_g_mass_real)
                        D_g_stats[f'{channel}_BCMass_calc_med_Dg'] = np.nanmedian(D_g_mass_calc)
                        
                        BC_beyond_stats[f'{channel}_BCNumb_mean_frac_beyond_range'] = np.nanmean(BCNumb_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_real_mean_frac_beyond_range'] = np.nanmean(BCMass_real_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_calc_mean_frac_beyond_range'] = np.nanmean(BCMass_calc_frac_beyond_range)
                        
                        BC_beyond_stats[f'{channel}_BCNumb_std_frac_beyond_range'] = np.nanstd(BCNumb_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_real_std_frac_beyond_range'] = np.nanstd(BCMass_real_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_calc_std_frac_beyond_range'] = np.nanstd(BCMass_calc_frac_beyond_range)
                        
                        BC_beyond_stats[f'{channel}_BCNumb_med_frac_beyond_range'] = np.nanmedian(BCNumb_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_real_med_frac_beyond_range'] = np.nanmedian(BCMass_real_frac_beyond_range)
                        BC_beyond_stats[f'{channel}_BCMass_calc_med_frac_beyond_range'] = np.nanmedian(BCMass_calc_frac_beyond_range)
                        
                    else:
                        D_g_stats[f'{channel}_ScatNumb_mean_Dg'] = np.nanmean(D_g_numb)
                        D_g_stats[f'{channel}_ScatNumb_std_Dg'] = np.nanstd(D_g_numb)
                        D_g_stats[f'{channel}_ScatNumb_med_Dg'] = np.nanmedian(D_g_numb)
                        
                    # Want to save these statistics in the HDF5 file.
                    D_g_stats_group_str = 'D_g_stats'
                    D_g_stats_group = parent_group.require_group(D_g_stats_group_str)
                    
                    for dataset_name, data in D_g_stats.items():
                        write_hdf5_dataset_send_hdf(hdf, dataset_name, data, group_name=f"{parent_group_str}/{D_g_stats_group_str}")
                        
                    # Prepare the D_g stats for the plot
                    if type_distr == incand_str:
                        D_g_mean = [D_g_stats[f'{channel}_BCNumb_mean_Dg'], D_g_stats[f'{channel}_BCMass_real_mean_Dg'], D_g_stats[f'{channel}_BCMass_calc_mean_Dg']]
                        D_g_std = [D_g_stats[f'{channel}_BCNumb_std_Dg'], D_g_stats[f'{channel}_BCMass_real_std_Dg'], D_g_stats[f'{channel}_BCMass_calc_std_Dg']]
                        D_g_med = [D_g_stats[f'{channel}_BCNumb_med_Dg'], D_g_stats[f'{channel}_BCMass_real_med_Dg'], D_g_stats[f'{channel}_BCMass_real_med_Dg']]
                        
                        Frac_beyond_mean = [BC_beyond_stats[f'{channel}_BCNumb_mean_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_real_mean_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_calc_mean_frac_beyond_range']]
                        Frac_beyond_std = [BC_beyond_stats[f'{channel}_BCNumb_std_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_real_std_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_calc_std_frac_beyond_range']]
                        Frac_beyond_med = [BC_beyond_stats[f'{channel}_BCNumb_med_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_real_med_frac_beyond_range'], BC_beyond_stats[f'{channel}_BCMass_calc_med_frac_beyond_range']]
                    else:
                        D_g_mean = D_g_stats[f'{channel}_ScatNumb_mean_Dg']
                        D_g_std = D_g_stats[f'{channel}_ScatNumb_std_Dg']
                        D_g_med = D_g_stats[f'{channel}_ScatNumb_med_Dg']
                    
                    plot_info_text = f'{channel}\nTemporal resolution: {SDinterval} s\nMatch Igor: {match_igor}\nRestrict Takeoff and Landing: {restrict_tkoffland}\nTakeoff time (SPM): {takeoff_spm:.2f}\nLanding time (SPM): {landing_spm:.2f}\nShowing 1 of every {every_n_distribution} distributions'
                    # Even axes have measured diameter values, odd axes have lognormal diameter values
                    # Now prepare figure
                    num_rows = int(num_subplots_per_figure/2)              
                    fig, axs = plt.subplots(num_rows, 2, figsize=(20,12), sharex=True)
                    axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
                    
                    # Set a main title for the figure
                    fig.suptitle(f'RF{j:02d} {subfolder}\n{channel} measured and lognormal distributions', fontsize=20, fontweight='bold')
                    line_handles = []
                    # Colorbar setup
                    num_colors = len(time_bin_centers[::every_n_distribution])
                    norm = mcolors.Normalize(vmin=min(time_bin_centers), vmax=max(time_bin_centers))
                    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
                    sm.set_array([])
                    
                    for i in range(num_subplots_per_figure):
                        ax = axs[i]
                        
                        # y_range = distr_plot_settings['y_range'][row_index]
                        y_range = distr_plot_settings['y_range'][i]
                    
                        if i % 2 == 0:  # Even
                            x_vals = distr_meas_midpts_nm
                        else:  # Odd
                            x_vals = lognorm_diam_midpts_nm
                    
                        # Select every 100th row
                        y_vals = distributions[i][::every_n_distribution]
                        time_vals = time_bin_centers[::every_n_distribution]
                        
                        # Plot each distribution as a separate line
                        for time_idx, y_row in enumerate(y_vals):
                            time_color = cmap(norm(time_vals[time_idx])) # Color based on time
    
                            # Plot the line and store it
                            line, = ax.plot(x_vals, y_row, color=time_color, lw=1, alpha=0.7)
                            line_handles.append(line)  # Store line reference
                            
                        if i % 2 > 0: # Odd, show the D_g_statistics
                            if type_distr == incand_str:
                                stat_idx = {1: 0, 3: 1, 5: 2}[i]  # Map i to index
                                stat_type = {1: 'number', 3: 'mass (real)', 5: 'mass (calc)'}[i]
                                
                                D_g_mean_val = D_g_mean[stat_idx]
                                D_g_std_val = D_g_std[stat_idx]
                                D_g_med_val = D_g_med[stat_idx]
                                
                                Dg_stat_text = f'Mean Dg: {D_g_mean_val:.2f}\nStd Dg: {D_g_std_val:.2f}\nMedian Dg: {D_g_med_val:.2f}'
                                
                                Frac_beyond_mean_val = Frac_beyond_mean[stat_idx]
                                Frac_beyond_std_val = Frac_beyond_mean[stat_idx]
                                Frac_beyond_med_val = Frac_beyond_med[stat_idx]
                                
                                # Frac_beyond_stat_text = f'Mean {stat_type} frac out of diam range: {Frac_beyond_mean_val:.2f}\nStd {stat_type} frac out of diam range: {Frac_beyond_std_val:.2f}\nMedian {stat_type} frac out of diam range: {Frac_beyond_med_val:.2f}'
                                Frac_beyond_stat_text = f'Mean frac out of diam range: {Frac_beyond_mean_val:.2f}\nStd frac out of diam range: {Frac_beyond_std_val:.2f}\nMedian frac out of diam range: {Frac_beyond_med_val:.2f}'
                            else:
                                D_g_mean_val = D_g_mean
                                D_g_std_val = D_g_std
                                D_g_med_val = D_g_med
                                
                                Dg_stat_text = f'Mean Dg: {D_g_mean_val:.2f}\nStd Dg: {D_g_std_val:.2f}\nMedian Dg: {D_g_med_val:.2f}'
                                
                            # Plot mean (solid blue line) and std (light blue shading)
                            ax.axvline(D_g_mean_val, color='green', linestyle='-', label='Mean Dg')
                            ax.fill_betweenx(y_range, D_g_mean_val - D_g_std_val, D_g_mean_val + D_g_std_val, 
                                             color='blue', alpha=0.2, label='±1 Std Dev Dg')
    
                            # Plot median (magenta line)
                            ax.axvline(D_g_med_val, color='blue', linestyle='-', label='Median Dg')
                            # Add the legend in the upper left corner
                            ax.legend(loc='lower left')
                            
                            ax.text(0.01, 0.9, Dg_stat_text, transform=ax.transAxes, # transAxes means coordinates are relative to plot, not with plotted data.
                                    fontsize=fs, fontweight='bold', va='top', ha='left',
                                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                            
                            if type_distr == incand_str:
                                ax.text(0.01, 0.65, Frac_beyond_stat_text, transform=ax.transAxes, # transAxes means coordinates are relative to plot, not with plotted data.
                                        fontsize=fs, fontweight='bold', va='top', ha='left',
                                        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                                                
                        ax.set_xlim(x_range)
                        ax.set_ylim(y_range)  # Apply y-range by row
                        ax.set_xscale('log')
                        ax.tick_params(axis='both', which='major', labelsize=fs)
                        
                        # Add vertical dashed lines
                        ax.axvline(min_meas_diam, color='black', linestyle='dashed', linewidth=1.5, alpha=0.7)
                        ax.axvline(max_meas_diam, color='black', linestyle='dashed', linewidth=1.5, alpha=0.7)
                        
                        # **Add text in the upper left corner**
                        ax.text(0.01, 0.99, plot_labels[i], transform=ax.transAxes, # transAxes means coordinates are relative to plot, not with plotted data.
                                fontsize=fs, fontweight='bold', va='top', ha='left',
                                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                        
                        if i == 0:
                            ax.text(0.01, 0.9, plot_info_text, transform=ax.transAxes,
                                    fontsize=fs, fontweight='bold', va='top', ha='left',
                                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                    
                    # Add a colorbar
                    cbar = fig.colorbar(sm, ax=axs, orientation='vertical', fraction=0.02, pad=0.02)
                    cbar.set_label("Time Bin Centers", fontsize=fs)
                    cbar.ax.tick_params(labelsize=fs)

                    # Apply interactive cursors to all plotted lines
                    cursor = mplcursors.cursor(line_handles, multiple=True, hover=False)

                    def on_add(sel, x_vals=x_vals, y_vals=y_vals, time_vals=time_vals):
                        """ Callback function for cursor interaction. """
                        print("on_add event triggered!")
                        print(f"Selection index raw: {sel.index}")  # Debug output
                    
                        """ Cursor interaction callback to display time and data info. """
                        line = sel.artist
                        xdata, ydata = line.get_xdata(), line.get_ydata()
                        # Print the size of xdata and ydata
                        print(f"Size of xdata: {len(xdata)}")
                        print(f"Size of ydata: {len(ydata)}")
                        # print(f"X_data of the line object:\n{xdata}\nY_data of the line object:\n{ydata}")
                        mouse_x, mouse_y = sel.target
                        print(f"Mouse X: {mouse_x}, mouse Y: {mouse_y}")
                        
                        nearest_x_idx = np.argmin(np.abs(xdata - mouse_x))  # Find closest X index
                        print(f'Nearest size bin index: {nearest_x_idx}')
                        selected_x = xdata[nearest_x_idx]
                        selected_y = ydata[nearest_x_idx]
                        y_vals_col = y_vals[:, nearest_x_idx]  # Extract only the relevant size (diameter) column
                        
                        # Debugging the selected coordinates
                        print(f"Selected coordinates: X={selected_x:.2f}, Y={selected_y:.2f}")
                        
                        # Find closest Y index in y_vals
                        nearest_y_idx = np.nanargmin(np.abs(y_vals_col - selected_y)) # Search in the correct column
                        print(f"Size of y_vals: {len(y_vals)}\nNearest y index: {nearest_y_idx}")
                        selected_y_val = y_vals_col[nearest_y_idx]
                        print(f"Closest Y value from y_vals: {selected_y_val:.2f}")
                        
                        # Use the same index to get the corresponding time from time_vals
                        corresponding_time = time_vals[nearest_y_idx]
                        print(f"Corresponding time value: {corresponding_time:.2f}")
                        
                        # Get line color
                        line_color = line.get_color()  
                    
                        # Convert RGBA to a scalar value in [0, 1]
                        norm_time = None
                        for t in time_vals:
                            # print(f"Checking time {t}\n")
                            color_t = cmap(norm(t))  # Get RGBA color for each time
                            if np.allclose(mcolors.to_rgba(line_color), color_t, atol=1e-3):  # Compare colors
                                print(f"Choosing time {t}\n")
                                norm_time = t
                                break
                        
                        # Handle cases where color isn't found exactly
                        time_closest = norm_time if norm_time is not None else "Unknown"

                        sel.annotation.set_text(
                            f"Time based on color: {time_closest:.2f} s\n"
                            f"Time based on y val: {corresponding_time:.2f} s\n"
                            f"X: {selected_x:.2f} nm\n"
                            f"Selected Y: {selected_y:.2f}\n"
                            f"Y final: {selected_y_val:.2f}"
                        )
                        
                    cursor.connect("add", on_add)
                    # Save the figure as PNG with a filename based on the suptitle
                    png_filename = f"RF{j:02d} {subfolder} {channel} meas lognorm distr.png"
                    full_path = os.path.join(fig_output_path, png_filename)
                    plt.savefig(full_path, dpi=300)
                    # plt.close(fig)
                    plt.show()                    
 
def plot_N_per_time_interval(hdf5_folder, fig_output_path, ylims):
    channels = ['BHBL', 'SCLG']
    num_subplots_per_figure = 2
    parent_group_str = 'SizeMassDist_1s_Resolution'
    size_distr_group_str = 'SizeDistrPython_DontMatchIgor'
    fs = 16
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:               
                if parent_group_str in hdf:  # Check if groups exist
                    parent_group = hdf[parent_group_str]  # Access 'SizeMassDist_1s_Resolution'
                else:
                    print(f"Group '{parent_group_str}' not found in {hdf5_filepath_PBP}")
                    continue
                time_intervals = parent_group['Time_bin_centers'][:]
                # Ensure the size group exists, create if necessary
                hdf_size_group = parent_group.require_group(size_distr_group_str) # Access 'SizeDistrPython_DontMatchIgor'
                
                # Set up figure
                fig, axs = plt.subplots(2, 1, figsize=(20,12))
                axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
                
                # Set a main title for the figure
                fig.suptitle(f'RF{j:02d} {subfolder} N particles per time', fontsize=20, fontweight='bold')
  
                for i, channel in zip(range(num_subplots_per_figure), channels):
                    ax = axs[i]
                    numb_per_interval = hdf_size_group[f'{channel}_BCNumb'][:] if channel == 'BHBL' else hdf_size_group[f'{channel}_ScatNumb'][:]
                    
                    ax.plot(time_intervals, numb_per_interval.squeeze(), color='black')
                    ax.set_xlabel("Time Intervals")
                    ax.set_ylabel(f"N per interval")
                    ax.set_ylim(ylims)
                    ax.set_yscale('log')
                    
                    # Add channel name in upper-left corner as large text
                    ax.text(0.01, 0.95, channel, transform=ax.transAxes,
                            fontsize=fs, fontweight='bold', va='top', ha='left',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                    
                plt.tight_layout()
                # Save the figure as PNG with a filename based on the suptitle
                png_filename = f"RF{j:02d} {subfolder} N per time.png"
                full_path = os.path.join(fig_output_path, png_filename)
                plt.savefig(full_path, dpi=300)
                plt.show() 
                
def time_series_heat_map_numb_mass_distributions(hdf5_folder, hdf5_p3_filepath, takeoff_landing_excel_path, channels, time_resolution, ylim, numb_lim=[0, 2000], mass_lim=[0, 80], calc_limits = 'Off', log_scale = 'Off'):
    num_subplots_per_figure = 6
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            size_distr_group_name = 'SizeDistrPython_MatchIgor'
            lognorm_group_name = 'LognormDistrPython_MatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                if size_distr_group_name in hdf and lognorm_group_name in hdf:  # Check if groups exist
                    hdf_size_group = hdf[size_distr_group_name]  # Access 'SizeDistrPython'
                    hdf_lognorm_group = hdf[lognorm_group_name]
                else:
                    print(f"Group '{size_distr_group_name}' or '{lognorm_group_name}' not found in {hdf5_filepath_PBP}")
                    continue
                time_bin_edges = hdf_size_group['Time_bin_boundaries'][:]
                lognorm_size_bin_edges = hdf_lognorm_group['Lognorm_diam_bdr_nm'][:]
                
                for channel in channels:
                    meas_size_bin_edges = hdf_size_group[f'{channel}_BCMeasDiamBoundaries_nm'][:]
                    distributions = {
                        'meas_numb': hdf_size_group[f'{channel}_BCNumbDistr'][:],
                        'lognorm_numb': hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_cm3'][:],
                        'meas_mass_real': hdf_size_group[f'{channel}_BCMassDistr_realmass'][:],
                        'lognorm_mass_real': hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_ugm3'][:],
                        'meas_mass_calc': hdf_size_group[f'{channel}_BCMassDistr_calcmass'][:],
                        'lognorm_mass_calc': hdf_lognorm_group[f'{channel}_BCMass_calc_lognorm_distr_ugm3'][:],
                    }
            if not os.path.exists(hdf5_p3_filepath):
                 print(f"Skipping HDF5 file containing P3 data for various instruments as it is missing.")
                 continue       
            
            # Now I want to open flight hdf5 file and navigate to the correct group.
            with h5py.File(hdf5_p3_filepath, 'r') as p3_hdf:
                p3_group_name = 'RF03'
                if p3_group_name in p3_hdf:
                    p3_group = p3_hdf[p3_group_name]
                else: 
                    print(f"Group '{p3_group_name}' not found in {hdf5_p3_filepath}")
                    continue
                
                p3_supplemental_data = {
                    'gps_altitude_m': p3_group['GPS_Altitude_BENNETT'][:],
                    'cn10_cold_cm3': p3_group['CNgt10nm_ZIEMBA'][:],
                    'cn10_hot_cm3': p3_group['CNgt10nm_nonvol_ZIEMBA'][:],
                    'co_ppm': p3_group['CO_ppm_DISKIN'][:],
                    'co2_ppm': p3_group['CO2_ppm_DISKIN'][:],
                    'o3_ppbv': p3_group['O3_ppbv_DISKIN'][:],
                    'h20_ppmv': p3_group['H2O_DLH_DISKIN'][:],
                    'abs470_Mm': p3_group['Abs470_total_ZIEMBA'][:],
                    'abs532_Mm': p3_group['Abs532_total_ZIEMBA'][:],
                    'abs660_Mm': p3_group['Abs660_total_ZIEMBA'][:],
                    'ssa_amb_550nm': p3_group['SSA_amb_550nm_ZIEMBA'][:],
                    'ssa_dry_450nm': p3_group['SSA_dry_450nm_ZIEMBA'][:],
                    'ssa_dry_550nm': p3_group['SSA_dry_550nm_ZIEMBA'][:],
                    'ssa_dry_700nm': p3_group['SSA_dry_700nm_ZIEMBA'][:],
                    'inlet_flag': p3_group['InletFlag_LARGE_ZIEMBA'][:]
                    }
                    
            # Compute limits dynamically if enabled
            if calc_limits == 'On':
                numb_values = [distributions['meas_numb'], distributions['lognorm_numb']]
                mass_values = [distributions['meas_mass_real'], distributions['meas_mass_calc'], distributions['lognorm_mass_real'], distributions['lognorm_mass_calc']]
                
                numb_lim = [np.nanmin(numb_values), np.nanmax(numb_values)]
                mass_lim = [np.nanmin(mass_values), np.nanmax(mass_values)]

                if log_scale == 'On':
                    numb_lim[0] = max(numb_lim[0], 1e-4)
                    mass_lim[0] = max(mass_lim[0], 1e-6)

            # Define norm for colormaps based on log scale
            norm_numb = colors.LogNorm(vmin=numb_lim[0], vmax=numb_lim[1]) if log_scale == 'On' else None
            norm_mass = colors.LogNorm(vmin=mass_lim[0], vmax=mass_lim[1]) if log_scale == 'On' else None

            # Even axes have measured diameter values, odd axes have lognormal diameter values
            # Now prepare figure
            fig, axs = plt.subplots(4, 2, figsize=(30,18))
            axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
            
            # Set a main title for the figure
            fig.suptitle(f'{channel} measured and lognormal distributions ({time_resolution} Hz)', fontsize=20, fontweight='bold')
            
            # Keep track of one mesh per colorbar
            numb_mesh = None
            mass_mesh = None
            size_bin_edges_list = [meas_size_bin_edges, lognorm_size_bin_edges] * 3
            
            for i, (ax, (key, dist)) in enumerate(zip(axs, distributions.items())):
                norm = norm_numb if i < 2 else norm_mass
                vmin, vmax = (numb_lim if i < 2 else mass_lim)
                
                print(f"Panel {i}: {key}")
                print(f"  Time edges: {time_bin_edges.shape}, using {time_bin_edges[:-1].shape}")
                print(f"  Size edges: {size_bin_edges_list[i].shape}, using {size_bin_edges_list[i][:-1].shape}")
                print(f"  Distribution shape: {dist.shape}, Transposed: {dist.T.shape}")
   
                mesh = ax.pcolormesh(time_bin_edges[:-1], size_bin_edges_list[i][:-1], dist.T, shading='auto', cmap='turbo', norm=norm, vmin=vmin, vmax=vmax)
                ax.set_ylim(ylim)
                ax.set_xlabel("Time (seconds past midnight)")
                ax.set_ylabel("Diameter of BC core (nm)")

                if i < 2:
                    numb_mesh = mesh
                else:
                    mass_mesh = mesh

            # Create colorbars
            cbar_ax_numb = fig.add_axes([0.92, 0.68, 0.02, 0.22])  # Colorbar for number (top 2 panels)
            cbar_ax_mass = fig.add_axes([0.92, 0.12, 0.02, 0.48])  # Colorbar for mass (bottom 4 panels)
            
            fmt = ticker.LogFormatter() if log_scale == 'On' else None
            
            cbar_numb = fig.colorbar(numb_mesh, cax=cbar_ax_numb, label="dN/dlogDp (cm$^{-3}$)", format=fmt)
            cbar_mass = fig.colorbar(mass_mesh, cax=cbar_ax_mass, label="dM/dlogDp ($\mu$g m$^{-3}$)", format=fmt)

            if log_scale == 'On':
                cbar_numb.ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=10))
                cbar_mass.ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=10))

            plt.show()
            
def time_series_heat_map_numb_mass_distributions_p3_data(hdf5_folder, hdf5_p3_filepath, channels, time_resolution, ylim, 
                                                         numb_lim=[0, 2000], mass_lim=[0, 80], type_distr = 'Incand', 
                                                         excel_path = None, excel_sheet = None,
                                                         match_igor = 'Off', calc_limits = 'Off', log_scale = 'Off'):
    num_subplots_per_figure = 8
    # Loop through all subfolders in root_folder
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            size_distr_group_name = 'SizeDistrPython_MatchIgor'
            lognorm_group_name = 'LognormDistrPython_MatchIgor'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                if size_distr_group_name in hdf and lognorm_group_name in hdf:  # Check if groups exist
                    hdf_size_group = hdf[size_distr_group_name]  # Access 'SizeDistrPython'
                    hdf_lognorm_group = hdf[lognorm_group_name]
                else:
                    print(f"Group '{size_distr_group_name}' or '{lognorm_group_name}' not found in {hdf5_filepath_PBP}")
                    continue
                time_bin_edges = hdf_size_group['Time_bin_boundaries'][:]
                lognorm_size_bin_edges = hdf_lognorm_group['Lognorm_diam_bdr_nm'][:]
                
                for channel in channels:
                    meas_size_bin_edges = hdf_size_group[f'{channel}_BCMeasDiamBoundaries_nm'][:]
                    distributions = {
                        'meas_numb': hdf_size_group[f'{channel}_BCNumbDistr'][:],
                        'lognorm_numb': hdf_lognorm_group[f'{channel}_BCNumb_lognorm_distr_cm3'][:],
                        'meas_mass_real': hdf_size_group[f'{channel}_BCMassDistr_realmass'][:],
                        'lognorm_mass_real': hdf_lognorm_group[f'{channel}_BCMass_real_lognorm_distr_ugm3'][:],
                    }
            if not os.path.exists(hdf5_p3_filepath):
                 print("Skipping HDF5 file containing P3 data for various instruments as it is missing.")
                 continue       
            
            # Now I want to open flight hdf5 file and navigate to the correct group.
            with h5py.File(hdf5_p3_filepath, 'r') as p3_hdf:
                # p3_group_name = f'RF{j:02d}'
                p3_group_name = 'RF03'
                if p3_group_name in p3_hdf:
                    p3_group = p3_hdf[p3_group_name]
                else: 
                    print(f"Group '{p3_group_name}' not found in {hdf5_p3_filepath}")
                    continue
                
                p3_supplemental_data = {
                    'time_start': p3_group['Time_Start'][:],
                    'gps_altitude_m': p3_group['GPS_Altitude_BENNETT'][:],
                    'cn10_cold_cm3': p3_group['CNgt10nm_ZIEMBA'][:],
                    'cn10_hot_cm3': p3_group['CNgt10nm_nonvol_ZIEMBA'][:],
                    'co_ppb': 1000*p3_group['CO_ppm_DISKIN'][:],
                    'co2_ppb': 1000*p3_group['CO2_ppm_DISKIN'][:],
                    'o3_ppbv': p3_group['O3_ppbv_DISKIN'][:],
                    'h2o_ppmv': p3_group['H2O_DLH_DISKIN'][:],
                    'abs470_Mm': p3_group['Abs470_total_ZIEMBA'][:],
                    'abs532_Mm': p3_group['Abs532_total_ZIEMBA'][:],
                    'abs660_Mm': p3_group['Abs660_total_ZIEMBA'][:],
                    'ssa_amb_550nm': p3_group['SSA_amb_550nm_ZIEMBA'][:],
                    'ssa_dry_450nm': p3_group['SSA_dry_450nm_ZIEMBA'][:],
                    'ssa_dry_550nm': p3_group['SSA_dry_550nm_ZIEMBA'][:],
                    'ssa_dry_700nm': p3_group['SSA_dry_700nm_ZIEMBA'][:],
                    'inlet_flag': p3_group['InletFlag_LARGE_ZIEMBA'][:]
                    }
                    
            # Compute limits dynamically if enabled
            if calc_limits == 'On':
                numb_values = [distributions['meas_numb'], distributions['lognorm_numb']]
                mass_values = [distributions['meas_mass_real'], distributions['meas_mass_calc'], distributions['lognorm_mass_real'], distributions['lognorm_mass_calc']]
                
                numb_lim = [np.nanmin(numb_values), np.nanmax(numb_values)]
                mass_lim = [np.nanmin(mass_values), np.nanmax(mass_values)]

                if log_scale == 'On':
                    numb_lim[0] = max(numb_lim[0], 1e-4)
                    mass_lim[0] = max(mass_lim[0], 1e-6)

            # Define norm for colormaps based on log scale
            norm_numb = colors.LogNorm(vmin=numb_lim[0], vmax=numb_lim[1]) if log_scale == 'On' else None
            norm_mass = colors.LogNorm(vmin=mass_lim[0], vmax=mass_lim[1]) if log_scale == 'On' else None

            # Even axes have measured diameter values, odd axes have lognormal diameter values
            # Now prepare figure
            fig, axs = plt.subplots(4, 2, figsize=(30,18))
            axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
            
            # Set a main title for the figure
            fig.suptitle(f'{channel} measured and lognormal distributions ({time_resolution} Hz)', fontsize=20, fontweight='bold')
            
            # Keep track of one mesh per colorbar
            numb_mesh = None
            mass_mesh = None
            size_bin_edges_list = [meas_size_bin_edges, lognorm_size_bin_edges] * 2
            
            titles = [
                "Measured BC number distribution", "Lognormal BC number distribution",
                "Measured BC mass distribution (real)", "Lognormal BC mass distribution (real)",
                "Absorption", "CN greater than 10 nm",
                "CO, CO2, H2O", "SSA"
            ]
            
            for i, (ax, (key, dist)) in enumerate(zip(axs[:4], distributions.items())):
                norm = norm_numb if i < 2 else norm_mass
                vmin, vmax = (numb_lim if i < 2 else mass_lim)
                
                print(f"Panel {i}: {key}")
                print(f"  Time edges: {time_bin_edges.shape}, using {time_bin_edges[:-1].shape}")
                print(f"  Size edges: {size_bin_edges_list[i].shape}, using {size_bin_edges_list[i][:-1].shape}")
                print(f"  Distribution shape: {dist.shape}, Transposed: {dist.T.shape}")
   
                mesh = ax.pcolormesh(time_bin_edges[:-1], size_bin_edges_list[i][:-1], dist.T, shading='auto', cmap='turbo', norm=norm, vmin=vmin, vmax=vmax)
                ax.set_title(titles[i], fontsize=14)
                ax.set_ylim(ylim)
                ax.set_xlabel("Time (seconds past midnight)")
                ax.set_ylabel("Diameter of BC core (nm)")
                
                if i < 2:
                    numb_mesh = mesh
                else:
                    mass_mesh = mesh
                
                ax2 = ax.twinx()
                ax2.plot(p3_supplemental_data['time_start'], p3_supplemental_data['gps_altitude_m'], color='red', linewidth=2)
                ax2.set_ylabel("Altitude (m)", color='red')
                ax2.tick_params(axis='y', colors='red')

            # Create colorbars
            cbar_ax_numb = fig.add_axes([0.92, 0.68, 0.02, 0.22])  # Colorbar for number (top 2 panels)
            cbar_ax_mass = fig.add_axes([0.92, 0.12, 0.02, 0.48])  # Colorbar for mass (bottom 4 panels)
            
            fmt = ticker.LogFormatter() if log_scale == 'On' else None
            
            cbar_numb = fig.colorbar(numb_mesh, cax=cbar_ax_numb, label="dN/dlogDp (cm$^{-3}$)", format=fmt)
            cbar_mass = fig.colorbar(mass_mesh, cax=cbar_ax_mass, label="dM/dlogDp ($\mu$g m$^{-3}$)", format=fmt)

            if log_scale == 'On':
                cbar_numb.ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=10))
                cbar_mass.ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=10))
                
            axs[4].plot(p3_supplemental_data['time_start'], p3_supplemental_data['abs470_Mm'], label='470 nm')
            axs[4].plot(p3_supplemental_data['time_start'], p3_supplemental_data['abs532_Mm'], label='532 nm')
            axs[4].plot(p3_supplemental_data['time_start'], p3_supplemental_data['abs660_Mm'], label='660 nm')
            axs[4].set_title(titles[4])
            axs[4].legend()
            axs[4].set_ylabel("Absorption (Mm⁻¹)")

            axs[5].plot(p3_supplemental_data['time_start'], p3_supplemental_data['cn10_cold_cm3'], label='CNgt10_cold')
            axs[5].plot(p3_supplemental_data['time_start'], p3_supplemental_data['cn10_hot_cm3'], label='CNgt10_hot')
            axs[5].set_title(titles[5])
            axs[5].legend()
            axs[5].set_ylabel("CN >10 nm (cm⁻³)")

            axs[6].plot(p3_supplemental_data['time_start'], p3_supplemental_data['co_ppb'], label='CO (ppb)')
            axs[6].plot(p3_supplemental_data['time_start'], p3_supplemental_data['co2_ppb'], label='CO₂ (ppb)')
            ax6_2 = axs[6].twinx()
            ax6_2.plot(p3_supplemental_data['time_start'], p3_supplemental_data['h2o_ppmv'], color='blue', label='H₂O (ppm)')
            axs[6].set_title(titles[6])
            axs[6].legend()

            axs[7].plot(p3_supplemental_data['time_start'], p3_supplemental_data['ssa_amb_550nm'], label='SSA Amb 550nm')
            axs[7].plot(p3_supplemental_data['time_start'], p3_supplemental_data['ssa_dry_450nm'], label='SSA Dry 450nm')
            axs[7].plot(p3_supplemental_data['time_start'], p3_supplemental_data['ssa_dry_550nm'], label='SSA Dry 550nm')
            axs[7].plot(p3_supplemental_data['time_start'], p3_supplemental_data['ssa_dry_700nm'], label='SSA Dry 700nm')
            axs[7].set_title(titles[7])
            axs[7].legend()

            plt.show()
                        
def inspecting_scatt_diams_pkhts(hdf5_folder, excel_path=None, excel_sheet=None):
    incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    bit_value_this_channel = 1 # Bit value for SCHG
    scat_dict = {'Original': None, 'Original_TkLnd': None, 'SCLG_btwn_210_308': None, 'SCLG_btwn_210_308_TkLnd': None, 'SCHG_saturated': None, 'SCHG_saturated_TkLnd': None}
    axes_lims = [120, 520]
    x_line = np.linspace(axes_lims[0],axes_lims[1],100)
    y_line = x_line
    
    # Get take off and landing time
    takeoff_landing_info = retrieve_takeoff_landing_info(excel_path, excel_sheet)
    
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        takeoff_landing_dict = return_flight_info_dict(takeoff_landing_info, subfolder)
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 files.")
                continue
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                time_stamps = hdf['TimeStamp_EachParticle'][:]
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                classifications_detect_cut = hdf['ClassificationDetectCut_Spyd'][:]
                passed_mask = ((classifications & bit_value_this_channel) > 0) & ~((classifications_detect_cut & incand_sum) > 0)
                
                # Create a DataFrame for the original dataset
                data_dict = {
                    'Time_stamp': time_stamps,
                    'SCHG_FitPeakHt': hdf['SCHG_FitPeakHt'][:],
                    'SCHG_saturated': hdf['SCHG_saturated'][:],
                    'SCHG_OptDiam': hdf['SCHG_OptDiam'][:],
                    'SCLG_FitPeakHt': hdf['SCLG_FitPeakHt'][:],
                    'SCLG_saturated': hdf['SCLG_saturated'][:],
                    'SCLG_OptDiam': hdf['SCLG_OptDiam'][:],
                    'SHSL_OptDiam': hdf['SHSL_OptDiam'][:],
                    'SHSL_saturated': hdf['SHSL_saturated'][:]
                }
                
                df_original = pd.DataFrame(data_dict)
                
                df_original = df_original[passed_mask]
                time_mask = (
                    (df_original['Time_stamp'] > takeoff_landing_dict.get('Takeoff_Time_SPM', float('inf'))) &
                    (df_original['Time_stamp'] < takeoff_landing_dict.get('Landing_Time_SPM', float('-inf')))
                )
                
                scat_dict['Original'] = df_original               
                # Create SCLG_btwn_210_308 dataframe
                scat_dict['SCLG_btwn_210_308'] = df_original[
                    (df_original['SCLG_OptDiam'] >= 210) & (df_original['SCLG_OptDiam'] <= 308)
                ]              
                # Create SCHG_saturated dataframe
                scat_dict['SCHG_saturated'] = df_original[df_original['SCHG_saturated'] == 1]
                
                scat_dict['Original_TkLnd'] = df_original[time_mask]
                
                # Create SCLG_btwn_210_308 dataframe
                scat_dict['SCLG_btwn_210_308_TkLnd'] = df_original[
                    (df_original['SCLG_OptDiam'] >= 210) & (df_original['SCLG_OptDiam'] <= 308) & time_mask
                ]
                
                # Create SCHG_saturated dataframe
                scat_dict['SCHG_saturated_TkLnd'] = df_original[
                    (df_original['SCHG_saturated'] == 1) & time_mask
                    ]
                
            fig, axs = plt.subplots(3,2, figsize=(10,12), sharex=True)
            axs = axs.flatten()  # Flatten the 2D array of axes to make indexing easier
            
            for i, (key, df) in enumerate(scat_dict.items()):
                if df is not None and not df.empty:  # Check if DataFrame exists and is not empty
                    y_vals = df['SCLG_OptDiam']
                    x_vals = df['SCHG_OptDiam']
                    saturated = df['SCHG_saturated']
        
                    # Map 0 -> red, 1 -> blue
                    colors = ['red' if sat == 0 else 'blue' for sat in saturated]
                
                    axs[i].scatter(x_vals, y_vals, c=colors, s=2)  # Scatter plot
                    axs[i].plot(x_line,y_line, linestyle='--', color='black')
                    axs[i].axvline(216.1988, linestyle='--', color='black')  # Vertical line at 216.1988 nm
                    axs[i].set_title(f'{key} Scatter Plot')
                    axs[i].set_ylabel('SCLG_OptDiam')
                    axs[i].set_xlabel('SCHG_OptDiam')
                    axs[i].set_ylim(axes_lims)
                    axs[i].set_xlim(axes_lims)
        
            # Create legend handles for color representation
            red_patch = mpatches.Patch(color='red', label='SCHG channel not saturated')
            blue_patch = mpatches.Patch(color='blue', label='SCHG channel saturated')
        
            # Add legend to the last subplot (or change to a common location)
            axs[-1].legend(handles=[red_patch, blue_patch], loc='lower right', fontsize=10)   
            
            plt.tight_layout()
            plt.show()
            return scat_dict
        
def inspecting_incand_diams_pkhts(hdf5_folder, excel_path=None, excel_sheet=None):
     bit_value_this_channel = 2 # Bit value for BBHG
     incand_dict = {'Original': None, 'Original_TkLnd': None, 'BBHG_saturated': None, 'BBHG_saturated_TkLnd': None}
     axes_lims = [75, 520]
     x_line = np.linspace(axes_lims[0],axes_lims[1],100)
     y_line = x_line
     
     # Get take off and landing time
     takeoff_landing_info = retrieve_takeoff_landing_info(excel_path, excel_sheet)
     
     for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
         subfolder_path = os.path.join(hdf5_folder, subfolder) 
         
         takeoff_landing_dict = return_flight_info_dict(takeoff_landing_info, subfolder)
         
         # Check if it's a folder and the name is a date (e.g., "20240528")
         if os.path.isdir(subfolder_path) and subfolder.isdigit():
             
             hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
             hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
             
             if not os.path.exists(hdf5_filepath_PBP):
                 print(f"Skipping {subfolder}, missing HDF5 files.")
                 continue
             
             with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                 time_stamps = hdf['TimeStamp_EachParticle'][:]
                 classifications = hdf['ClassificationMinCut_Spyd'][:]
                 passed_mask = (classifications & bit_value_this_channel) > 0
                 
                 # Create a DataFrame for the original dataset
                 data_dict = {
                     'Time_stamp': time_stamps,
                     'BBHG_FitPeakHt': hdf['BBHG_FitPeakHt'][:],
                     'BBHG_saturated': hdf['BBHG_saturated'][:],
                     'BBHG_BCdiam': hdf['BBHG_BCdiam'][:],
                     'BBLG_FitPeakHt': hdf['BBLG_FitPeakHt'][:],
                     'BBLG_saturated': hdf['BBLG_saturated'][:],
                     'BBLG_BCdiam': hdf['BBLG_BCdiam'][:],
                     'BHBL_BCdiam': hdf['BHBL_BCdiam'][:],
                     'BHBL_saturated': hdf['BHBL_saturated'][:]
                 }
                 
                 df_original = pd.DataFrame(data_dict)
                 
                 df_original = df_original[passed_mask]
                 
                 time_mask = (
                    (df_original['Time_stamp'] > takeoff_landing_dict.get('Takeoff_Time_SPM', float('inf'))) &
                    (df_original['Time_stamp'] < takeoff_landing_dict.get('Landing_Time_SPM', float('-inf')))
                )
                 
                 incand_dict['Original'] = df_original                 
                 incand_dict['BBHG_saturated'] = df_original[df_original['BBHG_saturated'] == 1]
                 
                 incand_dict['Original_TkLnd'] = df_original[time_mask]                 
                 incand_dict['BBHG_saturated_TkLnd'] = incand_dict['BBHG_saturated_TkLnd'] = df_original[(df_original['BBHG_saturated'] == 1) & time_mask]

                 
             fig, axs = plt.subplots(2,2, figsize=(10,10), sharex=True)
             axs = axs.flatten()
             
             for i, (key, df) in enumerate(incand_dict.items()):
                 if df is not None and not df.empty:  # Check if DataFrame exists and is not empty
                        y_vals = df['BBLG_BCdiam']
                        x_vals = df['BBHG_BCdiam']
                        saturated = df['BBHG_saturated']
            
                        # Map 0 -> red, 1 -> blue
                        colors = ['red' if sat == 0 else 'blue' for sat in saturated]
                    
                        axs[i].scatter(x_vals, y_vals, c=colors, s=2)  # Scatter plot
                        axs[i].plot(x_line,y_line, linestyle='--', color='black')
                        axs[i].axvline(216.13, linestyle='--', color='black')  # Vertical line at 216.13 nm
                        axs[i].set_title(f'{key} Scatter Plot')
                        axs[i].set_ylabel('BBLG_BCdiam')
                        axs[i].set_xlabel('BBHG_BCdiam')
                        axs[i].set_ylim(axes_lims)
                        axs[i].set_xlim(axes_lims)
         
             # Create legend handles for color representation
             red_patch = mpatches.Patch(color='red', label='BBHG channel not saturated')
             blue_patch = mpatches.Patch(color='blue', label='BBHG channel saturated')
         
             # Add legend to the last subplot (or change to a common location)
             axs[-1].legend(handles=[red_patch, blue_patch], loc='lower right', fontsize=10)   
             
             plt.tight_layout()
             plt.show() 
             return incand_dict              
                    
def compare_igor_python_diams(hdf5_folder, channel_info, figure_save_folder):
    parent_group = 'Python_Calculated_Mass_Diams'
    sz = 15 # marker size
    fs = 20   # font size for title
    fs2 = 12  # font size for labels
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder)
        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 files.")
            continue
        
        fig, ax = plt.subplots(2, 4, figsize=(16,8), sharex=True, sharey=True)
        fig.suptitle(f'RF{j:02d} - {subfolder}', fontweight='bold',fontsize=fs)
        ax = ax.flatten()
        
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
             for i, (channel, info) in enumerate(channel_info.items()):
                 try:
                     if info['type'] == 'Incand':
                         old_vals = hdf[f'{channel}_BCdiam'][:]
                         new_vals = hdf[parent_group][f'{channel}_BCdiam'][:]
                         x_label = 'Igor BC diam [nm]'
                         y_label = 'Python BC diam [nm]'
                    
                     elif info['type'] == 'Scatt':
                        old_vals = hdf[f'{channel}_OptDiam'][:]
                        new_vals = hdf[parent_group][f'{channel}_OptDiam'][:]
                        x_label = 'Igor opt diam [nm]'
                        y_label = 'Python opt diam [nm]'
                     else:
                        continue # skip unknown types
                        
                     # Drop NaNs
                     mask = np.isfinite(old_vals) & np.isfinite(new_vals)
                     old_vals = old_vals[mask]
                     new_vals = new_vals[mask]
                     n_points = len(old_vals)  # or len(new_vals), they are equal here
                     
                         
                     # Scatter plot
                     ax[i].scatter(old_vals, new_vals, s=sz, color='blue', alpha=0.5)
                     
                     # Best fit line
                     if len(old_vals) > 1:
                        slope, intercept, r_value, _, _ = linregress(old_vals, new_vals)
                        x_line = np.linspace(min(old_vals), max(old_vals), 100)
                        y_fit = slope * x_line + intercept
                        ax[i].plot(x_line, y_fit, color='blue', lw=2, label='Best fit')

                        # 1:1 line
                        ax[i].plot(x_line, x_line, '--', color='black', lw=1, label='1:1')
                        
                        # Add text with fit stats
                        ax[i].text(
                            0.05, 0.95,
                            f'y = {slope:.2f}x + {intercept:.1f}\nR² = {r_value**2:.3f}\nN = {n_points}',
                            transform=ax[i].transAxes,
                            fontsize=10,
                            verticalalignment='top',
                            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3')
                        )
                     
                     ax[i].set_title(channel, fontsize=fs2)
                     ax[i].set_xlabel(x_label, fontsize=fs2)
                     ax[i].set_ylabel(y_label, fontsize=fs2)
                     
                 except KeyError as e:
                    ax[i].text(0.5, 0.5, 'Data Missing', ha='center', va='center')
                    print(f"Missing dataset for channel {channel} in {subfolder}: {e}")
                    
        # Hide any unused axes (since I'm only plotting 7 channels)
        for k in range(len(channel_info), 8):
            fig.delaxes(ax[k])

        plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave room for suptitle
        
        os.makedirs(figure_save_folder, exist_ok=True)  # Ensure folder exists
        save_path = os.path.join(figure_save_folder, f'RF{j:02d}_{subfolder}_diam_comparison.png')
        plt.savefig(save_path, dpi=300)

        plt.show()
        