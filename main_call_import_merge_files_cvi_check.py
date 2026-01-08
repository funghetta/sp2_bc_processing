# -*- coding: utf-8 -*-
"""
Created on Fri Feb 28 14:05:21 2025

@author: eedward5

Main call functions for creating Merged_LWC hdf5 file
"""

import os
import numpy as np
from import_ICARTT import load_ICARTT_data
from Export_HDF5_groups_to_individual_sheets_in_Excel import print_hdf5_to_excel
from Extract_contents_of_HDF5_file_to_dataframe import extract_hdf5_datasets_as_dataframe
from Merge_two_dictionaries_with_one_or_more_keys import merge_dictionaries_all_keys
from Print_datasets_and_sizes_of_HDF5_group import print_group_datasets
import pandas as pd
import matplotlib.pyplot as plt

os.chdir(r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU SP2 Processing')
from A_open_hdf5_return_dict import open_hdf5_return_dict
from B_Plot_BC_mass_DLH_H2O_time_series import plot_BC_mass_DLH_time_ser
from C_cross_correlate_time_lag import cross_correlate_time_lag
from D_convert_time_to_SPM import seconds_since_1904, convert_time_to_SPM
from F_Merge_dictionaries_create_HDF5_files import merge_dictionaries, create_hdf5_file
from G_Plot_LWC_InletFlag_Scat_CN_BC import time_series_cloud_aerosol_data, print_HDF5_datasets
from H_Open_DAQ_text_files import open_DAQ_files
from I_Merge_DAQ_data_HDF5_file import merge_hdf5_daq_data
from J_Create_icing_flag_add_to_HDF5 import create_icing_flag
from K_Save_interactive_figure import save_figure_with_annotations, reload_saved_pkl_file, simple_open_pkl_figure, save_figure_png_pkl
from L_create_icing_flag_add_to_hdf5_file import create_icing_flag
from M_Create_time_series_with_without_icing_flag import two_column_time_series
from O_Divide_CVI_Isokinetic_data import split_hdf5_by_rows, plot_hdf5_flagged_data
from P_Export_HDF5_files_as_CSV import export_hdf5_to_csv
from Q_Shift_BC_mass_based_on_time_delay_isokinetic_CVI import shift_bc_mass, plot_hdf5_shifted_data
from R_Apply_icing_flag_to_BCmass import apply_icing_mask_to_BC, plot_hdf5_icing_mask
from S_Print_instances_with_CVI_periods_less_than_10s import find_short_sequences, find_short_sequences_from_dict
from U_Update_HDF5_with_Excel_Column_Inlet_Flag import update_hdf5_with_excel

# %% Import Merge files for other campaign data
# These do not include the cloud probe data. Need to handle merge files differently to get these to be included with the rest of the campaign data.
# Import Merge file data
rfs = np.arange(1,21)
icartt_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Merges_MetNav_Diskin_CN_Abs_CVIFlag'  # Change this to the path of your ICARTT files
merge_data, merge_varnames = load_ICARTT_data(icartt_folder, rfs)

# %% Open mege files for aerosol properties and cloud probe data that couldn't make it into the merge file due to file name issues.
# I want to open up the first merge file that has RH/H2O vapor information, FCDP info, 2DS info (both from the Hawkeye), InletFlag, and particle number concentration information.
# My goal is to confirm some calculations and compare values for:
    # Calculate number of particles in a bin from the size distribution information and then determine the mass of water in that bin. Compare to the already-provided bin to see if the numbers are the same.
    # Calculate LWC for the 2DS, then the FCDP. Compare to the IWC provided for the 2DS as well as the LWC provided for the FCDP.
    # Then I want to combine the FCDP and 2DS. I will use the FCDP up to 50 um, which should allow me to just use the total LWC product. And then I will need to calculate the LWC/IWC from the 2DS from 55 um up to the last bin
    
# Unfortunately the 2DS data did not have the proper file name and could not be merged with the other variables. So I will need to import both and then put them together myself.
icartt_lwc_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Merges_MetNav_DISKIN_FCDPNevzerov_CN_Scat_CVI_BC'
icartt_2ds_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Lawson_Hawkeye2DS10_F2DS10H'
rfs = np.arange(1,21)

merge_lwc_data, merge_lwc_varnames = load_ICARTT_data(icartt_lwc_folder, rfs)
merge_2ds_data, merge_2ds_varnames = load_ICARTT_data(icartt_2ds_folder, rfs)

# %% Reorder cloud probe keys
# Merge 2DS data is going to come back with the keys out of order because in the file folder, the F2DS10H for 20240808 is listed first.
# I will also need to loop through and change the 'RF' number for each flight after switching the keys of the dictionary around.

desired_order = [
    'ARCSIX-Hawk2DS10_P3B_20240528102306_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240530103433_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240531114725_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240603101339_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240605104629_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240606104750_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240607125300_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240610104958_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240611104059_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240613104422_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240725103239_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240729105646_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240730105240_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240801105153_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240802105353_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240807105043_RA.ict',
    'ARCSIX-F2DS10H_P3B_20240808105139_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240809105449_RA.ict', 
    'ARCSIX-Hawk2DS10_P3B_20240815104831_RA.ict'
    ]

reordered_2ds_data = {key: merge_2ds_data[key] for key in desired_order}

for i, key in enumerate(reordered_2ds_data.keys(), start=1):
    reordered_2ds_data[key]['RF'] = i
    
# After creating this new dictionary I can delete the original one to save space/memory in python.

# %% Merge LWC and 2Ds dataframes
# I want to combine the two dataframes so that they are synced in time.
# I then want to save the merged dictionaries as an HDF5 file. 
# I will make the new dictionary have keys corresponding to the RF.

merged_lwc_2ds = merge_dictionaries(merge_lwc_data, reordered_2ds_data)

# %% I want to import the InletFlag and then send it to an Excel file where each new sheet is a separate flight.    

# Import Merge file data
rfs = np.arange(1,21)
icartt_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Updated_CVI_Flag'  # Change this to the path of your ICARTT files
inletflag_data, inletflag_varnames = load_ICARTT_data(icartt_folder, rfs) 

# I want to rename the keys because they are too long.

inletflag_data_new = {f"RF{str(v['RF']).zfill(2)}": v for k, v in inletflag_data.items()}

# %% Send this dict to determine the short sequences. April 30, 2025. Just want to use dictionary of CVI flag and not merge it with all the other instrument data.
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\CVI Troubleshooting\Isokinetic_CVI_periods_less_than_20s_after_20250429_Michael_second_fix.xlsx"
max_length = 20
inlet_flag_name = 'InletFlag_LARGE'

find_short_sequences_from_dict(inletflag_data_new, excel_filepath, max_length, inlet_flag_name)
# %% Need to merge InletFlag files with Merged_LWC_2DS data in order to eventually make the hdf5 file.

merged_lwc_2ds_inlet = merge_dictionaries_all_keys(merged_lwc_2ds, inletflag_data_new, 'Time_Start', 'Time_Mid', how='left')

# %% I want to quickly make a dataframe that has time_start, InletFlag_LARGE_ZIEMBA, time_Mid, InletFlag_LARGE

columns_to_extract = ["Time_Start", "InletFlag_LARGE_ZIEMBA", "Time_Mid", "InletFlag_LARGE"]

small_inlet_df_rf02 = merged_lwc_2ds_inlet['RF02']['data'] [columns_to_extract]

# %% Create HDF file of LWC and 2DS dataframes and now the Inlet data that is merged with it as well.
# Now I want to create HDF5 files from the merged_lwc_2ds dictionary.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'

create_hdf5_file(hdf5_filepath, merged_lwc_2ds_inlet)

# %% Print out if InletFlag_LARGE is ever any value except 1, 0, or NaN.

import h5py
import numpy as np

def check_inlet_flag_values(hdf5_filepath):
    with h5py.File(hdf5_filepath, 'r') as hdf:
        for group_name in hdf.keys():  # Loop through all groups
            group = hdf[group_name]

            if 'InletFlag_LARGE' in group and 'Time_Start' in group:
                inlet_flag = group['InletFlag_LARGE'][:]
                time_start = group['Time_Start'][:]

                # Find indices where the values are not 0, 1, or NaN
                invalid_indices = np.where(~np.isin(inlet_flag, [0, 1]) & ~np.isnan(inlet_flag))[0]

                if invalid_indices.size > 0:
                    print(f"Group: {group_name}")
                    for idx in invalid_indices:
                        print(f"  Invalid value at row {idx}, Time_Start: {time_start[idx]}, Value: {inlet_flag[idx]}")


hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'
check_inlet_flag_values(hdf5_filepath)

# Yes, so group 13 and 19 have values of -9999.
# On Feb 28, 2025 group 11, 13, 16, and 18 and 20 have values of -9999 (maybe more! console won't show everything)

# %% I need to make a new dataset in the HDF5 file where the -9999 values are replaced with NaN.

import h5py
import numpy as np

def replace_negative_9999(hdf5_filepath):
    with h5py.File(hdf5_filepath, 'r+') as hdf:  # Open in read/write mode
        for group_name in hdf.keys():  # Loop through all groups
            group = hdf[group_name]

            if 'InletFlag_LARGE' in group:
                # Read the dataset
                inlet_flag = group['InletFlag_LARGE'][:]

                # Replace -9999 with NaN
                inlet_flag_cleaned = np.where(inlet_flag == -9999, np.nan, inlet_flag)

                # Check if dataset already exists, delete if necessary
                if 'InletFlag_LARGE_Rmv9999' in group:
                    del group['InletFlag_LARGE_Rmv9999']

                # Create the new dataset with the cleaned data
                group.create_dataset('InletFlag_LARGE_Rmv9999', data=inlet_flag_cleaned, dtype='f8')

                print(f"Created InletFlag_LARGE_Rmv9999 in group: {group_name}")

# Example usage
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'
replace_negative_9999(hdf5_filepath)

# %% Now check for any values other than 1, 0, or NaN in the InletFlag_LARGE_Rmv9999

def check_inlet_flag_values(hdf5_filepath):
    with h5py.File(hdf5_filepath, 'r') as hdf:
        for group_name in hdf.keys():  # Loop through all groups
            group = hdf[group_name]

            if 'InletFlag_LARGE' in group and 'Time_Start' in group:
                inlet_flag = group['InletFlag_LARGE_Rmv9999'][:]
                time_start = group['Time_Start'][:]

                # Find indices where the values are not 0, 1, or NaN
                invalid_indices = np.where(~np.isin(inlet_flag, [0, 1]) & ~np.isnan(inlet_flag))[0]

                if invalid_indices.size > 0:
                    print(f"Group: {group_name}")
                    for idx in invalid_indices:
                        print(f"  Invalid value at row {idx}, Time_Start: {time_start[idx]}, Value: {inlet_flag[idx]}")


hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'
check_inlet_flag_values(hdf5_filepath)

# Nothing printed out so we have removed all values other than 1, 0, or NaN.

# %% Now I want to print out a word file that has periods where both 1s and 0s occur at less than 10 seconds in a row.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\CVI Troubleshooting\Isokinetic_CVI_periods_less_than_20s_after_Michael_fixed.xlsx'
max_length = 20
inlet_flag_name = 'InletFlag_LARGE_Rmv9999'

find_short_sequences(hdf5_filepath, excel_filepath, max_length, inlet_flag_name)

# %% Now I want to print out the contents of the InletFlag_LARGE (adjusted by Michael) in the HDF5 file to an excel spreadsheet.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet_Adjusted20240225.h5'
output_excel = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\CVI Troubleshooting\InletFlag_LARGE_CVI_Issues_After_Michael_Adjusted.xlsx'

print_hdf5_to_excel(hdf5_filepath, output_excel)
