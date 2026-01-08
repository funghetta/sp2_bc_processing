# -*- coding: utf-8 -*-
"""
Created on Mon Apr 28 12:33:18 2025

@author: eedward5

On April 28, 2025 I moved the call for these functions to a new script. 
I was calling these functions to produce the inlet icing information and information about odd flags in the CVI data.
The functions called in the file 'main_call_functions_for_SP2_data_processing.py' will be filtered to only include the steps that take information from PBP files and turn it
into the .nc files for the isokinetic and CVI inlets.

Here is the header I wrote back when first making the file containing these funciton calls. I am leaving it here in case I would
ever want to read that again.

Step by step code for reading in SP2 and Merge data

1. Write a function that accepts the date of a research flight of interest as YYYYMMDD.
    This function then goes to the Exported Data folder of that date and brings in the HDF5 files for that flight.
    I will need to convert the datetime data from its exported format to a datetime format again.
    It also goes to the Merge File folder and gets the merge file for that date.
    
    Ensure that all TimeCheck values are 1. If not, go investigate.
    
2. Write another function that plots a time series of the SP2 data (like BBHG mass) along with DLH water vapor mixing ratio.
    Figure out if there needs to be a time sync adjust. Add this adjust to a growing array
    of time_sync for each RF. I will loop through this and adjust each flight accordingly.
    Adjust Time_Mid in SP2 data based on TimeSynchAdjust.I will just need to subtract TimeSynchAdjust. So if SP2 data is AHEAD, TimeSynchAdjust will be a positive value (and vice versa).
    
    Trim SP2 and DLH data based on takeoff and landing.
    
3. Mass concentration has been adjusted to STP. However, number concentrations, size distributions, mass distributions etc. have not been.
    Equation to convert is STP_corrfactor = (1013.25/ChamberP_Merged) / (Chamber_T_Merged/273.15)  
    Multiply by correction factor to get STP concentrations
    
    Will need to allign chamber pressure and temperature with time waves.
    Chamber P is in mbar and chamber T is in K.
    
"""
import os
import numpy as np
import import_ICARTT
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
from S_Print_instances_with_CVI_periods_less_than_10s import find_short_sequences
from U_Update_HDF5_with_Excel_Column_Inlet_Flag import update_hdf5_with_excel
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import W_Calculating_parameters_relevant_to_coating_thickness as coating
import X_STP_Corrections_TimeSync_IsoCVI_separate_LWCIcingfilter as corrections

from my_sp2_params import MySP2Params
# %% Get dictionary for time and BC information from HDF5 files. Extract BC mass from HDF files exported from Igor.
# Get dictionary for time and BC information from HDF5 files.
# hdf5_file_ending choices can be:
    # x001_SP2
    # x001_SP2_PBP
    # HHMMSS_HK
hdf5_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Flight Processing\Toolkit\Exported Data'  # Change this to the path of your HDF5 folders
hdf5_file_ending = 'x001_SP2_PBP'
keys_to_extract = ["Time_Mid","BC_mass_toARCHIVE"]
hdf5_subfolder= 'ConcTser'
rfs = np.arange(1,21)
hdf5_dict = open_hdf5_return_dict(hdf5_folder, hdf5_file_ending, keys_to_extract, hdf5_subfolder = hdf5_subfolder, check_time_check = "Yes")

# %% Import Merge files for other campaign data
# These do not include the cloud probe data. Need to handle merge files differently to get these to be included with the rest of the campaign data.
# Import Merge file data
icartt_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Merges_20250325_Brown_Diskin_Lawson_Wang_Ziemba'  # Change this to the path of your ICARTT files
merge_data, merge_varnames = import_ICARTT.load_ICARTT_data(icartt_folder, rfs)

# %% Time series of BC mass and DLH water vapor
# Now I need to make the live plots for the three time series.
plot_BC_mass_DLH_time_ser(hdf5_dict, merge_data)

# %% Potential cross correlation function for determining time lags.
# I was having a hard time visually determining what the time delays may be for each flight.
# Decided to use cross-correlation instead.

correlation_results, time_lag_results = cross_correlate_time_lag(hdf5_dict, merge_data)

# %% Convert seconds since some date to seconds past midnight.
# I want to convert the time in YYYYMMDDx001_SP2 to be in seconds past midnight.
# Loop through each flight and confirm that TimeDate starts at the same times as TimeCtr

# Then I want to convert TimeDate to seconds past midnight.
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5'
convert_time_to_SPM(hdf5_folder)

# %% Open mege files for aerosol properties and cloud probe data that couldn't make it into the merge file due to file name issues.
# I want to open up the first merge file that has RH/H2O vapor information, FCDP info, 2DS info (both from the Hawkeye), InletFlag, and particle number concentration information.
# My goal is to confirm some calculations and compare values for:
    # Calculate number of particles in a bin from the size distribution information and then determine the mass of water in that bin. Compare to the already-provided bin to see if the numbers are the same.
    # Calculate LWC for the 2DS, then the FCDP. Compare to the IWC provided for the 2DS as well as the LWC provided for the FCDP.
    # Then I want to combine the FCDP and 2DS. I will use the FCDP up to 50 um, which should allow me to just use the total LWC product. And then I will need to calculate the LWC/IWC from the 2DS from 55 um up to the last bin
    
# Unfortunately the 2DS data did not have the proper file name and could not be merged with the other variables. So I will need to import both and then put them together myself.
icartt_lwc_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Merges_20250326_Brown_Diskin_Lawson_Wang_Ziemba'
icartt_2ds_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Lawson_F2DS10H_20250326'
rfs = np.arange(1,21)

merge_lwc_data, merge_lwc_varnames = import_ICARTT.load_ICARTT_data(icartt_lwc_folder, rfs)
merge_2ds_data, merge_2ds_varnames = import_ICARTT.load_ICARTT_data(icartt_2ds_folder, rfs)
# %% Reorder cloud probe keys
# 03/26/2025 Don't need to worry about this since I a not using HawkDS10. Only using F2DS10H and all files are in order.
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
# 03/26/2025 Can replace merge_2ds_data with 'reordered_2ds_data if necessary.

merged_lwc_2ds = merge_dictionaries(merge_lwc_data, merge_2ds_data)
# %% I want to import the InletFlag and then send it to an Excel file where each new sheet is a separate flight. 
# 03/26/2025 : There was an issue because some inlet flag values were 0.5. This should not be the case anymore, but I can check.
# Ran this code and it came back with NO printed results, so there are no values of 0.5 in the InletFlag. I made sure to set it as a flag when creating the merge files.
# for key, sub_dict in merge_lwc_data.items():
#     if 'data' in sub_dict and isinstance(sub_dict['data'], pd.DataFrame):
#         df = sub_dict['data']
#         filtered_rows = df[df['InletFlag_LARGE_ZIEMBA'] == 0.5]

#         if not filtered_rows.empty:
#             print(f"Instances in key: {key}")
#             print(filtered_rows)   

# Import Merge file data
rfs = np.arange(1,21)
icartt_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\LARGE InletFlag with Threshold Flow Issues'  # Change this to the path of your ICARTT files
inletflag_data, inletflag_varnames = import_ICARTT.load_ICARTT_data(icartt_folder, rfs) 

# I want to rename the keys because they are too long.

inletflag_data_new = {f"RF{str(v['RF']).zfill(2)}": v for k, v in inletflag_data.items()}

# %% There are differences in merge file InletFlag and the actual inlet flag file. I want to manually check the differences for RF02.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS.h5'
group_name = 'RF02'
datasets = ["Time_Start", "InletFlag_LARGE_ZIEMBA"]

merge_inletflag_rf02 = extract_hdf5_datasets_as_dataframe(hdf5_filepath, group_name, datasets)

# %% Need to merge InletFlag files with Merged_LWC_2DS.h5

merged_lwc_2ds_inlet = merge_dictionaries_all_keys(merged_lwc_2ds, inletflag_data_new, 'Time_Start', 'Time_Mid', how='left')

# %% I want to quickly make a dataframe that has time_start, InletFlag_LARGE_ZIEMBA, time_Mid, InletFlag_LARGE

columns_to_extract = ["Time_Start", "InletFlag_LARGE_ZIEMBA", "Time_Mid", "InletFlag_LARGE"]

small_inlet_df_rf02 = merged_lwc_2ds_inlet['RF02']['data'] [columns_to_extract]

# %% Create HDF file of LWC and 2DS dataframes and now the Inlet data that is merged with it as well.
# Now I want to create HDF5 files from the merged_lwc_2ds dictionary.
# 03/26/2025: I did not need to merge the inlet flag. can change the name of the dictionary to merged_lwc_2ds_inlet if needed.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged P3 Data Various Instruments\Using R1 data (final data)\Merged_LWC_2DS.h5'

create_hdf5_file(hdf5_filepath, merged_lwc_2ds)

# %% Time series of cloud probes, particle counts, BC, scattering
# I now want to make a time series with the following variables:
    # Cloud panel
    # Nevzerov TWC: TWC_wcm42, Units = 
    # FCDP LWC: lwc_LAWSON
    # 2DS IWC: iwc
    # H2O_DLH_DISKIN
    
    # Shaded by InletFlag_LARGE_ZIEMBA
    # Include a dotted line at 0.02 g/m3 after making sure all units are the same.
    
    # Aerosol panel
    # CNgt10nm_ZIEMBA
    # CNgt10nm_nonvol_ZIEMBA
    # Sc550_total_ZIEMBA
    # BC_mass from other dataframe.
    
dataset_names = ['H2O_DLH_DISKIN', 'lwc_LAWSON', 'TWC_wcm42', 'iwc', 'CNgt10nm_ZIEMBA', 'CNgt10nm_nonvol_ZIEMBA', 'Sc550_total_ZIEMBA', 'BC_mass_ZIEMBA', 'GPS_Altitude_BENNETT', 'Static_Pressure_BENNETT', 'System pressure hPa']
varnames = ['H2O_DISKIN_ppm', 'LWC_FCDP_gm3', 'TWC_Nevzerov_gm3', 'IWC_2DS_gm3', 'CNgt10_cm3', 'CNgt10_nonvol_cm3', 'Sc550_Mm', 'BC_mass_ngm3', 'GPS_Alt_m', 'Ambient pressure hPa', 'System pressure hPa']

flights = 4
    
time_series_cloud_aerosol_data(hdf5_filepath, dataset_names, varnames, time_dataset = "Time_Start", inlet_flag_dataset="InletFlag_LARGE_ZIEMBA", day_of_year_dataset = 'Day_Of_Year_BENNETT', icing_flag_dataset = 'Icing flag', flights = flights)

# %% Bring in system pressure and ambient pressure data for icing flag
# Now I want to bring in the system pressure and ambient pressure information.
# There are text files that have the system pressure for the LARGE rack.
# I want to bring them in and then combine them with the HDS5 file.

folder_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\DAQ System Pressure'

daq_data = open_DAQ_files(folder_path)

# %% Add system pressure to HDF5 file
# Now add system pressure hpa to the hdf5 file.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\HDF5 for MetNav Diskin FCDP CN Scat 2DS\Merged_LWC_2DS.h5'

merge_hdf5_daq_data(hdf5_filepath, daq_data)
# %% Check merging
# Check how the merging went by printing out the datasets available in an HDF5 group. 
flights = 1
print_HDF5_datasets(hdf5_filepath, flights=flights)
# %% Add potential icing flag to HDF5 (based on differences in slope of ambient and system pressure)
# Add icing flag to the HDF5 file.
create_icing_flag(hdf5_filepath)

# %% Save time series as pickle file
# Save the current figure as a pickle file.

# Get all open figure numbers
open_figures = plt.get_fignums()
print(f"Open Figures: {open_figures}")

# Choose a specific figure number to save (change this as needed)
fig_number_to_save = 3  # Example: Save 'Figure 2'

if fig_number_to_save in open_figures:
    fig = plt.figure(fig_number_to_save)  # Get the specific figure
    print(f"Saving Figure {fig_number_to_save}...")

    # Define the folder where you want to save the figure
    save_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Icing"  # Windows
    file = 'RF03_20240531.pkl'

    # Save the chosen figure
    save_figure_with_annotations(fig, save_folder, file)
    print("Figure saved successfully.")
else:
    print(f"Figure {fig_number_to_save} is not open.")
# %% Reopen pickle file
# Reopen saved pkl files.

# Define the folder where you want to save the figure
load_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Icing"  # Windows

file = "RF04_20240603.pkl"

reload_saved_pkl_file(load_folder, file)
simple_open_pkl_figure(load_folder, file)
# %% Attempt to reopen pickle file and interact with data tipes
# Try and open pkl figure and interact with data tips.

# Reopen saved pkl files.
load_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Icing"  # Windows

file = "RF04_20240603.pkl"

simple_open_pkl_figure(load_folder, file)

# %% Create icing flag based on my own processing of time series. This is the 'final' icing flag.
# Now I want to create the ICARTT header for the icing flag.
excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic_Inlet_Icing_Exact_Times.xlsx'
hdf5_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\HDF5 for MetNav Diskin FCDP CN Scat 2DS\Merged_LWC_2DS.h5'

create_icing_flag(excel_path, hdf5_path)

# %% Time series comparing data with and without the icing flag
import importlib
import M_Create_time_series_with_without_icing_flag as ts
importlib.reload(ts)  # Force reload
# %matplotlib widget

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\HDF5 for MetNav Diskin FCDP CN Scat 2DS\Merged_LWC_2DS.h5'

dataset_names = ['Time_Start','Day_Of_Year_BENNETT','H2O_DLH_DISKIN', 'lwc_LAWSON', 'TWC_wcm42', 'iwc', 'CNgt10nm_ZIEMBA', 'CNgt10nm_nonvol_ZIEMBA', 'Sc550_total_ZIEMBA', 'BC_mass_ZIEMBA', 'GPS_Altitude_BENNETT', 'Static_Pressure_BENNETT', 'System pressure hPa', 'InletFlag_LARGE_ZIEMBA', 'Potential_Icing_Slope_Diffs', 'Final_Icing_Flag']
varnames = ['Time_Start','Day_Of_Year','H2O_DISKIN_ppm', 'LWC_FCDP_gm3', 'TWC_Nevzerov_gm3', 'IWC_2DS_gm3', 'CNgt10_cm3', 'CNgt10_nonvol_cm3', 'Sc550_Mm', 'BC_mass_ngm3', 'GPS_Alt_m', 'Ambient pressure hPa', 'System pressure hPa', 'IsoCVI_Inlet_Flag', 'Potential_Icing_Flag', 'Final_Icing_Flag']

y_scales = {
    0: {"left": "log", "right": "linear"},   # First subplot: left log, right linear
    1: {"left": "log", "right": "log"},
    2: {"left": "linear", "right": "linear"},      # Third subplot: both log
    3: {"left": "linear", "right": "linear"},
}

# Define limits for each y-axis
y_limits = {
    0: {"left": (1e-3, 3), "right": (0, 4000)},
    1: {"left": (1e-3, 2e4), "right": (1e-3, 4e2)},
    2: {"left": (0, 40), "right": (0, 6000)},
    3: {"left": (0, 1.2), "right": (300, 1100)},
}

y_labels = {
    0: {"left": "Water content (g m$^{-3}$)", "right": "H$_2$O (ppm)"},
    1: {"left": "cm$^{-3}$)", "right": "BC mass (ng m$^{-3}$)"},
    2: {"left": "Scat 550 nm (Mm$^{-1}$)", "right": "GPS altitude (m)"},
    3: {"left": "CVI inlet Flag", "right": "Pressure (hPa)"},
}

color_map = {
    'TWC_Nevzerov_gm3': 'tab:purple',
    'IWC_2DS_gm3': 'tab:green',
    'LWC_FCDP_gm3': 'tab:pink',
    'H2O_DISKIN_ppm': 'tab:blue',
    'CNgt10_cm3': 'tab:red',
    'CNgt10_nonvol_cm3': 'tab:cyan',
    'BC_mass_ngm3': 'black',
    'Sc550_Mm': 'tab:green',
    'GPS_Alt_m': 'black',
    'IsoCVI_Inlet_Flag': 'black',
    'System pressure hPa': 'tab:blue',
    'Ambient pressure hPa': 'tab:red',
}

# Define which variables go on each axis
plot_config = {
    0: {"left": ["TWC_Nevzerov_gm3", "IWC_2DS_gm3", "LWC_FCDP_gm3"], "right": ["H2O_DISKIN_ppm"]},
    1: {"left": ["CNgt10_cm3", "CNgt10_nonvol_cm3"], "right": ["BC_mass_ngm3"]},
    2: {"left": ["Sc550_Mm"], "right": ["GPS_Alt_m"]},
    3: {"left": ["InletFlag_LARGE_ZIEMBA"], "right": ["System pressure hPa", "Ambient pressure hPa"]},
}

# Define which variables go on each axis
cursor_config = {
    0: {"left": ["Nevzerov", "IWC_2DS", "LWC_FCDP"], "right": ["H2O"]},
    1: {"left": ["CNgt10", "CNgt10_nonvol"], "right": ["BC_mass"]},
    2: {"left": ["Sc550"], "right": ["GPS_Alt"]},
    3: {"left": ["Inlet flag"], "right": ["Sys P", "Amb P"]},
}

flights = 13

ts.two_column_time_series(hdf5_filepath, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config, flights = flights)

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


hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
check_inlet_flag_values(hdf5_filepath)

# Yes, so group 13 and 19 have values of -9999.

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
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
replace_negative_9999(hdf5_filepath)

# %% Now check for any values other than 1, 0, or NaN in the InletFlag_LARGE_Rmv9999

import h5py
import numpy as np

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


hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
check_inlet_flag_values(hdf5_filepath)

# Nothing printed out so we have removed all values other than 1, 0, or NaN.
# %% Now I am going to inspect the Inlet Flag for each flight. May need to make a new inlet flag.
# We spotted some issues where the CVI/Isokinetic inlet flag was oscillating between 0 and 1, which is not physical.
# I am going to print out all the instances where the Inlet Flag is > 0 for less than 10 seconds in a row. I am thinking to send this to a 
# CSV file where the first row is RF, then time start, then time stop.
# I can go into each flight since I have saved .pkl files and I can decide whether or not to override these instances as isokinetic sampling and to 
# keep that BC data in the isokinetic side of things.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\CVI_periods_less_than_10s.xlsx'
max_length = 10

find_short_sequences(hdf5_filepath, excel_filepath, max_length)

# %% Find instances where there are fewer than 10 0s in a row.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic_periods_less_than_10s.xlsx'


find_short_sequences(hdf5_filepath, excel_filepath)

# %% Now I want to print out a word file that has periods where both 1s and 0s occur at less than 10 seconds in a row.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic_CVI_periods_less_than_10s.xlsx'
max_length = 10
inlet_flag_name = 'InletFlag_LARGE_Rmv9999'

find_short_sequences(hdf5_filepath, excel_filepath, max_length, inlet_flag_name)

# %% Now I want to print out a word file that has periods where both 1s and 0s occur at less than 15 seconds in a row.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic_CVI_periods_less_than_25s.xlsx'
max_length = 25
inlet_flag_name = 'InletFlag_LARGE_Rmv9999'

find_short_sequences(hdf5_filepath, excel_filepath, max_length, inlet_flag_name)

# %% Print the datasets and their sizes for RF01 to know if variables were merged correctly or not.
# Example usage
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
group_name = "RF01"
print_group_datasets(hdf5_filepath, group_name)

# %% I have made corrections to the inlet flag in excel. I am going to import them now and reprint out the short sequences with the edited flag to catch any mistakes.
# Will have to do a bit more work because the Excel file does not have the same size as the datasets. Will need to merge.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Copy of InletFlag_LARGE_CVI_Issues_v2.xlsx'

update_hdf5_with_excel(hdf5_filepath, excel_filepath)

# %%
# Now that I have a suggested corrected flag, I want to edit the function a bit to check for any remaining instances of a low number of consecutive 1s or 0s.
hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Inlet.h5'
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic_CVI_periods_less_than_20s_corrected_flag.xlsx'
max_length = 20
inlet_flag_name = 'Suggested_Corrected_Flag'

find_short_sequences(hdf5_filepath, excel_filepath, max_length, inlet_flag_name)

# %% Loop through pkl files and open all of them.
# I need to open all pkl files so I can inspect when the CVI/Isokinetic inlet flag was 1 for a period of 10 or fewer seconds.

folder_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\For Archive Applied Ice Flag Time Delay\Pkl'

# Loop through all .pkl files in the folder
for file in os.listdir(folder_path):
    if file.endswith(".pkl"):  # Only process .pkl files
        print(f"Opening: {file}")  # Print the file name being processed
        simple_open_pkl_figure(folder_path, file)

# %% Now I want to save the inletflag_data as an HDF5 file and also print it out to an excel file.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\InletFlag_CVI_Flow_Threshold_Issues.h5'
create_hdf5_file(hdf5_filepath, inletflag_data_new)

# %% Now I want to print out the contents of the HDF5 file to an excel spreadsheet.

hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\InletFlag_CVI_Flow_Threshold_Issues.h5'
output_excel = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\InletFlag_LARGE_CVI_Issues.xlsx'

print_hdf5_to_excel(hdf5_filepath, output_excel)


# %% Export separated isokinetic and CVI data to CSV files to inspect if separating and saving was successful.
# Create CSV files to inspect how this saving went.

main_hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS.h5'
hdf5_flag_0 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Isokinetic.h5'
hdf5_flag_1 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_CVI.h5'

hdf5_files = [main_hdf5_filepath, hdf5_flag_0, hdf5_flag_1]
export_hdf5_to_csv(hdf5_files, "exported_data")
# %% Plot time series showing separation between isokinetic and CVI data.
# Now I want to plot time series showing which data are from the isokinetic inlet and which are from the CVI.

main_hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS.h5'
hdf5_flag_0 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Isokinetic.h5'
hdf5_flag_1 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_CVI.h5'

dataset_names = ['Time_Start','Day_Of_Year_BENNETT','H2O_DLH_DISKIN', 'lwc_LAWSON', 'TWC_wcm42', 'iwc', 'CNgt10nm_ZIEMBA', 'CNgt10nm_nonvol_ZIEMBA', 'Sc550_total_ZIEMBA', 'BC_mass_ZIEMBA', 'GPS_Altitude_BENNETT', 'Static_Pressure_BENNETT', 'System pressure hPa', 'InletFlag_LARGE_ZIEMBA', 'Potential_Icing_Slope_Diffs', 'Final_Icing_Flag']
varnames = ['Time_Start','Day_Of_Year','H2O_DISKIN_ppm', 'LWC_FCDP_gm3', 'TWC_Nevzerov_gm3', 'IWC_2DS_gm3', 'CNgt10_cm3', 'CNgt10_nonvol_cm3', 'Sc550_Mm', 'BC_mass_ngm3', 'GPS_Alt_m', 'Ambient pressure hPa', 'System pressure hPa', 'IsoCVI_Inlet_Flag', 'Potential_Icing_Flag', 'Final_Icing_Flag']

y_scales = {
    0: {"left": "log", "right": "linear"},   # First subplot: left log, right linear
    1: {"left": "log", "right": "log"},
    2: {"left": "linear", "right": "linear"},      # Third subplot: both log
    3: {"left": "linear", "right": "linear"},
}

# Define limits for each y-axis
y_limits = {
    0: {"left": (1e-3, 3), "right": (0, 4000)},
    1: {"left": (1e-3, 2e4), "right": (1e-3, 4e2)},
    2: {"left": (0, 40), "right": (0, 6000)},
    3: {"left": (0, 1.2), "right": (300, 1100)},
}

y_labels = {
    0: {"left": "Water content (g m$^{-3}$)", "right": "H$_2$O (ppm)"},
    1: {"left": "cm$^{-3}$)", "right": "BC mass (ng m$^{-3}$)"},
    2: {"left": "Scat 550 nm (Mm$^{-1}$)", "right": "GPS altitude (m)"},
    3: {"left": "CVI inlet Flag", "right": "Pressure (hPa)"},
}

color_map = {
    'TWC_Nevzerov_gm3': 'tab:purple',
    'IWC_2DS_gm3': 'tab:green',
    'LWC_FCDP_gm3': 'tab:pink',
    'H2O_DISKIN_ppm': 'tab:blue',
    'CNgt10_cm3': 'tab:red',
    'CNgt10_nonvol_cm3': 'tab:cyan',
    'BC_mass_ngm3': 'black',
    'Sc550_Mm': 'tab:green',
    'GPS_Alt_m': 'black',
    'IsoCVI_Inlet_Flag': 'black',
    'System pressure hPa': 'tab:blue',
    'Ambient pressure hPa': 'tab:red',
}

# Define which variables go on each axis
plot_config = {
    0: {"left": ["TWC_Nevzerov_gm3", "IWC_2DS_gm3", "LWC_FCDP_gm3"], "right": ["H2O_DISKIN_ppm"]},
    1: {"left": ["CNgt10_cm3", "CNgt10_nonvol_cm3"], "right": ["BC_mass_ngm3"]},
    2: {"left": ["Sc550_Mm"], "right": ["GPS_Alt_m"]},
    3: {"left": ["InletFlag_LARGE_ZIEMBA"], "right": ["System pressure hPa", "Ambient pressure hPa"]},
}

# Define which variables go on each axis
cursor_config = {
    0: {"left": ["Nevzerov", "IWC_2DS", "LWC_FCDP"], "right": ["H2O"]},
    1: {"left": ["CNgt10", "CNgt10_nonvol"], "right": ["BC_mass"]},
    2: {"left": ["Sc550"], "right": ["GPS_Alt"]},
    3: {"left": ["Inlet flag"], "right": ["Sys P", "Amb P"]},
}

plot_hdf5_flagged_data(main_hdf5_filepath, hdf5_flag_0, hdf5_flag_1, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config)

# %% Save time series of CVI and isokinetic separated data as png and pkl files
# Now want to save time series showing proper separation of CVI and isokinetic data as both png and pkl files.

import matplotlib.pyplot as plt
import matplotlib._pylab_helpers as pylab_helpers


pkl_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Isokinetic CVI Separation\Pkl'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Isokinetic CVI Separation\PNG'

figures = [fm.canvas.figure for fm in pylab_helpers.Gcf.get_all_fig_managers()]
    
for fig in figures:
    save_figure_png_pkl(fig, png_folder, pkl_folder)
    
# %% Create a new BC mass variable that is masked for icing.
# Now I am going to create a new dataset called 'Masked_BC_mass' where I apply the icing flag. 
# The logic for this will be look at the isokinetic data only.
# It will be if InletFlag == 0 and Icing Flag == 1, then make BC_mass_icing_masked = NaN.

# Example usage
hdf5_files = [r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_Isokinetic.h5', 
              r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS_CVI.h5']
save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Add Icing Mask'

for hdf5_file in hdf5_files:
    apply_icing_mask_to_BC(hdf5_file, save_folder)
    
# %% Make time series and confirm that masking of BC mass was successful
# I want to now make figures to ensure that I can see where BC mass values were masked when they should have been.

main_hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS.h5'
hdf5_flag_0 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Add Icing Mask\Merged_LWC_2DS_Isokinetic.h5'
hdf5_flag_1 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Add Icing Mask\Merged_LWC_2DS_CVI.h5'

dataset_names = ['Time_Start','Day_Of_Year_BENNETT','H2O_DLH_DISKIN', 'lwc_LAWSON', 'TWC_wcm42', 'iwc', 'CNgt10nm_ZIEMBA', 'CNgt10nm_nonvol_ZIEMBA', 'Sc550_total_ZIEMBA', 'BC_mass_ZIEMBA', 'GPS_Altitude_BENNETT', 'Static_Pressure_BENNETT', 'System pressure hPa', 'InletFlag_LARGE_ZIEMBA', 'Potential_Icing_Slope_Diffs', 'Final_Icing_Flag', 'BC_mass_icing_masked']
varnames = ['Time_Start','Day_Of_Year','H2O_DISKIN_ppm', 'LWC_FCDP_gm3', 'TWC_Nevzerov_gm3', 'IWC_2DS_gm3', 'CNgt10_cm3', 'CNgt10_nonvol_cm3', 'Sc550_Mm', 'BC_mass_ngm3', 'GPS_Alt_m', 'Ambient pressure hPa', 'System pressure hPa', 'IsoCVI_Inlet_Flag', 'Potential_Icing_Flag', 'Final_Icing_Flag', 'BC_mass_icing_masked']

y_scales = {
    0: {"left": "log", "right": "linear"},   # First subplot: left log, right linear
    1: {"left": "log", "right": "log"},
    2: {"left": "linear", "right": "linear"},      # Third subplot: both log
    3: {"left": "linear", "right": "linear"},
}

# Define limits for each y-axis
y_limits = {
    0: {"left": (1e-3, 3), "right": (0, 4000)},
    1: {"left": (1e-3, 2e4), "right": (1e-3, 6e2)},
    2: {"left": (0, 40), "right": (0, 7000)},
    3: {"left": (0, 1.2), "right": (300, 1100)},
}

y_labels = {
    0: {"left": "Water content (g m$^{-3}$)", "right": "H$_2$O (ppm)"},
    1: {"left": "cm$^{-3}$)", "right": "BC mass (ng m$^{-3}$)"},
    2: {"left": "Scat 550 nm (Mm$^{-1}$)", "right": "GPS altitude (m)"},
    3: {"left": "CVI inlet Flag", "right": "Pressure (hPa)"},
}

color_map = {
    'TWC_Nevzerov_gm3': 'tab:purple',
    'IWC_2DS_gm3': 'tab:green',
    'LWC_FCDP_gm3': 'tab:pink',
    'H2O_DISKIN_ppm': 'tab:blue',
    'CNgt10_cm3': 'tab:red',
    'CNgt10_nonvol_cm3': 'tab:cyan',
    'BC_mass_ngm3': 'black',
    'BC_mass_icing_masked': 'tab:pink',
    'Sc550_Mm': 'tab:green',
    'GPS_Alt_m': 'black',
    'IsoCVI_Inlet_Flag': 'black',
    'System pressure hPa': 'tab:blue',
    'Ambient pressure hPa': 'tab:red',
}

# Define which variables go on each axis
plot_config = {
    0: {"left": ["TWC_Nevzerov_gm3", "IWC_2DS_gm3", "LWC_FCDP_gm3"], "right": ["H2O_DISKIN_ppm"]},
    1: {"left": ["CNgt10_cm3", "CNgt10_nonvol_cm3"], "right": ["BC_mass_ngm3", "BC_mass_icing_masked"]},
    2: {"left": ["Sc550_Mm"], "right": ["GPS_Alt_m"]},
    3: {"left": ["InletFlag_LARGE_ZIEMBA"], "right": ["System pressure hPa", "Ambient pressure hPa"]},
}

# Define which variables go on each axis
cursor_config = {
    0: {"left": ["Nevzerov", "IWC_2DS", "LWC_FCDP"], "right": ["H2O"]},
    1: {"left": ["CNgt10", "CNgt10_nonvol"], "right": ["BC_mass", "BC_icing"]},
    2: {"left": ["Sc550"], "right": ["GPS_Alt"]},
    3: {"left": ["Inlet flag"], "right": ["Sys P", "Amb P"]},
}

plot_hdf5_icing_mask(main_hdf5_filepath, hdf5_flag_0, hdf5_flag_1, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config)

# %% Save figures showing masking of BC mass.
# Now I want to save the figures that show the icing mask was successful.

import matplotlib.pyplot as plt
import matplotlib._pylab_helpers as pylab_helpers


pkl_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\BC mass with and without icing mask\Pkl'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\BC mass with and without icing mask\PNG'

figures = [fm.canvas.figure for fm in pylab_helpers.Gcf.get_all_fig_managers()]
    
for fig in figures:
    save_figure_png_pkl(fig, png_folder, pkl_folder)

# %% Shift masked SP2 data according to time lag on isokinetic and CVI inlets
# Now I am going to go through the isokinetic and CVI HDF5 files that have the masked BC data and move the SP2 data up or down the rows depending on the 
# values in 'Final_Adjustments' in TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx.

hdf5_files = [r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Add Icing Mask\Merged_LWC_2DS_Isokinetic_Icing_Mask.h5', 
              r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Add Icing Mask\Merged_LWC_2DS_CVI_Icing_Mask.h5']
excel_file = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx'
save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Adjusted Isokinetic CVI Time Lag'
delay_columns = ["SP2 to DLH", "SP2 to cloud probes"]

for hdf5_file, delay_column in zip(hdf5_files, delay_columns):
    shift_bc_mass(hdf5_file, excel_file, save_folder, delay_column)
    
# %%  Plot time series of the ice flag shifted and masked BC mass
# Amazing, so I shifted the isokinetic and CVI datasets.
# I now want to plot the time series and see how it compares to the old data.

main_hdf5_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged_LWC_2DS.h5'
hdf5_flag_0 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Adjusted Isokinetic CVI Time Lag\Merged_LWC_2DS_Isokinetic_Icing_Mask_TimeLagCorrected.h5'
hdf5_flag_1 = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Adjusted Isokinetic CVI Time Lag\Merged_LWC_2DS_CVI_Icing_Mask_TimeLagCorrected.h5'

dataset_names = ['Time_Start','Day_Of_Year_BENNETT','H2O_DLH_DISKIN', 'lwc_LAWSON', 'TWC_wcm42', 'iwc', 'CNgt10nm_ZIEMBA', 'CNgt10nm_nonvol_ZIEMBA', 'Sc550_total_ZIEMBA', 'BC_mass_ZIEMBA', 'GPS_Altitude_BENNETT', 'Static_Pressure_BENNETT', 'System pressure hPa', 'InletFlag_LARGE_ZIEMBA', 'Potential_Icing_Slope_Diffs', 'Final_Icing_Flag', 'BC_mass_icing_mask_shifted']
varnames = ['Time_Start','Day_Of_Year','H2O_DISKIN_ppm', 'LWC_FCDP_gm3', 'TWC_Nevzerov_gm3', 'IWC_2DS_gm3', 'CNgt10_cm3', 'CNgt10_nonvol_cm3', 'Sc550_Mm', 'BC_mass_ngm3', 'GPS_Alt_m', 'Ambient pressure hPa', 'System pressure hPa', 'IsoCVI_Inlet_Flag', 'Potential_Icing_Flag', 'Final_Icing_Flag', 'BC_mass_icing_mask_shifted']

y_scales = {
    0: {"left": "log", "right": "linear"},   # First subplot: left log, right linear
    1: {"left": "log", "right": "log"},
    2: {"left": "linear", "right": "linear"},      # Third subplot: both log
    3: {"left": "linear", "right": "linear"},
}

# Define limits for each y-axis
y_limits = {
    0: {"left": (1e-3, 3), "right": (0, 4000)},
    1: {"left": (1e-3, 2e4), "right": (1e-3, 6e2)},
    2: {"left": (0, 40), "right": (0, 7000)},
    3: {"left": (0, 1.2), "right": (300, 1100)},
}

y_labels = {
    0: {"left": "Water content (g m$^{-3}$)", "right": "H$_2$O (ppm)"},
    1: {"left": "cm$^{-3}$)", "right": "BC mass (ng m$^{-3}$)"},
    2: {"left": "Scat 550 nm (Mm$^{-1}$)", "right": "GPS altitude (m)"},
    3: {"left": "CVI inlet Flag", "right": "Pressure (hPa)"},
}

color_map = {
    'TWC_Nevzerov_gm3': 'tab:purple',
    'IWC_2DS_gm3': 'tab:green',
    'LWC_FCDP_gm3': 'tab:pink',
    'H2O_DISKIN_ppm': 'tab:blue',
    'CNgt10_cm3': 'tab:red',
    'CNgt10_nonvol_cm3': 'tab:cyan',
    'BC_mass_ngm3': 'black',
    'BC_mass_icing_mask_shifted': 'tab:pink',
    'Sc550_Mm': 'tab:green',
    'GPS_Alt_m': 'black',
    'IsoCVI_Inlet_Flag': 'black',
    'System pressure hPa': 'tab:blue',
    'Ambient pressure hPa': 'tab:red',
}

# Define which variables go on each axis
plot_config = {
    0: {"left": ["TWC_Nevzerov_gm3", "IWC_2DS_gm3", "LWC_FCDP_gm3"], "right": ["H2O_DISKIN_ppm"]},
    1: {"left": ["CNgt10_cm3", "CNgt10_nonvol_cm3"], "right": ["BC_mass_ngm3", "BC_mass_icing_mask_shifted"]},
    2: {"left": ["Sc550_Mm"], "right": ["GPS_Alt_m"]},
    3: {"left": ["InletFlag_LARGE_ZIEMBA"], "right": ["System pressure hPa", "Ambient pressure hPa"]},
}

# Define which variables go on each axis
cursor_config = {
    0: {"left": ["Nevzerov", "IWC_2DS", "LWC_FCDP"], "right": ["H2O"]},
    1: {"left": ["CNgt10", "CNgt10_nonvol"], "right": ["BC_mass", "BC_ice_shift"]},
    2: {"left": ["Sc550"], "right": ["GPS_Alt"]},
    3: {"left": ["Inlet flag"], "right": ["Sys P", "Amb P"]},
}

plot_hdf5_shifted_data(main_hdf5_filepath, hdf5_flag_0, hdf5_flag_1, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config)

# %% Now I want to save the icing masked and time delay figures as pkl and png files.
# Now I want to save the icing masked and time delay figures as pkl and png files.

import matplotlib.pyplot as plt
import matplotlib._pylab_helpers as pylab_helpers


pkl_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\For Archive Applied Ice Flag Time Delay\Pkl'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\For Archive Applied Ice Flag Time Delay\PNG'

figures = [fm.canvas.figure for fm in pylab_helpers.Gcf.get_all_fig_managers()]
    
for fig in figures:
    save_figure_png_pkl(fig, png_folder, pkl_folder)
    
# %%
# Want to open the saved pickle file for RF01
load_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\For Archive Applied Ice Flag Time Delay\Pkl'
file = r'RF01 Shifted BC mass.pkl'

simple_open_pkl_figure(load_folder, file)