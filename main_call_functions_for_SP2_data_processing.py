# -*- coding: utf-8 -*-
"""
Created on Sat Jan 11 00:41:45 2025

@author: eedward5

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
import pandas as pd

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc

import psutil
print(f"Available RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")


hdf5_folder = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate"

# %%
# Okay so now plan is to write different functions to do different things.
# First I need to go into the particle by particle data and find particles falling
# within a given second and then bin their size based on the bin edges here.
# I will need to count the number of particles in each bin in a given second.

# As of 20250428, I have already run this for all files in hdf5_folder.
BC_proc.floor_time_assoc_ea_particle(hdf5_folder)
# %% I need to get the sample volume at each second in standard temperature and pressure.
# Then I want to send that information to the PBP and SP2 data.

# As of 20250428, I have already run this for all files in hdf5_folder.
std_temp_K = 273.15
std_p_mbar = 1013.25
BC_proc.get_sample_vol_ea_second_STP(hdf5_folder, std_p_mbar, std_temp_K)

# %% Call functions to manually determine size distribution
# Set bin edges for size distributions now:
# This is for incandescent particles, and scattering will be different.
# Divide the particle by particle data into the bins and create 1 Hz size distributions.
# As of 20250428, I have already run this for all files in hdf5_folder.
BC_min_sz = 74.2118 # nm
BC_max_sz = 216.126 # nm
n_bins = 50 
r = (BC_max_sz/BC_min_sz)**(1/n_bins)

# Compute bin edges
bin_edges = np.array([BC_min_sz * r ** (i - 1) for i in range(1, n_bins + 2)])
dlogDp = np.log10(bin_edges[1:] / bin_edges[:-1])  # Compute dlogDp
# Compute bin midpoints (geometric mean of consecutive edges)
bin_midpoints = np.sqrt(bin_edges[:-1] * bin_edges[1:])

# Divide the particle by particle data into the bins and create 1 Hz size distributions.

BC_proc.compute_and_store_dNdlogDp(hdf5_folder, bin_edges, dlogDp)

# %% Delete single later datasets created on accident
BC_proc.delete_single_letter_datasets(hdf5_folder)

# %% Open size distribution from igor and plot it to compare it to the one I just calculated.
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Check_Igor_Calculations_of_BC_mass_diameter.xlsx'
sheet_name = 'RF03_BBHG_NumDistIgor'
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate\20240531\20240531x001_SP2_PBP.h5'


BBHG_szdist_igor = pd.read_excel(excel_filepath,sheet_name=sheet_name, header=None)

# %% Calculate classification using Detect cut and Min cut
# As of 20250428, I have already run this for all files in hdf5_folder.
settings_dict = {
    'DetectCutBBHG': 20,
    'DetectCutBBLG': 8,
    'DetectCutNBHG': 1000,
    'DetectCutNBLG': 100,
    'DetectCutSCHG': 330,
    'DetectCutSCLG': 33,
    'DetectCutSPHG': 1200,
    'DetectCutSPLG': 40,
    'MinCutBBHG': 900,
    'MinCutBBLG': 3000,
    'MinCutNBHG': 6000,
    'MinCutNBLG': 600,
    'MinCutSCHG': 3300,
    'MinCutSCLG': 330,
    'MinCutSPHG': 1800,
    'MinCutSPLG': 60,
}

# Loop through all subfolders in root_folder
for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
    subfolder_path = os.path.join(hdf5_folder, subfolder) 
    
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(subfolder_path) and subfolder.isdigit():

        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if os.path.exists(hdf5_filepath_PBP):
            print(f"Processing HDF5 files: {hdf5_filepath_PBP}")
            
            BC_proc.calculate_classification(hdf5_filepath_PBP, settings_dict)


# %% Check that the classifications I just made match those already stored in Igor.
# Ran on 2/25/2025 and no differences were printed out.

# Loop through all subfolders in root_folder
for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
    subfolder_path = os.path.join(hdf5_folder, subfolder) 
    
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(subfolder_path) and subfolder.isdigit():

        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
        
        if os.path.exists(hdf5_filepath_PBP):
            print(f"Processing HDF5 files: {hdf5_filepath_PBP}")
            
            BC_proc.compare_classification_igor_spyder(hdf5_filepath_PBP)
            
# %% Check if there are any rows where BBLG is 1, but BBHG is 0.

# Channel 1 - we are looking where this is a one.
# Channel 2 - we are looking where this is a zero

hdf5_filepath = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate\20240531\20240531x001_SP2_PBP.h5"
channel_one = 'SCLG'
channel_two = 'SCHG'
BC_proc.check_bits_with_condition(hdf5_filepath, channel_one, channel_two)
# BC_proc.check_bit_combined_mass(hdf5_filepath)
# %% Delete filepaths before I separated by time resolution and created parent groups for each time resolution.

hdf5_filepath = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate\20240531\20240531x001_SP2_PBP.h5"
paths_to_delete = ['SizeMassDist_1s_Resolution/LognormDistrPython_DontMatchIgor', 'SizeMassDist_1s_Resolution/LognormDistrPython_MatchIgor']

BC_proc.delete_datasets_and_groups(hdf5_filepath, paths_to_delete)

# %% I'm going to have to write a function that calculates BC mass and BC diameter for BBHG, BBLG, BHBL, and NBHG as well as optical diameter for SCHG, SCLG, and SHSL.
# Have to do this because Igor totally messed up on RF08
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Check_Igor_Calculations_of_BC_mass_diameter.xlsx"
sheet_name_for_table = 'Table for Scat OptDiam'
channel_info = {
    'SCHG': {'type': 'Scatt', 'bit': 1,   'cal_coef': 2100793.5},
    'SCLG': {'type': 'Scatt', 'bit': 16,  'cal_coef': 20135.9},
    'BBHG': {'type': 'Incand', 'bit': 2,  'cal_coef': [0.26466185, 0.00013375963, 1.9564655e-10]},
    'NBHG': {'type': 'Incand', 'bit': 4,  'cal_coef': [0.42412502, 0.00016952633, -1.2794595e-10]},
    'BBLG': {'type': 'Incand', 'bit': 32, 'cal_coef': [0.24656986, 0.0013851604, 1.1128818e-08]},
}

BC_proc.calculate_mass_diam_from_peak_height(hdf5_folder, excel_filepath, sheet_name_for_table, channel_info)

# %% Plotting Igor diameters versus the diameters I just calculated in python with the function above.
figure_save_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Python Versus Igor Diams All Channels"
channel_info = {
    'BBHG': {'type': 'Incand'},
    'NBHG': {'type': 'Incand'},
    'BBLG': {'type': 'Incand'},
    'BHBL': {'type': 'Incand'},
    'SCHG': {'type': 'Scatt'},
    'SCLG': {'type': 'Scatt'},
    'SHSL': {'type': 'Scatt'}
}

BC_proc.compare_igor_python_diams(hdf5_folder, channel_info, figure_save_folder) 

# %% I want to delete the 'SizeMassDist_1s_Resolution/SizeDistrPython_DontMatchIgor
group_to_delete = 'SizeMassDist_1s_Resolution/SizeDistrPython_DontMatchIgor' 
BC_proc.delete_group_from_all_files(hdf5_folder, group_to_delete)  
# %% Get BC and scattering distributions. Can run to get same values as Igor or different (by setting constant bins for all flights)

incand_str = 'Incand'
scatt_str = 'Scatt'
type_distr = scatt_str
channels = ['BBHG', 'BBLG', 'NBHG', 'BHBL'] if type_distr == incand_str else ['SCHG', 'SCLG', 'SHSL']
channel_bit_vals = {'SCHG': 1, 'BBHG': 2, 'NBHG': 4, 'SPHG': 8, 'SCLG': 16, 'BBLG': 32, 'NBLG': 64, 'SPLG': 128, 'BHBL': 2, 'SHSL': 1}
channel_diam_ranges = {'BBHG': [79, 217], 'BBLG': [168, 522], 'NBHG': [115, 225], 'BHBL': [79, 522], 'SCHG': [131, 217], 'SCLG': [194, 497], 'SHSL': [131, 497]}
match_igor = 'Off'

BC_density = 1800 # kg/m3

n_bins = 50 
end_bin_adjustment = 5e-6 # units in nm

settings_dict = {
    'channels': channels,
    'channel_bit_vals': channel_bit_vals,
    'channel_diam_ranges': channel_diam_ranges,
    'BC_density': BC_density, # kg m-3
    'SDinterval': 1, # s
    'MinCoverageSD': 0.3333,
    'fractsaveloadfact': 1,    
    'n_size_bins': n_bins,
    'adjust_end_bins': end_bin_adjustment, # units in nm
}

BC_proc.meas_size_mass_distributions(hdf5_folder, settings_dict, match_igor = match_igor, type_distr = type_distr)
# %% Compute lognormal mass and size distributions at each time interval for each flight
incand_str = 'Incand'
scatt_str = 'Scatt'
type_distr = scatt_str
optimize = 'No'
restrict_diameters='No'
match_igor = 'Off'

channels = ['BBHG','BBLG','NBHG','BHBL'] if type_distr == incand_str else ['SCHG', 'SCLG', 'SHSL']
channel_diam_ranges = {'BBHG': [79, 217], 'BBLG': [168, 522], 'NBHG': [115, 225], 'BHBL': [79, 522], 'SCHG': [131, 217], 'SCLG': [194, 497], 'SHSL': [131, 497]}
lognorm_min_diam_nm = 10
lognorm_max_diam_nm = 1000
lognorm_n_size_bins = 100

# Determine lognormal size bin boundaries and diameter midpoints
r = (lognorm_max_diam_nm/lognorm_min_diam_nm)**(1/lognorm_n_size_bins)
# Compute bin edges
lognorm_sz_bin_edges = np.array([lognorm_min_diam_nm * r ** (i-1) for i in range(1, lognorm_n_size_bins + 2)])
# Manually set the first and last bins to be the min and max diameter I want.
lognorm_sz_bin_edges[0] = lognorm_min_diam_nm
lognorm_sz_bin_edges[-1] = lognorm_max_diam_nm
lognorm_dlogDp = np.log10(lognorm_sz_bin_edges[1:] / lognorm_sz_bin_edges[:-1])  # Compute dlogDp    
lognorm_midpt_diam_nm = (lognorm_sz_bin_edges[:-1] + lognorm_sz_bin_edges[1:]) / 2


lognormal_settings_dict = {
    'channels': channels,
    'channel_diam_ranges': channel_diam_ranges,
    'SDinterval': 1,
    'lognorm_n_size_bins': lognorm_n_size_bins,
    'lognorm_sz_bin_edges': lognorm_sz_bin_edges,
    'lognorm_dlogDp': lognorm_dlogDp,
    'lognorm_midpt_diam_nm': lognorm_midpt_diam_nm,
    }

BC_proc.lognormal_size_mass_distributions(hdf5_folder, lognormal_settings_dict, optimize=optimize, restrict_diameters=restrict_diameters, match_igor = match_igor, type_distr = type_distr)

# %% Calculate the total number or mass that is in range of the SP2 

channels = ['BBHG','BBLG','NBHG','BHBL']
channel_diam_ranges = {'BBHG': [79, 217], 'BBLG': [168, 522], 'NBHG': [115, 225], 'BHBL': [79, 522], 'SCHG': [131, 217], 'SCLG': [194, 497], 'SHSL': [131, 497]}
SDinterval = 1
match_igor = 'Off'

BC_beyond_range_settings = {
    'channels': channels,
    'channel_diam_ranges': channel_diam_ranges,
    'SDinterval': SDinterval
    }

BC_proc.calculate_fraction_in_diam_range(hdf5_folder, BC_beyond_range_settings, match_igor = match_igor)
# %% Stop here to plot size distributions

takeoff_landing_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx'
fig_output_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Measured and Lognormal Distributions'
excel_sheet = 'P3_ARCSIX_RFs'
incand_str = 'Incand'
scatt_str = 'Scatt'
type_distr = incand_str
match_igor = 'Off'
restrict_tkoffland = 'On'

SDinterval = 1
channels = ['BHBL'] if type_distr == incand_str else ['SCLG']
channel_diam_ranges = {'BBHG': [79, 217], 'BBLG': [168, 522], 'NBHG': [115, 225], 'BHBL': [79, 522], 'SCHG': [131, 217], 'SCLG': [194, 497], 'SHSL': [131, 497]}
y_range = [[0, 200],[0, 30], [0, 2], [0, 30], [0, 2], [0, 30]] if type_distr == incand_str else [[0, 1600],[0, 17]]

distr_plot_settings = {
    'channels': channels,
    'channel_diam_ranges': channel_diam_ranges,
    'SDinterval': SDinterval,
    'x_range': [10, 1010],
    'y_range': y_range,
    'fontsize': 10,
    'plot_labels': ['Numb - measured','Numb - lognormal', 'Mass (real) - measured',
                    'Mass (real) - lognormal', 'Mass (calculated) - measured', 'Mass (calculated) - lognormal']
    }

BC_proc.plot_distributions_measured_lognormal_plt(hdf5_folder, fig_output_path, distr_plot_settings, 
                                              excel_path = takeoff_landing_excel_path, excel_sheet = excel_sheet, 
                                              match_igor = match_igor, type_distr = type_distr,
                                              restrict_tkoffland = restrict_tkoffland)

# %% Show how many particles there are at each second during the first research flight.
fig_output_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series N Incandescent Particles'
ylims = [1, 100000]
BC_proc.plot_N_per_time_interval(hdf5_folder, fig_output_path, ylims)

# %% Plot number and mass distributions over time of flight as a heat map.
hdf5_p3_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged P3 Data Various Instruments\Using R1 data (final data)\Merged_LWC_2DS.h5'
takeoff_landing_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx'
excel_sheet = 'P3_ARCSIX_RFs'
incand_str = 'Incand'
scatt_str = 'Scatt'
type_distr = incand_str
channels = ['BHBL'] if type_distr == incand_str else ['SHSL']

time_resolution = 1
ylim = [10, 1000]
numb_lim = [0, 100]
mass_lim = [0, 0.5] if type_distr == incand_str else None
BC_proc.time_series_heat_map_numb_mass_distributions(hdf5_folder, hdf5_p3_filepath, channels, time_resolution, ylim, 
                                                     numb_lim=numb_lim, mass_lim=mass_lim, type_distr = type_distr, 
                                                     excel_path = takeoff_landing_excel_path, excel_sheet = excel_sheet, 
                                                     match_igor = 'Off', calc_limits = 'Off', log_scale = 'Off')

# %% Plot number and mass distributions over time of flight as a heat map with additionaly information from P3 instruments.

hdf5_p3_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\HDF5\Merged P3 Data Various Instruments\Using R1 data (final data)\Merged_LWC_2DS.h5'
takeoff_landing_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx'
excel_sheet = 'P3_ARCSIX_RFs'
incand_str = 'Incand'
scatt_str = 'Scatt'
type_distr = incand_str
channels = ['BHBL'] if type_distr == incand_str else ['SHSL']

time_resolution = 1
ylim = [10, 1000]
numb_lim = [0, 100]
mass_lim = [0, 0.5] if type_distr == incand_str else None
BC_proc.time_series_heat_map_numb_mass_distributions_p3_data(hdf5_folder, hdf5_p3_filepath, channels, time_resolution, ylim, 
                                                     numb_lim=numb_lim, mass_lim=mass_lim, type_distr = type_distr, 
                                                     excel_path = takeoff_landing_excel_path, excel_sheet = excel_sheet, 
                                                     match_igor = 'Off', calc_limits = 'Off', log_scale = 'Off')

# %% Check scattering optical diameter
takeoff_landing_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx'
excel_sheet = 'P3_ARCSIX_RFs'

scat_dict = BC_proc.inspecting_scatt_diams_pkhts(hdf5_folder, excel_path=takeoff_landing_excel_path, excel_sheet=excel_sheet)

# %% Check out transition in diameter from BBHG to BBLG
takeoff_landing_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx'
excel_sheet = 'P3_ARCSIX_RFs'

incand_dict = BC_proc.inspecting_incand_diams_pkhts(hdf5_folder, excel_path=takeoff_landing_excel_path, excel_sheet=excel_sheet)
