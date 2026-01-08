# -*- coding: utf-8 -*-
"""
Created on Fri Feb 28 14:01:00 2025

@author: eedward5

Main call functions for BC processing (similar to how Igor processes BC properties)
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

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc

# %%
# Okay so now plan is to write different functions to do different things.
# First I need to go into the particle by particle data and find particles falling
# within a given second and then bin their size based on the bin edges here.
# I will need to count the number of particles in each bin in a given second.
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'
BC_proc.floor_time_assoc_ea_particle(hdf5_folder)
# %% I need to get the sample volume at each second in standard temperature and pressure.
# Then I want to send that information to the PBP and SP2 data.
std_temp_K = 273.15
std_p_mbar = 1013.25
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'
BC_proc.get_sample_vol_ea_second_STP(hdf5_folder, std_p_mbar, std_temp_K)

# %% Call functions to manually determine size distribution
# Set bin edges for size distributions now:
# This is for incandescent particles, and scattering will be different.
# Divide the particle by particle data into the bins and create 1 Hz size distributions.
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
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'
BC_proc.compute_and_store_dNdlogDp(hdf5_folder, bin_edges, dlogDp)

# %% Delete single later datasets created on accident
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'
BC_proc.delete_single_letter_datasets(hdf5_folder)

# %% Open size distribution from igor and plot it to compare it to the one I just calculated.
excel_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Check_Igor_Calculations_of_BC_mass_diameter.xlsx'
sheet_name = 'RF03_BBHG_NumDistIgor'
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate\20240531\20240531x001_SP2_PBP.h5'


BBHG_szdist_igor = pd.read_excel(excel_filepath,sheet_name=sheet_name, header=None)
# %% Calculate size distributions the same was as Igor does.

BC_min_sz = 74.211845 # nm
BC_max_sz = 216.12619 # nm
n_bins = 50 
r = (BC_max_sz/BC_min_sz)**(1/n_bins)

# Compute bin edges
bin_edges = np.array([BC_min_sz * r ** (i - 1) for i in range(1, n_bins + 2)])
dlogDp = np.log10(bin_edges[1:] / bin_edges[:-1])  # Compute dlogDp
dlogDp = dlogDp[np.newaxis, :]  # Convert from (n_bins,) → (1, n_bins)


settings_dict = {
    'BC_density': 1800, # kg m-3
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
    'SDnbins': 50,
    'SDinterval': 1, # s
    'LogNormFitDfitMin': 10,
    'LogNormFitDfitMax': 1000,    
    'LogNormFitDmeasMin': 80,
    'LogNormFitDmeasMax': 200,
    'LogNormFitnPts': 100,
    'MinCoverageSD': 0.3333,
    'bin_edges': bin_edges,
    'dlogDp': dlogDp,
    'fractsaveloadfact': 1,
    'adjust_end_bins': 5e-6, # units in nm
    'n_size_bins': 50
}

# %%

hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'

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
hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'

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
            
# %% Running size distribution code and hoping to get the same result as in Igor.

hdf5_folder = r'D:\ARCSIX\Exported SP2 HDF5\Folders to Operate'

BC_proc.incan_size_distributions_same_as_igor(hdf5_folder, settings_dict)