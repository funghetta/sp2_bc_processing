# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 15:58:51 2025

@author: eedward5

Main script to redo calibration
"""

import ZH_Redo_Calibrations_PSL_AmmSO4_FullSoot as redo_cal
# %% Going to add particle gaussian information for each purely scattering particle, 
# that I will then use to build calibration information for the split detector.

hdf_file_path = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250909.h5"
cal_type = 'PSL'
int_extend = 10 
start_idx = 0
del_laser_gp = False
verbose = True

return_summary = redo_cal.build_and_save_laser_profile_to_hdf_parallel(hdf_file_path, 
                                                              cal_type, 
                                                              int_extend=int_extend,
                                                              start_idx = start_idx,
                                                              del_laser_gp = del_laser_gp,
                                                              verbose = verbose)
# %% Now going to fit reconstructed gaussian scattering profiles to split detector.
hdf_file_path = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250909.h5"
cal_type = 'PSL'
frac_to_fit = 0.63
start_idx = 0
del_laser_gp = False
verbose = True
redo_cal.fit_scat_to_split_save_pkht_to_hdf(
    hdf_file_path=hdf_file_path,
    cal_type=cal_type,
    frac_to_fit=frac_to_fit,
    start_idx=start_idx,
    del_laser_gp=del_laser_gp,
    verbose=verbose
)

# %%
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
hdf_file_strings = ['20241108']

cal_coefs_psl = redo_cal.hg_lg_scat_split_incand_cal_curve(hdf_folder, hdf_file_strings)

# %%
hdf_file_path = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250909.h5"
split_ch = 'ch7'
n_to_plot = 5
redo_cal.quick_rec_split_plot(hdf_file_path, split_ch, n_to_plot=n_to_plot)

# %% Create json file for calibration:
import json
import os
import numpy as np

cal_coefs = { # in form [m, b] for y = mx + b
        "PSL": {
            "ch0": [91.304, -151.60],
            "ch4" : [114.982, -137.04],
            "ch3": [122.451, -406.31],
            "ch7": [109.614, -202.26]
            },
        "AmmSO4": {
            "ch0": [88.603, -119.98],
            "ch4" : [95.719, -52.07],
            "ch3": [132.347, -409.36],
            "ch7": [97.519, -137.73]
            }
        }

# File path for the JSON file
file_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\JSON files\redo_cal_coefs_psl_ammso4.json"

try:
    # Write JSON data to file
    with open(file_path, "w", encoding="utf-8") as json_file:
        json.dump(cal_coefs, json_file, indent=4)  # indent=4 makes it human-readable
    print(f"JSON file '{file_path}' created successfully.")

    # Optional: Verify file exists and read it back
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as json_file:
            loaded_data = json.load(json_file)
        print("Data read from file:", loaded_data)

except (OSError, json.JSONDecodeError) as e:
    print(f"Error handling JSON file: {e}")

# %%
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
hdf_file_strings = ['20241106', '20241108', '20250829', '20250909']

file_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\JSON files\redo_cal_coefs_psl_ammso4.json"

try:
    # Open JSON file
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as json_file:
            cal_coefs = json.load(json_file)
        print("Data read from file:", cal_coefs)

except (OSError, json.JSONDecodeError) as e:
    print(f"Error handling JSON file: {e}")


redo_cal.redo_shsl_opt_diam(hdf_folder, hdf_file_strings, cal_coefs)

# %% Create diameter comparison plot (will probably do a density plot) for each 
# of the 4 files comparing DMA diam to newly calculated opt diam. Make another 
# plot comparing old optdiam to new optdiam for two files on 8/29 and 9/09

hdf_folder = r'D:\ARCSIX\Data\HDF Files'
hdf_file_strings = ['21360201'] #, '21360201']

redo_cal.plot_dma_opt_diams(hdf_folder, hdf_file_strings)

# %% Fit reconstructed profiles to split traces for purely scattering particles on 
# 20250829 and 20250909 PSLs.
# Format for this should have the same as was used in 20241106 (PSL), 20241108 (AmmSO4).
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
hdf_file_strings = ['20241106', '20241108', '20250829', '20250909']

file_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\JSON files\redo_cal_coefs_psl_ammso4.json"

try:
    # Open JSON file
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as json_file:
            cal_coefs = json.load(json_file)
        print("Data read from file:", cal_coefs)

except (OSError, json.JSONDecodeError) as e:
    print(f"Error handling JSON file: {e}")
    
del_laser_gp = False
    
redo_cal.shsl_diam_from_rec_pkht(hdf_folder, hdf_file_strings, cal_coefs, del_laser_gp=del_laser_gp)

