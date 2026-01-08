# -*- coding: utf-8 -*-
"""
Created on Mon Feb 10 15:28:57 2025

@author: eedward5

Calling this function R but it really should go before Q.

Takes the HDF5 files and creates a new variable called BC_mass_icing_masked and makes rows equal to NaN whenever there was icing (icing flag > 0).
"""

import h5py
import numpy as np
import shutil
import os
import pandas as pd
import matplotlib.pyplot as plt
import mplcursors
from datetime import datetime, timedelta


def apply_icing_mask_to_BC(hdf5_path, save_folder):
    # Create a copy of the HDF5 file
    os.makedirs(save_folder, exist_ok=True)

    filename, ext = os.path.splitext(os.path.basename(hdf5_path))  # Split filename and extension
    new_filename = f"{filename}_Icing_Mask{ext}"  # Append text before extension
    new_hdf5_path = os.path.join(save_folder, new_filename)  # Reconstruct full path

    shutil.copy2(hdf5_path, new_hdf5_path)
    
    with h5py.File(new_hdf5_path, 'r+') as hdf:
        for group_name in hdf.keys():
            
            if group_name in hdf:
                group = hdf[group_name]
                
                if all(ds in group for ds in ['BC_mass_ZIEMBA', 'InletFlag_LARGE_ZIEMBA', 'Final_Icing_Flag']):
                    bc_mass = group['BC_mass_ZIEMBA'][:]
                    inlet_flag = group['InletFlag_LARGE_ZIEMBA'][:]
                    icing_flag = group['Final_Icing_Flag'][:]
                    
                    # Ensure arrays are of the same length
                    if not (len(bc_mass) == len(inlet_flag) == len(icing_flag)):
                        print(f"Skipping {group_name}: Dataset length mismatch.")
                        continue
    
                    # Create a masked copy of BC_mass_ZIEMBA
                    bc_mass_masked = bc_mass.copy()
                    mask = (inlet_flag == 0) & (icing_flag > 0)  # Apply masking condition
                    bc_mass_masked[mask] = np.nan  # Replace with NaN
                    
                    # Remove existing dataset if present
                    if 'BC_mass_icing_masked' in group:
                        del group['BC_mass_icing_masked']
                    
                    # Create new dataset
                    group.create_dataset('BC_mass_icing_masked', data=bc_mass_masked)
                    
                    print(f"Applied icing mask to {group_name}")

    print(f"Modified file saved at: {new_hdf5_path}")
    
# %%
# Now for a function that plots the changes in the BC icing mask to ensure they were successful.


def find_intervals(flag_array):
    intervals = []
    start = None
    for i, val in enumerate(flag_array):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, len(flag_array) - 1))
    return intervals    
    
def plot_hdf5_icing_mask(main_hdf5_filepath, hdf5_flag_0_filepath, hdf5_flag_1_filepath, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config):
    with h5py.File(main_hdf5_filepath, 'r') as main_hdf, \
         h5py.File(hdf5_flag_0_filepath, 'r') as hdf0, \
         h5py.File(hdf5_flag_1_filepath, 'r') as hdf1:
             
         for group_name in main_hdf:

            main_group = main_hdf[group_name]
            group0 = hdf0[group_name]
            group1 = hdf1[group_name]
    
            time_start = main_group['Time_Start'][:]
            flag_array = main_group['InletFlag_LARGE_ZIEMBA'][:]
            num_rows = len(time_start)
            
            # print(f"Datasets in group {group_name}:")
            # # Iterate over the items in the group
            # for name, item in group0.items():
            #     # Check if the item is a dataset
            #     if isinstance(item, h5py.Dataset):
            #         print(name)  # Print dataset name
            #     else:
            #         print(f"{name} is not a dataset")  # Print non-dataset items
            
            variables = {}
            for var_name, dataset_name in zip(varnames, dataset_names):
                var_combined = np.full(num_rows, np.nan, dtype=float)
                if dataset_name in group0: # This is the isokinetic hdf
                    var_0 = group0[dataset_name][:]
                    mask_0 = (flag_array == 0)
                    # The number of 'true' instances where flag_array == 0 should be equal to the entire size of var_0.
                    var_combined[mask_0] = var_0[:len(var_combined[mask_0])] # Should give me the first X number of values in Var0 to correspond with how many seconds on the CVI or isokinetic inlet there should be.
                if dataset_name in group1: # This is CVI
                    # The number of 'true' instances where flag_array > 0 should be equal to the entire size of var_1.
                    var_1 = group1[dataset_name][:]
                    mask_1 = (flag_array > 0)
                    var_combined[mask_1] = var_1[:len(var_combined[mask_1])]
                variables[var_name] = var_combined
            
            fig, axes = plt.subplots(4, 2, figsize=(14.58, 7.68), sharex=True)
            fig.suptitle(f"{group_name} Masked for Icing")
    
            for col in range(2):
                for i in range(4):
                    ax_left = axes[i][col]
                    ax_right = ax_left.twinx()
                    left_lines, right_lines = [], []
                    
                    for var, cursor_label in zip(plot_config[i]["left"], cursor_config[i]["left"]):
                        if var in variables:
                            data = np.where((flag_array > 0) if col == 1 else (flag_array == 0), variables[var], np.nan)  # Apply mask dynamically
                            line, = ax_left.plot(time_start, data, label=var, color=color_map.get(var, 'black'))
                            left_lines.append((line, cursor_label))
                    
                    for var, cursor_label in zip(plot_config[i]["right"], cursor_config[i]["right"]):
                        if var in variables:
                            data = np.where((flag_array > 0) if col == 1 else (flag_array == 0), variables[var], np.nan)  # Apply mask dynamically
                            line, = ax_right.plot(time_start, data, label=var, color=color_map.get(var, 'black'))
                            right_lines.append((line, cursor_label))
                    
                    ax_left.set_yscale(y_scales[i]["left"])
                    ax_right.set_yscale(y_scales[i]["right"])
                    ax_left.set_ylim(y_limits[i]["left"])
                    ax_right.set_ylim(y_limits[i]["right"])
                    ax_left.set_ylabel(y_labels[i]["left"])
                    ax_right.set_ylabel(y_labels[i]["right"])
                    ax_left.legend(loc="upper left")
                    ax_right.legend(loc="upper right")
                    
                    for line, label in left_lines + right_lines:
                        cursor = mplcursors.cursor(line, multiple=True, highlight=False, hover=False)
                        cursor.connect("add", lambda sel, lbl=label: sel.annotation.set_text(
                            f"{lbl}\nx: {sel.target[0]:.2f}\ny: {sel.target[1]:.2f}"
                        ))
            
            for start, end in find_intervals(flag_array):
                start_time, end_time = time_start[start], time_start[end]
                for i in range(4):
                    for col in range(2):
                        axes[i][col].axvspan(start_time, end_time, color='lightgrey', alpha=0.5)
            
            axes[-1][0].set_xlabel("Time Start")
            axes[-1][1].set_xlabel("Time Start")
            plt.tight_layout()
            plt.show()
