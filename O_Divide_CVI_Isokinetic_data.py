# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 19:38:11 2025

@author: eedward5

This code is for me to separate HDF5 files now based on if the SP2 was sampling behind the isokinetic inlet or behind the CVI.

"""

import h5py
import os
import numpy as np
import matplotlib.pyplot as plt
import mplcursors
from datetime import datetime, timedelta

def split_hdf5_by_rows(original_file):
    """
    Splits an HDF5 file into two new files based on row values in 'InletFlag_LARGE_ZIEMBA'.

    Parameters:
    - original_file (str): Path to the original HDF5 file.
    """

    # Get the directory and filename of the original file
    base_dir = os.path.dirname(original_file)
    base_name = os.path.splitext(os.path.basename(original_file))[0]

    # Define output file paths
    file_with_flag_1 = os.path.join(base_dir, f"{base_name}_CVI.h5")
    file_with_flag_0 = os.path.join(base_dir, f"{base_name}_Isokinetic.h5")

    # Open the original HDF5 file
    with h5py.File(original_file, "r") as f:
        # Create new HDF5 files
        with h5py.File(file_with_flag_1, "w") as f1, h5py.File(file_with_flag_0, "w") as f0:
            for group_name in f:
                group = f[group_name]

                # Check if 'InletFlag_LARGE_ZIEMBA' exists
                if "InletFlag_LARGE_ZIEMBA" not in group:
                    print(f"Inlet flag not available in {group}.")
                    continue  # Skip groups without the flag dataset

                # Read the flag dataset
                flag_data = group["InletFlag_LARGE_ZIEMBA"][:]
                
                # Get row indices where flag is 1 or 0
                indices_flag_1 = np.where(flag_data > 0)[0]
                indices_flag_0 = np.where(flag_data == 0)[0]

                # Create corresponding groups in the new files
                new_group_1 = f1.create_group(group_name)
                new_group_0 = f0.create_group(group_name)

                # Copy and filter all datasets in the group
                for dataset_name in group:
                    data = group[dataset_name][:]  # Read entire dataset

                    if data.shape[0] != flag_data.shape[0]:  # Ensure correct alignment
                        print(f"Skipping {dataset_name} in {group_name}: Row count mismatch")
                        continue

                    # Save filtered data
                    new_group_1.create_dataset(dataset_name, data=data[indices_flag_1])
                    new_group_0.create_dataset(dataset_name, data=data[indices_flag_0])

    print(f"Files created:\n- {file_with_flag_1}\n- {file_with_flag_0}")


# Now a function to plot side by side time series and see what it looks like:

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

def plot_hdf5_flagged_data(main_hdf5_filepath, hdf5_flag_0_filepath, hdf5_flag_1_filepath, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config):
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
            
            variables = {}
            for var_name, dataset_name in zip(varnames, dataset_names):
                var_combined = np.full(num_rows, np.nan, dtype=float)
                if dataset_name in group0:
                    var_0 = group0[dataset_name][:]
                    mask_0 = (flag_array == 0)
                    var_combined[mask_0] = var_0[:len(var_combined[mask_0])]
                if dataset_name in group1:
                    var_1 = group1[dataset_name][:]
                    mask_1 = (flag_array > 0)
                    var_combined[mask_1] = var_1[:len(var_combined[mask_1])]
                variables[var_name] = var_combined
            
            fig, axes = plt.subplots(4, 2, figsize=(14.58, 7.68), sharex=True)
            fig.suptitle(f"{group_name} Flight Data")
    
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