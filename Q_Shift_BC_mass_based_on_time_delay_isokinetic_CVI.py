# -*- coding: utf-8 -*-
"""
Created on Mon Feb 10 11:47:37 2025

@author: eedward5

Applying the time lags to the SP2 data.
"""

import pandas as pd
import h5py
import numpy as np
import shutil
import os

import matplotlib.pyplot as plt
import mplcursors
from datetime import datetime, timedelta

def shift_bc_mass(hdf5_path, excel_path, save_folder, delay_column):
    # Read the Excel file
    df = pd.read_excel(excel_path, sheet_name="Final_Adjustments")
    
    # Ensure the first column is treated as the flight number
    df.set_index(df.columns[0], inplace=True)
    
    if delay_column not in df.columns:
        raise ValueError(f"Column '{delay_column}' not found in Excel file.")

    # Create a copy of the HDF5 file
    os.makedirs(save_folder, exist_ok=True)
    filename, ext = os.path.splitext(os.path.basename(hdf5_path))  # Split filename and extension
    new_filename = f"{filename}_TimeLagCorrected{ext}"  # Append text before extension
    new_hdf5_path = os.path.join(save_folder, new_filename)  # Reconstruct full path
    shutil.copy2(hdf5_path, new_hdf5_path)

    with h5py.File(new_hdf5_path, 'r+') as hdf:
        for flight in df.index:
            group_name = f"RF{flight:02d}"  # Ensure correct group format
            
            if group_name in hdf:
                group = hdf[group_name]
                
                if 'Time_Start' in group and 'BC_mass_ZIEMBA' in group:
                    time_start = group['Time_Start'][:]
                    bc_mass = group['BC_mass_icing_masked'][:]

                    if len(time_start) == 0 or len(bc_mass) == 0:
                        if 'BC_mass_icing_mask_shifted' in group:
                            del group['BC_mass_icing_mask_shifted']  # Remove existing dataset if present
                        group.create_dataset('BC_mass_icing_mask_shifted', shape=(0,), dtype='f8')  # Create empty dataset
                        continue  # Skip processing if data is missing

                    # Get the specified time delay
                    # All time delays are negative
                    # This code would need adjusting if there were positive time delays.
                    time_delay = df.loc[flight, delay_column] # It will be a negative number if I am meant to move the bc mass EARLIER in time. A positive number means I need to shift the BC mass later in time.
                    
                    # Initialize the new BC_mass_shifted with NaN values (same shape as Time_Start)
                    bc_mass_shifted = np.full_like(time_start, np.nan, dtype='f8')

                    # Calculate indices for shifting
                    shift_start_idx = max(0, int(time_delay))  # Ensure we don't go out of bounds, should be 0 for when SP2 is lagging behind
                    shift_end_idx = min(len(time_start), len(time_start) + int(time_delay))  # Handle end of the array, should be earlier than time_start(end) when SP2 is lagging behind.
                    
                    original_start_idx = max(0, int(-time_delay)) # Should be positive time delay when SP2 is behind
                    original_end_idx = max(len(time_start), len(time_start) + int(time_delay)) # Should be size of time_start when SP2 is behind
                    
                    # Apply the shift
                    bc_mass_shifted[shift_start_idx:shift_end_idx] = bc_mass[original_start_idx:original_end_idx]
                        
                    # Save the shifted BC_mass to the group
                    if 'BC_mass_icing_mask_shifted' in group:
                        del group['BC_mass_icing_mask_shifted']  # Remove existing dataset if present
                    
                    group.create_dataset('BC_mass_icing_mask_shifted', data=bc_mass_shifted)

                else:
                    print(f"No values available in {hdf5_path} for {group_name}")
                        
    print(f"Modified file saved at: {new_hdf5_path}")
    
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
    
def plot_hdf5_shifted_data(main_hdf5_filepath, hdf5_flag_0_filepath, hdf5_flag_1_filepath, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config):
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
                if dataset_name in group0:
                    var_0 = group0[dataset_name][:]
                    mask_0 = (flag_array == 0)
                    var_combined[mask_0] = var_0[:len(var_combined[mask_0])] # Should give me the first X number of values in Var0 to correspond with how many seconds on the CVI or isokinetic inlet there should be.
                if dataset_name in group1:
                    var_1 = group1[dataset_name][:]
                    mask_1 = (flag_array > 0)
                    var_combined[mask_1] = var_1[:len(var_combined[mask_1])]
                variables[var_name] = var_combined
            
            fig, axes = plt.subplots(4, 2, figsize=(14.58, 7.68), sharex=True)
            fig.suptitle(f"{group_name} Shifted BC mass")
    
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
