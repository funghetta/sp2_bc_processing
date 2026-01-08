# -*- coding: utf-8 -*-
"""
Created on Tues Feb 04 2025

@author: eedward5

I want to iterate through the groups of my HDF5 file that correspond to different research flights.

I need to access different datasets and plot them against the Time_Start vector.

I now want to make a time series with the following variables:
Cloud panel
Nevzerov TWC: TWC_wcm42, [g m-3]
FCDP LWC: lwc_LAWSON [g m-3]
2DS IWC: iwc [g m-3]
H2O_DLH_DISKIN, ppm

Shaded by InletFlag_LARGE_ZIEMBA
Include a dotted line at 0.02 g/m3 after making sure all units are the same.

Aerosol panel
CNgt10nm_ZIEMBA - particle number concentration cm^-3
CNgt10nm_nonvol_ZIEMBA [cm-3]
Sc550_total_ZIEMBA [Mm-1]
BC_mass [ng m-3]

I also want to include a graph of system pressure and Static_Pressure_BENNETT (units of hPa)

There will be another column now of the same time series just masked by the isokinetic inlet icing flag.

Creates two columns of four-paneled figures for each group in the HDF5 file, plotting specified datasets
against time, and shades regions where InletFlag == 1.

Parameters:
filepath (str): Path to the HDF5 file.
dataset_names (list): List of dataset names to plot (excluding time).
time_dataset (str): Name of the time dataset (default: "Time_Start").
inlet_flag_dataset (str): Name of the inlet flag dataset (default: "InletFlag_LARGE_ZIEMBA").
""" 

import h5py
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import mplcursors
from decimal import Decimal

fs = 16
fs2 = 10
lw = 2
year = 2024

from G_Plot_LWC_InletFlag_Scat_CN_BC import parse_flights, find_intervals, doy_spm_to_datetime_vectorized, print_HDF5_datasets

def two_column_time_series(hdf5_filepath, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config, flights = 'all'):

    # Open the HDF5 file
    with h5py.File(hdf5_filepath, 'r') as hdf:
        # Get list of flights to process
        flight_list = parse_flights(flights)
        
        if flight_list is None:
            for group_name in hdf.keys():
                make_two_col_figure_for_group(hdf, group_name, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config)

        else:
            for rf in flight_list:
                group_name = f"RF{rf:02d}" # Add leading zero for single digits
                if group_name in hdf:
                    make_two_col_figure_for_group(hdf, group_name, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config)
                else:
                    print(f"Warning: Group '{group_name}' not found in the HDF5 file.")

def make_two_col_figure_for_group(hdf, group_name, dataset_names, varnames, y_scales, y_limits, y_labels, color_map, plot_config, cursor_config):
    
    #Want to calculate date and time from day of year and seconds past midnight.
    def create_spm_to_hhmm_func(flight_date):
        """Returns a function that converts seconds past midnight to HH:MM format for the given flight date."""
        def spm_to_hhmm(x, pos):
            """Convert seconds past midnight to HH:MM:SS format."""
            # Convert x to a standard Python int to avoid numpy.int64 issue
            x = int(x)  # Ensure x is a regular Python int 
            time = datetime.combine(flight_date, datetime.min.time()) + timedelta(seconds=x)
            return time.strftime("%H:%M:%S")
        return spm_to_hhmm
    
    group = hdf[group_name]
    variables = {}
    num_rows = len(group['Time_Start'][:]) # Get the number of rows
    
    # Extract the other datasets
    for var_name, dataset_name in zip(varnames, dataset_names):
        if dataset_name in group:  # Check if the primary dataset exists
            variables[var_name] = group[dataset_name][:].astype(float)
        elif f"{dataset_name}_LAWSON" in group:  # Check for an alternate name
            variables[var_name] = group[f"{dataset_name}_LAWSON"][:].astype(float)
            print(f"Using alternate dataset '{dataset_name}_LAWSON' for '{dataset_name}'.")
        else:
            # If variable name is not in group, I want to fill that column with NaN values.
            variables[var_name] = np.full(num_rows, np.nan, dtype=float) # Fill with NaNs
            print(f"Warning: Dataset '{dataset_name}' not found in group '{group.name}'.")
            
        # Handle invalid or missing values if the dataset was found
        if var_name in variables:
            variables[var_name] = variables[var_name].astype(float)  # Ensure it's float before assigning NaN
            variables[var_name][variables[var_name] < 0] = np.nan
    
    # Convert seconds past midnight to date and time for the plot.   
    datetime_strings = doy_spm_to_datetime_vectorized(year, variables['Day_Of_Year'], variables['Time_Start'])
    date = datetime.strptime(str(datetime_strings[0]), "%Y-%m-%dT%H:%M")  # Adjust format if needed
    
    first_datetime = datetime(year, 1, 1) + timedelta(days=variables['Day_Of_Year'][0] - 1)
    print("First datetime:", first_datetime)
    
    # Prepare the figure
    fig, axes = plt.subplots(4, 2, figsize=(14.58,  7.68), sharex=True)   
    fig.suptitle(f"{group_name} {date.strftime('%Y%m%d')}")

    for col, apply_mask in enumerate([False, True]):
        # Iterate over subplots and apply plots
        for i in range(4):
            ax_left = axes[i][col] # Select subplot for this row and column
            ax_right = ax_left.twinx()  # Create right y-axis

            left_lines = []
            right_lines = []
        
            # Plot left-axis variables
            for var, cursor_label in zip(plot_config[i]["left"],  cursor_config[i]["left"]):
                if var in variables:  # Ensure variable exists
                    data = np.where(variables['Final_Icing_Flag'] == 1, np.nan, variables[var]) if apply_mask else variables[var]
                    line, = ax_left.plot(variables['Time_Start'], data, label=var, color=color_map.get(var, 'black'))
                    left_lines.append((line, cursor_label)) # Store line object and label
            
            # Plot right-axis variables
            for var, cursor_label in zip(plot_config[i]["right"], cursor_config[i]["right"]):
                if var in variables:
                    data = np.where(variables['Final_Icing_Flag'] == 1, np.nan, variables[var]) if apply_mask else variables[var]
                    line, = ax_right.plot(variables['Time_Start'], data, label=var, color=color_map.get(var, 'black'))
                    right_lines.append((line, cursor_label)) # Store line object and label
        
            # Set y-axis scales
            ax_left.set_yscale(y_scales[i]["left"])
            ax_right.set_yscale(y_scales[i]["right"])
        
            # Set y-axis limits
            ax_left.set_ylim(y_limits[i]["left"])
            ax_right.set_ylim(y_limits[i]["right"])
        
            # Set labels
            ax_left.set_ylabel(y_labels[i]["left"], fontsize=12)
            ax_right.set_ylabel(y_labels[i]["right"], fontsize=12)
        
            # Add legends
            ax_left.legend(loc="upper left", fontsize=fs2)
            ax_right.legend(loc="upper right", fontsize=fs2)

            # Invert right y-axis for subplot 3
            if i == 3:
                ax_right.invert_yaxis()  # Inverts only the right y-axis of subplot 3
            # Apply mplcursors to lines with labels
            for line, label in left_lines + right_lines:
                cursor = mplcursors.cursor(line, multiple=True, highlight=False, hover=False)
                cursor.connect("add", lambda sel, lbl=label: sel.annotation.set_text(
                f"{lbl}\nx: {sel.target[0]:.2f}\ny: {sel.target[1]:.2f}"
            ))
                
    
    # Add CVI shading to all subplots except the last row (i.e., rows 0, 1, and 2)
    for start, end in find_intervals(variables['IsoCVI_Inlet_Flag']):
        start_time, end_time = variables['Time_Start'][start], variables['Time_Start'][end]
    
        for i in range(3):  # Exclude last row (row index 3)
            for col in range(2):  # Iterate over both columns (left: 0, right: 1)
                ax = axes[i][col]  # Select subplot
                ax.axvspan(start_time, end_time, color='lightgrey', alpha=0.5)

    # Add potential icing shading to the bottom row of the left column.
    for start, end in find_intervals(variables['Potential_Icing_Flag']):
        # print(f"Potential icing: {start_time}, {end_time}.")
        start_time, end_time = variables['Time_Start'][start], variables['Time_Start'][end]
        axes[3][0].axvspan(start_time, end_time, color='lightblue', alpha=0.2)

    # Add final icing shading to the bottom row of the right column.
    for start, end in find_intervals(variables['Final_Icing_Flag']):
        # print(f"Final icing: {start_time}, {end_time}.")
        start_time, end_time = variables['Time_Start'][start], variables['Time_Start'][end]
        axes[3][1].axvspan(start_time, end_time, color='#FFCC99', alpha=0.2)
        
    axes[-1][0].set_xlabel("Time_SPM")  # Set x-label only on the last row
    axes[-1][1].set_xlabel("Time_SPM")  
    plt.tight_layout()
    plt.show()

   