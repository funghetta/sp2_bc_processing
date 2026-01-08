# -*- coding: utf-8 -*-
"""
Created on Mon Jan 20 16:13:12 2025

@author: eedward5

I want to iterate through the groups of my HDF5 file that correspond to different research flights.

I need to access different datasets and plot them against the Time_Start vector.

# I now want to make a time series with the following variables:
    # Cloud panel
    # Nevzerov TWC: TWC_wcm42, [g m-3]
    # FCDP LWC: lwc_LAWSON [g m-3]
    # 2DS IWC: iwc [g m-3]
    # H2O_DLH_DISKIN, ppm
    
    # Shaded by InletFlag_LARGE_ZIEMBA
    # Include a dotted line at 0.02 g/m3 after making sure all units are the same.
    
    # Aerosol panel
    # CNgt10nm_ZIEMBA - particle number concentration cm^-3
    # CNgt10nm_nonvol_ZIEMBA [cm-3]
    # Sc550_total_ZIEMBA [Mm-1]
    # BC_mass [ng m-3]
    
    # I also want to include a graph of system pressure and Static_Pressure_BENNETT (units of hPa)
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

def parse_flights(flights):
    """Parse the flights parameter to generate a list of flight numbers."""
    if isinstance(flights, list):  # Explicit list of flights
        return flights
    elif isinstance(flights, int):
        return [flights]
    elif flights == 'all':
        return None  # All flights
    else:
        raise ValueError("Invalid flights format. Use 'all', 'start:end', or a list of flight numbers.")

def time_series_cloud_aerosol_data(hdf5_filepath, dataset_names, varnames, time_dataset = "Time_Start", inlet_flag_dataset="InletFlag_LARGE_ZIEMBA", day_of_year_dataset = 'Day_Of_Year_BENNETT', icing_flag_dataset = 'Icing flag', flights = 'all'):
    
    """
    Creates four-paneled figures for each group in the HDF5 file, plotting specified datasets
    against time, and shades regions where InletFlag == 1.

    Parameters:
        filepath (str): Path to the HDF5 file.
        dataset_names (list): List of dataset names to plot (excluding time).
        time_dataset (str): Name of the time dataset (default: "Time_Start").
        inlet_flag_dataset (str): Name of the inlet flag dataset (default: "InletFlag_LARGE_ZIEMBA").
    """   
    
    # Open the HDF5 file
    with h5py.File(hdf5_filepath, 'r') as hdf:
        # Get list of flights to process
        flight_list = parse_flights(flights)
        
        if flight_list is None:
            for group_name in hdf.keys():
                make_figure_for_group(hdf, group_name, dataset_names, varnames, time_dataset = "Time_Start", inlet_flag_dataset="InletFlag_LARGE_ZIEMBA", day_of_year_dataset = 'Day_Of_Year_BENNETT')

        else:
            for rf in flight_list:
                group_name = f"RF{rf:02d}" # Add leading zero for single digits
                if group_name in hdf:
                    make_figure_for_group(hdf, group_name, dataset_names, varnames, time_dataset = "Time_Start", inlet_flag_dataset="InletFlag_LARGE_ZIEMBA", day_of_year_dataset = 'Day_Of_Year_BENNETT')
                else:
                    print(f"Warning: Group '{group_name}' not found in the HDF5 file.")
           
        
def find_intervals(flag_array):
    """
    Finds intervals where the flag array equals 1.

    Parameters:
        flag_array (array-like): The array containing flag values.

    Returns:
        list of tuples: Each tuple contains (start_index, end_index) for consecutive intervals.
    """
    intervals = []
    is_flagged = flag_array > 0
    start = None

    for i, flagged in enumerate(is_flagged):
        if flagged and start is None:
            start = i
        elif not flagged and start is not None:
            intervals.append((start, i - 1))
            start = None

    if start is not None:  # Handle case where the flag ends at the last index
        intervals.append((start, len(flag_array) - 1))

    return intervals

def doy_spm_to_datetime_vectorized(year, day_of_year, spm):
    """
    Converts day of year and seconds past midnight to a vector of datetime strings using vectorized operations.

    Parameters:
        year (int): The year to use for the date conversion.
        day_of_year (numpy.ndarray): Array of day of year values.
        spm (numpy.ndarray): Array of seconds past midnight.

    Returns:
        numpy.ndarray: An array of formatted date-time strings (e.g., "2024-01-01 00:00").
    """
    # Calculate the base datetime for January 1st of the given year
    base_date = np.datetime64(f"{year}-01-01T00:00:00")
    
    # Convert day of year to timedelta (subtract 1 because day 1 is the start)
    day_offsets = (day_of_year - 1).astype("timedelta64[D]")
    
    # Convert seconds past midnight to timedelta
    second_offsets = spm.astype("timedelta64[s]")
    
    # Add day offsets and second offsets to the base date
    full_dates = base_date + day_offsets + second_offsets

    # Convert to strings in the desired format
    datetime_strings = np.datetime_as_string(full_dates, unit="m")
    
    return datetime_strings

        
def make_figure_for_group(hdf, group_name, dataset_names, varnames, time_dataset = "Time_Start", inlet_flag_dataset="InletFlag_LARGE_ZIEMBA", day_of_year_dataset = 'Day_Of_Year_BENNETT', icing_flag_dataset = 'Icing flag'):
    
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
    # Extract the time dataset
    variables['Time_Start'] = group[time_dataset][:]
    num_rows = len(variables['Time_Start']) # Get the number of rows.
    
    # Extract the inlet flag dataset
    inlet_flag = group[inlet_flag_dataset][:] 
    
    # Extract day of year.
    day_of_year = group[day_of_year_dataset][:]
    year = 2024    
    datetime_strings = doy_spm_to_datetime_vectorized(year, day_of_year, variables['Time_Start'])
    
    icing_flag = group[icing_flag_dataset][:]
    
    first_datetime = datetime(year, 1, 1) + timedelta(days=day_of_year[0] - 1)
    print("First datetime:", first_datetime)
    
    # Extract the other datasets:
    # Extract the other datasets
    for var_name, dataset_name in zip(varnames, dataset_names):
        if dataset_name in group:  # Check if the primary dataset exists
            variables[var_name] = group[dataset_name][:]
        elif f"{dataset_name}_LAWSON" in group:  # Check for an alternate name
            variables[var_name] = group[f"{dataset_name}_LAWSON"][:]
            print(f"Using alternate dataset '{dataset_name}_LAWSON' for '{dataset_name}'.")
        else:
            # If variable name is not in group, I want to fill that column with NaN values.
            variables[var_name] = np.full(num_rows, np.nan) # Fill with NaNs
            print(f"Warning: Dataset '{dataset_name}' not found in group '{group.name}'.")
            
        # Handle invalid or missing values if the dataset was found
        if var_name in variables:
            variables[var_name][variables[var_name] < 0] = np.nan
    
    
    # Prepare the figure
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    # Get the date for the title in YYYYMMDD format
    # Assuming datetime_strings is a list or array of datetime objects or strings
    # If datetime_strings contains strings, we need to convert the first string to a datetime object
    date = datetime.strptime(str(datetime_strings[0]), "%Y-%m-%dT%H:%M")  # Adjust format if needed
    fig.suptitle(f"{group_name} {date.strftime('%Y%m%d')}")

    
    # Plot LWC values on one axis and H2O on the other.
    ax1 = axes[0].twinx() # Create a second y axis for H2O_DISKIN
    Nevzerov_line = axes[0].plot(variables['Time_Start'], variables['TWC_Nevzerov_gm3'], label='Nevzerov_LWC', color='tab:purple')[0]
    line_2DS = axes[0].plot(variables['Time_Start'], variables['IWC_2DS_gm3'], label='2DS_IWC', color='tab:green')[0]
    FCDP_line = axes[0].plot(variables['Time_Start'], variables['LWC_FCDP_gm3'], label='FCDP_LWC', color='tab:pink')[0]
    # Plot a horizontal line at 0.02 g/m3
    axes[0].axhline(y=0.02, color='black', linestyle='--', linewidth=lw)
    axes[0].set_ylabel('Water content (g m$^{-3}$)', color='tab:orange', fontsize=fs)
    axes[0].set_yscale('log')
    axes[0].set_ylim(1e-3, 3)
    axes[0].legend()
    
    
    H2O_line = ax1.plot(variables['Time_Start'], variables['H2O_DISKIN_ppm'], label='H2O_ppm', color='tab:blue')[0]
    ax1.set_ylabel('H2O (ppm)', color='blue', fontsize=fs)
    
    ax3 = axes[1].twinx() # Create a second axis for the aerosol data. Right will be for BC mass.
    CNgt10_line = axes[1].plot(variables['Time_Start'], variables['CNgt10_cm3'], label='CNgt10nm', color='tab:red')[0]
    CNgt10nonvol_line = axes[1].plot(variables['Time_Start'], variables['CNgt10_nonvol_cm3'], label='CNgt10nm_nonvol', color='tab:cyan')[0]
    axes[1].set_ylabel('cm$^{-3}$', color='tab:red', fontsize=fs)
    axes[1].set_yscale('log')
    axes[1].set_ylim(1e-3, 2e4)
    axes[1].legend()
    
    BC_line = ax3.plot(variables['Time_Start'], variables['BC_mass_ngm3'], label='BC_mass', color='black')[0]
    ax3.set_ylabel('BC mass (ng m$^{-3}$)', color='black', fontsize=fs)
    ax3.set_yscale('log')
    ax3.set_ylim(1e-3, 400)
    
    # Now plot altitude and scattering.
    ax4 = axes[2].twinx() # Create a second axis for altitude
    scat_line = axes[2].plot(variables['Time_Start'], variables['Sc550_Mm'], label='Scat550nm', color='tab:green')[0]
    axes[2].set_ylabel('Scat 550 nm (Mm$^{-1}$)', color='tab:green', fontsize=fs)
    axes[2].set_ylim(0, 40)
    
    alt_line = ax4.plot(variables['Time_Start'], variables['GPS_Alt_m'], label='Altitude (m)', color='black')[0]
    ax4.set_ylabel('GPS Altitude (m)', color='black', fontsize = fs)
    
    # Make plots of inlet flag and system and ambient pressure
    # Going to change this just a bit where I don't shade by CVI in the bottom panel and then I don't shade by icing inlet in any plot except for the last one.
    ax5 = axes[3].twinx() # Create another axis for Nevzerov line again
    inlet_flag_line = axes[3].plot(variables['Time_Start'], inlet_flag, label='InletFlag', color='black')[0]
    axes[3].set_ylabel('CVI inlet flag', color='black', fontsize=fs)
    axes[3].set_ylim(0, 1.2) 

    # Nevzerov_line2 = ax5.plot(variables['Time_Start'], variables['TWC_Nevzerov_gm3'], label='Nevzerov_LWC', color='tab:purple')[0]   
    # ax5.set_ylabel('Nevzerov TWC (g m$^{-3}$)', color='tab:purple', fontsize=fs) 
    # ax5.set_ylim(0, 1) 
    system_pressure_line = ax5.plot(variables['Time_Start'], variables['System pressure hPa'], label='System pressure', color='tab:blue')[0] 
    ambient_pressure_line = ax5.plot(variables['Time_Start'], variables['Ambient pressure hPa'], label='Ambient pressure', color='tab:red')[0]
    ax5.set_ylabel('Pressure (hPa)', color='black', fontsize=fs)
    ax5.set_ylim(1100, 300) 
    ax5.invert_yaxis() # Flip the y axis
    
    # Debugging: Print y-axis state
    print(f"Y-axis limits: {ax5.get_ylim()}")
    print(f"Y-axis inverted? {ax5.yaxis_inverted()}")
    
    ax5.legend()    
         
    # Shade regions where InletFlag > 1
    for start, end in find_intervals(inlet_flag):
        for ax in axes[:-1]:
            ax.axvspan(variables['Time_Start'][start], variables['Time_Start'][end], color='lightgrey', alpha=0.5)
            
    # Shade regions where Icing Flag > 1
    for start, end in find_intervals(icing_flag):
            axes[3].axvspan(variables['Time_Start'][start], variables['Time_Start'][end], color='tab:blue', alpha=0.2)   

    # Set common x-label   
    axes[-1].set_xlabel("Time_SPM")
    
    # Add an additionaly label to show date and time.
    ax6 = axes[-1].twiny()
    ax6.set_xlim(axes[-1].get_xlim()) # Align the secondary x-axis with the original time axis
    ax6.set_xticks(axes[-1].get_xticks())
    ax6.set_xticklabels(
    [create_spm_to_hhmm_func(first_datetime)(x, None) for x in axes[-1].get_xticks()],
    rotation=45, ha='right', fontsize=fs2
)
    
    # Function to synchronize the top x-axis with the bottom x-axis
    def sync_top_axis(event_ax):
        # Get the current x-axis limits of the primary axis
        x_min, x_max = event_ax.get_xlim()
        
        # Dynamically calculate new tick positions within the current zoomed range
        num_ticks = 16  # Number of ticks to display on the secondary axis
        tick_positions = np.linspace(x_min, x_max, num_ticks)  # Generate evenly spaced tick positions
        
        ax6.set_xlim(x_min, x_max)
        ax6.set_xticks(tick_positions)
        # Update tick labels
        tick_labels = [
            create_spm_to_hhmm_func(first_datetime)(x, None) for x in tick_positions
        ]
        ax6.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=10)
        
        # Reapply y-axis inversion for ax5
        ax5.invert_yaxis() # Flip the y axis
        
        # Redraw the canvas to apply the updated labels
        fig.canvas.draw_idle()
        
        # Reapply y-axis inversion for ax5
        ax5.invert_yaxis() # Flip the y axis
    
    # Connect the synchronization function to the bottom axis
    axes[-1].callbacks.connect('xlim_changed', lambda event: sync_top_axis(axes[-1]))
    
    # Synchronize zooming across all subplots
    def on_zoom(event):
        if event.inaxes in axes:  # Check if the zoom happened in any subplot
            for ax in axes:
                if ax != event.inaxes:
                    ax.set_xlim(event.inaxes.get_xlim())
                    # ax.set_ylim(event.inaxes.get_ylim())  # Optional: synchronize y-axis zoom too
            # Update the secondary x-axis manually
            sync_top_axis(event.inaxes)
            
            # Reapply y-axis inversion for ax5
            ax5.invert_yaxis()
            ax5.invert_yaxis() # Flip the y axis
            fig.canvas.draw_idle()
            # Reapply y-axis inversion for ax5
            ax5.invert_yaxis() # Flip the y axis
    
    # Connect the zoom event
    fig.canvas.mpl_connect('button_release_event', on_zoom)
    
        
    # Now want to add cursors to several lines:
    for ax in axes:
        ax.ticklabel_format(useOffset=False, style='plain', axis='x')  # Disable scientific notation
        
    # Create a list of cursors for all lines
    lines_and_labels = [
        (Nevzerov_line, "Nevzerov TWC"),
        (line_2DS, "2DS IWC"),
        (FCDP_line, "FCDP LWC"),
        (H2O_line, "H2O"),
        (CNgt10_line, "CNgt10nm"),
        (CNgt10nonvol_line, "CNgt10nmNV"),
        (BC_line, "BC Mass"),
        (scat_line, "Scat550"),
        (alt_line, "Altitude"),
        (inlet_flag_line, "Inlet flag"),
        (system_pressure_line, "Sys pres"),
        (ambient_pressure_line, "Amb pres"),
    ]
    
    # Create cursors for each line
    for line, label in lines_and_labels:
        cursor = mplcursors.cursor(line, multiple=True, highlight=False, hover=False)
        cursor.connect("add", lambda sel, lbl=label: sel.annotation.set_text(
            f"{lbl}\nx: {Decimal(sel.target[0]):.2f}\ny: {sel.target[1]:.2f}"))
        
        # Nevzerov_cursor2.connect("add", lambda sel: sel.annotation.set_text(
        #     f"Nev TWC\nx: {Decimal(sel.target[0]):.2f}\ny: {sel.target[1]:.2f}"))
    
    

    # Save the figure
    plt.tight_layout()
    plt.draw()
    ax5.invert_yaxis()  # Ensure inversion is applied just before displaying
    plt.savefig(f"{group_name}_plot.png")
    plt.show()
    
                
    print(f"Max 2DS IWC value for {group} is {np.nanmax(variables['IWC_2DS_gm3'])}.")
    
def print_HDF5_datasets(hdf5_filepath, flights='all'):

 with h5py.File(hdf5_filepath, 'r') as hdf: 
    # Get list of flights to process
    flight_list = parse_flights(flights)
    
    if flight_list is None:
        for group_name in hdf.keys():            
            print(f"Datasets in group '{group_name}':")
            group = hdf[group_name]
            for name, item in group.items():
                if isinstance(item, h5py.Dataset):
                    print(f" - {name}")            

    else:
        for rf in flight_list:
            group_name = f"RF{rf:02d}" # Add leading zero for single digits
            if group_name in hdf:
                print(f"Datasets in group '{group_name}':")
                group = hdf[group_name]
                for name, item in group.items():
                    if isinstance(item, h5py.Dataset):
                        print(f" - {name}") 
    