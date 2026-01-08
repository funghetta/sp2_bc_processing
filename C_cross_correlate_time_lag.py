# -*- coding: utf-8 -*-
"""
Created on Tue Jan 14 14:25:34 2025

@author: eedward5

I asked ChatGPT:
    I have three time series: BC_mass, CO, and H2O. I want to ensure that BC_mass is aligned with CO and hopefully also H2O. The BC_mass time series has it's own time vector that may need to be adjusted so that peaks/trends in BC_mass line up with those in CO and H2O as well as possible.

The time series are all for an ~8-hour flight at 1 Hz resolution so there are ~20,000 points in each times series. They can look noisy so it is hard for me to look at it and see if there is a time delay in BC_mass. Is there a way to do this numerically? I was seeing some stuff about the cross-correlation method. Should I use that with smoothed data or the raw time series data?

ChatGPT responded:
    Yes, cross-correlation is a great approach to numerically identify and correct time lags between time series, and you can definitely apply it to align BC_mass with CO and H2O.

Steps for Aligning Time Series:
1. Use Cross-Correlation to Identify Lag
Cross-correlation works by shifting one signal relative to the other and calculating how well they match at each shift. The shift where the correlation is maximized indicates the time lag.

Here’s how you can apply it:

Choose a reference signal: Since you want to align BC_mass with CO and H2O, you can use CO as the reference (assuming it's well-timed with H2O).

Apply cross-correlation to find the lag between BC_mass and CO, and separately between BC_mass and H2O.

Shift the BC_mass time series by the identified lag to align it with the reference signals.

2. Smoothing the Data (Optional)
If the data is very noisy, smoothing can help to make the major trends more prominent and reduce the influence of small fluctuations. Use a 3-5 second moving average or a low-pass filter before applying cross-correlation, but be careful not to over-smooth (which might distort the lag).

Going to try without smoothing the data first
    
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

import matplotlib.pyplot as plt
import mplcursors
from decimal import Decimal

ftsz = 18

def cross_correlate_time_lag(hdf5_dict, merge_data):
    time_lag_results = {}
    correlation_results = {}
    
    for (hdf5_rf, hdf5_data), merge_data in zip(hdf5_dict.items(), merge_data.values()):
        
        bc_time = hdf5_data['Time_Mid']
        bc_mass = hdf5_data['BC_mass_toARCHIVE']
        
        bc_mass[bc_mass <= 0] = 1e-3
        
        start_time, end_time = bc_time.iloc[0], bc_time.iloc[-1]
        
        merge_time = merge_data['data']['Time_Start']
        merge_h2o = merge_data['data']['H2O_DLH_DISKIN']
        merge_alt = merge_data['data']['GPS_Altitude_BENNETT']
        merge_co = merge_data['data']['CO_ppm_DISKIN']
        
        # Create a mask to keep only the points within the bc_time range
        mask = (merge_time >= start_time) & (merge_time <= end_time)
        
        # Apply the mask to merge data
        merge_time_trimmed = merge_time[mask]
        merge_h2o_trimmed = merge_h2o[mask]
        merge_alt_trimmed = merge_alt[mask]
        merge_co_trimmed = merge_co[mask]

        fs = 1  # Sampling frequency (1 Hz)
        
        # Define the maximum lag in samples (2 minutes = 120 seconds)
        max_lag_samples = 120
        
        # Mask out NaN values in merge_co_trimmed and bc_mass
        valid_mask = ~np.isnan(merge_co_trimmed) & ~np.isnan(bc_mass)

        # Apply the mask to both series
        merge_co_trimmed_valid = merge_co_trimmed[valid_mask]
        bc_mass_valid = bc_mass[valid_mask]
        
        # Compute cross-correlation between BC_mass and CO
        correlation = correlate(merge_co_trimmed_valid, bc_mass_valid, mode='full')
        lags = np.arange(-len(bc_mass) + 1, len(merge_co_trimmed))
        
        # Find the indices of lags within the desired range
        lag_mask = (lags >= -max_lag_samples) & (lags <= max_lag_samples)
        restricted_correlation = correlation[lag_mask]
        restricted_lags = lags[lag_mask]
        
        # Find the lag with the highest correlation within the restricted range
        best_lag_index = np.argmax(restricted_correlation)
        best_lag = restricted_lags[best_lag_index]
        
        # Convert lag index to time in seconds
        time_lag = best_lag / fs
        print(f"Best lag: {best_lag} samples, or {time_lag:.2f} seconds")
        
        # Store the time lag in the results dictionary
        time_lag_results[hdf5_rf] = time_lag
        correlation_results[hdf5_rf] = restricted_correlation
        
        # Adjust bc_mass and bc_time based on best_lag
        if abs(best_lag) >= len(bc_mass):
            print(f"Skipping flight {hdf5_rf} due to large lag.")
            continue
        
        if best_lag > 0:  # Delay: trim the start of bc_mass and bc_time
            aligned_bc_mass = bc_mass[best_lag:]
            aligned_bc_time = bc_time[best_lag:]
        elif best_lag < 0:  # Advance: trim the end of bc_mass and bc_time
            aligned_bc_mass = bc_mass[:len(bc_mass) + best_lag]
            aligned_bc_time = bc_time[:len(bc_time) + best_lag]
        else:  # No lag, keep original
            aligned_bc_mass = bc_mass
            aligned_bc_time = bc_time
        
        # Create the plot
        fig, axs = plt.subplots(nrows=3, ncols=1, figsize=(10,10), sharex=True)
        # 1st Panel: merge_alt vs merge_time
        alt_line = axs[0].plot(merge_time_trimmed, merge_alt_trimmed, label="Altitude (m)",                 color='tab:orange')[0]
        axs[0].set_ylabel('Altitude (m)', fontsize=ftsz)
        # axs[0].set_title('GPS Altitude vs Time')
        axs[0].grid(True)
        
        # 2nd Panel: merge_co and merge_h2o vs merge_time
        ax2 = axs[1].twinx()  # Create a second y-axis for merge_h2o
        co_line = axs[1].plot(merge_time_trimmed, merge_co_trimmed, label="CO (ppm)", color='tab:green')[0]
        h2o_line = ax2.plot(merge_time_trimmed, merge_h2o_trimmed, label="DLH H2O (ppmv)", color='tab:blue')[0]
        axs[1].set_ylabel('CO (ppm)', color='tab:green', fontsize=ftsz)
        ax2.set_ylabel('DLH H2O (ppmv)', color='tab:blue', fontsize=ftsz)
        # axs[1].set_title('CO and H2O vs Time')
        axs[1].tick_params(axis='y', labelcolor='tab:green')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        axs[1].grid(True)
        
        # 3rd Panel: bc_mass vs bc_time (log scale on y-axis)
        ax4 = axs[2].twinx()
        bc_line_original = axs[2].plot(bc_time, bc_mass, label="Original BC mass (ng   m$^{-3}$)", color='black')[0]
        bc_line_new = ax4.plot(aligned_bc_time, aligned_bc_mass, label="New BC mass (ng m$^{-3}$)", color='tab:cyan')[0]
        axs[2].set_yscale('log')
        axs[2].set_ylim(1e-2, 1e3)
        axs[2].set_ylabel('Original BC Mass (ng m$^{-3}$)', fontsize=ftsz)
        
        ax4.set_yscale('log')
        ax4.set_ylim(1e-2, 1e3)
        ax4.set_ylabel('New BC Mass (ng m$^{-3}$)', fontsize=ftsz)
        
        axs[2].set_xlabel('Time', fontsize=ftsz)
        # axs[2].set_title('BC Mass vs Time (Log scale)')
        axs[2].grid(True)
        
        for ax in axs:
            ax.ticklabel_format(useOffset=False, style='plain', axis='x')  # Disable scientific notation
            
        # Create individual cursors for each line
        alt_cursor = mplcursors.cursor(alt_line, hover=False)
        co_cursor = mplcursors.cursor(co_line, hover=False)
        h2o_cursor = mplcursors.cursor(h2o_line, hover=False)
        bc_original_cursor = mplcursors.cursor(bc_line_original, hover=False) 
        bc_new_cursor = mplcursors.cursor(bc_line_new, hover=False)
            
        # Customize the annotation text for each cursor
        alt_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"Altitude\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        co_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"CO\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        h2o_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"H2O\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        bc_original_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"BC Mass\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        bc_original_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"BC Mass\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        plt.show()
        
        break
    
    return correlation_results, time_lag_results  # Return the dictionary of time lags


