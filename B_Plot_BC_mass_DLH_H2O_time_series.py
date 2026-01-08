# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 16:40:36 2025

@author: eedward5

I asked ChatGPT:
  is it possible to make a live figure in python where I can check if peaks for 
  different variables in a time series are occurring at the same time? It would 
  be great if I could have a live cursor to figure out if the peaks are offset 
  in time at all.  
  
ChatGPT response:
  
    Yes, it's absolutely possible to create a live, interactive figure in Python 
    for analyzing peaks in time series data! You can use matplotlib for plotting, 
    scipy.signal for peak detection, and matplotlib.widgets for interactive features 
    like cursors.

Goal:
Plot multiple time series.
Detect and highlight peaks.
Add an interactive cursor that allows you to inspect whether peaks are aligned 
in time or offset.
Solution Overview:
matplotlib: For plotting the time series.
scipy.signal.find_peaks: For detecting peaks in the time series.
matplotlib.widgets.Cursor: For adding a live cursor to inspect peaks.
Optional: Use blit for faster updates in live plots if working with real-time data.
"""

import numpy as np
import matplotlib.pyplot as plt
import mplcursors
from decimal import Decimal
fs = 20

def plot_BC_mass_DLH_time_ser(hdf5_dict, merge_data):
    
    for (hdf5_rf, hdf5_data), merge_data in zip(hdf5_dict.items(), merge_data.values()): 
        bc_time = hdf5_data['Time_Mid']
        bc_mass = hdf5_data['BC_mass_toARCHIVE']
        
        bc_mass[bc_mass <= 0] = 1E-3
        
        merge_time = merge_data['data']['Time_Start']
        merge_h2o = merge_data['data']['H2O_DLH_DISKIN']
        merge_alt = merge_data['data']['GPS_Altitude_BENNETT']
        merge_co = merge_data['data']['CO_ppm_DISKIN']
        
        # Create the plot
        fig, axs = plt.subplots(nrows=3, ncols=1, figsize=(10,10), sharex=True)
        
        # 1st Panel: merge_alt vs merge_time
        alt_line = axs[0].plot(merge_time, merge_alt, label="Altitude (m)", color='tab:orange')[0]
        axs[0].set_ylabel('Altitude (m)', fontsize=fs)
        # axs[0].set_title('GPS Altitude vs Time')
        axs[0].grid(True)
        
        # 2nd Panel: merge_co and merge_h2o vs merge_time
        ax2 = axs[1].twinx()  # Create a second y-axis for merge_h2o
        co_line = axs[1].plot(merge_time, merge_co, label="CO (ppm)", color='tab:green')[0]
        h2o_line = ax2.plot(merge_time, merge_h2o, label="DLH H2O (ppmv)", color='tab:blue')[0]
        axs[1].set_ylabel('CO (ppm)', color='tab:green', fontsize=fs)
        ax2.set_ylabel('DLH H2O (ppmv)', color='tab:blue', fontsize=fs)
        # axs[1].set_title('CO and H2O vs Time')
        axs[1].tick_params(axis='y', labelcolor='tab:green')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        axs[1].grid(True)
        
        # 3rd Panel: bc_mass vs bc_time (log scale on y-axis)
        bc_line = axs[2].plot(bc_time, bc_mass, label="BC mass (ng m$^{-3}$)", color='black')[0]
        axs[2].set_yscale('log')
        axs[2].set_ylabel('BC Mass (ng m$^{-3}$)', fontsize=fs)
        axs[2].set_xlabel('Time', fontsize=fs)
        # axs[2].set_title('BC Mass vs Time (Log scale)')
        axs[2].grid(True)
        
        for ax in axs:
            ax.ticklabel_format(useOffset=False, style='plain', axis='x')  # Disable scientific notation
            
        # Create individual cursors for each line
        alt_cursor = mplcursors.cursor(alt_line, hover=False)
        co_cursor = mplcursors.cursor(co_line, hover=False)
        h2o_cursor = mplcursors.cursor(h2o_line, hover=False)
        bc_cursor = mplcursors.cursor(bc_line, hover=False)    
            
        # Customize the annotation text for each cursor
        alt_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"Altitude\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        co_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"CO\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        h2o_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"H2O\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        bc_cursor.connect("add", lambda sel: sel.annotation.set_text(
            f"BC Mass\nx: {Decimal(sel.target[0]):f}\ny: {sel.target[1]:.2f}"))
        
        # cursor = mplcursors.cursor([alt_line, co_line, h2o_line, bc_line], hover=True)

        # # Customize the annotation text
        # @cursor.connect("add")
        # def on_add(sel):
        #     sel.annotation.set_text(
        #         f"x: {int(sel.target[0])}\n"
        #         f"y: {sel.target[1]:.2f}"
        #     )


        
        # Add a title and legend
        fig.suptitle(f"{hdf5_rf}", fontsize=fs)
        fig.tight_layout()
        
        # Display the plot and block until it's closed
        #plt.show(block=True)
        plt.show()
        
        # break # Stop after first iteration