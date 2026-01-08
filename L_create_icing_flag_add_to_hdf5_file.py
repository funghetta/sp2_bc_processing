# -*- coding: utf-8 -*-
"""
Created on Mon Feb  3 15:38:04 2025

@author: eedward5

I have an excel file and each sheet corresponds to a research flight. There are 20 flights. The spreadsheet has a column for Time_Start and Time_Stop. In each column are rows where the start and stop time indicate a period during the flight. I want to iterate through each of those periods.

Next I have an HDF5 file with twenty groups - one for each research flight. In each group is a dataset called 'Time_Start'. I want to create a time flag using the periods in the excel spreadsheet. The time flag will have the same number of rows as the HDF5 group datasets (like Time_Start). I want it to be a zero unless it is a period specificed by the excel spreadsheet. During the times aligned with the periods in the spreadsheet, the flag should be a 1. I also want to make the flag a 1 in the 5 seconds leading up to the period and in the 5 s after the period. 

"""
import os
import pandas as pd
import h5py
import numpy as np

def create_icing_flag(excel_path, hdf5_path):

    # Load the Excel file
    xl = pd.ExcelFile(excel_path)
    
    # Open the HDF5 file
    hdf5_file = "your_hdf5_file.h5"
    
    with h5py.File(hdf5_path, 'r+') as hdf:
        for flight in xl.sheet_names:
            df = xl.parse(flight) # read sheet
            
            periods = df[['Time Start', 'Time End']].values
            
            # Access the HDF5 group for the flight
            if flight in hdf:
                group = hdf[flight]
                
                # Load Time_Start dataset
                time_start = group['Time_Start'][:]
                
                # Initialize icing flag array
                icing_flag = np.zeros_like(time_start, dtype=int)
                # Apply the flagging logic
                for start, stop in periods:
                    mask = (time_start >= (start - 5)) & (time_start <= (stop + 5))
                    icing_flag[mask] = 1
                    
                if 'Icing_Flag' in group:
                    del group['Icing_Flag'] # Remove existing dataset if present
                group.create_dataset('Icing_Flag', data=icing_flag, dtype='i')
                    
                print(f"Processed flight: {flight}")

