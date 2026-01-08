# -*- coding: utf-8 -*-
"""
Created on Wed Jan 15 14:47:51 2025

@author: eedward5

Here, I want to open two time vectors in the HDF5 files. 
First open TimeVar in YYYYMMDDx001_SP2. Convert it to seconds past midnight.

Here is how the Igor code handled this:
    Calculate the seconds between January 1, 1904 at 12:00 A.M. until 12:00 A.M. on the day of the flight.
    Subtract this value from TimeVar, this should give me seconds past midnight for the PBP data.
    
    For the PBP:ConcTser data I need to subtract the seconds between Jan 1, 1904 
    to data of the flight at 12:00 A.M. from Time_1Hz. This will give me SPM for 
    the variables in ConcTser that have not been trimmed to take off and landing 
    like BC_mass_toARCHIVE has been.
    Time_1Hz is TimeCtr rounded.
    
"""

import os
import h5py
import pandas as pd
from datetime import datetime, timedelta

def seconds_since_1904(date_str):
    """
    Calculate the number of seconds that have passed since January 1, 1904, at midnight.
    
    Args:
        date_str (str): Date in "YYYYMMDD" format.
        
    Returns:
        int: Number of seconds since January 1, 1904, at midnight.
    """
    # Parse the input string into a datetime object
    date = datetime.strptime(date_str, "%Y%m%d")
    
    # Define the epoch (January 1, 1904, at midnight)
    epoch = datetime(1904, 1, 1)
    
    # Calculate the difference in seconds, ignoring time of day (use date only)
    delta = date - epoch
    return int(delta.total_seconds())

def write_hdf5_dataset(file_path, dataset_name, data):
    """Helper function to write a dataset to an HDF5 file."""
    with h5py.File(file_path, 'a') as hdf:
        if dataset_name in hdf:
            del hdf[dataset_name]  # Delete existing dataset to avoid duplication
        hdf.create_dataset(dataset_name, data=data)


def convert_time_to_SPM(hdf5_folder):
    
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            seconds_since_date = seconds_since_1904(subfolder)
            
            hdf5_filename_SP2 = f"{subfolder}x001_SP2.h5"
            hdf5_filepath_SP2 = os.path.join(subfolder_path, hdf5_filename_SP2)
            
            hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            hdf5_filepath_PBP = os.path.join(subfolder_path, hdf5_filename_PBP)
            
            # Find the file that ends with "_HK.h5"
            hdf5_filename_HK = None
            for file in os.listdir(subfolder_path):
                if file.endswith("_HK.h5"):
                    hdf5_filename_HK = file
                    break  # Stop once we find the first match
            
            if hdf5_filename_HK:
                hdf5_filepath_HK = os.path.join(subfolder_path, hdf5_filename_HK)
            else:
                hdf5_filepath_HK = None  # Handle cases where no matching file is found
            
            if os.path.exists(hdf5_filepath_SP2) and os.path.exists(hdf5_filepath_PBP) and os.path.exists(hdf5_filepath_HK):
                print(f"Processing HDF5 files: {hdf5_filepath_SP2}, {hdf5_filepath_PBP}, and {hdf5_filepath_HK}")
                
                # Open the HDF5 file and extract required variables
                # Get DateVar first
                with h5py.File(hdf5_filepath_SP2, 'r') as hdf:                        
                        timedate_var = hdf['TimeDate'][:]                        
                        timedate_spm = timedate_var - seconds_since_date
                        
                with h5py.File(hdf5_filepath_PBP, 'r') as hdf:                        
                        time1Hz_var = hdf['ConcTser']['Time_1Hz'][:]
                        time1Hz_spm = time1Hz_var - seconds_since_date
                        
                with h5py.File(hdf5_filepath_HK, 'r') as hdf:                        
                        timestamp_var = hdf['TimeStamp'][:]
                        timestamp_spm = timestamp_var - seconds_since_date
                        
                # Write the calculated datasets back to their respective files
                write_hdf5_dataset(hdf5_filepath_SP2, 'TimeDate_SPM', timedate_spm)
                write_hdf5_dataset(hdf5_filepath_PBP, 'Time1Hz_SPM', time1Hz_spm) 
                # Add the time stamp for each particle to PBP folder so it will 
                # be easier to work with PBP data and to create 1 Hz data products                       
                write_hdf5_dataset(hdf5_filepath_PBP, 'TimeStamp_EachParticle', timedate_spm)
                write_hdf5_dataset(hdf5_filepath_HK, 'TimeStamp_SPM', timestamp_spm)
                
                print(f"First few rows of {hdf5_filename_SP2}")
                print(timedate_spm[:5]) # Display the first 5 elements
                
                print(f"First few rows of {hdf5_filename_PBP}")
                print(time1Hz_spm[:5]) # Display the first 5 elements 

                print(f"First few rows of {hdf5_filename_HK}")
                print(timestamp_spm[:5]) # Display the first 5 elements                                       
                               
    return