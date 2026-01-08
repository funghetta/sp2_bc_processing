# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 11:24:24 2025

@author: eedward5

My message to ChatGPT:
    
Write a python code loops through all subfolders in a folder on my computer with names 
"20240528", "20240530", "20240531", etc. I will need to use the name of this 
folder later.

Open an HDF5 file in that folder titles "20240528x001_SP2_PBP.h5". Then in that 
HDF5 file there should be another folder called "ConcTser" and I need to open 
that and extract three variables of the same dimension: TimeCheck, TimeMid, and 
BC_mass_toARCHIVE.

I want to print out any instances where TimeCheck is NOT equal to 1. 

After extracting the arrays, I can save them in a dataframe and I can close the 
HDF5 file.

Next I want to navigate to a different directory in my computer and find the 
file that has the same date as the HDF5 file. For example, the files names 
appear as "arcsix-mrg1_p3b_20240528_RA_20250111T005352.ict". I want to open this 
file and send it to a function I have already written called 
"read_icartt_file(filename)" which returns variable_names and data. 

Explanation from ChatGPT:
    
Explanation:
Loop through subfolders:
The script loops through all subfolders in root_folder. It checks if each subfolder 
is a valid directory and has a name consisting of digits (assuming folder names 
represent dates like 20240528).

Open the HDF5 file:
It constructs the expected HDF5 file path and opens the file using h5py. It reads 
the ConcTser group and extracts the arrays for TimeCheck, TimeMid, and BC_mass_toARCHIVE.

Check TimeCheck values:
It iterates over the TimeCheck array and prints out any instances where the value 
is not equal to 1.

Create a DataFrame:
The extracted arrays are used to create a pandas DataFrame for further analysis.

Find the ICARTT file:
The script constructs a prefix for the ICARTT filename based on the subfolder 
name (which represents the date). It then searches for a matching file in 
icartt_folder and calls the read_icartt_file function.

Handle missing files:
If either the HDF5 file or the ICARTT file is not found, the script prints a 
message and continues to the next subfolder.  

    

Processes HDF5 files in subfolders and corresponding ICARTT files in another directory.

Parameters:
    hdf5_folder (str): Path to the root folder containing subfolders with HDF5 files.


"""

import os
import h5py
import pandas as pd
import numpy as np

def open_hdf5_return_dict(hdf5_folder, hdf5_file_ending, keys_to_extract, hdf5_subfolder = None, check_time_check = "No"):
    hdf5_dict = {}
    
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder)       
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            hdf5_filename = f"{subfolder}{hdf5_file_ending}.h5"
            hdf5_filepath = os.path.join(subfolder_path, hdf5_filename)
            
            if os.path.exists(hdf5_filepath):
                print(f"Processing HDF5 file: {hdf5_filepath}")
                
                # Open the HDF5 file and extract required variables
                with h5py.File(hdf5_filepath, 'r') as hdf:
                    try:
                        if hdf5_subfolder is not None:                           
                            group = hdf[hdf5_subfolder]
                            
                        else: 
                            group = hdf
                        
                        data_dict = {} # Make a new data dict for each date.
                        
                        for key in keys_to_extract:                           
                            var = group[key][:]  
                            var[var == -9999] =  np.nan  # Replace -9999 with NaN                                
                            data_dict[key] = var # Add variable to the dictionary
                           
                            if check_time_check == "Yes":
                                time_check = group["TimeCheck"][:]
                                # Print instances where TimeCheck is not equal to 1
                                for j, val in enumerate(time_check):
                                    if val != 1:
                                        print(f"TimeCheck not 1 at index {j}: {val}")
                                        
                        # Create a DataFrame from the dictionary
                        temp_df = pd.DataFrame(data_dict)                            
                        # print(temp_df.head()) # Display the first few rows
                        
                        # Store the DataFrame in the result dictionary
                        hdf5_dict[f"RF{i:02d}"] = temp_df
                        
                    except KeyError as e:
                        print(f"Missing group or variable in HDF5 file: {e}")
                        
            else:
                print(f"HDF5 file not found: {hdf5_filepath}")
                continue    
            
    return hdf5_dict    

# # Print the shape of each variable in the HDF5 group
# for key in group.keys():
#     dataset = group[key]
#     print(f"{key}: {dataset.shape}")                         
