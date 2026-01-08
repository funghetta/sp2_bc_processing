# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 16:44:27 2025

@author: eedward5

I just made a new column in 20 excel spreadsheets called 'Suggested_Corrected_Flag' 

I want to write a python code that iterates through the groups of an hdf5 file 
and reads the spreadsheet with the same name. It should take the column 
'Suggested_Corrected_Flag' and make sure it has the same size as 'Time_Start' 
in that same group. Then it should save the dataset to the group.

I need to modify this code because 'Suggested_Corrected_Flag' is not ever the 
same size as hdf5 dataset 'Time_Start'. In the excel file, "Suggested_Corrected_Flag' 
and 'Time_Mid' and "InletFlag_LARGE_Excel' have the same number of rows. I need to use 
'Time_Mid' in the excel file to merge 'Suggested_Corrected_Flag' 'InletFlag_LARGE_Excel' 
with 'Time_Start' in the HDF5 file. If there are times in 'Time_Start' that are not in 
'Time_Mid' we can just make the 'InletFlag_LARGE_Excel', and 'Suggested_Corrected_Flag' 
values NaN. Also, if there are any values of '-9999' in 'InletFlag_LARGE_Excel' or 
'Suggested_Corrected_Flag', these should be replaced with NaN. Once 'InletFlag_LARGE_Excel' 
and 'Suggested_Corrected_Flag' are of the same size as the hdf5 dataset 'Time_Start' 
I want to check that 'InletFlag_LARGE_Excel' is the same as dataset 'InletFlag_LARGE_Rmv9999'. 
If so, I want to add 'InletFlag_LARGE_Excel' and 'Suggested_Corrected_Flag' as datasets 
to the hdf5 file.
"""

import h5py
import pandas as pd
import numpy as np

def update_hdf5_with_excel(hdf5_filepath, excel_filepath):
    # Open the HDF5 file
    with h5py.File(hdf5_filepath, "r+") as hdf:
        # Load the Excel file
        xls = pd.ExcelFile(excel_filepath)
        
        # Iterate through the groups in HDF5
        for group_name in hdf.keys():
            if group_name in xls.sheet_names:  # Ensure a matching sheet exists
                df = pd.read_excel(xls, sheet_name=group_name)

                # Check if required columns exist in the Excel sheet
                required_cols = {'Time_Mid', 'Suggested_Corrected_Flag', 'InletFlag_LARGE_Excel'}
                if not required_cols.issubset(df.columns):
                    print(f"Missing required columns in sheet '{group_name}', skipping.")
                    continue
                
                # Read the dataset 'Time_Start' to determine required size
                time_start = hdf[group_name]['Time_Start'][:]
                inlet_flag_hdf5 = hdf[group_name]['InletFlag_LARGE_Rmv9999']
                
                # Replace -9999 with NaN in Excel data
                df['Suggested_Corrected_Flag'].replace(-9999, np.nan, inplace=True)
                df['InletFlag_LARGE_Excel'].replace(-9999, np.nan, inplace=True)
                
                # Merge based on nearest match of Time_Start to Time_Mid
                merged_df = pd.DataFrame({'Time_Start': time_start})
                merged_df = merged_df.merge(df[['Time_Mid', 'Suggested_Corrected_Flag', 'InletFlag_LARGE_Excel']], 
                                            left_on='Time_Start', right_on='Time_Mid', how='left')
                
                # Convert to NumPy arrays
                inlet_flag_excel = merged_df['InletFlag_LARGE_Excel'].to_numpy()
                suggested_corrected_flag = merged_df['Suggested_Corrected_Flag'].to_numpy()
                
                # Check if 'InletFlag_LARGE_Excel' matches 'InletFlag_LARGE_Rmv9999'
                if np.array_equal(inlet_flag_excel, inlet_flag_hdf5, equal_nan=True):
                    # Add datasets to HDF5 file
                    if "InletFlag_LARGE_Excel" in hdf[group_name]:
                        del hdf[group_name]["InletFlag_LARGE_Excel"]
                    hdf[group_name].create_dataset("InletFlag_LARGE_Excel", data=inlet_flag_excel, dtype="f8")

                    if "Suggested_Corrected_Flag" in hdf[group_name]:
                        del hdf[group_name]["Suggested_Corrected_Flag"]
                    hdf[group_name].create_dataset("Suggested_Corrected_Flag", data=suggested_corrected_flag, dtype="f8")

                    print(f"Updated 'InletFlag_LARGE_Excel' and 'Suggested_Corrected_Flag' in '{group_name}'.")
                else:
                    print(f"Skipping '{group_name}' - 'InletFlag_LARGE_Excel' does not match 'InletFlag_LARGE_Rmv9999'.")


