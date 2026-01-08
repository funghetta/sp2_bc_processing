# -*- coding: utf-8 -*-
"""
Created on Mon Jan 27 14:20:33 2025

@author: eedward5

Example filename:
    Analog_1_240531_109-1.txt
    
Since there are sometimes weird and mysterious columns, I need to add some code that only does and 
extracts the expected columns (as determined by the data header).
"""

import os
import re
import pandas as pd

# Helper function to determine the correct number of columns
def get_expected_columns(file_path):
    with open(file_path, 'r') as f:
        header = f.readline().strip()
        # Split by commas and strip whitespace from each column name
        variable_names = [col.strip() for col in header.split(',')]
        return variable_names

def open_DAQ_files(folder_path):

    # Get a sorted list of all files in the folder
    files = sorted(f for f in os.listdir(folder_path) if f.endswith('.txt'))
    
    # Dictionary to store dataframes
    data_dict = {}
    
    # Helper variables
    date_to_rf = {}
    rf_count = 0
    
    # Iterate over files grouped by date
    for file in files:
        # Extract the date using regex
        match = re.search(r"_(\d{6})_", file)
        if match:
            date = match.group(1)
            # Assign RF number if date is new
            if date not in date_to_rf:
                rf_count += 1
                rf_key = f"RF{rf_count:02d}"
                date_to_rf[date] = rf_key
                data_dict[rf_key] = []  # Initialize an empty list for concatenation
    
            # Read the file into a dataframe
            file_path = os.path.join(folder_path, file)
            try:
                # Get the expected columns from the header
                expected_columns = get_expected_columns(file_path)
                # Use only the expected columns
                df = pd.read_csv(file_path, delimiter=",", usecols=range(len(expected_columns)), names=expected_columns, skiprows=1)
                df.columns = expected_columns
                print(f"Successfully read: {file}")
            except Exception as e:
                print(f"Error occurred while reading {file}: {e}")
            
            # Append dataframe to the corresponding RF key
            data_dict[date_to_rf[date]].append(df)
    
    # Concatenate all dataframes for each RF key
    for rf_key, df_list in data_dict.items():
        concatenated_df = pd.concat(df_list, ignore_index=True)
        
        # Rename the column 'eu23' to 'System pressure hPa'
        if 'eu23' in concatenated_df.columns:
            concatenated_df.rename(columns={'eu23': 'System pressure hPa'}, inplace=True)
            # Convert values from torr to hPa
            concatenated_df['System pressure hPa'] *= 1.33322368
            print(f"Changed 'eu' to 'System pressure hPa for {rf_key}.'")
        
        # Update the dictionary with the modified dataframe
        data_dict[rf_key] = concatenated_df
    
    # `data_dict` now contains the concatenated dataframes for each RF key
    
    return data_dict