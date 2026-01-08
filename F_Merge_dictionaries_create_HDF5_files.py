# -*- coding: utf-8 -*-
"""
Created on Fri Jan 17 16:00:07 2025

@author: eedward5

This code combines the Merge dictionary with the dictionary for 2DS data.
"""

import pandas as pd
import h5py
import numpy as np

def merge_dictionaries(dict1, dict2):
    # Initialize a new dictionary to store the merged results
    merged_dict = {}

    # Get the keys from the dictionaries
    keys1 = list(dict1.keys())
    keys2 = list(dict2.keys())

    # Iterate over the first 19 keys
    for i, (key1, key2) in enumerate(zip(keys1[:19], keys2), start = 1):
        # Create new key 
        new_key = f"RF{i:02d}"
        # Merge the dataframes based on the 'Time_Start' column
        df1 = dict1[key1]['data']
        df2 = dict2[key2]['data']
        merged_df = pd.merge(df1, df2, on='Time_Start', how='left')

        # Add the merged DataFrame to the new dictionary
        merged_dict[new_key] = {'data': merged_df}

    # For the 20th key, add it directly from dict1
    if len(keys1) == 20:
        key20 = keys1[19]
        merged_dict['RF20'] = dict1[key20]

    return merged_dict

def print_contents_of_hdf5_file(hdf5_filepath):
    with h5py.File(hdf5_filepath, "r") as hdf:
    # Print all groups and datasets in the HDF5 file
        def print_hdf5_structure(group, indent=0):
            for key in group:
                item = group[key]
                if isinstance(item, h5py.Group):
                    print("  " * indent + f"Group: {key}")
                    print_hdf5_structure(item, indent + 1)
                elif isinstance(item, h5py.Dataset):
                    print("  " * indent + f"Dataset: {key} | Shape: {item.shape} | Dtype: {item.dtype}")
        
        print("HDF5 File Structure:")
        print_hdf5_structure(hdf)

def create_hdf5_file(hdf5_filepath, merged_dict):
    with h5py.File(hdf5_filepath, "w") as hdf:
        def save_to_hdf5(group, dictionary):
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    # Handle the sub-dictionary
                    if "data" in value: # Check for the data key
                        data_group = group.create_group(key) # Create a group for each RF
                        df = value["data"]
                        for col in df.columns:
                            data_group.create_dataset(col, data=df[col].values)
                    else:
                        # Handle other nested dictionaries
                        subgroup = group.create_group(key)
                        save_to_hdf5(subgroup, value)
                        
                else:
                    # Save arrays or other compatible data types
                    group.create_dataset(key, data=value)
        save_to_hdf5(hdf, merged_dict)
        print_contents_of_hdf5_file(hdf5_filepath)

    print(f"Dictionary saved to {hdf5_filepath}")


