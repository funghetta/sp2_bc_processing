# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 20:14:50 2025

@author: eedward5
"""

import h5py
import pandas as pd
import os

def export_hdf5_to_csv(hdf5_files, output_csv_prefix):
    for hdf5_file in hdf5_files:
        with h5py.File(hdf5_file, 'r') as hdf:
            group_name = list(hdf.keys())[0]  # Assuming one group
            group = hdf[group_name]

            # Extract datasets
            time_start = group['Time_Start'][:]
            inlet_flag = group['InletFlag_LARGE_ZIEMBA'][:]

            # Create DataFrame
            df = pd.DataFrame({
                'Time_Start': time_start,
                'InletFlag_LARGE_ZIEMBA': inlet_flag
            })

            # Generate unique filename based on HDF5 filename
            hdf5_basename = os.path.splitext(os.path.basename(hdf5_file))[0]
            output_csv = f"{output_csv_prefix}_{hdf5_basename}.csv"

            df.to_csv(output_csv, index=False)
            print(f"Saved: {output_csv}")