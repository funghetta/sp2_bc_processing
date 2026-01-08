# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 13:36:17 2025

@author: eedward5

Bring in the HDF5 file and calculate the difference between system pressure and ambient pressure. Create an icing data flag and add that to the HDF5 file.

Then go plot the time series and color by the icing data flag.
"""

import pandas as pd
import h5py

def create_icing_flag(hdf5_filepath):
    with h5py.File(hdf5_filepath, 'r+') as hdf:
        for group_name in hdf.keys():
            group = hdf[group_name]
            
            amb_press = group['Static_Pressure_BENNETT'][:]
            syst_press = group['System pressure hPa'][:]
            
            # Calculate the difference (offset)
            diff = syst_press - amb_press # Note that system pressure should always be higher than ambient pressure unless there is icing
            
            # Convert to pandas Series to use diff method
            diff_series = pd.Series(diff)
            
            # Calculate the difference of differences
            diff_of_diff = diff_series.diff()
            
            # Define a threshold for detecting abrupt changes
            threshold = 5
            
            # Flag abrupt changes in the difference
            icing_flag = abs(diff_of_diff) > threshold
            
            # Flag when series1 becomes lower than series2
            lower_flag = syst_press < amb_press
            
            # Combine the flags
            final_icing_flag = icing_flag | lower_flag
            
            # Add 'System pressure hPa' as a new dataset in the HDF5 group
            if "Icing flag" in group:
                del group["Icing flag"]  # Remove if already exists
            group.create_dataset(
                "Icing flag",
                data=final_icing_flag.fillna(0).to_numpy(),  # Handle NaN values if necessary
                compression="gzip"
            )

            print(f"Updated group '{group_name}' with 'Icing flag'.")

    # Save and close the HDF5 file
print("HDF5 file updated successfully.")
            
            