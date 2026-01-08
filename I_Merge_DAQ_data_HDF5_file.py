# -*- coding: utf-8 -*-
"""
Created on Mon Jan 27 15:30:13 2025

@author: eedward5
"""

import pandas as pd
import h5py

def merge_hdf5_daq_data(hdf5_file_path, data_dict):
    
    # Assuming `data_dict` is already populated with dataframes from the previous step
    # Example: data_dict = {"RF01": dataframe1, "RF02": dataframe2, ...}
    
    # Open the HDF5 file for reading and writing
    with h5py.File(hdf5_file_path, "r+") as hdf5_file:
        for key, df in data_dict.items():
            if key in hdf5_file:  # Ensure the HDF5 group exists
                group = hdf5_file[key]
    
                # Extract 'Time_Start' from the HDF5 group
                if "Time_Start" in group:
                    time_start = group["Time_Start"][:]  # Assuming it's a 1D array
                    # Create a dataframe for synchronization
                    hdf5_df = pd.DataFrame({"Time_Start": time_start})
    
                    # Synchronize 'time' with 'Time_Start'
                    if "time" in df.columns and "System pressure hPa" in df.columns:
                        # Merge 'System pressure hPa' into the HDF5 dataframe
                        merged_df = pd.merge_asof(
                            hdf5_df.sort_values("Time_Start"),
                            df[["time", "System pressure hPa"]].sort_values("time"),
                            left_on="Time_Start",
                            right_on="time",
                            direction="nearest"
                        )
                        
                        # Keep only rows where 'Time_Start' is present in merged_df
                        merged_df = merged_df[merged_df["Time_Start"].isin(hdf5_df["Time_Start"])]
                        
                        # Perform an inner join on 'Time_Start'
                        # This produced the same thing, so I can use it in the future.
                        # merged_df_2 = pd.merge(
                        #     hdf5_df.sort_values("Time_Start"),
                        #     df[["time", "System pressure hPa"]].sort_values("time"),
                        #     left_on="Time_Start",
                        #     right_on="time",
                        #     how="inner"  # Keep only exact matches
                        # )
                        # print(merged_df_2)
    
                        # Add 'System pressure hPa' as a new dataset in the HDF5 group
                        if "System pressure hPa" in group:
                            del group["System pressure hPa"]  # Remove if already exists
                        group.create_dataset(
                            "System pressure hPa",
                            data=merged_df["System pressure hPa"].fillna(0).to_numpy(),  # Handle NaN values if necessary
                            compression="gzip"
                        )
    
                        print(f"Updated group '{key}' with 'System pressure hPa'.")
    
        # Save and close the HDF5 file
    print("HDF5 file updated successfully.")