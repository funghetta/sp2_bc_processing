# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 22:52:25 2025

@author: eedward5

Now I want to Adjust the inletflag and make a copy with each change. I will remake the excel spreadsheet(s) after creating these copies of the inlet flag.

Here is what I said to ChatGPT:

I have an hdf5 file with 20 groups and in each group is a dataset called 'InletFlag_LARGE_Rmv9999'. I want to create a copy of that dataset and do the following change on it. The new dataset can be 'InletFlag_1_10_Adj':

I want to start at 1. I want to check the dataset for instances when a single value is different than the four values two positions away from it in either direction. If this is the case, it should correct that value to match its neighbors. For example, if the flag goes 0 0 0 1 0 0 0, then it should correct that value to 0 0 0 0 0 0 0. If there is 1 1 0 1 1, it should correct that 0 to be a 1.

Next, if there are two values in a row, it should check the neighboring 6 positions (3 on each side) and correct the two values in the middle to match what is around them if all values around the 2 are the same.

Next it should look for instances of 3 values in a row (and look to the 8 neighbors), instances of 4 values (and 10 neighbors), all the way up until instances of 10 values with (22 neighbors), and replace the middle values if the neighboring values are all the same. 
"""

import numpy as np
import h5py
from numpy.lib.stride_tricks import sliding_window_view

def adjust_flag_1to10_neighbors(hdf5_filepath):
    with h5py.File(hdf5_filepath, "r+") as hdf:
        for group_name in hdf.keys():
            group = hdf[group_name]
            if "InletFlag_LARGE_Rmv9999" in group:
                data = group["InletFlag_LARGE_Rmv9999"][:]
    

                def correct_sequence(data, seq_length):
                    """Vectorized correction of sequences of `seq_length` in `data` based on surrounding values."""
                    data = data.copy()  # Work on a copy to preserve the original
                    window_size = 2 * seq_length + 2  # Number of neighbors to check
                
                    # Get a sliding window view of the data
                    extended_data = np.pad(data, (window_size//2, window_size//2), mode='edge')
                    sliding_windows = sliding_window_view(extended_data, window_size + seq_length)
                
                    # Extract the middle section and its neighbors
                    middle_values = sliding_windows[:, window_size//2 : window_size//2 + seq_length]
                    left_neighbors = sliding_windows[:, :window_size//2 - 1]
                    right_neighbors = sliding_windows[:, window_size//2 + seq_length:]
                
                    # Determine if all neighbors on both sides are the same
                    left_consistent = np.all(left_neighbors == left_neighbors[:, 0, None], axis=1)
                    right_consistent = np.all(right_neighbors == right_neighbors[:, 0, None], axis=1)
                
                    # Find indices where middle values should be replaced
                    mask = left_consistent & right_consistent & (middle_values[:, 0] != left_neighbors[:, 0])
                
                    # Apply correction
                    data[np.where(mask)[0]] = left_neighbors[mask, 0]
                
                    return data



                for seq_length in range(1, 11):  # Iterate from 1 to 10
                    # Change this so it uses the previously created dataset each time.
                    corrected_data = correct_sequence(data, seq_length)
                    group.create_dataset(f"InletFlag_{seq_length}_Adj", data=corrected_data, dtype="f8")


