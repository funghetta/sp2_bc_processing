# -*- coding: utf-8 -*-
"""
Created on Tue Feb 11 13:44:11 2025

@author: eedward5
"""

import h5py
import numpy as np
import pandas as pd
import os

def find_short_sequences(hdf5_filepath, output_excel, max_length, inlet_flag_name):
    writer = pd.ExcelWriter(output_excel, engine='openpyxl', mode='w')

    with h5py.File(hdf5_filepath, 'r') as hdf:
        for group_name in hdf.keys():  # Iterate over all flight groups (RF01, RF02, etc.)
            group = hdf[group_name]
            inlet_flag = group[inlet_flag_name][:]  # Raw inlet flag data that has been cleaned for -9999
            time_start = group['Time_Start'][:]

            def find_sequences(inlet_flag, max_length, value, min_length=1):
                """
                Find sequences where `inlet_flag` equals `value` and return start/end indices,
                handling NaN values properly.

                Args:
                    inlet_flag (np.array): The array of inlet flag values.
                    value (float): The value to search for (e.g., 0 or 1).
                    min_length (int): Minimum length of a valid sequence.
                    max_length (int): Maximum length of a valid sequence.

                Returns:
                    start_idx, end_idx, lengths (arrays of indices)
                """
                is_target = np.isfinite(inlet_flag) & (inlet_flag == value)  # Ignore NaN values
                diff = np.diff(np.concatenate(([False], is_target, [False])).astype(int))

                start_idx = np.where(diff == 1)[0]  # Start of sequences
                end_idx = np.where(diff == -1)[0]  # End of sequences

                # Compute sequence lengths
                lengths = end_idx - start_idx

                # Filter sequences based on min/max length criteria
                valid = (lengths >= min_length) & (lengths <= max_length)

                return start_idx[valid], end_idx[valid], lengths[valid]

            # Find short sequences of 1s (< 10 in a row)
            start_1, end_1, len_1 = find_sequences(inlet_flag, max_length, value=1, min_length=1)

            # Find short sequences of 0s (< 10 in a row)
            start_0, end_0, len_0 = find_sequences(inlet_flag, max_length, value=0, min_length=1)

            # Store results for this group
            results = []

            # Record short 1 sequences
            for s, e, l in zip(start_1, end_1, len_1):
                results.append([group_name, time_start[s], time_start[e-1], 1, l])

            # Record short 0 sequences
            for s, e, l in zip(start_0, end_0, len_0):
                results.append([group_name, time_start[s], time_start[e-1], 0, l])

            # Convert to DataFrame
            df = pd.DataFrame(results, columns=["Group", "Time_at_Start", "Time_at_End", "Value", "Number of Values"])

            # Sort DataFrame by "Time_at_Start"
            df = df.sort_values(by="Time_at_Start")

            # Write to a new sheet in the Excel file
            df.to_excel(writer, sheet_name=group_name, index=False)

    # Save the Excel file
    writer.close()
    print(f"Excel file saved to {output_excel}")


def find_short_sequences_from_dict(inlet_dict, output_excel, max_length, inlet_flag_name):
    writer = pd.ExcelWriter(output_excel, engine='openpyxl', mode='w')
 
    for rf_key, data_dict in inlet_dict.items():
        data = data_dict['data']
        inlet_flag = data[inlet_flag_name]
        time_mid = data['Time_Mid']

        def find_sequences(inlet_flag, max_length, value, min_length=1):
            """
            Find sequences where `inlet_flag` equals `value` and return start/end indices,
            handling NaN values properly.

            Args:
                inlet_flag (np.array): The array of inlet flag values.
                value (float): The value to search for (e.g., 0 or 1).
                min_length (int): Minimum length of a valid sequence.
                max_length (int): Maximum length of a valid sequence.

            Returns:
                start_idx, end_idx, lengths (arrays of indices)
            """
            is_target = np.isfinite(inlet_flag) & (inlet_flag == value)  # Ignore NaN values
            diff = np.diff(np.concatenate(([False], is_target, [False])).astype(int))

            start_idx = np.where(diff == 1)[0]  # Start of sequences
            end_idx = np.where(diff == -1)[0]  # End of sequences

            # Compute sequence lengths
            lengths = end_idx - start_idx

            # Filter sequences based on min/max length criteria
            valid = (lengths >= min_length) & (lengths <= max_length)

            return start_idx[valid], end_idx[valid], lengths[valid]

        # Find short sequences of 1s (< 10 in a row)
        start_1, end_1, len_1 = find_sequences(inlet_flag, max_length, value=1, min_length=1)

        # Find short sequences of 0s (< 10 in a row)
        start_0, end_0, len_0 = find_sequences(inlet_flag, max_length, value=0, min_length=1)

        # Store results for this group
        results = []

        # Record short 1 sequences
        for s, e, l in zip(start_1, end_1, len_1):
            results.append([rf_key, time_mid[s], time_mid[e-1], 1, l])

        # Record short 0 sequences
        for s, e, l in zip(start_0, end_0, len_0):
            results.append([rf_key, time_mid[s], time_mid[e-1], 0, l])

        # Convert to DataFrame
        df = pd.DataFrame(results, columns=["Group", "Time_at_Start", "Time_at_End", "Value", "Number of Values"])

        # Sort DataFrame by "Time_at_Start"
        df = df.sort_values(by="Time_at_Start")

        # Write to a new sheet in the Excel file
        df.to_excel(writer, sheet_name=rf_key, index=False)

    # Save the Excel file
    writer.close()
    print(f"Excel file saved to {output_excel}")