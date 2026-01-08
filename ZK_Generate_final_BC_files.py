# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 10:28:06 2026

@author: eedward5

Functions to generate final data products for the ARCSIX BC files.
"""

import os
import re
import h5py
import numpy as np
from datetime import datetime
import pandas as pd


def get_time_coverage_strings(tkoff_land_info, date_str):
    """
    Returns CF-style time_coverage_start and time_coverage_end strings
    for a given flight date (YYYYMMDD).
    """

    # Ensure Date column is string YYYYMMDD
    df = tkoff_land_info.copy()
    df["Date"] = df["Date"].astype(str)

    row = df.loc[df["Date"] == date_str]

    if row.empty:
        raise ValueError(f"No takeoff/landing info found for date {date_str}")

    takeoff_time = row.iloc[0]["Takeoff Time"]
    landing_time = row.iloc[0]["Landing Time"]

    # Convert YYYYMMDD → YYYY-MM-DD
    date_fmt = datetime.strptime(date_str, "%Y%m%d").strftime("%Y-%m-%d")

    time_coverage_start = f"{date_fmt} {takeoff_time} UTC"
    time_coverage_end   = f"{date_fmt} {landing_time} UTC"

    return time_coverage_start, time_coverage_end


def extract_date_from_filename(hdf_file):
    """
    Extract YYYYMMDD date string from filename.
    Returns string like '20240528' or None if not found.
    """
    basename = os.path.basename(hdf_file)
    match = re.search(r'(\d{8})', basename)
    return match.group(1) if match else None

def write_dataset(
    dest_group,
    name,
    data,
    dims=None,
    attrs=None,
    fill_value=None,
):
    """
    Create or overwrite a dataset with attributes.
    """
    if name in dest_group:
        del dest_group[name]

    if fill_value is not None:
        data = np.asarray(data)
        data = np.where(np.isfinite(data), data, fill_value)

    dset = dest_group.create_dataset(
        name,
        data=data,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
    )

    if dims is not None:
        dset.attrs["dimensions"] = " ".join(dims)

    if attrs:
        for k, v in attrs.items():
            if v is not None:
                dset.attrs[k] = v
                
    if fill_value is not None:
        dset.attrs["_FillValue"] = fill_value

    return dset

def create_final_hdf(
    src_hdf_path,
    dest_hdf_path,
    datasets_to_move,
    global_attrs,
):
    """
    Create a CF-style final HDF5 file from a source HDF5.
    """

    with h5py.File(src_hdf_path, "r") as src, \
         h5py.File(dest_hdf_path, "w") as dst:
             
        # Write global attributes
        for k, v in global_attrs.items():
            if v is not None:
                dst.attrs[k] = v
             
        # -------------------------
        # Loop over groups
        # -------------------------
        for group_name, variables in datasets_to_move.items():
            grp = dst.require_group(group_name)
            
            # --- Create distribution coordinate if needed ---
            if any("distribution" in meta.get("dims", ()) for meta in variables.values()):
            
                if "Time_Start" in variables:
                    ts_src = variables["Time_Start"]["source"]
                    ts_data = src[ts_src][:]
                    n_dist = len(ts_data)

                    distribution_index = np.arange(n_dist, dtype=np.int32)
                
                    write_dataset(
                        dest_group=grp,
                        name="distribution",
                        data=distribution_index,
                        dims=("distribution",),
                        attrs={
                            "short_name": "distribution",
                            "long_name": "distribution index for BC size, mass, and coating thickness distributions as well as additional statistics relevant to these distributions",
                            "units": "unitless",
                            "coordinates": "distribution",
                            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCNumSizeDist, BCMassSizeDist, Dg_BCNumSizeDist, Dg_BCMassSizeDist, Sigma_g_BCNumSizeDist, Sigma_g_BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
                            "missing_value": -9999,
                            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
                        },
                    )
            

            for var_name, meta in variables.items():
                # --- Skip auto-generated distribution variable ---
                if meta.get("source") is None:
                    continue

                src_path = meta["source"]
                data = src[src_path][:]

                fill_value = meta.get("missing_value")

                attrs = {
                    k: v
                    for k, v in meta.items()
                    if k not in ["source", "dims"]
                }
                
                if attrs and "coordinates" in attrs:
                    if isinstance(attrs["coordinates"], (tuple, list)):
                        attrs["coordinates"] = " ".join(attrs["coordinates"])

                write_dataset(
                    dest_group=grp,
                    name=var_name,
                    data=data,
                    dims=meta.get("dims"),
                    attrs=attrs,
                    fill_value=fill_value,
                )

def create_paths_for_hdf_files(hdf5_folder, 
                               destination_folder, 
                               datasets_to_move, 
                               global_attrs,
                               tkoff_land_info,
                               target_files=None,
                               exclude_files=None
                               ):
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        
        # Get just the filename (no folder path)
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        
        # Get take off and landing time for this flight
        time_coverage_start, time_coverage_end = get_time_coverage_strings(tkoff_land_info, date_str)
        
        if date_str == '20240816':
            title = f'ARCSIX-LARGE-SP2_P3B_{date_str}_R0_L1'
        else:
            title = f'ARCSIX-LARGE-SP2_P3B_{date_str}_R0'
        
        file_global_attrs = global_attrs.copy()

        file_global_attrs["flight_start_date"] = date_str
        file_global_attrs["summary"] += date_str
        file_global_attrs["time_coverage_end"] = time_coverage_end
        file_global_attrs["time_coverage_start"] = time_coverage_start
        file_global_attrs["title"] = title
        
        out_filename = os.path.join(destination_folder, f'{title}.h5')
        create_final_hdf(hdf_file, out_filename, datasets_to_move, file_global_attrs)
        
        
        
        