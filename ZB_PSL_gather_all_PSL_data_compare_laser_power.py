# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 17:06:59 2025

@author: eedward5

This function will work with PSLs to calculate the laser power.
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import difflib
from scipy.optimize import curve_fit
import h5py
from datetime import datetime, timedelta
from matplotlib.gridspec import GridSpec

import W0_General_plotting_and_statistics_for_particle_traces as trace_info

def fit_power_law_pslsize_220power(psl_diam, power_rel_220, max_size=350):
    fs = 14
    def powerlaw(x, a, b):
        return a * np.power(x, b)
    
    def fit_powerlaw_nonlinear(x, y):
        popt, pcov = curve_fit(powerlaw, x, y, maxfev=10000)
        a, b = popt
        residuals = y - powerlaw(x, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - (ss_res / ss_tot)
        return a, b, r2
    
    x = np.array(psl_diam)
    y = np.array(power_rel_220)
    a, b, r2 = fit_powerlaw_nonlinear(x, y)
    y_fit = a*np.power(x, b)
    y_269 = a*np.power(269, b)
    y_1000 = a*np.power(1000,b)
    
    subset_indices = np.where(x <= max_size)[0]
    x_subset = x[subset_indices]
    y_subset = y[subset_indices]    
    a_subset, b_subset, r2_subset = fit_powerlaw_nonlinear(x_subset, y_subset)
    y_subset_fit = a_subset*np.power(x_subset, b_subset)
    y_subset_269 = a_subset*np.power(269, b_subset)     
    
    fig, axs = plt.subplots(1,2, figsize=(14,12), constrained_layout=True)
    axs=axs.flatten()
    
    axs[0].plot(x,y,"o-", color='black',label='Schwarz et al. (2010)')
    axs[0].plot(x,y_fit,color='blue',label='Power law fit')
    axs[0].plot(269,y_269,'ro',label='269 nm')
    axs[0].plot(1000,y_1000,'ro',label='1000 nm')
    axs[0].text(0.01,0.99,f'y = {a:.3f} * x ^ {b:.3f}\nR² = {r2:.3f}\nx = 269, y = {y_269:.2f}', 
                fontsize=fs, ha='left', va='top', 
                transform=axs[0].transAxes)
    axs[0].set_title('Considering all diameters')
    axs[0].set_xlim(x[0]-20, 1020) # x[-1]+20)
    axs[0].legend(loc="upper center")
    axs[0].set_xlabel('PSL diam (nm)', fontsize=fs)
    axs[0].set_ylabel('Power relative to 220 nm PSL', fontsize=fs)
    
    axs[1].plot(x_subset,y_subset,"o-", color='black',label='Schwarz et al. (2010)')
    axs[1].plot(x_subset,y_subset_fit,color='blue',label='Power law fit')
    axs[1].plot(269,y_subset_269,"ro", label='269 nm')
    axs[1].text(0.01,0.99,f'y = {a_subset:.3f} * x ^ {b_subset:.3f}\nR² = {r2_subset:.3f}\nx = 269, y = {y_subset_269:.2f}', 
                fontsize=fs, ha='left', va='top', 
                transform=axs[1].transAxes)
    axs[1].set_title(f'Considering {x_subset[0]} to {x_subset[-1]} nm')
    axs[1].set_xlim(x_subset[0]-20, x_subset[-1]+20)
    axs[1].legend(loc="upper center")
    axs[1].set_xlabel('PSL diam (nm)', fontsize=fs)
    axs[1].set_ylabel('Power relative to 220 nm PSL', fontsize=fs)
    
    plt.show()

def hist_peak_ht_psl_diam(plot_config, psl_netcdf_file, plot_title, diams, normalize=False, bins=1000, bin_range = (0,64000), ch='ch0', skip=5):
    fs = 16
    fs2 = 12
    ch_string_map = plot_config['ch_string_map']
    min_peak_heights = plot_config['min_peak_heights']
    ch_str = ch_string_map[ch]
    min_peak_ht = min_peak_heights[ch_str]
    bin_edges = np.linspace(bin_range[0], bin_range[1], bins + 1)
    n_subplots = len(diams)
    
    if n_subplots == 1:
        fig, ax = plt.subplots(figsize=(6,4), constrained_layout=True)
        axs = [ax] # Make it a list so I can iterate.
    else: 
        n_cols = 3
        n_rows = int(np.ceil(n_subplots / n_cols))
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(12,4*n_rows), constrained_layout=True)        
        axs = axs.flatten()
    
    fig.suptitle(f'{plot_title} - {ch}', fontsize=fs, fontweight='bold')
        
    with xr.open_dataset(psl_netcdf_file) as ds:
        pkht = ds[f'PkHt_{ch}'].values
        psl_diam = ds['DMA diameter nm'].values
    
    valid_indices = np.where(pkht > min_peak_ht)[0]
    pkht_valid = pkht[valid_indices]
    psl_diam_valid = psl_diam[valid_indices]
    
    subsets = []
    for i, diam in enumerate(diams):
        diam_indices = np.where(psl_diam_valid == diam)[0]
        subsets.append(pkht_valid[diam_indices])
        print(f'Max peak height for {diam}: {np.nanmax(pkht_valid[diam_indices]):.2f}')
        
    all_data = np.concatenate(subsets)    
    if not normalize:
        counts,_ = np.histogram(all_data, bins=bins)
        y_max = counts.max()*1.1 
    else:
        y_max = None
        
    for i, (diam, data) in enumerate(zip(diams, subsets)):
        data = data[~np.isnan(data)]
        if data.size == 0:
            axs[i].set_title(f"{diam} nm (no data)", fontsize=fs2, fontweight='bold')
            axs[i].axis("off")
            continue
        
        N = data.size
        counts, edges = np.histogram(data, bins=bin_edges, density=normalize)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        counts_trimmed = counts[skip:-skip]
        bin_centers_trimmed = bin_centers[skip:-skip]
        
        if counts_trimmed.size > 0:
            mode_val = bin_centers_trimmed[np.argmax(counts_trimmed)]
        else:
            mode_val = np.nan
        
        axs[i].hist(data, bins=bin_edges, color='steelblue', alpha=0.7, 
                    density=normalize, edgecolor='black')
        axs[i].axvline(mode_val, color='r', linestyle='--', linewidth=2)
        axs[i].set_xlim(bin_range)
        if not normalize:
            axs[i].set_ylim(0, y_max)
        
        axs[i].set_xlabel(f'{ch_str} Peak Height', fontsize=fs2)
        axs[i].set_title(f'{diam} nm', fontsize=fs2, fontweight='bold')
        axs[i].text(0.01, 0.98, f'N = {N}\nMode = {mode_val:.1f}', 
                    fontsize=fs2, ha='left', va='top', 
                transform=axs[i].transAxes)
        
    plt.show()
    
def calc_peak_incident_power_nW220PSL(pkht, plot_config, ch):
    power_calc_constants = plot_config['power_calc_constants']
    r1 = power_calc_constants['R1']
    g2 = power_calc_constants['Gain_2'][ch]
    LSB = power_calc_constants['LSB']
    responsivity = power_calc_constants['Responsivity'][ch]
    
    power = (pkht * LSB * 1e6)/(r1*g2*responsivity)
    
    return power
    
def calc_power_plot_histogram(plot_config, psl_netcdf_file, plot_title, diams, normalize=True, bins=100, bin_range = (0, 1000), ch='ch4', skip=5):
    fs = 16
    fs2 = 12
    ch_string_map = plot_config['ch_string_map']
    psl_power_map_to_220 = plot_config['PSL_power_map_to_220']
    min_peak_heights = plot_config['min_peak_heights']
    
    ch_str = ch_string_map[ch]
    bin_edges = np.linspace(bin_range[0], bin_range[1], bins + 1)
    min_peak_ht = min_peak_heights[ch_str]
    n_subplots = len(diams)
    
    if n_subplots == 1:
        fig, ax = plt.subplots(figsize=(6,4), constrained_layout=True)
        axs = [ax] # Make it a list so I can iterate.
    else: 
        n_cols = 3
        n_rows = int(np.ceil(n_subplots / n_cols))
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(12,4*n_rows), constrained_layout=True)        
        axs = axs.flatten()
    fig.suptitle(f'{plot_title} - {ch}', fontsize=fs, fontweight='bold')
    
    with xr.open_dataset(psl_netcdf_file) as ds:
        pkht = ds[f'PkHt_{ch}'].values
        psl_diam = ds['DMA diameter nm'].values
        
    power = calc_peak_incident_power_nW220PSL(pkht, plot_config, ch)
    
    valid_indices = np.where(pkht > min_peak_ht)[0]
    pkht_valid = pkht[valid_indices]
    psl_diam_valid = psl_diam[valid_indices]
    power_valid = power[valid_indices]
    
    subsets = []
    used_diams = []
    for i, (diam, factor) in enumerate(psl_power_map_to_220.items()):
        diam = int(diam)
        diam_indices = np.where(psl_diam_valid == diam)[0]
        if diam_indices.size == 0:
            continue # skip this diameter if it doesn't appear in the file.
        power_subset = power_valid[diam_indices]
        power_adjusted_to_220 = power_subset/factor
        subsets.append(power_adjusted_to_220)
        used_diams.append(diam)
        
    diams = used_diams
        
    all_data = np.concatenate(subsets)    
    if not normalize:
        counts,_ = np.histogram(all_data, bins=bins)
        y_max = counts.max()*1.1 
    else:
        y_max = None
        
    for i, (diam, data) in enumerate(zip(diams, subsets)):
        data = data[~np.isnan(data)]
        if data.size == 0:
            axs[i].set_title(f"{diam} nm (no data)", fontsize=fs2, fontweight='bold')
            axs[i].axis("off")
            continue
        
        N = data.size
        counts, edges = np.histogram(data, bins=bin_edges, density=normalize)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        counts_trimmed = counts[skip:-skip]
        bin_centers_trimmed = bin_centers[skip:-skip]
        
        if counts_trimmed.size > 0:
            mode_val = bin_centers_trimmed[np.argmax(counts_trimmed)]
        else:
            mode_val = np.nan        
        
        axs[i].hist(data, bins=bin_edges, color='steelblue', alpha=0.7, 
                    density=normalize, edgecolor='black')
        axs[i].axvline(mode_val, color='r', linestyle='--', linewidth=2)
        if not normalize:
            axs[i].set_ylim(0, y_max)
        
        axs[i].set_xlim(bin_range)
        axs[i].set_xlabel(f'Laser intensity (nW/(220-nm PSL)) - {ch_str}', fontsize=fs2)
        axs[i].set_title(f'{diam} nm', fontsize=fs2, fontweight='bold')
        axs[i].text(0.01, 0.98, f'N = {N}\nMode = {mode_val:.1f}', 
                    fontsize=fs2, ha='left', va='top', 
                transform=axs[i].transAxes)
        
    plt.show()
            
def time_series_during_blank_psl_tests(plot_config, psl_diam_str='300', bins=1000, pkht_bin_range=(0,64000), pwr_bin_range=(0,700), save_fig=False):
    hdf5_folder = plot_config['hdf5_folder']
    psl_test_times = plot_config['PSL_blank_RF_map']
    sclg_bit = 16
    pkht_bin_edges = np.linspace(pkht_bin_range[0], pkht_bin_range[1], bins + 1)
    pwr_bin_edges = np.linspace(pwr_bin_range[0], pwr_bin_range[1], bins + 1)
    png_save_folder = plot_config['psl_blank_time_series_png_folder']
    power_factor = plot_config['PSL_power_map_to_220'][psl_diam_str]
    
    for subfolder, time_range in psl_test_times.items():
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_PBP = trace_info.first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
            
        if hdf5_filepath_PBP is None or not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            continue
  
        with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
            classification_all = hdf['Classification'][:].astype(np.int64)
            time_stamps_all = hdf['TimeStamp_EaPart_Floor'][:]
            sclg_pkht_all = hdf['SCLG_FitPeakHt'][:]
            
        passed_rows = (
            (time_stamps_all >= time_range[0]) & 
            (time_stamps_all <= time_range[1]) & 
            ((classification_all & sclg_bit) > 0)
            )
        
        time_stamps_subset = time_stamps_all[passed_rows]
        sclg_pkht_subset = sclg_pkht_all[passed_rows]
        N_pkht = sclg_pkht_subset.size
        
        # Want to now calculate laser power for these SCLG peak heights.
        power_subset = calc_peak_incident_power_nW220PSL(sclg_pkht_subset, plot_config, 'ch4')
        power_adjusted_to_220_subset = power_subset/power_factor
        N_pwr = power_adjusted_to_220_subset.size
        
        # Bin into 1-second bins across the PSL test range
        time_bins = np.arange(time_range[0], time_range[1] + 1, 1)
        counts, time_edges = np.histogram(time_stamps_subset, bins=time_bins)
        time_centers = (time_edges[:-1] + time_edges[1:])/2
        
        # Get hist counts for SCLG peak heights
        # Histogram for SCLG peak heights
        pkht_hist_counts, pkht_hist_edges = np.histogram(sclg_pkht_subset, bins=pkht_bin_edges)
        pkht_bin_centers = (pkht_hist_edges[:-1] + pkht_hist_edges[1:]) / 2
        
        # Restrict to search range for mode
        mask = (pkht_bin_centers >= 5000) & (pkht_bin_centers <= 11000)
        pkht_mode_val = None
        if np.any(mask):
            restricted_counts = pkht_hist_counts[mask]
            restricted_centers = pkht_bin_centers[mask]
            if restricted_counts.size > 0:
                pkht_mode_val = restricted_centers[np.argmax(restricted_counts)]
                
        # Histogram for laser power (nW/220-nm PSL)
        pwr_hist_counts, pwr_hist_edges = np.histogram(power_adjusted_to_220_subset, bins=pwr_bin_edges)
        pwr_bin_centers = (pwr_hist_edges[:-1] + pwr_hist_edges[1:]) / 2
        
        # Restrict to search range for mode
        mask = (pwr_bin_centers >= 100) & (pwr_bin_centers <= 600)
        pwr_mode_val = None
        if np.any(mask):
            restricted_counts = pwr_hist_counts[mask]
            restricted_centers = pwr_bin_centers[mask]
            if restricted_counts.size > 0:
                pwr_mode_val = restricted_centers[np.argmax(restricted_counts)]
        
        # Plot
        fig, axs = plt.subplots(1, 3, figsize=(18, 10))
        # Left: time series
        axs[0].plot(time_centers, counts, drawstyle="steps-mid")
        axs[0].set_title(f"PSL test during {subfolder}")
        axs[0].set_xlabel("Time (SPM)")
        axs[0].set_ylabel("Number of meaningful SCLG peak heights")
        # Center: histogram of peak heights
        axs[1].hist(sclg_pkht_subset, bins=pkht_bin_edges, color='steelblue', alpha=0.7, density=True)
        axs[1].set_xlim(pkht_bin_range)
        axs[1].set_title("Histogram of SCLG Peak Heights")
        axs[1].text(0.01,0.99,f'N = {N_pkht}', ha='left', va='top', transform=axs[1].transAxes)
        axs[1].set_xlabel("Peak Height")
        axs[1].set_ylabel("Density")
        
        # Add mode marker if found
        if pkht_mode_val is not None:
            axs[1].axvline(pkht_mode_val, color='red', linestyle='--', linewidth=2)
            axs[1].text(
                0.7, 0.99,
                f"Mode = {pkht_mode_val:.0f}", color='red',
                ha='left', va='top', transform=axs[1].transAxes)
            
        # Right: histogram of peak heights
        axs[2].hist(power_adjusted_to_220_subset, bins=pwr_bin_edges, color='steelblue', alpha=0.7, density=True)
        axs[2].set_xlim(pwr_bin_range)
        axs[2].set_title("Histogram of Laser Power (nW/220-nm PSL)")
        axs[2].text(0.01,0.99,f'N = {N_pwr}', ha='left', va='top', transform=axs[1].transAxes)
        axs[2].set_xlabel("Laser Power (nW/220-nm PSL)")
        axs[2].set_ylabel("Density")
        
        # Add mode marker if found
        if pwr_mode_val is not None:
            axs[2].axvline(pwr_mode_val, color='red', linestyle='--', linewidth=2)
            axs[2].text(
                0.7, 0.99,
                f"Mode = {pwr_mode_val:.0f}", color='red',
                ha='left', va='top', transform=axs[2].transAxes)
        
        if save_fig:
            fig_name = os.path.join(png_save_folder, f'Time_series_hist_{subfolder}.png')
            plt.savefig(fig_name, dpi=300)
            plt.close(fig)  # optional, frees memory if you loop over many subfolders
        else:
            plt.show()
            
def convert_sp2b_time_to_spm(main_folder, specific_subfolder=None):
    """
    Convert DateTimeWave (sec since 1904-01-01) to seconds past midnight
    for the given flight_day, round to nearest integer, and save to dataset.
    """
    # reference epoch
    epoch_dt64 = np.datetime64("1904-01-01T00:00:00", "s")
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(main_folder)
    
    for subfolder in subfolders:
        print(f'Working on {subfolder}')
        midnight_dt64 = np.datetime64(datetime.strptime(subfolder, "%Y%m%d"), "s")
        try:
            combined_netcdf_path = os.path.join(main_folder, subfolder, "NetCDF", f"combined_sp2b_{subfolder}.nc") 
        except:
            combined_netcdf_path = os.path.join(main_folder, subfolder, f"combined_sp2b_{subfolder}.nc")
        
        if not os.path.exists(combined_netcdf_path):
            print(f"Skipping {subfolder}, missing combined NetCDF file.")
            continue
        
        with xr.open_dataset(combined_netcdf_path) as ds:
            if "TimeStamp_EaPart_Floor" in ds.variables:
                print(f"{combined_netcdf_path} already has TimeStamp_EaPart_Floor, skipping.")
                continue
            
            times_since_1904 = ds['DateTimeWave'].values.astype("float64")
            times_since_1904_UTC = ds['DateTimeWaveUTC'].values.astype("float64")
            
            datetimes64 = epoch_dt64 + times_since_1904.astype("timedelta64[s]")
            spm = (datetimes64 - midnight_dt64).astype("timedelta64[s]").astype("int64")
            spm_rounded = np.rint(spm).astype("int64")
            
            da = xr.DataArray(
                spm_rounded,
                dims=ds['DateTimeWave'].dims,
                coords=ds['DateTimeWave'].coords,
                name="TimeStamp_EaPart_Floor",
                attrs={"description": "Seconds past midnight, rounded to nearest integer"}
            )
            
            ds_out = ds.copy()
            ds_out["TimeStamp_EaPart_Floor"] = da
            
            out_path = combined_netcdf_path.replace(".nc", "_with_spm.nc")
            ds_out.to_netcdf(out_path)
            print(f"Saved {out_path}")
            
def test_flight_time_series_during_blank_psl_tests(plot_config, bins=1000, pkht_bin_range=(0,64000), pwr_bin_range=(0,700), save_fig=False):
    main_folder = plot_config['test_flight_main_folder']
    psl_test_info = plot_config['PSL_blank_test_flight_map']
    ch0_min_pkht = plot_config['min_peak_heights']['SCHG']
    ch4_min_pkht = plot_config['min_peak_heights']['SCLG']
    ch1_min_pkht = plot_config['min_peak_heights']['BBHG']
    ch5_min_pkht = plot_config['min_peak_heights']['BBLG']

    pkht_bin_edges = np.linspace(pkht_bin_range[0], pkht_bin_range[1], bins + 1)
    pwr_bin_edges = np.linspace(pwr_bin_range[0], pwr_bin_range[1], bins + 1)
    png_save_folder = plot_config['psl_blank_time_series_png_folder']
    
    for subfolder, info in psl_test_info.items():
        time_range = info['time_range']
        psl_diam_str = info['psl_diam_str']
        
        power_factor = plot_config['PSL_power_map_to_220'][psl_diam_str]
        combined_netcdf_path = os.path.join(main_folder, subfolder, "NetCDF", f"combined_sp2b_{subfolder}_with_spm.nc")       
        if not os.path.exists(combined_netcdf_path):
            print(f"Skipping {subfolder}, missing combined NetCDF file.")
            continue
        
        with xr.open_dataset(combined_netcdf_path) as ds:
            ch0_pkht_all = ds['PkHt_ch0'].values # SCHG
            ch4_pkht_all = ds['PkHt_ch4'].values # SCLG
            ch1_pkht_all = ds['PkHt_ch1'].values # BBHG
            ch5_pkht_all = ds['PkHt_ch5'].values # BBLG
            time_stamps_all = ds['TimeStamp_EaPart_Floor'][:]
            
        passed_rows = (
            (time_stamps_all >= time_range[0]) & 
            (time_stamps_all <= time_range[1]) & 
            (ch4_pkht_all > ch4_min_pkht)
            )
        
        time_stamps_subset = time_stamps_all[passed_rows]
        sclg_pkht_subset = ch4_pkht_all[passed_rows]
        N_pkht = sclg_pkht_subset.size
        
        # Want to now calculate laser power for these SCLG peak heights.
        power_subset = calc_peak_incident_power_nW220PSL(sclg_pkht_subset, plot_config, 'ch4')
        power_adjusted_to_220_subset = power_subset/power_factor
        N_pwr = power_adjusted_to_220_subset.size
        
        # Bin into 1-second bins across the PSL test range
        time_bins = np.arange(time_range[0], time_range[1] + 1, 1)
        counts, time_edges = np.histogram(time_stamps_subset, bins=time_bins)
        time_centers = (time_edges[:-1] + time_edges[1:])/2
        
        # Get hist counts for SCLG peak heights
        # Histogram for SCLG peak heights
        pkht_hist_counts, pkht_hist_edges = np.histogram(sclg_pkht_subset, bins=pkht_bin_edges)
        pkht_bin_centers = (pkht_hist_edges[:-1] + pkht_hist_edges[1:]) / 2
        
        # Restrict to search range for mode
        mask = (pkht_bin_centers >= 5000) & (pkht_bin_centers <= 11000)
        pkht_mode_val = None
        if np.any(mask):
            restricted_counts = pkht_hist_counts[mask]
            restricted_centers = pkht_bin_centers[mask]
            if restricted_counts.size > 0:
                pkht_mode_val = restricted_centers[np.argmax(restricted_counts)]
                
        # Histogram for laser power (nW/220-nm PSL)
        pwr_hist_counts, pwr_hist_edges = np.histogram(power_adjusted_to_220_subset, bins=pwr_bin_edges)
        pwr_bin_centers = (pwr_hist_edges[:-1] + pwr_hist_edges[1:]) / 2
        
        # Restrict to search range for mode
        mask = (pwr_bin_centers >= 100) & (pwr_bin_centers <= 600)
        pwr_mode_val = None
        if np.any(mask):
            restricted_counts = pwr_hist_counts[mask]
            restricted_centers = pwr_bin_centers[mask]
            if restricted_counts.size > 0:
                pwr_mode_val = restricted_centers[np.argmax(restricted_counts)]
        
        # Plot
        fig, axs = plt.subplots(1, 3, figsize=(18, 10))
        # Left: time series
        axs[0].plot(time_centers, counts, drawstyle="steps-mid")
        axs[0].set_title(f"PSL test during {subfolder}")
        axs[0].set_xlabel("Time (SPM)")
        axs[0].set_ylabel("Number of meaningful SCLG peak heights")
        # Center: histogram of peak heights
        axs[1].hist(sclg_pkht_subset, bins=pkht_bin_edges, color='steelblue', alpha=0.7, density=True)
        axs[1].set_xlim(pkht_bin_range)
        axs[1].set_title("Histogram of SCLG Peak Heights")
        axs[1].text(0.01,0.99,f'N = {N_pkht}', ha='left', va='top', transform=axs[1].transAxes)
        axs[1].set_xlabel("Peak Height")
        axs[1].set_ylabel("Density")
        
        # Add mode marker if found
        if pkht_mode_val is not None:
            axs[1].axvline(pkht_mode_val, color='red', linestyle='--', linewidth=2)
            axs[1].text(
                0.7, 0.99,
                f"Mode = {pkht_mode_val:.0f}", color='red',
                ha='left', va='top', transform=axs[1].transAxes)
            
        # Right: histogram of peak heights
        axs[2].hist(power_adjusted_to_220_subset, bins=pwr_bin_edges, color='steelblue', alpha=0.7, density=True)
        axs[2].set_xlim(pwr_bin_range)
        axs[2].set_title("Histogram of Laser Power (nW/220-nm PSL)")
        axs[2].text(0.01,0.99,f'N = {N_pwr}', ha='left', va='top', transform=axs[1].transAxes)
        axs[2].set_xlabel("Laser Power (nW/220-nm PSL)")
        axs[2].set_ylabel("Density")
        
        # Add mode marker if found
        if pwr_mode_val is not None:
            axs[2].axvline(pwr_mode_val, color='red', linestyle='--', linewidth=2)
            axs[2].text(
                0.7, 0.99,
                f"Mode = {pwr_mode_val:.0f}", color='red',
                ha='left', va='top', transform=axs[2].transAxes)
        
        if save_fig:
            fig_name = os.path.join(png_save_folder, f'Time_series_hist_{subfolder}.png')
            plt.savefig(fig_name, dpi=300)
            plt.close(fig)  # optional, frees memory if you loop over many subfolders
        else:
            plt.show()            
            
def sp2_housekeeping_histograms(plot_config, bins=10):
    hdf5_folder = plot_config['hdf5_folder']
    var_info = plot_config['housekeeping_var_bin_ranges']
    png_save_folder = plot_config['hk_histogram_png_save_folder'] 
    fs = 20
    fs2 = 12
    
    all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
    # Remove 20240315 and keep it for later
    special_folder = '20240315'
    if special_folder in all_folders:
        all_folders.remove(special_folder)
        
    # Sort remaining folders numerically
    all_folders.sort()
    
    # Append 20240315 at the end
    all_folders.append(special_folder)
    
    for var, x_range in var_info.items():
        fig = plt.figure(figsize=(20,28))
        gs = GridSpec(4,6, figure=fig, height_ratios=[1, 1, 1, 1], hspace=0.5)
        axes = []
        png_filename = f'{var}_histogram.png'
        png_filepath = os.path.join(png_save_folder, png_filename)
        
        for j, subfolder in enumerate(all_folders, start=1):
            if subfolder == special_folder:
                rf_label = 'ASIA AQ 20240315'
            elif subfolder == '21360201':
                rf_label = 'Aquadag'
            else:
                rf_label = f'RF{j:02d}'
            
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)        
            if os.path.isdir(hdf5_subfolder_path):
                hdf5_filepath_HK = trace_info.first_match(os.path.join(hdf5_subfolder_path, '*_HK.h5*'))
            
            print(f"SP2 HK file for {subfolder}: {hdf5_filepath_HK}")
                
            if hdf5_filepath_HK is None or not os.path.exists(hdf5_filepath_HK):
                print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
                continue
   
            with h5py.File(hdf5_filepath_HK, 'r+') as hdf:
                var_data = hdf[var][:]
                
            N = var_data.size
            var_med = np.nanmedian(var_data)
                
            row = (j - 1) // 6
            col = (j - 1) % 6
            ax = fig.add_subplot(gs[row, col])
            ax.hist(var_data, bins=bins, color='steelblue', alpha=0.7, 
                        density=True, edgecolor='black')
            ax.text(0.99, 0.11, f'{rf_label}\nN = {N}', color= 'black', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
            ax.text(0.99, 0.04, f'Median = {var_med:.1f}', color = 'black', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
            ax.set_xlim(x_range)
                    
        fig.suptitle(f'{var}',fontsize=fs,fontweight='bold')
        fig.text(0.5, 0.06, f'{var}', ha='center', fontsize=fs, fontweight='bold')
        fig.text(0.1, 0.5, 'Density', va='center', rotation='vertical', fontsize=fs, fontweight='bold')
        plt.savefig(png_filepath, dpi=300)
        # plt.show()

def compare_text_files_in_folder(folder_path):
    # Get all .txt files in the folder
    files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]
    files.sort()

    # Read contents into a dictionary
    file_contents = {}
    for f in files:
        with open(os.path.join(folder_path, f), "r", encoding="utf-8") as file:
            file_contents[f] = file.readlines()

    # Compare each file with every other file
    for i in range(len(files)):
        for j in range(i+1, len(files)):
            f1, f2 = files[i], files[j]
            diff = difflib.unified_diff(
                file_contents[f1], 
                file_contents[f2],
                fromfile=f1,
                tofile=f2,
                lineterm=""
            )
            diff_list = list(diff)
            if diff_list:
                print(f"\nDifferences between {f1} and {f2}:")
                for line in diff_list[:20]:  # show only first 20 differences
                    print(line)
                if len(diff_list) > 20:
                    print("... (more differences not shown)")
            else:
                print(f"\n✅ {f1} and {f2} are identical")
        
def lab_test_psl_pkht_pwr(plot_config, filepath_20250828, filepath_20250829, 
                          filepath_20250909, filepath_20241106, start_range_0828, 
                          end_range_0828, normalize=True, 
                          bins=100, pkht_bin_range = (0,15000), 
                          pwr_bin_range = (0, 700), ch='ch4', skip=5, psl_diam = '300'):
    fs = 16
    fs2 = 12
    ch4_threshold = 330
    pwr_factor = plot_config['PSL_power_map_to_220'][psl_diam]
    
    pkht_bin_edges = np.linspace(pkht_bin_range[0],pkht_bin_range[1], bins+1)
    pkht_bin_centers = (pkht_bin_edges[:-1] + pkht_bin_edges[1:]) / 2
    
    pwr_bin_edges = np.linspace(pwr_bin_range[0],pwr_bin_range[1], bins+1)
    pwr_bin_centers = (pwr_bin_edges[:-1] + pwr_bin_edges[1:]) / 2
    
    
    fig_pkht, axs_pkht = plt.subplots(3, 4, figsize=(18, 10))
    axs_pkht = axs_pkht.flatten()
    
    fig_pwr, axs_pwr = plt.subplots(3, 4, figsize=(18, 10))
    axs_pwr = axs_pwr.flatten()
    
    # Start by opening the first file
    with xr.open_dataset(filepath_20250828) as ds:
        ch4_pkht_0828_all = ds[f'PkHt_{ch}'].values
        
    ch4_pkht_0828_start = ch4_pkht_0828_all[start_range_0828[0]:start_range_0828[1]]
    ch4_pkht_0828_start = ch4_pkht_0828_start[ch4_pkht_0828_start >= ch4_threshold]
    
    ch4_pkht_0828_end = ch4_pkht_0828_all[end_range_0828[0]:end_range_0828[1]]
    ch4_pkht_0828_end = ch4_pkht_0828_end[ch4_pkht_0828_end >= ch4_threshold]
    
    pwr_0828_start_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0828_start, plot_config, ch)/pwr_factor
    pwr_0828_end_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0828_end, plot_config, ch)/pwr_factor        
    
    with xr.open_dataset(filepath_20250829) as ds:
        ch4_pkht_0829_all = ds['PkHt_ch4'].values
        particle_type = ds['Particle type'].values
        
    valid_rows = ((particle_type == 'PSL') & (ch4_pkht_0829_all > ch4_threshold))
    ch4_pkht_0829_start = ch4_pkht_0829_all[valid_rows]
    
    pwr_0829_start_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0829_start, plot_config, ch)/pwr_factor
    
    with xr.open_dataset(filepath_20250909) as ds:
        ch4_pkht_0909_all = ds['PkHt_ch4'].values
        diam = ds['DMA diameter nm'].values
        particle_type = ds['Particle type'].values
        run_num = ds['Run'].values
    
    start_297_mask = (
        (particle_type == 'PSL') & 
        (ch4_pkht_0909_all > ch4_threshold) & 
        (run_num == 1) & (diam == 297)
        )
    
    start_306_mask = (
        (particle_type == 'PSL') & 
        (ch4_pkht_0909_all > ch4_threshold) & 
        (run_num == 1) & (diam == 306)
        )
    
    mid_306_mask = (
        (particle_type == 'PSL') & 
        (ch4_pkht_0909_all > ch4_threshold) & 
        (run_num == 2) & (diam == 306)
        )
    
    end_306_mask = (
        (particle_type == 'PSL') & 
        (ch4_pkht_0909_all > ch4_threshold) & 
        (run_num == 3) & (diam == 306)
        )
    
    
    ch4_pkht_0909_start_297 = ch4_pkht_0909_all[start_297_mask]
    ch4_pkht_0909_start_306 = ch4_pkht_0909_all[start_306_mask]
    ch4_pkht_0909_mid_306 = ch4_pkht_0909_all[mid_306_mask]
    ch4_pkht_0909_end_306 = ch4_pkht_0909_all[end_306_mask]
    
    pwr_0909_start_297_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0909_start_297, plot_config, ch)/pwr_factor
    pwr_0909_start_306_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0909_start_306, plot_config, ch)/pwr_factor
    pwr_0909_mid_306_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0909_mid_306, plot_config, ch)/pwr_factor
    pwr_0909_end_306_220 = calc_peak_incident_power_nW220PSL(ch4_pkht_0909_end_306, plot_config, ch)/pwr_factor
    
    data_to_plot = {
        'Start 20250828 300 nm': {
                'Pkhts': ch4_pkht_0828_start,
                'Pwr_220': pwr_0828_start_220 
                },
        'End 20250828 300 nm': {
                'Pkhts': ch4_pkht_0828_end,
                'Pwr_220': pwr_0828_end_220 
                },
        'Start 20250829 300 nm': {
                'Pkhts': ch4_pkht_0829_start,
                'Pwr_220': pwr_0829_start_220 
                },
        'Start 20250909 297 nm': {
                'Pkhts': ch4_pkht_0909_start_297,
                'Pwr_220': pwr_0909_start_297_220 
                },
        'Start 20250909 306 nm': {
                'Pkhts': ch4_pkht_0909_start_306,
                'Pwr_220': pwr_0909_start_306_220 
                },
        'Mid 20250909 306 nm': {
                'Pkhts': ch4_pkht_0909_mid_306,
                'Pwr_220': pwr_0909_mid_306_220 
                },
        'End 20250909 306 nm': {
                'Pkhts': ch4_pkht_0909_end_306,
                'Pwr_220': pwr_0909_end_306_220 
                }, 
        } # Then will add 20241106 iteratively below.
    
    with xr.open_dataset(filepath_20241106) as ds:
        ch4_pkht_1106_all = ds['PkHt_ch4'].values
        diams_all = ds['psl_diameter'].values
        
    unique_psl_diams = np.unique(diams_all)
    
    for diam in unique_psl_diams:
        psl_diam_str = str(diam)
        pwr_factor = plot_config['PSL_power_map_to_220'][psl_diam_str]
        
        valid_mask = (
            (ch4_pkht_1106_all > ch4_threshold) &
            (diams_all == diam)
            )
        
        ch4_pkht_valid = ch4_pkht_1106_all[valid_mask]
        pwr_valid = calc_peak_incident_power_nW220PSL(ch4_pkht_valid, plot_config, ch)/pwr_factor
        
        data_to_plot[f'20241106 {diam} nm'] = {
            'Pkhts': ch4_pkht_valid,
            'Pwr_220': pwr_valid
            }
            
    for fig, axs, key, bin_range, xlabel in zip([fig_pkht, fig_pwr], 
                                        [axs_pkht, axs_pwr], 
                                        ['Pkhts', 'Pwr_220'], 
                                        [pkht_bin_range, pwr_bin_range],
                                        [f'{ch} Peak Height', f'Laser intensity (nW/(220-nm PSL)) - {ch}']):
        
        for i, (panel_title, info) in enumerate(data_to_plot.items()):
            ax = axs[i]            
            data = info[key]
            
            this_bin_range = bin_range
            
            # Need to set special x limits
            if fig == fig_pkht and panel_title == '20241106 400 nm':
                this_bin_range = (0,64000)
                
            if fig == fig_pwr and panel_title == '20241106 150 nm':
                this_bin_range = (0,7000)            
            
            bin_edges = np.linspace(this_bin_range[0],this_bin_range[1], bins+1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Find modes
            N = data.size
            counts, _ = np.histogram(data, bins=bin_edges, density=normalize)
            counts_trimmed = counts[skip:-skip]
            bin_centers_trimmed = bin_centers[skip:-skip]
            
            if counts_trimmed.size > 0:
                mode_val = bin_centers_trimmed[np.argmax(counts_trimmed)]
            else:
                mode_val = np.nan                               
            
            ax.hist(data, bins=bin_edges, color='steelblue', alpha=0.7, 
                        density=normalize, edgecolor=None)
            ax.axvline(mode_val, color='r', linestyle='--', linewidth=2)
            ax.set_xlim(this_bin_range)
            ax.set_xlabel(xlabel, fontsize=fs2)
            ax.set_title(f'{panel_title} PSL', fontsize=fs2, fontweight='bold')
            ax.text(0.01, 0.98, f'N = {N}\nMode = {mode_val:.1f}', 
                        fontsize=fs2, ha='left', va='top', 
                    transform=ax.transAxes)
    
    fig_pkht.tight_layout()
    fig_pwr.tight_layout()
    plt.show()
        

        
    