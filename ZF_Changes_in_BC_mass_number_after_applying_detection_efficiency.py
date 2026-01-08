# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 00:00:13 2025

@author: eedward5

This file will look into how BC mass has changed with accounting for SP2 detection efficiency. 
Will explore temporal and vertical influence of considering detection efficiency.
"""
import os
import h5py
import numpy as np
import xarray as xr
import pandas as pd
from scipy.stats import binned_statistic
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc

def add_shifted_time_to_hdf(hdf5_folder, shift_info):
    parent_group_str = f'SizeMassDist_1s_Resolution'
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):        
        # if i != 1:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}') 
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        flight_rows = shift_info['Date'].astype(str) == date_str
        if not flight_rows.any():
            print("⚠️ No shift info for this file, skipping.")
            continue
        time_shift = shift_info.loc[flight_rows, 'Final shift all data'].iloc[0]
        if not np.isfinite(time_shift):
            print("⚠️ Shift value is NaN, skipping file.")
            continue
        
        try:
            with h5py.File(hdf_file, "r+") as hdf:
                group = hdf.get(parent_group_str)
                if group is None:
                    print(f"⚠️ Group '{parent_group_str}' not found, skipping.")
                    continue
                
                bhbl_time_edges = hdf[parent_group_str]['bhbl_time_bin_edges_1s'][:]
                bhbl_time_centers = hdf[parent_group_str]['bhbl_time_bin_centers_1s'][:]
                
                shifted_edges = bhbl_time_edges + time_shift
                shifted_centers = bhbl_time_centers + time_shift
                
                BC_proc.write_hdf5_dataset_send_hdf(
                    hdf, 
                    ['bhbl_shifted_time_bin_edges_1s','bhbl_shifted_time_bin_centers_1s'], 
                    [shifted_edges, shifted_centers], 
                    group_name=parent_group_str)
                print("✅ Saved shifted time edges and centers to:", hdf_file)
                
        except Exception as e:
            print(f"❌ Failed to process {hdf_file}: {e}")
            
def smooth(x, window_size=15):
    """Return moving-average smoothed version of x."""
    if window_size < 2:
        return x
    return np.convolve(x, np.ones(window_size)/window_size, mode='same')
                
def plot_nonscaled_scaled_archived_mass_ratio(hdf5_folder, merge_folder, shift_info, png_save_folder, mass_y_lim = (0,100)):
    parent_group_str = f'SizeMassDist_1s_Resolution'
    window = 15
    window2 = 30
    sigma = 5
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    merge_files = sorted(
        [os.path.join(merge_folder, f) for f in os.listdir(merge_folder) if f.endswith(".nc")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):        
        # if i != 1:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}') 
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        flight_rows = shift_info['Date'].astype(str) == date_str
        if not flight_rows.any():
            print("⚠️ No shift info for this file, skipping.")
            continue
        png_filepath = os.path.join(png_save_folder, f'Mass_diff_{date_str}_warchived.png')
        try:
            with h5py.File(hdf_file, "r+") as hdf:
                group = hdf.get(parent_group_str)
                
                shifted_time_centers = group['bhbl_shifted_time_bin_centers_1s'][:]
                non_scaled_mass_ngm3 = group['bhbl_mass_conc_per_1s_not_scaled_ngm3'][:]
                scaled_mass_ngm3 = group['bhbl_mass_conc_per_1s_scaled_ngm3'][:]
                mass_ratio = group['bhbl_mass_ratio_not_scaled_scaled'][:]
                
        except Exception as e: 
            print(f"❌ Failed to process {hdf_file}: {e}")
            
        merge_file = os.path.join(merge_folder, f"{date_str}.nc")
        if not os.path.exists(merge_file):
            print(f"⚠️ Missing NetCDF file for {date_str}, skipping.")
            continue
        try:
            with xr.open_dataset(merge_file) as ds:
                ds = ds.load()  # load everything into memory so we can modify            
                time_1hz = ds['Time_Start'].values
                alt_m = ds['GPS_Altitude_BENNETT'].values
                archived_bc_mass_ngm3 = ds['BC_mass_ZIEMBA'].values
        except Exception as e:
            print(f"❌ Failed to process {merge_file}: {e}")    
        
        try:
            normalized_ratio = mass_ratio / np.maximum(non_scaled_mass_ngm3 + scaled_mass_ngm3, 1e-12)
            
            non_scaled_mass_smooth = smooth_ignore_nan(non_scaled_mass_ngm3, sigma=sigma)# smooth(non_scaled_mass_ngm3, window_size=window)
            scaled_mass_smooth = smooth_ignore_nan(scaled_mass_ngm3, sigma=sigma)# smooth(scaled_mass_ngm3, window_size=window)
            archived_mass_smooth = smooth_ignore_nan(archived_bc_mass_ngm3, sigma=sigma)
            mass_ratio_smooth = smooth_ignore_nan(mass_ratio, sigma=sigma)
            normalized_ratio_smooth = smooth_ignore_nan(normalized_ratio, sigma=sigma)# smooth(normalized_ratio, window_size=window2)
    
            # Create figure
            fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
            # Panel 1: Altitude and Scaled vs Non-scaled vs archived mass
            axs[0].plot(time_1hz, alt_m, label='Alt m', color='black')
            axs[0].set_ylabel('Altitude (m)')
            ax0r = axs[0].twinx()
            ax0r.plot(shifted_time_centers, non_scaled_mass_smooth, label='Non-scaled Mass', color='orange')
            ax0r.plot(shifted_time_centers, scaled_mass_smooth, label='Scaled Mass', color='green')
            ax0r.plot(time_1hz, archived_mass_smooth, label='Archived Mass', color = 'blue')
            ax0r.set_ylim(mass_y_lim)
            ax0r.set_ylabel('Mass Concentration (ng/m³)')
            axs[0].set_title(f'Flight {date_str} Mass Comparison')            
            axs[0].grid(True)
            lines, labels = axs[0].get_legend_handles_labels()
            lines2, labels2 = ax0r.get_legend_handles_labels()
            axs[0].legend(lines + lines2, labels + labels2, loc='upper right')
    
            # Panel 2: Normalized ratio
            axs[1].plot(shifted_time_centers, mass_ratio_smooth, color='black')
            axs[1].set_xlabel('Time (s)')
            axs[1].set_ylabel('Mass Ratio')
            axs[1].set_title('Mass Ratio of Non-scaled / Scaled Mass')
            axs[1].grid(True)
    
            plt.tight_layout()
            plt.savefig(png_filepath, dpi=200)
            plt.close(fig)
            print(f"✅ Saved figure: {png_filepath}")

        except Exception as e:
            print(f"❌ Failed to plot hdf and merge data: {e}")
                
def get_flight_data_scaled_mass(rfs, hdf5_folder, merge_folder):
    """
    

    Parameters
    ----------
    rfs : TYPE
        DESCRIPTION.
    hdf5_folder : TYPE
        DESCRIPTION.
    merge_folder : TYPE
        DESCRIPTION.
    png_save_folders : TYPE
        DESCRIPTION.
    alt_bins : TYPE
        DESCRIPTION.

    Returns
    -------
    None.
    
        arcsix_plots_scaled_bc_mass()  
    ├── preprocess_and_align()         # Align BC + altitude per flight  
    ├── compute_flight_vertical_profile()  
    ├── plot_all_vertical_profiles()   # 20-panel (flight-level)  
    ├── plot_seasonal_profiles()       # spring vs summer  
    └── plot_flight_time_series()      # full time-series (BC, CN, CO, AMS)

    """
    parent_group_str = f'SizeMassDist_1s_Resolution'
    window = 15
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    merge_files = sorted(
        [os.path.join(merge_folder, f) for f in os.listdir(merge_folder) if f.endswith(".nc")]
        )
    merge_basenames = sorted([os.path.basename(f) for f in merge_files])
    
    total_files = len(hdf5_files)
    
    flight_data = {}
    
    for i, hdf_file in enumerate(hdf5_files):        
        # if i > 0:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}') 
        filename = os.path.basename(hdf_file)
        date_str = os.path.splitext(filename)[0][-8:]  # "20240528" # Slice out the date (last 12 characters before ".h5")
        flight_rows = np.array(rfs) == date_str
        if not flight_rows.any():
            print("⚠️ No shift info for this file, skipping.")
            continue
        flight_data[date_str] = {}

        try:
            with h5py.File(hdf_file, "r") as hdf:
                group = hdf.get(parent_group_str)
                
                shifted_time_centers = group['bhbl_shifted_time_bin_centers_1s'][:]
                non_scaled_mass_ngm3 = group['bhbl_mass_conc_per_1s_not_scaled_ngm3'][:]
                scaled_mass_ngm3 = group['bhbl_mass_conc_per_1s_scaled_ngm3'][:]
                
                distr_time_start = hdf['bhbl_distr_Time_Start_N_500_SPM'][:]
                distr_time_stop = hdf['bhbl_distr_Time_Start_N_500_SPM'][:]
                distr_diam_bin_edges_nm = hdf['bhbl_BC_raw_bin_edges_nm'][:]
                non_scaled_mass_distr_ngm3 = hdf['bhbl_BCmass_distr_N_500_ngm3'][:]
                distr_time_edges = np.append(distr_time_start, distr_time_stop[-1])                
        
        except Exception as e:
            print(f"❌ Failed to process {hdf_file}: {e}")
            
        merge_file = os.path.join(merge_folder, f"{date_str}.nc")
        if not os.path.exists(merge_file):
            print(f"⚠️ Missing NetCDF file for {date_str}, skipping.")
            continue
        try:
            with xr.open_dataset(merge_file) as ds:
                ds = ds.load()  # load everything into memory so we can modify
            
                time_1hz = ds['Time_Start'].values
                alt_m = ds['GPS_Altitude_BENNETT'].values
                
                archived_bc_mass_ngm3 = ds['BC_mass_ZIEMBA'].values
                cn_cold_cm3 = ds['CNgt10nm_ZIEMBA'].values
                cn_hot_cm3 = ds['CNgt10nm_nonvol_ZIEMBA'].values
                
                co_ppb = 1000*ds['CO_ppm_DISKIN'].values
                
                chl_ams = ds['Chl_AMS_STP_ZIEMBA'].values
                nh4_ams = ds['NH4_AMS_STP_ZIEMBA'].values
                no3_ams = ds['NO3_AMS_STP_ZIEMBA'].values
                org_ams = ds['Org_AMS_STP_ZIEMBA'].values
                so4_ams = ds['SO4_AMS_STP_ZIEMBA'].values
                
                total_ams_mass = (
                    chl_ams +
                    nh4_ams +
                    no3_ams +
                    org_ams +
                    so4_ams
                )                
            
        except Exception as e:
            print(f"❌ Failed to process {merge_file}: {e}")
            
        bc_times = pd.DataFrame({'time': shifted_time_centers}).set_index('time')
        alt_df = pd.DataFrame({'Altitude': alt_m}, index=time_1hz)

        # Align by interpolation to BC times
        alt_interp = alt_df.reindex(bc_times.index.union(alt_df.index)).interpolate('linear')
        bc_interp_alt = alt_interp.loc[bc_times.index, 'Altitude']
        
        BC_proc.write_hdf5_dataset(hdf_file, 'alt_m_interpolated_to_bc_times', bc_interp_alt, group_name=parent_group_str)
        
        flight_data[date_str]['time_1hz_bc'] = shifted_time_centers
        flight_data[date_str]['alt_m_bc'] = bc_interp_alt
        flight_data[date_str]['non_scaled_mass_ngm3'] = non_scaled_mass_ngm3
        flight_data[date_str]['scaled_mass_ngm3'] = scaled_mass_ngm3
        flight_data[date_str]['distr_time_edges'] = distr_time_edges
        flight_data[date_str]['distr_diam_bin_edges_nm'] = distr_diam_bin_edges_nm
        flight_data[date_str]['non_scaled_mass_distr_ngm3'] = non_scaled_mass_distr_ngm3
        
        flight_data[date_str]['time_1hz_merge'] = time_1hz
        flight_data[date_str]['alt_m_merge'] = alt_m
        flight_data[date_str]['archived_bc_mass_ngm3'] = archived_bc_mass_ngm3
        flight_data[date_str]['cn_cold_cm3'] = cn_cold_cm3
        flight_data[date_str]['cn_hot_cm3'] = cn_hot_cm3
        flight_data[date_str]['co_ppb'] = co_ppb
        flight_data[date_str]['chl_ams_ugm3'] = chl_ams
        flight_data[date_str]['nh4_ams_ugm3'] = nh4_ams
        flight_data[date_str]['no3_ams_ugm3'] = no3_ams
        flight_data[date_str]['org_ams_ugm3'] = org_ams
        flight_data[date_str]['so4_ams_ugm3'] = so4_ams
        flight_data[date_str]['tot_ams_ugm3'] = total_ams_mass
        
    return flight_data

def plot_vert_prof_paneled_time_series_scaled_mass(flight_data, alt_bins, png_save_folders, panel_ranges, bc_range=(0,20)):
        
    # plot_all_vertical_profiles(flight_data, alt_bins, png_save_folders, bc_range=bc_range)
    # plot_seasonal_profiles(flight_data, alt_bins, png_save_folders, bc_range=bc_range)
    
    for i, date_str in enumerate(flight_data.keys()):
        # if i > 0:
        #     continue
        rf = i + 1
        plot_flight_time_series(flight_data, rf, date_str, png_save_folders, panel_ranges)
        

        
def compute_flight_vertical_profile(altitudes, bc_values, alt_bins):
    bin_means, _, _ = binned_statistic(
        altitudes, bc_values, statistic='mean', bins=alt_bins
    )
    bin_med, _, _ = binned_statistic(
        altitudes, bc_values, statistic='median', bins=alt_bins
    )
    bin_stds, _, _ = binned_statistic(
        altitudes, bc_values, statistic='std', bins=alt_bins
    )
    bin_counts, _, _ = binned_statistic(
        altitudes, bc_values, statistic='count', bins=alt_bins
    )
    bin_centers = (alt_bins[:-1] + alt_bins[1:]) / 2
    return bin_centers, bin_means, bin_med, bin_stds, bin_counts

        
def plot_all_vertical_profiles(flight_data, alt_bins, png_save_folders, bc_range = (1, 240)):    
        png_filepath = os.path.join(png_save_folders['vertical_profiles'], 'BC_vert_profile_all_flights_warchived_med.png') 
        
        fig, axes = plt.subplots(4, 5, figsize=(15, 20), sharex=True, sharey=True)
        axes = axes.ravel()
        bin_centers = (alt_bins[:-1] + alt_bins[1:]) / 2
        
        for i, (rf, data) in enumerate(flight_data.items()):
            ax = axes[i]
            
            for alt_type, mass_type, color, label in zip(['alt_m_bc','alt_m_bc','alt_m_merge'],['scaled_mass_ngm3', 'non_scaled_mass_ngm3','archived_bc_mass_ngm3'], ['green','orange','blue'], ['scaled','non scaled','archived']):
                bin_centers, mean_bc, med_bc, std_bc, bin_counts = compute_flight_vertical_profile(data[alt_type], data[mass_type], alt_bins)
                mean_bc[bin_counts < 5] = np.nan
                med_bc[bin_counts < 5] = np.nan
                # ax.plot(mean_bc, bin_centers, color=color,label=label)
                # ax.fill_betweenx(bin_centers, mean_bc - std_bc, mean_bc + std_bc, alpha=0.3)
                ax.plot(med_bc, bin_centers, color=color,label=f'{label} median', linestyle = '--')
            if i == 0:
                ax.legend()
            ax.set_title(f"RF{i+1:02d} {rf}", fontsize=10)
            ax.set_ylim(0, 6000)
            ax.set_xscale('linear')
            ax.set_xlim(bc_range)
            ax.grid(True, alpha=0.3)
        fig.text(0.5, 0.04, 'BC Mass (ng m$^{-3}$)', ha='center', fontsize=12)
        fig.text(0.04, 0.5, 'Altitude (m)', va='center', rotation='vertical', fontsize=12)
        plt.tight_layout(rect=[0.05, 0.05, 1, 1])
        plt.savefig(png_filepath, dpi=300)
        
def plot_seasonal_profiles(flight_data, alt_bins, png_save_folders, bc_range = (1, 240)):
    png_filepath = os.path.join(png_save_folders['vertical_profiles'], 'BC_vert_profile_seasonal_noRF20_med_only.png')
    seasonal_data = {
                    'spring': 
                        {'alt': [], 'alt_merge': [], 'scaled_bc_mass_ngm3': [], 'non_scaled_bc_mass_ngm3': [], 'archived_bc_mass_ngm3': []}, 
                    'summer': 
                        {'alt': [], 'alt_merge': [], 'scaled_bc_mass_ngm3': [], 'non_scaled_bc_mass_ngm3': [], 'archived_bc_mass_ngm3': []}
                    }
    
    for date_str, info in flight_data.items():
        if date_str == '20240816':
            print('Skipping RF20')
            continue
        month = int(date_str[4:6])
        
        if month in [5, 6]:
            seasonal_data['spring']['alt'].append(info['alt_m_bc'])
            seasonal_data['spring']['alt_merge'].append(info['alt_m_merge'])
            seasonal_data['spring']['non_scaled_bc_mass_ngm3'].append(info['non_scaled_mass_ngm3'])
            seasonal_data['spring']['scaled_bc_mass_ngm3'].append(info['scaled_mass_ngm3'])
            seasonal_data['spring']['archived_bc_mass_ngm3'].append(info['archived_bc_mass_ngm3'])
            
        elif month in [7, 8]:
            seasonal_data['summer']['alt'].append(info['alt_m_bc'])
            seasonal_data['summer']['alt_merge'].append(info['alt_m_merge'])
            seasonal_data['summer']['non_scaled_bc_mass_ngm3'].append(info['non_scaled_mass_ngm3'])
            seasonal_data['summer']['scaled_bc_mass_ngm3'].append(info['scaled_mass_ngm3'])
            seasonal_data['summer']['archived_bc_mass_ngm3'].append(info['archived_bc_mass_ngm3'])
        else:
            print(f'Cannot place {date_str} into a spring or summer category')
            
        for season in ['spring', 'summer']:
            if len(seasonal_data[season]['alt']) == 0:
                continue  # skip empty seasons
    
            all_alt = np.concatenate(seasonal_data[season]['alt'])
            all_alt_merge = np.concatenate(seasonal_data[season]['alt_merge'])
            all_scaled_bc = np.concatenate(seasonal_data[season]['scaled_bc_mass_ngm3'])
            all_non_scaled_bc = np.concatenate(seasonal_data[season]['non_scaled_bc_mass_ngm3'])
            all_archived_bc = np.concatenate(seasonal_data[season]['archived_bc_mass_ngm3'])
    
            bin_centers, mean_scaled, med_scaled, std_scaled, count_scaled = compute_flight_vertical_profile(all_alt, all_scaled_bc, alt_bins)
            _, mean_non_scaled, med_non_scaled, std_non_scaled, count_non_scaled = compute_flight_vertical_profile(all_alt, all_non_scaled_bc, alt_bins)
            _, mean_archived, med_archived, std_archived, count_archived = compute_flight_vertical_profile(all_alt_merge, all_archived_bc, alt_bins)
    
            seasonal_data[season]['scaled_stats'] = {
                'mean_bc': mean_scaled, 'med_bc': med_scaled, 'std_bc': std_scaled, 'bin_centers': bin_centers, 'bin_counts': count_scaled
            }
            seasonal_data[season]['non_scaled_stats'] = {
                'mean_bc': mean_non_scaled, 'med_bc': med_non_scaled, 'std_bc': std_non_scaled, 'bin_centers': bin_centers, 'bin_counts': count_non_scaled
            }
            seasonal_data[season]['archived_stats'] = {
                'mean_bc': mean_archived, 'med_bc': med_archived, 'std_bc': std_archived, 'bin_centers': bin_centers, 'bin_counts': count_archived
            }
        

    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    bin_centers = (alt_bins[:-1] + alt_bins[1:]) / 2
    
    for ax, season in zip(axes, ['spring', 'summer']):
        if 'scaled_stats' not in seasonal_data[season]:
            continue
        
        for stat_key, color, label in zip(['scaled_stats','non_scaled_stats','archived_stats'], ['green','orange','blue'], ['scaled','non scaled','archived']):
            mean_bc = seasonal_data[season][stat_key]['mean_bc']
            std_bc = seasonal_data[season][stat_key]['std_bc']
            med_bc = seasonal_data[season][stat_key]['med_bc']
            # ax.plot(mean_bc, bin_centers, color=color,label=label)
            # ax.fill_betweenx(bin_centers, mean_bc - std_bc, mean_bc + std_bc, alpha=0.3)
            ax.plot(med_bc, bin_centers, color=color,label=f'{label} median', linestyle = '--')           
        
        ax.legend()
        ax.set_ylim(0, 6000)
        ax.set_xscale('linear')
        ax.set_xlim(bc_range)
        ax.set_title(season.capitalize())
        ax.set_xlabel('BC Mass (ng m$^{-3}$)')
        ax.grid(True, alpha=0.3)
        
    axes[0].set_ylabel('Altitude (m)')
    plt.tight_layout()
    plt.savefig(png_filepath, dpi=300)

def smooth_ignore_nan(data, sigma=5):
    data = np.asarray(data, dtype=float)
    mask = np.isnan(data)
    if mask.all():
        return np.full_like(data, np.nan)
    
    # Replace NaNs with 0 temporarily
    filled = np.where(mask, 0, data)
    
    # Apply Gaussian smoothing to filled data and to the mask (as weights)
    smooth_data = gaussian_filter1d(filled, sigma=sigma)
    smooth_mask = gaussian_filter1d((~mask).astype(float), sigma=sigma)
    
    # Normalize by weights to ignore NaN areas
    with np.errstate(invalid='ignore', divide='ignore'):
        result = smooth_data / smooth_mask
    result[smooth_mask == 0] = np.nan  # restore NaNs where no valid data
    
    return result

                
def plot_flight_time_series(flight_data, rf, date_str, png_save_folders, panel_ranges):
    fs2 = 12
    sigma = 5
    png_filepath = os.path.join(png_save_folders['time_series'], f'{date_str}.png')
    d = flight_data[date_str]
        
    time_merge = d['time_1hz_merge']
    co_ppb = d['co_ppb']
    print(co_ppb[38:51])
    AMS_Org = d['org_ams_ugm3']
    AMS_SO4 = d['so4_ams_ugm3']
    AMS_NO3 = d['no3_ams_ugm3']
    AMS_NH4 = d['nh4_ams_ugm3']
    AMS_Chl = d['chl_ams_ugm3']
    AMS_tot = d['tot_ams_ugm3']
    archived_bc_ngm3 = d['archived_bc_mass_ngm3'] 
    cn_cold_cm3 = d['cn_cold_cm3']
    cn_hot_cm3 = d['cn_hot_cm3']
    cn_ratio = cn_hot_cm3/cn_cold_cm3
    
    time_bc = d['time_1hz_bc']
    non_scaled_bc_mass_ngm3 = d['non_scaled_mass_ngm3']
    scaled_bc_mass_ngm3 = d['scaled_mass_ngm3']
    distr_time_edges = d['distr_time_edges']
    distr_diam_bin_edges_nm = d['distr_diam_bin_edges_nm']
    mass_distr_non_scaled_ngm3 = d['non_scaled_mass_distr_ngm3']
    
    AMS_tot_interp = np.interp(time_bc, time_merge, AMS_tot)
    
    tot_bc_ams_archived_ugm3 = AMS_tot + archived_bc_ngm3/1000
    tot_bc_ams_non_scaled_ugm3 = AMS_tot_interp + non_scaled_bc_mass_ngm3/1000
    tot_bc_ams_scaled_ugm3 = AMS_tot_interp + scaled_bc_mass_ngm3/1000
    
    archived_mass_frac = archived_bc_ngm3/(1000*tot_bc_ams_archived_ugm3)
    non_scaled_mass_frac = non_scaled_bc_mass_ngm3/(1000*tot_bc_ams_non_scaled_ugm3)
    scaled_mass_frac = scaled_bc_mass_ngm3/(1000*tot_bc_ams_scaled_ugm3)
    
    # Want to smooth everything
    smooth_co_ppb = smooth_ignore_nan(co_ppb, sigma=sigma)
    smooth_archived_bc_ngm3 = smooth_ignore_nan(archived_bc_ngm3, sigma=sigma)
    smooth_non_scaled_bc_ngm3 = smooth_ignore_nan(non_scaled_bc_mass_ngm3, sigma=sigma)
    smooth_scaled_bc_ngm3 = smooth_ignore_nan(scaled_bc_mass_ngm3, sigma=sigma)
    
    smooth_archived_mass_frac = smooth_ignore_nan(archived_mass_frac, sigma=sigma)
    smooth_non_scaled_mass_frac = smooth_ignore_nan(non_scaled_mass_frac, sigma=sigma)
    smooth_scaled_mass_frac = smooth_ignore_nan(scaled_mass_frac, sigma=sigma)
    
    smooth_cold_cn_cm3 = smooth_ignore_nan(cn_cold_cm3, sigma=sigma)
    smooth_hot_cn_cm3 = smooth_ignore_nan(cn_hot_cm3, sigma=sigma)
    smooth_cn_ratio = smooth_ignore_nan(cn_ratio, sigma=sigma)
    
    fig, axs = plt.subplots(6, 1, figsize=(18, 12), sharex=True)
    fig.suptitle(f'RF{rf:02d} {date_str}')
    axs[0].plot(time_merge, d['alt_m_merge'], label='Alt (m)', color='black')
    axs[0].set_ylabel('Altitude (m)')
    axs[0].set_ylim(panel_ranges['alt'])
    axs0r = axs[0].twinx()
    axs0r.plot(time_merge, smooth_co_ppb, label='CO (ppb)', color='red')
    axs0r.set_ylabel('CO (ppb)')
    axs0r.set_ylim(panel_ranges['co'])
    lines, labels = axs[0].get_legend_handles_labels()
    lines2, labels2 = axs0r.get_legend_handles_labels()
    axs[0].legend(lines + lines2, labels + labels2, loc='upper right')
    
    axs[1].plot(time_merge, smooth_archived_bc_ngm3, label='Archived BC', color='blue')
    axs[1].plot(time_bc, smooth_non_scaled_bc_ngm3, label='Non-Scaled BC', color='orange')    
    axs[1].plot(time_bc, smooth_scaled_bc_ngm3, label='Scaled BC', color='green')
    axs[1].set_ylim(panel_ranges['bc_mass'])
    axs[1].set_ylabel('ng m$^{-3}$', fontsize=fs2)
    axs[1].legend(ncol=3)
    
    axs[2].plot(time_merge, smooth_cold_cn_cm3, label='CN Cold', color='blue')
    axs[2].plot(time_merge, smooth_hot_cn_cm3, label='CN Hot', color='red')
    axs[2].set_ylabel('cm$^{-3}$')
    axs[2].set_ylim(panel_ranges['cn'])
    axs2r = axs[2].twinx()
    axs2r.plot(time_merge, smooth_cn_ratio, label='CN hot:cold', color='xkcd:neon green')
    axs2r.set_ylim(panel_ranges['cn_ratio'])
    lines, labels = axs[2].get_legend_handles_labels()
    lines2, labels2 = axs2r.get_legend_handles_labels()
    axs[2].legend(lines + lines2, labels + labels2, ncol=3, loc='upper right')
    
    axs[3].stackplot(time_merge, AMS_Org, AMS_SO4, AMS_NO3, AMS_NH4, AMS_Chl,
                     labels=['Org', 'SO4', 'NO3', 'NH4', 'Chl'],
                     colors=['green', 'red', 'blue', 'orange', 'pink'])
    axs[3].set_ylabel(r'$\mu$g m$^{-3}$', fontsize=fs2)
    axs[3].set_ylim(panel_ranges['ams_mass'])
    axs[3].legend()
    
    axs[4].plot(time_merge, smooth_archived_mass_frac, label='Archived BC', color='blue')
    axs[4].plot(time_bc, smooth_non_scaled_mass_frac, label='Non-Scaled BC', color='orange')
    axs[4].plot(time_bc, smooth_scaled_mass_frac, label='Scaled BC', color='green')
    axs[4].set_ylabel('BC mass fraction')
    axs[4].set_ylim(panel_ranges['bc_mass_frac'])
    axs[4].set_yscale('log')
    axs[4].legend(ncol=3,loc='upper right')
    
    pcm = axs[5].pcolormesh(
        distr_time_edges, 
        distr_diam_bin_edges_nm, 
        mass_distr_non_scaled_ngm3.T,                             
        cmap='rainbow', 
        norm=mcolors.LogNorm(vmin=panel_ranges['bc_mass_distr'][0],
                         vmax=panel_ranges['bc_mass_distr'][1]), 
        shading='auto'
                            )
    axs[5].set_yscale('log')
    axs[5].set_ylabel('D$_p$ (nm)')
    axs[5].set_xlabel('Time')
    cax = inset_axes(
        axs[5],
        width="100%",    # full panel width
        height="5%",     # small vertical height
        loc='lower center',
        borderpad=-4.2    # adjust spacing so it sits just below the panel
    )
    cbar = plt.colorbar(pcm, cax=cax, orientation='horizontal')
    cbar.set_label('dM/dlogDp (ng m$^{-3}$)')
    
    plt.savefig(png_filepath, dpi=300)
    # plt.show()
    plt.close(fig)