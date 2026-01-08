# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 14:19:07 2025

@author: eedward5

Calculating the detection efficiency of the SP2 using SP2 and CPC data from 
August 29, 2025.

"""
import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import h5py
from scipy.optimize import brentq
import ZB_PSL_gather_all_PSL_data_compare_laser_power as psl
import ZF_Changes_in_BC_mass_number_after_applying_detection_efficiency as mass_diff

diam_to_mass_coefs = { 
    'Aquadag': [-0.096, 0.00422, -4.82e-5, 6.26e-7, -5.65e-10, -1.99e-13, 3.8e-16], # Based on Gysel (2011) www.atmos-meas-tech.net/4/2851/2011/ doi:10.5194/amt-4-2851-2011
    'Fullerene soot': [-0.298, 0.01055, -1.071e-4, 8.97e-7, -1.441e-9, 1.412e-12, -8.53e-16, 2.16e-19]
    }

def diam_to_mass(diams, coefs):
    masses = []
    if isinstance(diams, (np.number, int, float)):  # if someone passed a single number
        diams = [diams]
    for diam in diams:
        mass = sum(c * diam**i for i, c in enumerate(coefs))
        masses.append(mass)
    return np.array(masses)

def mass_to_diam(masses, coefs, d_min=1, d_max=1000):
    """
    Convert mass -> diameter using polynomial coefficients.
    
    Parameters
    ----------
    masses : float or list/array
        Input mass or masses to convert.
    coefs : list
        Polynomial coefficients for diam->mass relation.
    d_min, d_max : float
        Bounds to search for roots (diameter range).
    
    Returns
    -------
    np.ndarray
        Array of diameters corresponding to input masses.
    """
    if isinstance(masses, (int, float)):
        masses = [masses]
    
    diams = []
    for m in masses:
        # Define function f(d) = poly(d) - m
        f = lambda d: sum(c * d**i for i, c in enumerate(coefs)) - m
        try:
            d = brentq(f, d_min, d_max)  # root finding
        except ValueError:
            d = np.nan  # no solution in range
        diams.append(d)
    return np.array(diams)

def sp2_pkrange_per_diam_aquadag_fullerene(sp2_filepath, aquadag_diams, aquadag_masses, 
                         fullerene_diams = None, fullerene_masses = None,
                         aquadag_row_num = 3, aquadag_column_num = 5,
                         fullerene_row_num = 3, fullerene_column_num = 5,
                         pkht_bin_ranges = [(0,30000),(0,8000)], min_pkhts=[3300, 330], 
                         bins=100, normalize=True, skip=5):
    fs = 12
    fs2 = 10
    incand_pkht_dict = {'ch1': [], 'ch5': []}    
    
    with xr.open_dataset(sp2_filepath) as ds:
        time = ds['TimeWave'].values
        incand_pkht_dict['ch1'] = ds['PkHt_ch1'].values
        incand_pkht_dict['ch5'] = ds['PkHt_ch5'].values
        dma_diams = ds['DMA diameter nm'].values
        particle_type = ds['Particle type'].values
        
        if 'Run' in ds:
            run_num = ds['Run'].values
        else:
            run_num = None

    for particle_type_str, diams, masses, row_num, column_num in zip(['Aquadag','Fullerene soot'], [aquadag_diams, fullerene_diams],[aquadag_masses, fullerene_masses], [aquadag_row_num, fullerene_row_num], [aquadag_column_num, fullerene_column_num]):
        particle_type_rows = (particle_type == particle_type_str)
        
        for min_pkht, pkht_bin_range, (ch, incand_pkhts) in zip(min_pkhts, pkht_bin_ranges, incand_pkht_dict.items()): 
            pkht_threshold = (incand_pkhts >= min_pkht)
            pkht_unsaturated = (incand_pkhts < 63000)
            
            fig, axs = plt.subplots(row_num, column_num, figsize=(20, 16))
            axs = axs.flatten()
            fig.suptitle(f'Peak height vs diam - {ch} - {particle_type_str}', fontsize=fs, fontweight='bold')
            
            pkht_bin_edges = np.linspace(pkht_bin_range[0],pkht_bin_range[1], bins+1)
            pkht_bin_centers = (pkht_bin_edges[:-1] + pkht_bin_edges[1:]) / 2
            
            for ax, diam, mass in zip(axs, diams, masses):
                valid_rows = particle_type_rows & (dma_diams == diam) & pkht_threshold & pkht_unsaturated
                valid_pkhts = incand_pkhts[valid_rows]
                if valid_pkhts.size == 0:
                    print(f'No valid peaks for {particle_type_str} {ch} {diam:.2f} nm')
                    continue

                
                if run_num is not None:
                    valid_run_num = run_num[valid_rows]
                    unique_runs = np.unique(valid_run_num)
                    y_vals = np.linspace(0.8, 0.5, len(unique_runs))
                
                    for run_val, y_val in zip(unique_runs, y_vals):
                        run_mask = valid_run_num == run_val
                        run_pkhts = valid_pkhts[run_mask]
                
                        # Histogram
                        pkht_N = run_pkhts.size
                        pkht_counts, _ = np.histogram(run_pkhts, bins=pkht_bin_edges, density=normalize)
                        pkht_counts_trimmed = pkht_counts[skip:-skip]
                        pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
                
                        if pkht_counts_trimmed.size > 0:
                            pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                        else:
                            pkht_mode_val = np.nan            
                
                        ax.hist(run_pkhts, bins=pkht_bin_edges, alpha=0.5, density=normalize,
                                label=f'Run {run_val}')
                        ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                        ax.text(0.9, y_val, f'Run {run_val}\nN = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                                    fontsize=fs2, ha='right', va='top', 
                                transform=ax.transAxes)
                
                    ax.set_xlim(pkht_bin_range)
                    ax.set_ylim(0,0.0008)
                    ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                    ax.text(0.05, 0.98, f'{particle_type_str} {diam} nm - {mass:.2f} fg',
                                 fontsize=fs2, fontweight='bold', ha='left', va='top', 
                             transform=ax.transAxes)
                    ax.legend(fontsize=fs2, loc='upper right')
                else:
                    # Find modes
                    pkht_N = valid_pkhts.size
                    pkht_counts, _ = np.histogram(valid_pkhts, bins=pkht_bin_edges, density=normalize)
                    pkht_counts_trimmed = pkht_counts[skip:-skip]
                    pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
                    
                    if pkht_counts_trimmed.size > 0:
                        pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                    else:
                        pkht_mode_val = np.nan            
                    
                    
                    ax.hist(valid_pkhts, bins=pkht_bin_edges, color='steelblue', alpha=0.7, 
                                density=normalize, edgecolor='black')
                    ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                    ax.set_xlim(pkht_bin_range)
                    ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                    ax.text(0.05, 0.98, f'{particle_type_str} {diam} nm - {mass:.2f} fg', fontsize=fs2, fontweight='bold',
                            ha='left', va='top', transform=ax.transAxes)
                    ax.text(0.9, 0.8, f'N = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                                fontsize=fs2, ha='right', va='top', 
                            transform=ax.transAxes)
                
            plt.show()
            
def sp2_pkrange_per_diam_aquadag(sp2_filepath, aquadag_diams, aquadag_masses,                  
                         aquadag_row_num = 3, aquadag_column_num = 5,
                         pkht_bin_ranges = [(0,50000),(0,8000)], min_pkhts=[0, 0], 
                         y_max_vals = [0.05, 0.005], bins=100, normalize=True, skip=5):
    fs = 12
    fs2 = 10
    incand_pkht_dict = {'ch1': [], 'ch5': []}    
    
    with xr.open_dataset(sp2_filepath) as ds:
        time = ds['TimeWave'].values
        incand_pkht_dict['ch1'] = ds['PkHt_ch1'].values
        incand_pkht_dict['ch5'] = ds['PkHt_ch5'].values
        dma_diams = ds['DMA diameter nm'].values
        particle_type = ds['Particle type'].values
        
        if 'Run' in ds:
            run_num = ds['Run'].values
        else:
            run_num = None
            
    particle_type_str = 'Aquadag'
    particle_type_rows = (particle_type == particle_type_str)
    for min_pkht, pkht_bin_range, y_max, (ch, incand_pkhts) in zip(min_pkhts, pkht_bin_ranges, y_max_vals, incand_pkht_dict.items()): 
        pkht_threshold = (incand_pkhts >= min_pkht)
        pkht_unsaturated = (incand_pkhts < 64000)
        
        fig, axs = plt.subplots(aquadag_row_num, aquadag_column_num, figsize=(20, 16))
        axs = axs.flatten()
        fig.suptitle(f'Peak height vs diam - {ch} - {particle_type_str}', fontsize=fs, fontweight='bold')
        
        pkht_bin_edges = np.linspace(pkht_bin_range[0],pkht_bin_range[1], bins+1)
        pkht_bin_centers = (pkht_bin_edges[:-1] + pkht_bin_edges[1:]) / 2
        
        for ax, diam, mass in zip(axs, aquadag_diams, aquadag_masses):
            valid_rows = particle_type_rows & (dma_diams == diam) & pkht_threshold & pkht_unsaturated
            valid_pkhts = incand_pkhts[valid_rows]
            if valid_pkhts.size == 0:
                print(f'No valid peaks for {particle_type_str} {ch} {diam:.2f} nm')
                continue
            
            if run_num is not None:
                valid_run_num = run_num[valid_rows]
                unique_runs = np.unique(valid_run_num)
                y_vals = np.linspace(0.8, 0.5, len(unique_runs))
            
                for run_val, y_val in zip(unique_runs, y_vals):
                    run_mask = valid_run_num == run_val
                    run_pkhts = valid_pkhts[run_mask]
            
                    # Histogram
                    pkht_N = run_pkhts.size
                    pkht_counts, _ = np.histogram(run_pkhts, bins=pkht_bin_edges, density=normalize)
                    pkht_counts_trimmed = pkht_counts[skip:-skip]
                    pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
            
                    if pkht_counts_trimmed.size > 0:
                        pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                    else:
                        pkht_mode_val = np.nan            
            
                    ax.hist(run_pkhts, bins=pkht_bin_edges, alpha=0.5, density=normalize,
                            label=f'Run {run_val}')
                    ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                    ax.text(0.9, y_val, f'Run {run_val}\nN = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                                fontsize=fs2, ha='right', va='top', 
                            transform=ax.transAxes)
            
                ax.set_xlim(pkht_bin_range)
                ax.set_ylim(0,y_max)
                ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                ax.text(0.05, 0.98, f'{particle_type_str} {diam} nm - {mass:.2f} fg',
                             fontsize=fs2, fontweight='bold', ha='left', va='top', 
                         transform=ax.transAxes)
                ax.legend(fontsize=fs2, loc='upper right')
            else:
                # Find modes
                pkht_N = valid_pkhts.size
                pkht_counts, _ = np.histogram(valid_pkhts, bins=pkht_bin_edges, density=normalize)
                pkht_counts_trimmed = pkht_counts[skip:-skip]
                pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
                
                if pkht_counts_trimmed.size > 0:
                    pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                else:
                    pkht_mode_val = np.nan                            
                
                ax.hist(valid_pkhts, bins=pkht_bin_edges, color='steelblue', alpha=0.7, 
                            density=normalize, edgecolor='black')
                ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                ax.set_xlim(pkht_bin_range)
                ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                ax.text(0.05, 0.98, f'{particle_type_str} {diam} nm - {mass:.2f} fg', fontsize=fs2, fontweight='bold',
                        ha='left', va='top', transform=ax.transAxes)
                ax.text(0.9, 0.8, f'N = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                            fontsize=fs2, ha='right', va='top', 
                        transform=ax.transAxes)
            
        plt.show()
        
def sp2_pkrange_per_diam_ammso4(sp2_filepath, ammso4_diams,                  
                         ammso4_row_num = 4, ammso4_column_num = 5,
                         pkht_bin_ranges = [(0,64000),(0,64000)], min_pkhts=[0, 0], 
                         y_max_vals = [0.0004, 0.0004], bins=100, normalize=True, skip=5):
    fs = 12
    fs2 = 10
    scat_pkht_dict = {'ch0': [], 'ch4': []}    
    
    with xr.open_dataset(sp2_filepath) as ds:
        time = ds['TimeWave'].values
        scat_pkht_dict['ch0'] = ds['PkHt_ch0'].values
        scat_pkht_dict['ch4'] = ds['PkHt_ch4'].values
        dma_diams = ds['DMA diameter nm'].values
        particle_type = ds['Particle type'].values
        
        if 'Run' in ds:
            run_num = ds['Run'].values
        else:
            run_num = None
            
        if 'Laser_V' in ds:
            laser_v = ds['Laser_V'].values
        else:
            laser_v = None
            
    particle_type_str = 'AmmSO4'
    particle_type_rows = (particle_type == particle_type_str)
    for min_pkht, pkht_bin_range, y_max, (ch, scat_pkhts) in zip(min_pkhts, pkht_bin_ranges, y_max_vals, scat_pkht_dict.items()): 
        pkht_threshold = (scat_pkhts >= min_pkht)
        pkht_unsaturated = (scat_pkhts < 64000)
        
        fig, axs = plt.subplots(ammso4_row_num, ammso4_column_num, figsize=(20, 16))
        axs = axs.flatten()
        fig.suptitle(f'Peak height vs diam - {ch} - {particle_type_str}', fontsize=fs, fontweight='bold')
        
        pkht_bin_edges = np.linspace(pkht_bin_range[0],pkht_bin_range[1], bins+1)
        pkht_bin_centers = (pkht_bin_edges[:-1] + pkht_bin_edges[1:]) / 2
        
        for ax, diam in zip(axs, ammso4_diams):
            valid_rows = particle_type_rows & (dma_diams == diam) & pkht_threshold & pkht_unsaturated
            valid_pkhts = scat_pkhts[valid_rows]
            if valid_pkhts.size == 0:
                print(f'No valid peaks for {particle_type_str} {ch} {diam:.2f} nm')
                continue
            if run_num is not None and laser_v is not None:

                valid_run_num = run_num[valid_rows]
                valid_laser_v = laser_v[valid_rows]
                run_laser_pairs = np.unique(list(zip(valid_run_num, valid_laser_v)), axis=0)
                y_text_vals = np.linspace(0.8, 0.2, len(run_laser_pairs))
            
                for (run_val, lv_val), y_text_val in zip(run_laser_pairs, y_text_vals):
                    pair_mask = (valid_run_num == run_val) & (valid_laser_v == lv_val)
                    pair_pkhts = valid_pkhts[pair_mask]
            
                    # Histogram
                    pkht_N = pair_pkhts.size
                    pkht_counts, _ = np.histogram(pair_pkhts, bins=pkht_bin_edges, density=normalize)
                    if skip == 0:
                        pkht_counts_trimmed = pkht_counts
                        pkht_bin_centers_trimmed = pkht_bin_centers
                    else:
                        pkht_counts_trimmed = pkht_counts[skip:-skip]
                        pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
            
                    if pkht_counts_trimmed.size > 0:
                        pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                    else:
                        pkht_mode_val = np.nan            
            
                    ax.hist(pair_pkhts, bins=pkht_bin_edges, alpha=0.5, density=normalize,
                            label=f'Run {run_val:.0f}, V={lv_val:.1f}')
                    ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                    ax.text(0.9, y_text_val, f'Run {run_val:.0f}, V={lv_val:.1f}\nN = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                                fontsize=fs2, ha='right', va='top', 
                            transform=ax.transAxes)
            
                ax.set_xlim(pkht_bin_range)
                ax.set_ylim(0,y_max)
                ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                ax.text(0.01, 0.98, f'{particle_type_str} {diam} nm',
                             fontsize=fs2, fontweight='bold', ha='left', va='top', 
                         transform=ax.transAxes)
                ax.legend(fontsize=fs2, loc='upper right')
            else:
                # Find modes
                pkht_N = valid_pkhts.size
                pkht_counts, _ = np.histogram(valid_pkhts, bins=pkht_bin_edges, density=normalize)
                pkht_counts_trimmed = pkht_counts[skip:-skip]
                pkht_bin_centers_trimmed = pkht_bin_centers[skip:-skip]
                
                if pkht_counts_trimmed.size > 0:
                    pkht_mode_val = pkht_bin_centers_trimmed[np.argmax(pkht_counts_trimmed)]
                else:
                    pkht_mode_val = np.nan                            
                
                ax.hist(valid_pkhts, bins=pkht_bin_edges, color='steelblue', alpha=0.7, 
                            density=normalize, edgecolor='black')
                ax.axvline(pkht_mode_val, color='r', linestyle='--', linewidth=2)
                ax.set_xlim(pkht_bin_range)
                ax.set_xlabel(f'{ch} Peak Height', fontsize=fs2)
                ax.text(0.05, 0.98, f'{particle_type_str} {diam} nm', fontsize=fs2, fontweight='bold',
                        ha='left', va='top', transform=ax.transAxes)
                ax.text(0.9, 0.8, f'N = {pkht_N}\nMode = {pkht_mode_val:.1f}', 
                            fontsize=fs2, ha='right', va='top', 
                        transform=ax.transAxes)
            
        plt.show()
               
def bc_in_pkht_rng_each_second(sp2_filepaths, cpc_data_dict, hk_data_dict,
                               diam_to_pkht_range_map, fig_filepath, pkht_thresholds):
    max_pkht = 64000
    results = {}

    # --- Loop over particle types (Aquadag, Fullerene soot)
    for particle_type_str in ["Aquadag", "Fullerene soot"]:
        results[particle_type_str] = {}
        for ch in ['ch1', 'ch5']:
            pkht_threshold = pkht_thresholds[ch]
            results[particle_type_str][ch] = {}
            n_rows = diam_to_pkht_range_map[particle_type_str][ch]['n_rows']
            n_cols = diam_to_pkht_range_map[particle_type_str][ch]['n_cols']

            # --- Loop over diameters for this particle type and channel
            for panel_label, diam_info in diam_to_pkht_range_map[particle_type_str][ch]['diam_map'].items():
                diam = diam_info['diam']
                pkht_range = diam_info['pkht_range']
                file_id = diam_info['file_loc']
                sp2_filepath = sp2_filepaths[file_id]
                cpc_data = cpc_data_dict[file_id]
                hk_data = hk_data_dict[file_id]
                
                with xr.open_dataset(sp2_filepath) as ds:
                    time = ds['TimeWave'].values
                    pkht_vals = ds[f'PkHt_{ch}'].values
                    dma_diams = ds['DMA diameter nm'].values
                    particle_type = ds['Particle type'].values                    
    
                if "Time_SPM" not in cpc_data:
                    if np.issubdtype(cpc_data['Time'].dtype, np.datetime64):
                        cpc_data['Time_SPM'] = (
                            cpc_data['Time'].dt.hour * 3600 +
                            cpc_data['Time'].dt.minute * 60 +
                            cpc_data['Time'].dt.second
                        )
                    else:
                        cpc_data['Time'] = pd.to_datetime(cpc_data['Time'], format="%H:%M:%S").dt.time
                        cpc_data['Time_SPM'] = (
                            cpc_data['Time'].apply(lambda t: t.hour*3600 + t.minute*60 + t.second)
                        )
                
                hk_time_spm = hk_data['Time'].values
                flow = hk_data['Sample Flow LFE'].values
                duty_cycle = hk_data['Duty Cycle'].values
    
                for i in range(1, len(flow)):
                    if flow[i] == 0:
                        flow[i] = flow[i - 1]
    
                flow_ccs = flow / 60. * (duty_cycle / 100.)
                flow_ccs = np.where(flow_ccs == 0, 2, flow_ccs)
    
                # --- Select valid rows
                valid_rows = (
                    (particle_type == particle_type_str) &
                    (dma_diams == diam) &
                    (pkht_vals >= pkht_range[0]) &
                    (pkht_vals <= pkht_range[1]) &
                    (pkht_vals >= pkht_threshold) &
                    (pkht_vals < max_pkht)
                )
    
                test_rows = ((particle_type == particle_type_str) &
                             (dma_diams == diam))
                if not test_rows.any():
                    continue
    
                first_time = int(np.floor(time[test_rows].min()))
                last_time = int(np.floor(time[test_rows].max()))
                time_bins = np.arange(first_time, last_time+2, 1)
                time_bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
                flow_interp = np.interp(time_bin_centers, hk_time_spm, flow_ccs)
    
                time_valid = np.floor(time[valid_rows]).astype(int)
                counts, _ = np.histogram(time_valid, bins=time_bins)
    
                cpc_mask = (cpc_data['Time_SPM'] >= first_time) & (cpc_data['Time_SPM'] <= last_time)
                cpc_subset = cpc_data.loc[cpc_mask, ['Time_SPM', 'Concentration (#/cm³)']]
    
                # --- Store results (organize by particle, diameter, run_id)
                if panel_label not in results[particle_type_str][ch]:
                    results[particle_type_str][ch][panel_label] = {}
    
                results[particle_type_str][ch][panel_label] = {
                    "diam": diam,
                    "SP2_time_bins": time_bins[:-1],
                    "SP2_time_bin_centers": time_bin_centers,
                    "SP2_counts": counts,
                    "SP2_flow": flow_interp,
                    "SP2_numb_conc": counts / flow_interp,
                    'CPC_time': cpc_subset['Time_SPM'].to_numpy(),
                    'CPC_numb_conc': cpc_subset['Concentration (#/cm³)'].to_numpy()
                }

            # --- Once all diameters for this particle_type and channel are processed, plot
            fig = plot_sp2_vs_cpc_time_series(results[particle_type_str][ch], particle_type_str,
                                  ch, n_rows=n_rows, n_cols=n_cols)
            fig_name = os.path.join(fig_filepath, f'{particle_type_str}_{ch}_cpc_sp2_timeseries_{file_id}.png')
            plt.show()
            plt.savefig(fig_name, dpi=300)

    return results



def plot_sp2_vs_cpc_time_series(results, particle_type_str, ch, n_rows=3, n_cols=3):
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows), sharex=False)
    fig.suptitle(f'{particle_type_str} {ch}', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    used = 0

    for used, (panel_label, data) in enumerate(results.items()):
        ax = axes[used]
        diam = data['diam']
        mass = diam_to_mass(diam, diam_to_mass_coefs[particle_type_str])
        
        # --- SP2 counts per second ---
        sp2_time = data['SP2_time_bin_centers']
        sp2_counts = data['SP2_numb_conc']
        ax.plot(sp2_time, sp2_counts, color='black', label='SP2 (#/cm³)')

        # --- CPC concentrations ---
        cpc_time = data['CPC_time']
        cpc_conc = data['CPC_numb_conc']
        ax2 = ax.twinx()
        ax2.plot(cpc_time, cpc_conc, color='blue', label='CPC (#/cm³)')

        # --- synchronize y-axes ---
        ymin = min(sp2_counts.min(), cpc_conc.min())
        ymax = max(sp2_counts.max(), cpc_conc.max())
        ax.set_ylim(ymin, ymax)
        ax2.set_ylim(ymin, ymax)

        # Titles, labels
        ax.set_title(f'{panel_label} - Mass: {mass[0]:.2f} fg')
        ax.set_xlabel('Time (s past midnight)')
        ax.set_ylabel('SP2 (#/cm³)', color='black')
        ax2.set_ylabel('CPC (#/cm³)', color='blue')

    # Remove unused axes (if fewer than nrows*ncols)
    for j in range(used+1, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    return fig

def aquadag_fullerene_pkht_histograms(sp2_filepaths, fig_map, fig_filepath):
    max_pkht = 64000
    results = {}

    # --- Loop over particle types (Aquadag, Fullerene soot)
    for particle_type_str in ["Aquadag", "Fullerene soot"]:
        results[particle_type_str] = {}
        for ch in ['ch1', 'ch5']:
            pkht_threshold = 3300 if ch == 'ch1' else 330
            results[particle_type_str][ch] = {}
            n_rows = fig_map[particle_type_str][ch]['n_rows']
            n_cols = fig_map[particle_type_str][ch]['n_cols']
            overall_range = fig_map[particle_type_str][ch]['overall_peak_range']

            # --- Loop over diameters for this particle type and channel
            for panel_label, diam_info in fig_map[particle_type_str][ch]['diam_map'].items():
                diam = diam_info['diam']
                pkht_range = diam_info['pkht_range']
                file_id = diam_info['file_loc']
                sp2_filepath = sp2_filepaths[file_id]
                
                with xr.open_dataset(sp2_filepath) as ds:
                    pkht_vals = ds[f'PkHt_{ch}'].values
                    dma_diams = ds['DMA diameter nm'].values
                    particle_type = ds['Particle type'].values
    
                # --- Select valid rows
                valid_rows = (
                    (particle_type == particle_type_str) &
                    (dma_diams == diam) &
                    (pkht_vals >= pkht_threshold) &
                    (pkht_vals < max_pkht)
                )
    
                # --- Store results (organize by particle, diameter, run_id)
                if panel_label not in results[particle_type_str][ch]:
                    results[particle_type_str][ch][panel_label] = {}
    
                results[particle_type_str][ch][panel_label] = {
                    "diam": diam,
                    "Selected peak range": pkht_range,
                    "Valid peak heights": pkht_vals[valid_rows],
                }

            # --- Once all diameters for this particle_type and channel are processed, plot
            fig = plot_pkht_histograms_with_selected_range(results[particle_type_str][ch], particle_type_str,
                                  ch, n_rows=n_rows, n_cols=n_cols, overall_pkht_range = overall_range)
            fig_name = os.path.join(fig_filepath, f'{particle_type_str}_{ch}_pkht_hist_selected_range.png')            
            plt.savefig(fig_name, dpi=300)
            # plt.show()

    return

def plot_pkht_histograms_with_selected_range(results, particle_type_str, 
                                             ch, n_rows=3, n_cols=3, 
                                             overall_pkht_range = (330,64000), 
                                             bins=100, normalize=True, fs=12, fs2=12):
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows), sharex=False)
    fig.suptitle(f'{particle_type_str} {ch}', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (panel_label, data) in enumerate(results.items()):
        ax = axes[i]
        selected_peak_range = data['Selected peak range']
        diam = data['diam']
        mass = diam_to_mass(diam, diam_to_mass_coefs[particle_type_str])
        
        valid_pkhts = data['Valid peak heights']
        
        pkht_bin_edges = np.linspace(overall_pkht_range[0],overall_pkht_range[1], bins+1)
        pkht_bin_centers = (pkht_bin_edges[:-1] + pkht_bin_edges[1:]) / 2
        
        pkht_N = valid_pkhts.size
        pkht_counts, _ = np.histogram(valid_pkhts, bins=pkht_bin_edges, density=normalize)
        
        ax.hist(valid_pkhts, bins=pkht_bin_edges, color='steelblue', alpha=0.7, 
                    density=normalize, edgecolor=None)
        ax.axvline(selected_peak_range[0], color='r', linestyle='--', linewidth=2)
        ax.axvline(selected_peak_range[1], color='r', linestyle='--', linewidth=2)
        ax.set_xlim(overall_pkht_range)        
        # ax.text(0.05, 0.98, f'{particle_type_str} {panel_label} - {mass[0]:.2f} fg', fontsize=fs2, fontweight='bold',
        #         ha='left', va='top', transform=ax.transAxes)
        ax.text(0.9, 0.8, f'N = {pkht_N}', 
                    fontsize=fs2, ha='right', va='top', 
                transform=ax.transAxes)

        # Titles, labels
        ax.set_title(f'{panel_label} - Mass: {mass[0]:.2f} fg')
        ax.set_xlabel(f'Peak Height', fontsize=fs2)
        ax.set_ylabel('Normalized frequency', color='black')

    # Remove unused axes (if fewer than nrows*ncols)
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    return fig

def process_detection_efficiency(results, fig_filepath, date_str, smooth_window=5, fs=14, fs2=12, sp2_n_conc_str = 'Any_incand_numb_conc'):
    """
    Smooth CPC and SP2 number concentrations (moving average over N seconds),
    compute detection efficiency, and return summary stats (median, mean, std).
    
    Parameters
    ----------
    results : dict
        Nested dict with keys [particle_type_str][ch][panel_label] and data inside.
    smooth_window : int
        Window length in seconds for smoothing.
        sp2_n_conc_str = 'Any_incand_numb_conc' or 'SP2_numb_conc'
        
    """
    stats_summary = {}

    for particle_type_str, ch_dict in results.items():
        stats_summary[particle_type_str] = {}

        for ch, panel_dict in ch_dict.items():
            if ch == 'ch1':
                n_rows = 3 
                n_cols = 4
            elif ch == 'ch5':
                n_rows = 3 
                n_cols = 5
            stats_summary[particle_type_str][ch] = {}

            for panel_label, data in panel_dict.items():
                diam = data['diam']
                sp2_time = data['SP2_time_bin_centers']
                sp2_numb_conc = data[sp2_n_conc_str]

                cpc_time = data['CPC_time']
                cpc_numb_conc = data['CPC_numb_conc']

                # --- Smooth with rolling mean (time in seconds)
                sp2_series = pd.Series(sp2_numb_conc, index=sp2_time)
                cpc_series = pd.Series(cpc_numb_conc, index=cpc_time)

                sp2_smoothed = sp2_series.rolling(window=smooth_window, center=True, min_periods=1).mean()
                cpc_smoothed = cpc_series.rolling(window=smooth_window, center=True, min_periods=1).mean()

                # --- Interpolate CPC onto SP2 times
                cpc_on_sp2 = np.interp(sp2_time, cpc_smoothed.index.values, cpc_smoothed.values)

                # --- Detection efficiency
                det_eff = sp2_smoothed.values / cpc_on_sp2
                det_eff = np.where(np.isfinite(det_eff), det_eff, np.nan)

                if det_eff.size == 0:
                    continue  # skip if no data

                # --- Summary stats
                median_val = np.nanmedian(det_eff)
                mean_val = np.nanmean(det_eff)
                std_val = np.nanstd(det_eff)

                stats_summary[particle_type_str][ch][panel_label] = {
                    'diam': diam,
                    'sp2 time': sp2_time,
                    'detection eff values': det_eff,
                    "median": median_val,
                    "mean": mean_val,
                    "std": std_val
                }
                
            fig = plot_det_eff_time_series_stats(stats_summary[particle_type_str][ch], particle_type_str, 
                                                       ch, n_rows=n_rows, n_cols=n_cols)
            os.makedirs(fig_filepath, exist_ok=True)
            fig_name = os.path.join(fig_filepath, f'{particle_type_str}_{ch}_{date_str}_any_incand_HDF.png')            
            plt.savefig(fig_name, dpi=300)
            # plt.show()

    return stats_summary 

def plot_det_eff_time_series_stats(stats_summary, particle_type_str, ch, n_rows=3, n_cols=5,
                                   fs=12, fs2=12):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows), sharex=False)
    fig.suptitle(f'{particle_type_str} {ch} - Detection Efficiency', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (panel_label, data) in enumerate(stats_summary.items()):
        ax = axes[i]
        diam = data['diam']
        mass = diam_to_mass(diam, diam_to_mass_coefs[particle_type_str])[0]
        det_eff_data = data['detection eff values']
        sp2_time = data['sp2 time']
        median_val = data['median']
        
        ax.plot(sp2_time, det_eff_data, label="Detection Efficiency", color="tab:blue")
        ax.axhline(median_val, color="r", linestyle="--", label=f"Median = {median_val:.2f}")
        ax.set_title(f"{panel_label} — {mass:.2f} fg", fontsize=fs, fontweight='bold')
        ax.set_xlabel("Time (s past midnight)", fontsize=fs2)
        ax.set_ylabel("Detection Efficiency (SP2 / CPC)", fontsize=fs2)
        ax.set_ylim(0,1)
        ax.text(0.5,0.6,f'Median: {median_val:.2f}',fontsize=fs2,ha='left', va='bottom', 
                transform=ax.transAxes)

    # Remove unused axes (if fewer than nrows*ncols)
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    return fig
        
def compare_aquadag_minicast_fullerene_soot_pkhts(aquadag_asia_aq_filepath,
                                                  minicast_filepath,
                                                  aquadag_0829_0909_filepath,
                                                  fullerene_0909_filepath):
    test = 1  

def plot_det_eff_info_on_shuka_2010_figs(excel_filepath,  
                                         sde_range=(0,1.3), 
                                         laser_inten_range=(150,460), 
                                         bc_mass_range=(0.03,33)):
    schwarz_det_eff_300_450 = pd.read_excel(excel_filepath, sheet_name = 'Schwarz Det Eff 300 450')
    schwarz_det_eff_laser_intens = pd.read_excel(excel_filepath, sheet_name = 'Schwarz Det Eff vs Laser Intens')
    lab_0909_results = pd.read_excel(excel_filepath, sheet_name = 'Aquadag Fullerene 09092025')
    lab_0919_results = pd.read_excel(excel_filepath, sheet_name = 'Aquadag Fullerene 09192025')
    # PICK UP HERE Nov 18 2025
    styles = {
    "SDE 0.19 fg": {"color": "red", "marker": "D"},    # solid diamonds
    "SDE 0.77 fg": {"color": "magenta", "marker": "D"},# magenta diamonds
    "SDE 1.07 fg": {"color": "green", "marker": "v"},  # upside-down triangles
    "SDE 1.47 fg": {"color": "skyblue", "marker": "o"},# sky blue circles
    "SDE 2.17 fg": {"color": "navy", "marker": "s"},   # navy squares
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 10), sharex=False)
    fig.suptitle(f'Schwarz et al. (2010) with lab test results 20250909 and 20250919', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    # First panel: Laser intensity vs. SP2 Det. Eff for different rBC masses
    for col, style in styles.items():
        axes[0].plot(schwarz_det_eff_laser_intens['Laser Intensity'],
                schwarz_det_eff_laser_intens[col],
                marker=style["marker"], color=style["color"], linestyle="-",
                label=col.split()[-2] + " " + col.split()[-1])  # just the "X.XX fg" part)
        
    for i, (lab_results, laser_intens, mass_header, aquadag_mass_header, aquadag_sde_header, \
        fullerene_mass_header, fullerene_sde_header, date_str) in enumerate(
            zip([lab_0909_results, lab_0919_results],
                [250, 300],
                ['Aquadag mass', 'Mass'],
                ['Aquadag mass', 'Mass'],
                ['Aquadag BBLG SDE', 'Aquadag_final_SDE'],
                ['Fullerene mass', 'Mass'],
                ['Fullerene BBLG SDE', 'Fullerene_final_SDE'],
                ['20250909','20250919'])
    ):

        if i == 0:
            valid_rows = [0,1,2,3]
            colors = ['green','skyblue','purple','navy']
            markers = ["v", "o","D","s"]
        else:
            valid_rows = [0,2,3,4,6]
            colors = ['red','magenta','green','skyblue','navy']
            markers = ["D", "D","v","o","s"]
            
        aquadag_masses = lab_results[aquadag_mass_header][valid_rows]
        aquadag_SDE = lab_results[aquadag_sde_header][valid_rows]
        
        fullerene_masses = lab_results[fullerene_mass_header][valid_rows]
        fullerene_SDE = lab_results[fullerene_sde_header][valid_rows]
        
        for j, (aq_sde, aq_mass, full_sde, full_mass, color, marker) in enumerate(
                zip(aquadag_SDE, aquadag_masses,
                fullerene_SDE, fullerene_masses, 
                colors, markers)
        ):
            aq_label = f'{aq_mass} fg - Lab {date_str}'
            full_label = None  # you probably don’t want duplicate labels for fullerene
            axes[0].scatter(laser_intens, aq_sde, marker=marker,color=color,label=aq_label)
            axes[0].scatter(laser_intens, full_sde, marker=marker,color=color, label=full_label)
            
    #axes[0].text(260,0.1,"Aquadag", fontsize=8,ha='left', va='bottom') 
    #axes[0].text(260,0.5,"Fullerene Soot", fontsize=8,ha='right', va='bottom')
    # Axis labels & formatting
    axes[0].set_xlabel("Laser Intensity (nW/(220-nm PSL))", fontsize=12)
    axes[0].set_ylabel("SP2 Detection Efficiency", fontsize=12)
    axes[0].legend(title="Mass", fontsize=10)
    axes[0].set_xlim(laser_inten_range)
    axes[0].set_ylim(sde_range)
    
    # Your desired tick locations
    tick_values = [0.03, 0.04, 0.05, 0.06, 0.07,
                   0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                   1, 2, 3, 4, 5, 6, 7, 10, 20, 30]
    
    # Your desired tick labels
    tick_labels = [3, 4, 5, 6, 7,
                   0.1, 2, 3, 4, 5, 6, 7,
                   1, 2, 3, 4, 5, 6, 7, 10, 20, 30]
    
    axes[1].plot(schwarz_det_eff_300_450['rBC mass fg'],schwarz_det_eff_300_450['SDE 450 nW'],
                 marker="s", color="black",linestyle="-", label="450 nW/(220-nm PSL)")
        
    axes[1].plot(schwarz_det_eff_300_450['rBC mass fg'],schwarz_det_eff_300_450['SDE 300 nW'],
                 marker="s", color="red",linestyle="--", 
                 markerfacecolor='none', markeredgecolor='red', 
                 label="300 nW/(220-nm PSL)") 
    
    axes[1].plot(lab_0919_results['Mass'],lab_0919_results['Aquadag_final_SDE'],
                 marker="s", color="purple",linestyle="--", label="300 nW/(220-nm PSL) - Aquadag")
    axes[1].plot(lab_0919_results['Mass'],lab_0919_results['Fullerene_final_SDE'],
                 marker="s", color="lightgreen",linestyle="-", label="300 nW/(220-nm PSL) - Fullerene Soot")
    
    axes[1].plot(lab_0909_results['Aquadag mass'],lab_0909_results['Aquadag BBLG SDE'],
                 marker="s", color="navy",linestyle="--", label="250 nW/(220-nm PSL) - Aquadag")
    axes[1].plot(lab_0909_results['Fullerene mass'],lab_0909_results['Fullerene BBLG SDE'],
                 marker="s", color="skyblue",linestyle="-", label="250 nW/(220-nm PSL) - Fullerene Soot")
    
    
    axes[1].set_xlabel("rBC mass (fg)", fontsize=12)
    axes[1].set_ylabel("SP2 Detection Efficiency", fontsize=12)
    axes[1].legend(title="Laser intensity", fontsize=10)
    axes[1].set_xlim(bc_mass_range)
    axes[1].set_xscale('log')
    axes[1].set_ylim(sde_range)  
    axes[1].set_xticks(tick_values)
    axes[1].set_xticklabels(tick_labels)
    
    plt.show()
    
def plot_det_eff_info_on_shuka_2010_figs_all_incand(excel_filepath, 
                                         sheet_name = 'Aq FS All diams 20250919', 
                                         sde_range=(0,1.3), 
                                         laser_inten_range=(150,460), 
                                         bc_mass_range=(0.03,33)):
    schwarz_det_eff_300_450 = pd.read_excel(excel_filepath, sheet_name = 'Schwarz Det Eff 300 450')
    schwarz_det_eff_laser_intens = pd.read_excel(excel_filepath, sheet_name = 'Schwarz Det Eff vs Laser Intens')
    lab_0919_results = pd.read_excel(excel_filepath, sheet_name = sheet_name)
    # PICK UP HERE Nov 18 2025
    styles = {
    "SDE 0.19 fg": {"color": "red", "marker": "D"},    # solid diamonds
    "SDE 0.77 fg": {"color": "magenta", "marker": "D"},# magenta diamonds
    "SDE 1.07 fg": {"color": "green", "marker": "v"},  # upside-down triangles
    "SDE 1.47 fg": {"color": "skyblue", "marker": "o"},# sky blue circles
    "SDE 2.17 fg": {"color": "navy", "marker": "s"},   # navy squares
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 10), sharex=False)
    fig.suptitle(f'Schwarz et al. (2010) with Incand SP2 data 20250919', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    # First panel: Laser intensity vs. SP2 Det. Eff for different rBC masses
    for col, style in styles.items():
        axes[0].plot(schwarz_det_eff_laser_intens['Laser Intensity'],
                schwarz_det_eff_laser_intens[col],
                marker=style["marker"], color=style["color"], linestyle="-",
                label=col.split()[-2] + " " + col.split()[-1])  # just the "X.XX fg" part)
        
    valid_rows = [2, 4, 5, 6, 8]
    colors = ['red','magenta','green','skyblue','navy']
    markers = ["D", "D","v","o","s"]
            
    masses = lab_0919_results['Mass'][valid_rows]
    aquadag_SDE = lab_0919_results['Aquadag_final_SDE'][valid_rows]
    fullerene_SDE = lab_0919_results['Fullerene_final_SDE'][valid_rows]    
 
    for j, (mass, aq_sde, full_sde, color, marker) in enumerate(
                zip(masses, aquadag_SDE,
                fullerene_SDE, 
                colors, markers)
        ):
            aq_label = f'{mass} fg - Aquadag'
            full_label = None  # you probably don’t want duplicate labels for fullerene
            axes[0].scatter(300, aq_sde, marker=marker,color=color,label=aq_label)
            axes[0].scatter(300, full_sde, marker=marker,color=color, label=full_label)
            
    #axes[0].text(260,0.1,"Aquadag", fontsize=8,ha='left', va='bottom') 
    #axes[0].text(260,0.5,"Fullerene Soot", fontsize=8,ha='right', va='bottom')
    # Axis labels & formatting
    axes[0].set_xlabel("Laser Intensity (nW/(220-nm PSL))", fontsize=12)
    axes[0].set_ylabel("SP2 Detection Efficiency", fontsize=12)
    axes[0].legend(title="Mass", fontsize=10)
    axes[0].set_xlim(laser_inten_range)
    axes[0].set_ylim(sde_range)
    
    # Your desired tick locations
    tick_values = [0.03, 0.04, 0.05, 0.06, 0.07,
                   0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                   1, 2, 3, 4, 5]
    
    # Your desired tick labels
    tick_labels = [3, 4, 5, 6, 7,
                   0.1, 2, 3, 4, 5, 6, 7,
                   1, 2, 3, 4, 5]
    
    axes[1].plot(schwarz_det_eff_300_450['rBC mass fg'],schwarz_det_eff_300_450['SDE 450 nW'],
                 marker="s", color="black",linestyle="-", label="450 nW/(220-nm PSL)")
        
    axes[1].plot(schwarz_det_eff_300_450['rBC mass fg'],schwarz_det_eff_300_450['SDE 300 nW'],
                 marker="s", color="red",linestyle="--", 
                 markerfacecolor='none', markeredgecolor='red', 
                 label="300 nW/(220-nm PSL)") 
    
    axes[1].plot(lab_0919_results['Mass'],lab_0919_results['Aquadag_final_SDE'],
                 marker="s", color="blue",linestyle="--", label="300 nW/(220-nm PSL) - Aquadag")
    axes[1].plot(lab_0919_results['Mass'],lab_0919_results['Fullerene_final_SDE'],
                 marker="s", color="lightgreen",linestyle="-", label="300 nW/(220-nm PSL) - Fullerene Soot")

    axes[1].set_xlabel("rBC mass (fg)", fontsize=12)
    axes[1].set_ylabel("SP2 Detection Efficiency", fontsize=12)
    axes[1].legend(title="Laser intensity", fontsize=10)
    axes[1].set_xlim(bc_mass_range)
    axes[1].set_xscale('log')
    axes[1].set_ylim(sde_range)  
    axes[1].set_xticks(tick_values)
    axes[1].set_xticklabels(tick_labels)
    
    plt.show()
    
def time_ser_incand_purely_scat_count_ea_det_eff_test(sp2_filepaths, cpc_data_dict, hk_data_dict,
                               diam_to_pkht_range_map, fig_filepath, settings_dict):
    max_pkht = 64000
    sigma = 5
    results = {}

    # --- Loop over particle types (Aquadag, Fullerene soot)
    for particle_type_str in ["Aquadag", "Fullerene soot"]:
        results[particle_type_str] = {}
        for ch in ['ch1', 'ch5']:
            pkht_threshold = settings_dict[ch]['Higher']
            print(ch, settings_dict[ch]['Higher'], type(settings_dict[ch]['Higher']))
            print(pkht_threshold)
            results[particle_type_str][ch] = {}
            n_rows = diam_to_pkht_range_map[particle_type_str][ch]['n_rows']
            n_cols = diam_to_pkht_range_map[particle_type_str][ch]['n_cols']

            # --- Loop over diameters for this particle type and channel
            for panel_label, diam_info in diam_to_pkht_range_map[particle_type_str][ch]['diam_map'].items():
                diam = diam_info['diam']
                pkht_range = diam_info['pkht_range']
                file_id = diam_info['file_loc']
                sp2_filepath = sp2_filepaths[file_id]
                cpc_data = cpc_data_dict[file_id]
                hk_data = hk_data_dict[file_id]
                
                with h5py.File(sp2_filepath, 'r+') as hdf:
                    time = hdf['TimeWave'][:]
                    pkht_vals = hdf[f'PkHt_{ch}'][:]
                    dma_diams = hdf['DMA diameter nm'][:]
                    particle_type = hdf['Particle type'][:]
                    particle_type = np.array([p.decode('utf-8') if isinstance(p, bytes) else p for p in particle_type])
                    purely_scat_mask_1true = hdf['Purely_Scat_Mask_1True'][:]
                    valid_incand_mask_1true = hdf['Valid_Incand_Mask_1True'][:]
    
                if "Time_SPM" not in cpc_data:
                    if np.issubdtype(cpc_data['Time'].dtype, np.datetime64):
                        cpc_data['Time_SPM'] = (
                            cpc_data['Time'].dt.hour * 3600 +
                            cpc_data['Time'].dt.minute * 60 +
                            cpc_data['Time'].dt.second
                        )
                    else:
                        cpc_data['Time'] = pd.to_datetime(cpc_data['Time'], format="%H:%M:%S").dt.time
                        cpc_data['Time_SPM'] = (
                            cpc_data['Time'].apply(lambda t: t.hour*3600 + t.minute*60 + t.second)
                        )
                
                hk_time_spm = hk_data['Time'].values
                flow = hk_data['Sample Flow LFE'].values
                duty_cycle = hk_data['Duty Cycle'].values
    
                for i in range(1, len(flow)):
                    if flow[i] == 0:
                        flow[i] = flow[i - 1]
    
                flow_ccs = flow / 60. * (duty_cycle / 100.)
                flow_ccs = np.where(flow_ccs == 0, 2, flow_ccs)
    
                # --- Select valid rows
                valid_rows = (
                    (particle_type == particle_type_str) &
                    (dma_diams == diam) &
                    (pkht_vals >= pkht_range[0]) &
                    (pkht_vals <= pkht_range[1]) &
                    (pkht_vals >= pkht_threshold) &
                    (pkht_vals < max_pkht)
                )
                
                valid_purely_scat_rows = (
                    (particle_type == particle_type_str) &
                    (dma_diams == diam) &
                    (purely_scat_mask_1true == 1) 
                )
                
                valid_incand_rows = (
                    (particle_type == particle_type_str) &
                    (dma_diams == diam) &
                    (valid_incand_mask_1true == 1) 
                )
    
                test_rows = ((particle_type == particle_type_str) &
                             (dma_diams == diam))
                if not test_rows.any():
                    continue
    
                first_time = int(np.floor(time[test_rows].min()))
                last_time = int(np.floor(time[test_rows].max()))
                time_bins = np.arange(first_time, last_time+2, 1)
                time_bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
                flow_interp = np.interp(time_bin_centers, hk_time_spm, flow_ccs)
    
                counts, _ = np.histogram(time[valid_rows], bins=time_bins)
                
                purely_scat_counts, _ = np.histogram(time[valid_purely_scat_rows], bins=time_bins)
                any_incand_counts, _ = np.histogram(time[valid_incand_rows], bins=time_bins)
    
                cpc_mask = (cpc_data['Time_SPM'] >= first_time) & (cpc_data['Time_SPM'] <= last_time)
                cpc_subset = cpc_data.loc[cpc_mask, ['Time_SPM', 'Concentration (#/cm³)']]
    
                # --- Store results (organize by particle, diameter, run_id)
                if panel_label not in results[particle_type_str][ch]:
                    results[particle_type_str][ch][panel_label] = {}
    
                results[particle_type_str][ch][panel_label] = {
                    "diam": diam,
                    "SP2_time_bins": time_bins[:-1],
                    "SP2_time_bin_centers": time_bin_centers,
                    "SP2_counts": counts,
                    "Purely_scat_counts": purely_scat_counts,
                    "Any_incand_counts": any_incand_counts,
                    "SP2_flow": flow_interp,
                    "SP2_numb_conc": counts / flow_interp,
                    "Purely_scat_numb_conc": purely_scat_counts / flow_interp,
                    "Any_incand_numb_conc": any_incand_counts / flow_interp,
                    'CPC_time': cpc_subset['Time_SPM'].to_numpy(),
                    'CPC_numb_conc': cpc_subset['Concentration (#/cm³)'].to_numpy()
                }

            # --- Once all diameters for this particle_type and channel are processed, plot
            fig = plot_sp2_vs_cpc_time_series_purely_scat_incand(results[particle_type_str][ch], particle_type_str,
                                  ch, n_rows=n_rows, n_cols=n_cols)
            fig_name = os.path.join(fig_filepath, f'{particle_type_str}_{ch}_{file_id}.png')
            plt.show()
            plt.savefig(fig_name, dpi=300)

    return results 

def time_ser_incand_purely_scat_count_ea_det_eff_test_hdf(hdf_file, cpc_data, hk_data, fig_filepath):
    incand_bits = {'ch1': 2, 'ch5': 8}
    results = {}
    n_rows = 3
    n_cols = 4
    
    if "Time_SPM" not in cpc_data:
        if np.issubdtype(cpc_data['Time'].dtype, np.datetime64):
            cpc_data['Time_SPM'] = (
                cpc_data['Time'].dt.hour * 3600 +
                cpc_data['Time'].dt.minute * 60 +
                cpc_data['Time'].dt.second
            )
        else:
            cpc_data['Time'] = pd.to_datetime(cpc_data['Time'], format="%H:%M:%S").dt.time
            cpc_data['Time_SPM'] = (
                cpc_data['Time'].apply(lambda t: t.hour*3600 + t.minute*60 + t.second)
            )
    
    hk_time_spm = hk_data['Time'].values
    flow = hk_data['Sample Flow LFE'].values
    duty_cycle = hk_data['Duty Cycle'].values

    for i in range(1, len(flow)):
        if flow[i] == 0:
            flow[i] = flow[i - 1]

    flow_ccs = flow / 60. * (duty_cycle / 100.)
    flow_ccs = np.where(flow_ccs == 0, 2, flow_ccs)

    with h5py.File(hdf_file, 'r') as hdf:
        time = hdf['TimeWave'][:]
        particle_type = hdf['Particle type'][:].astype(str)
        classification_higher_threshold = np.asarray(hdf['Classification_Higher_Threshold'][:])
        dma_diams_all = hdf['DMA diameter nm'][:]
        # --- Loop over particle types (Aquadag, Fullerene soot)
        for particle_type_str in ["Aquadag", "Fullerene soot"]:
            results[particle_type_str] = {}
            particle_type_mask = (particle_type == particle_type_str)
            particle_type_diams = np.unique(dma_diams_all[particle_type_mask])
            
            for ch in ['ch1', 'ch5']:
                results[particle_type_str][ch] = {}
                incand_bit = incand_bits[ch]
                classification_incand_mask = ((classification_higher_threshold & incand_bit) > 0)
                
                for temp_diam in particle_type_diams:
                    diam_mask = (dma_diams_all == temp_diam)
                    final_incand_mask = (
                        particle_type_mask & 
                        classification_incand_mask & 
                        diam_mask
                        )
    
                    if not final_incand_mask.any():
                        continue
    
                    first_time = int(np.floor(time[final_incand_mask].min()))
                    last_time = int(np.floor(time[final_incand_mask].max()))
                    time_bins = np.arange(first_time, last_time+2, 1)
                    time_bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
                    flow_interp = np.interp(time_bin_centers, hk_time_spm, flow_ccs)
    
                    any_incand_counts, _ = np.histogram(time[final_incand_mask], bins=time_bins)

    
                    cpc_mask = (cpc_data['Time_SPM'] >= first_time) & (cpc_data['Time_SPM'] <= last_time)
                    cpc_subset = cpc_data.loc[cpc_mask, ['Time_SPM', 'Concentration (#/cm³)']]
    
                    # --- Store results (organize by particle, diameter, run_id)
                    if temp_diam not in results[particle_type_str][ch]:
                        results[particle_type_str][ch][temp_diam] = {}
        
                    results[particle_type_str][ch][temp_diam] = {
                        "diam": temp_diam,
                        "SP2_time_bins": time_bins[:-1],
                        "SP2_time_bin_centers": time_bin_centers,
                        "Any_incand_counts": any_incand_counts,
                        "SP2_flow": flow_interp,
                        "Any_incand_numb_conc": any_incand_counts / flow_interp,
                        'CPC_time': cpc_subset['Time_SPM'].to_numpy(),
                        'CPC_numb_conc': cpc_subset['Concentration (#/cm³)'].to_numpy()
                    }

                # --- Once all diameters for this particle_type and channel are processed, plot
                fig = plot_sp2_vs_cpc_time_series_purely_scat_incand_hdf(results[particle_type_str][ch], particle_type_str,
                                      ch, n_rows=n_rows, n_cols=n_cols)
                fig_name = os.path.join(fig_filepath, f'{particle_type_str}_{ch}_20250919.png')
                plt.show()
                plt.savefig(fig_name, dpi=300)

    return results 

def plot_sp2_vs_cpc_time_series_purely_scat_incand(results, particle_type_str, ch, n_rows=3, n_cols=3, ymin_log=0.01, smooth=True):
    sigma = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 10), sharex=False)
    fig.suptitle(f'{particle_type_str} {ch}', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (panel_label, data) in enumerate(results.items()):
        ax = axes[i]
        diam = data['diam']
        mass = diam_to_mass(diam, diam_to_mass_coefs[particle_type_str])
        
        # --- SP2 counts per second ---
        sp2_time = data['SP2_time_bin_centers']
        sp2_conc_raw = data['SP2_numb_conc']
        purely_scat_conc_raw = data['Purely_scat_numb_conc']
        any_incand_conc_raw = data['Any_incand_numb_conc']
        cpc_conc_raw = data['CPC_numb_conc']
        
        if smooth:
            sp2_conc = mass_diff.smooth_ignore_nan(sp2_conc_raw, sigma=sigma)
            purely_scat_conc = mass_diff.smooth_ignore_nan(purely_scat_conc_raw, sigma=sigma)
            any_incand_conc = mass_diff.smooth_ignore_nan(any_incand_conc_raw, sigma=sigma)
            cpc_conc = mass_diff.smooth_ignore_nan(cpc_conc_raw, sigma=sigma)
        else:
            sp2_conc = sp2_conc_raw
            purely_scat_conc = purely_scat_conc_raw
            any_incand_conc = any_incand_conc_raw
            cpc_conc = cpc_conc_raw
        
        ax.plot(sp2_time, sp2_conc, color='black', label='SP2 (#/cm³)')
        
        
        ax.plot(sp2_time, purely_scat_conc, color='lightgreen', label='Purely scattering (#/cm³)')
        
        
        ax.plot(sp2_time, any_incand_conc, color='red', label='Any incandescent (#/cm³)')

        # --- CPC concentrations ---
        cpc_time = data['CPC_time']
        
        ax2 = ax.twinx()
        ax2.plot(cpc_time, cpc_conc, color='blue', label='CPC (#/cm³)')

        # --- synchronize y-axes ---
        if ymin_log:
            ymin = 0.01
            y_scale_str = 'log'
        else: 
            ymin = min(sp2_conc.min(), cpc_conc.min())
            y_scale_str = 'linear'
        ymax = max(sp2_conc.max(), cpc_conc.max()) + 10
        
        ax.set_ylim(ymin, ymax)
        ax.set_yscale(y_scale_str)
        
        ax2.set_ylim(ymin, ymax)
        ax2.set_yscale(y_scale_str)

        # Titles, labels
        ax.set_title(f'{panel_label} - Mass: {mass[0]:.2f} fg')
        ax.set_xlabel('Time (s past midnight)')
        ax.set_ylabel('SP2 (#/cm³)', color='black')
        ax2.set_ylabel('CPC (#/cm³)', color='blue')
        
        if i == 0:        
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines + lines2, labels + labels2, ncol=1, loc='center right')

    # Remove unused axes (if fewer than nrows*ncols)
    used = len(results)
    for j in range(used, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    return fig 

def plot_sp2_vs_cpc_time_series_purely_scat_incand_hdf(results, particle_type_str, ch, n_rows=3, n_cols=4, ymin=0, smooth=True):
    sigma = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 10), sharex=False)
    fig.suptitle(f'{particle_type_str} {ch}', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (panel_label, data) in enumerate(results.items()):
        ax = axes[i]
        temp_diam = data['diam']
        mass = diam_to_mass(temp_diam, diam_to_mass_coefs[particle_type_str])
        
        # --- SP2 counts per second ---
        sp2_time = data['SP2_time_bin_centers']
        any_incand_conc_raw = data['Any_incand_numb_conc']
        cpc_conc_raw = data['CPC_numb_conc']
        
        if smooth:
            any_incand_conc = mass_diff.smooth_ignore_nan(any_incand_conc_raw, sigma=sigma)
            cpc_conc = mass_diff.smooth_ignore_nan(cpc_conc_raw, sigma=sigma)
        else:
            any_incand_conc = any_incand_conc_raw
            cpc_conc = cpc_conc_raw
        
        ax.plot(sp2_time, any_incand_conc, color='red', label='Any incandescent (#/cm³)')

        # --- CPC concentrations ---
        cpc_time = data['CPC_time']
        
        ax2 = ax.twinx()
        ax2.plot(cpc_time, cpc_conc, color='blue', label='CPC (#/cm³)')

        # --- synchronize y-axes ---
        if ymin:
            ymin = 0.0
            y_scale_str = 'linear'
        else: 
            ymin = min(any_incand_conc.min(), cpc_conc.min())
            y_scale_str = 'linear'
        ymax = max(any_incand_conc.max(), cpc_conc.max()) + 10
        
        ax.set_ylim(ymin, ymax)
        ax.set_yscale(y_scale_str)
        
        ax2.set_ylim(ymin, ymax)
        ax2.set_yscale(y_scale_str)

        # Titles, labels
        ax.set_title(f'{panel_label} - Mass: {mass[0]:.2f} fg')
        ax.set_xlabel('Time (s past midnight)')
        ax.set_ylabel('SP2 (#/cm³)', color='black')
        ax2.set_ylabel('CPC (#/cm³)', color='blue')
        
        if i == 0:        
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines + lines2, labels + labels2, ncol=1, loc='center right')

    # Remove unused axes (if fewer than nrows*ncols)
    used = len(results)
    for j in range(used, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    return fig 

    
    