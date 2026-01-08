# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 11:41:44 2025

@author: eedward5

Want to make histograms and PDFs of black carbon/tar ball particles weighted by mass

I also want to make the plots flexible in that if I send in Aquadag and ASIA-AQ data, it makes a single figure
whereas if I send in ARCSIX data it knows to make a 20 panel figure
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import holoviews as hv
import panel as pn
import h5py
from joblib import Parallel, delayed
from scipy.optimize import curve_fit, minimize_scalar
import miepython as mie
from matplotlib.gridspec import GridSpec
from scipy.stats import linregress
import glob

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import W0_Calculating_laser_beam_intensity_profiles as laser
import W0_Scattering_cross_section_calculations_plotting as cross_section

# %% Plot heat maps of gaussian fit parameters for purely scattering particles (using SCHG) as well as for particles with SCHG and any incandescent bit set.

def pdf_gaussian_params(plot_config, scat_var='SCHG', num_y_bins=100, num_x_bins=200,x_range=[3000,65000]):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
    # Remove 20240315 and keep it for later
    special_folder = '20240315'
    if special_folder in all_folders:
        all_folders.remove(special_folder)
        
    # Sort remaining folders numerically
    all_folders.sort()
    
    # Append 20240315 at the end
    all_folders.append(special_folder)
    
    y_vars = [f'{scat_var}_Gaussian_Mu', f'{scat_var}_Gaussian_Sigma', 
              f'{scat_var}_Gaussian_Base', f'{scat_var}_Gaussian_R2']
    
    y_bin_ranges = [[20,60], [0,10], [-50,50],[0.9,1]]
    x_bin_edges = np.linspace(x_range[0],x_range[1], num_x_bins)
    vmin = 0
    vmax = 0.001
    
    fs = 20
    fs2 = 12
    
    incand_sum = 2 | 4 | 32 | 64
    if scat_var == 'SCHG': 
        scat_bit = 1 
    elif scat_var == 'SCLG':
        scat_bit = 16
    
    for y_var, y_bin_range in zip(y_vars, y_bin_ranges):
        print(f'Working with {y_var}')
        y_bin_edges = np.linspace(y_bin_range[0],y_bin_range[1],num_y_bins)
        X, Y = np.meshgrid(x_bin_edges, y_bin_edges)
        short_var_name = y_var.replace(f'{scat_var}_Gaussian_', '')
        for title, criteria, weight_str in zip(['Purely scattering', 'Meaningful scattering and incandescence'], 
                                    ['purely_scattering', 'scattering_and_incandescent'],
                                    ['Scat_pkht', 'BHBL_mass']):
            fig = plt.figure(figsize=(20,28))
            gs = GridSpec(5,6, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
            axes = []
            all_color = []
            png_filename = f'{short_var_name}_{title}_Wghtd_{weight_str}.png'
            png_filepath = os.path.join(png_save_folder, png_filename)
            
            # Open hdf5 file
            for j, subfolder in enumerate(all_folders, start=1):
                # if j > 1:
                #     continue
                if subfolder == special_folder:
                    rf_label = 'ASIA AQ 20240315'
                elif subfolder == '21360201':
                    rf_label = 'Aquadag'
                else:
                    rf_label = f'RF{j:02d}'
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                    
                    if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                        # Search for any file containing '_SP2_PBP' in its name
                        matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
                    
                        if matching_files:
                            # Look for a file that includes '_SP2_PBP_shortened'
                            shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                            
                            if shortened_files:
                               hdf5_filepath_PBP = shortened_files[0]
                            else:
                               hdf5_filepath_PBP = matching_files[0]  # fallback to first available

                    if not os.path.exists(hdf5_filepath_PBP):
                        print(f"Skipping {subfolder}, missing HDF5 file.")
                        continue

                    print(f"Processing RF{j:02d} ({subfolder})...")
                    
                    with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                        # For particle by particle information
                        try:
                            classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                            classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                            
                        except: 
                            classifications_min = hdf['Classification'][:] # Need more than just being detected
                            classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                        try:
                            during_flight_flag = hdf['During_Flight_Flag'][:]
                        except:
                            during_flight_flag = np.ones(len(classifications_min))
                        scat_saturated = hdf[f'{scat_var}_saturated'][:]
                        x_data = hdf[f'{scat_var}_FitPeakHt'][:]
                        y_data = hdf[f'{y_var}'][:]
                        bc_mass = hdf['BHBL_BCmass'][:]
                    
                        # Ensure classifications is of type integer.
                        print("classifications_scat dtype before:", classifications_min.dtype)
                        classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                        classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                        print("classifications_min dtype after:", classifications_min_int.dtype)
                        
                    if criteria == 'purely_scattering':
                        valid_mask = (
                            (during_flight_flag == 1) &
                            ((classifications_min_int & scat_bit) > 0) &
                            (scat_saturated == 0) &
                            ((classifications_detect_int & incand_sum) == 0) & 
                            ~(np.isnan(y_data))
                        )
                        weight = x_data[valid_mask]
                        weight_str_2 = f'{scat_var} pkht'
                        
                    elif criteria == 'scattering_and_incandescent':
                        valid_mask = (
                            (during_flight_flag == 1) &
                            ((classifications_min_int & scat_bit) > 0) &
                            (scat_saturated == 0) &
                            ((classifications_min_int & incand_sum) > 0) & 
                            ~(np.isnan(y_data)) &
                            ~(np.isnan(bc_mass))
                        )
                        weight = bc_mass[valid_mask]
                        weight_str_2 = 'BHBL mass'
                    
                    y_data_filtered = y_data[valid_mask]
                    x_data_filtered = x_data[valid_mask]
                    n_particles = len(y_data_filtered)
                    
                    y_data_filtered_median = np.nanmedian(y_data_filtered)
                    
                    # Compute 2D histogram
                    H, _, _ = np.histogram2d(
                        x_data_filtered,
                        y_data_filtered,
                        bins=[x_bin_edges, y_bin_edges],
                        weights = weight
                    )
                                        
                    H_normalized = H / np.sum(H) # Normalize so that each bin count is a probability
                    all_color.append(H_normalized.T)  # Transpose so Y is vertical
                    
                    row = (j - 1) // 6
                    col = (j - 1) % 6
                    ax = fig.add_subplot(gs[row, col])
                    im = ax.pcolormesh(X, Y, all_color[-1], cmap='rainbow', shading='auto', vmin=vmin, vmax=vmax)
                    ax.text(0.99, 0.11, f'{rf_label}\nN = {n_particles}', color= 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
                    ax.text(0.99, 0.04, f'Median = {y_data_filtered_median:.1f}', color = 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
                    
                    if j == 20:  # or j == 1 — just once
                        color_mesh_for_cbar = im


            cbar_ax = fig.add_subplot(gs[4, 1:4])
            cbar = fig.colorbar(color_mesh_for_cbar, cax=cbar_ax, orientation='horizontal')
            cbar.set_label('Probability', fontsize=fs)
            
            fig.text(0.5, 0.135, f'{scat_var} fit peak height', ha='center', fontsize=fs, fontweight='bold')
            fig.text(0.04, 0.5, short_var_name, va='center', rotation='vertical', fontsize=fs, fontweight='bold')
            fig.suptitle(f'{title} - {short_var_name} - Weighted by {weight_str_2}', fontsize=fs, fontweight='bold')
            plt.savefig(png_filepath, dpi=300)
            plt.show()
            
def pdf_bc_mass_scat_pkht(plot_config, gain_type = 'HG', specific_subfolder = None):
    def compute_bin_edges(mask_name, x_var_name, y_var_name, weight_name):
        all_x = []
        all_y = []
        
        all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
        # Remove 20240315 and keep it for later
        special_folder = '20240315'
        if special_folder in all_folders:
            all_folders.remove(special_folder)
            
        # Sort remaining folders numerically
        all_folders.sort()
        
        # Append 20240315 at the end
        all_folders.append(special_folder)
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(all_folders, start=1):
            rf_folder = str(subfolder)
            if subfolder == special_folder:
                rf_label = 'ASIA AQ 20240315'
            elif subfolder == '21360201':
                rf_label = 'Aquadag'
                continue # Don't want to include Aquadag in bin edges. Too big - mass was up to 30,000 fg.
            else:
                rf_label = f'RF{j:02d}'
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    # Search for any file containing '_SP2_PBP' in its name
                    matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
                
                    if matching_files:
                        # Look for a file that includes '_SP2_PBP_shortened'
                        shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                        
                        if shortened_files:
                           hdf5_filepath_PBP = shortened_files[0]
                        else:
                           hdf5_filepath_PBP = matching_files[0]  # fallback to first available

                if not os.path.exists(hdf5_filepath_PBP):
                    print(f"Skipping {subfolder}, missing HDF5 file.")
                    continue

                print(f"Processing RF{j:02d} ({subfolder})...")
                
                with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                    weight = hdf[f'{weight_name}'][:]
                    # For particle by particle information
                    try:
                        classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                        classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                        
                    except: 
                        classifications_min = hdf['Classification'][:] # Need more than just being detected
                        classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                    try:
                        during_flight_flag = hdf['During_Flight_Flag'][:]
                    except:
                        during_flight_flag = np.ones(len(classifications_min))
                    
                    # Ensure classifications is of type integer.
                    print("classifications_scat dtype before:", classifications_min.dtype)
                    classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                    classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                    print("classifications_min dtype after:", classifications_min_int.dtype)
                    
                    vars = {
                        'incand_mass_fg': hdf[incand_mass_str][:],
                        'incand_saturated': hdf[incand_sat_str][:],
                        'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                        'scat_saturated': hdf[scat_sat_str][:],
                    }
    
                    vars['incand_mask'] = (
                        (during_flight_flag > 0) &
                        ((classifications_min_int & incand_sum) > 0) &
                        (vars['incand_saturated'] == 0) &
                        ~(np.isnan(weight))
                    )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                    all_x.append(x)
                    all_y.append(y)
                except KeyError:
                    print(f"Missing variable: {x_var_name} or {y_var_name}")
                    continue
                
        if all_x and all_y:
            all_x = np.concatenate(all_x)
            all_y = np.concatenate(all_y)

            x_bins = np.linspace(np.nanpercentile(all_x, 1), np.nanpercentile(all_x, 99), num_bins)
            y_bins = np.linspace(np.nanpercentile(all_y, 1), np.nanpercentile(all_y, 99), num_bins)
            X, Y = np.meshgrid(x_bins, y_bins)
            return x_bins, y_bins, X, Y
        else:
            print(f"No valid data found for {x_var_name}, {y_var_name}, or {weight_name} using mask {mask_name}")
            return None, None, None, None
        
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_scat_split_bc_mass_relationships']
    
    os.makedirs(png_save_folder, exist_ok=True)
    
    fs = 20
    fs2 = 12
    vmin = 0
    vmax = 0.0005
    num_bins = 200
    
    incand_mass_str = f'BB{gain_type}_BCmass'
    incand_sat_str = f'BB{gain_type}_saturated'
    
    scat_pkht_igor_str = f'SC{gain_type}_FitPeakHt'
    scat_sat_str = f'SC{gain_type}_saturated'
    
    scat_sum = 1 | 16
    incand_sum = 2 | 4 | 32 | 64
    
    # Define your 12 plot types
    relationships = [
        ('incand_mass_fg', 'scat_pkht_igor', 'incand_mask', 'BHBL_BCmass'),
    ]
    
    for x_var_name, y_var_name, mask_name, weight_name in relationships:
        print(f'\nPlotting {y_var_name} vs. {x_var_name} for mask: {mask_name}')

        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(5, 6, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)

        color_mesh = None
        
        x_bins, y_bins, X, Y = compute_bin_edges(mask_name, x_var_name, y_var_name, weight_name)
        if x_bins is None:
            continue  # skip this plot if no valid bin edges
        
        all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
        # Remove 20240315 and keep it for later
        special_folder = '20240315'
        if special_folder in all_folders:
            all_folders.remove(special_folder)
            
        # Sort remaining folders numerically
        all_folders.sort()
        
        # Append 20240315 at the end
        all_folders.append(special_folder)
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(all_folders, start=1):
            if subfolder == special_folder:
                rf_label = 'ASIA AQ 20240315'
            elif subfolder == '21360201':
                rf_label = 'Aquadag'
            else:
                rf_label = f'RF{j:02d}'
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    # Search for any file containing '_SP2_PBP' in its name
                    matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
                
                    if matching_files:
                        # Look for a file that includes '_SP2_PBP_shortened'
                        shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                        
                        if shortened_files:
                           hdf5_filepath_PBP = shortened_files[0]
                        else:
                           hdf5_filepath_PBP = matching_files[0]  # fallback to first available

                if not os.path.exists(hdf5_filepath_PBP):
                    print(f"Skipping {subfolder}, missing HDF5 file.")
                    continue

                print(f"Processing RF{j:02d} ({subfolder})...")

            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                weight = hdf[f'{weight_name}'][:]
                # For particle by particle information
                try:
                    classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                    
                except: 
                    classifications_min = hdf['Classification'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                except:
                    during_flight_flag = np.ones(len(classifications_min))
                
                # Ensure classifications is of type integer.
                print("classifications_scat dtype before:", classifications_min.dtype)
                classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                print("classifications_min dtype after:", classifications_min_int.dtype)

                vars = {
                    'incand_mass_fg': hdf[incand_mass_str][:],
                    'incand_saturated': hdf[incand_sat_str][:],
                    'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                    'scat_saturated': hdf[scat_sat_str][:],
                }

                vars['incand_mask'] = (
                    (during_flight_flag > 0) &
                    ((classifications_min_int & incand_sum) > 0) &
                    (vars['incand_saturated'] == 0) &
                    ~(np.isnan(weight))
                )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                    weight_masked = weight[mask]
                except KeyError:
                    print(f"Missing variable: {x_var_name} or {y_var_name}")
                    continue
                
                with np.errstate(all='ignore'):
                    H, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins], weights=weight_masked)
                    print(f'Sume of histogram: {np.sum(H)}')
                H = H / np.sum(H) if np.sum(H) > 0 else H

                row = (j - 1) // 6
                col = (j - 1) % 6
                ax = fig.add_subplot(gs[row, col])
                mesh = ax.pcolormesh(X, Y, H.T, cmap='rainbow', shading='auto', vmin=vmin, vmax=vmax)
                ax.set_title(f'{rf_label} - N={len(x)}')

                if j == 20:
                    color_mesh = mesh
                    
        # Colorbar
        cbar_ax = fig.add_subplot(gs[4, 1:4])
        cbar = fig.colorbar(color_mesh, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Probability', fontsize=fs)
        cbar.ax.tick_params(labelsize=fs)  # or any fontsize you want

        fig.text(0.5, 0.15, x_var_name, ha='center', fontsize=fs, fontweight='bold')
        fig.text(0.04, 0.5, y_var_name, va='center', rotation='vertical', fontsize=fs, fontweight='bold')
        fig.suptitle(f'{y_var_name} vs. {x_var_name} weighted by {weight_name}', fontsize=fs2, fontweight='bold')

        png_filename = f"{y_var_name}_vs_{x_var_name}_wtd_{weight_name}.png"
        png_filepath = os.path.join(png_save_folder, png_filename)
        plt.savefig(png_filepath, dpi=300)
        plt.close()    
                
    
def pdf_purely_scattering_properties(plot_config, scat_var='SCHG', split_var='SPHG', num_y_bins=14, num_x_bins=200,x_range=[3000,65000], y_range=[38,52]):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    os.makedirs(png_save_folder, exist_ok=True)
    
    all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
    special_folder = '20240315'
    if special_folder in all_folders:
        all_folders.remove(special_folder)
    all_folders.sort()
    all_folders.append(special_folder)
    
    incand_sum = 2 | 4 | 32 | 64
    scat_bit = 1 if scat_var == 'SCHG' else 16
    
    x_bin_edges = np.linspace(x_range[0],x_range[1], num_x_bins)
    y_bin_edges = np.linspace(y_range[0],y_range[1], num_y_bins)
    X, Y = np.meshgrid(x_bin_edges, y_bin_edges)
    
    vmin = 0
    vmax = 0.001
    
    fs = 20
    fs2 = 10
    
    fig = plt.figure(figsize=(20, 28))
    gs = GridSpec(5,6, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
    fs = 14
    all_color = []
    
    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(all_folders, start=1):
        # if j > 1:
        #     continue
        if subfolder == special_folder:
            rf_label = 'ASIA AQ 20240315'
        elif subfolder == '21360201':
            rf_label = 'Aquadag'
        else:
            rf_label = f'RF{j:02d}'
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)

            matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
            
            if matching_files:
                # Look for a file that includes '_SP2_PBP_shortened'
                shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                
                if shortened_files:
                   hdf5_filepath_PBP = shortened_files[0]
                else:
                   hdf5_filepath_PBP = matching_files[0]  # fallback to first available

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing {rf_label} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                try:
                    classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                    
                except: 
                    classifications_min = hdf['Classification'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                except:
                    during_flight_flag = np.ones(len(classifications_min))
                
                scat_peakpos = hdf[f'{scat_var}_FitPeakPos'][:]
                scat_peak_end = hdf[f'{scat_var}_FitPeakEnd'][:]
                scat_peak_start = hdf[f'{scat_var}_FitPeakStart'][:]
                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                scat_pkht = hdf[f'{scat_var}_FitPeakHt'][:]
                
                split_peak_pos_pysp2 = hdf[f'{split_var}_SplitPos_PySP2']
                split_saturated_pysp2 = hdf[f"{split_var}_saturated_PySP2"]
                
                # Ensure classifications is of type integer.
                print("classifications_scat dtype before:", classifications_min.dtype)
                classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                print("classifications_min dtype after:", classifications_min_int.dtype)
                
                valid_mask = (
                    (during_flight_flag == 1) &
                    ((classifications_min_int & scat_bit) > 0) &
                    (scat_saturated == 0) &
                    ((classifications_detect_int & incand_sum) == 0) # &
                    # (split_saturated_pysp2 == 0)
                )
                
                n_particles = len(during_flight_flag)                
                split2center = np.full(n_particles, np.nan)
                peak_full_width = np.full(n_particles, np.nan)
                
                split2center[valid_mask] = scat_peakpos[valid_mask] - split_peak_pos_pysp2[valid_mask]
                peak_full_width[valid_mask] = scat_peak_end[valid_mask] - scat_peak_start[valid_mask]
                
                name = f'{scat_var}_Peak_Full_Width' # f'{scat_var}_{split_var}_Split2Center'
                if name in hdf:
                    del hdf[name]
                hdf.create_dataset(name, data=peak_full_width) # split2center)
                print(f"Saved {name} to {subfolder}")                
                                
                y_data_filtered = peak_full_width[valid_mask] # split2center[valid_mask]
                x_data_filtered = scat_pkht[valid_mask]
                n_particles = len(y_data_filtered)
                y_data_filtered_median = np.nanmedian(y_data_filtered)
                
                # Compute 2D histogram
                H, _, _ = np.histogram2d(
                    x_data_filtered,
                    y_data_filtered,
                    bins=[x_bin_edges, y_bin_edges],
                    # weights = x_data_filtered
                )
                                    
                H_normalized = H / np.sum(H) # Normalize so that each bin count is a probability
                all_color.append(H_normalized.T)  # Transpose so Y is vertical

                row = (j - 1) // 6
                col = (j - 1) % 6
                ax = fig.add_subplot(gs[row, col])
                
                im = ax.pcolormesh(X, Y, all_color[-1], cmap='rainbow', shading='auto', vmin=vmin, vmax=vmax)
                ax.text(0.99, 0.12, f'{rf_label}\nN = {n_particles}', color= 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
                ax.text(0.99, 0.04, f'Median = {y_data_filtered_median:.1f}', color = 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
                
                if j == 20:  # or j == 1 — just once
                    color_mesh_for_cbar = im 
                    
        # # Reopen the file in read mode to verify that datasets were saved
        # with h5py.File(hdf5_filepath_PBP, 'r') as hdf_check:
        #     if name in hdf_check:
        #         data = hdf_check[name][:]
        #         num_not_nan = np.count_nonzero(~np.isnan(data))
        #         print(f"{name}: {num_not_nan} non-NaN entries (out of {data.size})")
        #     else:
        #         print(f"{name}: NOT FOUND in file!")                
                    
    cbar_ax = fig.add_subplot(gs[4, 1:4])
    cbar = fig.colorbar(color_mesh_for_cbar, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Probability', fontsize=fs)
    
    fig.text(0.5, 0.135, f'{scat_var} fit peak height', ha='center', fontsize=fs, fontweight='bold')
    fig.text(0.04, 0.5, f'{scat_var} peak width', va='center', rotation='vertical', fontsize=fs, fontweight='bold')
    fig.suptitle(f'Scat peak width vs size from purely scattering - Weighted by None', fontsize=fs, fontweight='bold')
    png_filepath = os.path.join(png_save_folder, f'ScatPeakWdith_wtd_None.png')
    plt.savefig(png_filepath, dpi=300)
    plt.show()
    
# Calculate scat:incand ratio
def calc_scat_incand_ratio(plot_config, gain_type='HG', specific_subfolder=None):
    if gain_type == 'HG':
        incand_bit = 2
        scat_bit = 1
    elif gain_type == 'LG':
        incand_bit = 32
        scat_bit = 16

    hdf5_folder = plot_config['hdf5_folder']
    
    if specific_subfolder == None:
        all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
        # Remove 20240315 and keep it for later
        special_folder = '20240315'
        if special_folder in all_folders:
            all_folders.remove(special_folder)
            
        # Sort remaining folders numerically
        all_folders.sort()
        
        # Append 20240315 at the end
        all_folders.append(special_folder)
    else:
        all_folders = [specific_subfolder]
    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(all_folders, start=1):
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                # Search for any file containing '_SP2_PBP' in its name
                matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
            
                if matching_files:
                    # Look for a file that includes '_SP2_PBP_shortened'
                    shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                    
                    if shortened_files:
                       hdf5_filepath_PBP = shortened_files[0]
                    else:
                       hdf5_filepath_PBP = matching_files[0]  # fallback to first available

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                try:
                    classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                    
                except: 
                    classifications_min = hdf['Classification'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                except:
                    during_flight_flag = np.ones(len(classifications_min))
                scat_pkht = hdf[f'SC{gain_type}_FitPeakHt'][:]
                incand_pkht = hdf[f'BB{gain_type}_FitPeakHt'][:]
                scat_saturated = hdf[f'SC{gain_type}_saturated'][:]
                incand_saturated = hdf[f'BB{gain_type}_saturated'][:]
                
                # Ensure classifications is of type integer.
                print("classifications_scat dtype before:", classifications_min.dtype)
                classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                print("classifications_min dtype after:", classifications_min_int.dtype)

                valid_mask = (
                    (during_flight_flag > 0) &
                    ((classifications_min_int & incand_bit) > 0) &
                    ((classifications_min_int & scat_bit) > 0) &
                    (incand_saturated == 0) &
                    (scat_saturated == 0) &
                    (incand_pkht > 0) # To avoid dividing by 0
                )
                
                n_particles = len(during_flight_flag)                
                scat_incand_pkratio = np.full(n_particles, np.nan)
                
                scat_incand_pkratio[valid_mask] = np.divide(
                    scat_pkht[valid_mask],
                    incand_pkht[valid_mask],
                    out=np.full_like(scat_pkht[valid_mask], np.nan),
                    where=incand_pkht[valid_mask] > 0
                )
                
                print(f"Ratio stats: {subfolder}\nmin={np.nanmin(scat_incand_pkratio):.3f}, max={np.nanmax(scat_incand_pkratio):.3f}, median={np.nanmedian(scat_incand_pkratio):.3f}")
                
                name = f'SC{gain_type}_BB{gain_type}_PkRatio'
                if name in hdf:
                    del hdf[name]
                hdf.create_dataset(name, data=scat_incand_pkratio)
                print(f"Saved {name} to {subfolder}")    
            
# Now plot 2d histogram for ratio of BBHG:SCHG per two things: 1) location of the incandescent peak height and 2) incand mass 
def pdf_scat_incand_properties(plot_config, gain_type = 'HG', specific_subfolder = None):
    def compute_bin_edges(mask_name, x_var_name, y_var_name, weight_name):
        all_x = []
        all_y = []
        
        all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
        # Remove 20240315 and keep it for later
        special_folder = '20240315'
        if special_folder in all_folders:
            all_folders.remove(special_folder)
            
        # Sort remaining folders numerically
        all_folders.sort()
        
        # Append 20240315 at the end
        all_folders.append(special_folder)
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(all_folders, start=1):
            rf_folder = str(subfolder)
            if subfolder == special_folder:
                rf_label = 'ASIA AQ 20240315'
            elif subfolder == '21360201':
                rf_label = 'Aquadag'
                continue # Don't want to include Aquadag in bin edges. Too big - mass was up to 30,000 fg.
            else:
                rf_label = f'RF{j:02d}'
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    # Search for any file containing '_SP2_PBP' in its name
                    matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
                
                    if matching_files:
                        # Look for a file that includes '_SP2_PBP_shortened'
                        shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                        
                        if shortened_files:
                           hdf5_filepath_PBP = shortened_files[0]
                        else:
                           hdf5_filepath_PBP = matching_files[0]  # fallback to first available

                if not os.path.exists(hdf5_filepath_PBP):
                    print(f"Skipping {subfolder}, missing HDF5 file.")
                    continue

                print(f"Processing RF{j:02d} ({subfolder})...")
                
                with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                    # For particle by particle information
                    try:
                        classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                        classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                        
                    except: 
                        classifications_min = hdf['Classification'][:] # Need more than just being detected
                        classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                    try:
                        during_flight_flag = hdf['During_Flight_Flag'][:]
                    except:
                        during_flight_flag = np.ones(len(classifications_min))
                    weight = hdf[f'{weight_name}'][:]
                    
                    # Ensure classifications is of type integer.
                    print("classifications_scat dtype before:", classifications_min.dtype)
                    classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                    classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                    print("classifications_min dtype after:", classifications_min_int.dtype)
                    
                    vars = {
                        'incand_mass_fg': hdf[incand_mass_str][:],
                        'incand_saturated': hdf[incand_sat_str][:],
                        'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                        'scat_saturated': hdf[scat_sat_str][:],
                        'scat_incand_pkratio': hdf[scat_incand_pkratio_str][:],
                        'incand_peak_pos': hdf[incand_peak_pos_str][:],
                        'scat_peak_start': hdf[scat_peak_start_str][:],
                        'scat_incand_pkratio': hdf[scat_incand_pkratio_str][:],
                        'incand_peak_pos': hdf[incand_peak_pos_str][:],
                        'delta_scat_start_incand': hdf[incand_peak_pos_str][:] - hdf[scat_peak_start_str][:]
                        
                    }
    
                    vars['scat_incand_mask'] = (
                        (during_flight_flag > 0) &
                        ((classifications_min_int & incand_sum) > 0) &
                        ((classifications_min_int & scat_sum) > 0) &
                        (vars['incand_saturated'] == 0) &
                        (vars['scat_saturated'] == 0) &
                        ~(np.isnan(weight)) # & 
                        # ~(np.isnan(vars['scat_incand_pkratio']))
                    )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                    all_x.append(x)
                    all_y.append(y)
                except KeyError as e:
                    print(f"Missing variable: {x_var_name} or {y_var_name}: {e}")
                    continue
                
        if all_x and all_y:
            all_x = np.concatenate(all_x)
            all_y = np.concatenate(all_y)

            x_bins = np.linspace(np.nanpercentile(all_x, 1), np.nanpercentile(all_x, 99), num_bins)
            y_bins = np.linspace(np.nanpercentile(all_y, 1), np.nanpercentile(all_y, 99), num_bins)
            X, Y = np.meshgrid(x_bins, y_bins)
            return x_bins, y_bins, X, Y
        else:
            print(f"No valid data found for {x_var_name}, {y_var_name}, or {weight_name} using mask {mask_name}")
            return None, None, None, None
        
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_scat_incand_pk_ratio']
    
    os.makedirs(png_save_folder, exist_ok=True)
    
    fs = 18
    fs2 = 10
    vmin = 0
    vmax = 0.0005
    num_bins = 200
    
    incand_mass_str = f'BB{gain_type}_BCmass'
    incand_sat_str = f'BB{gain_type}_saturated'
    incand_peak_pos_str = f'BB{gain_type}_FitPeakPos'
    
    scat_pkht_igor_str = f'SC{gain_type}_FitPeakHt'
    scat_sat_str = f'SC{gain_type}_saturated'
    scat_peak_start_str = f'SC{gain_type}_FitPeakStart'
    
    scat_incand_pkratio_str = f'SC{gain_type}_BB{gain_type}_PkRatio'
    delta_scat_start_incand_str = f'BB{gain_type}_PkPos_sub_SC{gain_type}_PkPos'
    
    
    scat_sum = 1 | 16
    incand_sum = 2 | 4 | 32 | 64
    
    # Define your 12 plot types
    relationships = [
        # ('incand_mass_fg', 'scat_incand_pkratio', 'scat_incand_mask', 'BHBL_BCmass'),
        # ('incand_peak_pos', 'scat_incand_pkratio', 'scat_incand_mask', 'BHBL_BCmass'),
        ('delta_scat_start_incand', 'scat_incand_pkratio', 'scat_incand_mask', 'BHBL_BCmass')
    ]
    
    for x_var_name, y_var_name, mask_name, weight_name in relationships:
        print(f'\nPlotting {y_var_name} vs. {x_var_name} for mask: {mask_name}')

        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(5, 6, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)

        color_mesh = None
        
        x_bins, y_bins, X, Y = compute_bin_edges(mask_name, x_var_name, y_var_name, weight_name)
        if x_bins is None:
            continue  # skip this plot if no valid bin edges
        
        all_folders = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f)) and f.isdigit()]
        # Remove 20240315 and keep it for later
        special_folder = '20240315'
        if special_folder in all_folders:
            all_folders.remove(special_folder)
            
        # Sort remaining folders numerically
        all_folders.sort()
        
        # Append 20240315 at the end
        all_folders.append(special_folder)
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(all_folders, start=1):
            if subfolder == special_folder:
                rf_label = 'ASIA AQ 20240315'
            elif subfolder == '21360201':
                rf_label = 'Aquadag'
            else:
                rf_label = f'RF{j:02d}'
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    # Search for any file containing '_SP2_PBP' in its name
                    matching_files = glob.glob(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
                
                    if matching_files:
                        # Look for a file that includes '_SP2_PBP_shortened'
                        shortened_files = [f for f in matching_files if '_SP2_PBP_shortened' in os.path.basename(f)]
                        
                        if shortened_files:
                           hdf5_filepath_PBP = shortened_files[0]
                        else:
                           hdf5_filepath_PBP = matching_files[0]  # fallback to first available

                if not os.path.exists(hdf5_filepath_PBP):
                    print(f"Skipping {subfolder}, missing HDF5 file.")
                    continue

                print(f"Processing RF{j:02d} ({subfolder})...")

            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                weight = hdf[f'{weight_name}'][:]
                # For particle by particle information
                try:
                    classifications_min = hdf['ClassificationMinCut_Spyd'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationDetectCut_Spyd'][:] # Want to be more selective
                    
                except: 
                    classifications_min = hdf['Classification'][:] # Need more than just being detected
                    classifications_detect = hdf['ClassificationByMinCut'][:] # Want to be more selective
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                except:
                    during_flight_flag = np.ones(len(classifications_min))
                
                # Ensure classifications is of type integer.
                print("classifications_scat dtype before:", classifications_min.dtype)
                classifications_min_int = classifications_min.astype(np.int64)  # or np.uint32, depending on your data
                classifications_detect_int = classifications_detect.astype(np.int64)  # or np.uint32, depending on your data
                print("classifications_min dtype after:", classifications_min_int.dtype)

                vars = {
                    'incand_mass_fg': hdf[incand_mass_str][:],
                    'incand_saturated': hdf[incand_sat_str][:],
                    'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                    'scat_saturated': hdf[scat_sat_str][:],
                    'scat_peak_start': hdf[scat_peak_start_str][:],
                    'scat_incand_pkratio': hdf[scat_incand_pkratio_str][:],
                    'incand_peak_pos': hdf[incand_peak_pos_str][:],
                    'delta_scat_start_incand': hdf[incand_peak_pos_str][:] - hdf[scat_peak_start_str][:]
                }

                vars['scat_incand_mask'] = (
                    (during_flight_flag > 0) &
                    ((classifications_min_int & incand_sum) > 0) &
                    ((classifications_min_int & scat_sum) > 0) &
                    (vars['incand_saturated'] == 0) &
                    (vars['scat_saturated'] == 0) &
                    ~(np.isnan(weight)) & 
                    ~(np.isnan(vars['scat_incand_pkratio']))
                )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                    weight_masked = weight[mask]
                    y_data_filtered_median = np.nanmedian(y)
                except KeyError as e:
                    print(f"Missing variable: {x_var_name} or {y_var_name}: {e}")
                    continue
                
                with np.errstate(all='ignore'):
                    H, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins], weights=weight_masked)
                    print(f'Sum of histogram: {np.sum(H)}')
                H = H / np.sum(H) if np.sum(H) > 0 else H

                row = (j - 1) // 6
                col = (j - 1) % 6
                ax = fig.add_subplot(gs[row, col])
                mesh = ax.pcolormesh(X, Y, H.T, cmap='rainbow', shading='auto', vmin=vmin, vmax=vmax)
                # ax.set_title(f'{rf_label} - N={len(x)}')
                ax.text(0.99, 0.13, f'{rf_label}\nN = {len(x)}', color= 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')
                ax.text(0.99, 0.04, f'Median = {y_data_filtered_median:.1f}', color = 'white', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs2, fontweight='bold')

                if j == 20:
                    color_mesh = mesh
                    
        # Colorbar
        cbar_ax = fig.add_subplot(gs[4, 1:4])
        cbar = fig.colorbar(color_mesh, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Probability', fontsize=fs)
        cbar.ax.tick_params(labelsize=fs)  # or any fontsize you want

        fig.text(0.5, 0.13, x_var_name, ha='center', fontsize=fs, fontweight='bold')
        fig.text(0.04, 0.5, y_var_name, va='center', rotation='vertical', fontsize=fs, fontweight='bold')
        fig.suptitle(f'{y_var_name} vs. {x_var_name} weighted by {weight_name}', fontsize=fs2, fontweight='bold')

        png_filename = f"{y_var_name}_vs_{x_var_name}_wtd_{weight_name}.png"
        png_filepath = os.path.join(png_save_folder, png_filename)
        plt.savefig(png_filepath, dpi=300)
        plt.close()                    