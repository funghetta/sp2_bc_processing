# -*- coding: utf-8 -*-
"""
Created on Wed Jun 18 09:08:42 2025

@author: eedward5

Want to write scripts that calculate gaussian parameters for purely scattering particles
and make heat plots showing any size dependence for sigma, r2, mu, and B.

I also want to get the optical diameter for each particle then figure out the 
diameter based on the scattering cross section 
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

def gaussian_params_each_particle(plot_config, scat_var='SCHG', specific_folder=None):
    hdf5_folder = plot_config['hdf5_folder']
    
    if scat_var == 'SCHG': 
        scat_bit = 1 
    elif scat_var == 'SCLG':
        scat_bit = 16
    else:
        print('Did not recognize the scat_var you sent. Please send SCHG or SCLG')
    
    print(f'Scat var selected as {scat_var}')
    sigma_guess = 7 # based on laser profile results
    time_stamp = np.arange(100)
    
    # May not want to run for all folders all the time:
    if specific_folder is None:
        # Get all folder names in the source directory
        folder_names = [f for f in os.listdir(hdf5_folder) if os.path.isdir(os.path.join(hdf5_folder, f))]
    else:
        # Use the provided list directly
        if isinstance(specific_folder, list): # If sending two folders
            folder_names = specific_folder
        else: # For sending one folder
            folder_names = [specific_folder]

    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(folder_names, start=1): # rf = j, date_str = subfolder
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
                    classifications = hdf['ClassificationDetectCut_Spyd'][:] # Want to do for as many particles as possible
                except: 
                    classifications = hdf['ClassificationByMinCut'][:] # Want to do for as many particles as possible and then can be more strict in the future.
                try:
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                except:
                    during_flight_flag = np.ones(len(classifications))
                    
                # Ensure classifications is of type integer.
                print("classifications dtype before:", classifications.dtype)
                classifications_int = classifications.astype(np.int64)  # or np.uint32, depending on your data
                print("classifications dtype after:", classifications_int.dtype)
                    
                scat_trace = hdf[f'{scat_var}_Data_PySP2'][:]
                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                scat_offset = hdf[f'{scat_var}_FitOffset'][:]
                print('scat_offset shape:', scat_offset.shape)
                    
                scat_trace_zeroed = scat_trace - scat_offset[:, np.newaxis]
            
                flight_scat_mask = (
                    (during_flight_flag == 1) &
                    ((classifications_int & scat_bit) > 0) &
                    (scat_saturated == 0)
                )
                
                valid_traces = scat_trace_zeroed[flight_scat_mask]
                print(f'Processing {len(valid_traces)} particles.')
                print(f'Starting to determine gaussian parameters in parallel')
                results = Parallel(n_jobs=-1, backend='loky')(
                    delayed(gaussian_params_for_scat_traces)(trace, time_stamp, sigma_guess)
                    for trace in valid_traces
                )
                
                print(f'Finished determining gaussian parameters for all particles measured during {subfolder}.')
                # Fill valid rows with result values
                valid_indices = np.where(flight_scat_mask)[0]
                n_particles = scat_trace.shape[0]

                param_names = ['Amplitude', 'Mu', 'Sigma', 'Base', 'R2']
                params_full = {name: np.full(n_particles, np.nan) for name in param_names}
                results_array = np.array(results)
                
                for i, name in enumerate(param_names):
                    params_full[name][valid_indices] = results_array[:, i]
                    print(f'Filled in {name} to results dictionary.')
                
                # Then save:
                for name in param_names:
                    dataset_name = f"{scat_var}_Gaussian_{name}"
                    
                    if dataset_name in hdf:
                        del hdf[dataset_name]
                    hdf.create_dataset(dataset_name, data=params_full[name])
                    print(f"Saved {dataset_name} to {subfolder}")                    

def gaussian_params_for_scat_traces(scat_trace, time_stamp, sigma_guess):
    amp_guess = np.nanmax(scat_trace)
    mu_guess = time_stamp[np.nanargmax(scat_trace)]
    B_guess = scat_trace[0]
    
    x = time_stamp
    y = scat_trace
    
    initial_guess = [amp_guess, mu_guess, sigma_guess, B_guess]
    
    try:
        popt, _ = curve_fit(laser.gaussian_with_offset, x, y, p0=initial_guess)
        fitted_profile = laser.gaussian_with_offset(time_stamp, *popt)
        residuals = y - fitted_profile
        
        # Compute R²
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
    except RuntimeError as e:
        print(f"Fit failed. Returning NaNs.\nError: {e}")
        popt = [np.nan, np.nan, np.nan, np.nan]
        fitted_profile = np.full_like(x, np.nan)
        residuals = np.full_like(x, np.nan)
        r_squared = np.nan

    return *popt, r_squared # [amplitude, peakpos, width, base] and r_squared

# %% Calculating the RI needed for purely scattering particles to match optical diameter in igor.
# Step 1. Find purely scattering particles and get their optical diameters.
# Step 2. Max scattering value will serve as scattering cross section.
# Step 3. Use the optical diameter and calculate scattering efficiency qsca = scat_cross_section/(pi*r^2)
# Step 4. Iterate to figure out the refractive index that would result in that qsca. Save that hypothetical RI in the hdf5 file for these purely scattering particles.

def calculate_hypothetical_diam_RI_purely_scattering(plot_config, scat_var='SCHG', run_subset=False):
    def compute_m_real_for_particle(i, cs, d, wavelength):
        if np.isnan(cs) or np.isnan(d) or d <= 0:
            return i, np.nan, np.nan, np.nan, np.nan
    
        r = d / 2
        qsca_target = cs / (np.pi * r**2)
    
        def objective(m_real):
            m = complex(m_real, 0)
            try:
                _, qsca, _, _ = mie.efficiencies(m, d, wavelength)
                return (qsca - qsca_target) ** 2
            except Exception:
                return np.inf
    
        result = minimize_scalar(objective, bounds=(0, 100), method='bounded')
        try:
            m_real_best = result.x
            _, qsca_final, _, _ = mie.efficiencies(complex(m_real_best, 0), d, wavelength)
            frac_diff = (qsca_final - qsca_target) / qsca_target
        except Exception:
            m_real_best = np.nan
            qsca_final = np.nan
            frac_diff = np.nan
            
        return i, m_real_best, frac_diff, qsca_target, qsca_final
    def safe_find_hypothetical_diam(cs, wavelength, m):
        try:
            return cross_section.find_r_given_scat_cross_sect(cs, wavelength, m)
        except Exception:
            return (np.nan, np.nan)    
    #########################################################################
    hdf5_folder = plot_config['hdf5_folder']
    wavelength = plot_config['wavelength']
    
    ref_idx_coating = plot_config['ref_idx_coating']
    
    coating_mre = ref_idx_coating[0]
    coating_mim = ref_idx_coating[1]
    m_coating = coating_mre - 1.0j * coating_mim
    
    subset_size = 100000
    
    incand_sum = 2 | 4 | 32 | 64
    if scat_var == 'SCHG': 
        scat_bit = 1
    elif scat_var == 'SCLG':
        scat_bit = 16
    else:
        print('Did not recognize the scat_var you sent. Please send SCHG or SCLG')
    
    print(f'Scat var selected as {scat_var}')
    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        if j < 8:
            continue # Already did first two flights, just want to do remaining flights with subset.
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            if j < 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            elif j == 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                print(f'Correctly using {hdf5_filename_PBP} for RF20')
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
    
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue
    
            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                during_flight_flag = hdf['During_Flight_Flag'][:]
                scat_peakht = hdf[f'{scat_var}_FitPeakHt'][:]
                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                opt_diam = hdf[f'{scat_var}_OptDiam'][:]
                
                flight_scat_mask = (
                    (during_flight_flag == 1) &
                    ((classifications & scat_bit) > 0) &
                    (scat_saturated == 0) &
                    ((classifications & incand_sum) == 0)
                )
                
                valid_indices = np.where(flight_scat_mask)[0]
                
                n_particles = len(during_flight_flag)                
                
                # Define arrays for results
                diam_optimized_result = np.full(n_particles, np.nan)
                m_real_result = np.full(n_particles, np.nan)
                frac_diff_qsca_result = np.full(n_particles, np.nan)
                qsca_target_result = np.full(n_particles, np.nan)
                qsca_final_result = np.full(n_particles, np.nan)
                
                cross_sections = scat_peakht[flight_scat_mask]
                diams = opt_diam[flight_scat_mask]
                
                if run_subset:
                    # Option to just check the first {subset_size} particles:
                    subset_indices = valid_indices[:subset_size]
                    results = Parallel(n_jobs=-1, backend='loky')(
                        delayed(compute_m_real_for_particle)(i, cross_sections[i], diams[i], wavelength)
                        for i in range(subset_size)
                        )
                    print(f'Finished determining real RI to match Igor OptDiam for {len(results)} purely scattering particles on {subfolder}.')
                    
                    results_diam = Parallel(n_jobs=-1, backend='loky')(
                        delayed(safe_find_hypothetical_diam)(cross_sections[i], wavelength, m_coating)
                        for i in range(subset_size)
                        )
                    print(f'Finished determining hypothetical diameter for {len(results_diam)} purely scattering particles on {subfolder}.')
                        
                else:
                    # Run the parallelized computation
                    results = Parallel(n_jobs=-1, backend='loky')(
                        delayed(compute_m_real_for_particle)(i, cs, d, wavelength)
                        for i, (cs, d) in enumerate(zip(cross_sections, diams))
                        )
                    print(f'Finished determining real RI to match Igor OptDiam for {len(results)} purely scattering particles on {subfolder}.')
                    
                    results_diam = Parallel(n_jobs=-1, backend='loky')(
                        delayed(safe_find_hypothetical_diam)(cs, wavelength, m_coating)
                        for cs in cross_sections
                        )
                    print(f'Finished determining hypothetical diameter for {len(results_diam)} purely scattering particles on {subfolder}.')
                    
                # Save hypothetical diameter information first
                for i_local, (d_optimized, r_optimized) in enumerate(results_diam):
                    if run_subset:
                        global_i = subset_indices[i_local]
                    else:
                        global_i = valid_indices[i_local]
                        
                    diam_optimized_result[global_i] = d_optimized
                
                num_valid = 0  # Count how many had valid (non-NaN) RI results

                for i_local, ri_val, frac_diff, qsca_target, qsca_final in results:
                    if run_subset:
                        global_i = subset_indices[i_local]
                    else:
                        global_i = valid_indices[i_local]
                
                    m_real_result[global_i] = ri_val
                    frac_diff_qsca_result[global_i] = frac_diff
                    qsca_target_result[global_i] = qsca_target
                    qsca_final_result[global_i] = qsca_final
                
                    if not np.isnan(ri_val):
                        num_valid += 1
                        
                total_particles = subset_size if run_subset else len(valid_indices)
                print(f"Found numerical result for Qsca for {num_valid} / {total_particles} particles.")
                                    
                # Count how many hypothetical diameters were found (i.e., not NaN)
                num_diam_valid = np.count_nonzero(~np.isnan(diam_optimized_result[valid_indices if not run_subset else subset_indices]))
                print(f"Found hypothetical diameter for {num_diam_valid} / {total_particles} particles.")
                
                valid_frac_diffs = frac_diff_qsca_result[~np.isnan(frac_diff_qsca_result)]
                if valid_frac_diffs.size > 0:
                    print(f"Median fractional Qsca diff: {np.median(valid_frac_diffs):.3g}")
                    print(f"Max fractional Qsca diff: {np.max(np.abs(valid_frac_diffs)):.3g}")
                
                result_dict = {
                    f"{scat_var}_Hypothetical_Diam_Based_on_PeakHt": diam_optimized_result,
                    f"{scat_var}_Hypothetical_RI_to_match_Igor_{scat_var}_OptDiam": m_real_result,
                    f"{scat_var}_Hypothetical_RI_Qsca_fracdiff": frac_diff_qsca_result,
                    f"{scat_var}_Hypothetical_RI_Qsca_target": qsca_target_result,
                    f"{scat_var}_Hypothetical_RI_Qsca_final": qsca_final_result
                    }
                
                for name, data in result_dict.items():
                    if name in hdf:
                        del hdf[name]
                    hdf.create_dataset(name, data=data)
                    print(f"Saved {name} to {subfolder}")
                    
            # Reopen the file in read mode to verify that datasets were saved
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf_check:
                for name in result_dict.keys():
                    if name in hdf_check:
                        data = hdf_check[name][:]
                        num_not_nan = np.count_nonzero(~np.isnan(data))
                        print(f"{name}: {num_not_nan} non-NaN entries (out of {data.size})")
                    else:
                        print(f"{name}: NOT FOUND in file!")

# %% Plot heat maps of gaussian fit parameters for purely scattering particles (using SCHG) as well as for particles with SCHG and any incandescent bit set.

def pdf_gaussian_params(plot_config, scat_var='SCHG', num_y_bins=100, num_x_bins=200,x_range=[3000,65000]):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    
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
        for title, criteria in zip(['Purely scattering', 'Meaningful scattering and incandescence'], 
                                    ['purely_scattering', 'scattering_and_incandescent']):
            fig = plt.figure(figsize=(20,28))
            gs = GridSpec(5,5, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
            axes = []
            all_color = []
            png_filename = f'{short_var_name}_{title}.png'
            png_filepath = os.path.join(png_save_folder, png_filename)
            
            # Open hdf5 file and netcdf file
            for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
                # if j > 1:
                #     continue
                rf_label = f'RF{j:02d}'
                hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                
                if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                    if j < 20:
                        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
                    elif j == 20:
                        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                        print(f'Correctly using {hdf5_filename_PBP} for RF20')
                    hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)

                    if not os.path.exists(hdf5_filepath_PBP):
                        print(f"Skipping {subfolder}, missing HDF5 file.")
                        continue

                    print(f"Processing RF{j:02d} ({subfolder})...")
                    
                    with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                        classifications = hdf['ClassificationMinCut_Spyd'][:]
                        during_flight_flag = hdf['During_Flight_Flag'][:]
                        scat_saturated = hdf[f'{scat_var}_saturated'][:]
                        x_data = hdf[f'{scat_var}_FitPeakHt'][:]
                        y_data = hdf[f'{y_var}'][:]
                        
                    if criteria == 'purely_scattering':
                        valid_mask = (
                            (during_flight_flag == 1) &
                            ((classifications & scat_bit) > 0) &
                            (scat_saturated == 0) &
                            ((classifications & incand_sum) == 0) & 
                            ~(np.isnan(y_data))
                        )
                    elif criteria == 'scattering_and_incandescent':
                        valid_mask = (
                            (during_flight_flag == 1) &
                            ((classifications & scat_bit) > 0) &
                            (scat_saturated == 0) &
                            ((classifications & incand_sum) > 0) & 
                            ~(np.isnan(y_data))
                        )
                    
                    y_data_filtered = y_data[valid_mask]
                    x_data_filtered = x_data[valid_mask]
                    n_particles = len(y_data_filtered)
                    
                    y_data_filtered_median = np.nanmedian(y_data_filtered)
                    
                    # Compute 2D histogram
                    H, _, _ = np.histogram2d(
                        x_data_filtered,
                        y_data_filtered,
                        bins=[x_bin_edges, y_bin_edges]
                    )
                                        
                    H_normalized = H / np.sum(H) # Normalize so that each bin count is a probability
                    all_color.append(H_normalized.T)  # Transpose so Y is vertical
                    
                    row = (j - 1) // 5
                    col = (j - 1) % 5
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
            fig.suptitle(f'{title} - {short_var_name}', fontsize=fs, fontweight='bold')
            plt.savefig(png_filepath, dpi=300)
            plt.show()
                
def pdf_hypothetical_RI_diam(plot_config, scat_var='SCHG', num_y_bins=100, num_x_bins=200,x_range=[3000,65000]):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    
    y_vars = [f'{scat_var}_OptDiam', f'{scat_var}_Hypothetical_Diam_Based_on_PeakHt', 
              f'{scat_var}_Hypothetical_RI_to_match_Igor_{scat_var}_OptDiam', f'{scat_var}_Hypothetical_RI_Qsca_fracdiff',
              f'{scat_var}_Hypothetical_RI_Qsca_target', f'{scat_var}_Hypothetical_RI_Qsca_final']
    short_var_names = [f'{scat_var}_OptDiam', f'Diam based on {scat_var} peak height and RI of 1.5',
                     f'RI necessary to match Igor {scat_var} OptDiam', f'{scat_var} Qsca frac diff', 
                     f'{scat_var} Qsca_target', f'{scat_var} Qsca_final']
    
    y_bin_ranges = [[90,500], [90,500], 
                    [0,100],[0,1],
                    [0,5],[0,5]]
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
    
    for y_var, short_var_name, y_bin_range in zip(y_vars, short_var_names, y_bin_ranges):
        print(f'Working with {y_var}')
        y_bin_edges = np.linspace(y_bin_range[0],y_bin_range[1],num_y_bins)
        X, Y = np.meshgrid(x_bin_edges, y_bin_edges)
        title = 'Purely scattering'
        criteria = 'purely_scattering'
            
        fig = plt.figure(figsize=(20,28))
        gs = GridSpec(5,5, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
        axes = []
        all_color = []
        png_filename = f'{short_var_name}_{title}.png'
        png_filepath = os.path.join(png_save_folder, png_filename)
        
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
            # if j > 1:
            #     continue
            rf_label = f'RF{j:02d}'
            hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
            
            if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                if j < 20:
                    hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
                elif j == 20:
                    hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                    print(f'Correctly using {hdf5_filename_PBP} for RF20')
                hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)

                if not os.path.exists(hdf5_filepath_PBP):
                    print(f"Skipping {subfolder}, missing HDF5 file.")
                    continue

                print(f"Processing RF{j:02d} ({subfolder})...")
                
                with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                    classifications = hdf['ClassificationMinCut_Spyd'][:]
                    during_flight_flag = hdf['During_Flight_Flag'][:]
                    scat_saturated = hdf[f'{scat_var}_saturated'][:]
                    x_data = hdf[f'{scat_var}_FitPeakHt'][:]
                    y_data = hdf[f'{y_var}'][:]
                    
                if criteria == 'purely_scattering':
                    valid_mask = (
                        (during_flight_flag == 1) &
                        ((classifications & scat_bit) > 0) &
                        (scat_saturated == 0) &
                        ((classifications & incand_sum) == 0) & 
                        ~(np.isnan(y_data))
                    )
                elif criteria == 'scattering_and_incandescent':
                    valid_mask = (
                        (during_flight_flag == 1) &
                        ((classifications & scat_bit) > 0) &
                        (scat_saturated == 0) &
                        ((classifications & incand_sum) > 0) & 
                        ~(np.isnan(y_data))
                    )
                
                y_data_filtered = y_data[valid_mask]
                x_data_filtered = x_data[valid_mask]
                n_particles = len(y_data_filtered)
                
                y_data_filtered_median = np.nanmedian(y_data_filtered)
                
                # Compute 2D histogram
                H, _, _ = np.histogram2d(
                    x_data_filtered,
                    y_data_filtered,
                    bins=[x_bin_edges, y_bin_edges]
                )
                                    
                H_normalized = H / np.sum(H) # Normalize so that each bin count is a probability
                all_color.append(H_normalized.T)  # Transpose so Y is vertical
                
                row = (j - 1) // 5
                col = (j - 1) % 5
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
        fig.suptitle(f'{title} - {short_var_name}', fontsize=fs, fontweight='bold')
        plt.savefig(png_filepath, dpi=300)
        plt.show()                
        
def schg_opt_diam_vs_hypothetical_diam(plot_config, scat_var='SCHG'):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    
    title = f'{scat_var} opt diam vs. hypothetical diam'
    
    fs = 20
    fs2 = 12
    
    incand_sum = 2 | 4 | 32 | 64
    if scat_var == 'SCHG': 
        scat_bit = 1 
    elif scat_var == 'SCLG':
        scat_bit = 16
    
    x_range = [100, 500]
    y_range = [100, 500]
    x_line = np.linspace(100,500,100)
    y_line = x_line.copy()
    
    fig = plt.figure(figsize=(20,28))
    gs = GridSpec(5,5, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
    axes = []
    all_color = []
    png_filename = f'{scat_var}_OptDiam_vs_HypDiam.png'
    png_filepath = os.path.join(png_save_folder, png_filename)
    
    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        # if j > 1:
        #     continue
        rf_label = f'RF{j:02d}'
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            if j < 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            elif j == 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                print(f'Correctly using {hdf5_filename_PBP} for RF20')
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)

            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue

            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                during_flight_flag = hdf['During_Flight_Flag'][:]
                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                x_data = hdf[f'{scat_var}_OptDiam'][:]
                y_data = hdf[f'{scat_var}_Hypothetical_Diam_Based_on_PeakHt'][:]
                
                valid_mask = ( # valid mask for purely scattering
                    (during_flight_flag == 1) &
                    ((classifications & scat_bit) > 0) &
                    (scat_saturated == 0) &
                    ((classifications & incand_sum) == 0) & 
                    ~(np.isnan(y_data)) &
                    ~(np.isnan(x_data))
                )
                
                y_data_filtered = y_data[valid_mask]
                x_data_filtered = x_data[valid_mask]
                n_particles = len(y_data_filtered)
                
                print(f"N valid particles: {len(x_data_filtered)}")
                print(f"x_data_filtered: min={np.nanmin(x_data_filtered)}, max={np.nanmax(x_data_filtered)}")
                print(f"y_data_filtered: min={np.nanmin(y_data_filtered)}, max={np.nanmax(y_data_filtered)}")
                print(f"Any NaNs? x={np.isnan(x_data_filtered).any()}, y={np.isnan(y_data_filtered).any()}")
                print(f"Unique x values: {np.unique(x_data_filtered).size}")
                
                # Linear regression
                slope, intercept, r_value, p_value, std_err = linregress(x_data_filtered, y_data_filtered)
                
                row = (j - 1) // 5
                col = (j - 1) % 5
                ax = fig.add_subplot(gs[row, col])
                
                # 2D histogram
                H, xedges, yedges = np.histogram2d(
                    x_data_filtered,
                    y_data_filtered,
                    bins=100,
                    range=[x_range, y_range]
                )
                
                # Normalize by total number of particles
                H_normalized = H / n_particles  # each bin now represents a probability
                
                # Plot normalized histogram
                X, Y = np.meshgrid(xedges, yedges)
                im = ax.pcolormesh(X, Y, H_normalized.T, cmap='rainbow', shading='auto', vmin=0)
                
                # Add 1:1 line
                ax.plot(x_line, y_line, 'k--', linewidth=1.5)
                
                # Line to plot - best fit
                x_fit = np.array(x_range)
                y_fit = slope * x_fit + intercept
                
                # Plot best fit line
                ax.plot(x_fit, y_fit, '-', color='darkred', linewidth=2, label=f'Fit: y = {slope:.2f}x + {intercept:.1f}')
                # Annotate slope
                ax.text(
                    0.99, 0.05,
                    f'Slope = {slope:.2f}\nR² = {r_value**2:.2f}\nN = {n_particles}',
                    transform=ax.transAxes,
                    fontsize=fs2,
                    color='darkred',
                    ha='right',
                    va='bottom',
                    bbox=dict(boxstyle="round,pad=0.3", edgecolor='darkred', facecolor='white', alpha=0.7)
                )
                # Axes and label
                ax.set_title(f'{rf_label}', fontsize=fs2, fontweight='bold')
                ax.set_xlim(x_range)
                ax.set_ylim(y_range)

                # Save one for colorbar
                if j == 20:
                    im_for_cbar = im
                    
    # Colorbar
    cbar_ax = fig.add_subplot(gs[4, 1:4])
    cbar = fig.colorbar(im_for_cbar, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Normalized count', fontsize=fs)

    # Shared axis labels
    fig.text(0.5, 0.135, f'{scat_var}_OptDiam (nm)', ha='center', fontsize=fs, fontweight='bold')
    fig.text(0.04, 0.5, f'Hypothetical Diam (nm)', va='center', rotation='vertical', fontsize=fs, fontweight='bold')

    # Save
    fig.savefig(png_filepath, dpi=300)
    print(f'Saved 2D histogram panel plot to:\n{png_filepath}')
    plt.show()
    
def pdf_split2center(plot_config, scat_var='SCHG', split_var='SPHG', num_y_bins=100, num_x_bins=200,x_range=[3000,65000]):
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_gaussian_png_save_folder']
    incand_sum = 2 | 4 | 32 | 64
    if scat_var == 'SCHG': 
        scat_bit = 1 
    elif scat_var == 'SCLG':
        scat_bit = 16
    
    # Open hdf5 file and netcdf file
    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        # if j > 1:
        #     continue # Just do first flight for now.
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        
        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
            if j < 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
            elif j == 20:
                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                print(f'Correctly using {hdf5_filename_PBP} for RF20')
            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
    
            if not os.path.exists(hdf5_filepath_PBP):
                print(f"Skipping {subfolder}, missing HDF5 file.")
                continue
    
            print(f"Processing RF{j:02d} ({subfolder})...")
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # For particle by particle information
                classifications = hdf['ClassificationMinCut_Spyd'][:]
                during_flight_flag = hdf['During_Flight_Flag'][:]
                scat_peakpos = hdf[f'{scat_var}_FitPeakPos'][:]
                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                
                split_peak_pos_pysp2 = hdf[f'{split_var}_SplitPos_PySP2']
                split_saturated_pysp2 = hdf[f"{split_var}_saturated_PySP2"]
                
                flight_scat_split_mask = (
                    (during_flight_flag == 1) &
                    ((classifications & scat_bit) > 0) &
                    (scat_saturated == 0) &
                    ((classifications & incand_sum) == 0) # &
                    # (split_saturated_pysp2 == 0)
                )
                
                valid_indices = np.where(flight_scat_split_mask)[0]
                
                n_particles = len(during_flight_flag)                
                
                # Define arrays for results
                split2center = np.full(n_particles, np.nan)
                
                split2center[valid_indices] = scat_peakpos[valid_indices] - split_peak_pos_pysp2[valid_indices]
                name = f'{scat_var}_{split_var}_Split2Center'
                if name in hdf:
                    del hdf[name]
                hdf.create_dataset(name, data=split2center)
                print(f"Saved {name} to {subfolder}")                 
                    
            # Reopen the file in read mode to verify that datasets were saved
            with h5py.File(hdf5_filepath_PBP, 'r') as hdf_check:
                if name in hdf_check:
                    data = hdf_check[name][:]
                    num_not_nan = np.count_nonzero(~np.isnan(data))
                    print(f"{name}: {num_not_nan} non-NaN entries (out of {data.size})")
                else:
                    print(f"{name}: NOT FOUND in file!")
                    
            y_vars = [f'{scat_var}_{split_var}_Split2Center']
            
            y_bin_ranges = [[0,10]]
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

                for title, criteria in zip(['Purely scattering'], 
                                            ['purely_scattering']):
                    fig = plt.figure(figsize=(20,28))
                    gs = GridSpec(5,5, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)
                    axes = []
                    all_color = []
                    png_filename = f'{y_var}_{scat_var}_pkht.png'
                    png_filepath = os.path.join(png_save_folder, png_filename)
                    
                    # Open hdf5 file and netcdf file
                    for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
                        # if j > 1:
                        #     continue
                        rf_label = f'RF{j:02d}'
                        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
                        
                        if os.path.isdir(hdf5_subfolder_path) and subfolder.isdigit():
                            if j < 20:
                                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
                            elif j == 20:
                                hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP_shortened.h5"
                                print(f'Correctly using {hdf5_filename_PBP} for RF20')
                            hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)

                            if not os.path.exists(hdf5_filepath_PBP):
                                print(f"Skipping {subfolder}, missing HDF5 file.")
                                continue

                            print(f"Processing RF{j:02d} ({subfolder})...")
                            
                            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                                classifications = hdf['ClassificationMinCut_Spyd'][:]
                                during_flight_flag = hdf['During_Flight_Flag'][:]
                                scat_saturated = hdf[f'{scat_var}_saturated'][:]
                                x_data = hdf[f'{scat_var}_FitPeakHt'][:]
                                y_data = hdf[f'{y_var}'][:]
                                
                            if criteria == 'purely_scattering':
                                valid_mask = (
                                    (during_flight_flag == 1) &
                                    ((classifications & scat_bit) > 0) &
                                    (scat_saturated == 0) &
                                    ((classifications & incand_sum) == 0) & 
                                    ~(np.isnan(y_data))
                                )
                            elif criteria == 'scattering_and_incandescent':
                                valid_mask = (
                                    (during_flight_flag == 1) &
                                    ((classifications & scat_bit) > 0) &
                                    (scat_saturated == 0) &
                                    ((classifications & incand_sum) > 0) & 
                                    ~(np.isnan(y_data))
                                )
                            
                            y_data_filtered = y_data[valid_mask]
                            x_data_filtered = x_data[valid_mask]
                            n_particles = len(y_data_filtered)
                            
                            y_data_filtered_median = np.nanmedian(y_data_filtered)
                            
                            # Compute 2D histogram
                            H, _, _ = np.histogram2d(
                                x_data_filtered,
                                y_data_filtered,
                                bins=[x_bin_edges, y_bin_edges]
                            )
                                                
                            H_normalized = H / np.sum(H) # Normalize so that each bin count is a probability
                            all_color.append(H_normalized.T)  # Transpose so Y is vertical
                            
                            row = (j - 1) // 5
                            col = (j - 1) % 5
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
                    fig.text(0.04, 0.5, 'Split2Center', va='center', rotation='vertical', fontsize=fs, fontweight='bold')
                    fig.suptitle(f'{title} - Split2Center', fontsize=fs, fontweight='bold')
                    plt.savefig(png_filepath, dpi=300)
                    plt.show()
   