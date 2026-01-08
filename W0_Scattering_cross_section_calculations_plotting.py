# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 10:51:08 2025

@author: eedward5

All operations for calculating scattering cross section
"""

import pysp2
from pysp2.util.peak_fit import _gaus  # ✅ Use absolute import
from pysp2.util import DMTGlobals
from pysp2.util import leo_fit

from scipy.optimize import curve_fit, minimize_scalar, minimize
from scipy.ndimage import gaussian_filter1d

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import hvplot.xarray # # required for xarray + hvplot
import hvplot.pandas  # This enables df.hvplot
import holoviews as hv
import panel as pn
import h5py
import h5netcdf
import copy
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import miepython as mie
import tempfile
import shutil
import psutil
from datetime import datetime, timedelta
import gc
import matplotlib.gridspec as gridspec
from openpyxl import load_workbook
import W0_Calculating_laser_beam_intensity_profiles as laser
import Y_Ratio_plots_time_series_poster_prep_ARCSIX_STM_2025 as stm_plot

# %%
def scat_cross_section_pbp(plot_config, 
                           subfolder, 
                           rows,
                           shift_by='Unperturbed scat',
                           method_str = 'method_4_str',
                           leo_range=[0.001, 0.99],
                           flexible_mu='False',
                           flexible_B='False'):
    
    # Extract what I need from plot_config:
    hdf5_folder = plot_config['hdf5_folder']
    combined_netcdf_folder = plot_config['combined_netcdf_folder']
    beam_folder = plot_config['beam_folder']
    beam_str = plot_config['beam_str_all_methods']
    

    cs_png_main_folder = plot_config['cross_section_png_save_folder']
    scat_gaus_png_main_folder = plot_config['scattering_gaussian_png_save_folder']
    threshold_range_str = f'LEO_{leo_range[0]*100:.0f}_{leo_range[1]*100:.0f}'
    flexible_mu_str = f'Flexmu{flexible_mu}'
    flexible_B_str = f'FlexB{flexible_B}'
    shift_by_str = f'{shift_by}'
    
    ref_idx_bc = plot_config['ref_idx_bc']
    ref_idx_coating = plot_config['ref_idx_coating']
    method_str = plot_config[method_str]
    
    incand_sum = 2 | 4 | 32 | 64 # Cannot use NBLG because I will want to compate to diameter from calibration.
    schg_bit = 1
    sclg_bit = 16
    bbhg_bit = 2
    bblg_bit = 32
    wavelength = 1064
    time_stamp = np.arange(100)
    
    min_deriv_length = 8
    max_deriv_length = 100
    
    bc_mre = ref_idx_bc[0]
    bc_mim = ref_idx_bc[1]
    m_bc = bc_mre - 1.0j * bc_mim
    
    coating_mre = ref_idx_coating[0]
    coating_mim = ref_idx_coating[1]
    m_coating = coating_mre - 1.0j * coating_mim
    
    hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
    netcdf_filepath = os.path.join(combined_netcdf_folder, f"combined_sp2b_{subfolder}.nc")
    
    cs_output_png_subfolder = os.path.join(cs_png_main_folder, subfolder)
    os.makedirs(cs_output_png_subfolder, exist_ok=True)  # Create the folder if it doesn't exist
    
    scat_gaus_output_png_subfolder = os.path.join(scat_gaus_png_main_folder, subfolder)
    os.makedirs(scat_gaus_output_png_subfolder, exist_ok=True)  # Create the folder if it doesn't exist
    
    # Check if it's a folder and the name is a date (e.g., "20240528")
    if os.path.isdir(hdf5_subfolder_path) and os.path.isfile(netcdf_filepath) and subfolder.isdigit():
        hdf5_filename_PBP = f"{subfolder}x001_SP2_PBP.h5"
        hdf5_filepath_PBP = os.path.join(hdf5_subfolder_path, hdf5_filename_PBP)
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing HDF5 or NetCDF files.")
            return
        
        for row in rows:  
            fig_title = f"{subfolder}-Particle {row}"
            output_png_filename = f'Particle_{row}.png'
            
            with h5py.File(hdf5_filepath_PBP, 'r+') as hdf:
                # First thing I need to do is get the classification for this particle to tell me which beam profile to use
                classification = hdf['ClassificationDetectCut_Spyd'][:][row]
                schg_saturated = hdf['SCHG_saturated'][:][row]
                bbhg_saturated = hdf['BBHG_saturated'][:][row]
                
                if ((classification & schg_bit) > 0) and (schg_saturated == 0):
                    scat_var = 'SCHG'
                    print('Using SCHG for scattering')
                elif (schg_saturated == 1) and ((classification & sclg_bit) > 0):
                    scat_var = 'SCLG'
                    print('Using SCLG for scattering')
                else:
                    print("Warning: No valid scattering channel found.")
                    continue
                
                beam_filepath = os.path.join(beam_folder, subfolder, scat_var, beam_str)
                print(f"Using {beam_filepath} for laser intensity.")
                    
                if ((classification & bbhg_bit) > 0) and (bbhg_saturated == 0):
                    purely_scattering = False
                    incand_var = 'BBHG'
                    incand_ch = 'ch1'
                    print('Using BBHG for incandescence')
                    scat_incand_folder = 'Incand'
                elif (bbhg_saturated == 1) and ((classification & bblg_bit) > 0):
                    purely_scattering = False
                    incand_var = 'BBLG'
                    incand_ch = 'ch5'
                    print('Using BBLG for incandescence')
                    scat_incand_folder = 'Incand'
                elif ((classification & incand_sum) == 0): # There is no incandescence
                    purely_scattering = True
                    incand_var = None
                    incand_ch = 'ch1'
                    print("No valid incandescence channel found, assigning this particle as purely scattering.")
                    scat_incand_folder = 'Purely Scat'
                else:
                    print(f'Unable to determine if particle # {row:.0f} on {subfolder} has incandescent material or not.')
                    continue
                
                cs_output_dir = os.path.join(cs_output_png_subfolder, scat_incand_folder, threshold_range_str, flexible_mu_str, flexible_B_str, shift_by_str)
                print(f'Directory for scat gaus figure for this particle: {cs_output_dir}')
                os.makedirs(cs_output_dir, exist_ok=True)
                cs_png_full_filepath = os.path.join(cs_output_dir, output_png_filename) 
                
                # Want to also create folder for scattering gaussian figure for this particle
                scat_gaus_output_dir = os.path.join(scat_gaus_output_png_subfolder, scat_incand_folder, threshold_range_str, flexible_mu_str, flexible_B_str, shift_by_str)
                print(f'Directory for scat gaus figure for this particle: {scat_gaus_output_dir}')
                os.makedirs(scat_gaus_output_dir, exist_ok=True)
                scat_gaus_full_filepath = os.path.join(scat_gaus_output_dir, output_png_filename)
                
                scat_peak_pos_str = f"{scat_var}_FitPeakPos"
                scat_offset_str = f"{scat_var}_FitOffset"
                scat_data_str = f"{scat_var}_Data_PySP2"
                scat_peakht_str = f"{scat_var}_FitPeakHt"
                
                # Get scat_var info:
                scat_peak_pos = hdf[scat_peak_pos_str][:][row]
                scat_offset = hdf[scat_offset_str][:][row]
                scat_trace = hdf[scat_data_str][:][row]
                scat_peakht = hdf[scat_peakht_str][:][row]
                
                if incand_var:
                    # Want to get BC diameter for this particle
                    diam = hdf[f"{incand_var}_BCdiam"][:][row]
                    m = m_bc
                    print(f"BC diameter based on Igor calibraton: {diam:.2f} nm")
                    print(f"Using refractive index of {m}")
                    
                else:
                    # Want to get scattering diameter for this particle
                    diam = hdf[f"{scat_var}_OptDiam"][:][row]
                    m = m_coating
                    print(f"Scatt diameter based on Igor calibraton: {diam:.2f} nm")
                    print(f"Using refractive index of {m}")
                    
            # Get incandescent and split trace
            with xr.open_dataset(netcdf_filepath, decode_times=False) as ds:
                incand_trace = ds[f'Data_{incand_ch}'].values[row]
                incand_offset = ds[f'Base_{incand_ch}'].values[row]
                
                split_trace = ds['Data_ch7'].values[row]
                split_pos = ds['PkSplitPos_ch7'].values[row]
            
            # Before gaussian calculations, deal with offset
            incand_trace = incand_trace - incand_offset
            scat_trace = scat_trace - scat_offset            
                
            if np.isnan(diam):
                print(f'Diam is NaN for particle {row} on {subfolder}')
                print(f'\nScat peak: {np.nanmax(scat_trace)}')
                print(f'\nIncand peak: {np.nanmax(incand_trace)}')
                continue
            
            r = diam/2
            x = (2 * np.pi * r)/wavelength
            _, qsca, _, _ = mie.efficiencies(m, diam, wavelength)
            scat_cross_sect_theory = np.pi * r**2 * qsca
            
            # Get beam profile
            with xr.open_dataset(beam_filepath, decode_times=False) as ds:
                i = list(ds['method'].values).index(method_str)
                gaussian = ds['median_trace_forced_gaussian'].isel(method=i).values  # shape (method, columns)
                coefs = ds['median_coefs'].isel(method=i).values                      # shape (method, 4)
                r2 = ds['r_squared_gaussian_fit'].isel(method=i).values              # shape (method,)
                split2center = ds['median_split2center'].isel(method=i).values                            
            
            laser_dict = {
                'amp': coefs[0],
                'original_mu': coefs[1],
                'sigma': coefs[2],
                'B': coefs[3],
                'original_profile': gaussian,
                'time_stamp': time_stamp,
                'split2center': split2center
                }

            # Fit scat trace to a gaussian shape.
            scat_params_dict = fit_scat_trace_to_gaussian(scat_trace, scat_offset, time_stamp, coefs[2]) # coefs[2] gives me sigma from the laser intensity profile
            
            scat_dict = {
                'amp': scat_params_dict['coefs'][0],
                'mu': scat_params_dict['coefs'][1],
                'sigma': scat_params_dict['coefs'][2],
                'B': scat_params_dict['coefs'][3],
                'scat_trace_original': scat_trace,
                'scat_peakht': scat_peakht,
                'scat_offset': scat_offset,
                'scat_trace_gaussian': scat_params_dict['gaussian_profile'],
                'particle_number': row,
                'flight_date_str': subfolder,
                'scat_gaus_full_filepath': scat_gaus_full_filepath,
                'split_pos': split_pos
                }
            
            try:
                unperturbed_scat_dict = fit_leading_edge_prioritize_trace_alignment(scat_dict, laser_dict, 
                                                                                    leo_range=leo_range, flexible_mu=flexible_mu,
                                                                                    flexible_B=flexible_B)
                # unperturbed_scat_dict contains A_fit, mu_fit, sigma_fit, B_fit, and unperturbed scat profile
            except Exception as e:
                print(f"Fitting failed: {e}")
                continue
            
            if unperturbed_scat_dict is None:
                print("Warning: unperturbed_scat_profile is None!")
                print(f"fig_title = {fig_title}")
                continue
            else:
                unperturbed_scat_profile = unperturbed_scat_dict['unperturbed_scat_profile']
            
            if shift_by == 'Unperturbed scat': # For now, getting rid of these additional constraints: if shift_by == 'Unperturbed scat'and purely_scattering is False: # If there is incandescence, there will presumably be a change to the scattering profile
                desired_beam_max_loc = np.argmax(unperturbed_scat_profile)
                print(f"Max of unperturbed scat profile (now desired loc for max of intensity beam): {desired_beam_max_loc}")
            elif shift_by == 'Scat trace max': # Getting rid of additional constraints: # elif shift_by == 'Scat trace max' and purely_scattering is True: # If there is no incandescence, then this should be a purely scattering particle.
                desired_beam_max_loc = np.argmax(scat_trace)
            elif shift_by == 'Split2Center': # shift by == 'Split2Center':
                desired_beam_max_loc = split_pos + split2center.item()
                print(f"Split pos: {split_pos:.2f}\nMedian split2center: {split2center.item():.2f}\nDesired max of beam intensity profile: {desired_beam_max_loc}")
            else:
                print(f"{shift_by} not recognized as a way to shift or purely scattering is not what you expect.\nOptions are: Unperturbed scat, Scat trace max, and Split2Center")
                continue
            
            shift_needed = coefs[1].item() - desired_beam_max_loc # Positive number means laser intensity profile needs to get pushed to the left. coefs[1] gives mu of laser intensity profile.
            shifted_beam_profile = laser.shift_trace(gaussian, shift_needed)
            print(f"Shifted beam max: {np.argmax(shifted_beam_profile)}")
            
            scat_cross_section = scat_trace/shifted_beam_profile * coefs[0].item() # coefs[0] gives me amplitude of laser intensity profile.
            scat_cross_section = np.squeeze(scat_cross_section)
            incand_trace = np.squeeze(incand_trace)
            
            # Now want to calculate derivative
            zero_deriv_intervals = find_zero_derivative_intervals(scat_cross_section, time_stamp, min_deriv_length, max_deriv_length)
            
            laser_dict['shifted_profile'] = shifted_beam_profile
            laser_dict['shifted_mu'] = np.argmax(shifted_beam_profile)
                    
            print(f"Location of max of beam intensity profile:\nOriginally: {coefs[1].item():.2f}\nCurrently: {np.argmax(shifted_beam_profile)}") # Should be around 40.
            
            cross_section_dict = {
                'theoretical_cross_section_based_on_igor_diameter': scat_cross_sect_theory,
                'diam_from_igor': diam,
                'laser_panel_params': laser_dict,
                'incand_split_panel_params': {
                    'incand_trace': incand_trace,
                    'split_trace': split_trace,
                    'split_pos': split_pos,
                    'med_split2center': split2center.item()
                    },
                'scat_panel_params': scat_dict,
                'unperturbed_scat_params': unperturbed_scat_dict,
                'scat_cross_section': scat_cross_section,
                'time_stamp': time_stamp,
                'fig_title': fig_title
                }
                           
            # Commenting this out as we decided the scattering profiles are not purely scattering and there is probably a core, but it is not being detected by the SCHG detector.
            # # Use optimizaton to find r for this particle based on scattering alone.
            # max_scat_val = np.nanmax(scat_trace)
            
            # bc_diam_optimized, radius_optimized = find_r_given_scat_cross_sect(max_scat_val, wavelength, m_bc)
            # print(f"Optimized BC diameter = {bc_diam_optimized:.2f} based on BC RI of: {m_bc}, assuming BC caused gaussian scattering.")
            # coating_diam_optimized, radius_optimized = find_r_given_scat_cross_sect(max_scat_val, wavelength, m_coating)
            # print(f"Optimized coating diameter = {coating_diam_optimized:.2f} based on coating RI of: {m_coating}, assuming coated particle caused gaussian scattering.")        
            
            # plot_cross_section_info(med_beam_profile, scat_trace_shifted_offset, scat_cross_section, time_stamp, fig_title)
            # Update below to send best_N if wanted.
            plot_cross_section_info(cs_png_full_filepath,
                                    cross_section_dict,
                                    purely_scattering,
                                    m, 
                                    wavelength, 
                                    zero_deriv_intervals = zero_deriv_intervals if zero_deriv_intervals else None
                                )

def fit_scat_trace_to_gaussian(scat_trace, scat_offset, time_stamp, I_sigma):
    # scat_trace = scat_trace - scat_offset for now dealing with offset in scat_cross_section_pbp
    amp_guess = np.nanmax(scat_trace)
    mu_guess = time_stamp[np.nanargmax(scat_trace)]
    sigma_guess = I_sigma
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
        
    except RuntimeError:
        print("Fit failed. Returning NaNs.")
        popt = [np.nan, np.nan, np.nan, np.nan]
        fitted_profile = np.full_like(x, np.nan)
        residuals = np.full_like(x, np.nan)
        r_squared = np.nan
        
    return_dict = {
        'coefs': np.array(popt),
        'gaussian_profile': fitted_profile
        }

    return return_dict  # [amplitude, peakpos, width, base] and gaussian profile

def fit_leading_edge_prioritize_trace_alignment(scat_dict, laser_dict, leo_range=[0.01, 0.9], 
                                                visualize_fit=True, flexible_mu=False, flexible_B=False):
    sigma = laser_dict['sigma']
    B = 0 # laser_dict['B'] saying zero because I already dealt with the offset in scat_cross_section_pbp
    time_stamp = laser_dict['time_stamp']
    split2center = laser_dict['split2center']

    scat_trace = scat_dict['scat_trace_original']
    scat_offset = scat_dict['scat_offset']
    scat_trace_gaussian = scat_dict['scat_trace_gaussian']
    particle_number = scat_dict['particle_number']
    flight_date_str = scat_dict['flight_date_str']
    split_pos = scat_dict['split_pos']
    scat_gaus_full_filepath = scat_dict['scat_gaus_full_filepath']
    
    # scat_trace = scat_trace - scat_offset for now, dealing with scat_trace offset in scat_cross_section_pbp

    start_threshold, end_threshold = leo_range

    if not np.isfinite(sigma) or sigma <= 0:
        print("Warning: Invalid sigma from beam profile.")
        return None

    A0 = 2* np.nanmax(scat_trace)
    if not np.isfinite(A0) or A0 <= 0:
        print("Warning: Invalid A0 (max of scattering trace).")
        return None

    mu0_index = np.nanargmax(scat_trace)
    mu0 = time_stamp[mu0_index]

    trace_before_peak = scat_trace[:mu0_index] # Can come back if I'm going to restrict the range more.
    time_before_peak = time_stamp[:mu0_index]

    # leading_edge_mask = (
    #     (trace_before_peak >= A0 * start_threshold) & 
    #     (trace_before_peak <= A0 * end_threshold)
    # )
    
    # t_fit = time_before_peak[leading_edge_mask]
    # y_fit = trace_before_peak[leading_edge_mask]
    
    # Identify the index where the trace first exceeds the end threshold
    end_index = np.argmax(trace_before_peak >= A0 * end_threshold)
    
    # Fit everything from index 0 up to and including end_index
    t_fit = time_stamp[:mu0_index-1]
    y_fit = scat_trace[:mu0_index-1]

    print(f'Location of peak: {mu0}')
    print(f'Using the following points to fit scat gaus: {t_fit}')

    if len(t_fit) < 4:
        print("Not enough points for fitting (need at least 4). Skipping.")
        return None

    if not np.isfinite(B) or B < 0:
        print(f"Correcting B = {B} to 0.")
        B = 0  

    try:
        if flexible_mu and not flexible_B:
            # Fit A and mu (with B and sigma fixed)
            popt, _ = curve_fit(
                lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
                t_fit,
                y_fit,
                p0=[A0, mu0],
                bounds=([A0 * 0.3, time_stamp[0]], [np.inf, mu0 + 5])
            )
            A_fit, mu_fit = popt
            A_fit = float(A_fit)
            mu_fit = float(mu_fit)
            B_fit = float(B)
        elif not flexible_mu and flexible_B:
            mu_fit = float(split_pos + split2center)
            popt, _ = curve_fit(
                lambda t, A, B: gaussian_fixed_mu_sigma(t, A, B, mu_fit, sigma),
                t_fit,
                y_fit,
                p0=[A0, B],
                bounds=([A0 * 0.3, -65000], [np.inf, 65000])
            )
            A_fit, B_fit = map(float, popt)
        elif flexible_mu and flexible_B:
            popt, _ = curve_fit(
                lambda t, A, mu, B: A * np.exp(-(t - mu)**2 / (2 * sigma**2)) + B,
                t_fit,
                y_fit,
                p0=[A0, mu0, B],
                bounds=([A0 * 0.3, time_stamp[0], -65000], [np.inf, mu0 + 5, 65000])
            )
            A_fit, mu_fit, B_fit = map(float, popt)
        elif not flexible_mu and not flexible_B:
            mu_fit = float(split_pos + split2center)
            popt, _ = curve_fit(
                lambda t, A: A * np.exp(-(t - mu_fit)**2 / (2 * sigma**2)) + B,
                t_fit,
                y_fit,
                p0=[A0],
                bounds=([A0 * 0.3], [np.inf])
            )
            A_fit = popt
            A_fit = float(A_fit)
            mu_fit = float(mu_fit)
            B_fit = float(B)
        else:
            print('Please write some code for that combination of flexible_mu and flexible_B')
            return None

        gaussian_over_masked_period = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B_fit, sigma)
        gaussian_fitted_to_leading_edge = gaussian_fixed_B_sigma(time_stamp, A_fit, mu_fit, B_fit, sigma)

        return_dict = {
            'A_fit': A_fit,
            'mu_fit': mu_fit,
            'sigma_fit': sigma,
            'B_fit': B_fit,
            'unperturbed_scat_profile': gaussian_fitted_to_leading_edge
        }

        if visualize_fit:
            plot_info = {
                'Full_scat_trace': {'x_vals': time_stamp, 'y_vals': scat_trace},
                'Scat_trace_fit_to_gaussian': {'x_vals': time_stamp, 'y_vals': scat_trace_gaussian},
                'Gaussian_over_masked_period': {'x_vals': t_fit, 'y_vals': gaussian_over_masked_period},
                'Gaussian_fitted_to_leading_edge': {'x_vals': time_stamp, 'y_vals': gaussian_fitted_to_leading_edge},
                'particle_number': particle_number,
                'flight_date_str': flight_date_str,
                'scat_gaus_full_filepath': scat_dict['scat_gaus_full_filepath'],
                'flexible_mu': flexible_mu,
            }
            plot_gaussian_fits(plot_info)

        return return_dict

    except Exception as e:
        print(f"Fitting failed: {e}")
        return None

    
def gaussian_fixed_B_sigma(t, A, mu, B, sigma):
    return B + A * np.exp(-((t - mu) ** 2) / (2 * sigma **2))
    
def gaussian_fixed_mu_sigma(t, A, B, mu, sigma):
    return A * np.exp(-(t - mu)**2 / (2 * sigma**2)) + B

def plot_gaussian_fits(plot_info):
    """
    Plots the scattering trace, the portion of the Gaussian over the masked leading edge (bold black),
    and the full fitted Gaussian (orange dashed).
    """
    
    particle_number = plot_info['particle_number']
    subfolder = plot_info['flight_date_str']
    scat_gaus_full_filepath = plot_info['scat_gaus_full_filepath']
    
    title = f'Particle {particle_number:.0f} on {subfolder}'
    
    plt.figure(figsize=(8, 5))

    # Plot the full scattering trace
    plt.plot(plot_info['Full_scat_trace']['x_vals'],
             plot_info['Full_scat_trace']['y_vals'],
             color='blue', label='Scattering Trace')
    
    plt.plot(plot_info['Scat_trace_fit_to_gaussian']['x_vals'],
             plot_info['Scat_trace_fit_to_gaussian']['y_vals'],
             color='red', label='Scattering Trace fit to gaussian')

    # Plot the Gaussian fit over the masked region
    plt.plot(plot_info['Gaussian_over_masked_period']['x_vals'],
             plot_info['Gaussian_over_masked_period']['y_vals'],
             color='black', linewidth=2.5, label='Gaussian Fit (masked region)')

    # Plot the full Gaussian
    plt.plot(plot_info['Gaussian_fitted_to_leading_edge']['x_vals'],
             plot_info['Gaussian_fitted_to_leading_edge']['y_vals'],
             color='orange', linestyle='--', label='Gaussian Fit (full)')

    plt.xlabel("Time (µs)")
    plt.ylabel("Scattering Signal (arb. units)")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.savefig(scat_gaus_full_filepath, dpi=300)
    plt.close()
    
def find_zero_derivative_intervals(scat_cross_section, time_stamp, min_length=8, max_length=100, threshold=0.1):
    deriv = np.gradient(scat_cross_section)
    is_flat = np.abs(deriv) < threshold # This creates a Boolean array (same length), with True where the absolute derivative is below the threshold (i.e., flat), and False elsewhere.

    intervals = []
    start_idx = None
    for i, val in enumerate(is_flat): # loops through is_flat, marking where a flat region starts and ends.
        if val and start_idx is None: # If val = True and start_idx is not None, i increments and nothing else happens.
            start_idx = i
        elif not val and start_idx is not None: # i increases until we get a 'False' in val 
            length = i - start_idx
            if min_length <= length <= max_length:
                intervals.append(time_stamp[start_idx:i])
            start_idx = None
    # Check if a flat interval continues to the end
    if start_idx is not None and min_length <= len(is_flat) - start_idx <= max_length: # If the run of True values is between min_length and max_length, the corresponding time window is saved.
        intervals.append(time_stamp[start_idx:])

    if not intervals:
        print("No stable scattering cross-section regions found (derivative ~ 0 for 8-100 time steps).")
    return intervals

def plot_cross_section_info(cs_png_full_filepath, cross_section_dict, 
                            purely_scattering,
                            m, wavelength, 
                            zero_deriv_intervals = None, best_N = None):
    lw = 4
    lw2 = 2
    fs = 14
    fs2 = 10
    xlim = [0, 100]
    colors = ['gray','pink','blue','purple','green']
    
    scat_cross_sect_theory = cross_section_dict['theoretical_cross_section_based_on_igor_diameter']
    diam = cross_section_dict['diam_from_igor']
    
    shifted_beam_profile = cross_section_dict['laser_panel_params']['shifted_profile']
    laser_A = cross_section_dict['laser_panel_params']['amp']
    laser_mu_original = cross_section_dict['laser_panel_params']['original_mu']
    laser_mu_shifted = cross_section_dict['laser_panel_params']['shifted_mu']
    laser_sigma = cross_section_dict['laser_panel_params']['sigma']
    laser_B = cross_section_dict['laser_panel_params']['B']
    laser_text = f"A = {laser_A:.1f}\nμ (original) = {laser_mu_original:.1f}\nμ (after shift) = {laser_mu_shifted:.1f}\nσ = {laser_sigma:.1f}, B = {laser_B:.1f}\n"
    
    incand_trace = cross_section_dict['incand_split_panel_params']['incand_trace']
    split_trace = cross_section_dict['incand_split_panel_params']['split_trace']
    split_pos = cross_section_dict['incand_split_panel_params']['split_pos']
    split2center = cross_section_dict['incand_split_panel_params']['med_split2center']
    incand_split_text = f'Split pos: {split_pos:.0f}\nSplit2Center: {split2center:.0f}\nPurely scattering: {purely_scattering}\nDiam from Igor: {diam:.2f} nm'
    
    scat_trace = cross_section_dict['scat_panel_params']['scat_trace_original']
    scat_trace_gaussian_fit = cross_section_dict['scat_panel_params']['scat_trace_gaussian']
    scat_A_fit = cross_section_dict['scat_panel_params']['amp']
    scat_mu_fit = cross_section_dict['scat_panel_params']['mu']
    scat_sigma_fit = cross_section_dict['scat_panel_params']['sigma']
    scat_B_fit = cross_section_dict['scat_panel_params']['B']
    scat_fit_text = f"Scat fit to gaussian:\nA = {scat_A_fit:.1f}, μ = {scat_mu_fit:.1f}\nσ = {scat_sigma_fit:.1f}, B = {scat_B_fit:.1f}\n"
    
    unperturbed_scat_profile = cross_section_dict['unperturbed_scat_params']['unperturbed_scat_profile']
    unperturbed_A_fit = cross_section_dict['unperturbed_scat_params']['A_fit']
    unperturbed_mu_fit = cross_section_dict['unperturbed_scat_params']['mu_fit']
    unperturbed_sigma_fit = cross_section_dict['unperturbed_scat_params']['sigma_fit']
    unperturbed_B_fit = cross_section_dict['unperturbed_scat_params']['B_fit']
    unperturbed_fit_text = f"Unperturbed scat fit:\nA = {unperturbed_A_fit:.1f}, μ = {unperturbed_mu_fit:.1f}\nσ = {unperturbed_sigma_fit:.1f}, B = {unperturbed_B_fit:.1f}\n"
        
    scat_cross_section = cross_section_dict['scat_cross_section']
    
    time_stamp = cross_section_dict['time_stamp']
    fig_title = cross_section_dict['fig_title']
    
    if best_N is not None:
        unperturbed_at_N = unperturbed_scat_profile[best_N]
        unperturbed_at_max = np.nanmax(unperturbed_scat_profile)
    
    # If purely scattering, find the cross section at the center of the center of the scattering profile and use this to find diameter.
    # if purely_scattering is True:
    max_idx = np.argmax(scat_trace)
    scat_cross_sect_at_max = scat_cross_section[max_idx]
    
    try:
        d, r = find_r_given_scat_cross_sect(scat_cross_sect_at_max, wavelength, m, d_guess = diam)
    except Exception as e:
        print(f'Failed to fit d and r given scattering cross section at max due to {e}.')
        print('Setting d and r to NaN.')
        d, r = np.nan, np.nan
    
    # scat_trace_range = [(np.nanmin(unperturbed_scat_profile)-1), (np.nanmax(unperturbed_scat_profile)+50)]
    scat_trace_range = [(np.nanmin(scat_trace)-1), (np.nanmax(scat_trace)+50)]
    cross_section_range = [np.nanpercentile(scat_cross_section,5), 
                            np.nanpercentile(scat_cross_section,95)]
    if purely_scattering is False:
        incand_split_range = [min(np.nanmin(incand_trace), np.nanmin(split_trace))-10,
                         max(np.nanmax(incand_trace), np.nanmax(split_trace))+10]
    else:
        incand_split_range = [np.nanmin(split_trace)-10, np.nanmax(split_trace)+10]

    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1, 1.5, 1.5])
    axs = [fig.add_subplot(gs[i]) for i in range(4)]
    
    fig.suptitle(fig_title, fontsize=fs, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leaves space at top
    
    axs[0].plot(time_stamp, np.squeeze(shifted_beam_profile), color='red', linewidth=lw)
    axs[0].set_ylim([0,1.01])
    axs[0].set_xlim(xlim)
    axs[0].set_xlabel('Time (relative)')
    axs[0].set_ylabel('Intensity')
    axs[0].text(0.01, 0.9, laser_text, color='red', fontweight='bold', transform=axs[0].transAxes, ha='left',va='top', fontsize=fs2)
    
    axs[1].plot(time_stamp, incand_trace, color='black', linewidth=lw)
    axs[1].plot(time_stamp, split_trace, color='green', linewidth=lw)
    axs[1].set_ylim(incand_split_range)
    axs[1].set_xlim(xlim)
    axs[1].set_xlabel('Time (relative)')
    axs[1].set_ylabel('Signal')
    axs[1].text(0.01,0.95, incand_split_text, transform=axs[1].transAxes, ha='left', va='top', fontsize=fs2)
    
    axs[2].plot(time_stamp, scat_trace, color='blue', linewidth=lw)
    axs[2].plot(time_stamp, scat_trace_gaussian_fit, color='black', linewidth=lw2)
    axs[2].plot(time_stamp, unperturbed_scat_profile, color='orange', linewidth=lw, linestyle = '--')
    axs[2].set_ylim(scat_trace_range)
    axs[2].set_xlim(xlim)
    axs[2].set_xlabel('Time (relative)')
    axs[2].set_ylabel('Scattering signal')
    axs[2].text(0.95, 0.9, scat_fit_text, transform=axs[2].transAxes, ha='right',va='top', fontsize=fs2)
    axs[2].text(0.05, 0.9, unperturbed_fit_text, transform=axs[2].transAxes, ha='left',va='top', fontsize=fs2)
    if best_N is not None:
        axs[2].axvline(x=best_N, color='black', linewidth=lw2, linestyle='--')
        axs[2].text(0.9, 0.9, f'LEO fit to N = {best_N}\nUnperturbed profile at N = {unperturbed_at_N:.2f}\nUnperturbed profile at max = {unperturbed_at_max:.2f}',
                transform=axs[2].transAxes, ha='right', va='top', fontsize=fs2)        
    
    axs[3].plot(time_stamp, np.squeeze(scat_cross_section), color='cyan', linewidth=lw)
    axs[3].set_ylim(cross_section_range)
    axs[3].set_xlim(xlim)
    axs[3].set_xlabel('Time (relative)')
    axs[3].set_ylabel('Scattering cross section')
    axs[3].axhline(y=scat_cross_sect_theory, color='black', linewidth=lw2, label=f"Purely scattering: {purely_scattering}\nTheoretical scattering cross section: {scat_cross_sect_theory:.2f}")
    # if purely_scattering is True: Decided not to only write the bottom line if it was purely scattering. Instead, writing for any particle.
    axs[3].text(0.25,0.3, f'Diam = {d:.2f} based on cross section of {scat_cross_sect_at_max:.0f} and RI of {m}.', transform=axs[3].transAxes, ha='left',va='top', fontsize=fs2)
    # axs[3].legend()
    
    if zero_deriv_intervals:
        for i, interval in enumerate(zero_deriv_intervals):
            color = colors[i % len(colors)] # cycle if more than len(colors)
            start = interval[0].item() if hasattr(interval[0], "item") else interval[0]
            end = interval[-1].item() if hasattr(interval[-1], "item") else interval[-1]
            axs[3].axvspan(start, end, color=color, alpha=0.3)
            
    plt.savefig(cs_png_full_filepath, dpi=300)
    plt.show()
    plt.close(fig)
            
def find_r_given_scat_cross_sect(scat_cross_section, wavelength, m, d_guess=113, difference_threshold=0.1):
    def objective(d):
        r = d / 2
        _, qsca, _, _ = mie.efficiencies(m, d, wavelength)  
        sigma = np.pi * r**2 * qsca
        return abs(sigma - scat_cross_section)

    result = minimize_scalar(objective, bounds=(10, 1000), method='bounded')
    
    if result.success and result.fun < difference_threshold:
        d_optimized = result.x
        return d_optimized, d_optimized / 2  # return both diameter and radius
    else:
        raise RuntimeError("Optimization failed or did not meet threshold.")          
    
# %% Functions to calculate scattering cross sections.
# Written on 6/4/2025

def stored_sigma_calculated_sigma(plot_config):
    import pandas as pd
    import xarray as xr
    import numpy as np
    import os
    import re

    beam_folder = plot_config['beam_folder']
    subfolders = sorted(os.listdir(beam_folder))

    sigma_rows = []

    for j, subfolder in enumerate(subfolders, start=1):  # j is RF number
        subfolder_path = os.path.join(beam_folder, subfolder)

        row = {'RF': j}

        for method in ['SCHG', 'SCLG']:
            channel_path = os.path.join(subfolder_path, method)
            if not os.path.isdir(channel_path):
                continue

            nc_files = sorted(
                [f for f in os.listdir(channel_path) if f.endswith(".nc")],
                key=lambda x: int(re.search(r'_(\d+)\.nc$', x).group(1))
            )

            for idx, nc_file in enumerate(nc_files, start=1):  # idx: Method_1, Method_2, ...
                nc_filepath = os.path.join(channel_path, nc_file)

                sigma_stored = np.nan
                sigma_calculated = np.nan

                try:
                    with xr.open_dataset(nc_filepath, decode_times=False) as ds:
                        if 'Median_coefs' in ds:
                            sigma_stored = np.squeeze(ds['Median_coefs'].values)[2]
                            med_beam_profile = ds['Median_trace'].values
                            time_stamp = ds['columns'].values
                        elif 'coefs' in ds: # Dealing with Method 4, ally from PySP2
                            sigma_stored = np.squeeze(ds['coefs'].values)[2]
                            med_beam_profile = np.squeeze(ds['beam_profile'].values)
                            time_stamp = ds['column'].values
                            
                        sigma_calculated = compute_sigma_weighted(time_stamp, med_beam_profile)

                except Exception as e:
                    print(f"Failed to read {nc_filepath}: {e}")

                # Add to row with a unique method ID
                row[f'{method}_Method_{idx}_Stored'] = sigma_stored
                row[f'{method}_Method_{idx}_Calculated'] = sigma_calculated

        sigma_rows.append(row)

    # Final DataFrame
    df = pd.DataFrame(sigma_rows)
    return df

def compute_sigma_weighted(x, fx, mu=None):
    try:
        fx = fx / np.sum(fx)  # Ensure normalization (just in case)
        
        if mu is None:
            mu = x[np.argmax(fx)]  # Estimate mu as the location of peak
        
        sigma_squared = np.sum(fx * (x - mu)**2)
        sigma = np.sqrt(sigma_squared)
        return sigma
    except Exception as e:
        print(f"Could not calculate sigma for beam profile.\nError: {e}\n")
        print(f"Beam profile: {fx}")
        return None

def fit_leading_edge(scat_trace, med_beam_profile, time_stamp, leo_end_guess = None, max_points=60):
    target_threshold = 0.9 # 0.01
    B = scat_trace[0]
    # Note scat_trace is alreayd adjusted to start at y=0. B = 0.
    # First step is to calculate width of med_beam_profile
    sigma = compute_sigma_weighted(time_stamp, med_beam_profile) # On 6/13/2025: I do not like this compute sigma funciton, recommend not using it!
    
    # smoothed_trace = gaussian_filter1d(scat_trace, sigma=sigma) # Use the sigma value I just calculated.  
    # # Clean up first 20 points to be Gaussian
    # smoothed_trace_gaussian_20 = replace_with_gaussian_fixed_sigma(smoothed_trace, time_stamp, sigma, N=20)
    # final_scat_trace = smoothed_trace_gaussian_20
    
    final_scat_trace = scat_trace
    
    A0 = np.nanmax(final_scat_trace) # Initialize guess as the max of the scattering trace
    mu0 = time_stamp[np.argmax(final_scat_trace)] # Initialize guess for location of the max as the max location of the scattering trace.
    print(f"Initial guess (from smoothed trace gaussian first 20 points): A0 = {A0:.2f}, mu0 = {mu0:.2f}")    
    
    # Determine start_pos_guess automatically if not given:
    if leo_end_guess is None:
        threshold = 0.005 * A0 # Initialize guess at 0.5% of max of smoothed scattering trace set at zero.
        print(f"Initial for 1% of A = {threshold}")
        indices_above_threshold = np.where(final_scat_trace > threshold)[0]
        leo_end_guess = indices_above_threshold[0] if len(indices_above_threshold) > 0 else 18
    print(f"Initial LEO end of fit position: {leo_end_guess}\nFinal scat trace at {leo_end_guess} is {final_scat_trace[leo_end_guess]}")
    
    best_fit = None
    best_diff = np.inf
    
    for N in range(leo_end_guess + 1, max_points + 1):
        t_fit = time_stamp[:N]
        y_fit = final_scat_trace[:N]
        
        try:
           # Fit A and mu, with fixed B and sigma
            popt, _ = curve_fit(
                lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
                t_fit,
                y_fit,
                p0=[A0, mu0],
                bounds=([A0, time_stamp[0]], [np.inf, mu0 + 5])  # Optional bounds first set are lower bounds for A and mu, respectively, second set are for upper bounds, respectively
            )
            A_fit, mu_fit = popt
            
            # Skip if this N extends past the peak
            if N >= np.searchsorted(time_stamp, mu_fit):
                print(f"Skipping N={N}: exceeds mu_fit = {mu_fit:.2f}")
                continue
            elif mu_fit > mu0 + 15:
                print(f"Skipping N={N}: mu_fit = {mu_fit:.2f} exceeds mu0 + 15 (mu0 = {mu0}")
                continue
                
            # Evaluate the fit curve
            y_model = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
            
            # Check if the last point in the model is <=1% of A
            tail_val = y_model[-1]
            target = target_threshold * A_fit
            diff = abs(tail_val - target)
            print(f"N={N}: A = {A_fit:.2f}, mu = {mu_fit:.2f}, tail = {tail_val:.4f}, diff = {diff:.6f}")
            
            if diff < best_diff:
                best_diff = diff
                best_fit = (A_fit, mu_fit, sigma)
                best_N = N
                
        except RuntimeError:
            print(f"Fit failed at N={N}")
            
    if best_fit is not None:
        A_best, mu_best, sigma_best = best_fit
        print(f"\nBest fit found: A = {A_best:.2f}, mu = {mu_best:.2f}, sigma = {sigma_best:.2f}, tail ~ {0.01*A_best:.4f}\nN used: {best_N}")
        return best_N, A_best, mu_best, sigma_best, B
    else:
        print(f"No acceptable fit found within max points = {max_points}.")
        return None, None, None, sigma, B

def replace_with_gaussian_fixed_sigma(smoothed_trace, time_stamp, sigma, N=20):
    t_fit = time_stamp[:N]
    y_fit = smoothed_trace[:N]

    # Rough guess: set A from max, mu just outside range, small sigma
    A0 = np.nanmax(smoothed_trace)
    mu0 = time_stamp[np.argmax(smoothed_trace)]  # Peak is beyond the first 20
    B = smoothed_trace[0]

    try:
        # Fit A and mu, with fixed B and sigma
        popt, _ = curve_fit(
            lambda t, A, mu: gaussian_fixed_B_sigma(t, A, mu, B, sigma),
            t_fit,
            y_fit,
            p0=[A0, mu0],
            bounds=([0, time_stamp[0]], [np.inf, time_stamp[-1]])  # Optional bounds first set are lower bounds for A and mu, respectively, second set are for upper bounds, respectively
            )
        A_fit, mu_fit = popt

        y_model = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
        new_trace = smoothed_trace.copy()
        new_trace[:N] = y_fit
        return new_trace
    except RuntimeError:
        print("Gaussian fit failed for leading edge")
        return smoothed_trace    
    
def fit_leading_edge_variable_offset(scat_trace, med_beam_profile, time_stamp):
    def loss_func_slope_weighted(params, t, y, sigma):
        A, mu, B = params
        model = B + A * np.exp(-((t - mu) ** 2) / (2 * sigma ** 2))
        slope_weight = np.abs(np.gradient(y, t))
        return np.sum(slope_weight * (model - y)**2)
    
    # Here I optimize based on total error between scattering trace and gaussian profile based on the scattering trace for the first N values up to 20% of the max scattering value.
    start_threshold = 0.5 # Instead of considering the whole left tail of the scattering shape, start when the scattering values are X% of the max.
    end_threshold = 0.9
    # First step is to calculate width of med_beam_profile
    sigma = compute_sigma_weighted(time_stamp, med_beam_profile)
    
    A0 = np.nanmax(scat_trace) # Initialize guess as the max of the scattering trace
    mu0_index = np.nanargmax(scat_trace)
    mu0 = time_stamp[mu0_index] 
    
    print(f"Initial guess: A0 = {A0:.2f}, mu0 = {mu0:.2f}")
    
    # Create a mask for values between 5% and 20% of max, **AND** before the peak
    trace_before_peak = scat_trace[:mu0_index]
    time_before_peak = time_stamp[:mu0_index]
    
    # Define leading edge cutoff
    leading_edge_mask = (trace_before_peak >= A0 * start_threshold) & (trace_before_peak <= A0 * end_threshold)
        
    t_fit = time_before_peak[leading_edge_mask]
    y_fit = trace_before_peak[leading_edge_mask]
    B0 = y_fit[0]
    
    print(f"Considering {len(t_fit)} values for gaussian fit.\nTimes: {t_fit}\nScat values: {y_fit}")
    
    try:
       # Fit A and mu, with fixed B and sigma
        result = minimize(
            loss_func_slope_weighted,
            x0=[A0, mu0, B0],
            args=(t_fit, y_fit, sigma),
            bounds=[(A0 * 0.3, A0 * 2), (time_stamp[0], mu0 + 5), (-A0*0.3, A0*0.3)]
            )
        
        if not result.success:
            print("Optimization failed:", result.message)
            return None, None, None

        A_fit, mu_fit, B =  result.x
        gaussian_over_masked_period = gaussian_fixed_B_sigma(t_fit, A_fit, mu_fit, B, sigma)
        gaussian_fitted_to_leading_edge = gaussian_fixed_B_sigma(time_stamp, A_fit, mu_fit, B, sigma)
        print(f"A_fit = {A_fit}\nMu_fit = {mu_fit}\nSigma = {sigma}")
        
        plot_info = {
            'Full_scat_trace': {'x_vals': time_stamp, 'y_vals': scat_trace},
            'Gaussian_over_masked_period': {'x_vals': t_fit, 'y_vals': gaussian_over_masked_period},
            'Gaussian_fitted_to_leading_edge': {'x_vals': time_stamp, 'y_vals': gaussian_fitted_to_leading_edge}
            }
        
        plot_gaussian_fits(plot_info)
        
        return A_fit, mu_fit, gaussian_fitted_to_leading_edge
            
    except Exception as e:
        print(f"Fitting failed: {e}")
        return None, None, None