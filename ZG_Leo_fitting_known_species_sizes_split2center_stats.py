# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 12:13:30 2025

@author: eedward5

Functions to work on LEO fitting practice.
With these functions, I will:
    1. Practice LEO fitting with PSLs and make sure that I can get the same 
    scattering profile from the leading edge fit as the actual scattering profile.
    
    2. Practice LEO fitting with fullerene soot of a known size to make sure that I 
    get back the same size that I know it was.
    
    3. Write a script that gets the split to scattering point average for the nearest 20 (10 before, 10 after) 
    purely scattering particles when performing LEO fitting for ambient data.
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit
import h5py
import re
import warnings

import ZD_Classification_recalculate_scat_BC_size_mass_distributions_combine_nc_file as distr
import W0_Calculating_laser_beam_intensity_profiles as laser
import W0_Scattering_cross_section_calculations_plotting as cross_section

def psl_ref_index_real(wavelength_um):
    # From Ma et al. (2003): (Could also use Galpin et al. (2017)) 
    # Wavelength must be in microns!
    A = 1.5725
    B = 0.003108
    C = 0.00034779
    real_RI = A + B/(wavelength_um**2) + C/(wavelength_um**4)
    
    return real_RI

def gaussian_with_offset(x, amplitude, peakpos, width, base):
    # Define a Gaussian with a base offset
    return amplitude * np.exp(-0.5 * ((x - peakpos) / width) ** 2) + base

def fit_gaussian_profile(traces_norm):
    # Fit the normalized median trace
    x = np.linspace(0,99,100)
    n_traces = traces_norm.shape[0]
    coefs = np.full((n_traces, 4), np.nan)
    fitted_profiles = np.full_like(traces_norm, np.nan)
    residuals = np.full_like(traces_norm, np.nan)
    r_squared = np.full(n_traces, np.nan)
    
    for i in range(n_traces):
        y = traces_norm[i, :]
        # Initial guess: amplitude=1, peakpos at max y or mu, width=10, base=0
        initial_guess = [1, x[np.argmax(y)], 10, 0]
    
        try:
            popt, _ = curve_fit(gaussian_with_offset, x, y, p0=initial_guess)
            fitted_profiles[i] = gaussian_with_offset(x, *popt) # compute fitted curve
            res = y - fitted_profiles[i]            
            # Compute R²
            ss_res = np.sum(res**2)
            ss_tot = np.sum((y - np.mean(y))**2)
            r_squared[i] = 1 - (ss_res / ss_tot) 
            
            coefs[i] = popt
            residuals[i] = res
            
        except RuntimeError:
            continue

    return coefs, fitted_profiles, residuals, r_squared  # popt will have [amplitude, peakpos, width, base]

def leo_fit_psl_fs_aquadag_practice(hdf_file, png_save_folder, 
                                    hypo_scat_ranges, scat_coeffs,
                                    scat_optdiam_df, 
                                    specific_particle_indices = None, 
                                    n_rand_particles = 1 , particle_type = 'PSL', 
                                    int_extend=10): 
    hg_lg_scat_incand_sum = 1 | 2 | 4 | 8
    match = re.search(r'(\d{8})', hdf_file)
    date_str = match.group(1) if match else None
    print(f'Date string for this hdf file is {date_str}')
    
    png_save_folder_particle_type = os.path.join(png_save_folder, date_str, particle_type)
    os.makedirs(png_save_folder_particle_type, exist_ok=True)
    
    if particle_type == 'PSL':
        wavelength = 1.064 # in microns
        real_ri = psl_ref_index_real(wavelength)
        imag_ri = 0

    elif particle_type == 'Fullerene soot':
        real_ri = 2.49
        imag_ri = 1.49

    elif particle_type == 'Aquadag':
        real_ri = 3
        imag_ri = 2
    else:
        raise ValueError('Do not recognize that particle type.')
        real_ri = 1.5 
        imag_ri = 0
    
    ri = real_ri - 1.0j * imag_ri
    print(f'Using {ri:.2f} for refractive index')
    
    with h5py.File(hdf_file, 'r+') as hdf:
        part_types = hdf['Particle type'][:].astype(str)
        incand_scat_mask = hdf['Incand_Scat_Mask_1True'][:].astype(bool)
        purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:].astype(bool)
        classification_higher_threshold = hdf['Classification_Higher_Threshold'][:]
        all_hg_lg_scat_incand_mask = (classification_higher_threshold == hg_lg_scat_incand_sum)
        if particle_type == 'PSL':
            part_mask = (
                (part_types == particle_type) &
                (purely_scat_mask == 1)
                )
        elif particle_type == 'Fullerene soot' or particle_type == 'Aquadag':
            part_mask = (
                (part_types == particle_type) &
                (incand_scat_mask == 1) &
                (all_hg_lg_scat_incand_mask)
                )
        
        part_idcs = np.where(part_mask)[0]
        
        if specific_particle_indices is None:
            rand_idx_this_type = np.random.randint(low=20, high=len(part_idcs), size=n_rand_particles) # Starting at 20 so I can get purely scattering particles before the first index of whatever particle type I'm interested in.
            sel_indices = np.atleast_1d(part_idcs[rand_idx_this_type])
        else:
            sel_indices = np.atleast_1d(specific_particle_indices)
        
        for particle_index in sel_indices:
            print(f'Particle index: {particle_index}')
            neighbor_purely_scat_dict = neighbor_purely_scat_raw_gaussian_info(hdf, particle_index, int_extend)
            particle_of_interest_dict, hypo_scat_ranges = particle_of_interest_info(hdf, particle_index, neighbor_purely_scat_dict, hypo_scat_ranges, scat_coeffs, scat_optdiam_df)
            scat_cross_sect_dict = scat_cross_section_info(hdf, particle_index, ri, neighbor_purely_scat_dict, particle_of_interest_dict)
            plot_neighboring_particle_of_interest_info(png_save_folder_particle_type, neighbor_purely_scat_dict, particle_of_interest_dict, scat_cross_sect_dict, particle_type, particle_index, date_str)
            
def neighbor_purely_scat_raw_gaussian_info(hdf, particle_index, int_extend, trace_for_leo = 'Split'):  
    scat_higher_threshold_sum = 1 | 4
    neighbor_purely_scat_dict = {
        'Scat_data_normalized_no_offset': {},
        'Gaussian_scat_data': {}, 'Shifted_gaussian_scat_data': {},
        'Split2Center sigma stats': {},
        'Laser profile': {}
               }  
    print(f'NEIGHBOR PURELY SCATTERING: {particle_index}')
    purely_scat_mask = hdf['Purely_Scat_Mask_1True'][:]
    classification_higher_threshold = hdf['Classification_Higher_Threshold'][:]
    both_hg_lg_scat_mask = (classification_higher_threshold == scat_higher_threshold_sum)
    final_scat_mask = (purely_scat_mask & both_hg_lg_scat_mask)
    purely_scat_ind = np.where(final_scat_mask)[0]
    before = purely_scat_ind[purely_scat_ind < particle_index][-int_extend:]
    after = purely_scat_ind[purely_scat_ind > particle_index][:int_extend]
    rows = np.concatenate([before, after])                    
        
    for scat_ch, split_ch in zip(['ch0','ch4'], ['ch3','ch7']):
        print(f'{scat_ch}, {split_ch}')
        neighbor_purely_scat_dict['Shifted_gaussian_scat_data'][scat_ch] = {}
        neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch] = {}
        neighbor_purely_scat_dict['Laser profile'][scat_ch] = {}

        # Need to determine split point of particle of interest:
        split_pt_particle = hdf[f'PkSplitPos_{split_ch}'][:][particle_index]
        
        raw_scat_data = hdf[f'Data_{scat_ch}'][:][rows]
        scat_offsets = hdf[f'Base_{scat_ch}'][:][rows]
        
        scat_pkhts = hdf[f'PkHt_{scat_ch}'][:][rows]
        scat_pk_pos = hdf[f'PkPos_{scat_ch}'][:][rows] 
        split_pos = hdf[f'PkSplitPos_{split_ch}'][:][rows]
        
        scat_data_no_offset = raw_scat_data - scat_offsets[:, np.newaxis]        
        scat_data_normalized_no_offset = scat_data_no_offset / scat_pkhts[:, np.newaxis]
        
        split2center_vals = scat_pk_pos - split_pos
        coefs, scat_fitted_gaussians, _, r_squared_vals  = fit_gaussian_profile(scat_data_normalized_no_offset)  
        
        neighbor_purely_scat_dict['Scat_data_normalized_no_offset'][scat_ch] = scat_data_normalized_no_offset
        neighbor_purely_scat_dict['Gaussian_scat_data'][scat_ch] = scat_fitted_gaussians
        
        gaussian_pk_locs = np.argmax(scat_fitted_gaussians, axis=1)
        sigma_vals = coefs[:,2]
        avg_sigma, med_sigma = np.nanmean(sigma_vals), np.nanmedian(sigma_vals)
        avg_split2center = int(round(np.nanmean(split2center_vals)))
        med_split2center = int(round(np.nanmedian(split2center_vals)))
        x = np.linspace(0,99,100)
        
        for stat, s2c, sigma in zip(['avg','med'],[avg_split2center, med_split2center],[avg_sigma, med_sigma]):
            mu = int(round(split_pt_particle + s2c))            
            laser_y = np.exp(-0.5 * ((x-mu) / sigma) ** 2)
            neighbor_purely_scat_dict['Laser profile'][scat_ch][stat] = laser_y
            
            shifts = gaussian_pk_locs - mu
            scat_shifted_fitted_gaussians = np.full_like(scat_fitted_gaussians, np.nan)
            
            for i, (shift, trace) in enumerate(zip(shifts, scat_fitted_gaussians)):
                scat_shifted_fitted_gaussians[i,:] = laser.shift_trace(trace, shift)
            
            neighbor_purely_scat_dict['Shifted_gaussian_scat_data'][scat_ch][stat] = scat_shifted_fitted_gaussians 
            neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat] = {
                'sigma': sigma,
                's2c': s2c,
                'mu': mu
                }
    print(f'Returning NEIGHBOR dict: {particle_index}')
    
    return neighbor_purely_scat_dict

def particle_of_interest_info(hdf, particle_index, neighbor_purely_scat_dict, 
                              hypo_scat_ranges, scat_coeffs, scat_optdiam_df):
    start_idx = hypo_scat_ranges['start_idx']
    particle_of_interest_dict = {
        'BHBL_BCdiam_nm': [],
        'SHSL_Optdiam_nm': [],
        'Scat_trace_no_offset': {},
        'Incand_trace_no_offset': {},
        'Split_trace': {},
        'Split_point': {},
        'Hypothetical_Split': {},
        'Hypothetical_Scat': {}
        }
    
    print(f'PARTICLE OF INTEREST: {particle_index}')
    
    particle_of_interest_dict['BHBL_BCdiam_nm'] = hdf['BHBL_BCdiam_nm'][:][particle_index]
    particle_of_interest_dict['SHSL_Optdiam_nm'] = hdf['SHSL_OptDiam_nm'][:][particle_index]
    
    for scat_ch, split_ch, incand_ch in zip(['ch0','ch4'], ['ch3','ch7'], ['ch1','ch5']):
        print(f'{scat_ch}, {split_ch}, {incand_ch}')
        scat_coef = scat_coeffs[scat_ch]
        particle_of_interest_dict[f'Hypothetical_Split'][scat_ch] = {}
        particle_of_interest_dict[f'Hypothetical_Scat'][scat_ch] = {}
        raw_scat_data = hdf[f'Data_{scat_ch}'][:][particle_index]
        raw_split_data = hdf[f'Data_{split_ch}'][:][particle_index]
        if split_ch == 'ch7':
            raw_split_data = -raw_split_data # invert data
        raw_incand_data = hdf[f'Data_{incand_ch}'][:][particle_index]
        
        scat_offset = hdf[f'Base_{scat_ch}'][:][particle_index]
        incand_offset = hdf[f'Base_{incand_ch}'][:][particle_index]
        
        split_pt_particle = hdf[f'PkSplitPos_{split_ch}'][:][particle_index]
        
        offset_flag = True
        
        if np.isnan(scat_offset):
            warnings.warn('Scat offset is NaN, cannot use this particle.', UserWarning)
            scat_data_no_offset = np.full(len(raw_scat_data),np.nan)
        else:
            scat_data_no_offset = raw_scat_data - scat_offset
        
        if np.isnan(incand_offset):
            warnings.warn('Incand offset is NaN, cannot use this particle.', UserWarning)
            incand_data_no_offset = np.full(len(raw_incand_data), np.nan)
        else:
            incand_data_no_offset = raw_incand_data - incand_offset                
        
        particle_of_interest_dict['Scat_trace_no_offset'][scat_ch] = scat_data_no_offset
        particle_of_interest_dict['Incand_trace_no_offset'][incand_ch] = incand_data_no_offset
        particle_of_interest_dict['Split_trace'][split_ch] = raw_split_data
        particle_of_interest_dict['Split_point'][split_ch] = int(split_pt_particle)
        
        for type_fit in ['Split','Scat']:
            print(f'Fitting using {type_fit}')
            if type_fit == 'Split':
                range_0 = (start_idx, int(split_pt_particle+1)/2)
                trace_for_leo = raw_split_data
            elif type_fit == 'Scat': 
                range_0 = (start_idx, int(split_pt_particle+1))
                trace_for_leo = scat_data_no_offset
                
            hypo_scat_ranges[type_fit]['range_0'] = range_0
            
            # Gather all ranges for this type:
            fit_ranges = {
                'range_0': range_0,
                'range_1': hypo_scat_ranges[type_fit]['range_1'],
                'range_2': hypo_scat_ranges[type_fit]['range_2']
                } 
            
            for label, range_x in fit_ranges.items(): 
                print(f'{label}')                 
                for stat in ['avg','med']:
                    print(f'{stat}')
                    if stat == 'avg':
                        particle_of_interest_dict[f'Hypothetical_{type_fit}'][scat_ch][label] = {}
                    
                    sigma = neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat]['sigma']
                    mu = neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat]['mu']
                                    
                    A_fit, hypothetical_scat_seg, hypothetical_scat_full = fit_leading_edge_prioritize_trace_alignment(
                        trace_for_leo, sigma, mu, range_x
                    )
                    
                    if np.all(np.isnan(hypothetical_scat_full)):
                        print(f'Warning: hypothetical scat fit is all NaN for particle {particle_index}, {scat_ch}, {type_fit}, {label}, {stat}')
                        
                    try:
                        hypo_pk_ht = np.nanmax(hypothetical_scat_full)
                        hypo_log_pkht = np.log10(hypo_pk_ht/scat_coef)
                        hypo_opt_diam = distr.local_interp(
                            hypo_log_pkht, 
                            scat_optdiam_df['Log_PkHt_div_CalCoef'].to_numpy(),
                            scat_optdiam_df['Diameter_nm'].to_numpy()
                        )
                    except Exception as e:
                        print(f'Particle index: {particle_index}\nScat_ch: {scat_ch}\nStat: {stat}')
                        print('Could not apply scattering calibration coefs due to: {e}')
                        print(f'Here is hypo_scat_trace: {hypothetical_scat_full}')
                        print(f'Setting hypo_opt_diam to NaN.')
                        hypo_opt_diam = np.nan
                    
                    particle_of_interest_dict[f'Hypothetical_{type_fit}'][scat_ch][label][stat] = {
                            'range_x': range_x,
                            'A_fit': A_fit,
                            'Fit_seg': hypothetical_scat_seg,
                            'Fit_full': hypothetical_scat_full,
                            'Diam from pkht nm': hypo_opt_diam
                        }
    print(f'Returning PARTICLE OF INTEREST dict: {particle_index}')
                
    return particle_of_interest_dict, hypo_scat_ranges

def scat_cross_section_info(hdf, particle_index, ri, neighbor_purely_scat_dict, 
                            particle_of_interest_dict):
    scat_cross_sect_dict = {
        'DMA diam nm': [],
        'Raw cross sect': {},
        'Diam from raw cross sect nm': {},
        'Hypothetical_Split': {},
        'Hypothetical_Scat': {}        
        }
    wavelength = 1064
    max_cs = 1e6
    print(f'SCATTERING CROSS SECTION: {particle_index}')
    
    if 'DMA diameter nm' in hdf:
        dma_diam_nm = hdf['DMA diameter nm'][:][particle_index]
    else:
        dma_diam_nm = None
    scat_cross_sect_dict['DMA diam nm'] = dma_diam_nm
        
    for scat_ch in ['ch0','ch4']:
        print(f'{scat_ch}')
        scat_cross_sect_dict['Raw cross sect'][scat_ch] = {}
        scat_cross_sect_dict['Diam from raw cross sect nm'][scat_ch] = {}
        scat_cross_sect_dict['Hypothetical_Split'][scat_ch] = {}
        scat_cross_sect_dict['Hypothetical_Scat'][scat_ch] = {}
        
        poi_scat_trace_no_offset = particle_of_interest_dict['Scat_trace_no_offset'][scat_ch]      
        
        for stat in ['avg','med']:
            print(f'{stat}')
            laser_y = neighbor_purely_scat_dict['Laser profile'][scat_ch][stat]
            max_laser_y = np.nanmax(laser_y)
            
            raw_scat_cross_sect = poi_scat_trace_no_offset/laser_y * max_laser_y 
            raw_cs_diam_nm = np.full(len(raw_scat_cross_sect), np.nan)
            
            for i, cs in enumerate(raw_scat_cross_sect):
                if cs > max_cs:
                    print(f'cs {cs:.0f} > 1e6 at {i}')
                    continue
                if cs <= 0:
                    print(f'cs {cs:.0f} <= 0 at {i}')
                    continue
                try:
                    diam_nm, _ = cross_section.find_r_given_scat_cross_sect(cs, wavelength, ri, d_guess=dma_diam_nm)
                    raw_cs_diam_nm[i] = diam_nm
                except Exception as e:
                    print(f'Fitting diam from cross section failed at index {i} due to {e}')
                    print(f'Cross section at failure: {cs}')
                    continue
                
            scat_cross_sect_dict['Raw cross sect'][scat_ch][stat] = raw_scat_cross_sect
            scat_cross_sect_dict['Diam from raw cross sect nm'][scat_ch][stat] = raw_cs_diam_nm
            
            for type_fit in ['Hypothetical_Split','Hypothetical_Scat']:
                print(f'{scat_ch}, {stat}, {type_fit}')
                hypo_type_dict = particle_of_interest_dict[type_fit][scat_ch]
                for label, dict_info in hypo_type_dict.items():
                    if stat == 'avg':
                        scat_cross_sect_dict[type_fit][scat_ch][label] = {}
                    
                    hypo_scat_trace = hypo_type_dict[label][stat]['Fit_full']
                    
                    try:                        
                        hypo_cross_sect = hypo_scat_trace/laser_y * max_laser_y
                    except Exception as e:
                        print(f'Particle index: {particle_index}\nScat_ch: {scat_ch}\nStat: {stat}')
                        print('Could not divide the hypothetical scattering fit by laser_y due to: {e}')
                        print(f'Here is hypo_scat_trace: {hypo_scat_trace}')
                        print(f'Filling hypo_scross_sect with nan of size {len(hypo_scat_trace)}.')
                        hypo_cross_sect = np.full(len(hypo_scat_trace), np.nan)
                    
                    cs_diam_nm = np.full(len(raw_scat_cross_sect), np.nan)
                    
                    for i, cs in enumerate(hypo_cross_sect):
                        if cs > max_cs:
                            print(f'cs {cs:.0f} > 1e6 at {i}')
                            continue
                        if cs <= 0:
                            print(f'cs {cs:.0f} <= 0 at {i}')
                            continue
                        try:
                            diam_nm, _ = cross_section.find_r_given_scat_cross_sect(cs, wavelength, ri, d_guess=dma_diam_nm)
                            cs_diam_nm[i] = diam_nm
                        except Exception as e:
                            print(f'Fitting diam from cross section failed at index {i} due to {e}')
                            print(f'Cross section at failure: {cs}')
                            continue
                        
                    scat_cross_sect_dict[type_fit][scat_ch][label][stat] = {
                        'Cross sect': hypo_cross_sect,
                        'Diam from cross sect nm': cs_diam_nm,
                        }
    print(f'Returning SCATTERING CROSS SECTION dict: {particle_index}')

    return scat_cross_sect_dict            
            
def fit_leading_edge_prioritize_trace_alignment(scat_data_no_offset, sigma, mu, range_x):
    B = 0
    x = np.linspace(0,99,100)


    if not np.isfinite(sigma) or sigma <= 0:
        print("Warning: Invalid sigma from beam profile.")
        print(f'Scat trace: {scat_data_no_offset}')
        print(f'Returning NaNs for A_fit, gaussian_over_LEO, full fitted gaussian')
        return np.nan, np.full(len(scat_data_no_offset), np.nan), np.full(len(scat_data_no_offset), np.nan)

    A0 = 2* np.nanmax(scat_data_no_offset)
    if not np.isfinite(A0) or A0 <= 0:
        print("Warning: Invalid A0 (max of scattering trace).")
        print(f'Scat trace: {scat_data_no_offset}')
        print(f'Returning NaNs for A_fit, gaussian_over_LEO, full fitted gaussian')
        return np.nan, np.full(len(scat_data_no_offset), np.nan), np.full(len(scat_data_no_offset), np.nan)


    y_fit = scat_data_no_offset[int(range_x[0]):int(range_x[1])] # Can come back if I'm going to restrict the range more.
    x_fit = x[int(range_x[0]):int(range_x[1])]

    if len(x_fit) < 4:
        print("Not enough points for fitting (need at least 4). Skipping.")
        print(f'x_fit: {x_fit}')
        print(f'Scat trace: {scat_data_no_offset}')
        print(f'Returning NaNs for A_fit, gaussian over LEO, full fitted gaussian')
        return np.nan, np.full(len(scat_data_no_offset), np.nan), np.full(len(scat_data_no_offset), np.nan)

    try:
        popt, _ = curve_fit(
                lambda x_seg, A: A * np.exp(-(x_seg - mu)**2 / (2 * sigma**2)) + B,
                x_fit,
                y_fit,
                p0=[A0],
                bounds=([A0 * 0.3], [np.inf])
            )
        A_fit = popt
        A_fit = float(A_fit)

        gaussian_over_masked_period = cross_section.gaussian_fixed_B_sigma(x_fit, A_fit, mu, B, sigma)
        full_gaussian_fitted_to_leading_edge = cross_section.gaussian_fixed_B_sigma(x, A_fit, mu, B, sigma)
        
        print('Successful LEO fit, returning A_fit, gaussian over LEO, and full fitted gaussian')

        return A_fit, gaussian_over_masked_period, full_gaussian_fitted_to_leading_edge

    except Exception as e:
        print(f"Fitting failed: {e}")
        print(f'Returning NaNs for A_fit, gaussian_over_LEO, full fitted gaussian')
        return np.nan, np.full(len(scat_data_no_offset), np.nan), np.full(len(scat_data_no_offset), np.nan)          
        
def plot_neighboring_particle_of_interest_info(png_save_folder_particle_type, neighbor_purely_scat_dict, 
                                               particle_of_interest_dict, scat_cross_sect_dict, 
                                               particle_type, particle_index, date_str):
    print(f'PLOTTING PARTICLE of INTEREST: {particle_index}')
    x = np.linspace(0,99,100)
    fig = plt.figure(figsize=(18,10))
    gs = plt.GridSpec(6,4, figure=fig, wspace=0.3, hspace=0.25)
    fig.suptitle(f'{particle_type} particle {particle_index} on {date_str}', fontsize=20, fontweight='bold')
    png_name = f'{particle_type}_{particle_index}.png'
    full_png_filepath = os.path.join(png_save_folder_particle_type, png_name)
    fs = 6
    
    pairs = [('ch0','ch1','ch3','HG',0),('ch4','ch5','ch7','LG',2)]
    
    dma_diam_nm = scat_cross_sect_dict['DMA diam nm']
    BHBL_BCdiam_nm = particle_of_interest_dict['BHBL_BCdiam_nm']
    SHSL_Optdiam_nm = particle_of_interest_dict['SHSL_Optdiam_nm']
    
    for pair_i, (scat_ch, incand_ch, split_ch, gain, col_start) in enumerate(pairs):
        # For the first row
        raw_purely_scat_traces = neighbor_purely_scat_dict['Scat_data_normalized_no_offset'][scat_ch]
        gaussian_scat_traces = neighbor_purely_scat_dict['Gaussian_scat_data'][scat_ch]
        
        # Get particle of interest information (POI)
        poi_scat_trace_no_offset = particle_of_interest_dict['Scat_trace_no_offset'][scat_ch]
        poi_incand_trace_no_offset = particle_of_interest_dict['Incand_trace_no_offset'][incand_ch]
        poi_split_trace = particle_of_interest_dict['Split_trace'][split_ch]
        
        for j, stat in enumerate(['avg','med']):
            col = col_start + j
            laser_y = neighbor_purely_scat_dict['Laser profile'][scat_ch][stat]
            sigma = neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat]['sigma']
            s2c = neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat]['s2c']
            mu = neighbor_purely_scat_dict['Split2Center sigma stats'][scat_ch][stat]['mu']
            
            raw_scat_cross_sect = scat_cross_sect_dict['Raw cross sect'][scat_ch][stat]
            raw_cs_diam_nm = scat_cross_sect_dict['Diam from raw cross sect nm'][scat_ch][stat]

            
            gaussian_scat_traces_aligned = neighbor_purely_scat_dict['Shifted_gaussian_scat_data'][scat_ch][stat]
        
            ax = fig.add_subplot(gs[0, col])
            ax.plot(x, raw_purely_scat_traces[0], color='k', lw=0.5, label='Raw scat')
            ax.plot(x, raw_purely_scat_traces[1:].T, color='k', lw=0.5)
            ax.plot(x, gaussian_scat_traces[0], color='b', lw=0.5, label='Gaussian scat')
            ax.plot(x, gaussian_scat_traces[1:].T, color='b', lw=0.5)
            ax.plot(x, gaussian_scat_traces_aligned[0], color='r', lw = 1, label = 'Gaussian aligned')
            ax.plot(x, gaussian_scat_traces_aligned[1:].T, color='r', lw = 1)
            ax.set_title(f"{gain} {stat}")
            if col == 0:
                ax.legend(fontsize=fs)
            
            ax2 = fig.add_subplot(gs[1, col], sharex=ax)
            ax2.plot(x, laser_y, color='r', lw=1, label='Laser intensity')
            ax2.text(0.01,0.99,f'Sigma: {sigma:.1f}\nSplit2Center: {s2c:.0f}\nMu: {mu:.0f}',
                     ha='left', va='top', transform=ax2.transAxes)
            if col == 0:
                ax2.legend(fontsize=fs)
            
            hypo_dict = particle_of_interest_dict['Hypothetical_Split'][scat_ch]
            ax3 = fig.add_subplot(gs[2, col], sharex=ax)
            ax3.plot(x,poi_incand_trace_no_offset, color='k', lw=2, label='Incand')
            ax3.plot(x, poi_split_trace, color='g', lw=2, label='Split')
            ax3.text(0.01,0.01,f'BHBL diam: {BHBL_BCdiam_nm:.0f}', ha='left', va='bottom',
                     transform=ax3.transAxes)
            
            max_y = 1.2 * np.nanmax([np.nanmax(poi_incand_trace_no_offset), np.nanmax(poi_split_trace)])
            
            for label, color in zip(['range_0','range_1','range_2'],['green','orange','purple']):
                range_x = hypo_dict[label][stat]['range_x']
                opt_diam = hypo_dict[label][stat]['Diam from pkht nm']
                legend_label = f'Scat fit {range_x[0]}-{range_x[1]}: {opt_diam:.0f}'
                fit_full = hypo_dict[label][stat]['Fit_full']
                ax3.plot(x,fit_full, color=color, lw=1, label=legend_label)
            ax3.set_ylim(-max_y,max_y)
            ax3.legend(fontsize=fs, ncols=1,loc='lower right')
            
            cs_dict = scat_cross_sect_dict['Hypothetical_Split'][scat_ch]
            ax4 = fig.add_subplot(gs[3, col], sharex=ax)
            for label, color in zip(['range_0','range_1','range_2'],['green','orange','purple']):
                range_x = hypo_dict[label][stat]['range_x']
                diam = cs_dict[label][stat]['Diam from cross sect nm']
                legend_label = f'Split CS diam {range_x[0]:d}-{int(range_x[1]):d}: {diam[49]:.0f}'
                ax4.plot(x, diam, color=color, lw=1, label=legend_label)
            ax4.legend(fontsize=fs)  
            lower_y = 0
            upper_y = 700
            ax4.set_ylim(lower_y, upper_y)
            
            hypo_dict = particle_of_interest_dict['Hypothetical_Scat'][scat_ch]
            ax5 = fig.add_subplot(gs[4, col], sharex=ax)
            ax5.plot(x, poi_scat_trace_no_offset, color='b', lw=2, label='Scat')
            ax5.text(0.01,0.99,f'SHSL diam: {SHSL_Optdiam_nm:.1f}', ha='left', va='top',
                     transform=ax5.transAxes)
            
            for label, color in zip(['range_0','range_1','range_2'],['green','orange','purple']):
                range_x = hypo_dict[label][stat]['range_x']
                opt_diam = hypo_dict[label][stat]['Diam from pkht nm']
                legend_label = f'Scat fit {range_x[0]:d}-{int(range_x[1]):d}: {opt_diam:.0f}'
                fit_full = hypo_dict[label][stat]['Fit_full']
                ax5.plot(x,fit_full, color=color, lw=1, label=legend_label) 
            ax5.legend(fontsize=fs, loc='lower right')
            
            cs_dict = scat_cross_sect_dict['Hypothetical_Scat'][scat_ch]
            ax6 = fig.add_subplot(gs[5, col], sharex=ax)
            ax6.plot(x,raw_cs_diam_nm, color='cyan', lw=1, label=f'Scat CS diam raw: {raw_cs_diam_nm[49]:.0f}')

            for label, color in zip(['range_0','range_1','range_2'],['green','orange','purple']):
                range_x = hypo_dict[label][stat]['range_x']
                diam = cs_dict[label][stat]['Diam from cross sect nm']
                legend_label = f'Scat CS diam {range_x[0]:d}-{int(range_x[1]):d}: {diam[49]:.0f}'
                ax6.plot(x, diam, color=color, lw=1, label=legend_label)
            ax6.legend(fontsize=fs)

            lower_y = 0
            upper_y = 700
            ax6.set_ylim(lower_y, upper_y)
            ax6.set_ylabel('Diam (nm)')
            ax6.text(0.01,0.99,f'DMA diam: {dma_diam_nm:.0f}',
                     ha='left', va='top', transform=ax6.transAxes)
            ax6.legend(fontsize=fs, loc='lower right')
    
    print(f'FINISHED PLOTTING: {particle_index}')
    plt.savefig(full_png_filepath, dpi=300)    