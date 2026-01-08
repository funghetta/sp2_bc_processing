# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 12:10:49 2025

@author: eedward5

Main call script to work on LEO fitting practice.
In this script I will:
    1. Practice LEO fitting with PSLs and make sure that I can get the same 
    scattering profile from the leading edge fit as the actual scattering profile.
    
    2. Practice LEO fitting with fullerene soot of a known size to make sure that I 
    get back the same size that I know it was.
    
    3. Write a script that gets the split to scattering point average for the nearest 20 (10 before, 10 after) 
    purely scattering particles when performing LEO fitting for ambient data.
"""
import pandas as pd
import ZG_Leo_fitting_known_species_sizes_split2center_stats as leo

# %% This is for estimating size of particle using laser to scattering relationships.
hdf_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250909.h5"
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Particle Traces and Scattering Cross Section'
specific_particle_indices = None
n_rand_particles = 5
particle_type = 'PSL'
int_extend = 10
start_idx = 5
hypo_scat_ranges = {
    'start_idx': start_idx,
    'Split': {'range_1': (start_idx, 10), 'range_2': (start_idx,30)},
    'Scat': {'range_1': (start_idx, 20), 'range_2': (start_idx,30)},
    }

scat_coeffs = {
    'ch0': 219269.9,
    'ch4': 24055.84
    }

scat_table_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Check_Igor_Calculations_of_BC_mass_diameter.xlsx"
sheet_name = 'Table for Scat OptDiam'
scat_optdiam_df = pd.read_excel(scat_table_excel_filepath, sheet_name=sheet_name)

leo.leo_fit_psl_fs_aquadag_practice(hdf_file, png_save_folder, hypo_scat_ranges,
                                    scat_coeffs, scat_optdiam_df, 
                                    specific_particle_indices = specific_particle_indices, 
                                    n_rand_particles = n_rand_particles, particle_type=particle_type,
                                    int_extend=int_extend)

# %% Need to work on calibration info for split detector.