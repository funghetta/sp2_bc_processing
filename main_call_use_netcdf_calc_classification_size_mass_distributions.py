# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 11:47:14 2025

@author: eedward5

Main call functions for just dealing with .nc files from PySP2 processing.
"""
import os
import h5py
import numpy as np
import pandas as pd
import xarray as xr

import ZD_Classification_recalculate_scat_BC_size_mass_distributions_combine_nc_file as distr
import ZE_Scale_up_BC_number_mass_recalculate_distributions_modes as scale
import ZF_Changes_in_BC_mass_number_after_applying_detection_efficiency as mass_diff
# %%

settings_dict = {
    'ch0': # SCHG
        {
            'Lower': 330, 
            'Higher': 3000,
            'cal_coef': 219269.9, # See excel 'Check_Igor_Calculations_of_BC_mass_diameter.xlsx', Tab: SCHG, Cell: Z25
            'bit_position': 1,
            'diam_range': (180,480),
            'dNdlogDp_range': (0,300)
         },
    'ch1': # BBHG
        {
            'Lower': 40,
            'Higher': 900,
            'cal_coef': [9.3537e-2, 2.1278e-4, -5.7901e-9, 1.4547e-13, -1.0922e-18], # Based on calibration line fit in Excel 'Check_Igor_Calculations_of_BC_mass_diameter.xlsx', Tab: BBHG
            'bit_position': 2,
            'BC_density': 1.8e-6, # fg/nm3
            'diam_range': (65, 525),
            'dNdlogDp_range': (0,50),
            'dMdlogDp_range': (0,0.0001)
        },
    'ch4': # SCLG
        {
            'Lower': 33, 
            'Higher': 300, 
            'cal_coef': 24055.84, # See excel 'Check_Igor_Calculations_of_BC_mass_diameter.xlsx', Tab: SCLG, Cell: Y16
            'bit_position': 4,
            'diam_range': (180,480),
            'dNdlogDp_range': (0,300)
        },
    'ch5': # BBLG
        {
            'Lower': 20, 
            'Higher': 90,
            'cal_coef': [2.4657e-1, 1.3852e-3, 1.1129e-8, 1.2160e-22, -2.5849e-26], # Based on calibration line fit in Excel 'Check_Igor_Calculations_of_BC_mass_diameter.xlsx', Tab: BBLG
            'bit_position': 8,
            'BC_density': 1.8e-6, # fg/nm3
            'diam_range': (65,525),
            'dNdlogDp_range': (0,50),
            'dMdlogDp_range': (0,0.001)
        },
    'ch3': # SPHG
        {
            'Lower': 330, 
            'Higher': 3000,
            'bit_position': 16            
        },
    'ch7': # SPLG
        {
            'Lower': 33, 
            'Higher': 300,
            'bit_position': 32            
        }
    }

combined_channel_diam_ranges = {'bhbl': (65,525), 'shsl': (180,480)}
channel_plot_ranges = {
    'ch0': { # SCHG
            'raw_diam_range': (180,480),
            'dNdlogDp_range': (0,300),
            'lognorm_diam_range': (20,600)
         },
    'ch4': { # SCLG        
            'raw_diam_range': (180,480),
            'dNdlogDp_range': (0,300),
            'lognorm_diam_range': (20,600)            
        },
    'shsl': {
            'raw_diam_range': (180,480),
            'dNdlogDp_range': (0,300),
            'lognorm_diam_range': (20,600)
        },
    'ch1': { # BBHG
            'raw_diam_range': (65, 525),
            'dNdlogDp_range': (0,50),
            'dMdlogDp_range': (0,50),
            'lognorm_diam_range': (20,600)
        },

    'ch5': { # BBLG
            'raw_diam_range': (65,525),
            'dNdlogDp_range': (0,50),
            'dMdlogDp_range': (0,50),
            'lognorm_diam_range': (20,600)
        },
    'bhbl': {
            'raw_diam_range': (65,525),
            'dNdlogDp_range': (0,50),
            'dMdlogDp_range': (0,50),
            'lognorm_diam_range': (20,600)
        }
    }
saturation_pkht = 61000
scat_table_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Check_Igor_Calculations_of_BC_mass_diameter.xlsx"
sheet_name = 'Table for Scat OptDiam'
scat_optdiam_df = pd.read_excel(scat_table_excel_filepath, sheet_name=sheet_name)

# Add part to ignore takeoff and landing!
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
tkoff_land_excel_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
tkoff_land_info = pd.read_excel(tkoff_land_excel_path, sheet_name = 'P3_ARCSIX_RFs')

# %% Okay so making zarr files was not very fun and didn't work out. I'm switching to hdf.
netcdf_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Raw from SP2\SP2B Data\21360201'
hdf_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Raw from SP2\SP2B Data\21360201'
distr.convert_netcdf_to_hdf(netcdf_folder, hdf_folder)
# %% Add classification bit to netcdf files.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
distr.add_classification_saturation_valid_to_hdf_files(hdf_folder, settings_dict, saturation_pkht)
# %%
hk_folder = r'D:\ARCSIX\Data\HK files\HK Extension'
hdf_output_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
distr.add_sample_vol_ea_second_to_hk_STP_convert_hdf(hk_folder, hdf_output_folder)
# %% Quick function to calculate diam (and maybe mass if incandescent) given channel and peak height.
pkht = 56745
ch = 'ch0'
pkht = distr.quick_pkht_to_diam_mass(pkht, ch, settings_dict, scat_optdiam_df)
# %% Need to add BC mass and diam as well as optical diam.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
cal_coefs = { # in form [m, b] for y = mx + b
        "ch0": [88.603, -119.98], # for ch0 and ch4, take log10 of peak height and apply this. It's for AmmSO4 calibration.
        "ch4" : [95.719, -52.07],
        "ch1": [9.3537e-2, 2.1278e-4, -5.7901e-9, 1.4547e-13, -1.0922e-18],
        "ch5": [2.4657e-1, 1.3852e-3, 1.1129e-8, 1.2160e-22, -2.5849e-26]
        }

distr.calc_BC_diam_mass_opt_diam_CORRECT_calibration(hdf5_folder, cal_coefs)
# %% November 20, 2025
# Before adding new size and mass distributions (and then scaling them) I want to delete the old 
# variables so that I can just cleanly inspect the variables as I add them.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
n_particles = 5000
distr.delete_existing_distribution_datasets(hdf5_folder, n_particles)
# %% I need to fix the inlet flag in the Merge NC files. There are short sequences that are not real.
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\CVI Troubleshooting\Isokinetic_CVI_periods_Michael_second_fix_wCORRECTIONS.xlsx"
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\Before CVI Correction'
output_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
flag_name = 'InletFlag_LARGE'
corrected_flag_name = 'InletFlag_LARGE_ELECorrected'
distr.correct_cvi_iso_flag_short_sequences(excel_filepath, merge_nc_folder, output_nc_folder,
                                           flag_name=flag_name, 
                                           corrected_flag_name=corrected_flag_name)
# %% Need to add a particle-by-particle CVI/isokinetic inlet flag.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
distr.add_iso_cvi_flag_ea_particle(hdf5_folder, merge_nc_folder, target_files=target_files,
                                   exclude_files = exclude_files)

# %% Add other flight parameters for each particle
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
flight_varnames = ['AEabsDRY_470to660nm_ZIEMBA',
                    'Abs470_total_ZIEMBA',
                    'Abs532_total_ZIEMBA',
                    'Abs660_total_ZIEMBA',
                    'CO_ppm_DISKIN',
                    'GPS_Altitude_BENNETT',
                    'H2O_DLH_DISKIN',
                    'Latitude_BENNETT',
                    'Longitude_BENNETT',
                    'NH4_AMS_STP_ZIEMBA',
                    'NO3_AMS_STP_ZIEMBA',
                    'Org_AMS_STP_ZIEMBA',
                    'SO4_AMS_STP_ZIEMBA',
                    'Potential_Temp_BENNETT',
                    'RHw_DLH_DISKIN',
                    'SSA_amb_550nm_ZIEMBA',
                    'Static_Air_Temp_BENNETT',
                    'fRH550_RH20to80_ZIEMBA'
                    ]

distr.add_flight_variables_ea_particle(hdf5_folder, merge_nc_folder, 
                                       flight_varnames, 
                                       target_files=target_files,
                                   exclude_files = exclude_files)
# %% Get number of purely scattering and incandescent particles in the groups that we will use to calculate size and mass distributions.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
n_particles=5000
purely_scat_mask_name='Purely_Scat_Mask_1True'
valid_incand_mask_name='Valid_Incand_Mask_1True'
inlet_flag_name='InletFlag_SP2_particle'
time_name='TimeWave'
out_prefix=n_particles
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
min_incand = 2
distr.assign_particle_distributions(hdf5_folder,
                                    n_particles=n_particles,
                                    purely_scat_mask_name=purely_scat_mask_name,
                                    valid_incand_mask_name=valid_incand_mask_name,
                                    inlet_flag_name=inlet_flag_name,
                                    time_name=time_name,
                                    out_prefix=out_prefix,
                                    target_files=target_files,
                                    exclude_files=exclude_files,
                                    min_incand=min_incand
                                    )

# %% Run this but JUST to calclate BHBL size and mass and SHSL size
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
n_bins = 100
n_particles = 5000
type_for_n = 'Purely scattering'
target_files = None # ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
exclude_files = None # ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
just_calc_bhbl_shsl_diam_mass = True
distr.combine_hg_lg_size_mass_distr(hdf5_folder, hk_hdf_folder, settings_dict,
                                    combined_channel_diam_ranges, target_files = target_files, 
                                    exclude_files = exclude_files, n_bins=n_bins, 
                                    n_particles=n_particles, type_for_n = type_for_n,
                                    just_calc_bhbl_shsl_diam_mass=just_calc_bhbl_shsl_diam_mass)


# %% Remove data sets in hdf that I changed naming convention for.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
vars_to_remove = {'BCmass_distr_ngm3', 
                  'BCmass_fg_per_bin', 
                  'BCmass_lognorm_Dg',
                  'BCmass_lognorm_distr_ngm3',
                  'BCmass_lognorm_sigma_g',
                  'BCsize_N_per_bin',
                  'BCsize_distr_cm3',
                  'BCsize_lognorm_Dg',
                  'BCsize_lognorm_distr_cm3',
                  'BCsize_lognorm_sigma_g',
                  'distr_Time_Start_SPM',
                  'distr_Time_Stop_SPM',
                  'mass_modes_90_525',
                  'size_modes_90_525',
                  'Purely_scat_N_per_bin',
                  'Purely_scat_lognorm_size_Dg',
                  'Purely_scat_lognorm_size_distr_cm3',
                  'Purely_scat_lognorm_size_sigma_g',
                  'Purely_scat_size_distr_cm3'                  
                  }

channels = ['bhbl','shsl','ch0','ch1','ch4','ch5']

distr.remove_datasets(hdf5_folder, channels, vars_to_remove)

# %% Going to start applying the detection efficiency results to scale mass up.
# Use this to get K_fit.
det_eff_info = { # Initially used old detection efficiency, talked to Luke and will use total SP2 counts and total CPC counts
    'BC mass fg': [0.05, 0.07, 0.19, 0.39, 0.78, 1.06, 1.47, 1.78, 2.17, 3.01, 3.88],
    'Detection eff': [0.08, 0.12, 0.27, 0.54, 0.92, 1, 1, 1, 1, 1, 1]
    }
scale.fit_and_plot_monod(det_eff_info, fix_vmax_to=1, extrap_factor=10.0,
                       plot=True, show_ci=True, ci_alpha=0.05, verbose=True)

# %% 
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
method='interpolate'
det_eff_info = { # Initially used old detection efficiency, talked to Luke and will use total SP2 counts and total CPC counts
    'BC mass fg': [0.05, 0.07, 0.19, 0.39, 0.78, 1.06, 1.47, 1.78, 2.17, 3.01, 3.88],
    'Detection eff': [0.08, 0.12, 0.27, 0.54, 0.92, 1, 1, 1, 1, 1, 1]
    }
K_fit = 0.234 # value determined from script above: fit and plot monod
V_max = 1 
target_files = None
exclude_files = None
scale.add_det_eff_weight_to_hdf(hdf5_folder, method=method, 
                                det_eff_info=det_eff_info, K_fit=K_fit, V_max=V_max)

# %% Calculate scaled and not scaled mass and number concentrations
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
time_res = 1
just_calc_scaled_mass=False
target_files = ['20240528']
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
rewrite_size_group = True
scale.calc_meas_scaled_numb_mass_conc_1hz(hdf5_folder, hk_hdf_folder, 
                                          just_calc_scaled_mass=just_calc_scaled_mass, 
                                          time_res=time_res, 
                                          target_files=target_files,
                                          exclude_files=exclude_files,
                                          rewrite_size_group=rewrite_size_group)

# %% Write a code that varies the N of bins for the size distributions to figure out
# how to reduce the N of bins while still providing sufficient detail.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
png_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Optimizing N Bins per Distr'
target_files =  None # ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
exclude_files = None
n_figs_to_plot = 5
n_bins_to_try = [10, 20, 25, 30, 50, 100]
check_n_particles_match=False
select_n_incand_range=(10,200)

distr.vary_N_bins_incand_size_mass_distr(hdf5_folder, hk_hdf_folder, png_filepath, 
                                  target_files=target_files,
                                  exclude_files=exclude_files,
                                  n_bins_to_try=n_bins_to_try,
                                  n_figs_to_plot=n_figs_to_plot,
                                  check_n_particles_match=check_n_particles_match,
                                  select_n_incand_range=select_n_incand_range)

# %% Determined that 20 bins are good enough for a size distribution
# Now going to calclate scaled and measured raw and lognorm size and mass distributions for BHBL
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
target_files =  None # ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
n_bins = 20 
raw_diam_range=(65,525)
lognorm_diam_range=(20,600)
n_particles=5000

distr.calc_scaled_incand_size_mass_distr_all_N_bins(hdf5_folder, hk_hdf_folder,
                                                    target_files=target_files,
                                                    exclude_files=exclude_files,
                                                    n_bins=n_bins,
                                                    raw_diam_range=raw_diam_range,
                                                    lognorm_diam_range=lognorm_diam_range,
                                                    n_particles=n_particles)

# %% Code above told me that many size distributions have 'valid_incand_mask' but 
# that they did not have a valid BHBL diameter, so I'm going to investigate these.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files =  None # ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
exclude_files = None
n_bins = 20 
raw_diam_range=(65,525)
n_particles=5000

results = distr.investigate_NaN_BHBL_diams(hdf5_folder,
                                           target_files=target_files,
                                           exclude_files=exclude_files,
                                           raw_diam_range=raw_diam_range, 
                                           n_bins=n_bins,
                                           n_particles=n_particles
                                           )
# THIS IS THE LAST FUNCTION I RAN AFTER DIVIDING BY INLET FLAG ON DEC 2 2025
# %% Want to explore scaled mass and number concentrations.
time_lag_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheet_name = 'Final_Adjustments'
shift_info = pd.read_excel(time_lag_excel_filepath, sheet_name=sheet_name)

mass_diff.add_shifted_time_to_hdf(hdf5_folder, shift_info)

# %%
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\Mass diff with detection efficiency'
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF'
mass_y_lim = (0,100)
mass_diff.plot_nonscaled_scaled_archived_mass_ratio(hdf5_folder, merge_folder, shift_info, png_save_folder, mass_y_lim=mass_y_lim)

# %% Plotting vertical profiles for each flight.
rfs = ['20240528','20240530','20240531','20240603','20240605','20240606','20240607',
       '20240610','20240611','20240613','20240725','20240729','20240730','20240801',
       '20240802','20240807','20240808','20240809','20240815','20240816']
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF'

png_save_folders = {
    'vertical_profiles': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Vetical Profiles',
    'time_series': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\SP2 CN AMS Scaled Mass'
    }

alt_width = 500
alt_bins = np.arange(0, 6000 + alt_width, alt_width)
bc_range=(0,20)

panel_ranges = {
    'alt': (0, 6000),
    'co': (80,200),
    'bc_mass': (0,50),
    'cn': (0,3000),
    'cn_ratio': (0,1),
    'ams_mass': (0,5),
    'bc_mass_frac': (1e-3,1),
    'bc_mass_distr': (5e-1,1e3)    
    }

flight_data = mass_diff.get_flight_data_scaled_mass(rfs, hdf5_folder, merge_folder)

# %% Figure out how detection efficiency affected data - look at time series and vertical statistics.
mass_diff.plot_vert_prof_paneled_time_series_scaled_mass(flight_data, alt_bins, png_save_folders, panel_ranges)

# %% Now I'm going to apply detection efficiency to size and mass distributions.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
n_bins = 100
n_particlesarticles = 500
lognorm_diam_range = (20,600)
n_lognorm_bins = 100

scale.scaled_size_mass_raw_lognorm_distributions(hdf5_folder, hk_hdf_folder,
                                                 combined_channel_diam_ranges, n_bins=n_bins,
                                                 n_particles=n_particles, lognorm_diam_range=lognorm_diam_range,
                                                 n_lognorm_bins=n_lognorm_bins)

# %% Now I want to calculate median/mode diameters for scaled distributions
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
raw_diam_range = (65,525)
n_bins = 100
lognorm_diam_range = (20,600)
sigma_smoothing = 8 
window_bins = 69

scale.add_bhbl_scaled_size_mass_mode_to_hdf(hdf5_folder, n_particles,
                                   raw_diam_range = raw_diam_range, 
                                   n_bins = n_bins, lognorm_diam_range=lognorm_diam_range,
                                   sigma_smoothing=sigma_smoothing, window_bins=window_bins)
# %% Plot modes
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\BHBL Size and Mass Mode'
n_particles = 500 
raw_diam_range = (65,525)
n_bins = 100
size_y_range = (65,200)
mass_y_range = (65,300)
sigma_smoothing = 8
window_bins = 69


scale.plot_raw_scaled_lognorm_size_mass_mode(hdf5_folder, png_save_folder, 
                                             tkoff_land_info, n_particles,
                                             n_bins=n_bins, size_y_range=size_y_range,
                                             mass_y_range=mass_y_range, sigma_smoothing=sigma_smoothing,
                                             window_bins=window_bins)

# %% ~~~~~~~~~~~~~
# RAN THESE FUNCTIONS BEFORE I DIVIDED DATA BY INLET FLAG
# code to get size and mass distribution.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
n_bins = 100
n_particles = 5000
type_for_n = 'Purely scattering'
target_files = ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
distr.calc_size_mass_distributions_chs_0145(hdf5_folder, hk_hdf_folder, settings_dict,
                                   target_files = target_files, exclude_files = exclude_files, 
                                   n_bins=n_bins, n_particles = n_particles, 
                                   type_for_n = type_for_n)

# %% Histogram of time intervals for each flight
bins = 60
bin_range = (0,600) # s per size distribution
n_particles = 5000
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Histograms\Time interval for size mass distributions\5000 purely scat nov 2025'
distr.plot_time_interval_histograms(hdf5_folder, channel_plot_ranges, 
                                    tkoff_land_info, n_particles, 
                                    target_files = target_files, exclude_files = exclude_files, 
                                    bins = bins, bin_range=bin_range, save_folder = png_save_folder)

# %% Histogram of N BHBL particles for each flight
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
channels = ['ch0', 'ch4', 'shsl', 'ch1', 'ch5', 'bhbl']
bins = 100
bin_end_scat = 5000 # N particles per size distribution
bin_end_incand = 1000
n_particles = 5000
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Histograms\N BHBL particles per 5000 pure scat interval'
distr.plot_N_particles_per_time_interval_histograms(hdf5_folder, channels, 
                                    tkoff_land_info, n_particles, 
                                    target_files = target_files, exclude_files = exclude_files, 
                                    bins = bins, bin_end_scat=bin_end_scat, 
                                    bin_end_incand=bin_end_incand,
                                    save_folder = png_save_folder)

# %% Plot random size distributions to compare how N per row matters for BHBL distributions.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
N_bin_edges = [0, 10, 50, 100, 200, 400, 500, 1000, 5000]
n_rand_per_plot = 20
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Histograms\BHBL distr binned by N BHBL in interval'
distr.compare_BHBL_distr_varying_N(hdf5_folder, tkoff_land_info, N_bin_edges, 
                                   n_rand_per_plot=n_rand_per_plot, target_files = target_files, 
                                   exclude_files = exclude_files, 
                                   save_folder=save_folder)

# %% Plot size and mass distributions
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\Mass and Size Distributions N per bin\500 purely scat'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF'
n_bins = 100
n_particles = 500
plot_info = {
    'scat_info': {
        'png_folder': 'Scattering with lognorm',
        'fig title': 'Purely scattering',
        'png file ending': 'purely_scat_size_distr_500purscattime.png',
        'n_rows': 3,
        'n_cols': 2,
        'data map': {"raw_size": f"Purely_scat_size_distr_N_{n_particles}_cm3",
                     "lognorm_size": f"Purely_scat_lognorm_size_distr_N_{n_particles}_cm3"},
        'channels': ['ch0', 'ch4', 'shsl'],
        'second axis': False,
        'raw_diam_range': (180,480),
        'lognorm_diam_range': (20,600),
        'dNdlogDp_range': (0,300),
        'dMdlogDp_range': None,
        'raw_n_bins': 100,
        'lognorm_n_bins': 100,
        'keyword': 'shsl_Purely_scat'
        },

    'incand_info': {
        'png_folder': 'Incandescent with lognorm',
        'fig title': 'Incandescent',
        'png file ending': 'incand_size_mass_distr_500purscattime.png',
        'n_rows': 6,
        'n_cols': 2,
        'data map': {"raw_size": f"BCsize_distr_N_{n_particles}_cm3",
                     "lognorm_size": f"BCsize_lognorm_distr_N_{n_particles}_cm3",
                     "raw_mass": f"BCmass_distr_N_{n_particles}_ngm3",
                     "lognorm_mass": f"BCmass_lognorm_distr_N_{n_particles}_ngm3"},
        'channels': ['ch1', 'ch5', 'bhbl'],
        'second axis': True,
        'raw_diam_range': (65,525),
        'lognorm_diam_range': (20,600),
        'dNdlogDp_range': (0,50),
        'dMdlogDp_range': (0,50),
        'raw_n_bins': 100,
        'lognorm_n_bins': 100,
        'channel': 'bhbl'
        }
    }

exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
just_plot_scat = True
distr.plot_time_series_mass_size_distr(hdf5_folder, png_save_folder, 
                                       plot_info, 
                                       n_bins=n_bins, n_particles=n_particles,
                                       exclude_files = exclude_files,
                                       just_plot_scat = just_plot_scat)
# %% Make time series with size distribution information and other context from merge files like ams and cpc data.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\Mass and Size Distributions N per bin\5000 purely scat'
n_particles = 5000
n_bins = 100
type_info = {
    'channel': 'bhbl',
    'data map': {"raw_size": f"BCsize_distr_N_{n_particles}_cm3",
                 "lognorm_size": f"BCsize_lognorm_distr_N_{n_particles}_cm3",
                 "raw_mass": f"BCmass_distr_N_{n_particles}_ngm3",
                 "lognorm_mass": f"BCmass_lognorm_distr_N_{n_particles}_ngm3"},
    'raw_diam_range': (65,525),
    'lognorm_diam_range': (20,600),
    'raw_n_bins': 100,
    'lognorm_n_bins': 100,
    'png file ending': f'incand_{n_particles}.png',
    }

default_ranges = {
    'dNdlogDp_range': (0,50),
    'dMdlogDp_range': (0,50),
    'co': (80, 210),
    'dt': (0, 600),
    'n_per_distr': (0, 1000),
    'shsl': [0, 150],
    'ratio_bhbl_shsl': [0, 1.0],
    'cn': [0, 3000],
    'ratio_CN_nonvol': [0, 1],
    'total_ams_mass': [0, 10],
    'ATOF num frac': [0, 1]
    }

exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
target_files = None # ['20240528']
distr.plot_time_series_mass_size_distr_with_merge(hdf5_folder, merge_nc_folder,
                                                  png_save_folder, 
                                                  type_info, tkoff_land_info, 
                                                  default_ranges, 
                                                  n_bins=n_bins, n_particles=n_particles,
                                                  target_files = target_files, 
                                                  exclude_files = exclude_files)

# %%
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'

png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\BHBL Size and Mass Mode'
raw_diam_range = (65,525)
n_bins = 100
size_y_range = (65,200)
mass_y_range = (65,525)
plot_time_series = True
sigma_smoothing = 8
window_bins = 69
size_method = 'centroid'
mass_method = 'smoothed_max'
n_particles = 500

distr.add_bhbl_size_mass_mode_to_hdf(hdf5_folder, png_save_folder,
                                     tkoff_land_info,
                                     n_particles,
                                     # size_method, mass_method,
                                     raw_diam_range=raw_diam_range, 
                                     n_bins=n_bins, size_y_range=size_y_range, 
                                     mass_y_range=mass_y_range, 
                                     plot_time_series=plot_time_series, 
                                     sigma_smoothing = sigma_smoothing,
                                     window_bins=window_bins)
# %% Plot size and mass modes, then try and have a popup to look at distributions better.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\BHBL Size and Mass Mode  202509'
target_date = '20240528'
diam_range = (65,525)
n_bins = 100
size_y_range = (65,525)
mass_y_range = (65,525)

distr.size_mass_mode_with_popup(hdf5_folder, png_save_folder, target_date=target_date,
                                diam_range=diam_range, n_bins=n_bins, 
                                size_y_range=size_y_range, mass_y_range=mass_y_range)

# %% HDF file for 05/30/2024 died. I need to copy and make a new one.
# Wow HDF file for 5/30/2024 died again! (this time on 12/8/2025) - Nevermind~~ it was just locked. Restarted computer and things were fine.
import h5py
import traceback

# filepath_530 = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240530.h5"
# f = h5py.File(filepath_530, "r", swmr=True)  # SWMR = single-writer, multiple-reader

# try:
#     with h5py.File(filepath_530, "r") as f:
#         print("File opened successfully")
#         f.visit(print)  # list all datasets
# except Exception as e:
#     print("Error opening file:", e)
healthy_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240528.h5"  
source_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240530.h5" # have since moved this!! This file name would now be the healthy file.
recovered_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240530_recovered.h5"

all_names = []
with h5py.File(healthy_file, "r") as f:
    f.visit(all_names.append)  # collects all paths

print(all_names)

datasets = []
with h5py.File(healthy_file, "r") as f:
    def collect_datasets(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets.append(name)
    f.visititems(collect_datasets)

print(datasets)

with h5py.File(source_file, "r") as src, h5py.File(recovered_file, "w") as dst:
    for name in datasets:
        try:
            data = src[name][()]  # Try to read the dataset
            # Create any necessary groups in destination
            path_parts = name.split('/')
            grp = dst
            for part in path_parts[:-1]:
                if part not in grp:
                    grp = grp.create_group(part)
                else:
                    grp = grp[part]
            # Save dataset
            grp.create_dataset(path_parts[-1], data=data)
            print(f"Recovered: {name}")
        except Exception as e:
            print(f"Skipped: {name} (could not read)")
            traceback.print_exc()

print("Recovery attempt finished.")

# %% Now 05282024 became corrupted. So I need to copy and paste into a new file.

src = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240528.h5"
dst = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240528_recovered.h5"

SKIP = {"SizeMassDist_1s_Resolution_Time_Delay"}

def copy_item(name, obj):
    if name.split("/")[0] in SKIP:
        print(f"⏭️ Skipping corrupted group: {name}")
        return
    fin.copy(name, fout)

with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
    for key in fin.keys():
        copy_item(key, fin[key])
        
with h5py.File(dst, "r") as f:
    print("Groups:", list(f.keys()))

    