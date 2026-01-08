# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 10:06:01 2025

@author: eedward5
"""

import os
import numpy as np
import import_ICARTT
import pandas as pd
import json

import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import W0_General_plotting_and_statistics_for_particle_traces as trace_info
import W0_Using_PySP2_to_convert_sp2b_files_to_combined_nc_each_flight as sp2b
import W0_Calculating_laser_beam_intensity_profiles as laser
import W0_Particle_trace_concavity_pattern_recognition as concavity
import W0_Scattering_cross_section_calculations_plotting as cross_section
import W0_Gaussian_statistics_all_scattering_incandescent_particles as gaussian_info
import W0_Scat_split_BCmass_relationships_per_Shuka_email as shuka
import W0_Histograms_PDFs_ARCSIX_AsiaAQ_Aquadag as arc_asia_aqua
import X_STP_Corrections_TimeSync_IsoCVI_separate_LWCIcingfilter as corrections
import Y_Ratio_plots_time_series_poster_prep_ARCSIX_STM_2025 as stm_plot
import Z_Coating_test_Raphael_plot_coated_traces as mini_cast
from my_sp2_params import MySP2Params
import psutil
print(f"Available RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
hdf5_folder = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate"

# %%
plot_config = {
    'hdf5_folder': r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate",
    'coating_hdf5_folder': r'D:\ARCSIX\Coating Test 20250728\Exported SP2 HDF5',
    'combined_netcdf_folder': r"D:\ARCSIX\Data\Raw from SP2\Concatenated PySP2 NetCDF",
    'beam_folder': r'D:\ARCSIX\Data\Python Processed\Beam Shape',
    'beam_str_all_methods': 'Beam_stats_all_methods.nc',
    'method_1_str': 'Igor_PeakPos_PySP2_SplitPos_Igor_Method_1',
    'method_4_str': 'PySP2_PeakPos_PySP2_Method_4',
    
    'raw_particle_trace_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Particle Traces and Channel Fit Parameters',
    'cross_section_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Particle Traces and Scattering Cross Section',
    'scattering_gaussian_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Scattering Trace and Fitted Gaussians',
    'pdf_gaussian_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\PDFs Gaussian Fit Params and Hypothetical RI and Diam',
    'pdf_scat_split_bc_mass_relationships': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\PDFs Scat Split BC mass',
    'pdf_scat_incand_pk_ratio': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\PDFs Scat Incand Pk Ratio',
    
    'coating_particle_trace_png_save_folder': r'D:\ARCSIX\Coating Test 20250728\Figures\Particle Traces and Channel Fit Parameters',
    'coating_cross_section_png_save_folder': r'D:\ARCSIX\Coating Test 20250728\Figures\Particle Traces and Scattering Cross Section',
    'coating_histogram_save_folder': r'D:\ARCSIX\Coating Test 20250728\Figures\Histogram_ScatPeakHt_BCdiam',
    
    'local_max_coinciding_peak_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Local Scat Maxima Coinciding with Incand Peak',
    
    'takeoff_landing_excel_filepath': r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx",
    'takeoff_landing_excel_sheet': 'P3_ARCSIX_RFs',
    
    'validating_parameters': {
        'Incand': {'FitOffset','FitPeakHt','FitPeakPos','FitPeakStart','FitPeakEnd','FitPeakHalfRise','FitPeakHalfDecay','saturated'},
        'Scat': {'FitOffset','FitPeakHt','FitPeakPos','FitPeakFWHM','FitPeakStart','FitPeakEnd','FitSigAtIncand','MaxB4IncPeakHt','MaxB4IncPos','FitPeakHalfRise','FitPeakHalfDecay','MaxPeakHt','MaxPos','saturated'}
        },
    
    'igor_detector_info': {
        'Incand': {'BBHG','BBLG','NBHG','NBLG'},
        'Scatt': {'SCHG','SCLG'},
        'Split': {'SPLG','SPHG'}
    },

    'igor_varnames': {
        'Incand': {'FitOffset','FitPeakEnd','FitPeakHalfDecay','FitPeakHalfRise','FitPeakHt','FitPeakPos','FitPeakStart','saturated', 'BCdiam','valid'},
        'Scatt': {'FitOffset','FitPeakEnd','FitPeakFWHM','FitPeakHalfDecay','FitPeakHalfRise','FitPeakHt','FitPeakPos','FitPeakStart','FitSigAtIncand','MaxB4IncPeakHt','MaxB4IncPos','MaxPeakHt','MaxPos','saturated', 'OptDiam','valid'},
        'Split': {'BasicOffset','CentreSplitPos','FilteredSplitPos','FirstSplitPos','LastSplitPos','NegPeakHt','NegPeakPos','PosPeakHt','PosPeakPos','SplitWidth','saturated'}
    },

    'pysp2_detector_info': {
        'Incand': {'ch1':'BBHG','ch5':'BBLG','ch2':'NBHG','ch6':'NBLG'},
        'Scatt': {'ch0':'SCHG','ch4':'SCLG'},
        'Split': {'ch3':'SPLG','ch7':'SPHG'}
    },

    'pysp2_varnames': {
        'Incand': ['Base','Data','PkEnd','PkHalfDecay','PkHalfRise','PkHt','PkPos','PkStart'],
        'Scatt': ['Base','Data','FtAmp','FtPos','PkFWHM','PkHt','PkPos','PkStart'],
        'Split': ['Base','Data','PkHt','PkPos', 'PkSplitPos']
    },

    'pysp2_varnames_rename': {
        'Incand': ['FitOffset','PartTrace','FitPeakEnd','FitPeakHalfDecay','FitPeakHalfRise','FitPeakHt','FitPeakPos','FitPeakStart'],
        'Scatt': ['FitOffset','PartTrace','FitAmpl','FitPos','FitPeakFWHM','FitPeakHt','FitPeakPos'],
        'Split': ['BasicOffset','PartTrace','PeakHt','PeakPos', 'PeakSplitPos']
    },

    'min_peak_heights': {
        'DetectCutBBHG': 20,
        'DetectCutBBLG': 8,
        'DetectCutNBHG': 1000,
        'DetectCutNBLG': 100,
        'DetectCutSCHG': 330,
        'DetectCutSCLG': 33,
        'DetectCutSPHG': 1200,
        'DetectCutSPLG': 40,
        'MinCutBBHG': 900,
        'MinCutBBLG': 3000,
        'MinCutNBHG': 6000,
        'MinCutNBLG': 600,
        'MinCutSCHG': 3300,
        'MinCutSCLG': 330,
        'MinCutSPHG': 1800,
        'MinCutSPLG': 60
    },

    'channel_bit_vals': {
        'SCHG': 1,
        'BBHG': 2,
        'NBHG': 4,
        'SPLG': 8,
        'SCLG': 16,
        'BBLG': 32,
        'NBLG': 64,
        'SPHG': 128,
        'BHBL': 2,
        'SHSL': 1
    },
    
    'ref_idx_bc': [2.26, 1.26],
    'ref_idx_coating': [1.5,0], 
    'wavelength': 1064
}

# %% May 29, 2025 - Now I am ready to work with all flights. Going to create nested folders here,
# and then I'll go get all the sp2b files. Then I'll create the combined netcdf files for each flight.
# This function just sets up the folders in the way that I want to fill them when processing
# the raw sp2b files using pysp2. 
file_list_dir = r'D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate'
destination_dir = r'D:\ARCSIX\Data\Raw from SP2\SP2B Data'
specific_folder = '20240315'

sp2b.create_nested_folder(file_list_dir, destination_dir, specific_folder)
# %% Working on coating thickness. Want to try out PySP2
# In 'Practice using PySP2.py', I made netCDF files for all sp2b files for RF03.
# Here is how I would do that using functions I will want to use later.
# In the future can call these paths in a loop.
# main_folder_path = r"D:\ARCSIX\Data\Raw from SP2\SP2B Data"

# Running 21360201 for the Aquadag data so that I can look at split detector behavior with purely scattering particles.
# Run 20240315 for Asia AQ data.
main_folder_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE'
specific_folder = 'PSL'

sp2b.convert_sp2b_to_netcdf(main_folder_path, specific_folder=specific_folder)
# %% Process sp2b nc files with pysp2 to get split point etc.
calibration_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\DMT Globals\DMTGlobals - include in results.tsv"
main_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE'
specific_folder = 'PSL'
dmt_globals = sp2b.import_global_settings(calibration_filepath)
hk_ini_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE\PSL\Raw sp2b files'

sp2b.process_netcdf_with_pysp2(
    main_folder,
    dmt_globals=dmt_globals,
    hk_ini_path = hk_ini_path,
    resume_subfolder=None,
    resume_file=None,
    specific_folder = specific_folder
)

# %% Combine netcdf files from each flight into a single file per flight.
main_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE'
output_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE\PSL'
diam_to_file_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\diam_to_file_maps.json"
map_folder = 'PSL Calibration 20241106'
specific_folder = 'PSL'

with open(diam_to_file_path, "r") as f:
    all_maps = json.load(f)
    
if map_folder in all_maps:
    diam_to_file_map = all_maps[map_folder]
else:
    raise KeyError(f"No mapping found for {specific_folder}")

gaussian_trace_path = True
combining_multiple_dates = False

sp2b.combine_netcdf_files_to_one_file(main_folder, output_folder, 
                                      specific_folder=specific_folder, 
                                      gaussian_trace_path=gaussian_trace_path, 
                                      diam_to_file_map=diam_to_file_map,
                                      combining_multiple_dates=combining_multiple_dates)
# Below is when I was just testing this out with one flight.
# netcdf_folder = r'D:\ARCSIX\SP2B Data\20240531\NetCDF\Individual files\Gaussian peak data'
# output_file = r"D:\ARCSIX\Data\Raw from SP2\Concatenated PySP2 NetCDF\combined_sp2b_20240531.nc"
# coating.combine_netcdf_files_to_one_file(netcdf_folder, output_file)
# %% June 13, 2025 --- Create copy of hdf5 file for RF20 to match size of combined_netcdf file. 
sp2b.create_shortened_hdf_rf20(plot_config)
# %% June 02, 2025 - Want to set a bit for each particle describing which inlet it was collected on.
# Then want to gather stats on how many particles were registered on each inlet
# How many particles were incandescent, purely scattering, and had both scattering and incandescent signals detected.

merge_iso_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Flight statistics N incandescent scattering particles_NOT ALLOWING NBLG.xlsx"

# Need to get the time shift for each flight.
time_lag_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheet = 'Final_Adjustments'
col = 'Final shift all data'

# Read the Excel sheet
df = pd.read_excel(time_lag_filepath, sheet_name=sheet)
# Access the specific column
time_lags = df[col]

trace_info.particle_stats_each_flight(hdf5_folder, merge_iso_folder, excel_filepath, time_lags)

# %% June 9th, 2025. Add a flag to the PBP folder that is a 1 for any time we are in flight and a 0 for before and after take off and landing
takeoff_landing_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
takeoff_landing_excel_sheet = 'P3_ARCSIX_RFs'
desired_cols = ['Flight_Number','Date','Takeoff_Time_SPM','Landing_Time_SPM']

take_off_landing_times = pd.read_excel(takeoff_landing_excel_filepath, 
                                       sheet_name = takeoff_landing_excel_sheet,
                                       usecols = desired_cols)
# Make sure 'Date' column is string type for reliable comparison
take_off_landing_times['Date'] = take_off_landing_times['Date'].astype(str)

# Need to get the time shift for each flight.
time_lag_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheet = 'Final_Adjustments'
col = ['Final shift all data']

# Read the Excel sheet
time_lags = pd.read_excel(time_lag_filepath, sheet_name=sheet, usecols = col)

trace_info.create_during_flight_flag(hdf5_folder, take_off_landing_times, time_lags)

# %% Calculate and save the fraction of particles each second for which I can calculate coating-thickness related variables.
merge_iso_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
merge_cvi_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\CVI NetCDF'

# Need to get the time shift for each flight.
time_lag_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheet = 'Final_Adjustments'
col = 'Final shift all data'

# Read the Excel sheet
df = pd.read_excel(time_lag_filepath, sheet_name=sheet)
# Access the specific column
time_lags = df[col]

trace_info.frac_scat_incand_to_incand(hdf5_folder, merge_iso_folder, merge_cvi_folder, time_lags)

# %% Create plot showing particle trace and the fit parameters Igor and PySP2 are identifying.

row_filter = ['SCHG','BBHG']# None # ['SCHG'] # This only matters if type_row_filter is 'exclusive'
type_row_filter = 'any_incand_scat' # options are 'exclusive' and 'any_incand_scat
saturated_filtering = True
rows_to_plot = [2468688] # None
num_rows_to_plot = 1 # For each flight
invert_SPLG = True
purely_scattering = False
specific_subfolder = '20240610' # '20240528'
consider_takeoff_landing = True
calibration_or_field_campaign = 'ARCSIX'
shift_by = 'Split2Center' # Options include: Unperturbed scat, Scat trace max and Splt2Center
plot_cross_section_info = False
method_str = 'method_1_str'
plot_all_channels = True
leo_range = [0.01, 0.99] # range of scattering trace to fit the unperturbed particle profile.
flexible_mu = False
flexible_B = False

trace_info.plot_particle_trace_with_key_locations(plot_config,                                                 
                                               row_filter=row_filter,
                                               type_row_filter = type_row_filter,
                                               saturated_filtering = saturated_filtering,
                                               rows_to_plot=rows_to_plot, 
                                               num_rows_to_plot=num_rows_to_plot, 
                                               plot_all_channels=plot_all_channels,
                                               plot_type='matplotlib', 
                                               invert_SPLG=invert_SPLG,
                                               purely_scattering=purely_scattering,
                                               specific_subfolder = specific_subfolder,
                                               consider_takeoff_landing = consider_takeoff_landing,
                                               calibration_or_field_campaign = calibration_or_field_campaign,
                                               
                                               plot_cross_section_info = plot_cross_section_info,
                                               shift_by=shift_by,
                                               method_str=method_str,
                                                
                                               leo_range=leo_range,
                                               flexible_mu=flexible_mu,
                                               flexible_B=flexible_B)

# %% June 03, 2025. Now want to plot 100 random particle traces for each flight. Need to first make folder to store all of these traces.

file_list_dir = r'D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate'
destination_dir = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Particle Traces and Channel Fit Parameters\Filtered by Incandescence and Scattering'

trace_info.create_nested_folder_flight_dates(file_list_dir, destination_dir)

# %% Plot color ratio versus BBHG or BBLG peak height
color_ratio_lim = [[0, 6],[0, 6]]
trace_info.plot_color_ratio(hdf5_folder, color_ratio_lim)

# %% Now plot color ratio versus BBHG and BBLG peak heights for Aquadag calibration
aquadag_folder_path = r'D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Original Folders\21360201'
color_ratio_lim = [[0, 6],[0, 6]]
trace_info.plot_aquadag_color_ratio(aquadag_folder_path, color_ratio_lim)

# %% Calculate beam intensity profile four different ways:
# 1. Using Igor peak position and PySP2 split position values to get beam profile the same way Igor does using SPHG.
# 2. Using PySP2 peak positions and split position values to get beam profile the same way Igor does using SPHG.
# 3. Using Igor peak position and following Igor code for using SCHG to determine beam profile
# 4. Using PySP2 peak positions and following PySP2 code for getting beam profile
netcdf_folder = r"D:\ARCSIX\Data\Raw from SP2\Concatenated PySP2 NetCDF"
beam_output_folder = r'D:\ARCSIX\Data\Python Processed\Beam Shape' # Directory to save beam profiles for the four methods
global_filepath_match_igor = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\DMT Globals\DMtGlobals_include in results - Match Igor.tsv"
global_filepath_match_pysp2 = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\DMT Globals\DMTGlobals - include in results - Match PySP2.tsv"
igor_varnames = ['SCHG_FitPeakHt', 
                 'SCHG_FitPeakPos', 
                 'SCHG_FitPeakFWHM',
                 'SCHG_saturated',
                 'SCHG_FitOffset',
                 
                 'SCLG_FitPeakHt', 
                 'SCLG_FitPeakPos', 
                 'SCLG_FitPeakFWHM',
                 'SCLG_saturated',
                 'SCLG_FitOffset',
                 'Classification',
                 'ClassificationByMinCut']
pysp2_varnames = ['Base_ch0', # SCHG
                  'Data_ch0', # SCHG
                  'PkFWHM_ch0', # SCHG
                  'PkHt_ch0', # SCHG
                  'PkPos_ch0', # SCHG
                  
                  'Base_ch4', # SCLG
                  'Data_ch4', # SCLG
                  'PkFWHM_ch4', # SCLG
                  'PkHt_ch4', # SCLG
                  'PkPos_ch4', # SCLG
                  
                  'PkHt_ch7', # SPHG
                  'PkPos_ch7', # SPHG 
                  'PkSplitPos_ch7', # SPHG
                  
                  'PkHt_ch3', # SPLG
                  'PkPos_ch3', # SPLG 
                  'PkSplitPos_ch3', # SPLG
                  
                  'PkHt_ch1', # BBHG
                  'PkHt_ch2', # NBHG
                  'PkHt_ch5', # BBLG
                  'PkHt_ch6' # NBLG
                  ]
pysp2_varnames_rename = ['SCHG_FitOffset_PySP2', 
                         'SCHG_Data_PySP2',
                         'SCHG_FitPeakFWHM_PySP2',
                         'SCHG_FitPeakHt_PySP2',
                         'SCHG_FitPeakPos_PySP2',
                         
                         'SCLG_FitOffset_PySP2', 
                         'SCLG_Data_PySP2',
                         'SCLG_FitPeakFWHM_PySP2',
                         'SCLG_FitPeakHt_PySP2',
                         'SCLG_FitPeakPos_PySP2',
                         
                         'SPHG_FitPeakHt_PySP2',
                         'SPHG_FitPeakPos_PySP2',
                         'SPHG_SplitPos_PySP2',
                         
                         'SPLG_FitPeakHt_PySP2',
                         'SPLG_FitPeakPos_PySP2',
                         'SPLG_SplitPos_PySP2',
                         
                         'BBHG_FitPeakHt_PySP2',
                         'NBHG_FitPeakHt_PySP2',
                         'BBLG_FitPeakHt_PySP2',
                         'NBLG_FitPeakHt_PySP2'
                         ]
pysp2_derived_varnames = ['SCHG_saturated_PySP2','SPHG_saturated_PySP2','SCLG_saturated_PySP2', 
                'SPLG_saturated_PySP2', 'No_incand_as_1_PySP2']
SP2_Globals_Match_Igor = MySP2Params(global_filepath_match_igor) # Using Igor naming conventions
SP2_Globals_Match_PySP2 = sp2b.import_global_settings(global_filepath_match_pysp2)
method = 'All'
scattering_gain = 'SCLG'
split_gain = 'SPLG'
specific_folder = ['20240315', '21360201']
return_beam_shape_all_flights = False

beam_shape_stats_all_flights = laser.beam_shape_profile_4_ways(hdf5_folder, netcdf_folder, beam_output_folder, SP2_Globals_Match_Igor, SP2_Globals_Match_PySP2, 
                                  igor_varnames, pysp2_varnames, pysp2_varnames_rename, pysp2_derived_varnames, method=method,
                                  scattering_gain=scattering_gain, split_gain=split_gain, specific_folder=specific_folder, return_beam_shape_all_flights=return_beam_shape_all_flights)

# %% Plot forced gaussians for each research flight
scat_channel = 'SCHG'
laser.plot_laser_gaussian_profiles(plot_config, scat_channel)
# %% Plot histogram of laster beam profile sigma (widths) across all flights. Curious about how much they vary.
beam_shape_folder = r'D:\ARCSIX\Data\Python Processed\Beam Shape'
laser.histogram_of_laser_beam_widths(beam_shape_folder)

# %% Investigate scattering cross section of particles selected from beam shape profile
subfolder = "20240531"
rows = 37956
shift_by = 'Unperturbed scat'

cross_section.scat_cross_section_pbp(plot_config, 
                               subfolder, 
                               rows, 
                               shift_by=shift_by)

# %% Having issues with width for median beam profile for some flights so going to investigate that there:
sigma_df = cross_section.stored_sigma_calculated_sigma(plot_config)

# %% Sending particles of interest to scat cross section function

subfolder = '20240528'
rows = [1257307]
shift_by = 'Split2Center' # Options include: Unperturbed scat, Scat trace max and Splt2Center
method_str = 'method_1_str'
leo_range = [0.01, 0.99] # range of scattering trace to fit the unperturbed particle profile.
flexible_mu = False
flexible_B = False

cross_section.scat_cross_section_pbp(plot_config,
                                        subfolder, 
                                        rows,         
                                        shift_by=shift_by,
                                        method_str=method_str, 
                                        leo_range=leo_range,
                                        flexible_mu=flexible_mu,
                                        flexible_B=flexible_B)

# %% Figure out how many particles per flight have change in concavity of scattering profile.
# I want to first figure out how many particles there are on a given flight where their second derivative goes from negative to positive, to negative
concavity_excel_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Flight statistics N incandescent scattering particles_NOT ALLOWING NBLG.xlsx'
concavity_excel_sheet = 'Scattering Concavity Changes'
output_nc_path = r'D:\ARCSIX\Data\Python Processed'

concavity.concavity_of_scattering_traces(hdf5_folder, output_nc_path, concavity_excel_path, concavity_excel_sheet)

# %% June 11, 2025 - send select traces on particles with concavity pattern of interest to the plotting particle trace function.
concave_nc_filepath = r"D:\ARCSIX\Data\Python Processed\Indices_Potentially_Coated.nc"

num_rows_per_flight = 100
type_row_filter = 'concavity_pattern'
invert_SPLG = 'On'

concavity.interesting_concavity_to_plot(concave_nc_filepath, 
                                      plot_config, 
                                      num_rows_per_flight, 
                                      type_row_filter=type_row_filter,
                                      invert_SPLG=invert_SPLG)

# %% June 18, 2025 - Determine gaussian parameters for each particle (purely scattering and containing incandescent material and a scattering signal)
specific_folder = ['20240315', '21360201'] 
scat_var = 'SCLG'
gaussian_info.gaussian_params_each_particle(plot_config, scat_var=scat_var, specific_folder=specific_folder)

# %% June 18, 2025 - Trying to figure out refractive index allowing 
scat_var = 'SCLG'
gaussian_info.calculate_hypothetical_diam_RI_purely_scattering(plot_config, scat_var, run_subset=True)

# %% 
scat_var = 'SCLG'
gaussian_info.pdf_gaussian_params(plot_config, scat_var=scat_var)

# %%
scat_var = 'SCLG'
gaussian_info.pdf_hypothetical_RI_diam(plot_config, scat_var=scat_var)

# %%
scat_var = 'SCLG'
gaussian_info.schg_opt_diam_vs_hypothetical_diam(plot_config, scat_var=scat_var)

# %% July 11, 2025
# Need to plot SCHG vs. SPHG peak heights for purely scattering particles for all flights.
# Need to plot BHBL peak heights versus BC mass for all flights.
gain_type = 'HG'
shuka.plot_scat_split_peak_height_bc_mass_relationships(plot_config, gain_type=gain_type)
# %%
scat_var = 'SCHG'
split_var = 'SPHG'

arc_asia_aqua.pdf_purely_scattering_properties(plot_config, scat_var=scat_var, split_var=split_var)


# %%
scat_var = 'SCHG'
arc_asia_aqua.pdf_gaussian_params(plot_config, scat_var=scat_var)

# %%
gain_type = 'HG'
arc_asia_aqua.pdf_bc_mass_scat_pkht(plot_config, gain_type=gain_type)

# %% 
gain_type = 'LG'
specific_subfolder = '21360201'
arc_asia_aqua.calc_scat_incand_ratio(plot_config, gain_type=gain_type, specific_subfolder=specific_subfolder)

# %%
gain_type = 'HG'
arc_asia_aqua.pdf_scat_incand_properties(plot_config, gain_type=gain_type)

# %% Going to make plots of coating test particles (using miniCast)

row_filter = ['SCLG'] # ['SCHG'] # This only matters if type_row_filter is 'exclusive'
type_row_filter = 'any_incand_scat' # options are 'exclusive' and 'any_incand_scat
saturated_filtering = True
rows_to_plot = None # [169840, 2775426, 2776148, 2779640]
num_rows_to_plot = 1 # For each test case
plot_all_channels = True
invert_SPLG = True
purely_scattering = False
specific_subfolder =  None

shift_by = 'Split2Center' # Options include: Unperturbed scat, Scat trace max and Splt2Center
plot_cross_section_info = True
method_str = 'method_1_str'

leo_range = [0.01, 0.99] # range of scattering trace to fit the unperturbed particle profile.
flexible_mu = False
flexible_B = False

mini_cast.plot_particle_trace_coating(plot_config,                                                 
                                               row_filter=row_filter,
                                               type_row_filter = type_row_filter,
                                               saturated_filtering = saturated_filtering,
                                               rows_to_plot=rows_to_plot, 
                                               num_rows_to_plot=num_rows_to_plot, 
                                               plot_all_channels=plot_all_channels, 
                                               invert_SPLG=invert_SPLG,
                                               purely_scattering=purely_scattering,
                                               specific_subfolder = specific_subfolder,
                                               
                                               plot_cross_section_info = plot_cross_section_info,
                                               shift_by=shift_by,
                                               method_str=method_str,
                                                
                                               leo_range=leo_range,
                                               flexible_mu=flexible_mu,
                                               flexible_B=flexible_B)

# %% Make histograms for scattering peak heights and BC diam for each mini cast test

hdf5_folder_str = 'coating_hdf5_folder'
coating_histogram_save_folder_str = 'coating_histogram_save_folder'

mini_cast.histogram_scatpkht_bcdiam(plot_config, hdf5_folder_str, coating_histogram_save_folder_str)

# %% Plot particles of interest from concavity test.
subfolder = '20240801'
row = 338467

trace_info.plot_single_particle_trace(plot_config, subfolder, row)

# %% Print out any diameter and peak height for any BC particle.
subfolder = '20240808'
row = 551495
trace_info.provide_BCdiam(plot_config, subfolder, row)

# %% Print out any property specificed for any particle
subfolder = '20240801'
row = 338467
desired_property = 'Classification_DoublePeak_Concavity_Scat'
trace_info.any_particle_property(plot_config, subfolder, row, desired_property)
# %% Before determining concavity and everything like that, I need to identify valid particles for each channel.
# Create flag where all scat parameters (Fit offset, peak ht, peak pos, fwhm, peak start, peak end, sig at incand, maxb4incand peak height, max b4 incand pos, half rise, half decay)
# and all incand parameters (offset, peak ht, peak pos, peak start, peak end, half rise, half decay)
# are not NaN
trace_info.valid_scat_incand_flag(plot_config)
# %% Histogram of size versus coincident peaks - debug mode to make sure it's working correctly.
n_bins = 43 # Ensures 10 nm wide bins
diam_range=[70, 500] 
n_sample=5
stop_after = 1
start_index = 100
time_tol = 1
fract_type = 'incandescent and scattering'
# concavity.histogram_coincident_incand_scat_debug(plot_config, n_bins, diam_range=diam_range, n_sample=n_sample, stop_after = stop_after, start_index = start_index)
concavity.histogram_coincident_incand_scat_peaks(plot_config, n_bins, diam_range=diam_range, time_tol=time_tol, fract_type = fract_type)

# %% Create concavity flag for scattering traces.
specific_subfolder = None
slope_ratio = 0.2
concavity.create_scat_double_peak_concavity_classification(plot_config, 
                                                           specific_subfolder = specific_subfolder,
                                                           slope_ratio = slope_ratio)
# %% Do not think the logic is working correctly in the above function. Created debug functions:
specific_subfolder = '20240801'
indices = [338431, 338446, 338467, 338547, 338560]
slope_ratio = 0.2
concavity.debug_scat_double_peak_concavity_flag(plot_config, 
                                                specific_subfolder=specific_subfolder, 
                                                indices=indices,
                                                slope_ratio = slope_ratio)

# %% Check concavity, coincidence, and double peak bits.
subfolder = '20240528'
row = 1502657
slope_ratio = 0.5
window_for_concavity_test = 1
upsample_factor = 3
concavity.plot_debug_particle(plot_config, subfolder, row, slope_ratio = slope_ratio,
                              window_for_concavity_test = window_for_concavity_test,
                              upsample_factor = upsample_factor)
# %% Plot individual particles based on concavity and coincidence (or both) flags
specific_subfolder = None
type_flag = 'concavity' # options are 'concavity', 'coincidence', and 'coincidence and concavity'
scat_var = 'SCHG'
n_to_plot = 10
trace_info.plot_coincident_concavity_particles(plot_config, specific_subfolder = specific_subfolder, type_flag=type_flag, scat_var=scat_var, n_to_plot=n_to_plot)

