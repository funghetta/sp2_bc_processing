# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 17:08:11 2025

@author: eedward5
"""

import os
import numpy as np
import import_ICARTT
import pandas as pd
import pysp2
import json

import ZB_PSL_gather_all_PSL_data_compare_laser_power as psl
import ZC_SP2_CPC_detection_efficiency as det_eff
import ZD_Classification_recalculate_scat_BC_size_mass_distributions_combine_nc_file as distr
import psutil
print(f"Available RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")
hdf5_folder = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate"
# %%
plot_config = {
    'hdf5_folder': r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate",    
    'psl_blank_time_series_png_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\PSL Power Calculations',
    'test_flight_main_folder': r'D:\ARCSIX\Test Flights',
    
    'hk_histogram_png_save_folder': r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Histograms\HK Vars',
    
    'ch_string_map': {
        'ch1':'BBHG',
        'ch5':'BBLG',
        'ch2':'NBHG',
        'ch6':'NBLG',
        'ch0':'SCHG',
        'ch4':'SCLG',
        'ch3':'SPLG',
        'ch7':'SPHG'
        },
    
    'min_peak_heights': {
        'SCHG': 3300,
        'SCLG': 330,
        'BBHG': 900,
        'BBLG': 3000
    },
    
    'PSL_blank_test_flight_map': {
        '20240517': {'time_range': [72817, 73040], 'psl_diam_str': '1000'},
        '20240521': {'time_range': [55950, 56290], 'psl_diam_str': '300'}
        },
    
    'PSL_blank_RF_map': {
        '20240605': [40830, 40985],
        '20240606': [40920, 41075],
        '20240613': [40613, 40923],
        '20240725': [42257, 42613],
        '20240729': [41598, 41828],
        '20240730': [40982, 41201],
        '20240801': [41517, 41721],
        '20240802': [41581, 42048],
        '20240807': [40551, 40811],
        '20240808': [40601, 40843],
        '20240809': [41056, 41352],
        '20240815': [40929, 41222],
        },
    
    'PSL_exact_times': {
        '20240613': [40613, 40923],
        '20240725': [42257, 42613],
        '20240729': [41598, 41828],
        '20240730': [40982, 41201],
        '20240801': [41517, 41721],
        '20240802': [41581, 42048],
        '20240807': [40551, 40811],
        '20240808': [40601, 40843],
        '20240809': [41056, 41352],
        '20240815': [40929, 41222],
        },
    
    'PSL_power_map_to_220': {
        '150': 0.099,
        '200': 0.58,
        '269': 3.26,
        '300': 6.2,
        '400': 30.8,
        '1000': 4517
        },
    
    'power_calc_constants': {
        'R1': 49900,
        'Gain_2': {'ch0': 20, 'ch4': 2},
        'Responsivity': {'ch0': 12, 'ch4': 12, 'ch3': 15, 'ch7': 15},
        'LSB': 0.305
        },
        
    'housekeeping_var_bin_ranges': {'YAGPower_V': (3,5),
                                    'YAGCrystalTemp_C': (10,31),
                                    'PumpLaserTECTemp': (27,32),
                                  'PumpLaserCurrentSP': (1500,4000),
                                  'PumpDiodePower_V': (1,4),
                                  'LaserTemp_V': (0.7,0.9),
                                  'LaserTempSP_C': (29,31),
                                  'LaserTECSP': (0.7,0.9),
                                  'DutyCycle_perc': (50,100)},
    
    'diam_to_mass_coefs': { 
        'Aquadag': [-0.096, 0.00422, -4.82e-5, 6.26e-7, -5.65e-10, -1.99e-13, 3.8e-16], # Based on Gysel (2011) www.atmos-meas-tech.net/4/2851/2011/ doi:10.5194/amt-4-2851-2011
        'Fullerene soot': [-0.298, 0.01055, -1.071e-4, 8.97e-7, -1.441e-9, 1.412e-12, -8.53e-16, 2.16e-19]
        }
}

# %% I want to plot a 6-panel figure showing a histogram of peak heights for each PSL test in the 11/06/2024 folder.
psl_netcdf_file = r"D:\ARCSIX\Data\PSL Fullerene Aquadag 20250919\combined_sp2b_PSL Fullerene Aquadag 20250919.nc"
plot_title = 'PSL test on 20250919'
diams = [300]
normalize=True
bins = 1000
bin_range = (0, 62910)
ch = 'ch4'
skip = 10
psl.hist_peak_ht_psl_diam(plot_config, psl_netcdf_file, plot_title, diams, normalize=normalize, bins=bins, bin_range=bin_range, ch=ch, skip=skip)

# %% Now for each peak value, calculate the laser power relative to 220 nm PSL. Use SCLG
psl_diam = [150, 200, 220, 250, 300, 350, 400, 450, 500, 550, 600]
power_rel_220 = [0.099, 0.58, 1, 2.1, 6.2, 15, 30.8, 56.4, 97.7, 167, 272]
max_size = 350
psl.fit_power_law_pslsize_220power(psl_diam, power_rel_220, max_size=max_size)

# %% Now plot histograms of power converted to nw/220 nm PSL
psl_netcdf_file = r"D:\ARCSIX\Data\PSL Fullerene Aquadag 20250919\combined_sp2b_PSL Fullerene Aquadag 20250919.nc"
plot_title = 'PSL test on 20250919'
diams = [300]
normalize=True
bins = 100
ch = 'ch4'
skip = 5
bin_range = (0, 1000)
psl.calc_power_plot_histogram(plot_config, psl_netcdf_file, plot_title, diams, normalize=normalize, bins=bins, bin_range=bin_range, ch=ch, skip=skip)

# %% Want to make time series and histogram of SCLG peak heights during flights
psl_diam_str = '300'
bins = 1000
pkht_bin_range = (0, 15000)
pwr_bin_range = (0,700)
save_fig = True
psl.time_series_during_blank_psl_tests(plot_config, psl_diam_str=psl_diam_str, 
                                       bins=bins, pkht_bin_range=pkht_bin_range, 
                                       pwr_bin_range=pwr_bin_range, save_fig=save_fig)
# %% I now want to make a similar histogram/time series for the test flights on 05/17/2024 and 05/21/2024.
# however, the time is in a very different format than seconds past midnight. I'd like to try and convert time for 
# them so that I can use them like I'm using the seconds past midnight data in the ARCSIX flight HDF files.
main_folder = r'D:\ARCSIX\PSL Detection Efficiency Test 20250828'
specific_subfolder = '20250828'

psl.convert_sp2b_time_to_spm(main_folder, specific_subfolder=specific_subfolder)

# %% Plot histograms for test flights
bins = 1000
pkht_bin_range = (0, 15000)
pwr_bin_range = (0,700)
save_fig = True
psl.test_flight_time_series_during_blank_psl_tests(plot_config,bins=bins, pkht_bin_range=pkht_bin_range, 
                                       pwr_bin_range=pwr_bin_range, save_fig=save_fig)

# %% Histograms of housekeeping variables
bins = 10
psl.sp2_housekeeping_histograms(plot_config, bins=bins)

# %% Look for differences in .ini files since there are so many from 01/01/2009 from SP2.
# Result: All .ini files are identical.
text_file_directory = r'D:\20090101\INI text'
psl.compare_text_files_in_folder(text_file_directory)

# %% Need to open csv file with the CPC concentration from the lab test.
cpc_excel_file_0909 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250909\CPC 3772 20250909 - Copy.xlsx"
sheet_name_0909 = 'CPC 3772 20250909 - Copy'
cpc_data_0909 = pd.read_excel(cpc_excel_file_0909, sheet_name=sheet_name_0909)

cpc_excel_file_0829 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250829\CPC 3772 20250829 - Copy.xlsx"
sheet_name_0829 = 'CPC 3772 20250829 - Copy'
cpc_data_0829 = pd.read_excel(cpc_excel_file_0829, sheet_name=sheet_name_0829)

cpc_excel_file_0919 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250919\CPC 3772 20250919.xlsx"
sheet_name_0919 = 'CPC 3772 20250919'
cpc_data_0919 = pd.read_excel(cpc_excel_file_0919, sheet_name=sheet_name_0919)

# %% Open start, end, and start PSL tests from 20250828 and 20250829 to plot peak heights and laser power.
filepath_20241106 = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\SP2\Igor\Calibration\LaRC Scattering Lab Test\Raw Data\SP2_Calibration_Nov_06_2024_ELE\PSL\NetCDF\combined_sp2b_20241106_PSL.nc"
filepath_20250828 = r"D:\ARCSIX\Data\PSL Detection Efficiency Tests\20250828\Processed Combined NC Files\combined_sp2b_20250828.nc"
filepath_20250829 = r"D:\ARCSIX\Data\PSL Detection Efficiency Tests\20250829\combined_sp2b_20250829.nc"
filepath_20250909 = r"D:\ARCSIX\Data\PSL Detection Efficiency Tests\20250909\combined_sp2b_20250909.nc"
start_range_0828 = (0,100281)
end_range_0828 = (174278, None)

normalize = True 
bins = 100
pkht_bin_range = (0,15000)
pwr_bin_range = (0, 700) 
ch='ch4' 
skip=5
psl_diam = '300'

psl.lab_test_psl_pkht_pwr(plot_config, filepath_20250828, filepath_20250829, 
                          filepath_20250909, filepath_20241106, start_range_0828, 
                          end_range_0828, normalize=normalize, 
                          bins=bins, pkht_bin_range = pkht_bin_range, 
                          pwr_bin_range = pwr_bin_range, ch=ch, skip=skip, psl_diam = psl_diam)


# %% Need to plot a time series of CPC and SP2 data so that I can get any time delays in the data.
aquadag_diams = [44, 50, 74, 98, 126, 141, 158, 169, 181, 203, 222]
aquadag_masses = det_eff.diam_to_mass(aquadag_diams, plot_config['diam_to_mass_coefs']['Aquadag'])
fullerene_diams = [47, 51, 70, 94, 124, 141, 158, 169, 182, 205, 225]
fullerene_masses = det_eff.diam_to_mass(fullerene_diams, plot_config['diam_to_mass_coefs']['Fullerene soot'])
sp2_filepath = r"D:\ARCSIX\Data\PSL Fullerene Aquadag 20250919\combined_sp2b_PSL Fullerene Aquadag 20250919.nc"
pkht_bin_ranges = [(900,42000),(90,5000)] # for ch1 and ch5, respectively
min_pkhts = [900, 90]
bins=1000
normalize=True 
skip=5

aquadag_row_num = 3
aquadag_column_num = 4

fullerene_row_num = 3
fullerene_column_num = 4

det_eff.sp2_pkrange_per_diam_aquadag_fullerene(sp2_filepath, aquadag_diams, aquadag_masses,
                             fullerene_diams=fullerene_diams, fullerene_masses=fullerene_masses,
                             aquadag_row_num = aquadag_row_num, aquadag_column_num = aquadag_column_num,
                             fullerene_row_num = fullerene_row_num, fullerene_column_num = fullerene_column_num,
                             pkht_bin_ranges=pkht_bin_ranges, min_pkhts=min_pkhts, 
                             bins=bins, normalize=normalize, skip=skip)
# %% Make AmmSO4 plot.
sp2_filepath = r"D:\ARCSIX\Data\ARCSIX Research Flights\Raw from SP2\Concatenated PySP2 NetCDF\combined_sp2b_Scattering Calibration 202411.nc"
ammso4_diams = [80, 90, 100, 120, 140, 150, 160, 180, 190, 200, 210, 220, 225, 240,
                250, 275, 280, 300, 325, 350]
skip=0
det_eff.sp2_pkrange_per_diam_ammso4(sp2_filepath, ammso4_diams, skip=skip)

# %% Need to get the housekeeping data.
hk_filepath_0909 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250909\Raw sp2b files\20250909101417.hk"
hk_data_0909 = pysp2.io.read_hk_file(hk_filepath_0909)

hk_filepath_0829 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250829\Raw sp2b files\20250829130146.hk"
hk_data_0829 = pysp2.io.read_hk_file(hk_filepath_0829)

hk_filepath_0919 = r"D:\ARCSIX\Data\PSL Fullerene Aquadag\20250919\Raw sp2b files\20250919120903.hk"
hk_data_0919 = pysp2.io.read_hk_file(hk_filepath_0919)
# %% Going to calculate the number of BC particles in a given peak height range for each diam test.
diam_peak_ht_range_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\JSON files\diam_pkht_ranges_det_eff.json"
specific_folder = '20250919'
pkht_thresholds = {'ch1': 900, 'ch5': 90}

with open(diam_peak_ht_range_filepath, "r") as f:
    all_maps = json.load(f)
    
if specific_folder in all_maps:
    diam_to_pkht_range_map = all_maps[specific_folder]
else:
    raise KeyError(f"No mapping found for {specific_folder}")

sp2_filepaths = {    
    "0919": r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250919.h5"
    }

cpc_data_dict = {
    "0919": cpc_data_0919
}

hk_data_dict = {
    "0919": hk_data_0919
}


fig_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\SP2 Detection Efficiency\SP2 CPC time series'
   
# cpc_sp2_results = det_eff.bc_in_pkht_rng_each_second(sp2_filepaths,
#                                                      cpc_data_dict, 
#                                                      hk_data_dict,
#                                                      diam_to_pkht_range_map, 
#                                                      fig_filepath, pkht_thresholds)
cpc_sp2_results = det_eff.bc_in_pkht_rng_each_second_hdf(sp2_filepaths,
                                                     cpc_data_dict, 
                                                     hk_data_dict,
                                                     diam_to_pkht_range_map, 
                                                     fig_filepath, pkht_thresholds)

# det_eff.aquadag_fullerene_pkht_histograms(sp2_filepaths, fig_map, fig_filepath)
# %%
fig_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\SP2 Detection Efficiency\SP2 CPC time series\90_ 900 threshold\Smooth_stats'
date_str = '20250919'
def_eff_stats_summary = det_eff.process_detection_efficiency(cpc_sp2_results, fig_filepath, date_str, smooth_window=5)

# %% Looking at Aquadag calibration back in February 2024 (before Asia AQ)
sp2_filepath = r"D:\ARCSIX\Data\ARCSIX Research Flights\Raw from SP2\SP2B Data\21360201\combined_sp2b_21360201.nc"
aquadag_diams = [80, 100, 120, 150, 175, 200, 220, 250, 275]
aquadag_masses = det_eff.diam_to_mass(aquadag_diams, plot_config['diam_to_mass_coefs']['Aquadag'])
aquadag_row_num = 3
aquadag_column_num = 3 
bins = 1000
y_max_vals = [0.0008, 0.004]

det_eff.sp2_pkrange_per_diam_aquadag(sp2_filepath, aquadag_diams, aquadag_masses, 
                                     aquadag_row_num = aquadag_row_num, 
                                     aquadag_column_num = aquadag_column_num,
                                     y_max_vals = y_max_vals,
                                     bins = bins)

# %% Determine diameters for masses that I want to plot for detection efficiency.
masses = [0.05, 0.07, 0.19, 0.39, 0.77, 1.07, 1.47, 1.77, 2.17, 3, 3.9]
fullerene_diams = det_eff.mass_to_diam(masses, plot_config['diam_to_mass_coefs']['Fullerene soot'])
aquadag_diams = det_eff.mass_to_diam(masses, plot_config['diam_to_mass_coefs']['Aquadag'])
# %% Plot my lab data on top of the Schwarz et al (2010) data.
det_eff_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Detection_Efficiency_Info_for_Plotting.xlsx"
det_eff.plot_det_eff_info_on_shuka_2010_figs(det_eff_excel_filepath)

# %% Plot all incand and CPC detection efficiency
det_eff_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Detection_Efficiency_Info_for_Plotting.xlsx"
sheet_name = 'Aq FS All diams 20250919'
det_eff.plot_det_eff_info_on_shuka_2010_figs_all_incand(det_eff_excel_filepath, sheet_name=sheet_name)

# %% Convert 09192025 nc file to hdf file.
netcdf_folder = r'D:\ARCSIX\Data\PSL Fullerene Aquadag\NC files to convert'
hdf_folder = r'D:\ARCSIX\Data\PSL Fullerene Aquadag\HDF files'

distr.convert_netcdf_to_hdf(netcdf_folder, hdf_folder)
# %% Compare incandescent particle counts to purely scattering particle counts during each detection efficiency test.
hdf_folder = r'D:\ARCSIX\Data\PSL Fullerene Aquadag\HDF files'
diam_peak_ht_range_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Scripts\diam_pkht_ranges_det_eff.json"
specific_folder = '20250919'
settings_dict = {
    'ch0': # SCHG
        {
            'Lower': 330, 
            'Higher': 3000,
            'bit_position': 1
         },
    'ch1': # BBHG
        {
            'Lower': 40,
            'Higher': 900,
            'bit_position': 2
        },
    'ch4': # SCLG
        {
            'Lower': 33, 
            'Higher': 300,
            'bit_position': 4
        },
    'ch5': # BBLG
        {
            'Lower': 20, 
            'Higher': 90,
            'bit_position': 8
        }
    }

saturation_pkht = 61000

distr.add_classification_saturation_valid_to_hdf_files(hdf_folder, settings_dict, saturation_pkht)

# %% Look at desired SP2 range counts, purely scattering counts, any incandescent counts,
# and the CPC counts.

with open(diam_peak_ht_range_filepath, "r") as f:
    all_maps = json.load(f)
    
if specific_folder in all_maps:
    diam_to_pkht_range_map = all_maps[specific_folder]
else:
    raise KeyError(f"No mapping found for {specific_folder}")

sp2_filepaths = {    
    "0919": r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250919.h5"
    }

cpc_data_dict = {
    "0919": cpc_data_0919
}

hk_data_dict = {
    "0919": hk_data_0919
}


fig_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\SP2 Detection Efficiency\SP2 CPC time series\Scat_Incand'
   
cpc_sp2_results = det_eff.time_ser_incand_purely_scat_count_ea_det_eff_test(sp2_filepaths,
                                                     cpc_data_dict, 
                                                     hk_data_dict,
                                                     diam_to_pkht_range_map, 
                                                     fig_filepath, settings_dict)

# %% Look at counts from any DMA size in 9/19/2025 data:
hdf_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20250919.h5"
fig_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\SP2 Detection Efficiency\SP2 CPC time series\Scat_Incand\All diams'
   
cpc_sp2_results = det_eff.time_ser_incand_purely_scat_count_ea_det_eff_test_hdf(hdf_file,
                                                     cpc_data_0919, 
                                                     hk_data_0919,
                                                     fig_filepath)
# %% Now want to plot time series showing the typical value of detection efficiency throughout the test
# Now when using total incandescent counts.

fig_filepath = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\SP2 Detection Efficiency\SP2 CPC time series\Scat_Incand'
date_str = '20250919'
sp2_n_conc_str = 'Any_incand_numb_conc'

det_eff.process_detection_efficiency(cpc_sp2_results, fig_filepath, date_str, sp2_n_conc_str=sp2_n_conc_str)