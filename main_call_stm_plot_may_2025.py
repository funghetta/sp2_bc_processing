# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 10:01:11 2025

@author: eedward5

Plot calls for the ARCSIX science team meeting in May 2025
"""
import numpy as np
import Y_Ratio_plots_time_series_poster_prep_ARCSIX_STM_2025 as stm_plot
# %% Plot time series and histograms of parameters I want to put in the ratio scatter plot (see below)
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
output_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\SP2 CN AMS ATOF Time Series'
default_ranges = {
    'bhbl': [0, 20],
    'shsl': [0, 150],
    'ratio_bhbl_shsl': [0, 0.5],
    'cn': [0, 3000],
    'cn_nonvol': [0, 500],
    'total_ams_mass': [0, 4],
    'org_AMS': [-1, 7],
    'so4_AMS': [-0.1, 3],
    'ratio_AMS': [0, 40],
    'ratio_CN_nonvol': [0, 1],
    'soot_frac': [0, 0.3],
    'aged_smoke_frac': [0, 1],
    'h2so4_frac': [0, 1],
    'ratio_ATOF': [0, 5]
    }
stm_plot.plot_flight_diagnostics(netcdf_folder, output_folder, default_ranges)
# %% Use science team meeting file to plot time series for each flight and add information about frac scattering + incandescence to N incandescence.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
output_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Time Series\SP2 CN AMS ATOF Frac IncandScat Time Series"
default_ranges = {
    'bhbl': [0, 20],
    'shsl': [0, 150],
    'ratio_bhbl_shsl': [0, 0.5],
    'cn': [0, 3000],
    'cn_nonvol': [0, 500],
    'total_ams_mass': [0, 4],
    'org_AMS': [-1, 7],
    'so4_AMS': [-0.1, 3],
    'ratio_AMS': [0, 40],
    'ratio_CN_nonvol': [0, 1],
    'aged_smoke_frac': [0, 1],
    'h2so4_frac': [0, 1],
    'ratio_ATOF': [0, 5],
    'frac_incand_scat': [0, 1],
    'n_incand': [0, 20], # For time series
    'n_incand_scat': [0, 10], # For time series
    'n_incand_full': [0, 20], # For histogram
    'n_incand_scat_full': [0, 10] # For histogram
    }
stm_plot.plot_flight_diagnostics_incand_scat_frac(netcdf_folder, output_folder, default_ranges)
# %% Plot ratio scatter plot of CN nonvol and total, incandescent and purely scattering ratio, and org:SO4 or soot:sulfuric acid ratio.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
default_ranges = {
    'ratio_bhbl_shsl': [0, 0.75],
    'ratio_AMS': [0, 10],
    'ratio_CN_nonvol': [0, 0.75],
    'ratio_ATOF': [0, 0.6]
    }
stm_plot.plot_ratios_by_deployment(netcdf_folder, default_ranges)

# %% Plot CO vs BC mass.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
plot_params = {
    'color_var_range': [0, 1500],
    'BC_lim': [0, 150],
    'CO_lim': [50, 250],
    'x_label': 'BC (ng m$^{-3}$)',
    'y_label': 'CO (ppb)',
    'color_var_label': 'CN > 10 nm (cm $^{-3}$)',
    'fs': 12,
    'fs2': 12
    }

stm_plot.scatter_BC_CO_colored_by_var(netcdf_folder, plot_params)

# %% Function to determine concentration bins for different lognormal distributions that I will then create PDF plots for.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
vars_to_bin = ['BHBL_BCNumb_lognorm_distr_cm3_STP', 
               'BHBL_BCMass_real_lognorm_distr_ugm3_STP', 
               'SCLG_ScatNumb_lognorm_distr_cm3_STP']

conc_bin_dict = stm_plot.conc_bins_for_pdfs(netcdf_folder, vars_to_bin)

conc_bin_dict['BHBL_BCMass_real_lognorm_distr_ugm3_STP'] = np.linspace(0, 0.1, 100)

# %% Plot 10th, 25th, 50th, 75th, and 90th percentile distributions for each flight.

netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
plot_params = {
    'vars_to_bin': {'BHBL_BCNumb_lognorm_distr_cm3_STP': {
        'conc_bins': conc_bin_dict['BHBL_BCNumb_lognorm_distr_cm3_STP'],
        'x_label': 'D_${p}$ (nm)',
        'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
        'title': 'Statistics for incand num distr'
        },
        'BHBL_BCMass_real_lognorm_distr_ugm3_STP': {
            'conc_bins': conc_bin_dict['BHBL_BCMass_real_lognorm_distr_ugm3_STP'],
            'x_label': 'D_${p}$ (nm)',
            'y_label': 'dM/dlogD$_p$ (µg m$^{-3}$)',
            'title': 'Statistics for incand mass distr'
            },
        'SCLG_ScatNumb_lognorm_distr_cm3_STP': {
            'conc_bins': conc_bin_dict['SCLG_ScatNumb_lognorm_distr_cm3_STP'],
            'x_label': 'D_${p}$ (nm)',
            'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
            'title': 'Statistics for scatt num distr'
            },  
        },
    'percentiles': [10, 25, 50, 75, 90],
    'percentile_labels': ['10th', '25th', '50th', '75th', '90th']
    }

stm_plot.percentile_distr_mass_size_each_flight(netcdf_folder, plot_params)

# %% Plot probability density function of size and mass distributions for each flight
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'

plot_params = {
    'vars_to_bin': {'BHBL_BCNumb_lognorm_distr_cm3_STP': {
        'conc_bins': conc_bin_dict['BHBL_BCNumb_lognorm_distr_cm3_STP'],
        'pdf_color_range': [0, 0.02],
        'color_label': 'Probability',
        'x_label': 'D$_{p}$ (nm)',
        'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
        'title': 'PDF of incandescent particle size distribution'
        },
        'BHBL_BCMass_real_lognorm_distr_ugm3_STP': {
            'conc_bins': conc_bin_dict['BHBL_BCMass_real_lognorm_distr_ugm3_STP'],
            'pdf_color_range': [0, 0.02],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dM/dlogD$_p$ (ng m$^{-3}$)',
            'title': 'PDF of incandescent particle mass distribution'
            },
        'SCLG_ScatNumb_lognorm_distr_cm3_STP': {
            'conc_bins': conc_bin_dict['SCLG_ScatNumb_lognorm_distr_cm3_STP'],
            'pdf_color_range': [0, 0.02],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
            'title': 'PDF of purely scattering particle size distribution'
            },  
        }
    }

stm_plot.pdf_mass_size_each_flight(netcdf_folder, plot_params)

# %% Plot probability density function of size and mass distributions for each flight
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'

plot_params = {
    'alt_bins': [0, 1000, 2000, 5000, np.inf],
    'vars_to_bin': {'BHBL_BCNumb_lognorm_distr_cm3_STP': {
        'conc_bins': conc_bin_dict['BHBL_BCNumb_lognorm_distr_cm3_STP'],
        'pdf_color_range': [0, 0.02],
        'color_label': 'Probability',
        'x_label': 'D$_{p}$ (nm)',
        'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
        'title': 'PDF of incandescent particle size distribution'
        },
        'BHBL_BCMass_real_lognorm_distr_ugm3_STP': {
            'conc_bins': conc_bin_dict['BHBL_BCMass_real_lognorm_distr_ugm3_STP'],
            'pdf_color_range': [0, 0.01],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dM/dlogD$_p$ (ng m$^{-3}$)',
            'title': 'PDF of incandescent particle mass distribution'
            },
        'SCLG_ScatNumb_lognorm_distr_cm3_STP': {
            'conc_bins': conc_bin_dict['SCLG_ScatNumb_lognorm_distr_cm3_STP'],
            'pdf_color_range': [0, 0.02],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
            'title': 'PDF of purely scattering particle size distribution'
            }
        }
    }

stm_plot.pdf_mass_size_deployment_alt(netcdf_folder, plot_params)

# %% Now plot diagnostic figure given research flight and period of interest.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
uhsas_min_diam = 60
uhsas_max_diam = 1000
num_bins = 20
uhsas_new_bin_edges = np.logspace(np.log10(uhsas_min_diam), np.log10(uhsas_max_diam), num=num_bins+1)
uhsas_new_bin_midpts = np.sqrt(uhsas_new_bin_edges[1:] * uhsas_new_bin_edges[:-1])

output_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Composite Flight Figure and Periods of Interest'
fims_properties = {'midpt_diams_nm': [10.0000, 11.5164, 13.2627, 15.2738, 17.5899, 20.2571, 23.3289, 26.8664, 30.9403, 35.6320, 41.0351, 47.2575, 54.4235, 62.6761, 72.1802, 83.1253, 95.7302, 110.2464, 126.9639, 146.2163, 168.3880, 193.9219, 223.3276, 257.1923, 296.1921, 341.1057, 392.8299, 452.3974, 520.9976, 600.0000],
                   'fims_dlogDp': 0.061}
uhsas_properties = {'bin_edges_nm': uhsas_new_bin_edges[2:],
                     'bin_midpt_diams_nm': uhsas_new_bin_midpts[2:]}

plot_params = {
    'BHBL_BCNumb_lognorm_distr_cm3_STP': {
        'conc_bins': conc_bin_dict['BHBL_BCNumb_lognorm_distr_cm3_STP'],
        'pdf_color_range': [0, 0.02],
        'color_label': 'Probability',
        'x_label': 'D$_{p}$ (nm)',
        'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
        'title': 'PDF of incandescent particle size distribution'
        },
    'BHBL_BCMass_real_lognorm_distr_ugm3_STP': {
            'conc_bins': conc_bin_dict['BHBL_BCMass_real_lognorm_distr_ugm3_STP'],
            'pdf_color_range': [0, 0.02],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dM/dlogD$_p$ (ng m$^{-3}$)',
            'title': 'PDF of incandescent particle mass distribution'
            },
    'SCLG_ScatNumb_lognorm_distr_cm3_STP': {
            'conc_bins': conc_bin_dict['SCLG_ScatNumb_lognorm_distr_cm3_STP'],
            'pdf_color_range': [0, 0.02],
            'color_label': 'Probability',
            'x_label': 'D$_{p}$ (nm)',
            'y_label': 'dN/dlogD$_p$ (cm$^{-3}$)',
            'title': 'PDF of purely scattering particle size distribution'
            },  
        }

default_ranges = {
    'bhbl': [0, 20],
    'shsl': [0, 150],
    'ratio_bhbl_shsl': [0, 0.5],
    'cn': [0, 3000],
    'cn_nonvol': [0, 500],
    'total_ams_mass': [0, 4],
    'org_AMS': [-1, 7],
    'so4_AMS': [-0.1, 3],
    'ratio_AMS': [0, 40],
    'ratio_CN_nonvol': [0, 1],
    'soot_frac': [0, 0.3],
    'aged_smoke_frac': [0, 1],
    'h2so4_frac': [0, 1],
    'ratio_ATOF': [0, 5],
    'fims': [0, 800],
    'uhsas': [0, 800],
    'co': [80, 210],
    'y_range_sd': [10, 1000]
    }

date_rf_map = {
    'RF01': '20240528',
    'RF02': '20240530',
    'RF03': '20240531',
    'RF04': '20240603',
    'RF05': '20240605',
    'RF06': '20240606',
    'RF07': '20240607',
    'RF08': '20240610',
    'RF09': '20240611',
    'RF10': '20240613',
    'RF11': '20240725',
    'RF12': '20240729',
    'RF13': '20240730',
    'RF14': '20240801',
    'RF15': '20240802',
    'RF16': '20240807',
    'RF17': '20240808',
    'RF18': '20240809',
    'RF19': '20240815',
    'RF20': '20240816'
    }
# periods_of_interest = {
    # 'RF01': [
    #     ['15:15', '16:10']
    #     ],
    # 'RF03': [
    #     ['15:15', '17:00']
    #     ],
    # 'RF04': [
    #     ['13:15', '13:40'],
    #     ['13:50', '13:58'],
    #     ['15:40', '15:46'],
    #     ['16:05', '16:15']
    #     ],
    # 'RF05': [
    #     ['13:55', '14:05'],
    #     ['15:50', '16:40'],
    #     ],
    # 'RF06': [
    #     ['11:00', '11:15'],
    #     ['13:30', '14:30'],
    #     ['16:10', '16:50'],
    #     ['18:20', '18:45']
    #     ],
    # 'RF07': [
    #     ['13:15', '13:30'],
    #     ['16:00', '16:30'],
    #     ['18:30', '18:45']
    #     ],
    # 'RF08': [
    #     ['12:45', '13:45']
    #     ],
    # 'RF11': [
    #     ['14:20', '14:45'],
    #     ['16:45', '18:00']
    #     ],
    # 'RF15': [
    #     ['11:25', '12:10'],
    #     ['16:30', '18:00'],
    #     ['18:45', '19:20']
    #     ],
    # 'RF16': [
    #     ['11:30', '13:15']
    #     ],
    # 'RF19': [
    #     ['14:15', '15:10']
    #     ]
    # }
    
periods_of_interest = {
    
    'RF15': [
        ['17:06', '17:17']
        ]
    }

stm_plot.plot_composite_flight_figure(netcdf_folder, output_folder, fims_properties, uhsas_properties, plot_params, default_ranges, date_rf_map, periods_of_interest)

# %% Take the periods above, and get the aircraft time, altitude, latitude, and longitude every 5 minutes during the period of interest
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
output_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Output CSV Files'
stm_plot.create_csv_for_backtrajectories(netcdf_folder, output_folder, date_rf_map, periods_of_interest)

# %% Now organize the back trajectory information 
backtrajectory_text_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Pysplit\Output from pysplit as text\ARCSIX STM 2025_output_from_pysplit as text\ARCSIX STM 2025'
output_png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Backtrajectories\Time Step'
# alt_range = [0, 7000]
color_var = 'Backtrajectory Hour'
color_range = [0, 300] # for time step
color_label = 'Backtrajectory time step (hour)'
fs = 12

grouped_files = stm_plot.group_backtrajectory_files(backtrajectory_text_folder, date_rf_map, periods_of_interest)
stm_plot.plot_backtrajectories_per_period_of_interest(grouped_files, backtrajectory_text_folder, color_range, color_var, color_label, output_png_folder, fs)

# %% Make composite figure with more zoomed in time series size distributions as opposed to PDFs and the flight map.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
uhsas_min_diam = 60
uhsas_max_diam = 1000
num_bins = 20

uhsas_new_bin_edges = np.logspace(np.log10(uhsas_min_diam), np.log10(uhsas_max_diam), num=num_bins+1)
uhsas_new_bin_midpts = np.sqrt(uhsas_new_bin_edges[1:] * uhsas_new_bin_edges[:-1])

output_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Composite Flight Figure and Periods of Interest\With CO Reverse Colorbar'
fims_properties = {'midpt_diams_nm': [10.0000, 11.5164, 13.2627, 15.2738, 17.5899, 20.2571, 23.3289, 26.8664, 30.9403, 35.6320, 41.0351, 47.2575, 54.4235, 62.6761, 72.1802, 83.1253, 95.7302, 110.2464, 126.9639, 146.2163, 168.3880, 193.9219, 223.3276, 257.1923, 296.1921, 341.1057, 392.8299, 452.3974, 520.9976, 600.0000],
                   'fims_dlogDp': 0.061}
uhsas_properties = {'bin_edges_nm': uhsas_new_bin_edges[2:],
                     'bin_midpt_diams_nm': uhsas_new_bin_midpts[2:]}

# For biomass burning on RF19: 
default_ranges = {
    'bhbl': [0, 20],
    'shsl': [0, 120],
    'ratio_bhbl_shsl': [0, 0.5],
    'cn': [0, 3000],
    'cn_nonvol': [0, 500],
    'total_ams_mass': [0, 30],
    'org_AMS': [-1, 7],
    'so4_AMS': [-0.1, 3],
    'ratio_AMS': [0, 20],
    'ratio_CN_nonvol': [0, 1],
    'soot_frac': [0, 0.3],
    'aged_smoke_frac': [0, 0.5],
    'h2so4_frac': [0, 1],
    'ratio_ATOF': [0.2, 0.5],
    'fims': [0, 800],
    'uhsas': [0, 800],
    'incandescence': [0, 120],
    'scattering': [0, 600],
    'co': [80, 250],
    'y_range_sd': [10, 1000]
    }

# Then modified for RF15:    

# default_ranges = {
#     'bhbl': [0, 20],
#     'shsl': [0, 150],
#     'ratio_bhbl_shsl': [0, 0.5],
#     'cn': [0, 3000],
#     'cn_nonvol': [0, 500],
#     'total_ams_mass': [0, 4],
#     'org_AMS': [-1, 7],
#     'so4_AMS': [-0.1, 3],
#     'ratio_AMS': [0, 20],
#     'ratio_CN_nonvol': [0, 1],
#     'soot_frac': [0, 0.3],
#     'aged_smoke_frac': [0, 0.5],
#     'h2so4_frac': [0, 1],
#     'ratio_ATOF': [0.2, 0.5],
#     'fims': [0, 800],
#     'uhsas': [0, 800],
#     'incandescence': [0, 80],
#     'scattering': [0, 400],
#     'co': [80, 210],
#     'y_range_sd': [10, 1000]
#     }

date_rf_map = {
    'RF01': '20240528',
    'RF02': '20240530',
    'RF03': '20240531',
    'RF04': '20240603',
    'RF05': '20240605',
    'RF06': '20240606',
    'RF07': '20240607',
    'RF08': '20240610',
    'RF09': '20240611',
    'RF10': '20240613',
    'RF11': '20240725',
    'RF12': '20240729',
    'RF13': '20240730',
    'RF14': '20240801',
    'RF15': '20240802',
    'RF16': '20240807',
    'RF17': '20240808',
    'RF18': '20240809',
    'RF19': '20240815',
    'RF20': '20240816'
    }

# periods_of_interest = {
#     'RF01': [
#         ['15:15', '18:00'] # Nares run
#         ],
#     'RF03': [
#         ['15:15', '17:00']
#         ],
#     'RF04': [
#         ['13:15', '13:40'],
#         ['13:50', '13:58'],
#         ['15:40', '15:46'],
#         ['16:05', '16:15']
#         ],
#     'RF05': [
#         ['13:55', '14:05'],
#         ['15:50', '16:40'],
#         ],
#     'RF06': [
#         ['11:00', '11:15'],
#         ['13:30', '14:30'],
#         ['16:10', '16:50'],
#         ['18:20', '18:45']
#         ],
#     'RF07': [
#         ['13:15', '13:30'],
#         ['16:00', '16:30'],
#         ['18:30', '18:45']
#         ],
#     'RF08': [
#         ['12:45', '13:45']
#         ],
#     'RF10': [
#         ['12:51', '14:25']
#         ],
#     'RF11': [
#         ['14:20', '14:45'],
#         ['16:45', '18:00']
#         ],
#     'RF14': [
#         ['13:06', '14:12']
#         ],
#     'RF15': [
#         ['11:25', '12:10'],
#         ['16:30', '18:00'],
#         ['18:45', '19:20']
#         ],
#     'RF16': [
#         ['11:30', '13:15']
#         ],
#     'RF19': [
#         ['14:15', '15:10']
#         ]
#     }

periods_of_interest = {
    
    'RF15': [
        ['17:06', '17:17']
        ]
    }

# periods_of_interest = {
    
#     'RF19': [
#         ['14:50', '15:00']
#         ]
#     }

expand_seconds = 600

stm_plot.plot_composite_flight_figure_more_sizedistr(netcdf_folder, output_folder, fims_properties, uhsas_properties, default_ranges, date_rf_map, periods_of_interest, expand_seconds=expand_seconds)
# %% Need to rebin the UHSAS data. Matt suggested decreasing the number of bins from 100 to 20.
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
uhsas_min_diam = 60
uhsas_max_diam = 1000
num_bins = 20

uhsas_new_bin_edges = np.logspace(np.log10(uhsas_min_diam), np.log10(uhsas_max_diam), num=num_bins+1)
uhsas_new_bin_midpts = np.sqrt(uhsas_new_bin_edges[1:] * uhsas_new_bin_edges[:-1])
uhsas_new_dlogDp = np.log10(uhsas_new_bin_edges[1:] / uhsas_new_bin_edges[:-1])

uhsas_old_bin_edges = [60, 61.73, 63.51, 65.34, 67.22, 69.16, 71.15, 
                                      73.21, 75.32, 77.49, 79.72, 82.02, 84.38, 86.82, 
                                      89.32, 91.89, 94.54, 97.27, 100.1, 103, 105.9, 
                                      109, 112.1, 115.3, 118.7, 122.1, 125.6, 129.2, 
                                      133, 136.8, 140.7, 144.8, 149, 153.3, 157.7, 
                                      162.2, 166.9, 171.7, 176.7, 181.8, 187, 192.4, 
                                      197.9, 203.6, 209.5, 215.5, 221.8, 228.2, 
                                      234.7, 241.5, 248.5, 255.6, 263, 270.6, 278.4, 
                                      286.4, 294.6, 303.1, 311.9, 320.9, 330.1, 339.6, 
                                      349.4, 359.5, 369.9, 380.5, 391.5, 402.8, 414.4, 
                                      426.3, 438.6, 451.3, 464.3, 477.7, 491.4, 505.6, 
                                      520.2, 535.2, 550.6, 566.5, 582.8, 599.6, 616.9, 
                                      634.6, 652.9, 671.8, 691.1, 711, 731.5, 752.6, 774.3, 
                                      796.6, 819.6, 843.2, 867.5, 892.5, 918.3, 944.7, 972, 1000]
uhsas_old_bin_midpts = [60.86, 62.62, 64.42, 66.28, 68.19, 70.16, 72.18, 74.26, 
                   76.4, 78.6, 80.87, 83.2, 85.6, 88.07, 90.61, 
                   93.22, 95.9, 98.67, 101.5, 104.4, 107.4, 110.5, 
                   113.7, 117, 120.4, 123.9, 127.4, 131.1, 134.9, 
                   138.8, 142.8, 146.9, 151.1, 155.5, 160, 164.6, 
                   169.3, 174.2, 179.2, 184.4, 189.7, 195.2, 200.8, 
                   206.6, 212.5, 218.7, 225, 231.4, 238.1, 245, 252, 259.3, 
                   266.8, 274.5, 282.4, 290.5, 298.9, 307.5, 316.4, 
                   325.5, 334.9, 344.5, 354.5, 364.7, 375.2, 386, 397.1, 
                   408.6, 420.4, 432.5, 444.9, 457.8, 471, 484.5, 498.5, 
                   512.9, 527.7, 542.9, 558.5, 574.6, 591.2, 608.2, 625.8,
                   643.8, 662.3, 681.4, 701.1, 721.3, 742.1, 763.5, 785.5, 
                   808.1, 831.4, 855.4, 880, 905.4, 931.5, 958.4, 986]
uhsas_old_dlogDp = np.log10(np.array(uhsas_old_bin_edges[1:]) / np.array(uhsas_old_bin_edges[:-1]))  # Compute dlogDp

uhsas_params = {
    'old_bin_edges_nm': uhsas_old_bin_edges,
    'old_bin_midpts_nm': uhsas_old_bin_midpts,
    'old_dlogDp': uhsas_old_dlogDp,
    'new_bin_edges_nm': uhsas_new_bin_edges,
    'new_bin_midpts_nm': uhsas_new_bin_midpts,
    'new_dlogDp': uhsas_new_dlogDp
    }

stm_plot.rebin_cutoff_uhsas(netcdf_folder, uhsas_params)
# %% Made PDF for UHSAS and FIMS
netcdf_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
plot_params = {
'alt_bins': [0, 1000, 2000, 5000, np.inf],
'pdf_color_range': [0, 0.002],
'color_label': 'Probability',
'x_label': 'D$_{p}$ (nm)',
'y_label': 'dN/dlogD$_p$ (cm $^{-3}$)',
'conc_bins': np.linspace(0, 1000,1000),
'uhsas_properties': {'bin_edges_nm': uhsas_new_bin_edges[2:],
                     'midpt_diams_nm': uhsas_new_bin_midpts[2:]},

'fims_properties': {'midpt_diams_nm': [10.0000, 11.5164, 13.2627, 15.2738, 17.5899, 20.2571, 
                                       23.3289, 26.8664, 30.9403, 35.6320, 41.0351, 47.2575, 
                                       54.4235, 62.6761, 72.1802, 83.1253, 95.7302, 110.2464, 
                                       126.9639, 146.2163, 168.3880, 193.9219, 223.3276, 257.1923, 
                                       296.1921, 341.1057, 392.8299, 452.3974, 520.9976, 600.0000],
                    'fims_dlogDp': 0.061}
}

stm_plot.pdf_mass_size_deployment_alt_fims_uhsas(netcdf_folder, plot_params)

# %% Need to make vertical profile plot of black carbon mass concentrations
netcdf_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
plot_params = {
'alt_bins': [0, 1000, 3000, 5000, np.inf],
'conc_bins': np.logspace(1e-4, np.log10(50), 100),
'probability_range': [0, 0.021],
'y_label': 'Probability',
'x_label': 'ng m$^{-3}$',
'title': 'PDF of BC mass concentration',
'alt_titles': ['All', '0 - 1 km', '1 - 3 km', '3 - 5 km', '> 5 km']
}

stm_plot.pdf_BCmass_deployment_alt(netcdf_folder, plot_params)

# %% Plot vertical profiles of BC and CO
netcdf_folder = r'D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'

plot_params = {
    'alt_bin_edges': np.linspace(0,8200, 100),
    'vars_to_bin': {
        'BHBL_BCMassConc_STP': {
            'x_range': [5e-1, 200],
            'x_label': 'ng m$^{-3}$',
            'title': 'BC mass'
            },
        'CO_ppm_DISKIN': {
            'x_range': [80, 300],
            'x_label': 'ppb',
            'title': 'CO'
            }
        }
    }

stm_plot.bc_co_vert_profiles(netcdf_folder, plot_params)