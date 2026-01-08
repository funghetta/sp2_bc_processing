# -*- coding: utf-8 -*-
"""
Created on Fri Dec 12 11:57:38 2025

@author: eedward5
"""

import ZJ_Calculate_plot_relationships_bcmasssizedist_flight_vars as agu_2025

# %%
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
target_files = None
exclude_files = ['20240528', '20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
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

short_varnames = ['AEabsDRY_470to660nm',
                    'Abs470_total',
                    'Abs532_total',
                    'Abs660_total',
                    'CO_ppm',
                    'GPS_Altitude_m',
                    'H2O_ppmv',
                    'Latitude',
                    'Longitude',
                    'NH4_AMS',
                    'NO3_AMS',
                    'Org_AMS',
                    'SO4_AMS',
                    'Potential_Temp',
                    'RHw',
                    'SSA_amb_550nm',
                    'Static_Air_Temp',
                    'fRH550_RH20to80A'
                    ]

agu_2025.calc_flight_vars_dur_bc_distr(hdf5_folder, 
                                       merge_nc_folder, 
                                       flight_varnames, 
                                       short_varnames,
                                       target_files=target_files,
                                       exclude_files=exclude_files)

# %%
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025'
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
dg_range = {'Dg_size': [80, 210], 'Dg_mass': [80, 210]}
n_bins=75

agu_2025.plot_clear_Dg_alt_by_season(hdf5_folder, 
                                     png_save_folder,
                                     target_files=target_files, 
                                     exclude_files=exclude_files, 
                                     dg_range=dg_range, 
                                     n_bins=n_bins
                                     )
# %% Make this same PDF plot using BC mass and CO
import numpy as np
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025'
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
alt_ranges= [
    [0, np.inf],
    [0, 1000],
    [1000, 3000],
    [3000, 5000],
    [5000, np.inf]
]
var_ranges = {
    "BC_mass": [0.1, 50],     # example
    "Dg_size": [80, 210],
    "Dg_mass": [80, 210],
    "Shell_core_ratio": [1, 5],
    "CO_ppb": [80, 200]
}

var_bins = {
    "BC_mass": 100,
    "Dg_size": 75,
    "Dg_mass": 75,
    "Shell_core_ratio": 75,
    "CO_ppb": 75
}

xscales = {
    "BC_mass": 'log',
    "Dg_size": 'linear',
    "Dg_mass": 'linear',
    "Shell_core_ratio": 'linear',
    "CO_ppb": 'linear'
}
smoothing_sigma=1.0

agu_2025.plot_clear_allPDFs_by_season_alt(hdf5_folder, 
                                          merge_nc_folder, 
                                          png_save_folder,
                                          target_files=target_files,
                                          exclude_files=exclude_files,
                                          alt_ranges=alt_ranges,
                                          var_ranges=var_ranges,
                                          xscales=xscales, 
                                          var_bins=var_bins,
                                          smoothing_sigma=smoothing_sigma
                                          )
# %%
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025\Correlation Matrix'
# flight_vars = {
#     'AEabsDRY_470to660nm':        'AEabsDRY_470to660nm',
#     'Abs470_total':               'Abs470_total',
#     'Abs532_total':               'Abs532_total',
#     'Abs660_total':               'Abs660_total',
#     'CO_ppm':                     'CO_ppm',
#     'GPS_Altitude_m':             'GPS_Altitude_m',
#     'H2O_ppmv':                   'H2O_ppmv',
#     'Latitude':                   'Latitude',
#     'Longitude':                  'Longitude',
#     'NH4_AMS':                    'NH4_AMS',
#     'NO3_AMS':                    'NO3_AMS',
#     'Org_AMS':                    'Org_AMS',
#     'SO4_AMS':                    'SO4_AMS',
#     'Potential_Temp':             'Potential_Temp',
#     'RHw':                        'RHw',
#     'SSA_amb_550nm':              'SSA_amb_550nm',
#     'Static_Air_Temp':            'Static_Air_Temp',
#     'fRH550_RH20to80A':           'fRH550_RH20to80A'
# }
flight_vars = {
    'GPS_Altitude_m':             'Altitude',
    'Abs660_total':               'Abs 660nm',
    'CO_ppm':                     'CO',
    'NH4_AMS':                    'NH4 (AMS)',
    'NO3_AMS':                    'NO3 (AMS)',
    'Org_AMS':                    'Org (AMS)',
    'SO4_AMS':                    'SO4 (AMS)',

}
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
max_flights=20 
dg_vars={'Dg size':'BHBL_20bin_distributions/scaled_Dg_size',
         'Dg mass':'BHBL_20bin_distributions/scaled_Dg_mass'}

agu_2025.plot_flight_vars_Dg_correlation_matrix(hdf5_folder, 
                                                png_save_folder, 
                                                flight_vars,
                                                target_files=target_files, 
                                                exclude_files=exclude_files, 
                                                max_flights=max_flights,
                                                dg_vars=dg_vars)

# %% Plot Dg matrix for season:
    
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025'

flight_vars = {
    'GPS_Altitude_m':             'Altitude',
    'Abs660_total':               'Abs 660nm',
    'CO_ppm':                     'CO',
    'NH4_AMS':                    'NH4 (AMS)',
    'NO3_AMS':                    'NO3 (AMS)',
    'Org_AMS':                    'Org (AMS)',
    'SO4_AMS':                    'SO4 (AMS)',

}
target_files = None
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
dg_vars={'Dg size':'BHBL_20bin_distributions/scaled_Dg_size',
         'Dg mass':'BHBL_20bin_distributions/scaled_Dg_mass'}

agu_2025.plot_seasonal_Dg_correlation_matrix(hdf5_folder, 
                                                png_save_folder, 
                                                flight_vars,
                                                target_files=target_files, 
                                                exclude_files=exclude_files, 
                                                dg_vars=dg_vars)

# %% Plot coated to core ratio:
    
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025'
flight_vars = {

    # --- ALTITUDE (fixed bins) ---
    "GPS_Altitude_BENNETT": "Altitude",
    # --- Absorption info ---
    "Abs660_total_ZIEMBA": "Abs 660 nm",    
    # --- TRACE GASES ---
    "CO_ppm_DISKIN": "CO", 
    # --- AMS VARIABLES ---
    "NH4_AMS_STP_ZIEMBA": "NH4 (AMS)", 
    "NO3_AMS_STP_ZIEMBA": "NO3 (AMS)",
    "Org_AMS_STP_ZIEMBA": "Org (AMS)", 
    "SO4_AMS_STP_ZIEMBA": "SO4 (AMS)", 
}

target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

agu_2025.plot_seasonal_bcdiam_correlation_matrix(
    hdf5_folder, 
    png_folder, 
    flight_vars, 
    target_files=target_files, 
    exclude_files=exclude_files
    )

# %% Figuring out how many CVI and ISO data points I have per altitude category per flight
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files = None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

cvo_iso_counts = agu_2025.cvi_iso_by_alt_ea_flight(hdf5_folder, 
                                  target_files=target_files, 
                                  exclude_files=exclude_files
                                  )

# %% Make box and whisker plot for Dg size and mass
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files = None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
df_long = agu_2025.build_cvi_iso_alt_long_df(hdf5_folder, 
                                  target_files=target_files, 
                                  exclude_files=exclude_files)
flights = df_long["flight"].unique()
df_test = df_long[df_long["flight"].isin(flights[:10])]

# %%
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\AGU 2025'
flight_season_map = agu_2025.make_flight_season_map(df_long)
agu_2025.plot_dg_by_flight_inlet_alt_season(df_long, 
                                            flight_season_map,
                                            png_save_folder)

