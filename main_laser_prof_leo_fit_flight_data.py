# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 14:31:58 2025

@author: eedward5

Main script to apply leo technique to flight data.
1. Will go through flight data now and determine laser profile info for all particles.
2. Will use that laser info to create a reconstructed curve from the split trace - and will use cal data to estimate size from this.
3. Will apply new calibration coefficients for AmmSO4 to scattering peak heights.
"""
import ZG_Leo_fitting_known_species_sizes_split2center_stats as leo
import ZH_Redo_Calibrations_PSL_AmmSO4_FullSoot as redo_cal
import ZI_Laser_profile_LEO_fit_flight_data as flight_leo

# %% Calculating laser beam profile for particles with valid split trace information
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
int_extend = 10
neighbor_window = 10
start_idx = 0
del_laser_gp = False
exclude_files = ['20241106','20241108','20250829','20250909','21360201']  # Do not process these
target_file = '20250728'
verbose = True

flight_leo.build_and_save_laser_profile_to_hdf_parallel(hdf_folder, int_extend=int_extend,
                                                        neighbor_window=neighbor_window, 
                                                        start_idx=start_idx,
                                                        del_laser_gp=del_laser_gp,
                                                        exclude_files = exclude_files,
                                                        target_file = target_file,
                                                        verbose=verbose)

# %% Fitting reconstructed peaks to each split trace
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
frac_to_fit = 0.63                                      
channels = [('ch0','ch3'), ('ch4','ch7')]
start_idx: int = 0
del_laser_gp = False
verbose = True

exclude_files = ['20241106','20241108','20250829','20250909','21360201']  # Do not process these
target_file = '20250728'

max_sigma = 100
max_mu = 100

flight_leo.fit_scat_to_split_save_pkht_to_hdf(hdf_folder, 
                                              frac_to_fit=frac_to_fit,
                                              channels=channels,
                                              start_idx=start_idx,
                                              del_laser_gp=del_laser_gp,
                                              exclude_files = exclude_files,
                                              target_file = target_file,
                                              verbose=verbose)
# %% Calculate unperturbed particle diameter from the reconstructed split trace peak heights.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
cal_coefs = { # in form [m, b] for y = mx + b
        "PSL": {
            "ch0": [91.304, -151.60],
            "ch4" : [114.982, -137.04],
            "ch3": [122.451, -406.31],
            "ch7": [109.614, -202.26]
            },
        "AmmSO4": {
            "ch0": [88.603, -119.98],
            "ch4" : [95.719, -52.07],
            "ch3": [132.347, -409.36],
            "ch7": [97.519, -137.73]
            }
        }
cal_material = 'AmmSO4'
channels = [('ch0','ch3'), ('ch4','ch7')]
del_laser_gp = False

exclude_files = ['20241106','20241108','20250829','20250909','21360201']  # Do not process these
target_file = '20250728'

flight_leo.shsl_diam_from_rec_pkht(hdf_folder, 
                            cal_coefs,
                            cal_material = cal_material,
                            channels = channels,
                            del_laser_gp=del_laser_gp,
                            exclude_files = exclude_files,
                            target_file = target_file)

# %% Plot random particles to see how everything looks
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
target_file = '20250728' 
n_particles = 20
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Particle Traces and Channel Fit Parameters\Reconstructed Peaks'

flight_leo.plot_rec_split_trace_calc_diam(hdf_folder, target_file, n_particles, png_save_folder)

# %% Make scatter plot and 2D histogram for MiniCast test.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
target_file = '20250728'
dma_diams = [60, 90, 130, 150]
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Calibration Pkht Diam Histograms\Redo Calibration Nov 2025\Diameter comparison with DMA'
y_lims_all = {'diam': [-450, 810], 'pkht': {'low': [0, 10000], 'high': [0, 61000]}}
x_lims_all = {'diam': [60, 525], 'pkht': {'low': [0, 10000], 'high': [0, 61000]}}
param_to_plot = 'pkht'
gain = 'low'

flight_leo.plot_shsl_dma_incand_diam(hdf_folder, target_file, dma_diams, 
                                     png_save_folder, y_lims_all, x_lims_all, 
                                     param_to_plot=param_to_plot,
                                     gain=gain)

# %% Now moving on to doing LEO fitting for the actual flights.
# Need to first create a function that can plot the time series of the data for all 8 channels.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
target_file = '20240528'
row = 474704
flight_file=True
calibration_file=False
flight_leo.load_file_to_plot_8_ch(hdf_folder, target_file, row,
                                      flight_file=flight_file,
                                      calibration_file=calibration_file)

# %% Check if ever there are purely scattering particles where just ch0 is set
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
flight_leo.check_ch0_ch4_purely_scat_bits(hdf_folder)

# %% Now save information that will allow me to continue the LEO fitting work
# This function saves which particles are good for LEO fitting, which can be used as purely
# scattering neighbors, and the indices of the 20 purely scattering neighbors for each LEO
# particle.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
n_particles = 5000
int_extend = 10
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
target_file = '20240530'
del_existing_groups = True
verbose = True

summary = flight_leo.build_leo_precompute_flags_and_neighbors(hdf_folder, 
                                                        n_particles=n_particles,
                                                        int_extend=int_extend,
                                                        exclude_files=exclude_files,
                                                        target_file=target_file,
                                                        del_existing_groups=del_existing_groups,
                                                        verbose=verbose)

# %% Now calculate split2center and sigma median values for each LEO particle.
# Save all relevant information.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
int_extend = 10
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
target_file = '20240530'
verbose = True

summary = flight_leo.compute_and_save_leo_sigma_split2center(hdf_folder, 
                                                        int_extend=int_extend,
                                                        exclude_files=exclude_files,
                                                        target_file=target_file,
                                                        verbose=verbose)

# %% Calculate reconstructed peak heights and profiles for leo particles.
hdf_folder = r'D:\ARCSIX\Data\HDF Files'
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
target_file = '20240530'
verbose = True
recon_frac = 0.65
fit_func = leo.fit_leading_edge_prioritize_trace_alignment
cal_coefs_all = { # in form [m, b] for y = mx + b
        "PSL": {
            "ch0": [91.304, -151.60],
            "ch4" : [114.982, -137.04],
            "ch3": [122.451, -406.31],
            "ch7": [109.614, -202.26]
            },
        "AmmSO4": {
            "ch0": [88.603, -119.98],
            "ch4" : [95.719, -52.07],
            "ch3": [132.347, -409.36],
            "ch7": [97.519, -137.73]
            }
        }
cal_substance = 'AmmSO4'

flight_leo.leo_fit_size_from_split_traces_parallel(hdf_folder, 
                                                exclude_files=exclude_files,
                                                target_file=target_file,
                                                verbose=verbose,
                                                recon_frac=recon_frac,
                                                fit_func=fit_func,
                                                cal_coefs_all = cal_coefs_all,
                                                cal_substance=cal_substance)

# %% Make a quick histogram of reconstructed diameters.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Reconstructed Diams Time Delay'
target_files = None
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
bins=60
range_nm = (0, 600)

flight_leo.plot_leo_recd_diam_hist(hdf5_folder, 
                                   png_folder, 
                                   target_files=target_files, 
                                   exclude_files=exclude_files,
                                   bins=bins, range_nm=range_nm)

# %% Make a quick 2d histogram of reconstructed diameters and BC diams.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Rec Diam vs BC Diam'
target_files = None
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
y_lim = [0, 1200]
x_lim = [60, 530]

flight_leo.plot_bcdiam_vs_recpeakht(hdf5_folder, 
                                    png_folder, 
                                    target_files=target_files,
                                    exclude_files=exclude_files,
                                    y_lim=y_lim,
                                    x_lim=x_lim)

# %% Investigating anomalies
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files = None # ['20240528']
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

anomaly_summary = flight_leo.explore_recpkht_anomalies(hdf5_folder,
                                                       target_files=target_files,
                                                       exclude_files=exclude_files
                                                       )

# %% Want to explore why we are getting lower reconstructed diameters for larger BC particles
# First need to look at what happened for AmmSO4 particles. How well did the reconstructed peak height match the split trace up to the final point of fitting?
# Then create figures (binned by BC diam) to see how the fitting looked for different BC sizes.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Particle Traces Bin BC Diam'
target_files = None
exlcude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
bc_diam_bin_edges = [60, 110, 140, 200, 525]
n_per_bin = 5

flight_leo.plot_leo_fit_per_BC_size(hdf5_folder, 
                             png_save_folder, 
                             target_files=target_files, 
                             exclude_files=exclude_files,
                             bc_diam_bin_edges = bc_diam_bin_edges,
                             n_per_bin=n_per_bin)
# %%

hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Particle Traces Bin DMA Diam'
target_files = ['20241108']
exclude_files = None
diam_bin_edges = [190, 250, 300, 360]
n_per_bin = 20

flight_leo.plot_leo_fit_per_AmmSO4_size(hdf5_folder, 
                             png_save_folder, 
                             target_files=target_files, 
                             exclude_files=exclude_files,
                             diam_bin_edges = diam_bin_edges,
                             n_per_bin=n_per_bin)

# %% Want to calculate split saturation flag since it wasn't reliable before to set it.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files = '20240530'
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

summary = flight_leo.add_split_chan_saturation_flag(hdf5_folder, target_files=target_files, 
                                          exclude_files=exclude_files, verbose=True)

# %% Want to check saturation flag before running the rest of the flights.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Check Split Scat Flag'
folder_str_unsat = 'Unsaturated Split Flag 0' 
folder_str_sat='Saturated Split Flag 1'
n_particles=30
target_files= ['20240528']
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
verbose=True

flight_leo.plot_check_split_sat_flag(hdf5_folder, png_save_folder,
                                     target_files=target_files)

# %% Want to calculate parameters/flags to tell me about overshoot in split trace vs. reconstructed trace.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
recon_frac = 0.65
target_files = None
exclude_files = ['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
leo_buffer = 2

overshoot_summary = flight_leo.flag_leo_with_overshoot(hdf5_folder, recon_frac, 
                                                     target_files=target_files, 
                                                     exclude_files=exclude_files, 
                                                     verbose=True,
                                                     leo_buffer = leo_buffer)

# %% Want to check overshoot flag before running the rest of the flights.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Check Overshoot Flag Time Delay'
folder_str_no_os = 'No Split Overshoot 0' 
folder_str_os='Split Overshoot 1'
n_particles=20
target_files= '20240530'
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
verbose=True

flight_leo.plot_check_overshoot_flag(hdf5_folder, png_save_folder,
                                     folder_str_no_os=folder_str_no_os,
                                     folder_str_os = folder_str_os,                                     
                                     n_particles=n_particles,
                                     target_files=target_files,
                                     exclude_files=exclude_files,
                                     verbose=verbose)

# %% Plot bc and rec diam relationship to different flight variables.
import numpy as np
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Rec Diam vs BC Diam\Binned by flight variable time delay'
varname_info = {

    # --- ALTITUDE (fixed bins) ---
    "GPS_Altitude_BENNETT": {
        "folder_name": "Altitude",
        "bin_mode": "fixed",
        "bin_edges": [0, 1000, 3000, 5000, np.inf],   # <1 km, 1–2 km, 2–5 km, >5 km
    },

    # --- ABSORPTION VARIABLES ---
    # "AEabsDRY_470to660nm_ZIEMBA": {
    #     "folder_name": "AEabsDRY",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "Abs470_total_ZIEMBA": {
    #     "folder_name": "Abs470",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "Abs532_total_ZIEMBA": {
    #     "folder_name": "Abs532",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    "Abs660_total_ZIEMBA": {
        "folder_name": "Abs660",
        "bin_mode": "percentile",
        "bin_edges": None,
    },

    # --- TRACE GASES ---
    "CO_ppm_DISKIN": {
        "folder_name": "CO",
        "bin_mode": "percentile",
        "bin_edges": None,
    },
    # "H2O_DLH_DISKIN": {
    #     "folder_name": "H2O",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },

    # --- AMS VARIABLES ---
    "NH4_AMS_STP_ZIEMBA": {
        "folder_name": "NH4_AMS",
        "bin_mode": "percentile",
        "bin_edges": None,
    },
    "NO3_AMS_STP_ZIEMBA": {
        "folder_name": "NO3_AMS",
        "bin_mode": "percentile",
        "bin_edges": None,
    },
    "Org_AMS_STP_ZIEMBA": {
        "folder_name": "Org_AMS",
        "bin_mode": "percentile",
        "bin_edges": None,
    },
    "SO4_AMS_STP_ZIEMBA": {
        "folder_name": "SO4_AMS",
        "bin_mode": "percentile",
        "bin_edges": None,
    },

    # # --- METEOROLOGY ---
    # "Potential_Temp_BENNETT": {
    #     "folder_name": "Theta",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "RHw_DLH_DISKIN": {
    #     "folder_name": "RHw",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "Static_Air_Temp_BENNETT": {
    #     "folder_name": "Temp",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },

    # # --- OPTICAL VARIABLES ---
    # "SSA_amb_550nm_ZIEMBA": {
    #     "folder_name": "SSA550",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "fRH550_RH20to80_ZIEMBA": {
    #     "folder_name": "fRH550",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # } #,

    # # --- LOCATION (optional?) ---
    # "Latitude_BENNETT": {
    #     "folder_name": "Lat",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
    # "Longitude_BENNETT": {
    #     "folder_name": "Lon",
    #     "bin_mode": "percentile",
    #     "bin_edges": None,
    # },
}

varname_info_2 = {

    # --- ALTITUDE (fixed bins) ---
    "GPS_Altitude_BENNETT": {
        "folder_name": "Altitude Prctl",
        "bin_mode": "percentile",
        "bin_edges": None,   # <1 km, 1–2 km, 2–5 km, >5 km
    }
    }

target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
y_lim = [0, 530]
x_lim = [0, 530]

flight_leo.plot_bcdiam_vs_recpeakht_binned(hdf5_folder, 
                                           png_folder,
                                           varname_info, 
                                           target_files=target_files, 
                                           exclude_files=exclude_files,
                                           x_lim=x_lim, 
                                           y_lim=y_lim
                                           )

# %% Want to figure out best ratio to use to cutoff undershoot.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
check_dict = {'20240528': [544512, 561833, 599779, 684734, 726711, 734426, 734441, 741326, 839143, 856736, 858726, 873089, 853153, 1017787, 1037732, 1441685, 1156031, 1236048, 1304281, 1441685, 1492264, 2367864, 2391468]} #,
#              '20240530': [112560, 208755]}

out_dict = flight_leo.check_agreement_for_undershoot(hdf5_folder, check_dict)

# %% ready to create an undershoot flag.
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
n_points_back = 2 
target_files = None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
verbose=True 
undershoot_threshold_ef = 0.5

flight_leo.flag_leo_with_undershoot(
    hdf5_folder, 
    n_points_back,
    target_files=target_files,
    exclude_files=exclude_files,
    verbose=verbose,
    undershoot_threshold_ef=undershoot_threshold_ef
    )

# %% Plot examples of flagged particles.

hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
png_save_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Check Undershoot Flag'
folder_str_not_flagged = 'No Split Undershoot 0' 
folder_str_flagged='Split Undershoot 1'
n_particles=20
target_files= ['20240528']
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
verbose=True

flight_leo.plot_check_undershoot_flag(
    hdf5_folder,
    png_save_folder, 
    folder_str_not_flagged = folder_str_not_flagged, 
    folder_str_flagged = folder_str_flagged, 
    n_particles = n_particles,
    target_files=target_files, 
    exclude_files=exclude_files, 
    verbose=verbose
    )

# %% Plot correlation matrix
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
png_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Post AGU\Figures\Coating Thickness Plots\Correlation Matrices'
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
max_flights=20 

flight_leo.plot_bcdiam_correlation_matrices(
    hdf5_folder, 
    png_folder, 
    flight_vars, 
    target_files=target_files, 
    exclude_files=exclude_files, 
    max_flights=max_flights
    )

# %% Calculate coating thickness and save coating thickness, leo_valid_final_flag, and valid coating thickness flag
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
max_thickness = 700 # nm

flight_leo.calc_coating_thickness(hdf5_folder,
                                  target_files=target_files, 
                                  exclude_files=exclude_files, 
                                  max_thickness=max_thickness
                                  )

# %% Calculate fraction of particles in each distribution that were leo fitted and statistics in each size bin for coating thickness
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
n_bins = 20

flight_leo.calc_frac_leo_fitted_incand_coating_thickness_stats(hdf5_folder,
                                  target_files=target_files, 
                                  exclude_files=exclude_files, 
                                  n_bins=n_bins
                                  )