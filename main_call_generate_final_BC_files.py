# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 10:27:32 2026

@author: eedward5

main call script to generate final data products for ARCSIX BC HDF files
"""

import ZL_Recalculate_size_mass_leo_with_time_delay as bc_delay
import ZK_Generate_final_BC_files as final_files

# %% Create variables of shifted time.

hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheetname = 'Final_Adjustments'
date_col_name = 'Date'
shift_col_name = 'Final shift all data'
target_files= None
exclude_files=['20240528', '20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

bc_delay.create_shifted_time_stamp(hdf5_folder,
                                   hk_hdf_folder, 
                                   excel_filepath,
                                   sheetname=sheetname,
                                   date_col_name=date_col_name,
                                   shift_col_name=shift_col_name,
                                   target_files=target_files,
                                   exclude_files=exclude_files)

# %% Recalculate isokinetic and cvi inlet flag
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
bc_delay.add_iso_cvi_flag_ea_particle(hdf5_folder, merge_nc_folder, target_files=target_files,
                                   exclude_files = exclude_files)

# %% Now recalculate assignment for size and mass distributions based on N purely scattering and inlet
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
n_particles=5000
purely_scat_mask_name='Purely_Scat_Mask_1True'
valid_incand_mask_name='Valid_Incand_Mask_1True'
inlet_flag_name='InletFlag_SP2_particle_Delay_Adjusted'
icing_flag_name = 'Icing_flag_per_particle'
time_name='TimeWave_Delay_Adjusted'
out_prefix=f'{n_particles}_td_icing'
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
min_incand = 2
bc_delay.assign_particle_distributions(hdf5_folder,
                                    n_particles=n_particles,
                                    purely_scat_mask_name=purely_scat_mask_name,
                                    valid_incand_mask_name=valid_incand_mask_name,
                                    inlet_flag_name=inlet_flag_name,
                                    icing_flag_name=icing_flag_name,
                                    time_name=time_name,
                                    out_prefix=out_prefix,
                                    target_files=target_files,
                                    exclude_files=exclude_files,
                                    min_incand=min_incand
                                    )

# %% Delete existing distribution datasets

hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
n_particles=5000
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']

bc_delay.delete_existing_distribution_datasets(hdf5_folder,
                                               n_particles,
                                               target_files=target_files,
                                               exclude_files=exclude_files)

# %% Recalculate size and mass distributions
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
hk_hdf_folder = r'D:\ARCSIX\Data\HK files\HDF Extension'
target_files = None # ['20240528']
exclude_files = ['20241106', '20241108', '20250728', '20250829', '20250909', '20250919', '21360201']
n_bins=20
raw_diam_range = (65, 525)
lognorm_diam_range = (20, 600)
n_particles=5000

bc_delay.calc_scaled_incand_size_mass_distr_all_N_bins(hdf5_folder, hk_hdf_folder, 
                                 target_files = target_files, exclude_files = exclude_files, 
                                 n_bins=n_bins,
                                 raw_diam_range=raw_diam_range,
                                 lognorm_diam_range=lognorm_diam_range,
                                 n_particles=n_particles)

# %% Calculate coating thickness and save coating thickness, leo_valid_final_flag, and valid coating thickness flag
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
target_files= None
exclude_files=['20240528','20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
max_thickness = 700 # nm

bc_delay.calc_coating_thickness(hdf5_folder,
                                  target_files=target_files, 
                                  exclude_files=exclude_files, 
                                  max_thickness=max_thickness
                                  )

# %% Calculate fraction of leo fitted particles in each size bin
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
n_bins = 20

bc_delay.calc_frac_leo_fitted_incand_coating_thickness_stats(hdf5_folder,
                                                             target_files=target_files,
                                                             exclude_files=exclude_files,
                                                             n_bins=n_bins)

# %% add fraction of distribution time affected by unfavorable sampling conditions.
import pandas as pd

hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic Inlet Icing\LARGE Isokinetic Inlet Problem Periods.xlsx"
sheetname = 'My Copy'
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

tkoff_land_excel_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
tkoff_land_info = pd.read_excel(tkoff_land_excel_path, sheet_name = 'P3_ARCSIX_RFs')

bc_delay.create_iso_icing_blank_quality_flag(hdf5_folder, 
                                             merge_nc_folder, 
                                             tkoff_land_info,
                                            excel_filepath,
                                            sheetname,
                                            date_col_name = 'Flight Date',
                                            start_col = 'Start Time',
                                            stop_col = 'Stop Time',
                                            reason_col = 'Reason',
                                            target_files = target_files,
                                            exclude_files = exclude_files,
                                            n_particles = 5000)

# %% Determine 1 hz bc mass concentrations removing icing periods
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
merge_nc_folder = r'D:\ARCSIX\Data\ARCSIX Research Flights\Python Processed\Merge Data NetCDF\After CVI Correction Nov 2025'
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic Inlet Icing\LARGE Isokinetic Inlet Problem Periods.xlsx"
sheetname = 'My Copy'
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

tkoff_land_excel_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
tkoff_land_info = pd.read_excel(tkoff_land_excel_path, sheet_name = 'P3_ARCSIX_RFs')

bc_delay.create_filtered_bc_mass_1hz_for_iso_issues(hdf5_folder, 
                                                    merge_nc_folder, 
                                                    tkoff_land_info, 
                                                    excel_filepath, 
                                                    sheetname,
                                                    target_files=target_files,
                                                    exclude_files=exclude_files)

# %% Add pbp icing flag
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic Inlet Icing\LARGE Isokinetic Inlet Problem Periods.xlsx"
sheetname = 'My Copy'
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

bc_delay.add_pbp_icing_flag(hdf5_folder,
                       excel_filepath,
                       sheetname,
                       date_col_name = 'Flight Date',
                       start_col = 'Start Time',
                       stop_col = 'Stop Time',
                       reason_col = 'Reason',
                       target_files=target_files,
                       exclude_files=exclude_files
                       )

# %% Truncate bc mass 1hz for take off and landing
hdf5_folder = r'D:\ARCSIX\Data\HDF Files' 
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']

bc_delay.truncate_bc_mass_1hz_takeoff_landing(hdf5_folder, target_files=target_files, exclude_files=exclude_files)

# %% Now exporting files to upload:
destination_folder = r'D:\ARCSIX\Data\HDF Files\Final HDF Files'
hdf5_folder = r'D:\ARCSIX\Data\HDF Files'
target_files= None
exclude_files=['20241106','20241108','20250728', '20250829','20250909', '20250919', '21360201']
n_particles = 5000


datasets_to_move = {

    "BC Mass Conc 1 Hz STP": {
        "Time_1_Hz": {
            "short_name": "Time_1_Hz",
            "long_name": "Time stamp in seconds past midnight (UTC) on date of research flight that corresponds to each value of BC_mass",
            "units": "seconds since midnight (UTC) on date of research flight",
            "coordinates": "Time_1_Hz",
            "ancillary_variables": "BC_mass",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": "SizeMassDist_1s_Resolution_Time_Delay_2/bc_time_1hz_tkoff_lnd",
            "dims": ("Time_1_Hz",),
            },
        "BC_mass": {
            "short_name": "BC_mass",
            "long_name": "In situ accumulation-mode aerosol black carbon mass concentration in units of nanograms per cubic meter of air at standard temperature and pressure",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_MassSTP",
            "units": "ng m^-3",
            "coordinates": "Time_1_Hz",
            "overall_uncertainty": '20%',
            "ancillary_variables": "Time_1_Hz, STP conversion factor (i.e., stdPT) in other LARGE ICARTT data files",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Refractory black carbon (BC) mass concentrations are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "SizeMassDist_1s_Resolution_Time_Delay_2/bc_mass_ngm3_stp_icing_td_tkoff_lnd",
            "dims": ("Time_1_Hz",),
        },
    },

    "BC Mass, Size, Coating Thickness Distributions STP": {
        "size_bin": {
            "short_name": "size_bin",
            "long_name": "Black carbon core diameter at the center of each size bin in units of nanometers",
            "units": "nm",
            "coordinates": "size_bin",
            "ancillary_variables": "NumberBCContainingParticlesPerSizeBin, BCNumSizeDist, BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": f"BHBL_20bin_distributions_time_delay_icing/raw_bin_centers",
            "dims": ("size_bin",),
            },
        "size_bin_edges": {
            "short_name": "size_bin_edges",
            "long_name": "Black carbon core diameter at the edge of each size bin in units of nanometers",
            "units": "nm",
            "coordinates": "size_bin_edges",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": f"BHBL_20bin_distributions_time_delay_icing/raw_bin_edges",
            "dims": ("size_bin_edges",),
            },
        "size_bin_dlogDp": {
            "short_name": "size_bin_dlogDp",
            "long_name": "dlogDp for black carbon core diameters for each size bin",
            "units": "unitless",
            "coordinates": "size_bin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": f"BHBL_20bin_distributions_time_delay_icing/raw_dlogDp",
            "dims": ("size_bin",),
            },
        "distribution": {
            "short_name": "distribution",
            "long_name": "distribution index for BC size, mass, and coating thickness distributions as well as the various statistics provided for these distributions",
            "units": "unitless",
            "coordinates": "distribution",
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCNumSizeDist, BCMassSizeDist, Dg_BCNumSizeDist, Dg_BCMassSizeDist, Sigma_g_BCNumSizeDist, Sigma_g_BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "comment": "Each distribution index corresponds to a time period (bounded by Time_Start and Time_Stop) during which approximately 5000 purely scattering particles were accumulated unless terminated early due to inlet changes.",
            "source": None, # generated
            "dims": ("distribution",),
            },
        "Time_Start": {
            "short_name": "Time_Start",
            "long_name": "Distribution start time",
            "units": "seconds since midnight (UTC) on date of research flight",
            "coordinates": "distribution",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": f"Distr info time delay icing/{n_particles}_td_icing_distr_Time_Start",
            "dims": ("distribution",),
        },
        "Time_Stop": {
            "short_name": "Time_Stop",
            "long_name": "Distribution stop time",
            "units": "seconds since midnight (UTC) on date of research flight",
            "coordinates": "distribution",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "source": f"Distr info time delay icing/{n_particles}_td_icing_distr_Time_Stop",
            "dims": ("distribution",),
        },
        "InletType": {
            "short_name": "InletTypeFlag",
            "long_name": "Value indicating the type of inlet associated with each distribution; Values of 0 indicate that all BC particles considered for a given size distribution were sampled off the isokinetic inlet; Values of 1 indicate that BC particles considered for a given size distribution were sampled off the CVI inlet",
            "units": "unitless",
            "coordinates": "distribution",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "comment": "Isokinetic inlet refers to a University of Hawai'i/Clarke-style shrouded solid diffuser inlet (isokinetic flow maintained by varying bypass flow rate); CVI inlet refers to a Brechtel Counterflow Virtual Impactor (Model 1204)",
            "source": f"Distr info time delay icing/{n_particles}_td_icing_distr_inlet_type",
            "dims": ("distribution",),
            },
        "NumberPurelyScatParticles": {
            "short_name": "NumberPurelyScatParticles",
            "long_name": "The number of purely scattering particles sampled within the time period associated with each distribution",
            "units": "unitless",
            "coordinates": "distribution",
            "ancillary_variables": "BCNumSizeDist, BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Purely scattering particle counts are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Time intervals for each distribution were based on the time it took to accumulate 5,000 purely scattering particles. This was intended to allow for reporting of BC properties in a way that did not depend directly on the amount of BC-containing particles available. However, if an inlet switch occurred before reaching 5,000 purely scattering particles, that distribution period ended and another began. The number of purely scattering particles and the number of BC-containing particles can be used together as a pseudo-quality flag for each distribution. The closer the number of purely scattering particles is to 5,000 and the greater the number of the BC-containing particles considered in each distribution, the more robust the statistics for that distribution are likely to be.",
            "source": f"Distr info time delay icing/{n_particles}_td_icing_distr_N_pure_scat",
            "dims": ("distribution",),
        },
        "NumberBCContainingParticles": {
            "short_name": "NumberBCContainingParticles",
            "long_name": "The number of particles containing black carbon sampled within the time period associated with each distribution",
            "units": "unitless",
            "coordinates": "distribution",
            "ancillary_variables": "BCNumSizeDist, BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Black carbon containing particle counts are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Time intervals for each distribution were based on the time it took to accumulate 5,000 purely scattering particles. This was intended to allow for reporting of BC properties in a way that did not depend directly on the amount of BC-containing particles present. However, if an inlet switch occurred before reaching 5,000 purely scattering particles, that distribution period ended and another began. The number of purely scattering particles and the number of BC-containing particles can be used together as a pseudo-quality flag for each distribution. The closer the number of purely scattering particles is to 5,000 and the greater the number of the BC-containing particles considered in each distribution, the more robust the statistics for that distribution are likely to be.",
            "source": f"Distr info time delay icing/{n_particles}_td_icing_distr_N_incand",
            "dims": ("distribution",),
        },
        "NumberBCContainingParticlesPerSizeBin": {
            "short_name": "NumberBCContainingParticlesPerSizeBin",
            "long_name": "The number of black carbon containing particles sampled within each size bin during the time period associated with each distribution. The black carbon core size of each BC-containing particle was used to assign that particle to a size bin",
            "units": "unitless",
            "coordinates": "distribution",
            "ancillary_variables": "BCNumSizeDist, BCMassSizeDist, Median_BCCoatThickDist, Mean_BCCoatThickDist, Standard_Deviation_BCCoatThickDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Size-resolved black carbon containing particle counts are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Time intervals for each distribution were based on the time it took to accumulate 5,000 purely scattering particles. This was intended to allow for reporting of BC properties in a way that did not depend directly on the amount of BC-containing particles present. However, if an inlet switch occurred before reaching 5,000 purely scattering particles, that distribution period ended and another began. The number of purely scattering particles and the number of BC-containing particles can be used together as a pseudo-quality flag for each distribution. The closer the number of purely scattering particles is to 5,000 and the greater the number of the BC-containing particles considered in each distribution, the more robust the statistics for that distribution are likely to be.",
            "source": "BHBL_20bin_distributions_time_delay_icing/incand_N_per_bin",
            "dims": ("distribution",),
        },
        "BCNumSizeDist": {
            "short_name": "BCNumSizeDist",
            "long_name": "In situ accumulation-mode aerosol black carbon number size distribution in units of number per cubic centimeter of air at standard temperature and pressure. The black carbon core size of each BC-containing particle was used to assign that particle to a size bin",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_NumSizeDistSTP",
            "units": "cm^-3",
            "coordinates": "distribution size_bin",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "STP conversion factor (i.e., stdPT) in other LARGE ICARTT data files, Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Black carbon containing particle number size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_size_raw",
            "dims": ("distribution", "size_bin"),
        },
        "BCMassSizeDist": {
            "short_name": "BCMassSizeDist",
            "long_name": "In situ accumulation-mode aerosol black carbon mass size distribution in units of nanograms per cubic meter of air at standard temperature and pressure. The black carbon core size of each BC-containing particle was used to assign that particle to a size bin.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_MassSizeDistSTP",
            "units": "ng m^-3",
            "coordinates": "distribution size_bin",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "STP conversion factor (i.e., stdPT) in other LARGE ICARTT data files, Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Black carbon containing particle mass size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_mass_raw",
            "dims": ("distribution", "size_bin"),
        },
        "Dg_BCNumSizeDist": {
            "short_name": "Dg_BCNumSizeDist",
            "long_name": "The geometric mean diameter of each in situ accumulation-mode aerosol black carbon number size distribution in units of nanometers. Geometric mean diameters are based on a lognormal fit of BCNumSizeDist ranging from 20-600nm and considering 20 evenly spaced size bins in log10 space.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_NumSizeDist_Geometric_Mean_Diameter",
            "units": "nm",
            "coordinates": "distribution",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCNumSizeDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Geometric mean diameters of black carbon containing particle number size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_Dg_size",
            "dims": ("distribution",),
        },
        "Dg_BCMassSizeDist": {
            "short_name": "Dg_BCMassSizeDist",
            "long_name": "The geometric mean diameter of each in situ accumulation-mode aerosol black carbon mass size distribution in units of nanometers. Geometric mean diameters are based on a lognormal fit of BCMassSizeDist ranging from 20-600nm and considering 20 evenly spaced size bins in log10 space.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_MassSizeDist_Geometric_Mean_Diameter",
            "units": "nm",
            "coordinates": "distribution",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCMassSizeDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Geometric mean diameters of black carbon containing particle mass size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_Dg_mass",
            "dims": ("distribution",),
        },
        "Sigma_g_BCNumSizeDist": {
            # COME BACK for how to correctly name the standard deviation
            "short_name": "Sigma_g_BCNumSizeDist",
            "long_name": "Geometric standard deviation of the in situ accumulation-mode aerosol black carbon number size distribution. Geometric standard deviation values are based on a lognormal fit of BCNumSizeDist ranging from 20-600nm and considering 20 evenly spaced size bins in log10 space.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_NumSizeDist_Geometric_StandardDeviation",
            "units": "unitless",
            "coordinates": "distribution",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCNumSizeDist, Dg_BCNumSizeDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Geometric standard deviation of black carbon containing particle number size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_sigma_g_size",
            "dims": ("distribution",),
        },
        "Sigma_g_BCMassSizeDist": {
            # COME BACK for how to correctly name the standard deviation
            "short_name": "Sigma_g_BCMassSizeDist",
            "long_name": "Geometric standard deviation of the in situ accumulation-mode aerosol black carbon mass size distribution. Geometric standard deviation values are based on a lognormal fit of BCMassSizeDist ranging from 20-600nm and considering 20 evenly spaced size bins in log10 space.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_MassSizeDist_Geometric_StandardDeviation",
            "units": "unitless",
            "coordinates": "distribution",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, BCMassSizeDist, Dg_BCMassSizeDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Geometric standard deviation of black carbon containing particle mass size distributions are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "BHBL_20bin_distributions_time_delay_icing/scaled_sigma_g_mass",
            "dims": ("distribution",),
        },   
        "Median_BCCoatThickDist": {
            "short_name": "Median_BCCoatThickDist",
            "long_name": "The median coating thickness in nanometers for BC-containing particles sampled within each size bin during the time period associated with each distribution. Due to the scattering sensitivity range of the SP2-D (190-500 nm), a coating thickness could not always be determined for each BC-containing particle; The total number and fraction of BC-containing particles with a successful determination of coating thickness are thus provided as a pseudo-quality flag. The higher the fraction for a given size bin, the more robustly the reported median coating thickness may represent the BC-containing particles sampled in this size bin.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_BCCoatThickDist_Median",
            "units": "nm",
            "coordinates": "distribution size_bin",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' indicate that there were no BC-containing particles with a successful determination of coating thickness for a given size bin",
            "instrument": "Coating thickness on BC-containing particles are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original particle is derived from a calibration relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "LEO_BHBL_20bin_stats_td_icing/coat_thick_median_nm",
            "dims": ("distribution","size_bin"),
        },
        "Mean_BCCoatThickDist": {
            "short_name": "Mean_BCCoatThickDist",
            "long_name": "The mean coating thickness in nanometers for BC-containing particles sampled within each size bin during the time period associated with each distribution. Due to the scattering sensitivity range of the SP2-D (190-500 nm), a coating thickness could not always be determined for each BC-containing particle; The total number and fraction of BC-containing particles with a successful determination of coating thickness are thus provided as a pseudo-quality flag. The higher the fraction for a given size bin, the more robustly the reported mean coating thickness may represent the BC-containing particles sampled in this size bin.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_BCCoatThickDist_Mean",
            "units": "nm",
            "coordinates": "distribution size_bin",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' indicate that there were no BC-containing particles with a successful determination of coating thickness for a given size bin",
            "instrument": "Coating thickness on BC-containing particles are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original particle is derived from a calibration relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "LEO_BHBL_20bin_stats_td_icing/coat_thick_mean_nm",
            "dims": ("distribution","size_bin"),
        },
        "Standard_Deviation_BCCoatThickDist": {
            "short_name": "Standard_Deviation_BCCoatThickDist",
            "long_name": "The standard deviation in coating thickness in nanometers for BC-containing particles sampled within each size bin during the time period associated with each distribution. Due to the scattering sensitivity range of the SP2-D (190-500 nm), a coating thickness could not always be determined for each BC-containing particle; The total number and fraction of BC-containing particles with a successful determination of coating thickness are thus provided as a pseudo-quality flag. The higher the fraction for a given size bin, the more robustly the reported statistics for coating thickness may represent the BC-containing particles sampled in this size bin.",
            "ACVSNC_standard_name": "AerComp_BC_InSitu_LII_Accu_BCCoatThickDist_StandardDeviation",
            "units": "nm",
            "coordinates": "distribution size_bin",
            "overall_uncertainty": 'greater than 20 percent',
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, NumberSuccessfulCoatThickPerSizeBin, FractionSuccessfulCoatThickPerSizeBin, Mean_BCCoatThickDist",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' indicate that there were no BC-containing particles with a successful determination of coating thickness for a given size bin",
            "instrument": "Coating thickness on BC-containing particles are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original particle is derived from a calibration relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "LEO_BHBL_20bin_stats_td_icing/coat_thick_std_nm",
            "dims": ("distribution","size_bin"),
        },
        "NumberSuccessfulCoatThickPerSizeBin": {
            "short_name": "NumberSuccessfulCoatThickPerSizeBin",
            "long_name": "The number of BC-containing particles sampled in each size bin with a successful determination of their coating thickness. Due to the scattering sensitivity range of the SP2-D (190-500 nm), a coating thickness could not always be determined for each BC-containing particle; The total number and fraction of BC-containing particles with a successful determination of coating thickness are thus provided as a pseudo-quality flag. The higher the fraction for a given size bin, the more robustly the reported statistics for coating thickness may represent the BC-containing particles sampled in this size bin.",
            "units": "unitless",
            "coordinates": "distribution size_bin",
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, FractionSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' are due to missing data or to instrument issues.",
            "instrument": "Coating thickness on BC-containing particles are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original particle is derived from a calibration relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "LEO_BHBL_20bin_stats_td_icing/leo_N_per_bin",
            "dims": ("distribution","size_bin"),
        },
        "FractionSuccessfulCoatThickPerSizeBin": {
            "short_name": "FractionSuccessfulCoatThickPerSizeBin",
            "long_name": "The number fraction of BC-containing particles sampled in each size bin with a successful determination of their coating thickness. Due to the scattering sensitivity range of the SP2-D (190-500 nm), a coating thickness could not always be determined for each BC-containing particle; The total number and fraction of BC-containing particles with a successful determination of coating thickness are thus provided as a pseudo-quality flag. The higher the fraction for a given size bin, the more robustly the reported statistics for coating thickness may represent the BC-containing particles sampled in this size bin.",
            "units": "unitless",
            "coordinates": "distribution size_bin",
            "ancillary_variables": "Time_Start, Time_Stop, InletType, NumberPurelyScatParticles, NumberBCContainingParticles, NumberBCContainingParticlesPerSizeBin, NumberSuccessfulCoatThickPerSizeBin",
            "missing_value": -9999,
            "flag_meanings": "Points flagged with '-9999' indicate that there were no BC-containing particles sampled within a given size bin. As there were no BC-containing particles sampled in that size bin, the fraction of BC-containing particles with a successful determination of coating thickness is not meaningful and thus reported as '-9999.'",
            "instrument": "Coating thickness on BC-containing particles are based on measurements made by a Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
            "comment": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original particle is derived from a calibration relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
            "source": "LEO_BHBL_20bin_stats_td_icing/leo_frac_per_bin",
            "dims": ("distribution","size_bin"),
        },
    }
}

global_attrs = {
    "Conventions": "CF-1.9",
    "data_product_groups": "ROOT; BC Mass Conc 1 Hz STP; BC Mass, Size, Coating Thickness Distributions STP",
    "data_processing_date": "08 January 2026",
    "data_use_guideline": "This is publication quality data. Please consult the PI and/or the file_originator prior to use.",
    "file_originator": "Eva-Lou Edwards",
    "file_originator_contact": "evalouedwards38@gmail.com",
    "flight_start_date": "",
    "history": "All variables are being published for the first time (R0) except BC_mass. An R0 version of BC_mass was previously provided on 05 December 2024 in ICARTT file format on https://www-air.larc.nasa.gov/cgi-bin/ArcView/arcsix",
    "institution": "NASA Langley Research Center",
    "keywords": "In situ, black carbon, aerosol, SP2, mass concentrations, black carbon core size distribution, black carbon core mass distribution, coating thickness distribution on black carbon cores",
    "last_modified_date": "20260108",
    "ACVSNC_standard_name_URL": "https://www-air.larc.nasa.gov/missions/etc/AtmosphericCompositionVariableStandardNames.pdf",
    "ACVSNC_standard_name_version": "1.0",
    "measurement_platform": "NASA P-3 Orion",
    "PI_contact": "luke.ziemba@nasa.gov",
    "PI_name": "Luke D. Ziemba",
    "platform_identifier": "N426NA",
    "platform_type": "AirMobile",
    "ProcessingLevel": "L2",
    "project": "ARCSIX",
    "references": "Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013.25 mb); Instrument response is calibrated using monodisperse Aquadag soot surrogate particles; Data processing was done using PySP2 and Python; BC quantification was done using the broad-band high-gain and low-gain detectors; Approximate detectable size range of BC cores is 70-525nm diameter particles. Exact size range depends on the density of incandescing particles; BC coating thickness is derived by subtracting the BC core radius from the radius of the original BC-containing particle. The size of the original BC-containing particle is derived from a calibration curve relating the size of known ammonium sulfate particles to their scattering signals in the SP2-D. Thus, coatings on in situ BC-containing particles are assumed to be composed of ammonium sulfate; The detectable size range for coated BC-containing particles is 190-500 nm. Exact size range depends on the composition of the coating on BC-containing particles; Data in this file are time synced to response of DLH water; Data affected by isokinetic inlet icing and other unfavorable sampling conditions have been removed; Data potentially contaminated by cloud droplet shatter/splatter effects have not been removed",
    "source": "Single Particle Soot Photometer (SP2-D), manufactured by Droplet Measurement Technologies, Inc.",
    "summary": "SP2-D in situ accumulation mode aerosol black carbon mass concentrations, number size distributions, mass size distributions, and coating thickness distributions and statistics of BC-containing particles sampled from the NASA P-3 Orion during ARCSIX on ",
    "time_coverage_end": "",
    "time_coverage_resolution": "1 s for BC mass concentrations, and irregular for BC size, mass, and coating thickness distributions and statistics",
    "time_coverage_start": "",
    "title": "ARCSIX LARGE SP2 P3B Measurements",
    "VersionID": "R0",
    "comment": "Luke Ziemba, Matt Brown, Eva-Lou Edwards, Francesca Gallo, Rich Moore, Michael Shook, and Edward Winstead were each graciously involved in either collecting and/or processing the SP2-D data provided in this file."
}

tkoff_land_excel_path = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
tkoff_land_info = pd.read_excel(tkoff_land_excel_path, sheet_name = 'P3_ARCSIX_RFs')

final_files.create_paths_for_hdf_files(hdf5_folder, destination_folder,
                                       datasets_to_move, global_attrs,
                                       tkoff_land_info, 
                                       target_files=target_files,
                                       exclude_files=exclude_files)


        