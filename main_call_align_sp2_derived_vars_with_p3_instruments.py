# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 11:01:24 2025

@author: eedward5

Processing data to be aligned with other instrumentation on the P3. 
"""
import os
import numpy as np
import import_ICARTT
import pandas as pd

import X_STP_Corrections_TimeSync_IsoCVI_separate_LWCIcingfilter as corrections

import psutil
print(f"Available RAM: {psutil.virtual_memory().available / 1024**2:.2f} MB")

hdf5_folder = r"D:\ARCSIX\Data\Raw from SP2\Exported SP2 HDF5\Folders to Operate"
# %% Need to import merge file data from other instrument teams. This will be critical for filtering SP2 data for CVI/Isokinetic inlet and 
# creating a science story.

main_dir = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Merges_20250326_Bnnt_Brwn_Dskn_Lwsn_Prkns_Prtt_Srshian_Thrnhll_Wng_Zmba'
merge_extra = True
extra_dir = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Lawson_F2DS10H_20250326'
output_dir = r'D:\ARCSIX\Data\Python Processed\Merge Data NetCDF'

# merge_data_all = import_ICARTT.load_all_icartt_to_xarray(main_dir, output_dir, merge_extra=merge_extra, extra_dir=extra_dir)
import_ICARTT.load_all_icartt_to_xarray(main_dir, output_dir, merge_extra=merge_extra, extra_dir=extra_dir)

# %% Need to get most recent version of CVI inlet flag.
# Import Merge file data
rfs = np.arange(1,21)
icartt_folder = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\Updated_CVI_Flag'  # Change this to the path of your ICARTT files
inletflag_data, inletflag_varnames = import_ICARTT.load_ICARTT_data(icartt_folder, rfs) 

# I want to rename the keys because they are too long.

inletflag_data_new = {f"RF{str(v['RF']).zfill(2)}": v for k, v in inletflag_data.items()}
# %% Look for negative values in inletflag_data_new
for rf, rf_dict in inletflag_data_new.items():
    data = rf_dict['data']
    bad_mask = data['InletFlag_LARGE'] < 0
    if bad_mask.any():
        print(f"{rf} - {bad_mask.sum().item()}")
        bad_times = data['Time_Mid'].where(bad_mask,drop=True)
        print(bad_times.values)
# %% Need to add most recent version of CVI flag to the Merge Data NetCDF files.

merge_data_folder = r"D:\ARCSIX\Data\Python Processed\Merge Data NetCDF"
# Need to create map for key in inlet flag new dictionary and the netcdf files.
all_files = sorted([f for f in os.listdir(merge_data_folder) if f.endswith('.nc')])
rf_to_filename = {f'RF{str(i+1).zfill(2)}': all_files[i] for i in range(len(all_files))}

corrections.add_new_inlet_flag_to_netcdf(merge_data_folder, inletflag_data_new, rf_to_filename)
# %% Check inlet flag to see if there are any negative values.
nc_folder = r'D:\ARCSIX\Data\Python Processed\Merge Data NetCDF'
corrections.print_negative_inlet_flags(nc_folder)
# %% Now preparing SP2 data for export as ICARTT file as well as saving different steps in the data filtering process as netcdf files. 
# This includes converting volume concentrations to standard temperature and pressure concentrations
# Separating isokinetic inlet periods from CVI periods
# Applying the time sync to isokinetic and CVI periods separately
# Filtering isokinetic periods for 'bad' periods, such as those experiencing icing or during filter tests
merge_data_folder = r"D:\ARCSIX\Data\Python Processed\Merge Data NetCDF"
icing_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\Isokinetic Inlet Icing\LARGE Isokinetic Inlet Problem Periods.xlsx"
takeoff_landing_excel_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\During Field Campaign\LARGE\ARCSIX Takeoff and Landing Times_MyCopy.xlsx"
takeoff_landing_excel_sheet = 'P3_ARCSIX_RFs'
cvi_outpath = r"D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\CVI NetCDF"
iso_outpath = r"D:\ARCSIX\Data\Python Processed\Merge SP2 CVI Isokinetic NetCDF\Isokinetic NetCDF"
# Ideal gas law style conversion
T0 = 273.15  # K
P0 = 1013.25  # hPa or mbar
subgroup_ds_names = {
    'root': ['Time1Hz_SPM'],
    'ConcTser': ['ChamberP','ChamberT','ChamberTime'], # Have a greater number of rows, all have the same number of rows as ChamberTime
    'SizeMassDist_1s_Resolution': ['Lognorm_diam_bdr_nm','Lognorm_diam_midpts_nm','Time_bin_centers','TotTrig'], # TotTrig has the same number of rows as Time_1Hz_SPM
    'SizeDistrPython_DontMatchIgor': ['BHBL_BCMassConc', # All of these have the same number of rows as Time_1Hz_SPM
                   'BHBL_BCMassDistr_realmass',
                   'BHBL_BCMeasDiamBoundaries_nm',
                   'BHBL_BCMeasMidptDiam_nm',
                   'BHBL_BCNumb',
                   'BHBL_BCNumbConc',
                   'BHBL_BCNumbDistr',
                   'SCLG_ScatMeasDiamBoundaries_nm',
                   'SCLG_ScatMeasMidptDiam_nm',
                   'SCLG_ScatNumbDistr',
                   'SHSL_ScatNumb',
                   'SHSL_ScatNumbConc'],
    'LognormDistrPython_DontMatchIgor': ['BHBL_BCMass_real_lognorm_distr_ugm3', # All of these have the same number of rows as Time_1Hz_SPM
                'BHBL_BCNumb_lognorm_distr_cm3',
                'SCLG_ScatNumb_lognorm_distr_cm3']
    }

dim_name_map = {
    'Time1Hz_SPM': 'time',
    'ChamberP': 'time',
    'ChamberT': 'time',
    'ChamberTime': 'time',
    'Lognorm_diam_bdr_nm': 'lognorm_bin_edge_101',
    'Lognorm_diam_midpts_nm': 'lognorm_distr_100',
    'Time_bin_centers': 'time',
    'TotTrig': 'time',
    'BHBL_BCMassConc': 'time',
    'BHBL_BCMassDistr_realmass': ('time','meas_bc_distr_50'),
    'BHBL_BCMeasDiamBoundaries_nm': 'meas_bc_distr_edge_51',
    'BHBL_BCMeasMidptDiam_nm': 'meas_bc_distr_50',
    'BHBL_BCNumb': 'time',
    'BHBL_BCNumbConc': 'time',
    'BHBL_BCNumbDistr': ('time','meas_bc_distr_50'),
    'SCLG_ScatMeasDiamBoundaries_nm': 'meas_scat_distr_edge_51',
    'SCLG_ScatMeasMidptDiam_nm': 'meas_scat_distr_50',
    'SCLG_ScatNumbDistr': ('time','meas_scat_distr_50'),
    'SHSL_ScatNumb': 'time',
    'SHSL_ScatNumbConc': 'time',
    'BHBL_BCMass_real_lognorm_distr_ugm3': ('time','lognorm_distr_100'),
    'BHBL_BCNumb_lognorm_distr_cm3': ('time','lognorm_distr_100'),
    'SCLG_ScatNumb_lognorm_distr_cm3': ('time','lognorm_distr_100')
}

concentration_vars_to_stp = [
    'BHBL_BCMassConc',
    'BHBL_BCMassDistr_realmass',
    'BHBL_BCNumbConc',
    'BHBL_BCNumbDistr',
    'SCLG_ScatNumbDistr',
    'SHSL_ScatNumbConc',
    'BHBL_BCMass_real_lognorm_distr_ugm3',
    'BHBL_BCNumb_lognorm_distr_cm3',
    'SCLG_ScatNumb_lognorm_distr_cm3'
]

# Need to get the time shift for each flight.
time_lag_filepath = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Excel\TimeLagCalcs_Shook_Add_SP2_CVI_Delays.xlsx"
sheet = 'Final_Adjustments'
col = 'Final shift all data'

# Read the Excel sheet
df = pd.read_excel(time_lag_filepath, sheet_name=sheet)
# Access the specific column
time_lags = df[col]

preserved_vars = [
    "ALT_PERKINS", "CH4_ppm_DISKIN", "CO2_ppm_DISKIN", "CO_ppm_DISKIN", "Day_Of_Year_BENNETT", 
    "GPS_Altitude_BENNETT", "GPS_alt_m", "H2O_DLH_DISKIN", "InletFlag_LARGE", "InletFlag_LARGE_ZIEMBA", 
    "LAT_PERKINS", "LON_PERKINS", "Latitude_BENNETT", "Latitude_deg", "Longitude_BENNETT", "Longitude_deg", 
    "O3_ppbv_DISKIN", "PALT_ft", "Pitch_deg", "Potential_Temp_BENNETT", "Pressure_Altitude_BENNETT", 
    "Pstat_mb", "RHi_DLH_DISKIN", "RHw_DLH_DISKIN", "Roll_deg", "STP_correction_factor", 
    "Solar_Zenith_Angle_BENNETT", "Static_Air_Temp_BENNETT", "Static_Air_Pressure_BENNETT", "Time1Hz_SPM", 
    "Time_Start", "Time_Stop", "Tstat_degC", "WDIR_deg", "WSPD_ms-1", "w_ms-1", "time"
]

corrections.process_SP2_STP_CVI_timesync_icing(hdf5_folder, merge_data_folder, takeoff_landing_excel_filepath, takeoff_landing_excel_sheet, icing_excel_filepath, cvi_outpath, iso_outpath, T0, P0, subgroup_ds_names, dim_name_map, concentration_vars_to_stp, time_lags, preserved_vars)
