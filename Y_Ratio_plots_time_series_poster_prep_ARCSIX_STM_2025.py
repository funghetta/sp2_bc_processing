# -*- coding: utf-8 -*-
"""
Created on Mon May  5 10:21:45 2025

@author: eedward5

Scripts for plotting various relationships for the ARCSIX 2025 science team meeting.
"""

import os
import re
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from datetime import datetime, timedelta
from matplotlib.gridspec import GridSpec
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
from matplotlib import cm, colors
from collections import defaultdict
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import seaborn as sns

# %% Helper functions

def extract_date_and_rf(filename):
    match = re.match(r'(RF\d+)_([\d]{8})', filename)
    if match:
        rf = match.group(1)
        date_str = match.group(2)        
        return rf, date_str
    return None, None

def replace_bad_values(ds, varnames):
    for v in varnames:
        if v in ds:
            data = ds[v]
            mask = data == -888888
            count = mask.sum().item()  # Convert xarray or numpy scalar to Python int
            ds[v] = data.where(~mask, np.nan)
            print(f"{v}: replaced {count} values with NaN")
    return ds

def replace_nan_with_0_only_where_some_data_exists(ds, var_names):
    # Stack the variables into a 2D array: shape (n_vars, n_time)
    stack = np.stack([ds[var].values for var in var_names])

    # Identify time points (columns) where all values are NaN
    all_nan_columns = np.all(np.isnan(stack), axis=0)  # shape: (n_time,)

    # Fill NaNs with 0 only where NOT all NaN
    stack_filled = np.where(np.isnan(stack) & ~all_nan_columns, 0, stack)

    # Update the dataset with filled values (preserving original NaNs for all-NaN time points)
    for i, var in enumerate(var_names):
        ds[var] = (ds[var].dims, stack_filled[i])

    return ds

def nan_gaussian_filter1d(y, sigma):
    y = np.asarray(y, dtype=float)
    nan_mask = np.isnan(y)

    # Replace NaNs with 0s for smoothing
    y_filled = np.where(nan_mask, 0, y)
    
    # Create a weight array: 0 where NaN, 1 elsewhere
    weights = (~nan_mask).astype(float)

    # Smooth both data and weights
    y_smooth = gaussian_filter1d(y_filled, sigma=sigma)
    weight_smooth = gaussian_filter1d(weights, sigma=sigma)

    # Avoid division by zero
    with np.errstate(invalid='ignore', divide='ignore'):
        result = y_smooth / weight_smooth
        result[weight_smooth == 0] = np.nan

    # Restore NaNs exactly where they originally were (optional but often desired)
    result[nan_mask] = np.nan
    return result

def get_percentile_distribution(var_distr, percentile):
    perc_curve = np.zeros(var_distr.shape[1])
    for i in range(var_distr.shape[1]):
        perc_curve[i] = np.nanpercentile(var_distr[:,i], percentile)
        
    return perc_curve

def conc_bins_for_pdfs(folder, vars_to_bin):
    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    conc_bin_dict = {}

    for var in vars_to_bin:
        distr_data = []

        for f in nc_files:
            with xr.open_dataset(f) as ds:
                data = ds[var].values
                if not np.all(np.isnan(data)):
                    distr_data.append(data)

        combined_data = np.concatenate([d.ravel() for d in distr_data])
        vmin = np.nanpercentile(combined_data, 1)
        vmax = np.nanpercentile(combined_data, 99)
        conc_bin_dict[var] = np.linspace(vmin, vmax, 100)
        print(f"{var}: vmin={vmin:.2e}, vmax={vmax:.2e}")

    return conc_bin_dict

def compute_pdf_matrix(data_matrix, conc_bins):
    n_bins = len(conc_bins) - 1
    
    # Handle 1D input: flatten and compute single PDF
    if data_matrix.ndim == 1:
        col_data = data_matrix[~np.isnan(data_matrix)]
        if col_data.size == 0:
            return np.zeros(n_bins)

        bin_indices = np.digitize(col_data, conc_bins) - 1
        valid_bin_indices = (bin_indices >= 0) & (bin_indices < n_bins)
        counts = np.bincount(bin_indices[valid_bin_indices], minlength=n_bins)
        return counts / col_data.size
    
    n_cols = data_matrix.shape[1]
    pdf_matrix = np.zeros((n_bins, n_cols))
    
    for j in range(n_cols):
        col_data = data_matrix[:,j]
        col_data = col_data[~np.isnan(col_data)] # Exclude NaN values
        if col_data.size == 0:  # If there is at least one non-NaN value, function will continue
            continue
        
        bin_indices = np.digitize(col_data, conc_bins) - 1
        valid_bin_indices = (bin_indices >= 0) & (bin_indices < n_bins)
        counts = np.bincount(bin_indices[valid_bin_indices], minlength=n_bins)
        pdf_matrix[:,j] = counts/col_data.size # Divide number of counts in each concentration bin by the number of non-NaN values in that size bin during the whole flight.
     
    return pdf_matrix

def compute_typical_mode(distr_array, distr_midpts_nm, method='median'):
    """
    Computes the typical mode diameter from an array of distributions.

    Parameters:
    - distr_array: shape (n_samples, n_bins), raw dN/dlogDp or mass distributions
    - distr_midpts_nm: 1D array of bin midpoints (same length as n_bins) - comes as a list so I need to convert
    - method: 'median' or 'mean' of the peak diameters across samples

    Returns:
    - mode_diameter: scalar value (in nm) representing the typical mode
    """
    if distr_array.shape[1] != len(distr_midpts_nm):
        raise ValueError("Mismatch between distribution shape and midpoints length.")
    
    distr_midpts_nm = np.asarray(distr_midpts_nm)
    
    # Filter out rows with no signal
    valid_rows = np.any(np.isfinite(distr_array) & (distr_array > 0), axis=1)
    filtered_array = distr_array[valid_rows]
    
    N_valid = filtered_array.shape[0]

    if N_valid == 0:
        return 0, np.nan  # No valid data

    # Replace NaNs with -inf so they don't get picked as max
    safe_array = np.where(np.isfinite(filtered_array), filtered_array, -np.inf)
    
    # Get the index of the peak in each sample
    peak_indices = np.argmax(safe_array, axis=1)
    
    # Compute mode diameter for each sample
    mode_diameters = distr_midpts_nm[peak_indices]
    
    # Return typical mode
    if method == 'median':
        return N_valid, np.median(mode_diameters)
    elif method == 'mean':
        return N_valid, np.mean(mode_diameters)
    else:
        raise ValueError("method must be 'median' or 'mean'")

def compute_time_edges(time_seconds):
    time_edges = np.concatenate([
    [time_seconds[0] - (time_seconds[1] - time_seconds[0]) / 2],
    (time_seconds[:-1] + time_seconds[1:]) / 2,
    [time_seconds[-1] + (time_seconds[-1] - time_seconds[-2]) / 2]
])
    
    return time_edges

def compute_fims_diam_edges(fims_midpts, dlogDp):
    fims_midpts = np.array(fims_midpts) # Convert list to array
    factor = 10 ** (dlogDp / 2)
    
    fims_edges = np.zeros(len(fims_midpts) + 1)
    fims_edges[1:-1] = np.sqrt(fims_midpts[:-1] * fims_midpts[1:])
    fims_edges[0] = fims_midpts[0] / factor
    fims_edges[-1] = fims_midpts[-1] * factor
    
    return fims_edges

def convert_date_ranges(date_rf_map, periods_of_interest):
    date_ranges_dict = {}

    for rf, periods in periods_of_interest.items():
        if rf in date_rf_map:
            date_label = date_rf_map[rf]
            date_str = f"{rf}_{date_label}"
            
            time_ranges = []
            for start_str, end_str in periods:
                start_time = datetime.strptime(start_str, '%H:%M').time()
                end_time = datetime.strptime(end_str, '%H:%M').time()
                time_ranges.append((start_time, end_time))
        
            date_ranges_dict[date_str] = time_ranges
            
    return date_ranges_dict

def compute_ratios(ds, lwc_icing_mask):
    with np.errstate(divide='ignore', invalid='ignore'):
        x_ratio = ds['BHBL_BCNumb'].where(lwc_icing_mask) / ds['SHSL_ScatNumb'].where(lwc_icing_mask)
        # x_ratio = ds['BHBL_BCNumb'] / (ds['BHBL_BCNumb'] + ds['SHSL_ScatNumb'])
        y_ratio = ds['CNgt10nm_nonvol_ZIEMBA'].where(lwc_icing_mask) / ds['CNgt10nm_ZIEMBA'].where(lwc_icing_mask)
        
        try:
            smoke = ds['NumFrac_AgedSmoke_PRATT'].where(lwc_icing_mask)
        except:
            smoke = ds['NumFrac_AgedSmoke'].where.where(lwc_icing_mask)
        try:
            h2so4 = ds['NumFrac_SulfuricAcid_PRATT'].where(lwc_icing_mask)
        except:
            h2so4 = ds['NumFrac_SulfuricAcid'].where(lwc_icing_mask)
            
        color1 = smoke / h2so4
        color2 = ds['Org_AMS_STP_ZIEMBA'].where(lwc_icing_mask) / ds['SO4_AMS_STP_ZIEMBA'].where(lwc_icing_mask)
    return x_ratio, y_ratio, color1, color2                
# %% Helper plotting functions
def shade_flag_regions(axs, time, flag, color, label=None):
    """Shades regions where flag==1 for all provided axes"""
    in_region = False
    start = None
    for i, val in enumerate(flag.values):
        if val == 1 and not in_region:
            in_region = True
            start = time[i]
        elif val != 1 and in_region:
            in_region = False
            end = time[i]
            for ax in axs:
                ax.axvspan(start, end, color=color, alpha=0.3, label=label if label else "")
            label = None  # only show label once

    # Handle case where icing continues till end
    if in_region:
        for ax in axs:
            ax.axvspan(start, time[-1], color=color, alpha=0.3, label=label if label else "")

def plot_flight_diagnostics_to_axes(ds, fig, axs, t_start, t_end, base_date, date_label, fims_properties, default_ranges, fs2, lwc_icing_mask):
    alpha = 0.3
    time_spm = ds['Time_Start']
    time_edges = compute_time_edges(time_spm.values)
    
    time = base_date + pd.to_timedelta(time_spm.values, unit='s')
    time_edges_dt = base_date + pd.to_timedelta(time_edges, unit='s')
    
    ds = replace_nan_with_0_only_where_some_data_exists(ds, [
        'NumFrac_AgedSmoke_PRATT', 'NumFrac_Dust_PRATT', 'NumFrac_Other_PRATT',
        'NumFrac_SeaSalt_PRATT', 'NumFrac_Soot_PRATT', 'NumFrac_SulfuricAcid_PRATT'
    ])

    # Load all relevant variables
    CO_ppb = ds['CO_ppm_DISKIN'].values * 1000
    BHBL = ds['BHBL_BCNumbConc_STP'].where(lwc_icing_mask)
    SHSL = ds['SHSL_ScatNumbConc_STP'].where(lwc_icing_mask)
    ALT = ds['GPS_Altitude_BENNETT'].where(lwc_icing_mask)

    CN = ds['CNgt10nm_ZIEMBA'].where(lwc_icing_mask)
    CN_nonvol = ds['CNgt10nm_nonvol_ZIEMBA'].where(lwc_icing_mask)

    AMS_Org = ds['Org_AMS_STP_ZIEMBA'].where(lwc_icing_mask)
    AMS_SO4 = ds['SO4_AMS_STP_ZIEMBA'].where(lwc_icing_mask)
    AMS_NO3 = ds['NO3_AMS_STP_ZIEMBA'].where(lwc_icing_mask)
    AMS_NH4 = ds['NH4_AMS_STP_ZIEMBA'].where(lwc_icing_mask)
    AMS_Chl = ds['Chl_AMS_STP_ZIEMBA'].where(lwc_icing_mask)

    Frac_Smoke = ds['NumFrac_AgedSmoke_PRATT'].where(lwc_icing_mask)
    Frac_Dust = ds['NumFrac_Dust_PRATT'].where(lwc_icing_mask)
    Frac_Other = ds['NumFrac_Other_PRATT'].where(lwc_icing_mask)
    Frac_SeaSalt = ds['NumFrac_SeaSalt_PRATT'].where(lwc_icing_mask)
    Frac_Soot = ds['NumFrac_Soot_PRATT'].where(lwc_icing_mask)
    Frac_H2SO4 = ds['NumFrac_SulfuricAcid_PRATT'].where(lwc_icing_mask)
    
    # Get FIMS data
    fims_distr = ds['FIMS_WANG'].where(lwc_icing_mask)
    fims_midpt_diams = fims_properties['midpt_diams_nm']
    fims_dlogDp = fims_properties['fims_dlogDp']
    fims_edge_diams = compute_fims_diam_edges(fims_midpt_diams, fims_dlogDp)
    # Num fractions
    stack_data = np.stack([
        Frac_Smoke.values,
        Frac_Dust.values,
        Frac_Other.values,
        Frac_SeaSalt.values,
        Frac_Soot.values,
        Frac_H2SO4.values
    ])
    
    # Normalize so columns (i.e., time points) sum to 1
    stack_data_sum = np.nansum(stack_data, axis=0)
    stack_data_norm = np.divide(
        stack_data,
        stack_data_sum,
        out=np.zeros_like(stack_data),
        where=stack_data_sum != 0
    )

    # Ratios
    ratio_BHBL_SHSL = BHBL / SHSL
    ratio_CN_nonvol = CN_nonvol / CN
    ratio_AMS = AMS_Org / AMS_SO4
    ratio_PRATT = Frac_Smoke / Frac_H2SO4 # Modified on 7/22/2025 from Frac_Soot / Frac_H2SO4
    
    ratio_BHBL_SHSL = xr.where((ratio_BHBL_SHSL > 0) & np.isfinite(ratio_BHBL_SHSL), ratio_BHBL_SHSL, np.nan)
    ratio_CN_nonvol = xr.where((ratio_CN_nonvol > 0) & np.isfinite(ratio_CN_nonvol), ratio_CN_nonvol, np.nan)
    ratio_AMS = xr.where((ratio_AMS > 0) & np.isfinite(ratio_AMS), ratio_AMS, np.nan)
    ratio_PRATT = xr.where((ratio_PRATT > 0) & np.isfinite(ratio_PRATT), ratio_PRATT, np.nan)
    
    # Want to smooth data so that it looks better when plotting as a time series
    # Apply rolling mean (e.g., 60-second window)
    smoothed_BHBL = nan_gaussian_filter1d(BHBL.values, sigma=5)
    smoothed_SHSL = nan_gaussian_filter1d(SHSL.values, sigma=5)
    smoothed_ratio_BHBL_SHSL = nan_gaussian_filter1d(ratio_BHBL_SHSL.values, sigma=5)
    smoothed_ratio_AMS = nan_gaussian_filter1d(ratio_AMS.values, sigma=5)
    
    # Now plot time series (6 columns)
    # Row 0 - Altitude and AMS org:SO4 ratio
    axs[0].axvspan(t_start, t_end, color='gray', alpha=alpha) # Plot the time period of interest in gray
    axs[0].plot(time, ALT, label='Altitude', color='black', alpha=1)
    axs[0].set_ylabel('Altitude (m)', fontsize=fs2) 
    
    ax0r = axs[0].twinx()
    # ax0r.plot(time, smoothed_ratio_AMS, label= r'AMS Org:SO$_4^{2-}$', color='red')        
    # ax0r.set_ylabel(r'Org:SO$_4^{2-}$', fontsize=fs2)
    # ax0r.set_ylim(default_ranges['ratio_AMS']) 
    ax0r.plot(time, CO_ppb, label= r'CO', color='red')        
    ax0r.set_ylabel(r'CO (ppb)', fontsize=fs2)
    ax0r.set_ylim(default_ranges['co'])               
            
    # Row 1 - BHBL & SHSL
    axs[1].axvspan(t_start, t_end, color='gray', alpha=alpha) # Plot the time period of interest in gray
    axs[1].plot(time, smoothed_BHBL, label='Incand', color='orange')
    axs[1].plot(time, smoothed_SHSL, label='Pure scat', color='xkcd:sky blue')
    axs[1].set_ylabel('cm$^{-3}$', fontsize=fs2)
    axs[1].set_ylim(default_ranges['shsl'])        
    
    ax1r = axs[1].twinx()
    ax1r.plot(time, smoothed_ratio_BHBL_SHSL, label='incand:scatt', color='purple')
    ax1r.set_ylabel('Incand:pure scat', fontsize=fs2)
    ax1r.set_ylim(default_ranges['ratio_bhbl_shsl'])

    # Row 2 - CN & CN_nonvol
    axs[2].axvspan(t_start, t_end, color='gray', alpha=alpha) # Plot the time period of interest in gray
    axs[2].plot(time, CN, label='CN', color='blue')
    axs[2].plot(time, CN_nonvol, label='CN_nonvol', color='red')
    axs[2].set_ylabel('cm$^{-3}$', fontsize=fs2)
    axs[2].set_ylim(default_ranges['cn'])        
    
    ax2r = axs[2].twinx()
    ax2r.plot(time, ratio_CN_nonvol, label='non-vol:total CN', color='xkcd:neon green')        
    ax2r.set_ylabel('Non-vol CN:tot CN', fontsize=fs2)
    ax2r.set_ylim(default_ranges['ratio_CN_nonvol'])

    # Row 3 - AMS masses
    axs[3].axvspan(t_start, t_end, color='gray', alpha=alpha) # Plot the time period of interest in gray
    axs[3].stackplot(time, AMS_Org, AMS_SO4, AMS_NO3, AMS_NH4, AMS_Chl,
                     labels=['Org', 'SO4', 'NO3', 'NH4', 'Chl'],
                     colors=['green', 'red', 'blue', 'orange', 'pink'])
    axs[3].set_ylabel(r'$\mu$g m$^{-3}$', fontsize=fs2)
    axs[3].set_ylim(default_ranges['total_ams_mass'])

    # Row 4 - PRATT fractions
    # axs[4].axvspan(t_start, t_end, color='gray', alpha=alpha) # Plot the time period of interest in gray
    axs[4].stackplot(time, *stack_data_norm,
                     labels=['Smoke', 'Dust', 'Other', 'SeaSalt', 'Soot', 'H2SO4'],
                     colors=['orange', 'brown', 'gray', 'blue', 'black', 'red'])
    axs[4].set_ylabel('Number fraction', fontsize=fs2)
    
    ax4r = axs[4].twinx()
    ax4r.plot(time, ratio_PRATT, label='Aged smoke:H$_2$SO$_4$-rich', color='purple')
    ax4r.set_ylabel('Aged smoke:H$_2$SO$_4$-rich', fontsize=fs2)
    ax4r.set_ylim(default_ranges['ratio_ATOF'])
    
    # Now for FIMS size distribution time series
    pcm = axs[5].pcolormesh(time_edges_dt, fims_edge_diams, fims_distr, 
                            cmap='rainbow', vmin=default_ranges['fims'][0], 
                            vmax=default_ranges['fims'][1], shading='auto')
    axs[5].set_yscale('log')
    axs[5].set_ylabel('FIMS D$_p$ (nm)')
    axs[5].set_xlabel('Time')
    
    # cbar = fig.colorbar(pcm, ax=axs[5], orientation='horizontal', pad=0.2)
    # cbar.set_label('dN/dlogDp (cm$^{-3}$)', fontsize=fs2)
    
    axs[0].legend(loc='upper left', bbox_to_anchor=(0.15, 0.9))
    ax0r.legend(loc='upper right')
    
    axs[1].legend(loc='upper left')
    ax1r.legend(loc='upper right')
    
    axs[2].legend(loc='upper left')
    ax2r.legend(loc='upper right')
    
    # Row 3 legend (axs14 and ax14r)
    axs[3].legend(loc='lower center', bbox_to_anchor=(0.5, 0.91), ncol=5, fontsize=fs2, frameon=False)
    
    # Row 4 legend (axs21 and ax21r)
    axs[4].legend(loc='lower center', bbox_to_anchor=(0.5, 0.91), ncol=6, fontsize=fs2, frameon=False)
    # ax4r.legend(loc='lower center', bbox_to_anchor=(0.8, 0.9), ncol=1, fontsize=fs2, frameon=False)
    
    # Format for time (HH:MM)
    time_formatter = mdates.DateFormatter('%H:%M')
    axs[5].xaxis.set_major_formatter(time_formatter)
    
    # Add date label under the x-axis
    axs[5].set_xlabel(f'Time (UTC) on {pd.to_datetime(date_label).strftime("%Y-%m-%d")}', fontsize=fs2)
    
    # Adjust tick label font size for all axes
    for ax in axs:
        ax.xaxis.set_major_formatter(time_formatter)
        ax.tick_params(axis='both', which='major', labelsize=fs2)  # or whatever size you want

def plot_focus_scatter(ds, fig, time_mask, lwc_icing_mask, ax1, ax2, default_ranges, fs2):
    x_ratio, y_ratio, color1, color2 = compute_ratios(ds, lwc_icing_mask)
        
    # Flatten and remove NaNs for clean scatter plots
    valid_mask = np.isfinite(x_ratio) & np.isfinite(y_ratio)
    x_all = x_ratio.where(valid_mask).values
    y_all = y_ratio.where(valid_mask).values
    
    ax1.scatter(x_all, y_all, c='gray', s=5)
    ax2.scatter(x_all, y_all, c='gray', s=5)
    
    # Apply time mask as xarray to keep alignment
    time_xr_mask = xr.DataArray(time_mask, coords={"time": ds['time']}, dims="time")
    period_mask = valid_mask & time_xr_mask
    
    x_focus = x_ratio.where(period_mask).values
    y_focus = y_ratio.where(period_mask).values
    c1 = color1.where(period_mask).values
    c2 = color2.where(period_mask).values
    
    sc1 = ax1.scatter(x_focus, y_focus, c=c1, cmap='rainbow_r', 
                          vmin=default_ranges['ratio_ATOF'][0], 
                          vmax=default_ranges['ratio_ATOF'][1], s=5)
    sc2 = ax2.scatter(x_focus, y_focus, c=c2, cmap='rainbow_r', 
                           vmin=default_ranges['ratio_AMS'][0], 
                           vmax=default_ranges['ratio_AMS'][1], s=5)
    
    #ax1.set_title("ATOF soot:H2SO4-rich", fontsize=fs2, fontweight='bold')
    #ax2.set_title("AMS Org:SO₄", fontsize=fs2, fontweight='bold')
    
    for ax in [ax1, ax2]:
        ax.set_xlabel("Incandescent:purely scattering", fontsize=fs2)
        ax.set_ylabel("Non-vol CN:Total CN", fontsize=fs2)
        ax.set_xlim(default_ranges['ratio_bhbl_shsl'])
        ax.set_ylim(default_ranges['ratio_CN_nonvol'])
    
    fig.colorbar(sc1, ax=ax1, orientation='vertical', label='ATOF Aged smoke:H2SO4-rich')
    fig.colorbar(sc2, ax=ax2, orientation='vertical', label='AMS Org:SO4')
    ax.tick_params(axis='both', which='major', labelsize=fs2)

def plot_size_distribution_uhsas(ds, fig, base_date, time_mask, lwc_icing_mask_expanded, ax, uhsas_properties, default_ranges, fs2):
    fs3 = 7
    uhsas_bin_edges = uhsas_properties['bin_edges_nm']
    uhsas_distr_trimmed_masked = ds['UHSAS_BROWN_rebinned_20_cutoff'].sel(time=time_mask)
    # uhsas_distr_trimmed_masked = uhsas_distr_trimmed.where(lwc_icing_mask_trimmed) # Don't need this mask because it was not on the same inlet.
    
    time_spm = ds['Time_Start'].sel(time=time_mask)
    time_edges = compute_time_edges(time_spm.values)
    time_edges_dt = base_date + pd.to_timedelta(time_edges, unit='s')
    
    tser = ax.pcolormesh(time_edges_dt, uhsas_bin_edges, uhsas_distr_trimmed_masked.T,
                  cmap='rainbow', vmin=default_ranges['uhsas'][0], 
                  vmax=default_ranges['uhsas'][1], shading='auto')
    ax.text(0.05, 0.95, "UHSAS", transform=ax.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    fig.colorbar(tser, ax=ax, orientation='vertical', label='dN/dlogD$_p$')
    ax.set_yscale('log')
    ax.set_ylabel('D$_p$ (nm)')
    ax.set_ylim(default_ranges['y_range_sd'])
    # ax.set_xlabel('Time')
    ax.tick_params(axis='x', which='major', labelsize=fs3)
    ax.tick_params(axis='y', which='major', labelsize=fs2)

    time_formatter = mdates.DateFormatter('%H:%M')
    ax.xaxis.set_major_formatter(time_formatter)
    
def expand_time_mask(ds, time_mask, seconds=120):
    time_index = ds['time'].values  # seconds past midnight
    time_vals = time_index[time_mask]

    if len(time_vals) == 0:
        return time_mask

    start = time_vals[0] - seconds
    end = time_vals[-1] + seconds

    return (time_index >= start) & (time_index <= end)
    
def plot_size_distribution_fims(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax, fims_properties, default_ranges, fs2):
    fs3 = 7
    
    fims_distr_trimmed = ds['FIMS_WANG'].sel(time=expanded_mask)
    fims_distr_trimmed_masked = fims_distr_trimmed.where(lwc_icing_mask_expanded)
    fims_midpt_diams = fims_properties['midpt_diams_nm']
    fims_dlogDp = fims_properties['fims_dlogDp']
    fims_bin_edges = compute_fims_diam_edges(fims_midpt_diams, fims_dlogDp)
    
    time_spm = ds['Time_Start'].sel(time=expanded_mask)
    time_edges = compute_time_edges(time_spm.values)
    time_edges_dt = base_date + pd.to_timedelta(time_edges, unit='s')
    
    tser = ax.pcolormesh(time_edges_dt, fims_bin_edges, fims_distr_trimmed_masked,
                  cmap='rainbow', vmin=default_ranges['fims'][0], 
                  vmax=default_ranges['fims'][1], shading='auto')
    ax.text(0.05, 0.95, "FIMS", transform=ax.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    fig.colorbar(tser, ax=ax, orientation='vertical', label='dN/dlogD$_p$')
    ax.set_yscale('log')
    ax.set_ylabel('D$_p$ (nm)')
    ax.set_ylim(default_ranges['y_range_sd'])
    # ax.set_xlabel('Time')
    ax.tick_params(axis='x', which='major', labelsize=fs3)
    ax.tick_params(axis='y', which='major', labelsize=fs2)

    time_formatter = mdates.DateFormatter('%H:%M')
    ax.xaxis.set_major_formatter(time_formatter)
    
def plot_size_distribution_sp2(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax, default_ranges, fs2, mode='incandescence'):
    fs3 = 7

    log_bin_edges_nm = ds['Lognorm_diam_bdr_nm'].values
    
    if mode == 'incandescence':
        var = 'BHBL_BCNumb_lognorm_distr_cm3_STP'
        y_val = None
    elif mode == 'scattering':
        var = 'SCLG_ScatNumb_lognorm_distr_cm3_STP'
        y_val = None
    else:
        print("Cannot match mode to variable for distribution.")
        
    var_distr_trimmed = ds[var].sel(time=expanded_mask)
    var_distr_trimmed_masked = var_distr_trimmed.where(lwc_icing_mask_expanded)
    
    time_spm = ds['Time_Start'].sel(time=expanded_mask)
    time_edges = compute_time_edges(time_spm.values)
    time_edges_dt = base_date + pd.to_timedelta(time_edges, unit='s')
    
    tser = ax.pcolormesh(time_edges_dt, log_bin_edges_nm, var_distr_trimmed_masked.T,
                  cmap='rainbow', vmin=default_ranges[mode][0], 
                  vmax=default_ranges[mode][1], shading='auto')
    if y_val: # This is just for the GRC and RF19 case study, so should comment out after using.
        ax.axhline(y=y_val, color='black', linestyle='--', linewidth=1)
        ax.text(0.05, 0.95, f'{mode}\nSummer mode (2-5 km): 118 nm\nMode this period: 123 nm', transform=ax.transAxes,
            fontsize=fs2, fontweight='bold', va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none',alpha=0.7, boxstyle='round,pad=0.3'))       
    else:
        ax.text(0.05, 0.95, mode, transform=ax.transAxes,
            fontsize=fs2, fontweight='bold', va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none',alpha=0.7, boxstyle='round,pad=0.3'))
    fig.colorbar(tser, ax=ax, orientation='vertical', label='dN/dlogD$_p$')
    ax.set_yscale('log')
    ax.set_ylim(default_ranges['y_range_sd'])
    ax.set_ylabel('D$_p$ (nm)')
    # ax.set_xlabel('Time')
    ax.tick_params(axis='x', which='major', labelsize=fs3)
    ax.tick_params(axis='y', which='major', labelsize=fs2)

    time_formatter = mdates.DateFormatter('%H:%M')
    ax.xaxis.set_major_formatter(time_formatter)    

def plot_latlon_map(ds, time_mask, ax, fs2):
    ax.coastlines()
    ax.gridlines()
    # Add the map features
    ax.set_extent([-100, 0, 65, 90], crs=ccrs.PlateCarree())
    pituffik_lat, pituffik_lon = 76.5298, -68.765
    
    lat = ds['Latitude_BENNETT']
    long = ds['Longitude_BENNETT']
    
    lat_trimmed = lat.sel(time=time_mask)
    long_trimmed = long.sel(time=time_mask)
    
    ax.plot(pituffik_lon, pituffik_lat, marker='*', color='black', markersize=15, 
            markeredgewidth=2, markeredgecolor='orange', transform=ccrs.PlateCarree())
    ax.text(pituffik_lon, pituffik_lat - 3, "Pituffik", 
        transform=ccrs.PlateCarree(), fontsize=fs2, color='black', 
        ha='left', va='center', fontweight='medium')
    ax.scatter(long,lat,color='gray',s=50,marker='o',alpha=1,edgecolors='none', transform=ccrs.PlateCarree())
    
    ax.scatter(long_trimmed, lat_trimmed, color='red', s=50, marker='o',alpha=1, edgecolors='none', transform=ccrs.PlateCarree())

def plot_size_distribution_pdf(ds, fig, time_mask, lwc_icing_mask, lwc_icing_mask_trimmed, ax, plot_params, fs2, mode='incandescence'):
    fs3 = 8
    if mode == 'incandescence':
        var = 'BHBL_BCNumb_lognorm_distr_cm3_STP'
        conc_bins = np.linspace(0,110,100)
    elif mode == 'scattering':
        var = 'SCLG_ScatNumb_lognorm_distr_cm3_STP'
        conc_bins = np.linspace(0,300,100)
    else:
        print("Cannot match mode to variable for distribution.")
        
    settings = plot_params[var]
    # conc_bins = settings['conc_bins']
    # pdf_color_range = settings['pdf_color_range']
    pdf_color_range = [0, 0.02]
    color_label = settings['color_label']
    x_label = settings['x_label']
    y_label = settings['y_label']
    title = settings['title']
    
    var_distr = ds[var].where(lwc_icing_mask)
    var_distr_trimmed = ds[var].sel(time=time_mask)
    var_distr_trimmed_masked = var_distr_trimmed.where(lwc_icing_mask_trimmed)   
    
    distr_midpts_nm = ds['Lognorm_diam_midpts_nm'].values
    log_bin_edges_nm = ds['Lognorm_diam_bdr_nm'].values
    
    # Get PDF for this flight
    pdf_matrix = compute_pdf_matrix(var_distr.values, conc_bins)
    X, Y = np.meshgrid(log_bin_edges_nm, conc_bins)
    pcm = ax.pcolormesh(X, Y, pdf_matrix, cmap='rainbow', vmin=pdf_color_range[0], vmax=pdf_color_range[1], shading='auto')
    ax.set_xscale('log')
    
    # Now get median distribution for the time period of interest
    median_curve = get_percentile_distribution(var_distr_trimmed_masked.values, 50)
    max_loc = np.argmax(median_curve)
    max_diam = distr_midpts_nm[max_loc]
    
    ax.plot(distr_midpts_nm, median_curve, c='black', label='Median for period of interest')
    ax.set_xscale('log')
    ax.tick_params(axis='both', which='major', labelsize=fs2)
    ax.set_xlabel(f"{x_label}", fontsize=fs2)
    ax.set_ylabel(f"{y_label}", fontsize=fs2)
    # ax.text(0.05, 0.95, title, transform=ax.transAxes,
    #     fontsize=fs3, fontweight='medium', va='top', ha='left')
    
    if mode == 'scattering':
        ax.text(0.01, 0.8, f"Scattering\nMode: {max_diam:.2f} nm", transform=ax.transAxes,
             fontsize=fs2, fontweight='bold', va='top', ha='left')        
        fig.colorbar(pcm, ax=ax, orientation='vertical', label='Probaility')
    else:
        ax.text(0.01, 0.8, f"Incandescent\nMode: {max_diam:.2f} nm", transform=ax.transAxes,
             fontsize=fs2, fontweight='bold', va='top', ha='left')
        ax.legend(fontsize=fs3) # Only add the 'Median for period of interest to left plot        

# %% Main plotting functions
def plot_ratios_by_deployment(folder, default_ranges):
    fs2 = 12

    def make_plot(file_list, deployment):
        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(6, 4, figure=fig, height_ratios=[1, 1, 1, 1, 1, 0.1], hspace=0.8)
        axes = []
        scatter_handles = []
        all_c1, all_c2 = [], []

        for i, filepath in enumerate(file_list):
            if i >= 10:
                break  # Just in case

            with xr.open_dataset(filepath) as ds:
                x_ratio, y_ratio, color1, color2 = compute_ratios(ds)

            # Flatten and remove NaNs for clean scatter plots
            valid_mask = np.isfinite(x_ratio) & np.isfinite(y_ratio)
            x = x_ratio.values[valid_mask]
            y = y_ratio.values[valid_mask]
            c1 = color1.values[valid_mask]
            c2 = color2.values[valid_mask]
            
            all_c1.extend(c1)
            all_c2.extend(c2)

            rf, date_str = extract_date_and_rf(os.path.basename(filepath))
            label = f"{rf} {date_str}"

            row = i // 2
            col = (i % 2) * 2  # 0 or 2 → two plots per flight: left and right
            ax_left = fig.add_subplot(gs[row, col])
            ax_right = fig.add_subplot(gs[row, col + 1])

            sc1 = ax_left.scatter(x, y, c=c1, cmap='viridis', 
                                  vmin=default_ranges['ratio_ATOF'][0], 
                                  vmax=default_ranges['ratio_ATOF'][1], s=5)
            sc2 = ax_right.scatter(x, y, c=c2, cmap='viridis', 
                                   vmin=default_ranges['ratio_AMS'][0], 
                                   vmax=default_ranges['ratio_AMS'][1], s=5)
            
            ax_left.set_title(f"{label} (ATOF aged smoke:H2SO4-rich)", fontsize=fs2, fontweight='bold')
            ax_right.set_title(f"{label} (AMS Org:SO₄)", fontsize=fs2, fontweight='bold')
            
            for ax in [ax_left, ax_right]:
                ax.set_xlabel("Incandescent:purely scattering", fontsize=fs2)
                # ax.set_xlabel("Incand:(incand + purely scat)", fontsize=fs2)
                ax.set_ylabel("Non-vol CN:Total CN", fontsize=fs2)
                ax.set_xlim(default_ranges['ratio_bhbl_shsl'])
                ax.set_ylim(default_ranges['ratio_CN_nonvol'])
                
            axes.append(ax_left)
            axes.append(ax_right)
            scatter_handles.append((sc1, sc2))

        # Colorbars on bottom row
        cbar_ax1 = fig.add_subplot(gs[5, 0:2])
        cbar_ax2 = fig.add_subplot(gs[5, 2:4])
        cbar1 = fig.colorbar(scatter_handles[0][0], cax=cbar_ax1, orientation='horizontal')
        cbar2 = fig.colorbar(scatter_handles[0][1], cax=cbar_ax2, orientation='horizontal')
        cbar1.set_label('ATOF-MS aged smoke:sulfuric acid', fontsize=fs2)
        cbar2.set_label('AMS Org:SO₄', fontsize=fs2)

        fig.suptitle(f"{deployment}", fontsize=20, fontweight='bold')
        plt.show()

    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])

    spring_files = []
    summer_files = []

    for f in nc_files:
        _, date_str = extract_date_and_rf(os.path.basename(f))
        date = datetime.strptime(date_str, '%Y%m%d')
        if date:
            if date < datetime(2024, 6, 15):
                spring_files.append(f)
            else:
                summer_files.append(f)

    print(f"Found {len(spring_files)} spring files and {len(summer_files)} summer files.")

    if spring_files:
        make_plot(spring_files[:10], 'Spring')
    if summer_files:
        make_plot(summer_files[:10], 'Summer')
        
def plot_flight_diagnostics(folder, output_folder, default_ranges):    
    fs = 20
    fs2 = 12

    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    for f in nc_files:
    # for f in nc_files[-1:]:
        rf, date_str = extract_date_and_rf(os.path.basename(f))
        base_date = pd.to_datetime(date_str)
        print(f"{rf} on {date_str}\n")
                
        with xr.open_dataset(f) as ds:
            try:
                ds = replace_nan_with_0_only_where_some_data_exists(ds, [
                    'NumFrac_AgedSmoke_PRATT', 'NumFrac_Dust_PRATT', 'NumFrac_Other_PRATT',
                    'NumFrac_SeaSalt_PRATT', 'NumFrac_Soot_PRATT', 'NumFrac_SulfuricAcid_PRATT'
                ])
            except:
                ds = replace_nan_with_0_only_where_some_data_exists(ds, [
                    'NumFrac_AgedSmoke', 'NumFrac_Dust', 'NumFrac_Other',
                    'NumFrac_SeaSalt', 'NumFrac_Soot', 'NumFrac_SulfuricAcid'
                ])
            
            time_spm = ds['Time_Start']
            time = base_date + pd.to_timedelta(time_spm.values, unit='s')
        
            # Load all relevant variables
            BHBL = ds['BHBL_BCNumbConc_STP']
            SHSL = ds['SHSL_ScatNumbConc_STP']
            ALT = ds['GPS_Altitude_BENNETT']
        
            CN = ds['CNgt10nm_ZIEMBA']
            CN_nonvol = ds['CNgt10nm_nonvol_ZIEMBA']
    
            AMS_Org = ds['Org_AMS_STP_ZIEMBA']
            AMS_SO4 = ds['SO4_AMS_STP_ZIEMBA']
            AMS_NO3 = ds['NO3_AMS_STP_ZIEMBA']
            AMS_NH4 = ds['NH4_AMS_STP_ZIEMBA']
            AMS_Chl = ds['Chl_AMS_STP_ZIEMBA']
        
            try:
                Frac_Smoke = ds['NumFrac_AgedSmoke_PRATT']
            except:
                Frac_Smoke = ds['NumFrac_AgedSmoke']
            try:
                Frac_Dust = ds['NumFrac_Dust_PRATT']
            except:
                Frac_Dust = ds['NumFrac_Dust']
            try:
                Frac_Other = ds['NumFrac_Other_PRATT']
            except:
                Frac_Other = ds['NumFrac_Other']
            try:
                Frac_SeaSalt = ds['NumFrac_SeaSalt_PRATT']
            except:
                Frac_SeaSalt = ds['NumFrac_SeaSalt']
            try:
                Frac_Soot = ds['NumFrac_Soot_PRATT']
            except:
                Frac_Soot = ds['NumFrac_Soot']
            try:
                Frac_H2SO4 = ds['NumFrac_SulfuricAcid_PRATT']
            except:
                Frac_H2SO4 = ds['NumFrac_SulfuricAcid']
                
        # Num fractions
        stack_data = np.stack([
            Frac_Smoke.values,
            Frac_Dust.values,
            Frac_Other.values,
            Frac_SeaSalt.values,
            Frac_Soot.values,
            Frac_H2SO4.values
        ])
        
        # Normalize so columns (i.e., time points) sum to 1
        stack_data_sum = np.nansum(stack_data, axis=0)
        stack_data_norm = np.divide(
            stack_data,
            stack_data_sum,
            out=np.zeros_like(stack_data),
            where=stack_data_sum != 0
        )
    
        # Ratios
        ratio_BHBL_SHSL = BHBL / SHSL
        ratio_CN_nonvol = CN_nonvol / CN
        ratio_AMS = AMS_Org / AMS_SO4
        ratio_PRATT = Frac_Smoke / Frac_H2SO4
        
        ratio_BHBL_SHSL = xr.where((ratio_BHBL_SHSL > 0) & np.isfinite(ratio_BHBL_SHSL), ratio_BHBL_SHSL, np.nan)
        ratio_CN_nonvol = xr.where((ratio_CN_nonvol > 0) & np.isfinite(ratio_CN_nonvol), ratio_CN_nonvol, np.nan)
        ratio_AMS = xr.where((ratio_AMS > 0) & np.isfinite(ratio_AMS), ratio_AMS, np.nan)
        ratio_PRATT = xr.where((ratio_PRATT > 0) & np.isfinite(ratio_PRATT), ratio_PRATT, np.nan)
        
        # Want to smooth data so that it looks better when plotting as a time series
        # Apply rolling mean (e.g., 60-second window)
        smoothed_BHBL = nan_gaussian_filter1d(BHBL.values, sigma=5)
        smoothed_SHSL = nan_gaussian_filter1d(SHSL.values, sigma=5)
        smoothed_ratio_BHBL_SHSL = nan_gaussian_filter1d(ratio_BHBL_SHSL.values, sigma=5)
        smoothed_ratio_AMS = nan_gaussian_filter1d(ratio_AMS.values, sigma=5)
    
        fig = plt.figure(figsize=(30, 20))
        gs = GridSpec(5, 6, figure=fig,  left=0.05, right=0.95, wspace=0.8, hspace=0.5)
        fig.suptitle(f'{rf} {date_str}', fontsize=fs, fontweight='bold')
        
        # Full-width time series per row
        axs0 = fig.add_subplot(gs[0, :3])  # 3-column width
        axs6 = fig.add_subplot(gs[1, :3], sharex=axs0)  # 3-column width
        axs12 = fig.add_subplot(gs[2, 0:3], sharex=axs0)
        axs18 = fig.add_subplot(gs[3, 0:3], sharex=axs0)
        axs24 = fig.add_subplot(gs[4, 0:3], sharex=axs0)
        
        axs9 = fig.add_subplot(gs[1, 3])
        axs10 = fig.add_subplot(gs[1, 4])
        axs11 = fig.add_subplot(gs[1, 5])
        
        axs15 = fig.add_subplot(gs[2, 3])
        axs16 = fig.add_subplot(gs[2, 4])
        axs17 = fig.add_subplot(gs[2, 5])
        
        axs21 = fig.add_subplot(gs[3, 3])
        axs22 = fig.add_subplot(gs[3, 4])
        axs23 = fig.add_subplot(gs[3, 5])
        
        axs27 = fig.add_subplot(gs[4, 3])
        axs28 = fig.add_subplot(gs[4, 4])
        axs29 = fig.add_subplot(gs[4, 5])
    
        # Time series plots (6 columns * 5 rows = 30 plots)
        # Row 0 - Altitude and AMS org:SO4 ratio
        axs0.plot(time, ALT, label='Altitude', color='black', alpha=1)
        axs0.set_ylabel('Altitude (m)', fontsize=fs2) 
        
        ax0r = axs0.twinx()
        ax0r.plot(time, smoothed_ratio_AMS, label= r'AMS Org:SO$_4^{2-}$', color='red')        
        ax0r.set_ylabel(r'Org:SO$_4^{2-}$', fontsize=fs2)
        ax0r.set_ylim(default_ranges['ratio_AMS'])                
                
        # Row 1 - BHBL & SHSL
        axs6.plot(time, smoothed_BHBL, label='Incand', color='orange')
        axs6.plot(time, smoothed_SHSL, label='Pure scat', color='xkcd:sky blue')
        axs6.set_ylabel('cm$^{-3}$', fontsize=fs2)
        axs6.set_ylim(default_ranges['shsl'])        
        
        ax6r = axs6.twinx()
        ax6r.plot(time, smoothed_ratio_BHBL_SHSL, label='incand:scatt', color='purple')
        ax6r.set_ylabel('Incand:pure scat', fontsize=fs2)
        ax6r.set_ylim(default_ranges['ratio_bhbl_shsl'])
    
        # Row 2 - CN & CN_nonvol
        axs12.plot(time, CN, label='CN', color='blue')
        axs12.plot(time, CN_nonvol, label='CN_nonvol', color='red')
        axs12.set_ylabel('cm$^{-3}$', fontsize=fs2)
        axs12.set_ylim(default_ranges['cn'])        
        
        ax12r = axs12.twinx()
        ax12r.plot(time, ratio_CN_nonvol, label='non-vol:total CN', color='xkcd:neon green')        
        ax12r.set_ylabel('Non-vol CN:tot CN', fontsize=fs2)
        ax12r.set_ylim(default_ranges['ratio_CN_nonvol'])
    
        # Row 3 - AMS masses
        axs18.stackplot(time, AMS_Org, AMS_SO4, AMS_NO3, AMS_NH4, AMS_Chl,
                         labels=['Org', 'SO4', 'NO3', 'NH4', 'Chl'],
                         colors=['green', 'red', 'blue', 'orange', 'pink'])
        axs18.set_ylabel(r'$\mu$g m$^{-3}$', fontsize=fs2)
        axs18.set_ylim(default_ranges['total_ams_mass'])

        # Row 4 - PRATT fractions
        axs24.stackplot(time, *stack_data_norm,
                         labels=['Smoke', 'Dust', 'Other', 'SeaSalt', 'Soot', 'H2SO4'],
                         colors=['orange', 'brown', 'gray', 'blue', 'black', 'red'])
        axs24.set_ylabel('Number fraction', fontsize=fs2)
        
        ax24r = axs24.twinx()
        ax24r.plot(time, ratio_PRATT, label='Aged smoke:H$_2$SO$_4$-rich', color='purple')
        ax24r.set_ylabel('Aged smoke:H$_2$SO$_4$-rich', fontsize=fs2)
        ax24r.set_ylim(default_ranges['ratio_ATOF'])
        
        axs0.legend(loc='upper left', bbox_to_anchor=(0.15, 0.9))
        ax0r.legend(loc='upper right')
        
        axs6.legend(loc='upper left')
        ax6r.legend(loc='upper right')
        
        axs12.legend(loc='upper left')
        ax12r.legend(loc='upper right')
        
        # Row 3 legend (axs14 and ax14r)
        axs18.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=fs2, frameon=False)
        
        # Row 4 legend (axs21 and ax21r)
        axs24.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=fs2, frameon=False)
        ax24r.legend(loc='lower center', bbox_to_anchor=(0.8, 0.9), ncol=1, fontsize=fs2, frameon=False)

        # Histograms - columns 3,4,5 of each row    
        # Row 1 histograms
        axs9.hist(BHBL.values, bins=50, range=default_ranges['bhbl'], color='orange')
        axs10.hist(SHSL.values, bins=50, range=default_ranges['shsl'], color='xkcd:sky blue')
        axs11.hist(ratio_BHBL_SHSL.values, bins=50, range=default_ranges['ratio_bhbl_shsl'], color='purple')
    
        # Row 2 histograms
        axs15.hist(CN.values, bins=50, range=default_ranges['cn'], color='blue')
        axs16.hist(CN_nonvol.values, bins=50, range=default_ranges['cn_nonvol'], color='red')
        axs17.hist(ratio_CN_nonvol.values, bins=50, range=default_ranges['ratio_CN_nonvol'], color='xkcd:neon green')
    
        # Row 3 histograms
        axs21.hist(AMS_Org.values, bins=50, range=default_ranges['org_AMS'], color='green')
        axs22.hist(AMS_SO4.values, bins=50, range=default_ranges['so4_AMS'],color='red')
        axs23.hist(ratio_AMS.values, bins=50, range=default_ranges['ratio_AMS'], color='purple')
    
        # Row 4 histograms
        axs27.hist(Frac_Smoke.values, bins=50, range=default_ranges['aged_smoke_frac'], color='black')
        axs28.hist(Frac_H2SO4.values, bins=50, range=default_ranges['h2so4_frac'], color='red')
        axs29.hist(ratio_PRATT.values, bins=50, range=default_ranges['ratio_ATOF'], color='purple')    

        axs9.set_xlabel('Incand num conc (cm$^{-3}$)', fontsize=fs2)    
        axs10.set_xlabel('Pure scat num conc (cm$^{-3}$)', fontsize=fs2)    
        axs11.set_xlabel('Incand: pure scat num conc', fontsize=fs2)
    
        axs15.set_xlabel('Total CN (cm$^{-3}$)', fontsize=fs2)
        axs16.set_xlabel('Non-vol CN (cm$^{-3}$)', fontsize=fs2)
        axs17.set_xlabel('Non-vol: total CN', fontsize=fs2)
    
        axs21.set_xlabel(r'AMS Org ($\mu$g m$^{-3}$)', fontsize=fs2)
        axs22.set_xlabel(r'AMS SO$_4^{2-}$ ($\mu$g m$^{-3}$)', fontsize=fs2)
        axs23.set_xlabel('Org:SO$_4^{2-}$', fontsize=fs2)
    
        axs27.set_xlabel('Aged smoke frac', fontsize=fs2)
        axs28.set_xlabel('H$_2$SO$_4$-rich frac', fontsize=fs2)
        axs29.set_xlabel('Aged smoke:H$_2$SO$_4$-rich', fontsize=fs2)
        
        # Format for time (HH:MM)
        time_formatter = mdates.DateFormatter('%H:%M')
        axs24.xaxis.set_major_formatter(time_formatter)
        
        # Add date label under the x-axis
        axs24.set_xlabel(f'Time (UTC) on {pd.to_datetime(date_str).strftime("%Y-%m-%d")}', fontsize=fs2)
        
        # Adjust tick label font size for all axes
        all_axes = fig.get_axes()
        for ax in all_axes:
            ax.tick_params(axis='both', which='major', labelsize=fs2)  # or whatever size you want

        # Save the figure as PNG with a filename based on the suptitle
        png_filename = f"{rf} {date_str} SP2 CN AMS ATOF.png"
        full_path = os.path.join(output_folder, png_filename)
        plt.savefig(full_path, dpi=300)
        # plt.close(fig)
        plt.show() 
        
def plot_flight_diagnostics_incand_scat_frac(netcdf_folder, output_folder, default_ranges):
    fs = 20
    fs2 = 12

    # Gather all files
    nc_files = sorted([os.path.join(netcdf_folder, f) for f in os.listdir(netcdf_folder) if f.endswith('.nc')])
    
    for f in nc_files:
    # for f in nc_files[-1:]:
        rf, date_str = extract_date_and_rf(os.path.basename(f))
        base_date = pd.to_datetime(date_str)
        print(f"{rf} on {date_str}\n")
                
        with xr.open_dataset(f) as ds:
            try:
                ds = replace_nan_with_0_only_where_some_data_exists(ds, [
                    'NumFrac_AgedSmoke_PRATT', 'NumFrac_Dust_PRATT', 'NumFrac_Other_PRATT',
                    'NumFrac_SeaSalt_PRATT', 'NumFrac_Soot_PRATT', 'NumFrac_SulfuricAcid_PRATT'
                ])
            except:
                ds = replace_nan_with_0_only_where_some_data_exists(ds, [
                    'NumFrac_AgedSmoke', 'NumFrac_Dust', 'NumFrac_Other',
                    'NumFrac_SeaSalt', 'NumFrac_Soot', 'NumFrac_SulfuricAcid'
                ])
            
            time_spm = ds['Time_Start']
            time = base_date + pd.to_timedelta(time_spm.values, unit='s')
        
            # Load all relevant variables
            BHBL = ds['BHBL_BCNumbConc_STP']
            SHSL = ds['SHSL_ScatNumbConc_STP']
            frac_incand_scat = ds['frac_incand_scat_incand']
            n_incand = ds['n_incand_bbhg_bblg_nbhg_nblg']
            n_incand_scat = ds['n_incand_scat_bbhg_bblg_nbhg_nblg_schg_sclg']
            ALT = ds['GPS_Altitude_BENNETT']
        
            CN = ds['CNgt10nm_ZIEMBA']
            CN_nonvol = ds['CNgt10nm_nonvol_ZIEMBA']
    
            AMS_Org = ds['Org_AMS_STP_ZIEMBA']
            AMS_SO4 = ds['SO4_AMS_STP_ZIEMBA']
            AMS_NO3 = ds['NO3_AMS_STP_ZIEMBA']
            AMS_NH4 = ds['NH4_AMS_STP_ZIEMBA']
            AMS_Chl = ds['Chl_AMS_STP_ZIEMBA']
        
            try:
                Frac_Smoke = ds['NumFrac_AgedSmoke_PRATT']
            except:
                Frac_Smoke = ds['NumFrac_AgedSmoke']
            try:
                Frac_Dust = ds['NumFrac_Dust_PRATT']
            except:
                Frac_Dust = ds['NumFrac_Dust']
            try:
                Frac_Other = ds['NumFrac_Other_PRATT']
            except:
                Frac_Other = ds['NumFrac_Other']
            try:
                Frac_SeaSalt = ds['NumFrac_SeaSalt_PRATT']
            except:
                Frac_SeaSalt = ds['NumFrac_SeaSalt']
            try:
                Frac_Soot = ds['NumFrac_Soot_PRATT']
            except:
                Frac_Soot = ds['NumFrac_Soot']
            try:
                Frac_H2SO4 = ds['NumFrac_SulfuricAcid_PRATT']
            except:
                Frac_H2SO4 = ds['NumFrac_SulfuricAcid']
                
        # Num fractions
        stack_data = np.stack([
            Frac_Smoke.values,
            Frac_Dust.values,
            Frac_Other.values,
            Frac_SeaSalt.values,
            Frac_Soot.values,
            Frac_H2SO4.values
        ])
        
        # Normalize so columns (i.e., time points) sum to 1
        stack_data_sum = np.nansum(stack_data, axis=0)
        stack_data_norm = np.divide(
            stack_data,
            stack_data_sum,
            out=np.zeros_like(stack_data),
            where=stack_data_sum != 0
        )
    
        # Ratios
        ratio_BHBL_SHSL = BHBL / SHSL
        ratio_CN_nonvol = CN_nonvol / CN
        ratio_AMS = AMS_Org / AMS_SO4
        ratio_PRATT = Frac_Smoke / Frac_H2SO4 # Using this ratio after discussing with ATOF team at ARCSIX science team meeting
        
        ratio_BHBL_SHSL = xr.where((ratio_BHBL_SHSL > 0) & np.isfinite(ratio_BHBL_SHSL), ratio_BHBL_SHSL, np.nan)
        ratio_CN_nonvol = xr.where((ratio_CN_nonvol > 0) & np.isfinite(ratio_CN_nonvol), ratio_CN_nonvol, np.nan)
        ratio_AMS = xr.where((ratio_AMS > 0) & np.isfinite(ratio_AMS), ratio_AMS, np.nan)
        ratio_PRATT = xr.where((ratio_PRATT > 0) & np.isfinite(ratio_PRATT), ratio_PRATT, np.nan)
        
        # Want to smooth data so that it looks better when plotting as a time series
        # Apply rolling mean (e.g., 60-second window)
        smoothed_BHBL = nan_gaussian_filter1d(BHBL.values, sigma=5)
        smoothed_SHSL = nan_gaussian_filter1d(SHSL.values, sigma=5)
        smoothed_ratio_BHBL_SHSL = nan_gaussian_filter1d(ratio_BHBL_SHSL.values, sigma=5)
        smoothed_ratio_AMS = nan_gaussian_filter1d(ratio_AMS.values, sigma=5)
        
        # Smooth the SP2 n incand and n incand + scat and frac values as well.
        smoothed_frac_incand_scat = nan_gaussian_filter1d(frac_incand_scat.values, sigma=5)
        smoothed_n_incand = nan_gaussian_filter1d(n_incand.values, sigma=5)
        smoothed_n_incand_scat = nan_gaussian_filter1d(n_incand_scat.values, sigma=5)
    
        fig = plt.figure(figsize=(30, 20))
        gs = GridSpec(6, 6, figure=fig,  left=0.05, right=0.95, wspace=0.8, hspace=0.5)
        fig.suptitle(f'{rf} {date_str}', fontsize=fs, fontweight='bold')
        
        # Full-width time series per row
        axs0 = fig.add_subplot(gs[0, :3])  # 3-column width
        axs6 = fig.add_subplot(gs[1, :3], sharex=axs0)  # 3-column width
        axs12 = fig.add_subplot(gs[2, 0:3], sharex=axs0)
        axs18 = fig.add_subplot(gs[3, 0:3], sharex=axs0)
        axs24 = fig.add_subplot(gs[4, 0:3], sharex=axs0)
        axs30 = fig.add_subplot(gs[5, 0:3], sharex=axs0)
        
        axs9 = fig.add_subplot(gs[1, 3])
        axs10 = fig.add_subplot(gs[1, 4])
        axs11 = fig.add_subplot(gs[1, 5])
        
        axs15 = fig.add_subplot(gs[2, 3])
        axs16 = fig.add_subplot(gs[2, 4])
        axs17 = fig.add_subplot(gs[2, 5])
        
        axs21 = fig.add_subplot(gs[3, 3])
        axs22 = fig.add_subplot(gs[3, 4])
        axs23 = fig.add_subplot(gs[3, 5])
        
        axs27 = fig.add_subplot(gs[4, 3])
        axs28 = fig.add_subplot(gs[4, 4])
        axs29 = fig.add_subplot(gs[4, 5])
        
        axs33 = fig.add_subplot(gs[5, 3])
        axs34 = fig.add_subplot(gs[5, 4])
        axs35 = fig.add_subplot(gs[5, 5])
    
        # Time series plots (6 columns * 5 rows = 30 plots)
        # Row 0 - Altitude and AMS org:SO4 ratio
        axs0.plot(time, ALT, label='Altitude', color='black', alpha=1)
        axs0.set_ylabel('Altitude (m)', fontsize=fs2) 
        
        ax0r = axs0.twinx()
        ax0r.plot(time, smoothed_ratio_AMS, label= r'AMS Org:SO$_4^{2-}$', color='red')        
        ax0r.set_ylabel(r'Org:SO$_4^{2-}$', fontsize=fs2)
        ax0r.set_ylim(default_ranges['ratio_AMS'])                
                
        # Row 1 - BHBL & SHSL
        axs6.plot(time, smoothed_BHBL, label='Incand', color='orange')
        axs6.plot(time, smoothed_SHSL, label='Pure scat', color='xkcd:sky blue')
        axs6.set_ylabel('cm$^{-3}$', fontsize=fs2)
        axs6.set_ylim(default_ranges['shsl'])        
        
        ax6r = axs6.twinx()
        ax6r.plot(time, smoothed_ratio_BHBL_SHSL, label='incand:scatt', color='purple')
        ax6r.set_ylabel('Incand:pure scat', fontsize=fs2)
        ax6r.set_ylim(default_ranges['ratio_bhbl_shsl'])
    
        # Row 2 - CN & CN_nonvol
        axs12.plot(time, CN, label='CN', color='blue')
        axs12.plot(time, CN_nonvol, label='CN_nonvol', color='red')
        axs12.set_ylabel('cm$^{-3}$', fontsize=fs2)
        axs12.set_ylim(default_ranges['cn'])        
        
        ax12r = axs12.twinx()
        ax12r.plot(time, ratio_CN_nonvol, label='non-vol:total CN', color='xkcd:neon green')        
        ax12r.set_ylabel('Non-vol CN:tot CN', fontsize=fs2)
        ax12r.set_ylim(default_ranges['ratio_CN_nonvol'])
    
        # Row 3 - AMS masses
        axs18.stackplot(time, AMS_Org, AMS_SO4, AMS_NO3, AMS_NH4, AMS_Chl,
                         labels=['Org', 'SO4', 'NO3', 'NH4', 'Chl'],
                         colors=['green', 'red', 'blue', 'orange', 'pink'])
        axs18.set_ylabel(r'$\mu$g m$^{-3}$', fontsize=fs2)
        axs18.set_ylim(default_ranges['total_ams_mass'])

        # Row 4 - PRATT fractions
        axs24.stackplot(time, *stack_data_norm,
                         labels=['Smoke', 'Dust', 'Other', 'SeaSalt', 'Soot', 'H2SO4'],
                         colors=['orange', 'brown', 'gray', 'blue', 'black', 'red'])
        axs24.set_ylabel('Number fraction', fontsize=fs2)
        
        ax24r = axs24.twinx()
        ax24r.plot(time, ratio_PRATT, label='Aged smoke:H$_2$SO$_4$-rich', color='purple')
        ax24r.set_ylabel('Aged smoke:H$_2$SO$_4$-rich', fontsize=fs2)
        ax24r.set_ylim(default_ranges['ratio_ATOF'])
        
        # Row 5 - Fraction of incand + scat to incand particle number
        axs30.plot(time, smoothed_frac_incand_scat, label='Frac incand+scat/incand', color='blue')
        axs30.set_ylabel('Frac (incand+scat)/scat', fontsize=fs2)
        axs30.set_ylim(default_ranges['frac_incand_scat'])        
        
        ax30r = axs30.twinx()
        ax30r.plot(time, smoothed_n_incand, label='N incand', color='black')
        ax30r.plot(time, smoothed_n_incand_scat, label='N incand + scat', color='red')
        ax30r.set_ylabel('N per second', fontsize=fs2)
        ax30r.set_ylim(default_ranges['n_incand'])
        
        axs0.legend(loc='upper left', bbox_to_anchor=(0.15, 0.9))
        ax0r.legend(loc='upper right')
        
        axs6.legend(loc='upper left')
        ax6r.legend(loc='upper right')
        
        axs12.legend(loc='upper left')
        ax12r.legend(loc='upper right')
        
        # Row 3 legend (axs14 and ax14r)
        axs18.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=fs2, frameon=False)
        
        # Row 4 legend (axs21 and ax21r)
        axs24.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=fs2, frameon=False)
        ax24r.legend(loc='lower center', bbox_to_anchor=(0.8, 0.9), ncol=1, fontsize=fs2, frameon=False)
        
        axs30.legend(loc='upper left')
        ax30r.legend(loc='upper right')

        # Histograms - columns 3,4,5 of each row    
        # Row 1 histograms
        axs9.hist(BHBL.values, bins=50, range=default_ranges['bhbl'], color='orange')
        axs10.hist(SHSL.values, bins=50, range=default_ranges['shsl'], color='xkcd:sky blue')
        axs11.hist(ratio_BHBL_SHSL.values, bins=50, range=default_ranges['ratio_bhbl_shsl'], color='purple')
    
        # Row 2 histograms
        axs15.hist(CN.values, bins=50, range=default_ranges['cn'], color='blue')
        axs16.hist(CN_nonvol.values, bins=50, range=default_ranges['cn_nonvol'], color='red')
        axs17.hist(ratio_CN_nonvol.values, bins=50, range=default_ranges['ratio_CN_nonvol'], color='xkcd:neon green')
    
        # Row 3 histograms
        axs21.hist(AMS_Org.values, bins=50, range=default_ranges['org_AMS'], color='green')
        axs22.hist(AMS_SO4.values, bins=50, range=default_ranges['so4_AMS'],color='red')
        axs23.hist(ratio_AMS.values, bins=50, range=default_ranges['ratio_AMS'], color='purple')
    
        # Row 4 histograms
        axs27.hist(Frac_Smoke.values, bins=50, range=default_ranges['aged_smoke_frac'], color='black')
        axs28.hist(Frac_H2SO4.values, bins=50, range=default_ranges['h2so4_frac'], color='red')
        axs29.hist(ratio_PRATT.values, bins=50, range=default_ranges['ratio_ATOF'], color='purple')
        
        # Row 5 histograms
        axs33.hist(frac_incand_scat.values, bins=50, range=default_ranges['frac_incand_scat'], color='blue')
        axs34.hist(n_incand.values, bins=20, range=default_ranges['n_incand_full'], color='black')
        axs35.hist(n_incand_scat.values, bins=10, range=default_ranges['n_incand_scat_full'], color='red')

        axs9.set_xlabel('Incand num conc (cm$^{-3}$)', fontsize=fs2)    
        axs10.set_xlabel('Pure scat num conc (cm$^{-3}$)', fontsize=fs2)    
        axs11.set_xlabel('Incand: pure scat num conc', fontsize=fs2)
    
        axs15.set_xlabel('Total CN (cm$^{-3}$)', fontsize=fs2)
        axs16.set_xlabel('Non-vol CN (cm$^{-3}$)', fontsize=fs2)
        axs17.set_xlabel('Non-vol: total CN', fontsize=fs2)
    
        axs21.set_xlabel(r'AMS Org ($\mu$g m$^{-3}$)', fontsize=fs2)
        axs22.set_xlabel(r'AMS SO$_4^{2-}$ ($\mu$g m$^{-3}$)', fontsize=fs2)
        axs23.set_xlabel('Org:SO$_4^{2-}$', fontsize=fs2)
    
        axs27.set_xlabel('Aged smoke frac', fontsize=fs2)
        axs28.set_xlabel('H$_2$SO$_4$-rich frac', fontsize=fs2)
        axs29.set_xlabel('Aged smoke:H$_2$SO$_4$-rich', fontsize=fs2)
        
        axs33.set_xlabel('Frac (incand+scat)/scat', fontsize=fs2)
        axs34.set_xlabel('N incand per s', fontsize=fs2)
        axs35.set_xlabel('N incand + scat per s', fontsize=fs2)
        
        # Format for time (HH:MM)
        time_formatter = mdates.DateFormatter('%H:%M')
        axs30.xaxis.set_major_formatter(time_formatter)
        
        # Add date label under the x-axis
        axs30.set_xlabel(f'Time (UTC) on {pd.to_datetime(date_str).strftime("%Y-%m-%d")}', fontsize=fs2)
        
        # Adjust tick label font size for all axes
        all_axes = fig.get_axes()
        for ax in all_axes:
            ax.tick_params(axis='both', which='major', labelsize=fs2)  # or whatever size you want

        # Save the figure as PNG with a filename based on the suptitle
        png_filename = f"{rf} {date_str} SP2 CN AMS ATOF.png"
        full_path = os.path.join(output_folder, png_filename)
        plt.savefig(full_path, dpi=300)
        # plt.close(fig)
        plt.show()    

def scatter_BC_CO_colored_by_var(folder, plot_params):
    color_min = plot_params['color_var_range'][0]
    color_max = plot_params['color_var_range'][1]
    xlim = plot_params['BC_lim']
    ylim = plot_params['CO_lim']
    x_label = plot_params['x_label']
    y_label = plot_params['y_label']
    color_var_label = plot_params['color_var_label']
    fs = plot_params['fs']
    fs2 = plot_params['fs2']
    # Create a colormap for particle count from the cold CPC (using 'viridis' here)
    cmap = plt.cm.viridis
    norm = colors.Normalize(vmin=color_min, vmax=color_max)
    # Set up the figure
    fig, axes = plt.subplots(nrows=4, ncols=5, figsize=(20, 15), sharex=True, sharey=False)
    axes = axes.flatten()
    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    for idx, f in enumerate(nc_files):
    # for f in nc_files[-3:]:
        rf, date_str = extract_date_and_rf(os.path.basename(f))
        
        with xr.open_dataset(f) as ds:
            BHBL_mass_ngm3 = ds['BHBL_BCMassConc_STP'] * 1000 # To convert from native units of ug/m3 to ng/m3
            CO_ppb = ds['CO_ppm_DISKIN'] * 1000 # To convert from native units of ppm to ppb
            CN_cm3 = ds['CNgt10nm_ZIEMBA']
            
        ax = axes[idx]
        ax.scatter(BHBL_mass_ngm3, CO_ppb, c=CN_cm3, cmap=cmap, norm=norm, alpha=0.7)
        ax.set_ylim(ylim)
        ax.set_xlim(xlim)
        if idx > 14:
            ax.set_xlabel(f"{x_label}", fontsize=fs)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _:f"{x:g}"))
                
        if idx % 5 == 0:
            ax.set_ylabel(f"{y_label}", fontsize=fs)
        
        ax.tick_params(axis='both',labelsize=fs2)
        ax.set_title(f'{rf} {date_str}', fontsize=fs)
        # ax.set_xscale('log')

    # Add a colorbar at the left side of the figure, corresponding to the potential temperature
    # Add a colorbar on the left side of the figure
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.03])  # Position of the colorbar at the bottom
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation='horizontal')
    cbar.set_label(f"{color_var_label}", fontsize=fs)
    # Increase the fontsize of the tick labels
    cbar.ax.tick_params(labelsize=fs2)  # Adjust the fontsize of the tick labels
        
    # Adjust the layout to make room for the colorbar at the bottom
    plt.subplots_adjust(bottom=0.15)  # Adjust the bottom space for the colorbar

    plt.show()

def percentile_distr_mass_size_each_flight(folder, plot_params):
    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    fs = 20
    fs2 = 12
    vars_to_bin = plot_params['vars_to_bin']
    percentiles = plot_params['percentiles']
    percentile_labels = plot_params['percentile_labels']
    colors = ['red','cyan','black','orange','xkcd:neon green']

    for var, settings in vars_to_bin.items():
        conc_bins = settings['conc_bins']
        x_label = settings['x_label']
        y_label = settings['y_label']
        title = settings['title']

        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(4, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1], hspace=0.8)
        axes = []
        plot_count = 0
        
        for i, f in enumerate(nc_files):
            row = plot_count // 5 # Gives me floor division. So 0-4 gives 0, 5 - 9 gives 1
            col = plot_count % 5  # 5 plot columns per row, Gives remainder when dividing plot_count by 5.
            ax = fig.add_subplot(gs[row, col])
            
            rf, date_str = extract_date_and_rf(os.path.basename(f))
            print(f"{rf} on {date_str}\n")
                    
            with xr.open_dataset(f) as ds:
                var_distr = ds[var].values
                
                if i == 0: # Only need to get this once, midpoints will be the same for all flights
                    distr_midpts_nm = ds['Lognorm_diam_midpts_nm'].values 

            for j, (percentile, label, color) in enumerate(zip(percentiles, percentile_labels, colors)):
                lognorm_curve = get_percentile_distribution(var_distr, percentile)
                ax.plot(distr_midpts_nm, lognorm_curve, c=color, label=f"{label} percentile")
            ax.set_xscale('log')
            ax.set_title(f'{rf} {date_str}', fontsize=fs2)
            
            if row == 3:
                ax.set_xlabel(f"{x_label}", fontsize=fs2)
            if col == 0:
                ax.set_ylabel(f"{y_label}", fontsize=fs2)
                
            if row == 0 and col == 0:
                ax.legend(fontsize=fs2)
                
            axes.append(ax)
            plot_count += 1
            
        plt.suptitle(title, fontsize=fs)
        plt.show() 

def pdf_mass_size_each_flight(folder, plot_params):
    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    fs = 20
    fs2 = 12
    vars_to_bin = plot_params['vars_to_bin']

    for var, settings in vars_to_bin.items():
        conc_bins = settings['conc_bins']
        pdf_color_range = settings['pdf_color_range']
        color_label = settings['color_label']
        x_label = settings['x_label']
        y_label = settings['y_label']
        title = settings['title']
        
        if var == 'BHBL_BCMass_real_lognorm_distr_ugm3_STP':
            conc_bins = conc_bins * 1000 # Convert to ng/m3

        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(4, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1, 0.1], hspace=0.8)
        axes = []
        plot_count = 0
        
        for i, f in enumerate(nc_files):
            row = plot_count // 5 # Gives me floor division. So 0-4 gives 0, 5 - 9 gives 1
            col = plot_count % 5  # 5 plot columns per row, Gives remainder when dividing plot_count by 5.
            ax = fig.add_subplot(gs[row, col])
            
            rf, date_str = extract_date_and_rf(os.path.basename(f))
            print(f"{rf} on {date_str}\n")
                    
            with xr.open_dataset(f) as ds:                
                if i == 0: # Only need to get this once, midpoints will be the same for all flights
                    distr_midpts_nm = ds['Lognorm_diam_midpts_nm'].values
                    log_bin_edges_nm = ds['Lognorm_diam_bdr_nm'].values
                    
                var_distr = ds[var].values
                
            if var == 'BHBL_BCMass_real_lognorm_distr_ugm3_STP':
                var_distr = var_distr * 1000 # Convert to ng m-3

            # Get PDF for this flight
            pdf_matrix = compute_pdf_matrix(var_distr, conc_bins)
            
            X, Y = np.meshgrid(log_bin_edges_nm, conc_bins)
            pcm = ax.pcolormesh(X, Y, pdf_matrix, cmap='rainbow', vmin=pdf_color_range[0], vmax=pdf_color_range[1], shading='auto')
            ax.set_xscale('log')
            ax.set_title(f'{rf} {date_str}', fontsize=fs2)
            
            if row == 3:
                ax.set_xlabel(f"{x_label}", fontsize=fs2)
            if col == 0:
                ax.set_ylabel(f"{y_label}", fontsize=fs2)
                
            axes.append(ax)
            plot_count += 1
            
        # Color bar in far right column
        cbar_ax = fig.add_subplot(gs[0:4,5])
        cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='vertical')
        cbar.set_label(color_label, fontsize=fs)
        plt.suptitle(title, fontsize=fs)
        plt.show()                         
                
def pdf_mass_size_deployment_alt(folder, plot_params):
    # Gather all files
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    fs = 20
    fs2 = 12
    vars_to_bin = plot_params['vars_to_bin']
    alt_bins = plot_params['alt_bins']
    
    for var, settings in vars_to_bin.items():
        if var != 'BHBL_BCMass_real_lognorm_distr_ugm3_STP': # Temporary because I just want to run a new graph for BC mass distribution
            continue
        conc_bins = settings['conc_bins']
        pdf_color_range = settings['pdf_color_range']
        color_label = settings['color_label']
        x_label = settings['x_label']
        y_label = settings['y_label']
        title = settings['title']
        # Outer dict for season -> list of datasets
        seasonal_data = defaultdict(lambda: {'alt': [], 'distr': []})
        
        if var == 'BHBL_BCMass_real_lognorm_distr_ugm3_STP':
            conc_bins = conc_bins * 1000 # Convert to ng/m3
        
        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(2, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1, 0.1], hspace=0.3)
        axes = []
        
        for i, f in enumerate(nc_files):           
            rf, date_str = extract_date_and_rf(os.path.basename(f))
            print(f"{rf} on {date_str}\n")
            date = datetime.strptime(date_str, "%Y%m%d")
            season = 'Spring' if date < datetime(2024, 6, 15) else 'Summer'
                    
            with xr.open_dataset(f) as ds:
                if i == 0: # Only need to get this once, midpoints will be the same for all flights
                    distr_midpts_nm = ds['Lognorm_diam_midpts_nm'].values
                    log_bin_edges_nm = ds['Lognorm_diam_bdr_nm'].values
                
                var_distr = ds[var].values
                alt = ds['GPS_Altitude_BENNETT'].values
                
            if var == 'BHBL_BCMass_real_lognorm_distr_ugm3_STP':
                var_distr = var_distr * 1000 # Convert to ng m-3
            
            seasonal_data[season]['alt'].append(alt)
            seasonal_data[season]['distr'].append(var_distr)
        
        # Now concatenate the seasonal data
        for season in seasonal_data:
            seasonal_data[season]['alt'] = np.concatenate(seasonal_data[season]['alt'])
            seasonal_data[season]['distr'] = np.concatenate(seasonal_data[season]['distr'])

        X, Y = np.meshgrid(log_bin_edges_nm, conc_bins) 
        alt_titles = ['All', '0 - 1 km', '1 - 2 km', '2 - 5 km', '> 5 km']
        # Now that we have all data appended, time to go through and filter by altitude
        for i, season in enumerate(['Spring', 'Summer']):
            for j in range(5):
                # First create pdf matrix for all altitudes.
                ax = fig.add_subplot(gs[i, j])
                
                if j == 0: # Get PDF matrix for ALL altitudes
                    data = seasonal_data[season]['distr']
                else:
                    lower_alt = alt_bins[j-1]
                    upper_alt = alt_bins[j]
                    alt_mask = (seasonal_data[season]['alt'] >= lower_alt) & (seasonal_data[season]['alt'] < upper_alt)
                    data = seasonal_data[season]['distr'][alt_mask]
                    
                pdf_matrix = compute_pdf_matrix(data, conc_bins)
                N_rows, mode_diam = compute_typical_mode(data, distr_midpts_nm)
                pcm = ax.pcolormesh(X, Y, pdf_matrix, cmap='rainbow', vmin=pdf_color_range[0], vmax=pdf_color_range[1], shading='auto')
                ax.text(0.05, 0.95, f"Mode: {mode_diam:.2f} nm\nN = {N_rows}",
                        transform=ax.transAxes, fontsize=fs2, fontweight='bold',
                        va='top', ha='left', bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
                
                ax.set_xscale('log')
                if i == 0:
                    ax.set_title(f'{alt_titles[j]}', fontsize=fs)
                if j == 0:
                    ax.set_ylabel(f"{y_label}", fontsize=fs2)
                if i == 1:
                   ax.set_xlabel(f"{x_label}", fontsize=fs2) 
            
        fig.text(0.04, 0.75, 'Spring', rotation='vertical', fontsize=fs, va='center')
        fig.text(0.04, 0.25, 'Summer', rotation='vertical', fontsize=fs, va='center')

        # Color bar in far right column
        cbar_ax = fig.add_subplot(gs[0:4,5])
        cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='vertical')
        cbar.set_label(color_label, fontsize=fs)
        plt.suptitle(title, fontsize=fs)
        plt.show()
        
def pdf_mass_size_deployment_alt_fims_uhsas(folder, plot_params):
    from collections import defaultdict

    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    fs, fs2 = 20, 12
    alt_bins = plot_params['alt_bins']
    conc_bins_base = plot_params['conc_bins']
    pdf_color_range = plot_params['pdf_color_range']
    color_label = plot_params['color_label']
    x_label = plot_params['x_label']
    y_label = plot_params['y_label']
    
    vars_to_bin = {
        'UHSAS_BROWN_rebinned_20_cutoff': {
            'title': 'PDF of UHSAS size distribution',
            'bin_edges_nm': plot_params['uhsas_properties']['bin_edges_nm'],
            'midpts_nm': plot_params['uhsas_properties']['midpt_diams_nm'],
        },
        'FIMS_WANG': {
            'title': 'PDF of FIMS size distribution',
            'bin_edges_nm': compute_fims_diam_edges(plot_params['fims_properties']['midpt_diams_nm'],
                                                    plot_params['fims_properties']['fims_dlogDp']),
            'midpts_nm': plot_params['fims_properties']['midpt_diams_nm'],
        }
    }

    for var, settings in vars_to_bin.items():
        seasonal_data = defaultdict(lambda: {'alt': [], 'distr': []})
        bin_edges = settings['bin_edges_nm']
        bin_midpts = settings['midpts_nm']
        title = settings['title']
        
        for i, f in enumerate(nc_files):
            rf, date_str = extract_date_and_rf(os.path.basename(f))
            date = datetime.strptime(date_str, "%Y%m%d")
            season = 'Spring' if date < datetime(2024, 6, 15) else 'Summer'

            with xr.open_dataset(f) as ds:
                if var not in ds:
                    print(f"Skipping {f}: variable {var} not found.")
                    continue
                
                if var == 'FIMS_WANG':
                    # Mask to exclude icing/lwc if flags exist
                    mask = np.ones(ds.sizes['time'], dtype=bool)
                    if 'icing_flag' in ds:
                        mask &= (ds['icing_flag'] != 1)
                    if 'lwc_flag' in ds:
                        mask &= (ds['lwc_flag'] != 1)
                    
                    distr = ds[var].values.T # Now shape is (time, bins)
                    alt = ds['GPS_Altitude_BENNETT'].values # Shape: (time,)
    
                    # Apply icing/LWC mask
                    distr = distr[mask, :]
                    alt = alt[mask]
                else:
                    distr = ds[var].values
                    alt = ds['GPS_Altitude_BENNETT'].values

                # Remove rows that are all NaN
                valid_rows = np.any(np.isfinite(distr), axis=1)
                distr = distr[valid_rows]
                alt = alt[valid_rows]

                seasonal_data[season]['alt'].append(alt)
                seasonal_data[season]['distr'].append(distr)

        # Combine data across flights
        for season in seasonal_data:
            seasonal_data[season]['alt'] = np.concatenate(seasonal_data[season]['alt'])
            seasonal_data[season]['distr'] = np.concatenate(seasonal_data[season]['distr'])

        # Make figure
        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(2, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1, 0.1], hspace=0.3)
        alt_titles = ['All', '0 - 1 km', '1 - 2 km', '2 - 5 km', '> 5 km']
        X, Y = np.meshgrid(bin_edges, conc_bins_base)

        for i, season in enumerate(['Spring', 'Summer']):
            for j in range(5):
                ax = fig.add_subplot(gs[i, j])
                if j == 0:
                    data = seasonal_data[season]['distr']
                    alt_data = seasonal_data[season]['alt']
                else:
                    low, high = alt_bins[j - 1], alt_bins[j]
                    alt_mask = (seasonal_data[season]['alt'] >= low) & (seasonal_data[season]['alt'] < high)
                    data = seasonal_data[season]['distr'][alt_mask]
                    alt_data = seasonal_data[season]['alt'][alt_mask]

                pdf_matrix = compute_pdf_matrix(data, conc_bins_base)
                N_rows, mode_diam = compute_typical_mode(data, bin_midpts)

                pcm = ax.pcolormesh(X, Y, pdf_matrix, cmap='rainbow', vmin=pdf_color_range[0],
                                    vmax=pdf_color_range[1], shading='auto')
                ax.text(0.05, 0.95, f"Mode: {mode_diam:.2f} nm\nN = {N_rows}",
                        transform=ax.transAxes, fontsize=fs2, fontweight='bold',
                        va='top', ha='left', bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
                
                ax.tick_params(axis='both',labelsize=fs2)
                ax.set_xscale('log')
                ax.set_xlim([10, 1000])
                if i == 0:
                    ax.set_title(alt_titles[j], fontsize=fs)
                if j == 0:
                    ax.set_ylabel(y_label, fontsize=fs2)
                if i == 1:
                    ax.set_xlabel(x_label, fontsize=fs2)

        fig.text(0.04, 0.75, 'Spring', rotation='vertical', fontsize=fs, va='center')
        fig.text(0.04, 0.25, 'Summer', rotation='vertical', fontsize=fs, va='center')

        cbar_ax = fig.add_subplot(gs[0:4, 5])
        fig.colorbar(pcm, cax=cbar_ax).set_label(color_label, fontsize=fs)
        plt.suptitle(title, fontsize=fs)
        plt.show()

def pdf_BCmass_deployment_alt(folder, plot_params):
    from collections import defaultdict

    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])

    alt_bins = plot_params['alt_bins']
    conc_bins = plot_params['conc_bins']
    probability_range = plot_params['probability_range']
    x_label = plot_params['x_label']
    y_label = plot_params['y_label']
    title = plot_params['title']
    alt_titles = plot_params['alt_titles']
    
    var = 'BHBL_BCMassConc_STP' 
    seasonal_data = defaultdict(lambda: {'alt': [], 'bc_mass': []})
    
    for i, f in enumerate(nc_files):
        rf, date_str = extract_date_and_rf(os.path.basename(f))
        date = datetime.strptime(date_str, "%Y%m%d")
        season = 'Spring' if date < datetime(2024, 6, 15) else 'Summer'

        with xr.open_dataset(f) as ds:
            if var not in ds:
                print(f"Skipping {f}: variable {var} not found.")
                continue
            
            # Mask to exclude icing/lwc if flags exist
            mask = np.ones(ds.sizes['time'], dtype=bool)
            if 'icing_flag' in ds:
                mask &= (ds['icing_flag'] != 1)
            if 'lwc_flag' in ds:
                mask &= (ds['lwc_flag'] != 1)

            data = ds[var].values # Now shape is (time)
            data = data*1000 # Convert from ug/m3 to ng/m3
            alt = ds['GPS_Altitude_BENNETT'].values # Shape: (time,)

            # Apply icing/LWC mask
            data = data[mask]
            alt = alt[mask]

            # Remove rows that are all NaN
            valid_rows = np.isfinite(data)
            data = data[valid_rows]
            alt = alt[valid_rows]

            seasonal_data[season]['alt'].append(alt)
            seasonal_data[season]['bc_mass'].append(data)

    # Combine data across flights
    for season in seasonal_data:
        seasonal_data[season]['alt'] = np.concatenate(seasonal_data[season]['alt'])
        seasonal_data[season]['bc_mass'] = np.concatenate(seasonal_data[season]['bc_mass'])

    plot_bc_mass_pdf(seasonal_data, conc_bins, x_label, y_label, title, alt_bins, probability_range, alt_titles)
    
def plot_bc_mass_pdf(seasonal_data, conc_bins, x_label, y_label, title, alt_bins, probability_range, alt_titles):
    fs, fs2, fs3 = 16, 12, 10
    colors = {'Spring': 'blue', 'Summer': 'red'}
    fig = plt.figure(figsize=(24, 10))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1], wspace=0.3)
    bin_midpts = 0.5 * (conc_bins[1:] + conc_bins[:-1])
    
    for j in range(5):
        ax = fig.add_subplot(gs[j])
        text_lines = []
        alt_title = alt_titles[j]
        for season in ['Spring', 'Summer']:
            if j == 0:
                data = seasonal_data[season]['bc_mass']  # shape: (n_times)
            else:
                low, high = alt_bins[j - 1], alt_bins[j]
                alt_mask = (seasonal_data[season]['alt'] >= low) & (seasonal_data[season]['alt'] < high)
                data = seasonal_data[season]['bc_mass'][alt_mask]
            
            pdf_matrix = compute_pdf_matrix(data, conc_bins)    

            # Plot
            ax.plot(bin_midpts, pdf_matrix, label=season, color=colors[season])
    
            # Mode and count
            mode_val = bin_midpts[np.argmax(pdf_matrix)]
            N = len(data)
            text_lines.append(f"{season}:\n$\\bf{{\\mathrm{{Median:}} {mode_val:.1f}~\\mathrm{{ng/m^3}}}}$\nN = {N}")
        
        # Add stats box
        ax.text(0.05, 0.99, '\n'.join(text_lines), transform=ax.transAxes,
                fontsize=fs3, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))
        # Add legend, labels, and text box
        ax.set_xlabel(x_label, fontsize=fs)
        ax.set_xlim(conc_bins[0], conc_bins[-1])
        ax.set_ylim(probability_range[0], probability_range[1])
        ax.set_ylim(bottom=0)
        ax.set_xscale('log')
        ax.tick_params(axis='both',labelsize=fs2)
        ax.set_title(alt_title, fontsize=fs)
        
        if j == 0:
            ax.set_ylabel(y_label, fontsize=fs)
            ax.legend(fontsize=fs2)
    
    #plt.suptitle(title, fontsize=fs)
    plt.show()

def plot_composite_flight_figure(folder, output_folder, fims_properties, uhsas_properties, pdf_plot_params, default_ranges, date_rf_map, periods_of_interest):
    fs = 20
    fs2 = 10
    date_ranges_dict = convert_date_ranges(date_rf_map, periods_of_interest)
    
    for date_str, time_ranges in date_ranges_dict.items():
        rf, date_label = date_str.split('_')  # e.g., 'RF01', '20240528'
        file_path = os.path.join(folder, f"{date_str}_ISO.nc")
        base_date = pd.to_datetime(date_label)

        for start_time, end_time in time_ranges:
            # Load and prep dataset
            with xr.open_dataset(file_path) as ds:
                time = base_date + pd.to_timedelta(ds['Time_Start'].values, unit='s')
                
                # Convert time-only inputs into full datetimes
                start_dt = datetime.combine(base_date.date(), start_time)
                end_dt = datetime.combine(base_date.date(), end_time)

                # Subset time period of interest
                time_mask = (time >= start_dt) & (time <= end_dt)
                time_subset = time[time_mask]
                
                lwc_icing_mask = (ds['icing_flag'] != 1) & (ds['lwc_flag'] != 1)
                lwc_icing_mask_trimmed = lwc_icing_mask.sel(time=time_mask)

                # === Create figure ===
                fig = plt.figure(figsize=(30, 20))
                gs = GridSpec(6, 5, figure=fig, left=0.05, right=0.95, wspace=0.5, hspace=0.5)
                fig.suptitle(f'{rf} {date_label} | {start_time.strftime("%H:%M")} - {end_time.strftime("%H:%M")}', fontsize=fs, fontweight='bold')

                # === Time Series Section (left 3 cols) ===
                # Create the first subplot normally
                ax0 = fig.add_subplot(gs[0, 0:3])
                axs_ts = [ax0]
                
                # Create the remaining subplots sharing the x-axis with the first
                for i in range(1, 6):
                    axs_ts.append(fig.add_subplot(gs[i, 0:3], sharex=ax0))

                plot_flight_diagnostics_to_axes(ds, fig, axs_ts, start_dt, end_dt, base_date, date_label, fims_properties, default_ranges, fs2, lwc_icing_mask)

                # === Scatter Ratios (top-right) ===
                ax_sc1 = fig.add_subplot(gs[0:2, 3])
                ax_sc2 = fig.add_subplot(gs[0:2, 4])
                plot_focus_scatter(ds, fig, time_mask, lwc_icing_mask, ax_sc1, ax_sc2, default_ranges, fs2)

                # === Size Distribution (middle-right) ===
                ax_sd = fig.add_subplot(gs[2:4, 3])
                plot_size_distribution_uhsas(ds, fig, base_date, time_mask, lwc_icing_mask_trimmed, ax_sd, uhsas_properties, default_ranges, fs2)

                # === Lat/Lon Map ===
                ax_map = fig.add_subplot(gs[2:4, 4], projection=ccrs.NorthPolarStereo())
                plot_latlon_map(ds, time_mask, ax_map, fs2)

                # === PDFs (bottom-right) ===
                ax_pdf_inc = fig.add_subplot(gs[4:6, 3])
                ax_pdf_scat = fig.add_subplot(gs[4:6, 4])
                plot_size_distribution_pdf(ds, fig, time_mask, lwc_icing_mask, lwc_icing_mask_trimmed, ax_pdf_inc, pdf_plot_params, fs2, mode='incandescence')
                plot_size_distribution_pdf(ds, fig, time_mask, lwc_icing_mask, lwc_icing_mask_trimmed, ax_pdf_scat, pdf_plot_params, fs2, mode='scattering')

                # === Save figure ===
                outfile = os.path.join(output_folder, f"{rf}_{date_label}_{start_time.strftime('%H%M')}_{end_time.strftime('%H%M')}.png")
                fig.savefig(outfile, dpi=300, bbox_inches='tight')
                plt.close(fig)
                
def plot_composite_flight_figure_more_sizedistr(folder, output_folder, fims_properties, uhsas_properties, default_ranges, date_rf_map, periods_of_interest, expand_seconds=120):
    fs = 20
    fs2 = 10
    date_ranges_dict = convert_date_ranges(date_rf_map, periods_of_interest)
    
    for date_str, time_ranges in date_ranges_dict.items():
        rf, date_label = date_str.split('_')  # e.g., 'RF01', '20240528'
        file_path = os.path.join(folder, f"{date_str}_ISO.nc")
        base_date = pd.to_datetime(date_label)

        for start_time, end_time in time_ranges:
            # Load and prep dataset
            with xr.open_dataset(file_path) as ds:
                time = base_date + pd.to_timedelta(ds['Time_Start'].values, unit='s')
                
                # Convert time-only inputs into full datetimes
                start_dt = datetime.combine(base_date.date(), start_time)
                end_dt = datetime.combine(base_date.date(), end_time)

                # Subset time period of interest
                time_mask = (time >= start_dt) & (time <= end_dt)
                time_subset = time[time_mask]
                
                expanded_mask = expand_time_mask(ds, time_mask, seconds=expand_seconds)
                
                lwc_icing_mask = (ds['icing_flag'] != 1) & (ds['lwc_flag'] != 1)
                lwc_icing_mask_trimmed = lwc_icing_mask.sel(time=time_mask)
                lwc_icing_mask_expanded = lwc_icing_mask.sel(time=expanded_mask)

                # === Create figure ===
                fig = plt.figure(figsize=(30, 20))
                gs = GridSpec(6, 5, figure=fig, left=0.05, right=0.95, wspace=0.5, hspace=0.5)
                fig.suptitle(f'{rf} {date_label} | {start_time.strftime("%H:%M")} - {end_time.strftime("%H:%M")}', fontsize=fs, fontweight='bold')

                # === Time Series Section (left 3 cols) ===
                # Create the first subplot normally
                ax0 = fig.add_subplot(gs[0, 0:3])
                axs_ts = [ax0]
                
                # Create the remaining subplots sharing the x-axis with the first
                for i in range(1, 6):
                    axs_ts.append(fig.add_subplot(gs[i, 0:3], sharex=ax0))

                plot_flight_diagnostics_to_axes(ds, fig, axs_ts, start_dt, end_dt, base_date, date_label, fims_properties, default_ranges, fs2, lwc_icing_mask)

                # === Scatter Ratios (top-right) ===
                ax_sc1 = fig.add_subplot(gs[0:2, 3])
                ax_sc2 = fig.add_subplot(gs[0:2, 4])
                plot_focus_scatter(ds, fig, time_mask, lwc_icing_mask, ax_sc1, ax_sc2, default_ranges, fs2)

                # === Size Distribution (middle-right) UHSAS ===
                ax_sd_uhsas = fig.add_subplot(gs[2:4, 3])
                plot_size_distribution_uhsas(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax_sd_uhsas, uhsas_properties, default_ranges, fs2)

                # === Size distribution FIMS ===
                ax_sd_fims = fig.add_subplot(gs[2:4, 4])
                plot_size_distribution_fims(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax_sd_fims, fims_properties, default_ranges, fs2)

                # === Size distribution for incandescent and purely scattering particles from the SP2 ===
                ax_pdf_inc = fig.add_subplot(gs[4:6, 3])
                ax_pdf_scat = fig.add_subplot(gs[4:6, 4])
                plot_size_distribution_sp2(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax_pdf_inc, default_ranges, fs2, mode='incandescence')
                plot_size_distribution_sp2(ds, fig, base_date, expanded_mask, lwc_icing_mask_expanded, ax_pdf_scat, default_ranges, fs2, mode='scattering')

                # === Save figure ===
                outfile = os.path.join(output_folder, f"{rf}_{date_label}_{start_time.strftime('%H%M')}_{end_time.strftime('%H%M')}.png")
                fig.savefig(outfile, dpi=300, bbox_inches='tight')
                plt.close(fig)

def bc_co_vert_profiles(folder, plot_params):
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1], wspace=0.3)
    
    fs, fs2 = 20, 24
    alt_bin_edges = plot_params['alt_bin_edges']
    alt_bin_midpts = (alt_bin_edges[1:] + alt_bin_edges[:-1])/2
    n_alt_bins = len(alt_bin_midpts)
    
    vars_to_bin = plot_params['vars_to_bin']

    for subplot_idx, (var, settings) in enumerate(vars_to_bin.items()):
        seasonal_data = defaultdict(lambda: {'alt': [], 'var_data': []})
        x_range = settings['x_range']
        x_label = settings['x_label'] 
        title = settings['title'] 
        
        for f in nc_files:
            rf, date_str = extract_date_and_rf(os.path.basename(f))
            if not date_str:
                continue
            date = datetime.strptime(date_str, "%Y%m%d")
            season = 'Spring' if date < datetime(2024, 6, 15) else 'Summer'

            with xr.open_dataset(f) as ds:
                if var not in ds:
                    print(f"Skipping {f}: variable {var} not found.")
                    continue
                
                if var == 'BHBL_BCMassConc_STP': # Need to filter for LWC and icing
                    # Mask to exclude icing/lwc if flags exist
                    mask = np.ones(ds.sizes['time'], dtype=bool)
                    if 'icing_flag' in ds:
                        mask &= (ds['icing_flag'] != 1)
                    if 'lwc_flag' in ds:
                        mask &= (ds['lwc_flag'] != 1)
    
                    var_data = ds[var].values[mask] # Now shape is (time,)
                    alt = ds['GPS_Altitude_BENNETT'].values[mask] # Shape: (time,)
                    
                else: # Don't need to filter anything for CO
                    var_data = ds[var].values # Now shape is (time,)
                    alt = ds['GPS_Altitude_BENNETT'].values # Shape: (time,)

                # Remove rows that are all NaN
                valid_rows = np.isfinite(var_data)
                var_data = var_data[valid_rows] * 1000 # Both BC mass concentrations and CO data need to be multiplied by 1000 to achieve ng/m-3 and ppb
                alt = alt[valid_rows]

                seasonal_data[season]['alt'].append(alt)
                seasonal_data[season]['var_data'].append(var_data)

        # Combine data across flights
        for season in seasonal_data:
            seasonal_data[season]['alt'] = np.concatenate(seasonal_data[season]['alt'])
            seasonal_data[season]['var_data'] = np.concatenate(seasonal_data[season]['var_data'])


        ax = fig.add_subplot(gs[subplot_idx])
        
        for season_name in ['Spring', 'Summer']:
            alt_data = seasonal_data[season_name]['alt']
            var_data = seasonal_data[season_name]['var_data']
            color = 'blue' if season_name == 'Spring' else 'red'
            light_color = 'lightblue' if season_name == 'Spring' else 'lightcoral'
            
            bin_indices = np.digitize(alt_data, alt_bin_edges) - 1
            valid_bin_indices = (bin_indices >= 0) & (bin_indices < n_alt_bins)
            
            avg_profile = []
            std_profile = []
            med_profile = []
            
            for bin_idx in range(n_alt_bins):
                combined_mask = valid_bin_indices & (bin_indices == bin_idx) & np.isfinite(var_data)
                bin_data = var_data[combined_mask]
                
                if bin_data.size == 0:
                    avg_profile.append(np.nan)
                    std_profile.append(0)
                    med_profile.append(np.nan)
                else:
                    avg_profile.append(np.nanmean(bin_data))
                    std_profile.append(np.nanstd(bin_data))
                    med_profile.append(np.nanmedian(bin_data))
            
            avg_profile = np.array(avg_profile)
            std_profile = np.array(std_profile)
            med_profile = np.array(med_profile)
            
            ax.plot(avg_profile, alt_bin_midpts, color=color, linewidth=2, label=season_name)
            ax.fill_betweenx(alt_bin_midpts, 
                             avg_profile - std_profile,
                             avg_profile + std_profile,
                             color=light_color, alpha=0.4)
                
            
        ax.set_xlim(x_range)
        ax.set_ylim([0, np.max(alt_bin_edges)])
        ax.set_xlabel(x_label, fontsize=fs2)
        ax.set_title(title, fontsize=fs2)
        ax.set_ylabel('Altitude (m)', fontsize=fs2)
        ax.tick_params(axis='both', which='major', labelsize=fs2)
        ax.grid(True)
        
        if subplot_idx == 0:
            ax.legend(fontsize=fs2, loc='upper left')
            ax.set_xscale('log')
    
    plt.show()
    
def rebin_cutoff_uhsas(folder, uhsas_params):
    # Rebin to 20 bins and cutoff bins < 80 nm or so.
    old_bin_edges = uhsas_params['old_bin_edges_nm']
    old_bin_midpts = uhsas_params['old_bin_midpts_nm']
    old_dlogDp = uhsas_params['old_dlogDp']
    new_bin_edges = uhsas_params['new_bin_edges_nm']
    new_bin_midpts = uhsas_params['new_bin_midpts_nm']
    new_dlogDp = uhsas_params['new_dlogDp']
    
    # Step 1: Build bin mapping from old bin index → new bin index
    bin_map = np.digitize(old_bin_midpts, new_bin_edges) - 1  # subtract 1 for 0-based indexing
    
    nc_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.nc')])
    
    for f in nc_files:
        temp_path = f + ".temp"
        with xr.open_dataset(f) as ds_readonly:
            ds = ds_readonly.copy(deep=True)
            old_uhsas_distr = ds['UHSAS_BROWN'].values.T # (time, bins) --> will have 99 bins
            
            # Step 2: Multiply each bin by its dlogDp to get counts
            dNdlogDp = old_uhsas_distr
            counts = dNdlogDp * old_dlogDp[np.newaxis, :]  # (time, old_bins)
            
            # Step 3: Initialize rebinned array
            rebinned_counts = np.zeros((counts.shape[0], len(new_dlogDp)))
            
            # Step 4: Aggregate old bins into new bins
            for i_old, i_new in enumerate(bin_map):
                rebinned_counts[:, i_new] += counts[:, i_old]
                
            # Step 5: Convert back to dN/dlogDp
            rebinned_dNdlogDp = rebinned_counts / new_dlogDp[np.newaxis, :]
            
            # Now time to cut off:
            cutoff_index = 2
            rebinned_dNdlogDp_cut = rebinned_dNdlogDp[:, cutoff_index:]  # shape (time, 18)
            cut_bin_midpts = new_bin_midpts[cutoff_index:]
            
            rebinned_da = xr.DataArray(
                rebinned_dNdlogDp,
                dims=("time", "UHSAS_rebinned_dim"),
                coords={
                    "time": ds["time"],
                    "UHSAS_rebinned_dim": uhsas_params["new_bin_midpts_nm"],
                },
                name="UHSAS_BROWN_rebinned_20",
                attrs={"units": "dN/dlogDp", "description": "UHSAS BROWN rebinned to 20 bins"}
            )
            
            rebinned_da_cut = xr.DataArray(
                rebinned_dNdlogDp_cut,
                dims=("time", "UHSAS_rebinned_cut_dim"),
                coords={
                    "time": ds["time"],
                    "UHSAS_rebinned_cut_dim": cut_bin_midpts
                },
                name="UHSAS_BROWN_rebinned_20_cutoff",
                attrs={
                    "units": "dN/dlogDp",
                    "description": "UHSAS BROWN rebinned to 20 bins, Dp ≥ 79.5 nm"
                }
            )
            
            ds["UHSAS_BROWN_rebinned_20"] = rebinned_da
            ds["UHSAS_BROWN_rebinned_20_cutoff"] = rebinned_da_cut
            
            # Save to temp file
            ds.to_netcdf(temp_path, format="NETCDF4", engine="netcdf4")
            print(f"Temporary file written: {temp_path}")
            
        # After closing 'with' block, replace the original
        os.replace(temp_path, f)
        print(f"Updated file saved: {f}")
            
# %% Back trajectory-related functions

def create_csv_for_backtrajectories(netcdf_folder, output_folder, date_rf_map, periods_of_interest):
    date_ranges_dict = convert_date_ranges(date_rf_map, periods_of_interest)
    rows = []
    
    for date_str, time_ranges in date_ranges_dict.items():
        rf, date_label = date_str.split('_')  # e.g., 'RF01', '20240528'
        file_path = os.path.join(netcdf_folder, f"{date_str}_ISO.nc")
        base_date = pd.to_datetime(date_label)

        if not os.path.isfile(file_path):
            print(f"File not found: {file_path}")
            continue
        
        with xr.open_dataset(file_path) as ds:
            ds_time = base_date + pd.to_timedelta(ds['Time_Start'].values, unit='s')
            latitudes = ds['Latitude_BENNETT'].values
            longitudes = ds['Longitude_BENNETT'].values
            altitudes = ds['GPS_Altitude_BENNETT'].values
            
            for start_time, end_time in time_ranges:
                start_dt = datetime.combine(base_date.date(), start_time)
                end_dt = datetime.combine(base_date.date(), end_time)
                
                # Generate timestamps every 5 minutes from start to end
                current_time = start_dt
                while current_time <= end_dt:
                    # Find index of closest time in dataset
                    closest_idx = np.argmin(np.abs(ds_time - current_time))

                    lat = float(latitudes[closest_idx])
                    lon = float(longitudes[closest_idx])
                    alt = float(altitudes[closest_idx])

                    
                    if np.isnan(lat) or np.isnan(lon) or np.isnan(alt):
                        continue

                    
                    rows.append({
                        'Sample_Name': f"{rf}_{current_time.strftime('%Y%m%d_%H%M')}",
                        'Latitude': lat,
                        'Longitude': lon,
                        'Altitude': alt,
                        'Year': current_time.year,
                        'Month': current_time.month,
                        'Day': current_time.day,
                        'Hour': current_time.hour,
                        'Minute': current_time.minute
                    })

                    current_time += timedelta(minutes=5)
            
    # Write to CSV
    df = pd.DataFrame(rows)
    df.sort_values(by=['Year', 'Month', 'Day', 'Hour', 'Minute'], inplace=True)
    output_csv_path = os.path.join(output_folder, "Info_for_pysplit_ARCSIX_STM_2025.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"Saved CSV to {output_csv_path}") 
    
def group_backtrajectory_files(folder, date_rf_map, periods_of_interest):
    grouped_trajectories = {}
    
    for rf, periods in periods_of_interest.items():
        date_str = date_rf_map[rf]
        
        for i, (start_time_str, end_time_str) in enumerate(periods):
            key = f"{rf}_{i+1}"
            start_dt = datetime.strptime(f"{date_str} {start_time_str}", '%Y%m%d %H:%M')
            end_dt = datetime.strptime(f"{date_str} {end_time_str}", '%Y%m%d %H:%M')
            
            # Optional: Add ±2.5 minutes buffer
            buffer = timedelta(minutes=2.5)
            start_dt -= buffer
            end_dt += buffer
            
            matching_files = []
            
            for filename in os.listdir(folder):
                if not filename.endswith('.txt'):
                    continue

                match = re.match(rf'({rf})_(\d{{8}})_(\d{{4}})\.txt', filename)
                if match:
                    _, file_date_str, file_time_str = match.groups()
                    try:
                        file_dt = datetime.strptime(f"{file_date_str} {file_time_str}", '%Y%m%d %H%M')
                    except ValueError:
                        continue

                    if start_dt <= file_dt <= end_dt:
                        matching_files.append(filename)

            grouped_trajectories[key] = matching_files

    return grouped_trajectories
                
def load_backtrajectory_data(file_list, folder):
    data_dict = {}
    for filename in file_list:
        filepath = os.path.join(folder, filename)
        with open(filepath, 'r') as f:
            lines = f.readlines()

        # Find start of data
        start_index = None
        for i, line in enumerate(lines):
            if '4 PRESSURE' in line:
                start_index = i + 1
                break

        data_lines = lines[start_index:]
        data = [line.split() for line in data_lines]

        df = pd.DataFrame(data, columns=['Col1', 'Col2', 'Year', 'Month', 'Day', 'Hour', 'Minute', 'Col8',
                                         'Backtrajectory Hour', 'Latitude', 'Longitude', 'Altitude_m', 'Pressure_mb',
                                         'Pot temp_K', 'Rainfall_mmHr', 'RH'])

        # Convert columns
        df[['Latitude', 'Longitude', 'Altitude_m', 'Pressure_mb', 'Pot temp_K', 'Rainfall_mmHr',
            'RH']] = df[['Latitude', 'Longitude', 'Altitude_m', 'Pressure_mb', 'Pot temp_K',
                                              'Rainfall_mmHr', 'RH']].astype(float)

        data_dict[filename] = df
    return data_dict

def create_title_from_keys(data_dict):
    # Sort the keys
    sorted_keys = sorted(data_dict.keys())
    
    # Extract components from the first and last filenames
    first = sorted_keys[0].replace('.txt', '')
    last = sorted_keys[-1].replace('.txt', '')
    
    flight, date, start_time = first.split('_')
    _, _, end_time = last.split('_')
    
    # Format start and end times as HH:MM
    if ':' not in start_time:
        start_time = f'{start_time[:2]}:{start_time[2:]}'
    if ':' not in end_time:
        end_time = f'{end_time[:2]}:{end_time[2:]}'
    
    return f'{flight} {date} {start_time} - {end_time}'
       
def plot_backtrajectories_per_period_of_interest(grouped_files, bt_folder, color_range, color_var, color_label, output_png_folder, fs): 
    cmap = cm.viridis
    norm = colors.Normalize(vmin=color_range[0], vmax=color_range[1])
    pituffik_lat, pituffik_lon = 76.5298, -68.765
    
    for period_key, file_list in grouped_files.items():
        data_dict = load_backtrajectory_data(file_list, bt_folder)
        title = create_title_from_keys(data_dict)
        
        # Plot all files for this period on one figure
        fig = plt.figure(figsize=(6, 5), dpi=150)
        ax = fig.add_subplot(111, projection=ccrs.NorthPolarStereo())
        ax.set_facecolor((0.7, 0.9, 1.0))  # Set background as very light blue
        ax.coastlines(resolution='10m', linewidth=1)
        ax.gridlines(draw_labels=True)
        ax.set_extent([-180, 180, 50, 90], crs=ccrs.PlateCarree())  # North polar extent
        # Plot the Pituffik Space Base location
        ax.plot(pituffik_lon, pituffik_lat, marker='*', color='black', markersize=15, 
            markeredgewidth=2, markeredgecolor='red', transform=ccrs.PlateCarree())
        ax.text(0.01, 0.99, title, fontsize=fs, fontweight='bold',
                transform=ax.transAxes, va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none',alpha=0.7, boxstyle='round,pad=0.3'))

        for df in data_dict.values():
            if color_var == 'Backtrajectory Hour':
                color_data = pd.to_numeric(df[color_var], errors='coerce')
                color_data = color_data.apply(lambda x: -x if x != 0 else x)
            else:
                color_data = df[color_var]
                
            ax.scatter(df['Longitude'], df['Latitude'], c=color_data, cmap=cmap, norm=norm,
                       s=10, transform=ccrs.PlateCarree())
            ax.plot(df['Longitude'][0], df['Latitude'][0], marker='o', markerfacecolor='none', markersize=5,
                    markeredgewidth=1, markeredgecolor='darkorange', transform=ccrs.PlateCarree())
    
        # Add a colorbar
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='vertical', pad=0.05, shrink=0.7)
        cbar.set_label(color_label, fontsize=fs) 
        cbar.ax.tick_params(labelsize=fs)  # Set font size for colorbar tick labels
        plt.show()
        
        # Fix filename formatting
        # Extract flight number, date, and times
        flight_num = title.split()[0]  # RF01
        date = title.split()[1]        # 20240528
        time_range = title.split()[2:] # ['15:15', '-', '16:10']
        
        # Clean the time part
        start_time = time_range[0].replace(':', '')  # 1515
        end_time = time_range[2].replace(':', '')    # 1610
        
        # Final filename format
        filename = f'{flight_num}_{date}_{start_time}_{end_time}.png'
        
        output_path = os.path.join(output_png_folder, filename)
        fig.savefig(output_path, bbox_inches='tight')
        plt.close(fig)  # Close to save memory

        