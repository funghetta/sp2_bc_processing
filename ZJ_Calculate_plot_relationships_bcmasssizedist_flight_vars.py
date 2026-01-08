# -*- coding: utf-8 -*-
"""
Created on Fri Dec 12 11:18:43 2025

@author: eedward5

This code will calculate relationships between BC mass and size distributions and altitude
"""
import os
import numpy as np
import h5py
import xarray as xr
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy import stats
from matplotlib.lines import Line2D


def calc_flight_vars_dur_bc_distr(hdf5_folder, 
                                  merge_nc_folder,
                                  flight_varnames,
                                  short_varnames,
                                  target_files=None, 
                                  exclude_files=None):
    """
    This function calculates the average and standard deviation of all flight variables
    during each size and/or mass distribution.

    Parameters
    ----------
    hdf5_folder : TYPE
        DESCRIPTION.
    target_files : TYPE, optional
        DESCRIPTION. The default is None.
    exclude_files : TYPE, optional
        DESCRIPTION. The default is None.

    Returns
    -------
    None.

    """
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )
    
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
        )

    for i, hdf_file in enumerate(hdf5_files):
        # Filename include/exclude filtering
        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        
        # Get flight data from the nc file associated with the hdf file:
        # Find matching NC file
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        if len(matching_nc) == 0:
            print(f"⚠️ No .nc file for {date_str}, skipping.")
            continue

        nc_file = matching_nc[0]
        print(f"🔗 Using NC file: {nc_file}")

        # --- Load NC data ---
        ds = xr.open_dataset(nc_file)
        nc_time = np.floor(ds["Time_Start"].values).astype(np.int64)

        # Create dictionary of variable → np.array values
        nc_var_arrays = {}
        for var, name in zip(flight_varnames, short_varnames):
            if var not in ds.variables:
                print(f"⚠️ Variable {var} missing in NC file — skipping.")
                continue
            nc_var_arrays[name] = ds[var].values
        
        ds.close()

        # -------------------------
        # Load HDF5 datasets
        # -------------------------
        with h5py.File(hdf_file, "r+") as hdf:
            distr_start = hdf['5000_distr_Time_Start'][:]
            distr_stop = hdf['5000_distr_Time_Stop'][:]
            n_distributions = len(distr_start)
            
            # Ensure group exists
            if "Flight Var Stats Ea Distr" in hdf:
                del hdf["Flight Var Stats Ea Distr"]
            g = hdf.create_group("Flight Var Stats Ea Distr")
            
            # Initialize arrays for statistics
            stats = {}
            for var in nc_var_arrays.keys():
                stats[var] = {
                    "mean":   np.full(n_distributions, np.nan),
                    "std":    np.full(n_distributions, np.nan),
                    "median": np.full(n_distributions, np.nan)
                }
            N_points = np.zeros(n_distributions, dtype=int)
                        
            for idx, (start, stop) in enumerate(zip(distr_start, distr_stop)):
                start_int = int(np.round(start))
                stop_int  = int(np.round(stop))

                # Find indices of NC points within this interval
                mask = (nc_time >= start_int) & (nc_time <= stop_int)
                N_points[idx] = np.sum(mask)

                if N_points[idx] == 0:
                    print(f"⚠️ Distribution {idx}: No NC points between {start_int}-{stop_int}")
                    continue

                print(f"Distribution {idx}: {N_points[idx]} NC points between {start_int}-{stop_int}")

                # Calculate stats for each flight variable
                for var, arr in nc_var_arrays.items():
                    vals = arr[mask]
                    stats[var]["mean"][idx]   = np.nanmean(vals)
                    stats[var]["std"][idx]    = np.nanstd(vals)
                    stats[var]["median"][idx] = np.nanmedian(vals)

            # Save all arrays to HDF5
            g.create_dataset("N_points", data=N_points)
            for var, sdict in stats.items():
                g.create_dataset(f"{var}_mean", data=sdict["mean"])
                g.create_dataset(f"{var}_std", data=sdict["std"])
                g.create_dataset(f"{var}_median", data=sdict["median"])
                
def plot_clear_Dg_alt_by_season(hdf5_folder,
                                merge_nc_folder,
                                png_save_folder, 
                                target_files=None, 
                                exclude_files=None,
                                dg_range={'Dg_size': [100, 200], 'Dg_mass': [150, 250]},
                                n_bins = 50,
                                smoothing_sigma=1.0  # standard deviation for Gaussian smoothing
                                ):
    
    # Altitude ranges: first column = all, then increasing
    alt_ranges = [
        [0, np.inf],       # all altitudes
        [0, 1000],
        [1000, 3000],
        [3000, 5000],
        [5000, np.inf]
    ]
    
    season_values = {
        'Spring': {'Med_alt': [], 'Mean_alt': [], 'Dg_size': [], 'Dg_mass': [], 'NC_Alt': [], 'BC_mass': [], 'CO_ppm': []},
        'Summer': {'Med_alt': [],  'Mean_alt': [], 'Dg_size': [], 'Dg_mass': [], 'NC_Alt': [], 'BC_mass': [], 'CO_ppm': []}
        }
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )
    
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
        )

    for i, hdf_file in enumerate(hdf5_files):
        # Filename include/exclude filtering
        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        
        if date_str[4:6] in ['05','06']:
            season = 'Spring'
        elif date_str[4:6] in ['07','08']:
            season = 'Summer'
        else:
            print(f'Do not recognize season for {date_str}')
            continue
        
        # Get flight data from the nc file associated with the hdf file:
        # Find matching NC file
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        if len(matching_nc) == 0:
            print(f"⚠️ No .nc file for {date_str}, skipping.")
            continue

        nc_file = matching_nc[0]
        print(f"🔗 Using NC file: {nc_file}")

        # --- Load NC data ---
        ds = xr.open_dataset(nc_file)
        nc_alt = ds["GPS_Altitude_BENNETT"].values
        nc_bc_mass = ds["BC_mass_ZIEMBA"].values
        nc_co_ppb = 1000*ds["CO_ppm_DISKIN"].values
        nc_inlet_flag = ds["InletFlag_LARGE_ELECorrected"]
        nc_mask = (nc_inlet_flag == 0)
        
        ds.close()

        # -------------------------
        # Load HDF5 datasets
        # -------------------------
        with h5py.File(hdf_file, "r+") as hdf:
            distr_inlet_type = hdf['5000_distr_inlet_type'][:]
            distr_N_pure = hdf['5000_distr_N_pure_scat'][:]
            dg_size = hdf['BHBL_20bin_distributions/scaled_Dg_size'][:]
            dg_mass = hdf['BHBL_20bin_distributions/scaled_Dg_mass'][:]
            
            med_alt = hdf['Flight Var Stats Ea Distr/GPS_Altitude_m_median'][:]
            mean_alt = hdf['Flight Var Stats Ea Distr/GPS_Altitude_m_mean'][:]
            
            mask = (distr_inlet_type == 0)
            
            season_values[season]['Med_alt'].append(med_alt[mask])
            season_values[season]['Mean_alt'].append(mean_alt[mask])
            season_values[season]['Dg_size'].append(dg_size[mask])
            season_values[season]['Dg_mass'].append(dg_mass[mask])
            
    # -------------------------
    # Concatenate all arrays per season
    # -------------------------
    for season in season_values.keys():
        for key in season_values[season]:
            if len(season_values[season][key]) > 0:
                season_values[season][key] = np.concatenate(season_values[season][key])
            else:
                season_values[season][key] = np.array([])
    
    # -------------------------
    # Create 2x4 panel figure
    # -------------------------
    fig, axes = plt.subplots(2, len(alt_ranges), figsize=(20,8), sharey=True)
    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    
    for col, alt_lim in enumerate(alt_ranges):
        alt_min, alt_max = alt_lim
        
        for row, key in enumerate(['Dg_size', 'Dg_mass']):
            ax = axes[row, col]
            
            dg_bins = np.linspace(dg_range[key][0], dg_range[key][1], n_bins+1)
            dg_centers = (dg_bins[:-1] + dg_bins[1:]) / 2
            
            for season, color in zip(['Spring','Summer'], ['blue','red']):
                # Apply altitude mask
                alt_data = season_values[season]['Med_alt']
                dg_data = season_values[season][key]
                
                mask = (alt_data >= alt_min) & (alt_data < alt_max)
                data = dg_data[mask]
                
                if len(data) > 0:
                    hist, _ = np.histogram(data, bins=dg_bins, density=True)
                    # Smooth the histogram
                    hist_smooth = gaussian_filter1d(hist, sigma=smoothing_sigma)
                    ax.plot(dg_centers, hist_smooth, color=color, label=season)
        
                    # Mode and N
                    mode = dg_centers[np.argmax(hist_smooth)]
                    N = len(data)
                    textstr = f'{season}:\nMode = {mode:.0f} nm\nN = {N}\n'
                    y_pos = 0.95 if season=='Spring' else 0.75
                    ax.text(0.95, y_pos, textstr,
                            transform=ax.transAxes, fontsize=12,
                            color=color, verticalalignment='top', horizontalalignment='right',
                            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
        
            if row == 0:
                if col == 0:
                    ax.set_title('All altitudes', fontsize=16, fontweight='bold')
                elif col == 4:
                    ax.set_title(f'Alt: > {alt_min} m', fontsize=16, fontweight='bold')
                else:
                    ax.set_title(f'Alt: {alt_min}-{alt_max} m', fontsize=16, fontweight='bold')
            
            if col == 0:
                ax.set_ylabel('Probability', fontsize=14)
            if row == 1:
                ax.set_xlabel('Dg (nm)', fontsize=14)
            
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_xlim(dg_range[key])
    
    # Add text to label rows
    axes[0,0].text(0.01, 0.99, 'Size', transform=axes[0,0].transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    axes[1,0].text(0.01, 0.99, 'Mass', transform=axes[1,0].transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
    
    # Legend on first panel with bigger font
    # axes[0,0].legend(fontsize=14, loc='center left')
    
    save_path = os.path.join(png_save_folder, 'Dg_PDF_by_season_alt.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f'Saved figure: {save_path}')

def plot_clear_allPDFs_by_season_alt(
        hdf5_folder,
        merge_nc_folder,
        png_save_folder,
        target_files=None,
        exclude_files=None,
        alt_ranges=None,
        var_ranges=None,
        xscales=None,
        var_bins=None,
        smoothing_sigma=1.0
    ):
    """
    Makes a 4-row × 5-column PDF figure:
      Row 1 = BC_mass (log scale)
      Row 2 = Dg_size
      Row 3 = Dg_mass
      Row 4 = CO_ppb

    Each column = altitude bin from alt_ranges.
    Each panel shows Spring vs. Summer PDFs.
    """
    fs = 16
    y_loc = 0.85
    # Default altitude bins
    if alt_ranges is None:
        alt_ranges = [
            [0, np.inf],
            [0, 1000],
            [1000, 3000],
            [3000, 5000],
            [5000, np.inf]
        ]

    # Containers for final concatenated values
    season_values = {
        "Spring": {
            "NC_Alt": [],
            "Med_Alt": [],
            "BC_mass": [],
            "CO_ppb": [],
            "Dg_size": [],
            "Dg_mass": [],
            "PBP_Alt": [],
            "Shell_core_ratio": []
        },
        "Summer": {
            "NC_Alt": [],
            "Med_Alt": [],
            "BC_mass": [],
            "CO_ppb": [],
            "Dg_size": [],
            "Dg_mass": [],
            "PBP_Alt": [],
            "Shell_core_ratio": []
        },
    }

    # ------------------------------
    # Collect files
    # ------------------------------
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )
    nc_files = sorted(
        [os.path.join(merge_nc_folder, f) for f in os.listdir(merge_nc_folder) if f.endswith(".nc")]
    )

    # ------------------------------
    # Loop through HDF files
    # ------------------------------
    for i, hdf_file in enumerate(hdf5_files):

        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        filename = os.path.basename(hdf_file)
        print(f"\nProcessing {filename}")

        # Extract date string YYYYMMDD from filename[-11:-3]
        date_str = filename[-11:-3]

        # ------------------------------
        # Determine season
        # ------------------------------
        mm = date_str[4:6]
        if mm in ["05", "06"]:
            season = "Spring"
        elif mm in ["07", "08"]:
            season = "Summer"
        else:
            print(f"⚠️ Unknown season for {filename}, skipping.")
            continue

        # ------------------------------
        # Match the NC file
        # ------------------------------
        matching_nc = [nc for nc in nc_files if date_str in os.path.basename(nc)]
        if len(matching_nc) == 0:
            print(f"⚠️ No matching NC file for {date_str}, skipping.")
            continue

        nc_file = matching_nc[0]
        print(f"✓ NC file: {os.path.basename(nc_file)}")

        # ------------------------------
        # Load NC values (+ inlet mask)
        # ------------------------------
        ds = xr.open_dataset(nc_file)

        nc_alt = ds["GPS_Altitude_BENNETT"].values
        nc_bc_mass = 1000*ds["BHBL_BCMassConc_STP"].values # multiply by 1000 to convert from ug/m3 to ng/m3
        nc_co_ppb = 1000 * ds["CO_ppm_DISKIN"].values
        inlet_flag = ds['InletFlag_LARGE'].values
        # Mask to exclude icing/lwc if flags exist
        ds_mask = (inlet_flag == 0)
        if 'icing_flag' in ds:
            ds_mask &= (ds['icing_flag'] != 1)
        if 'lwc_flag' in ds:
            ds_mask &= (ds['lwc_flag'] != 1)

        ds.close()

        nc_alt = nc_alt[ds_mask]
        nc_bc_mass = nc_bc_mass[ds_mask]
        nc_co_ppb = nc_co_ppb[ds_mask]

        # ------------------------------
        # Load HDF values (+ inlet mask)
        # ------------------------------
        with h5py.File(hdf_file, "r") as hdf:

            inlet_type = hdf["5000_distr_inlet_type"][:]
            hdf_mask = (inlet_type == 0)

            dg_size = hdf["BHBL_20bin_distributions/scaled_Dg_size"][:][hdf_mask]
            dg_mass = hdf["BHBL_20bin_distributions/scaled_Dg_mass"][:][hdf_mask]
            med_alt = hdf['Flight Var Stats Ea Distr/GPS_Altitude_m_median'][:][hdf_mask]
            
            # Per particle information
            pbp_alt_all = hdf['Flight_Variables/GPS_Altitude_BENNETT'][:]
            bc_diam = hdf['BHBL_BCdiam_nm'][:]
            rec_diam = hdf['LEO_Workflow/LEO_Rec_Diam_nm'][:]
            valid = hdf['LEO_Flags/LEO_IsValid'][:].astype(bool)
            os_flag = hdf['LEO_Workflow/LEO_Overshoot_Flag'][:].astype(bool)
            us_flag = hdf['LEO_Workflow/LEO_Undershoot_Flag'][:].astype(bool)
            inlet_flag = hdf['5000_distr_inlet_type_per_particle'][:]
            
            ratio_all = np.full_like(bc_diam, np.nan, dtype=float)

            valid_bc = bc_diam > 0
            ratio_all[valid_bc] = rec_diam[valid_bc] / bc_diam[valid_bc]
            
            # drop insane ratios
            ratio_all[(ratio_all < 0) | (ratio_all > 10)] = np.nan

            final_mask = (
                valid &
                (~os_flag) &
                (~us_flag) &
                (inlet_flag == 0) &
                (~np.isnan(ratio_all))
            )
            
            final_pbp_alt = pbp_alt_all[final_mask]
            final_s2c_ratio = ratio_all[final_mask]

        # ------------------------------
        # Store values by season
        # ------------------------------
        season_values[season]["NC_Alt"].append(nc_alt)
        season_values[season]["Med_Alt"].append(med_alt)
        season_values[season]["BC_mass"].append(nc_bc_mass)
        season_values[season]["CO_ppb"].append(nc_co_ppb)
        season_values[season]["Dg_size"].append(dg_size)
        season_values[season]["Dg_mass"].append(dg_mass)
        season_values[season]["PBP_Alt"].append(final_pbp_alt)
        season_values[season]["Shell_core_ratio"].append(final_s2c_ratio)

    # ------------------------------
    # Concatenate everything
    # ------------------------------
    for season in season_values:
        for key in season_values[season]:
            if len(season_values[season][key]) > 0:
                season_values[season][key] = np.concatenate(season_values[season][key])
            else:
                season_values[season][key] = np.array([])

    # ------------------------------
    # Set up figure: 4 rows × N alt bins
    # ------------------------------
    variables = ["BC_mass", "Dg_size", "Dg_mass", "Shell_core_ratio", "CO_ppb"]
    alt_to_use = ["NC_Alt", "Med_Alt", "Med_Alt", "PBP_Alt", "NC_Alt"]
    n_rows = len(variables)
    n_cols = len(alt_ranges)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 20), sharey="row")
    plt.subplots_adjust(wspace=0.25, hspace=0.30)

    colors = {"Spring": "blue", "Summer": "red"}

    # ------------------------------
    # Plot PDFs
    # ------------------------------
    for row, (var, alt) in enumerate(zip(variables, alt_to_use)):

        for col, (alt_min, alt_max) in enumerate(alt_ranges):
            ax = axes[row, col]

            # Setup bins
            vmin, vmax = var_ranges[var]
            nbins = var_bins[var]
            
            if xscales[var] == "log":
                # Log-spaced bins (vmin and vmax must be > 0)
                bins = np.logspace(np.log10(vmin), np.log10(vmax), nbins + 1)
            else:
                bins = np.linspace(vmin, vmax, nbins + 1)
            
            centers = 0.5 * (bins[:-1] + bins[1:])

            for season in ["Spring", "Summer"]:
                alt_data = season_values[season][alt]
                var_data = season_values[season][var]
                
                if len(alt_data) != len(var_data):
                    print(f"Length mismatch for {var} in {season}: "
                          f"alt={len(alt_data)}, var={len(var_data)} — skipping panel.")
                    continue

                # Match alt_data 1-to-1 with var_data
                mask = (alt_data >= alt_min) & (alt_data < alt_max)
                data = var_data[mask]

                if len(data) > 2:
                    hist, _ = np.histogram(data, bins=bins, density=True)
                    smooth_hist = gaussian_filter1d(hist, smoothing_sigma)

                    ax.plot(centers, smooth_hist, color=colors[season], label=season)

                    # Annotate mode + N
                    mode_val = centers[np.argmax(smooth_hist)]
                    N = len(data)
                    ypos = 0.95 if season == "Spring" else 0.55
                    text_block = "{}:\nMode = {:.1f}\nN = {}".format(season, mode_val, N)

                    ax.text(
                        0.98, ypos, text_block,
                        transform=ax.transAxes,
                        fontsize=11,
                        color=colors[season],
                        ha="right", va="top",
                        bbox=dict(facecolor="white", alpha=0.5, edgecolor="none")
                    )

            # Title
            if row == 0:
                if col == 0:
                    title = "All altitudes"
                elif col == n_cols - 1:
                    title = ">{} m".format(alt_min)
                else:
                    title = "{}–{} m".format(alt_min, alt_max)
                ax.set_title(title, fontsize=15, fontweight="bold")

            # Labels
            if col == 0:
                ax.set_ylabel("Probability\n{}".format(var), fontsize=13)

            ax.set_xlim(vmin, vmax)

            # Log x-scale for BC_mass
            if xscales[var] == "log":
                ax.set_xscale("log")

            ax.tick_params(labelsize=11)

    # Add main row labels
    axes[0, 0].text(0.01, y_loc, "BC mass ($ng  m^{-3}$)", fontsize=fs, fontweight="bold", transform=axes[0, 0].transAxes)
    axes[1, 0].text(0.01, y_loc, "Size Dg (nm)", fontsize=fs, fontweight="bold", transform=axes[1, 0].transAxes)
    axes[2, 0].text(0.01, y_loc, "Mass Dg (nm)", fontsize=fs, fontweight="bold", transform=axes[2, 0].transAxes)
    axes[3, 0].text(0.01, y_loc, "Shell:core ratio", fontsize=fs, fontweight="bold", transform=axes[3, 0].transAxes)
    axes[4, 0].text(0.01, y_loc, "CO (ppb)", fontsize=fs, fontweight="bold", transform=axes[4, 0].transAxes)

    # Save figure
    outpath = os.path.join(png_save_folder, "PDFs_by_season_and_altitude.png")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close(fig)

    print("\n✓ Saved:", outpath)
   
import h5py, os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

def plot_flight_vars_Dg_correlation_matrix(
    hdf5_folder,
    png_folder,
    flight_vars,        # dict: {'HDF_varname': 'Display Name', ...}
    target_files=None,
    exclude_files=None,
    max_flights=20,
    dg_vars={'Dg size':'BHBL_20bin_distributions/scaled_Dg_size',
             'Dg mass':'BHBL_20bin_distributions/scaled_Dg_mass'}
):
    """
    Plot per-flight Spearman correlation matrices for flight variables + Dg variables.

    Only considers distributions where inlet_type == 0.

    Parameters
    ----------
    hdf5_folder : str
        Path to HDF5 flight files.
    png_folder : str
        Where to save the figure.
    flight_vars : dict
        Dict of flight variable names in HDF5 median group: {'HDF_varname': 'Display Name'}
    target_files, exclude_files : list, optional
        Filter which files to include/exclude
    max_flights : int
        Maximum flights to process
    dg_vars : dict
        HDF5 paths to Dg datasets to include in correlation
    """
    fs = 16
    fs2 = 16
    os.makedirs(png_folder, exist_ok=True)
    hdf5_files = sorted([f for f in os.listdir(hdf5_folder) if f.endswith(".h5")])
    
    # Apply include/exclude filters
    filtered_files = []
    for f in hdf5_files:
        if target_files and not any(tag in f for tag in target_files): continue
        if exclude_files and any(tag in f for tag in exclude_files): continue
        filtered_files.append(f)

    for idx, filename in enumerate(filtered_files[:max_flights]):
        filepath = os.path.join(hdf5_folder, filename)
        date_str = filename[-11:-3]

        with h5py.File(filepath, 'r') as hdf:
            # Mask: inlet_type == 0
            inlet_type = hdf['5000_distr_inlet_type'][:]
            mask = (inlet_type == 0)
            if np.sum(mask) < 5:
                print(f"⚠️ Not enough distributions with inlet_type==0 in {filename}")
                continue

            # Build DataFrame
            data_dict = {}
            # Add Dg variables
            for key, path in dg_vars.items():
                if path in hdf:
                    vals = hdf[path][:][mask]
                    data_dict[key] = vals
                else:
                    print(f"⚠️ {path} missing in {filename}")

            # Add flight variables (median versions)
            for hdf_var, display_name in flight_vars.items():
                full_path = f'Flight Var Stats Ea Distr/{hdf_var}_median'
                if full_path in hdf:
                    vals = hdf[full_path][:][mask]
                    data_dict[display_name] = vals
                else:
                    print(f"⚠️ {full_path} missing in {filename}")

            df = pd.DataFrame(data_dict)
            if df.shape[1] < 2:
                print(f"⚠️ Not enough variables for correlation in {filename}")
                continue

            # Spearman correlation + p-values
            cols = df.columns
            n = len(cols)
            R = np.zeros((n,n))
            P = np.zeros((n,n))
            for i in range(n):
                for j in range(n):
                    try:
                        r, p = spearmanr(df.iloc[:, i], df.iloc[:, j], nan_policy='omit')
                    except ValueError as e:
                        print(f"❌ Spearman failed for pair: {cols[i]}  vs  {cols[j]}  in file {filename}")
                        print(f"   Reason: {e}")
                        r, p = np.nan, np.nan
                    
                    R[i,j] = r
                    P[i,j] = p
            R_df = pd.DataFrame(R, index=cols, columns=cols)
            P_df = pd.DataFrame(P, index=cols, columns=cols)

            # Annotate r + stars
            annot = R_df.copy().astype(str)
            for i in range(n):
                for j in range(n):
                    r_val = R_df.iloc[i,j]
                    p_val = P_df.iloc[i,j]
                    stars = ""
                    if p_val < 0.001: stars="***"
                    elif p_val < 0.01: stars="**"
                    elif p_val < 0.05: stars="*"
                    annot.iloc[i,j] = f"{r_val:.2f}{stars}" if not np.isnan(r_val) else ""

            # Plot heatmap
            plt.figure(figsize=(12,10))
            ax = plt.gca()
            sns.heatmap(R_df.astype(float), annot=False, cmap='coolwarm', vmin=-1, vmax=1,
                        square=True, linewidths=0.5, cbar_kws={"label":"Spearman r"}, ax=ax)

            # Manual annotation
            annot_fs = 9
            for i in range(n):
                for j in range(n):
                    ax.text(j+0.5, i+0.5, annot.iloc[i,j],
                            ha='center', va='center', fontsize=annot_fs, color='black')

            # Ticks
            ax.set_xticks(np.arange(n)+0.5)
            ax.set_xticklabels(cols, rotation=45, ha='right', fontsize=fs)
            ax.set_yticks(np.arange(n)+0.5)
            ax.set_yticklabels(cols, rotation=0, fontsize=fs)
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=fs2)
            cbar.set_label("Spearman r", fontsize=fs2)

            plt.title(f"RF{idx+1:02d} — {date_str}", fontsize=fs2)
            plt.tight_layout()
            outname = os.path.join(png_folder, f"CorrelationMatrix_{date_str}.png")
            plt.savefig(outname, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved {outname}")


def plot_seasonal_Dg_correlation_matrix(
    hdf5_folder,
    png_folder,
    flight_vars,        # dict: {'HDF_varname': 'Display Name', ...}
    target_files=None,
    exclude_files=None,
    dg_vars={'Dg size':'BHBL_20bin_distributions/scaled_Dg_size',
             'Dg mass':'BHBL_20bin_distributions/scaled_Dg_mass'}
):
    """
    Plot seasonal Spearman correlation matrices for flight variables + Dg variables.
    Only considers distributions where inlet_type == 0.
    Plots Spring vs Summer side by side with a single colorbar on the right.
    """

    fs = 14
    annot_fs = 10
    os.makedirs(png_folder, exist_ok=True)
    hdf5_files = sorted([f for f in os.listdir(hdf5_folder) if f.endswith(".h5")])
    
    # Apply include/exclude filters
    filtered_files = []
    for f in hdf5_files:
        if target_files and not any(tag in f for tag in target_files): continue
        if exclude_files and any(tag in f for tag in exclude_files): continue
        filtered_files.append(f)

    # Aggregate data by season
    season_data = {"Spring": [], "Summer": []}
    for filename in filtered_files:
        filepath = os.path.join(hdf5_folder, filename)
        date_str = filename[-11:-3]
        mm = date_str[4:6]
        if mm in ["05", "06"]:
            season = "Spring"
        elif mm in ["07", "08"]:
            season = "Summer"
        else:
            continue

        with h5py.File(filepath, 'r') as hdf:
            inlet_type = hdf['5000_distr_inlet_type'][:]
            mask = (inlet_type == 0)
            if np.sum(mask) < 5: continue

            data_dict = {}
            # Dg variables
            for key, path in dg_vars.items():
                if path in hdf: data_dict[key] = hdf[path][:][mask]
            # Flight variables
            for hdf_var, display_name in flight_vars.items():
                full_path = f'Flight Var Stats Ea Distr/{hdf_var}_median'
                if full_path in hdf: data_dict[display_name] = hdf[full_path][:][mask]

            df = pd.DataFrame(data_dict)
            if df.shape[1] >= 2:
                season_data[season].append(df)

    # Concatenate per season
    for season in season_data:
        if len(season_data[season]) > 0:
            season_data[season] = pd.concat(season_data[season], ignore_index=True)
        else:
            season_data[season] = pd.DataFrame()

    # -----------------------------
    # Plot side-by-side heatmaps with one colorbar
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18,8))
    mesh_for_cbar = None  # will store QuadMesh for the colorbar

    for ax, (season, df) in zip(axes, season_data.items()):
        if df.empty:
            continue

        cols = df.columns
        n = len(cols)
        R = np.zeros((n,n))
        P = np.zeros((n,n))
        for i in range(n):
            for j in range(n):
                try:
                    r, p = spearmanr(df.iloc[:, i], df.iloc[:, j], nan_policy='omit')
                except ValueError:
                    r, p = np.nan, np.nan
                R[i,j] = r
                P[i,j] = p

        R_df = pd.DataFrame(R, index=cols, columns=cols)
        P_df = pd.DataFrame(P, index=cols, columns=cols)

        # Annotate r + stars
        annot = R_df.copy().astype(str)
        for i in range(n):
            for j in range(n):
                r_val = R_df.iloc[i,j]
                p_val = P_df.iloc[i,j]
                stars = ""
                if p_val < 0.001: stars="***"
                elif p_val < 0.01: stars="**"
                elif p_val < 0.05: stars="*"
                annot.iloc[i,j] = f"{r_val:.2f}{stars}" if not np.isnan(r_val) else ""

        # Only show colorbar on the last heatmap (right panel)
        mesh = sns.heatmap(R_df.astype(float), 
                           annot=False, 
                           cmap='coolwarm',
                           vmin=-1, vmax=1, 
                           square=True, 
                           linewidths=0.5,
                           cbar=False, 
                           ax=ax
                           )
        if season=="Summer":
            mesh_for_cbar = mesh

        # Manual annotation
        for i in range(n):
            for j in range(n):
                ax.text(j+0.5, i+0.5, annot.iloc[i,j], ha='center', va='center', fontsize=annot_fs, color='black')

        ax.set_xticks(np.arange(n)+0.5)
        ax.set_xticklabels(cols, rotation=45, ha='right', fontsize=fs)
        ax.set_yticks(np.arange(n)+0.5)
        ax.set_yticklabels(cols, rotation=0, fontsize=fs)
        ax.set_title(season, fontsize=fs+2, fontweight='bold')

    # Add single colorbar on the right of the figure
    cbar_ax = fig.add_axes([0.9, 0.15, 0.02, 0.8])  # [left, bottom, width, height]
    fig.colorbar(mesh.collections[0], cax=cbar_ax, label="Spearman r")
    
    plt.tight_layout(rect=[0, 0, 0.92, 1])  # leave space for colorbar
    outname = os.path.join(png_folder, "CorrelationMatrix_bySeason.png")
    plt.savefig(outname, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {outname}")

def plot_seasonal_bcdiam_correlation_matrix(
    hdf5_folder,
    png_folder,
    flight_vars,          # dict: {'HDF_varname': 'Display Name'}
    target_files=None,
    exclude_files=None,
):
    """
    Seasonal Spearman correlation matrices for:
      - Coated:core diameter ratio
      - Selected flight variables

    Spring vs Summer shown side-by-side with a single colorbar.
    """

    fs = 14
    annot_fs = 10
    os.makedirs(png_folder, exist_ok=True)

    hdf5_files = sorted(f for f in os.listdir(hdf5_folder) if f.endswith(".h5"))

    # Apply include / exclude filters
    filtered_files = []
    for f in hdf5_files:
        if target_files and not any(tag in f for tag in target_files): continue
        if exclude_files and any(tag in f for tag in exclude_files): continue
        filtered_files.append(f)

    # ---------------------------------
    # Aggregate particle data by season
    # ---------------------------------
    season_data = {"Spring": [], "Summer": []}

    for filename in filtered_files:
        filepath = os.path.join(hdf5_folder, filename)
        date_str = filename[-11:-3]
        mm = date_str[4:6]

        if mm in ["05", "06"]:
            season = "Spring"
        elif mm in ["07", "08"]:
            season = "Summer"
        else:
            continue

        with h5py.File(filepath, "r") as hdf:
            try:
                bc_diam = hdf["BHBL_BCdiam_nm"][:]
                rec_diam = hdf["LEO_Workflow/LEO_Rec_Diam_nm"][:]
                valid = hdf["LEO_Flags/LEO_IsValid"][:].astype(bool)
                os_flag = hdf["LEO_Workflow/LEO_Overshoot_Flag"][:].astype(bool)
                us_flag = hdf["LEO_Workflow/LEO_Undershoot_Flag"][:].astype(bool)
                inlet_flag = hdf['5000_distr_inlet_type_per_particle'][:]
            
            except KeyError:
                continue

            # Base mask
            mask = valid & (os_flag == 0) & (us_flag == 0) & (inlet_flag == 0)
            if np.sum(mask) < 5:
                continue

            data_dict = {}

            bc = bc_diam[mask]
            rc = rec_diam[mask]

            ratio = np.where(bc > 0, rc / bc, np.nan)
            ratio[(ratio < 0) | (ratio > 10)] = np.nan
            data_dict["Coated:core\ndiam ratio"] = ratio

            # Flight variables
            for hdf_var, display_name in flight_vars.items():
                path = f"Flight_Variables/{hdf_var}"
                if path in hdf:
                    vals = hdf[path][:][mask]
                    if np.any(np.isfinite(vals)):
                        data_dict[display_name] = vals

            df = pd.DataFrame(data_dict)
            if df.shape[1] >= 2:
                season_data[season].append(df)

    # Concatenate per season
    for season in season_data:
        if len(season_data[season]) > 0:
            season_data[season] = pd.concat(season_data[season], ignore_index=True)
        else:
            season_data[season] = pd.DataFrame()

    # ---------------------------------
    # Plot Spring vs Summer
    # ---------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    mesh = None

    for ax, (season, df) in zip(axes, season_data.items()):
        if df.empty:
            ax.set_visible(False)
            continue
        
        # Drop rows where all variables are NaN
        df_clean = df.dropna(how="all")
        
        # Rank each column (Spearman)
        df_ranked = df_clean.rank(method="average", na_option="keep")
        
        # Pearson correlation on ranks
        R_df = df_ranked.corr(method="pearson")
        
        # --- p-values (fast, vectorized) ---
        N = df_ranked.notna().sum().min()  # conservative N
        t_stat = R_df * np.sqrt((N - 2) / (1 - R_df**2))
        P_df = pd.DataFrame(
            2 * (1 - stats.t.cdf(np.abs(t_stat), df=N - 2)),
            index=R_df.index,
            columns=R_df.columns
        )


        cols = df.columns
        n = len(cols)

        # Heatmap (NO colorbar here)
        mesh = sns.heatmap(
            R_df.astype(float),
            cmap="coolwarm",
            vmin=-1, vmax=1,
            square=True,
            linewidths=0.5,
            cbar=False,
            ax=ax
        )

        # Manual annotation
        for i in range(n):
            for j in range(n):
                r_val = R_df.iloc[i, j]
                p_val = P_df.iloc[i, j]
                if np.isnan(r_val):
                    text = ""
                else:
                    stars = ""
                    if p_val < 0.001: stars = "***"
                    elif p_val < 0.01: stars = "**"
                    elif p_val < 0.05: stars = "*"
                    text = f"{r_val:.2f}{stars}"

                ax.text(j + 0.5, i + 0.5, text,
                        ha="center", va="center",
                        fontsize=annot_fs, color="black")

        ax.set_xticks(np.arange(n) + 0.5)
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=fs)
        ax.set_yticks(np.arange(n) + 0.5)
        ax.set_yticklabels(cols, rotation=0, fontsize=fs)
        ax.set_title(season, fontsize=fs + 2, fontweight="bold")

    # Shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(mesh.collections[0], cax=cbar_ax, label="Spearman r")

    plt.tight_layout(rect=[0, 0, 0.90, 1])
    outname = os.path.join(png_folder, "CorrelationMatrix_BCdiam_bySeason.png")
    plt.savefig(outname, dpi=350, bbox_inches="tight")
    plt.close(fig)

    print(f"✓ Saved {outname}")


def cvi_iso_by_alt_ea_flight(
    hdf5_folder,
    target_files=None,
    exclude_files=None
):
    """
    Return a dataframe with per-flight counts of distributions
    split by inlet type (iso / cvi) and altitude bins.
    """

    # Altitude bins (meters)
    alt_ranges = [
        (0, 1000),
        (1000, 3000),
        (3000, 5000),
        (5000, np.inf)
    ]
    alt_labels = ["<1km", "1–3km", "3–5km", ">5km"]

    # Prepare column names
    columns = []
    for inlet in ["iso", "cvi"]:
        for label in alt_labels:
            columns.append(f"{inlet}_{label}")

    rows = []

    hdf5_files = sorted(
        f for f in os.listdir(hdf5_folder) if f.endswith(".h5")
    )

    # Apply include / exclude filters
    filtered_files = []
    for f in hdf5_files:
        if target_files and not any(tag in f for tag in target_files):
            continue
        if exclude_files and any(tag in f for tag in exclude_files):
            continue
        filtered_files.append(f)

    # ----------------------------
    # Loop over flights
    # ----------------------------
    for filename in filtered_files:
        filepath = os.path.join(hdf5_folder, filename)

        # Extract a flight identifier (customize as needed)
        flight_id = filename.replace(".h5", "")

        with h5py.File(filepath, "r") as hdf:
            try:
                inlet_type = hdf["5000_distr_inlet_type"][:]  # 0 = iso, 1 = cvi
                alt = hdf["Flight Var Stats Ea Distr/GPS_Altitude_m_median"][:]
            except KeyError:
                print(f'Missing variables for {filename}')
                # Skip flights missing required datasets
                continue

        # Initialize counts for this flight
        row = {col: 0 for col in columns}
        row["flight"] = flight_id

        # Masks for inlet type
        iso_mask = inlet_type == 0
        cvi_mask = inlet_type == 1

        # Count by inlet + altitude
        for (amin, amax), alabel in zip(alt_ranges, alt_labels):
            alt_mask = (alt >= amin) & (alt < amax)

            row[f"iso_{alabel}"] = np.sum(iso_mask & alt_mask)
            row[f"cvi_{alabel}"] = np.sum(cvi_mask & alt_mask)

        rows.append(row)

    # Build dataframe
    df = pd.DataFrame(rows)

    # Put flight column first
    cols = ["flight"] + columns
    df = df[cols]

    return df

def build_cvi_iso_alt_long_df(
    hdf5_folder,
    target_files=None,
    exclude_files=None
):
    """
    Return long dataframe with one row per distribution:
    flight | inlet | alt_bin | alt_label | Dg_size | Dg_mass
    """
    ideal_N_pure_scat = 5000
    alt_ranges = [
        (0, 1000),
        (1000, 3000),
        (3000, 5000),
        (5000, np.inf)
    ]
    alt_labels = ["0–1 km", "1–3 km", "3–5 km", ">5 km"]

    rows = []

    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
    )

    for i, hdf_file in enumerate(hdf5_files):
        # Filename include/exclude filtering
        if target_files and not any(tag in hdf_file for tag in target_files):
            continue
        if exclude_files and any(tag in hdf_file for tag in exclude_files):
            continue

        print(f"Processing file {i+1}/{len(hdf5_files)}: {hdf_file}")
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        rf_key = f'RF{i+1:02d} {date_str}'

        with h5py.File(hdf_file, "r+") as hdf:
            try:
                inlet_type = hdf["5000_distr_inlet_type"][:]  # 0 iso, 1 cvi
                alt = hdf["Flight Var Stats Ea Distr/GPS_Altitude_m_median"][:]
                dg_size = hdf["BHBL_20bin_distributions/scaled_Dg_size"][:]
                dg_mass = hdf["BHBL_20bin_distributions/scaled_Dg_mass"][:]
                n_pure_scat = hdf["5000_distr_N_pure_scat"][:]
            except KeyError:
                print(f"Missing datasets in {filename}, skipping")
                continue

        for i in range(len(alt)):
            # inlet label
            inlet = "iso" if inlet_type[i] == 0 else "cvi"

            # altitude bin
            for abin, ((amin, amax), alabel) in enumerate(zip(alt_ranges, alt_labels)):
                if amin <= alt[i] < amax:
                    rows.append({
                        "flight": rf_key,
                        "inlet": inlet,
                        "alt_bin": abin,
                        "alt_label": alabel,
                        "Dg size": dg_size[i],
                        "Dg mass": dg_mass[i],
                        "N_pure_scat": n_pure_scat[i]
                    })
                    break

    return pd.DataFrame(rows)

def make_flight_season_map(df_long):
    """
    Return a dict mapping flight -> season ('Spring' or 'Summer')
    based on month in flight key.
    """
    flight_season_map = {}
    for flight in df_long["flight"].unique():
        # Extract date part from rf_key, assuming format 'RF00 YYYYMMDD'
        date_str = flight.split()[1]
        month = int(date_str[4:6])

        if month in [5, 6]:
            season = "Spring"
        elif month in [7, 8]:
            season = "Summer"
        else:
            season = "Other"

        flight_season_map[flight] = season

    return flight_season_map

def weighted_median(values, weights):
    values = np.asarray(values)
    weights = np.asarray(weights)

    sorter = np.argsort(values)
    values = values[sorter]
    weights = weights[sorter]

    cum_w = np.cumsum(weights)
    cutoff = 0.5 * cum_w[-1]

    return values[cum_w >= cutoff][0]

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def plot_dg_by_flight_inlet_alt_season(df_long, flight_season_map, png_save_folder):
    """
    Plot Dg_size and Dg_mass by flight, inlet type (iso/CVI), and altitude bins.
    Vertical lines separate flights, split into Spring/Summer.
    """
    ideal_pure_scat = 5000
    seasons = ["Spring", "Summer"]
    # Updated altitude colors for better contrast
    alt_colors = {0: "#f4a6a6", 1: "#b0b0b0", 2: "#ffd700", 3: "#1f3b73"}  # light red, grey, rich yellow, navy
    alt_offsets = {0: -0.30, 1: -0.10, 2: 0.10, 3: 0.30}
    inlet_offsets = {"iso": -0.03, "cvi": +0.03}
    fs = 9

    for season in seasons:
        season_flights = [f for f, s in flight_season_map.items() if s == season]
        n_flights = len(season_flights)
        if n_flights == 0:
            continue

        split_labels = [f"{f.split()[0]}\n{f.split()[1]}" for f in season_flights]

        fig, axes = plt.subplots(2, 1, figsize=(0.9 * n_flights * 4, 10), sharex=True)

        for row, dg_var in enumerate(["Dg size", "Dg mass"]):
            ax = axes[row]

            # Keep track of last x per flight for vertical lines
            for i, flight in enumerate(season_flights):
                df_f = df_long[df_long["flight"] == flight]
                plotted_x = []

                for alt_bin in range(4):
                    for inlet in ["iso", "cvi"]:
                        sel = (df_f["alt_bin"] == alt_bin) & (df_f["inlet"] == inlet)
                        vals = df_f.loc[sel, dg_var].dropna()
                        N = len(vals)
                        if N == 0:
                            continue

                        x = i + alt_offsets[alt_bin] + inlet_offsets[inlet]
                        plotted_x.append(x)
                        color = alt_colors[alt_bin]

                        if N > 1:
                            bp = ax.boxplot(
                                vals, positions=[x], widths=0.05,
                                patch_artist=True, showfliers=False,
                                notch=True
                            )
                            for patch in bp["boxes"]:
                                patch.set_facecolor(color)
                                patch.set_alpha(0.85)
                                patch.set_edgecolor("red" if inlet=="iso" else "blue")
                                patch.set_linewidth(1)

                            # Annotate N above top whisker
                            top_whisker = bp["whiskers"][1].get_ydata()[1]
                            ax.text(x, top_whisker * 1.005, f"{N}", ha="center", va="bottom", fontsize=fs)
                            
                            # ----- weighted median -----
                            weights = np.clip(
                                df_f.loc[sel, "N_pure_scat"].values / ideal_pure_scat,
                                0, 1
                            )
                            
                            wm = weighted_median(vals.values, weights)
                            
                            ax.plot(
                                x, wm,
                                marker="D",
                                markersize=6,
                                markerfacecolor="black",
                                markeredgecolor="white",
                                markeredgewidth=0.8,
                                zorder=5
                            )


                        else:
                            ax.plot(x, vals.iloc[0], marker="o", color=color, markersize=6, zorder=3)
                            ax.text(x, vals.iloc[0] * 1.01, f"{N}", ha="center", va="bottom", fontsize=fs)

                # Vertical line after last box of this flight
                if plotted_x:
                    ax.axvline(x=max(plotted_x)+0.15, color="grey", linestyle="--", alpha=0.5)

            ax.set_ylabel(f"{dg_var} (nm)")
            ax.grid(False)

        # X-axis
        axes[1].set_xticks(range(n_flights))
        axes[1].set_xticklabels(split_labels, rotation=45, ha="right", fontweight='bold')

        # Legend for inlet types (top-right)
        inlet_legend = [
            Patch(edgecolor='red', facecolor='white', label='ISO', linewidth=2),
            Patch(edgecolor='blue', facecolor='white', label='CVI', linewidth=2)
        ]
        
        weighted_med_legend = Line2D(
            [0], [0],
            marker='D',
            color='none',
            markerfacecolor='black',
            markeredgecolor='white',
            markersize=7,
            label='N-weighted median'
        )
        
        legend_inlet = axes[0].legend(
            handles=inlet_legend + [weighted_med_legend],
            loc='upper right',
            title='Inlet / Statistic',
            fontsize=fs
        )
        axes[0].add_artist(legend_inlet)  # keep this legend, so next one doesn’t overwrite
        
        # Legend for altitude bins (top-left)
        alt_legend = [
            Patch(facecolor=alt_colors[i], edgecolor='black', label=label)
            for i, label in enumerate(["0–1 km", "1–3 km", "3–5 km", ">5 km"])
        ]

        axes[0].legend(handles=alt_legend, loc='upper left', title='Altitude', fontsize=fs)

        # Season title
        axes[0].set_title(season, fontsize=16, fontweight="bold")

        save_path = os.path.join(png_save_folder, f'Dg_by_inlet_{season}.png')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f'Saved figure: {save_path}')

