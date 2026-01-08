# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 10:48:10 2025

@author: eedward5

Code to scale up mass and number based on detection efficiency
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os
import h5py
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import ZD_Classification_recalculate_scat_BC_size_mass_distributions_combine_nc_file as distr
    
def monod(x, Vmax, K):
    """Monod / Michaelis-Menten type curve: y = Vmax * x / (K + x)."""
    return Vmax * x / (K + x)

def monod_fixed_vmax(x, K, Vmax_fixed):
    """Monod with Vmax fixed; signature fits only K."""
    return monod(x, Vmax_fixed, K)

def fit_and_plot_monod(det_eff_info, fix_vmax_to=None, extrap_factor=10.0,
                       plot=True, show_ci=True, ci_alpha=0.05, verbose=True):
    """
    Fit Monod curve to detection-efficiency data and plot extrapolation.
    
    Parameters
    ----------
    det_eff_info : dict
        {'BC mass fg': [...], 'Detection eff': [...]}
    fix_vmax_to : float or None
        If float (e.g., 1.0) fix Vmax to that value and fit only K.
        If None, fit both Vmax and K.
    extrap_factor : float
        Multiply max(x) by this factor when plotting extrapolation.
    plot : bool
        Show plot.
    show_ci : bool
        Show approximate 95% confidence band using pcov and delta method.
    ci_alpha : float
        significance level (0.05 -> 95% CI).
    verbose : bool
        Print fitted parameters.
    
    Returns
    -------
    popt : ndarray
        Fitted parameters. If fix_vmax_to is None, return [Vmax, K].
        If fix_vmax_to is float, returns [K] (matching the function that was fitted).
    pcov : ndarray
        Covariance matrix returned by scipy.optimize.curve_fit.
    """
    xdata = np.asarray(det_eff_info['BC mass fg'], dtype=float)
    ydata = np.asarray(det_eff_info['Detection eff'], dtype=float)

    # choose fitting function and initial guess
    if fix_vmax_to is None:
        ffun = monod
        p0 = [np.max(ydata)*1.1, np.median(xdata)]   # start guess Vmax, K
        bounds = (0, np.inf)
    else:
        # fit only K
        ffun = lambda x, K: monod_fixed_vmax(x, K, fix_vmax_to)
        # initial K guess near median x (so y ~ Vmax * x/(K+x) ~ 0.5*Vmax if x~K)
        p0 = [np.median(xdata)]
        bounds = (0, np.inf)

    # perform fit
    popt, pcov = curve_fit(ffun, xdata, ydata, p0=p0, bounds=bounds, maxfev=20000)

    # prepare plotting x-axis: extend beyond measured data
    x_min, x_max = xdata.min(), xdata.max()
    xplot = np.linspace(max(0.0, x_min*0.5), x_max * extrap_factor, 400)

    if fix_vmax_to is None:
        Vfit, Kfit = popt
        yplot = monod(xplot, Vfit, Kfit)
        if verbose:
            print(f"Fitted (free Vmax): Vmax = {Vfit:.4f}, K = {Kfit:.4f}")
    else:
        Kfit = popt[0]
        Vfit = fix_vmax_to
        yplot = monod(xplot, Vfit, Kfit)
        if verbose:
            print(f"Fitted (Vmax fixed to {fix_vmax_to}): K = {Kfit:.4f}")

    # compute approximate confidence interval for predictions using delta method
    ci_lower = ci_upper = None
    if show_ci:
        # For free Vmax: parameters [Vmax, K], pcov is 2x2
        # For fixed Vmax: only K fitted, pcov is 1x1 (variance of K)
        # We compute var(y) = J @ pcov @ J^T where J = d y / d params
        alpha = ci_alpha
        z = 1.96  # approx 95% (use normal approx). Could use t for small samples.
        if fix_vmax_to is None:
            # derivative wrt Vmax: x/(K+x)
            # derivative wrt K: -Vmax * x / (K+x)^2
            J = np.vstack([
                xplot / (Kfit + xplot),                    # d y / d Vmax
                -Vfit * xplot / (Kfit + xplot)**2          # d y / d K
            ]).T  # shape (n_points, 2)
            # compute var for each xpoint
            var_y = np.einsum('ij,jk,ik->i', J, pcov, J)  # efficient diag of J pcov J^T
        else:
            # only K fitted: derivative wrt K:
            dYdK = -Vfit * xplot / (Kfit + xplot)**2
            var_K = pcov[0,0]
            var_y = (dYdK**2) * var_K

        # safeguard non-negative
        var_y = np.maximum(var_y, 0.0)
        se_y = np.sqrt(var_y)
        ci_lower = yplot - z * se_y
        ci_upper = yplot + z * se_y
        # clip CI to valid probability range if desired
        ci_lower = np.clip(ci_lower, -0.1, 1.0)   # allow a tiny negative if noisy
        ci_upper = np.clip(ci_upper, 0.0, 1.5)

    if plot:
        plt.figure(figsize=(7,5))
        plt.scatter(xdata, ydata, color='red', label='data', zorder=3)
        plt.plot(xplot, yplot, color='blue', lw=2, label=f"fit: Vmax={Vfit:.3f}, K={Kfit:.3f}")
        if show_ci:
            plt.fill_between(xplot, ci_lower, ci_upper, color='blue', alpha=0.2, label='approx. 95% CI')
        # plot horizontal line at 1 for reference
        plt.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.6)
        plt.xlabel("BC mass (fg)")
        plt.ylabel("Detection efficiency")
        plt.ylim(-0.05, 1.05 if fix_vmax_to is None else 1.05)
        plt.xlim(0, xplot.max())
        plt.grid(alpha=0.4, linestyle='--')
        plt.legend()
        plt.title("Monod fit to detection efficiency" + (f" (Vmax fixed={fix_vmax_to})" if fix_vmax_to is not None else ""))
        plt.tight_layout()
        plt.show()

    return popt, pcov, (xplot, yplot, ci_lower, ci_upper)

def add_det_eff_weight_to_hdf(hdf5_folder, method='interpolate', det_eff_info=None, 
                              K_fit=0.234, V_max=1,
                              target_files=None, exclude_files=None):
    """
    

    Parameters
    ----------
    hdf5_folder : TYPE
        DESCRIPTION.
    method : TYPE, optional
        DESCRIPTION. The default is 'interpolate'. Can also be 'monod'
    K_fit : TYPE, optional
        DESCRIPTION. The default is 0.234.
    V_max : TYPE, optional
        DESCRIPTION. The default is 1.

    Returns
    -------
    None.

    """
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')                
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                BC_mass_fg = hdf['BHBL_BCmass_fg'][:]
                
                if method == 'monod':
                    det_eff = monod(BC_mass_fg, V_max, K_fit)
                elif method == 'interpolate':
                    if det_eff_info is None:
                        raise ValueError("det_eff_info must be provided for interpolation method.")

                    bc_ref = np.array(det_eff_info['BC mass fg'])
                    eff_ref = np.array(det_eff_info['Detection eff'])

                    # Use np.interp for clean interpolation
                    # Values < min(bc_ref) → eff_ref[0] first value
                    # Values > max(bc_ref) → eff_ref[-1] last value
                    det_eff = np.interp(BC_mass_fg, bc_ref, eff_ref,
                                        left=eff_ref[0], right=eff_ref[-1])
 
                else:
                    print('Do not recognize that method. Using all ones for det_eff')
                    det_eff = np.ones(len(BC_mass_fg))
                
                weight = 1/np.clip(det_eff, 1e-6, None)
                
                BC_proc.write_hdf5_dataset_send_hdf(
                    hdf, 
                    ['bhbl_det_eff','bhbl_det_eff_weight'], 
                    [det_eff, weight], group_name=None)
                print("✅ Saved bhbl detection efficiency weight to:", hdf_file)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def integrate_samp_vol_1hz_bins(time_bin_edges, hk_time_spm, hk_samp_vol_cc_std):
    v_interp = np.interp(time_bin_edges, hk_time_spm, hk_samp_vol_cc_std)
    v_interp = np.nan_to_num(v_interp, nan=0)  # replace any NaNs with 0 before zero correction
    v_interp[v_interp < 0] = 0
    # Identify zero (or near-zero) volumes
    zero_mask = (v_interp == 0)
    n_zero = np.sum(zero_mask)
    
    if n_zero > 0:
        print(f"⚠️ {n_zero} zero volumes detected — applying nearest-neighbor correction.")
        nonzero_idx = np.where(~zero_mask)[0]
        v_interp[zero_mask] = np.interp(np.where(zero_mask)[0], nonzero_idx, v_interp[nonzero_idx])

    if np.any(v_interp == 0):
        print("⚠️ Warning: Some sample volumes remain zero after correction.")

    vol_per_bin = 0.5 * (v_interp[:-1] + v_interp[1:]) * np.diff(time_bin_edges)
        
    return vol_per_bin
            
def calc_meas_scaled_numb_mass_conc_1hz(hdf5_folder, hk_hdf_folder, 
                                        just_calc_scaled_mass = False, 
                                        time_res = 1, target_files=None,
                                        exclude_files=None,
                                        rewrite_size_group=True): # 1 hz time resolution
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        if target_files:
            # ✅ Skip files that do NOT contain any of the target substrings
            if not any(tag in hdf_file for tag in target_files):
                print(f"⏭️ Skipping {hdf_file} — not in target list.")
                continue
            
        if exclude_files:
            if any(tag in hdf_file for tag in exclude_files):
                print(f"⏭️ Skipping {hdf_file} — in exclude file list.")
                continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        try:
            hk_hdf_file = distr.find_hk_file(hdf_file, hk_hdf_folder)
            if hk_hdf_file is None:
                print(f'Did not find hk file for {hdf_file}, continuing')
                continue
            
            with h5py.File(hk_hdf_file, 'r') as hdf:
                hk_time_spm = hdf['Time_Delay_Adjusted'][:]
                hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]                
        
            with h5py.File(hdf_file, 'r+') as hdf:
                time_spm_utc = hdf['TimeWave_Delay_Adjusted'][:]
                bhbl_bc_mass_fg = hdf['BHBL_BCmass_fg'][:]
                det_eff = hdf['bhbl_det_eff'][:]
                count_scale = hdf['bhbl_det_eff_weight'][:]
                scaled_mass = bhbl_bc_mass_fg * count_scale
                
                BC_proc.write_hdf5_dataset_send_hdf(
                    hdf, 
                    'bhbl_scaled_mass_fg', 
                    scaled_mass, group_name=None)
                print("✅ Saved bhbl scaled mass to:", hdf_file)
                
                if just_calc_scaled_mass:
                    print('Stopping here after calculating scaled BHBL mass.')
                    print('Will not continue with calculating 1 hz mass and number.')
                    continue
                
                time_floor_spm = np.floor(time_spm_utc).astype(int)
                mask = ~np.isnan(bhbl_bc_mass_fg)
                first_time = time_floor_spm[mask][0]
                last_time = time_floor_spm[mask][-1]
                
                time_bin_edges = np.arange(first_time, last_time + time_res, time_res)
                time_bin_centers = (time_bin_edges[:-1] + time_bin_edges[1:]) / 2
                num_bins_time = len(time_bin_centers)
                
                samp_vol_ea_time_bin_cm3_std = integrate_samp_vol_1hz_bins(time_bin_edges, hk_time_spm, hk_samp_vol_cc_std)                              
                
                # Count how many particles in each time bin
                time_bin_indices_unclipped = np.digitize(time_spm_utc[mask], time_bin_edges) - 1
                time_bin_indices = np.clip(time_bin_indices_unclipped, 0, num_bins_time - 1)

                n_bhbl_per_time_bin_not_scaled = np.bincount(time_bin_indices, minlength=num_bins_time)
                n_bhbl_per_time_bin_scaled = np.bincount(time_bin_indices, weights=count_scale[mask], minlength=num_bins_time)
                
                mass_bhbl_per_time_bin_not_scaled = np.bincount(time_bin_indices, weights=bhbl_bc_mass_fg[mask], minlength=num_bins_time)
                mass_bhbl_per_time_bin_scaled = np.bincount(time_bin_indices, weights=scaled_mass[mask], minlength=num_bins_time)
                
                # Calculate concentrations
                n_conc_bhbl_not_scaled_cm3 = n_bhbl_per_time_bin_not_scaled/samp_vol_ea_time_bin_cm3_std
                n_conc_bhbl_scaled_cm3 = n_bhbl_per_time_bin_scaled/samp_vol_ea_time_bin_cm3_std
                
                mass_conc_bhbl_not_scaled_ngm3 = mass_bhbl_per_time_bin_not_scaled/samp_vol_ea_time_bin_cm3_std
                mass_conc_bhbl_scaled_ngm3 = mass_bhbl_per_time_bin_scaled/samp_vol_ea_time_bin_cm3_std
                
                n_ratio_1hz = np.divide(
                    n_conc_bhbl_not_scaled_cm3,
                    n_conc_bhbl_scaled_cm3,
                    out=np.full_like(n_conc_bhbl_not_scaled_cm3, np.nan),
                    where=n_conc_bhbl_scaled_cm3 != 0
                )
                mass_ratio_1hz = np.divide(
                    mass_conc_bhbl_not_scaled_ngm3,
                    mass_conc_bhbl_scaled_ngm3,
                    out=np.full_like(mass_conc_bhbl_not_scaled_ngm3, np.nan),
                    where=mass_conc_bhbl_scaled_ngm3 != 0
                )
                
                arrays_to_add = {
                    f'bhbl_time_bin_edges_{time_res}s_td': time_bin_edges,
                    f'bhbl_time_bin_centers_{time_res}s_td': time_bin_centers,
                    f'hk_vol_per_{time_res}_cm3_std_td': samp_vol_ea_time_bin_cm3_std,
                    f'bhbl_n_per_{time_res}s_not_scaled_td': n_bhbl_per_time_bin_not_scaled,
                    f'bhbl_n_per_{time_res}s_scaled_td': n_bhbl_per_time_bin_scaled,
                    f'bhbl_mass_per_{time_res}s_not_scaled_td': mass_bhbl_per_time_bin_not_scaled,
                    f'bhbl_mass_per_{time_res}s_scaled_td': mass_bhbl_per_time_bin_scaled,
                    f'bhbl_n_conc_per_{time_res}s_not_scaled_cm3_td': n_conc_bhbl_not_scaled_cm3,
                    f'bhbl_n_conc_per_{time_res}s_scaled_cm3_td': n_conc_bhbl_scaled_cm3,
                    f'bhbl_mass_conc_per_{time_res}s_not_scaled_ngm3_td': mass_conc_bhbl_not_scaled_ngm3,
                    f'bhbl_mass_conc_per_{time_res}s_scaled_ngm3_td': mass_conc_bhbl_scaled_ngm3,
                    f'bhbl_n_ratio_{time_res}s_not_scaled_scaled_td': n_ratio_1hz,
                    f'bhbl_mass_ratio_not_{time_res}s_scaled_scaled_td': mass_ratio_1hz
                    }
                
                parent_group_str = f'SizeMassDist_{time_res}s_Resolution_Time_Delay_2'
                
                if rewrite_size_group:
                    # If the group already exists, delete it cleanly
                    if parent_group_str in hdf:
                        del hdf[parent_group_str]
                        print(f"🔄 Removed existing group: {parent_group_str}")
                parent_group = hdf.require_group(parent_group_str) 
                
                for k, v in arrays_to_add.items():
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=parent_group_str)
                print(f"✅ Saved scaled mass and {time_res}s concentration data for: {os.path.basename(hdf_file)}")    
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def scaled_size_mass_raw_lognorm_distributions(hdf5_folder, hk_hdf_folder, 
                                 combined_channel_diam_ranges, n_bins = 100, 
                                 n_particles = 500, lognorm_diam_range=(20,600), 
                                 n_lognorm_bins=100):
    
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    
    for i, hdf_file in enumerate(hdf5_files):
        # if i != 1:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')        
        hk_hdf_file = distr.find_hk_file(hdf_file, hk_hdf_folder)
        with h5py.File(hk_hdf_file, 'r') as hdf:
            hk_time_spm = hdf['Time'][:]
            hk_samp_vol_cc_std = hdf['Sample_Vol_STD_cm3'][:]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                time_spm_utc = hdf['TimeWave'][:]                
                bhbl_det_eff_weight = hdf['bhbl_det_eff_weight'][:]
                bhbl_mass_fg = hdf['BHBL_BCmass_fg'][:]
                bhbl_diam_nm = hdf['BHBL_BCdiam_nm'][:]
                
                bhbl_scaled_mass = bhbl_mass_fg * bhbl_det_eff_weight
                                
                # Now I want to calculate scaled size and mass distributions.
                bin_edges, dlogDp, bin_centers = distr.compute_bin_edges(combined_channel_diam_ranges['bhbl'], n_bins)
                
                (
                    grouped_time_info,
                    grouped_N_per_row,
                    grouped_size_N_per_bin,
                    grouped_mass_fg_per_bin,
                    grouped_size_distr,
                    grouped_mass_distr,
                    grouped_lognorm_size_distr,
                    grouped_lognorm_mass_distr,
                    grouped_lognorm_size_Dg,
                    grouped_lognorm_mass_Dg,
                    grouped_lognorm_size_sigmag,
                    grouped_lognorm_mass_sigmag,
                    lognorm_bin_centers
                ) = compute_scaled_bc_distributions(
                    bhbl_diam_nm, bhbl_scaled_mass, bhbl_det_eff_weight, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std,
                    bin_edges, dlogDp, bin_centers, n_particles,
                    lognorm_diam_range=lognorm_diam_range,
                    n_lognorm_bins=n_lognorm_bins
                )
                
                arrays_to_add = {
                    f'bhbl_scaled_distr_Time_Start_N_{n_particles:0d}_SPM': grouped_time_info['Time_Start'],
                    f'bhbl_scaled_distr_Time_Stop_N_{n_particles:0d}_SPM': grouped_time_info['Time_Stop'],
                    'bhbl_scaled_BC_raw_bin_edges_nm': bin_edges,
                    'bhbl_scaled_BC_raw_bin_centers_nm': bin_centers,
                    f'bhbl_scaled_BC_N_{n_particles:0d}_per_row': grouped_N_per_row,
                    f'bhbl_scaled_BCsize_N_{n_particles:0d}_per_bin': grouped_size_N_per_bin,
                    f'bhbl_scaled_BCmass_fg_per_bin_N_{n_particles:0d}': grouped_mass_fg_per_bin,
                    f'bhbl_scaled_BCsize_distr_N_{n_particles:0d}_cm3': grouped_size_distr,
                    f'bhbl_scaled_BCmass_distr_N_{n_particles:0d}_ngm3': grouped_mass_distr,
                    f'bhbl_scaled_BCsize_lognorm_distr_N_{n_particles:0d}_cm3': grouped_lognorm_size_distr,
                    f'bhbl_scaled_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3': grouped_lognorm_mass_distr,
                    f'bhbl_scaled_BCsize_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_size_Dg,
                    f'bhbl_scaled_BCmass_lognorm_Dg_N_{n_particles:0d}': grouped_lognorm_mass_Dg,
                    f'bhbl_scaled_BCsize_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_size_sigmag,
                    f'bhbl_scaled_BCmass_lognorm_sigma_g_N_{n_particles:0d}': grouped_lognorm_mass_sigmag,
                    'bhbl_lognorm_bin_centers': lognorm_bin_centers
                    }                     
                        
                for k, v in arrays_to_add.items():
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=None)               
                print(f"✅ Saved bhbl scaled size and  mass distributions to:", hdf_file)
                    
                BC_proc.write_hdf5_dataset_send_hdf(hdf, 'Lognorm_bin_centers_nm', lognorm_bin_centers)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
                    
def compute_scaled_bc_distributions(diam, scaled_mass, det_eff_weight, time_spm_utc, hk_time_spm, hk_samp_vol_cc_std, 
                          bin_edges, dlogDp, bin_centers, n_particles, mask=None, lognorm_diam_range=(20,600),
                          n_lognorm_bins = 100):
    grouped_time_info = {'Time_Start': [], 'Time_Stop': []}
    grouped_N_per_row = []
    grouped_size_N_per_bin, grouped_mass_fg_per_bin = [], []
    grouped_size_distr, grouped_mass_distr = [], []
    grouped_lognorm_size_distr, grouped_lognorm_mass_distr = [], []
    grouped_lognorm_size_Dg, grouped_lognorm_mass_Dg = [], []
    grouped_lognorm_size_sigmag, grouped_lognorm_mass_sigmag = [], []
    
    if mask is None:
        mask = ~np.isnan(diam)
    indices_by_n_particles = distr.group_masked_particles(mask, n_particles=n_particles)

    for idx_group in indices_by_n_particles:                    
        group_time = time_spm_utc[idx_group]
        group_diam = diam[idx_group]
        group_weight = det_eff_weight[idx_group]

        time_start, time_stop = group_time.min(), group_time.max()
        
        try:
            group_vol = distr.integrate_sample_volume(time_start, time_stop, hk_time_spm, hk_samp_vol_cc_std)
        except Exception as e:
            print(f"⚠️ Failed calculating group vol: {e}")
            print(f"Time start: {time_start} to Time stop: {time_stop}")
            # pdb.set_trace() 
            group_vol = 0.0   # fallback to 0
        
        if group_vol == 0:
           #  print(f'Group volume is zero over {group_time[0]} to {group_time[-1]}.')
            # pdb.set_trace()
            grouped_time_info['Time_Start'].append(time_start)
            grouped_time_info['Time_Stop'].append(time_stop)
            grouped_N_per_row.append(np.nan)
            grouped_size_N_per_bin.append(np.full(len(bin_edges)-1, np.nan))
            grouped_mass_fg_per_bin.append(np.full(len(bin_edges)-1, np.nan))
            grouped_size_distr.append(np.full(len(bin_edges)-1, np.nan))
            grouped_mass_distr.append(np.full(len(bin_edges)-1, np.nan))
            grouped_lognorm_size_distr.append(np.full(n_lognorm_bins, np.nan))
            grouped_lognorm_mass_distr.append(np.full(n_lognorm_bins, np.nan))
            grouped_lognorm_size_Dg.append(np.nan)
            grouped_lognorm_mass_Dg.append(np.nan)
            grouped_lognorm_size_sigmag.append(np.nan)
            grouped_lognorm_mass_sigmag.append(np.nan)
            continue        

        # Bin diameters once
        bin_indices = np.digitize(group_diam, bin_edges) - 1
        valid = (bin_indices >= 0) & (bin_indices < len(bin_edges)-1)
        
        size_hist = np.bincount(bin_indices[valid], group_weight[valid], minlength=len(bin_edges)-1)
        D_g, sigma_g, lognorm_bin_centers, lognorm_dNdlogDp = distr.calc_Dg_sigmag_lognorm_distr(size_hist, bin_centers)
        lognorm_dNdlogDp = lognorm_dNdlogDp / group_vol
        size_hist_div_vol = size_hist / group_vol
        dNdlogDp = size_hist_div_vol / dlogDp
        
        grouped_N_per_row.append(np.sum(size_hist))
        grouped_size_N_per_bin.append(size_hist)
        grouped_size_distr.append(dNdlogDp)
        
        grouped_lognorm_size_distr.append(lognorm_dNdlogDp)
        grouped_lognorm_size_Dg.append(D_g)
        grouped_lognorm_size_sigmag.append(sigma_g)
        grouped_time_info['Time_Start'].append(time_start)
        grouped_time_info['Time_Stop'].append(time_stop)

        # mass distribution (if available)
        group_mass = scaled_mass[idx_group]
        
        mass_hist = np.bincount(bin_indices[valid], weights=group_mass[valid], minlength=len(bin_edges)-1)
        D_g, sigma_g, _, lognorm_dMdlogDp = distr.calc_Dg_sigmag_lognorm_distr(mass_hist, bin_centers)
        lognorm_dMdlogDp = lognorm_dMdlogDp / group_vol
        mass_hist_div_vol = mass_hist / group_vol  
        dMdlogDp_ngm3 = mass_hist_div_vol / dlogDp
        
        grouped_mass_fg_per_bin.append(mass_hist)
        grouped_mass_distr.append(dMdlogDp_ngm3)
        
        grouped_lognorm_mass_distr.append(lognorm_dMdlogDp)
        grouped_lognorm_mass_Dg.append(D_g)
        grouped_lognorm_mass_sigmag.append(sigma_g)
            
    if grouped_size_distr:
        grouped_N_per_row = np.stack(grouped_N_per_row)
        grouped_size_distr = np.stack(grouped_size_distr)
        grouped_size_N_per_bin = np.stack(grouped_size_N_per_bin)
        grouped_lognorm_size_distr = np.stack(grouped_lognorm_size_distr)
        grouped_lognorm_size_Dg = np.stack(grouped_lognorm_size_Dg)
        grouped_lognorm_size_sigmag = np.stack(grouped_lognorm_size_sigmag)
    else:
        grouped_N_per_row = np.empty((0, 0))
        grouped_size_distr = np.empty((0, len(bin_edges)-1))
        grouped_size_N_per_bin = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_size_distr = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_size_Dg = np.empty((0, 0))
        grouped_lognorm_size_sigmag = np.empty((0, 0))
        
    if grouped_mass_distr:
        grouped_mass_distr = np.stack(grouped_mass_distr)
        grouped_mass_fg_per_bin = np.stack(grouped_mass_fg_per_bin)
        grouped_lognorm_mass_distr = np.stack(grouped_lognorm_mass_distr)
        grouped_lognorm_mass_Dg = np.stack(grouped_lognorm_mass_Dg)
        grouped_lognorm_mass_sigmag = np.stack(grouped_lognorm_mass_sigmag)
    else:
        grouped_mass_distr = np.empty((0, len(bin_edges)-1))
        grouped_mass_fg_per_bin = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_mass_distr = np.empty((0, len(bin_edges)-1))
        grouped_lognorm_mass_Dg = np.empty((0, 0))
        grouped_lognorm_mass_sigmag = np.empty((0, 0))

    return (grouped_time_info, grouped_N_per_row,
            grouped_size_N_per_bin, grouped_mass_fg_per_bin, 
            grouped_size_distr, grouped_mass_distr, 
            grouped_lognorm_size_distr, grouped_lognorm_mass_distr, 
            grouped_lognorm_size_Dg, grouped_lognorm_mass_Dg, 
            grouped_lognorm_size_sigmag, grouped_lognorm_mass_sigmag, 
            lognorm_bin_centers)

def add_bhbl_scaled_size_mass_mode_to_hdf(hdf5_folder, n_particles,
                                   raw_diam_range = (65,525), 
                                   n_bins = 100, lognorm_diam_range=(20,600),
                                   sigma_smoothing=8, window_bins=69):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    bin_edges, dlogDp, raw_bin_centers = distr.compute_bin_edges(raw_diam_range, n_bins)
    
    for i, hdf_file in enumerate(hdf5_files):
        # if i != 1:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:                
                raw_size_distr = hdf[f'bhbl_scaled_BCsize_distr_N_{n_particles:0d}_cm3'][:]
                raw_mass_distr = hdf[f'bhbl_scaled_BCmass_distr_N_{n_particles:0d}_ngm3'][:]
                lognorm_size_distr = hdf[f'bhbl_scaled_BCsize_lognorm_distr_N_{n_particles:0d}_cm3'][:]
                lognorm_mass_distr = hdf[f'bhbl_scaled_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3'][:] 
                lognorm_bin_centers = hdf['Lognorm_bin_centers_nm'][:] 

                smoothed_raw_size_distr, raw_size_smoothed_max, raw_size_centroid = distr.centroid_raw_distr(raw_size_distr, raw_bin_centers, sigma_smoothing=sigma_smoothing, window_bins=window_bins)
                smoothed_raw_mass_distr, raw_mass_smoothed_max, raw_mass_centroid = distr.centroid_raw_distr(raw_mass_distr, raw_bin_centers, sigma_smoothing=sigma_smoothing, window_bins=window_bins)                                                 

                lognorm_size_mode_locs = np.argmax(lognorm_size_distr, axis=1)  # per row
                lognorm_mass_mode_locs = np.argmax(lognorm_mass_distr, axis=1)                
                
                lognorm_size_modes = lognorm_bin_centers[lognorm_size_mode_locs]
                lognorm_mass_modes = lognorm_bin_centers[lognorm_mass_mode_locs]                
                
                arrays_to_add = {
                    f"bhbl_scaled_size_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": smoothed_raw_size_distr,
                    f"bhbl_scaled_mass_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": smoothed_raw_mass_distr,
                    f"bhbl_scaled_size_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_size_smoothed_max,
                    f"bhbl_scaled_mass_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_mass_smoothed_max,
                    f"bhbl_scaled_size_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_size_centroid,
                    f"bhbl_scaled_mass_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}": raw_mass_centroid,
                    f"bhbl_scaled_lognorm_size_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}": lognorm_size_modes,
                    f"bhbl_scaled_lognorm_mass_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}": lognorm_mass_modes,
                    }
                
                for k, v in arrays_to_add.items():
                    BC_proc.write_hdf5_dataset_send_hdf(hdf, [k], [v], group_name=None)
                
                print("✅ Saved bhbl scaled raw and lognorm size and mass modes to:", hdf_file)
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}") 
            
def plot_raw_scaled_lognorm_size_mass_mode(hdf5_folder, png_save_folder, tkoff_land_info,
                                   n_particles,
                                   raw_diam_range = (65,525), 
                                   n_bins = 100, size_y_range=(65,525), mass_y_range=(65,525),
                                   lognorm_diam_range=(20,600), n_lognorm_bins=100,
                                   lognorm_size_y_range=(65,300), lognorm_mass_y_range=(65,525),
                                   sigma_smoothing=8, window_bins=69):
    hdf5_files = sorted(
        [os.path.join(hdf5_folder, f) for f in os.listdir(hdf5_folder) if f.endswith(".h5")]
        )
    total_files = len(hdf5_files)
    bin_edges, dlogDp, raw_bin_centers = distr.compute_bin_edges(raw_diam_range, n_bins)
    
    for i, hdf_file in enumerate(hdf5_files):
        # if i > 0:
        #     continue
        print(f'Processing {i+1}/{total_files} : {hdf_file}')
        filename = os.path.basename(hdf_file)
        date_str = filename[-11:-3]
        plot_info = {}
        plot_info['research_flight'] = False
        if date_str in tkoff_land_info['Date'].astype(str).values:
            plot_info['research_flight'] = True
            flight_row = tkoff_land_info['Date'].astype(str).values == date_str
            plot_info['tkoff_time'] = tkoff_land_info.loc[flight_row, 'Takeoff_Time_SPM'].iloc[0]
            plot_info['land_time'] = tkoff_land_info.loc[flight_row, 'Landing_Time_SPM'].iloc[0]
        
        try:
            with h5py.File(hdf_file, 'r+') as hdf:
                time_start = hdf[f'bhbl_distr_Time_Start_N_{n_particles:0d}_SPM'][:]
                time_stop = hdf[f'bhbl_distr_Time_Stop_N_{n_particles:0d}_SPM'][:]
                plot_info['bhbl_lognorm_bin_centers'] = hdf['Lognorm_bin_centers_nm'][:]
                time_edges = np.append(time_start, time_stop[-1])
                plot_info['time_centers'] = 0.5 * (time_edges[:-1] + time_edges[1:])
                
                plot_info['bhbl_size_distr'] = hdf[f'bhbl_BCsize_distr_N_{n_particles:0d}_cm3'][:]
                plot_info['bhbl_mass_distr'] = hdf[f'bhbl_BCmass_distr_N_{n_particles:0d}_ngm3'][:]
                plot_info['bhbl_smoothed_raw_size_distr'] = hdf[f'bhbl_size_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}'][:]
                plot_info['bhbl_smoothed_raw_mass_distr'] = hdf[f'bhbl_mass_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}'][:]
                plot_info['bhbl_lognorm_size_distr'] = hdf[f'bhbl_BCsize_lognorm_distr_N_{n_particles:0d}_cm3'][:]
                plot_info['bhbl_lognorm_mass_distr'] = hdf[f'bhbl_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3'][:] 
                
                plot_info['bhbl_raw_size_smoothed_max'] = hdf[f"bhbl_size_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_raw_mass_smoothed_max'] = hdf[f"bhbl_mass_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_raw_size_centroid'] = hdf[f"bhbl_size_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_raw_mass_centroid'] = hdf[f"bhbl_mass_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_lognorm_size_modes'] = hdf[f"bhbl_lognorm_size_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_lognorm_mass_modes'] = hdf[f"bhbl_lognorm_mass_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}"][:]
                
                plot_info['bhbl_scaled_size_distr'] = hdf[f'bhbl_scaled_BCsize_distr_N_{n_particles:0d}_cm3'][:]
                plot_info['bhbl_scaled_mass_distr'] = hdf[f'bhbl_scaled_BCmass_distr_N_{n_particles:0d}_ngm3'][:]
                plot_info['bhbl_scaled_smoothed_raw_size_distr'] = hdf[f'bhbl_scaled_size_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}'][:]
                plot_info['bhbl_scaled_smoothed_raw_mass_distr'] = hdf[f'bhbl_scaled_mass_smoothed_raw_distr_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}'][:]
                plot_info['bhbl_scaled_lognorm_size_distr'] = hdf[f'bhbl_scaled_BCsize_lognorm_distr_N_{n_particles:0d}_cm3'][:]
                plot_info['bhbl_scaled_lognorm_mass_distr'] = hdf[f'bhbl_scaled_BCmass_lognorm_distr_N_{n_particles:0d}_ngm3'][:] 
                
                plot_info['bhbl_scaled_raw_size_smoothed_max'] = hdf[f"bhbl_scaled_size_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_scaled_raw_mass_smoothed_max'] = hdf[f"bhbl_scaled_mass_smoothed_max_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_scaled_raw_size_centroid'] = hdf[f"bhbl_scaled_size_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_scaled_raw_mass_centroid'] = hdf[f"bhbl_scaled_mass_centroid_{raw_diam_range[0]}_{raw_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_scaled_lognorm_size_modes'] = hdf[f"bhbl_scaled_lognorm_size_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}"][:]
                plot_info['bhbl_scaled_lognorm_mass_modes'] = hdf[f"bhbl_scaled_lognorm_mass_modes_{lognorm_diam_range[0]}_{lognorm_diam_range[1]}_N_{n_particles:0d}"][:]
                                
                plot_info['bhbl_raw_bin_centers'] = raw_bin_centers
                plot_info['raw_size_y_range'] = size_y_range
                plot_info['raw_mass_y_range'] = mass_y_range
                plot_info['lognorm_size_y_range'] = lognorm_size_y_range
                plot_info['lognorm_mass_y_range'] = lognorm_size_y_range
                plot_info['bhbl_BC_N_per_row'] = hdf[f'bhbl_BC_N_{n_particles:0d}_per_row'][:]
                plot_scaled_size_mass_mode_time_series(png_save_folder, date_str, plot_info, n_particles)               
                
        except Exception as e:
            print(f"⚠️ Failed processing {hdf_file}: {e}")
            
def plot_scaled_size_mass_mode_time_series(
    png_save_folder, date_str, plot_info, n_particles, bc_density=1.8e-6):
    xlim_popup = (65, 525)
    
    time_centers = plot_info['time_centers']
    lognorm_bin_centers = plot_info['bhbl_lognorm_bin_centers']
    
    raw_size_distr = plot_info['bhbl_size_distr']
    raw_mass_distr = plot_info['bhbl_mass_distr'] 
    smoothed_raw_size_distr = plot_info['bhbl_smoothed_raw_size_distr']
    smoothed_raw_mass_distr = plot_info['bhbl_smoothed_raw_mass_distr']
    lognorm_size_distr = plot_info['bhbl_lognorm_size_distr']
    lognorm_mass_distr = plot_info['bhbl_lognorm_mass_distr']
    
    raw_size_smoothed_max = plot_info['bhbl_raw_size_smoothed_max']
    raw_mass_smoothed_max = plot_info['bhbl_raw_mass_smoothed_max'] 
    raw_size_centroid = plot_info['bhbl_raw_size_centroid']
    raw_mass_centroid = plot_info['bhbl_raw_mass_centroid']
    lognorm_size_modes = plot_info['bhbl_lognorm_size_modes']
    lognorm_mass_modes = plot_info['bhbl_lognorm_mass_modes'] 
    
    raw_scaled_size_distr = plot_info['bhbl_scaled_size_distr']
    raw_scaled_mass_distr = plot_info['bhbl_scaled_mass_distr'] 
    smoothed_scaled_raw_size_distr = plot_info['bhbl_scaled_smoothed_raw_size_distr']
    smoothed_scaled_raw_mass_distr = plot_info['bhbl_scaled_smoothed_raw_mass_distr']
    lognorm_scaled_size_distr = plot_info['bhbl_scaled_lognorm_size_distr']
    lognorm_scaled_mass_distr = plot_info['bhbl_scaled_lognorm_mass_distr']
    
    raw_scaled_size_smoothed_max = plot_info['bhbl_scaled_raw_size_smoothed_max']
    raw_scaled_mass_smoothed_max = plot_info['bhbl_scaled_raw_mass_smoothed_max'] 
    raw_scaled_size_centroid = plot_info['bhbl_scaled_raw_size_centroid']
    raw_scaled_mass_centroid = plot_info['bhbl_scaled_raw_mass_centroid']
    lognorm_scaled_size_modes = plot_info['bhbl_scaled_lognorm_size_modes']
    lognorm_scaled_mass_modes = plot_info['bhbl_scaled_lognorm_mass_modes']
    
    raw_bin_centers = plot_info['bhbl_raw_bin_centers']
    size_y_range = plot_info['raw_size_y_range']
    mass_y_range = plot_info['raw_mass_y_range']
    
    N_per_distr = plot_info['bhbl_BC_N_per_row']

    fs = 12
    fs2 = 14
    fig = plt.figure(figsize=(30, 20))
    fig.suptitle(f'{date_str} N = {n_particles:0d}', fontsize=14, fontweight='bold')
    png_filename = f'{date_str}_N_{n_particles:0d}_scld_size_mass_modes.png'
    os.makedirs(png_save_folder, exist_ok=True)
    png_output_path = os.path.join(png_save_folder, png_filename)
    gs = GridSpec(2, 1, figure=fig, left=0.05, right=0.95, wspace=0.5, hspace=0.5)
    
    ax = fig.add_subplot(gs[0,0])
    sc1 = ax.scatter(time_centers, raw_size_smoothed_max, color='red', marker='o', alpha=1, picker=True, label='raw smoothed max')
    sc2 = ax.scatter(time_centers, raw_size_centroid, color='blue', marker='o', alpha=1, picker=True, label='raw centroid')
    sc3 = ax.scatter(time_centers, lognorm_size_modes, color='black', marker='o', alpha=1, picker=True, label='lognorm')
    
    sc4 = ax.scatter(time_centers, raw_scaled_size_smoothed_max, color='red', marker='^', alpha=1, picker=True, label='raw scaled smoothed max')
    sc5 = ax.scatter(time_centers, raw_scaled_size_centroid, color='blue', marker='^', alpha=1, picker=True, label='raw scaled centroid')
    sc6 = ax.scatter(time_centers, lognorm_scaled_size_modes, color='black', marker='^', alpha=1, picker=True, label='scaled lognorm')    
    
    if plot_info['research_flight']:
        ax.axvline(plot_info['tkoff_time'], linestyle='--', color='black')
        ax.axvline(plot_info['land_time'], linestyle='--', color='black')
    
    ax.text(0.05, 0.95, f"bhbl size modes\nN = {N_per_distr[0]:.0f}", transform=ax.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    ax.set_ylim(size_y_range)
    ax.set_ylabel('D$_p$ (nm)')
    ax.set_xlabel('Time')
    ax.legend()
    # Add secondary y-axis for BC mass
    secax = ax.secondary_yaxis(
        "right", 
        functions=(lambda d: distr.bc_diam_to_mass(d, bc_density), 
                   lambda m: distr.bc_mass_to_diam(m, bc_density))
    )
    secax.set_ylabel("BC mass (fg)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(distr.seconds_to_hhmm))
    
    ax2 = fig.add_subplot(gs[1,0])
    sc7 = ax2.scatter(time_centers, raw_mass_smoothed_max, color='red', marker='o', alpha=1, picker=True, label='raw smoothed max')
    sc8 = ax2.scatter(time_centers, raw_mass_centroid, color='blue', marker='o', alpha=1, picker=True, label='raw centroid')
    sc9 = ax2.scatter(time_centers, lognorm_mass_modes, color='black', marker='o', alpha=1, picker=True, label='lognorm')
    
    sc10 = ax2.scatter(time_centers, raw_scaled_mass_smoothed_max, color='red', marker='^', alpha=1, picker=True, label='raw scaled smoothed max')
    sc11 = ax2.scatter(time_centers, raw_scaled_mass_centroid, color='blue', marker='^', alpha=1, picker=True, label='raw scaled centroid')
    sc12 = ax2.scatter(time_centers, lognorm_scaled_mass_modes, color='black', marker='^', alpha=1, picker=True, label='scaled lognorm')
    
    if plot_info['research_flight']:
        ax2.axvline(plot_info['tkoff_time'], linestyle='--', color='black')
        ax2.axvline(plot_info['land_time'], linestyle='--', color='black')
        
    ax2.text(0.05, 0.95, f"bhbl mass modes", transform=ax2.transAxes,
        fontsize=fs2, fontweight='bold', va='top', ha='left')
    ax2.set_ylim(mass_y_range)
    ax2.set_ylabel('D$_p$ (nm)')
    ax2.set_xlabel('Time')
    ax2.legend()
    # Add secondary y-axis for BC mass
    secax2 = ax2.secondary_yaxis(
        "right", 
        functions=(lambda d: distr.bc_diam_to_mass(d, bc_density), 
                   lambda m: distr.bc_mass_to_diam(m, bc_density))
    )
    secax2.set_ylabel("BC mass (fg)")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(distr.seconds_to_hhmm))
    
    # Event handler
    def on_pick(event):
        print('Click detected!')
        artist = event.artist
        ind = event.ind[0]  # index of clicked point
        t = time_centers[ind]
        
        # Decide which distribution to plot based on which scatter was clicked
        if artist in [sc1, sc2, sc3, sc4, sc5, sc6, sc7, sc8, sc9, sc10, sc11, sc12]:  # raw
            event_raw_size_distr = raw_size_distr[ind, :]
            event_raw_mass_distr = raw_mass_distr[ind, :]
            
            event_smoothed_raw_size_distr = smoothed_raw_size_distr[ind, :]
            event_smoothed_raw_mass_distr = smoothed_raw_mass_distr[ind, :]
            
            raw_size_smoothed_max_val = raw_size_smoothed_max[ind]
            raw_mass_smoothed_max_val = raw_mass_smoothed_max[ind]
            
            raw_size_centroid_val = raw_size_centroid[ind]
            raw_mass_centroid_val = raw_mass_centroid[ind]

            event_lognorm_size_distr = lognorm_size_distr[ind, :]
            event_lognorm_mass_distr = lognorm_mass_distr[ind, :]
            lognorm_size_mode_val = lognorm_size_modes[ind]
            lognorm_mass_mode_val = lognorm_mass_modes[ind]
            
            event_raw_scaled_size_distr = raw_scaled_size_distr[ind, :]
            event_raw_scaled_mass_distr = raw_scaled_mass_distr[ind, :]
            
            event_smoothed_scaled_raw_size_distr = smoothed_scaled_raw_size_distr[ind, :]
            event_smoothed_scaled_raw_mass_distr = smoothed_scaled_raw_mass_distr[ind, :]
            
            raw_scaled_size_smoothed_max_val = raw_scaled_size_smoothed_max[ind]
            raw_scaled_mass_smoothed_max_val = raw_scaled_mass_smoothed_max[ind]
            
            raw_scaled_size_centroid_val = raw_scaled_size_centroid[ind]
            raw_scaled_mass_centroid_val = raw_scaled_mass_centroid[ind]

            event_lognorm_scaled_size_distr = lognorm_scaled_size_distr[ind, :]
            event_lognorm_scaled_mass_distr = lognorm_scaled_mass_distr[ind, :]
            lognorm_scaled_size_mode_val = lognorm_scaled_size_modes[ind]
            lognorm_scaled_mass_mode_val = lognorm_scaled_mass_modes[ind]
            
            N_per_distr_val = N_per_distr[ind]
            print('Successfully gathered all values. Moving on to plotting')
        else:
            return  # clicked something else
        
        fig2, axs = plt.subplots(2,2, figsize=(20,16))
        axs = axs.flatten()
        
        distrs_to_plot = [event_raw_size_distr, event_lognorm_size_distr, event_raw_mass_distr, event_lognorm_mass_distr]
        modes_to_plot = [raw_size_smoothed_max_val, lognorm_size_mode_val, raw_mass_smoothed_max_val, lognorm_mass_mode_val]
        labels = ['Raw size smoothed max:', 'Lognorm size mode:', 'Raw mass smoothed max:', 'Lognorm mass mode:']        
        
        scaled_distrs_to_plot = [event_raw_scaled_size_distr, event_lognorm_scaled_size_distr, event_raw_scaled_mass_distr, event_lognorm_scaled_mass_distr]
        scaled_modes_to_plot = [raw_scaled_size_smoothed_max_val, lognorm_scaled_size_mode_val, raw_scaled_mass_smoothed_max_val, lognorm_scaled_mass_mode_val]
        scaled_labels = ['Raw scaled size smoothed max:', 'Lognorm scaled size mode:', 'Raw scaled mass smoothed max:', 'Lognorm scaled mass mode:']
        
        for i, (ax, raw_distr, scaled_distr, mode, scaled_mode, label, scaled_label) in enumerate(zip(axs, distrs_to_plot, scaled_distrs_to_plot, modes_to_plot, scaled_modes_to_plot, labels, scaled_labels)):
            if i % 2 == 0:
                x_vals = raw_bin_centers
            elif i % 2 == 1:
                x_vals = lognorm_bin_centers
                
            if i < 2:
                ylabel = "dN/dlogDp (cm$^{-3}$)"
                title = f"Size distribution at t={distr.seconds_to_hhmm_single(t)}"
            elif i > 1:
                ylabel = "dM/dlogDp (ng m$^{-3}$)"
                title = f"Mass distribution at t={distr.seconds_to_hhmm_single(t)}"
                
            ax.plot(x_vals, raw_distr, marker='o', markerfacecolor='blue', label='raw distr')
            ax.plot(x_vals, scaled_distr, marker='^', markerfacecolor='black', label='scaled distr')
            
            if i == 0:
                ax.axvline(raw_size_centroid_val, linestyle='--', color='blue', label='raw centroid')
                ax.plot(x_vals, event_smoothed_raw_size_distr, markerfacecolor='green', marker="o", label='smoothed raw')
                ax.text(0.95, 0.9, f"Centroid: {raw_size_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
                
                ax.axvline(raw_scaled_size_centroid_val, linestyle='--', color='orange', label='scaled centroid')
                ax.plot(x_vals, event_smoothed_scaled_raw_size_distr, markerfacecolor='grey', marker="^", label='smoothed scaled')
                ax.text(0.95, 0.83, f"Scaled Centroid: {raw_scaled_size_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
            if i == 2:
                ax.axvline(raw_mass_centroid_val, linestyle='--', color='blue', label='raw centroid')
                ax.plot(x_vals, event_smoothed_raw_mass_distr, markerfacecolor='green', marker="o", label='smoothed raw')
                ax.text(0.95, 0.9, f"Centroid: {raw_mass_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
                
                ax.axvline(raw_scaled_mass_centroid_val, linestyle='--', color='orange', label='scaled centroid')
                ax.plot(x_vals, event_smoothed_scaled_raw_mass_distr, markerfacecolor='grey', marker="^", label='smoothed scaled')
                ax.text(0.95, 0.83, f"Scaled Centroid: {raw_scaled_mass_centroid_val:.2f} nm", transform=ax.transAxes,
                    fontsize=fs, fontweight='bold', va='top', ha='right')
            
            ax.axvline(mode, linestyle='--', color='green', label=label)
            ax.axvline(scaled_mode, linestyle='--', color='black', label=scaled_label)
            ax.set_xscale('log')
            ax.set_xlim(xlim_popup)
            ax.set_xlabel("D$_p$ (nm)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.text(0.95, 0.75, f"N = {N_per_distr_val}\n{label} {mode:.2f} nm\n{scaled_label} {scaled_mode:.2f} nm", transform=ax.transAxes,
                fontsize=fs, fontweight='bold', va='top', ha='right')
            ax.legend(loc='center right')
    
        plt.tight_layout()
        plt.show()

    fig.canvas.mpl_connect("pick_event", on_pick)        
    
    print(f'Now saving figure for {date_str}')
    plt.savefig(png_output_path,dpi=300)
    plt.show()
    
# %% Need to write a quick code that refurbishes 20240530 with PkPos_ch4

# hdf_file = r"D:\ARCSIX\Data\HDF Files\combined_sp2b_20240530.h5"

# if hdf_file is not None:
#     with h5py.File(hdf_file, 'r+') as hdf:
#         pkpos_ch0 = hdf['PkPos_ch0'][:]
#         hdf.create_dataset('PkPos_ch4', data=pkpos_ch0)
        
# %%

    