# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 11:41:37 2025

@author: eedward5

Per email from Shuka, I need to check two things:
    1. Plot SCHG vs SPHG peak height. Plot SCLG vs SPLG peak height too for each flight.
    2. Plot SCHG vs. BBHG and SCLG vs. BBLG for each flight.
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import h5py
from matplotlib.gridspec import GridSpec

def plot_scat_split_peak_height_bc_mass_relationships(plot_config, gain_type = 'HG', specific_subfolder = None):
    def compute_bin_edges(mask_name, x_var_name, y_var_name):
        all_x = []
        all_y = []
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
            rf_folder = str(subfolder)
            hdf5_subfolder_path = os.path.join(hdf5_folder, rf_folder)
            if not os.path.isdir(hdf5_subfolder_path):
                continue

            if j < 20:
                h5_filename = f"{rf_folder}x001_SP2_PBP.h5"
            else:
                h5_filename = f"{rf_folder}x001_SP2_PBP_shortened.h5"

            h5_path = os.path.join(hdf5_subfolder_path, h5_filename)
            if not os.path.exists(h5_path):
                print(f"Skipping RF{j:02d}, missing file.")
                continue

            with h5py.File(h5_path, 'r') as hdf:
                flight_mask = hdf['During_Flight_Flag'][:] == 1
                classifications = hdf['ClassificationMinCut_Spyd'][:]

                vars = {
                    'incand_mass_fg': hdf[incand_mass_str][:],
                    'incand_saturated': hdf[incand_sat_str][:],
                    'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                    'scat_pkht_pysp2': hdf[scat_pkht_pysp2_str][:],
                    'scat_saturated': hdf[scat_sat_str][:],
                    'splt_neg_pkht_igor': hdf[splt_neg_pkht_igor_str][:],
                    'splt_pos_pkht_igor': hdf[splt_pos_pkht_igor_str][:],
                    'splt_pkht_pysp2': hdf[splt_pkht_pysp2_str][:],
                    'splt_saturated': hdf[splt_sat_str][:],
                }

                vars['scat_mask'] = (
                    flight_mask &
                    ((classifications & incand_sum) == 0) &
                    ((classifications & scat_sum) > 0) &
                    (vars['scat_saturated'] == 0)
                )
                vars['split_mask'] = (
                    flight_mask &
                    (vars['splt_saturated'] == 0)
                )
                vars['scat_split_mask'] = vars['scat_mask'] & vars['split_mask']
                vars['incand_mask'] = (
                    flight_mask &
                    ((classifications & incand_sum) > 0) &
                    (vars['incand_saturated'] == 0)
                )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                    all_x.append(x)
                    all_y.append(y)
                except KeyError:
                    print(f"Missing variable: {x_var_name} or {y_var_name}")
                    continue
                
        if all_x and all_y:
            all_x = np.concatenate(all_x)
            all_y = np.concatenate(all_y)

            x_bins = np.linspace(np.nanpercentile(all_x, 1), np.nanpercentile(all_x, 99), num_bins)
            y_bins = np.linspace(np.nanpercentile(all_y, 1), np.nanpercentile(all_y, 99), num_bins)
            X, Y = np.meshgrid(x_bins, y_bins)
            return x_bins, y_bins, X, Y
        else:
            print(f"No valid data found for {x_var_name}, {y_var_name} using mask {mask_name}")
            return None, None, None, None
        
    hdf5_folder = plot_config['hdf5_folder']
    png_save_folder = plot_config['pdf_scat_split_bc_mass_relationships']
    
    os.makedirs(png_save_folder, exist_ok=True)
    
    fs = 20
    fs2 = 12
    vmin = 0
    vmax = 0.0005
    num_bins = 200
    
    incand_mass_str = f'BB{gain_type}_BCmass'
    incand_sat_str = f'BB{gain_type}_saturated'
    
    scat_pkht_igor_str = f'SC{gain_type}_FitPeakHt'
    scat_pkht_pysp2_str = f'SC{gain_type}_FitPeakHt_PySP2'
    scat_sat_str = f'SC{gain_type}_saturated'
    
    splt_neg_pkht_igor_str = f'SP{gain_type}_NegPeakHt'
    splt_pos_pkht_igor_str = f'SP{gain_type}_PosPeakHt'
    splt_pkht_pysp2_str = f'SP{gain_type}_FitPeakHt_PySP2'
    splt_sat_str = f'SP{gain_type}_saturated'
    
    scat_sum = 1 | 16
    incand_sum = 2 | 4 | 32 | 64
    
    # Define your 12 plot types
    relationships = [
        ('scat_pkht_igor', 'scat_pkht_pysp2', 'scat_mask'),
        ('splt_neg_pkht_igor', 'splt_pos_pkht_igor', 'split_mask'),
        ('splt_neg_pkht_igor', 'splt_pkht_pysp2', 'split_mask'),
        ('splt_pos_pkht_igor', 'splt_pkht_pysp2', 'split_mask'),
        ('incand_mass_fg', 'scat_pkht_igor', 'incand_mask'),
        ('incand_mass_fg', 'scat_pkht_pysp2', 'incand_mask'),
        ('scat_pkht_igor', 'splt_neg_pkht_igor', 'scat_split_mask'),
        ('scat_pkht_igor', 'splt_pos_pkht_igor', 'scat_split_mask'),
        ('scat_pkht_igor', 'splt_pkht_pysp2', 'scat_split_mask'),
        ('scat_pkht_pysp2', 'splt_neg_pkht_igor', 'scat_split_mask'),
        ('scat_pkht_pysp2', 'splt_pos_pkht_igor', 'scat_split_mask'),
        ('scat_pkht_pysp2', 'splt_pkht_pysp2', 'scat_split_mask'),
    ]
    
    for x_var_name, y_var_name, mask_name in relationships:
        print(f'\nPlotting {y_var_name} vs. {x_var_name} for mask: {mask_name}')

        fig = plt.figure(figsize=(20, 28))
        gs = GridSpec(5, 5, figure=fig, height_ratios=[1, 1, 1, 1, 0.1], hspace=0.5)

        color_mesh = None
        
        x_bins, y_bins, X, Y = compute_bin_edges(mask_name, x_var_name, y_var_name)
        if x_bins is None:
            continue  # skip this plot if no valid bin edges
        
        # Open hdf5 file and netcdf file
        for j, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
            rf_folder = str(subfolder)
            hdf5_subfolder_path = os.path.join(hdf5_folder, rf_folder)
            if not os.path.isdir(hdf5_subfolder_path):
                continue

            if j < 20:
                h5_filename = f"{rf_folder}x001_SP2_PBP.h5"
            else:
                h5_filename = f"{rf_folder}x001_SP2_PBP_shortened.h5"

            h5_path = os.path.join(hdf5_subfolder_path, h5_filename)
            if not os.path.exists(h5_path):
                print(f"Skipping RF{j:02d}, missing file.")
                continue

            with h5py.File(h5_path, 'r') as hdf:
                flight_mask = hdf['During_Flight_Flag'][:] == 1
                classifications = hdf['ClassificationMinCut_Spyd'][:]

                vars = {
                    'incand_mass_fg': hdf[incand_mass_str][:],
                    'incand_saturated': hdf[incand_sat_str][:],
                    'scat_pkht_igor': hdf[scat_pkht_igor_str][:],
                    'scat_pkht_pysp2': hdf[scat_pkht_pysp2_str][:],
                    'scat_saturated': hdf[scat_sat_str][:],
                    'splt_neg_pkht_igor': hdf[splt_neg_pkht_igor_str][:],
                    'splt_pos_pkht_igor': hdf[splt_pos_pkht_igor_str][:],
                    'splt_pkht_pysp2': hdf[splt_pkht_pysp2_str][:],
                    'splt_saturated': hdf[splt_sat_str][:],
                }

                vars['scat_mask'] = (
                    flight_mask &
                    ((classifications & incand_sum) == 0) &
                    ((classifications & scat_sum) > 0) &
                    (vars['scat_saturated'] == 0)
                )
                vars['split_mask'] = (
                    flight_mask &
                    (vars['splt_saturated'] == 0)
                )
                vars['scat_split_mask'] = vars['scat_mask'] & vars['split_mask']
                vars['incand_mask'] = (
                    flight_mask &
                    ((classifications & incand_sum) > 0) &
                    (vars['incand_saturated'] == 0)
                )
                
                try:
                    mask = vars[mask_name]
                    x = vars[x_var_name][mask]
                    y = vars[y_var_name][mask]
                except KeyError:
                    print(f"Missing variable: {x_var_name} or {y_var_name}")
                    continue
                
                with np.errstate(all='ignore'):
                    H, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins])
                H = H / np.sum(H) if np.sum(H) > 0 else H

                row = (j - 1) // 5
                col = (j - 1) % 5
                ax = fig.add_subplot(gs[row, col])
                mesh = ax.pcolormesh(X, Y, H.T, cmap='rainbow', shading='auto', vmin=vmin, vmax=vmax)
                ax.set_title(f'RF{j:02d} - N={len(x)}')

                if j == 20:
                    color_mesh = mesh
                    
        # Colorbar
        cbar_ax = fig.add_subplot(gs[4, 1:4])
        cbar = fig.colorbar(color_mesh, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Probability', fontsize=fs)
        cbar.ax.tick_params(labelsize=fs)  # or any fontsize you want

        fig.text(0.5, 0.15, x_var_name, ha='center', fontsize=fs, fontweight='bold')
        fig.text(0.04, 0.5, y_var_name, va='center', rotation='vertical', fontsize=fs, fontweight='bold')
        fig.suptitle(f'{y_var_name} vs. {x_var_name}', fontsize=fs2, fontweight='bold')

        png_filename = f"{y_var_name}_vs_{x_var_name}.png"
        png_filepath = os.path.join(png_save_folder, png_filename)
        plt.savefig(png_filepath, dpi=300)
        plt.close()
    