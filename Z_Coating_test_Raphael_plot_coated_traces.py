# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 11:50:14 2025

@author: eedward5

Plot particle trace information just using Igor HDF5 files 
(when I save raw trace data, I can use this instead of having to use PySP2).
I usually need PySP2 to get me the split point, but this is for looking at our 
coating test and so the split point is not necessary, I really just want to see 
the particle traces and if we can see coatings or not.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import xarray as xr
import pandas as pd
import h5py
import V_Calculating_size_distributions_coating_thickness_from_IGOR_files as BC_proc
import tempfile
import glob
from datetime import datetime, timedelta
# %% Plotting functions
   
def plot_particle_trace_coating(plot_config,
                                  hdf5_folder_str = 'coating_hdf5_folder',
                                  raw_particle_trace_png_save_folder_str = 'coating_particle_trace_png_save_folder',
                                  cross_section_png_save_folder_str = 'coating_cross_section_png_save_folder',
                                    row_filter = None,
                                    type_row_filter = 'any_incand_scat',
                                    saturated_filtering = False,
                                    rows_to_plot = None,
                                    num_rows_to_plot = 1,                                           
                                    plot_all_channels = True,
                                    invert_SPLG = True,
                                    purely_scattering = False,
                                    specific_subfolder = None,
                                    
                                    plot_cross_section_info = False,
                                    shift_by = 'Unperturbed scat',
                                    method_str = 'method_4_str',
                                    
                                    leo_range=[0.01, 0.9],
                                    flexible_mu=False,
                                    flexible_B=False): 
    # Extract what I need from plot_config:
    hdf5_folder = plot_config[hdf5_folder_str]
    
    raw_particle_trace_png_save_folder = plot_config[raw_particle_trace_png_save_folder_str]
    
    igor_detector_info = plot_config['igor_detector_info']
    igor_varnames = plot_config['igor_varnames']

    channel_bit_vals = plot_config['channel_bit_vals']

    # incand_sum = 2 | 4 | 32 | 64  # Bitwise OR to combine the bit values
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    
    # Map RF to subfolder
    all_subfolders_sortedolders_sorted = sorted(os.listdir(hdf5_folder))  # Assumes consistent sort order
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # Files_01_08 150 nm core:
        def first_match(pattern):
            matches = glob.glob(pattern)
            
            if len(matches) > 1:
                # Keep only files that contain 'shortened'
                shortened_matches = [m for m in matches if 'shortened' in m]
                if shortened_matches:
                    matches = shortened_matches
            
            return matches[0] if matches else None
        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_SP2 = first_match(os.path.join(hdf5_subfolder_path, '*_SP2.h5*'))
            hdf5_filepath_PBP = first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        igor_grouped_ds = None
        print(f"SP2 file for {subfolder}: {hdf5_filepath_SP2}")
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
        
        try:
            igor_grouped_ds = coating_hdf5_to_xarray(hdf5_filepath_SP2, hdf5_filepath_PBP, subfolder, igor_detector_info, igor_varnames)
        except Exception as e:
            print(f"Could not load igor_grouped_ds for {subfolder}: {e}")
        
        if igor_grouped_ds is None:
            print(f"Skipping {subfolder} because required files are missing.")
            continue
        
        classifications_min_cut = igor_grouped_ds['Classification_MinCut_Spyd'][:]
        classifications_detect_cut = igor_grouped_ds['Classification_DetectCut_Spyd'][:] # includes more particles, lower cut off.
        
        classifications_min_cut_int = classifications_min_cut.astype(int)
        classifications_detect_cut_int = classifications_detect_cut.astype(int)
              
        for var_name, var in zip(
            ['classifications_min_cut', 'incand_sum', 'scat_sum'],
            [classifications_min_cut_int, incand_sum, scat_sum]
        ):
            print(f"{var_name}: type={type(var)}")
            if hasattr(var, 'dtype'):
                print(f"    dtype={var.dtype}")
            else:
                print(f"    value={var} (scalar)")
        
        passed_rows = ((classifications_min_cut_int & incand_sum) > 0) & ((classifications_min_cut_int & scat_sum) > 0)
            
        # Add filtering for saturated traces (SPHG, SPLG, SCHG, SCLG)
        if saturated_filtering:
            saturated_filter_channels = {'SPHG', 'SPLG', 'SCHG', 'SCLG'}
            for ch in row_filter:
                if ch in saturated_filter_channels and 'saturated' in igor_grouped_ds[ch]:
                    saturated_vals = igor_grouped_ds[ch]['saturated'][:]
                    passed_rows &= (saturated_vals != 1)
        
        # Get the indices of the True values in passed_rows
        valid_indices = np.flatnonzero(passed_rows)
        
        # Define max_valid_index based on the length of the dataset (ensure it does not exceed the dataset size)
        max_valid_index = len(classifications_min_cut_int) - 1
        
        # Filter valid indices to ensure none exceed max_valid_index
        valid_indices = valid_indices[valid_indices <= max_valid_index]
        
        if rows_to_plot is not None:
           # Use provided indices, but ensure they are in the list of valid indices
           rows_to_plot = np.array(rows_to_plot)
           random_n_rows = rows_to_plot[np.isin(rows_to_plot, valid_indices)]
           if len(random_n_rows) == 0:
               raise ValueError("None of the provided rows_to_plot are valid according to the filters.") 
        else:        
            # Ensure there are enough valid indices to randomly sample
            num_rows_to_plot = min(num_rows_to_plot, len(valid_indices))        
            # Now choose random indices from the valid indices
            random_n_rows = np.random.choice(valid_indices, size=num_rows_to_plot, replace=False)
        print(f'Going to plot row {random_n_rows} for {subfolder}')
        plot_coating_particle_trace_matplotlib(random_n_rows, subfolder, igor_grouped_ds, raw_particle_trace_png_save_folder, row_filter, type_row_filter, invert_SPLG = invert_SPLG)
        print('Finished plotting particle traces for all channels')    


def coating_hdf5_to_xarray(hdf5_filepath_SP2, hdf5_filepath_PBP, subfolder, detector_info, varnames):
    if not os.path.exists(hdf5_filepath_PBP):
        print(f"Skipping {subfolder}, missing {hdf5_filepath_PBP}.")
        raise FileNotFoundError(f"Missing {hdf5_filepath_PBP}")
    elif not os.path.exists(hdf5_filepath_SP2):
        print(f"Skipping {subfolder}, missing {hdf5_filepath_SP2}.")
        raise FileNotFoundError(f"Missing {hdf5_filepath_SP2}")
    
    grouped_out = {}
    with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
        # print("Top-level keys in HDF file:", list(hdf.keys()))
        # Want to get classification values.
        try:
            classification_min_cut = hdf['Classification'][:]
            classification_detect_cut = hdf['ClassificationByMinCut'][:]
        except Exception as e:
            print(f'Could not load classification information for {subfolder}: {e}')
        
        for detector_type, channel_names in detector_info.items():
            for channel in channel_names:
                out = {}
                for varname in varnames[detector_type]:
                    key = f'{channel}_{varname}'
                    if key in hdf:
                        data = hdf[key][:]
                        out[varname] = xr.DataArray(data, dims=["index"])
                    else:
                        print(f"Warning: '{key}' not found in file.")
                        continue
                grouped_out[channel] = xr.Dataset(out)
                
    with h5py.File(hdf5_filepath_SP2, 'r') as hdf:
        for detector_type, channel_names in detector_info.items():
            for channel in channel_names:
                key = f'{channel}_data'
                if key in hdf:
                    trace_data = hdf[key][:]
                else:
                    print(f"Warning: '{key}' not found in file.")
                    continue
                grouped_out[channel]['PartTrace'] = xr.DataArray(trace_data, dims=["index", "time_step"])

        grouped_out['Classification_MinCut_Spyd'] = xr.DataArray(classification_min_cut, dims=["index"])
        grouped_out['Classification_DetectCut_Spyd'] = xr.DataArray(classification_detect_cut, dims=["index"])
        print("Done reading HDF file")

    return grouped_out

def plot_coating_particle_trace_matplotlib(rows, subfolder, igor_grouped_ds, png_save_folder, row_filter=None, type_row_filter=None, invert_SPLG = True):
    #  Plot particle traces and label where Igor is putting:
        # The offset, peak start and end, peak position, peak height, Pk FWHM
        # For the split detector, I want to plot where igor is putting the negative peak, split center (where it crosses x axis), positive peak
    
    # Make sure the directory exists before saving
    if type_row_filter == 'exclusive':
        if isinstance(row_filter, list):
            row_filter_str = '_'.join(row_filter)
        else:
            row_filter_str = str(row_filter)
    elif type_row_filter == 'any_incand_scat':
        row_filter_str = 'Incandescence and Scattering'
    elif type_row_filter == 'concavity_pattern':
        row_filter_str = 'Concavity Pattern'
    
    output_dir = os.path.join(png_save_folder, f"Filtered by {row_filter_str}", subfolder)
    os.makedirs(output_dir, exist_ok=True)
    channel_order = [
        ['SCHG', 'SCLG'],
        ['BBHG', 'BBLG'],
        ['NBHG', 'NBLG'],
        ['SPLG', 'SPHG']
    ]   
    x_vals = np.linspace(0, 100, 100)
    box_alpha = 0.9
    text_color = 'black'
    text_x_1 = 0.01
    text_y = 0.98
    fs = 8
    
    for row in rows:
        fig, axes = plt.subplots(len(channel_order), 2, figsize=(20, 4 * len(channel_order)), constrained_layout=True)
        
        title = f'{subfolder}-Particle #{row}'

        fig.suptitle(title, fontsize=20, fontweight='bold')
        for i, row_channels in enumerate(channel_order):
            for j, ch in enumerate(row_channels):
                ax = axes[i, j]
                if ch not in igor_grouped_ds:
                    ax.text(0.5, 0.5, f"No data for {ch}", ha='center', va='center')
                    continue
                
                trace = igor_grouped_ds[ch]['PartTrace'][row].values
                if ch == 'SPLG' and invert_SPLG:
                    trace = -trace
                    
                ax.plot(x_vals, trace, color='black', label=f'{ch} Particle Trace')
                ax.set_title(ch)
                ax.set_xlabel('Time')
                ax.set_ylabel('Signal')
                
                # Add Igor and PySP2 lines (red)
                igor = igor_grouped_ds[ch]

                def safe_add(varname, color, style, label, vertical=False, offset_varname=None):
                    # Handle Igor
                    if varname in igor:
                        val = igor[varname][row].values.item()
                        if offset_varname and offset_varname in igor:
                            val += igor[offset_varname][row].values.item()
                        if vertical:
                            ax.axvline(x=val, color=color, linestyle=style, linewidth=2, alpha=0.5, label=f'Igor: {label}')
                        else:
                            ax.axhline(y=val, color=color, linestyle=style, linewidth=2, alpha=0.5, label=f'Igor: {label}')
                
                if ch in ['SCHG', 'SCLG']:
                    safe_add('FitOffset', 'red', 'solid', 'Offset')
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt', offset_varname='FitOffset')
                    safe_add('FitPeakPos', 'red', 'dotted', 'PeakPos', vertical=True)
                    # Add amplitude and fit position from PySP2
                    safe_add('FitAmpl','blue','solid','FitAmpl', offset_varname='FitOffset')
                    safe_add('FitPos','blue','dashed','FitPos', vertical=True)
                    
                    text_str_igor = "Igor:\n"
                    try:
                        text_str_igor += f"FitOffset: {igor['FitOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHt: {igor['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakPos: {igor['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakFWHM: {igor['FitPeakFWHM'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakStart: {igor['FitPeakStart'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakEnd: {igor['FitPeakEnd'][row].values.item():.2f}\n"
                        text_str_igor += f"FitSigAtIncand: {igor['FitSigAtIncand'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxB4IncPeakHt: {igor['MaxB4IncPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxB4IncPos: {igor['MaxB4IncPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfRise: {igor['FitPeakHalfRise'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfDecay: {igor['FitPeakHalfDecay'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxPeakHt: {igor['MaxPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"MaxPeakPos: {igor['MaxPos'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        text_str_igor += f"OptDiam: {igor['OptDiam'][row].values.item():.0f}\n"
                        
                    except:
                        pass
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))                    

                elif ch in ['BBHG', 'BBLG', 'NBHG']:
                    for name, style, orientation in zip(['FitOffset','FitPeakPos','FitPeakEnd', 
                                            'FitPeakHalfDecay', 'FitPeakHalfRise', 'FitPeakStart'], 
                                           ['solid', 'dashed', 'dotted', 'dashdot',
                                            'solid', 'dashed'],
                                           [False, True, True, True, True, True]):
                        safe_add(name, 'red', style, name, vertical=orientation)
                    # For BBHG/BBLG/NBHG
                    safe_add('FitPeakHt', 'red', 'dashed', 'PeakHt', offset_varname='FitOffset')

                    
                    text_str_igor = "Igor:\n"
                    try:
                        text_str_igor += f"FitOffset: {igor['FitOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHt: {igor['FitPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakPos: {igor['FitPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakStart: {igor['FitPeakStart'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakEnd: {igor['FitPeakEnd'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfRise: {igor['FitPeakHalfRise'][row].values.item():.2f}\n"
                        text_str_igor += f"FitPeakHalfDecay: {igor['FitPeakHalfDecay'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        text_str_igor += f"BCdiam: {igor['BCdiam'][row].values.item():.0f}\n"
                        
                    except:
                        pass    
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))

                elif ch in ['SPHG', 'SPLG']:
                    # Plot Igor-specific locations
                    for name, style, orientation in zip(['CentreSplitPos','FilteredSplitPos','FirstSplitPos','LastSplitPos',
                                            'NegPeakPos','PosPeakPos'],
                                           ['solid', 'dashed', 'dotted', 'dashdot',
                                            'solid', 'dashed'],
                                           [True, True, True, True, True, True]):
                        safe_add(name, 'red', style,name, vertical=orientation)
                    safe_add('NegPeakHt', 'red', 'solid', 'NegPeakHt', offset_varname='BasicOffset')
                    safe_add('PosPeakHt', 'red', 'dotted', 'PosPeakHt', offset_varname='BasicOffset')
                    # Plot PySP2-specific locations
                    for name, style, orientation in zip(['PeakPos','PeakSplitPos'],
                                                                 ['solid', 'dashed'],
                                                                 [True, True]):
                        safe_add(name, 'blue', style, name, vertical=orientation)
                    
                    safe_add('BasicOffset', 'red', 'solid', 'Offset')
                    safe_add('PeakHt', 'blue', 'solid', 'PeakHt', offset_varname='BasicOffset')
                    
                    text_str_igor = "Igor:\n"
                    try:
                        text_str_igor += f"BasicOffset: {igor['BasicOffset'][row].values.item():.2f}\n"
                        text_str_igor += f"NegPeakHt: {igor['NegPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"NegPeakPos: {igor['NegPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"PosPeakHt: {igor['PosPeakHt'][row].values.item():.2f}\n"
                        text_str_igor += f"PosPeakPos: {igor['PosPeakPos'][row].values.item():.2f}\n"
                        text_str_igor += f"CentreSplitPos: {igor['CentreSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FilteredSplitPos: {igor['FilteredSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"FirstSplitPos: {igor['FirstSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"LastSplitPos: {igor['LastSplitPos'][row].values.item():.2f}\n"
                        text_str_igor += f"Saturated: {igor['saturated'][row].values.item():.0f}\n"
                        
                    except:
                        pass
                    
                    ax.text(text_x_1, text_y, text_str_igor, color=text_color, fontsize=fs, ha='left', va='top', 
                            transform=ax.transAxes, clip_on=True,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=box_alpha, pad=1))
                    
                # Add legends
                ax.legend(loc='upper right', fontsize=fs, ncol=2)
                
        # Now need to add the third column, which is for the scattering cross section information.
        
        try:
            # Maximize in Spyder, but only doing this if plot type is 'automatic'
            manager = plt.get_current_fig_manager()
            manager.window.showMaximized()
        except AttributeError:
            pass
        # Save the figure as PNG with a filename based on the suptitle
        # png_filename = f"RF{rf:02d} {date_str}-Prtcl #{row}-Fltrd {row_filter_str}.png".replace(" ", "_").replace(":", "").replace("-", "_")  # Clean filename
        png_filename = f"Prtcl {row}.png" # Clean filename
        full_path = os.path.join(output_dir, png_filename)
        plt.savefig(full_path, dpi=300)
        plt.show()
        plt.close(fig)
        
def histogram_scatpkht_bcdiam(plot_config, hdf5_folder_str, coating_histogram_save_folder_str, specific_subfolder=None):
    hdf5_folder = plot_config[hdf5_folder_str]
    coating_histogram_save_folder = plot_config[coating_histogram_save_folder_str]
    incand_sum = 2 | 32
    scat_sum = 1 | 16
    
    vars_to_extract = ['SCHG_FitPeakHt','SCLG_FitPeakHt','BHBL_BCdiam','NBHG_BCdiam']
    
    subfolders = [specific_subfolder] if specific_subfolder else os.listdir(hdf5_folder)
    for subfolder in subfolders: # Files_01_08 150 nm core:
        def first_match(pattern):
            matches = glob.glob(pattern)
            return matches[0] if matches else None
        
        hdf5_subfolder_path = os.path.join(hdf5_folder, subfolder)
        if os.path.isdir(hdf5_subfolder_path):
            hdf5_filepath_PBP = first_match(os.path.join(hdf5_subfolder_path, '*_SP2_PBP*.h5'))
        
        print(f"PBP file for {subfolder}: {hdf5_filepath_PBP}")
        
        if not os.path.exists(hdf5_filepath_PBP):
            print(f"Skipping {subfolder}, missing {hdf5_filepath_PBP}.")
            raise FileNotFoundError(f"Missing {hdf5_filepath_PBP}")
            
        grouped_out = {}
        with h5py.File(hdf5_filepath_PBP, 'r') as hdf:
            grouped_out['Classification'] = hdf['Classification'][:]
            for var in vars_to_extract:
                grouped_out[var] = hdf[var][:]
        
        classifications_min_cut_int = grouped_out['Classification'].astype(int)     
        passed_rows = ((classifications_min_cut_int & incand_sum) > 0) & ((classifications_min_cut_int & scat_sum) > 0)
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 15), constrained_layout=True)
        
        title = f'Statistics - {subfolder}'
        filename = os.path.join(coating_histogram_save_folder, f'{subfolder}_scatpkht_bcdiam.png')
        fig.suptitle(title, fontsize=20, fontweight='bold')
        
        for var, ax in zip(vars_to_extract, axes.flatten()):
            valid_data = grouped_out[var][passed_rows]
            valid_data = valid_data[~np.isnan(valid_data)]
            
            counts, bin_edges = np.histogram(valid_data, bins=50)
            mode_bin_index = np.argmax(counts)
            mode_value = (bin_edges[mode_bin_index] + bin_edges[mode_bin_index + 1]) / 2

            
            ax.hist(valid_data, bins=50, color='skyblue',edgecolor='black')
            ax.set_title(f'{var}')
            ax.set_xlabel(f'{var}')
            ax.set_ylabel('Frequency')
            
            text_str = f'Mode: {mode_value:.2f}\nN passing criteria (plotted): {len(valid_data)}\nN triggers: {len(classifications_min_cut_int)}'
            
            ax.text(0.4,0.99,text_str,color='black',fontsize=20,ha='left',va='top',transform=ax.transAxes)
            
        plt.savefig(filename, dpi=300)
        plt.show()
        # plt.close(fig)
            
        
        
        
        