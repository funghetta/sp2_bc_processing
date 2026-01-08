# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 15:20:44 2025

@author: eedward5

# In this function I will determine which variables are negative when I have negative sample volume.

# I will then print out how many total particles were detected at the second during which there was negative sample flow.

# Looking at that list will help me determine a criteria for interpolating over the negative values or just removing the negative values. 
"""

def count_particles_around_neg_flow(hdf5_folder):
    particles_during_neg_interval = []
    
    # Loop through all subfolders in root_folder
    for i, subfolder in enumerate(os.listdir(hdf5_folder), start=1):
        subfolder_path = os.path.join(hdf5_folder, subfolder) 
        
        # Check if it's a folder and the name is a date (e.g., "20240528")
        if os.path.isdir(subfolder_path) and subfolder.isdigit():
            
            # Need to get the following variables for this flight:
                # From the YYYYMMDDx001_SP2 folder:
                # TimeDate_SPM
                # SampleVolume
                
                
            # I need to     