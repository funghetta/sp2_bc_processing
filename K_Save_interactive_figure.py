# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 09:37:12 2025

@author: eedward5

Code to save the time series I am making with the icing flag as a html figure so that others
can open it and interact with it.
"""

# I did not like how the HTML figure came out.
# import os
# import plotly.io as pio
# import plotly.tools as tls
# import matplotlib.pyplot as plt

# # Define the folder where you want to save the HTML file
# save_folder = r"C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Python\Figures\Time Series\QC QA SP2 Processing\Icing"  # Windows
# # save_folder = "/home/yourname/Documents/Figures"  # Linux/Mac

# # Ensure the folder exists
# os.makedirs(save_folder, exist_ok=True)

# # Convert your matplotlib figure to a Plotly figure
# fig = tls.mpl_to_plotly(plt.gcf())

# # Define full file path
# file_path = os.path.join(save_folder, "RF02_20240530.html")

# # Save the figure as an interactive HTML file
# pio.write_html(fig, file_path)

# print(f"HTML figure saved at: {file_path}")

import os
import pickle
import matplotlib.pyplot as plt
import mplcursors
from decimal import Decimal
from matplotlib.backend_bases import MouseEvent

def save_figure_with_annotations(fig, save_folder, file):
    # Ensure the folder exists
    os.makedirs(save_folder, exist_ok=True)
    
    # Save to pickle file
    file_path = os.path.join(save_folder, file)
    with open(file_path, "wb") as f:
        pickle.dump(fig, f)
    print(f"Figure saved to {file_path}")

# %%
# Here is how to open the figures

def reload_saved_pkl_file(load_folder, file):
    file_path = os.path.join(load_folder, file)
    with open(file_path, "rb") as f:
        fig = pickle.load(f)  # Directly load the figure
    
    print(f"Opening: {file}")
    
    # Store cursors for potential modifications
    cursors = {}
    
    # List to track existing annotations (annotations should still be in the figure)
    existing_annotations = []

    # Restore any existing annotations (those that were originally saved in the figure)
    for ax in fig.axes:
        for artist in ax.texts:
            existing_annotations.append(artist)
            artist.set_visible(True)  # Ensure annotations are visible
    
    # Function to remove an annotation on right-click
    def remove_annotation(event):
        """Removes a clicked annotation, including saved ones."""
        if isinstance(event, MouseEvent) and event.button == 3:  # Right-click
            for annotation in existing_annotations:
                bbox = annotation.get_window_extent(fig.canvas.get_renderer())
                if bbox.contains(event.x, event.y):  # Check if click is on the annotation
                    annotation.remove()  # Remove annotation
                    existing_annotations.remove(annotation)  # Remove from list
                    fig.canvas.draw_idle()  # Redraw the figure
                    return  # Exit after removing one annotation
    
    # Function to add an annotation on left-click
    def add_cursor(event):
        """Adds a new cursor where the user left-clicks."""
        if isinstance(event, MouseEvent) and event.button == 1:  # Left-click
            for ax in fig.axes:
                if ax.contains(event)[0]:  # Check if the click is inside the current axis
                    for line in ax.lines:
                        if line not in cursors:  # Only add a cursor if not already added
                            cursor = mplcursors.cursor(line, multiple=True, highlight=False, hover=False)
                            cursor.connect("add", lambda sel, lbl=line.get_label(): 
                                           sel.annotation.set_text(f"{lbl}\nx: {Decimal(sel.target[0]):.2f}\ny: {sel.target[1]:.2f}"))
                            # Add the annotation to existing_annotations list
                            cursor.connect("add", lambda sel: existing_annotations.append(sel.annotation))    
                            
                            cursor.connect("add", remove_annotation)  # Allow removal
                            cursors[line] = cursor  # Track the cursor
                fig.canvas.draw_idle()
    
    # Restore interactive cursors for existing lines
    for ax in fig.axes:  # Loop through all axes
        for line in ax.lines:  # Loop through all lines in each axis
            cursor = mplcursors.cursor(line, multiple=True, highlight=False, hover=False)
            cursor.connect("add", lambda sel, lbl=line.get_label(): 
                           sel.annotation.set_text(f"{lbl}\nx: {Decimal(sel.target[0]):.2f}\ny: {sel.target[1]:.2f}"))
            cursor.connect("add", remove_annotation)  # Attach right-click delete feature
            cursor.connect("add", lambda sel: existing_annotations.append(sel.annotation))  # Track new annotations
            cursors[line] = cursor  # Track cursor to prevent errors
            
    # Connect mouse events for adding cursors and removing saved ones
    fig.canvas.mpl_connect("button_press_event", add_cursor)
    
    # Show the interactive figure
    plt.show()
    
# %%
# Simple code to open the interactive figures so features like zoom can still be used
folder_path = r'C:\Users\eedward5\OneDrive - NASA\Documents\NPP\ARCSIX\Post Field Campaign\BC Project\Analysis\Merge Files\Merge Folders After AGU\DAQ System Pressure'

def simple_open_pkl_figure(load_folder, file):

    file_path = os.path.join(load_folder, file)
    with open(file_path, "rb") as f:
        fig = pickle.load(f)
    
    # Reconnect the figure to the current event loop
    fig.canvas.manager = plt.get_current_fig_manager()
    fig.canvas.figure = fig
    
    # Enable data tips interaction
    mplcursors.cursor(hover=False)
    
    plt.show()
    
# Code from 2/7/2025 to save the interactive plots as both pickle and PNG files.


def save_figure_png_pkl(fig, png_folder, pkl_folder):
    """
    Saves a Matplotlib figure as both a PNG and a pickle file using its suptitle as the filename.
    
    Parameters:
    - fig: Matplotlib figure object
    - png_folder: Path to the folder where PNG files should be saved
    - pkl_folder: Path to the folder where pickle files should be saved
    """

    # Ensure the folders exist
    os.makedirs(png_folder, exist_ok=True)
    os.makedirs(pkl_folder, exist_ok=True)

    # Extract the suptitle
    title_obj = fig._suptitle  # Suptitle is stored as a Text object
    title = title_obj.get_text() if title_obj else "untitled"

    # Sanitize filename (remove special characters)
    filename = "".join(c if c.isalnum() or c in " _-" else "_" for c in title).strip()

    # Define file paths
    png_path = os.path.join(png_folder, f"{filename}.png")
    pkl_path = os.path.join(pkl_folder, f"{filename}.pkl")

    # Save as PNG
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved as PNG: {png_path}")

    # Save as Pickle
    with open(pkl_path, "wb") as f:
        pickle.dump(fig, f)
    print(f"Figure saved as Pickle: {pkl_path}")


