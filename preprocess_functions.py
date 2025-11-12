import os
import sys
import datetime
import warnings
import time
import h5py
import numpy as np 

import import_functions as import_funcs

#data handling functions

def rotate_matrix_data(centroid):
    # Step 1: Build the original grid (8 rows × 6 columns)
    orig_grid = np.arange(48).reshape((8, 6))  # Row-major layout

    # Step 2: Rotate it 90° right to get rotated arena order
    rotated_grid = np.rot90(orig_grid, k=-1)   # Shape: (6, 8)
    rotated_order = rotated_grid.flatten()     # New index order

    # Step 3: Reorder centroid array
    centroid_rotated = centroid[rotated_order]
    return centroid_rotated

def zero_centroid_data(centroid_rotated):
    # Copy original shape
    centroid_zeroed = np.full_like(centroid_rotated, np.nan)

    for i in range(centroid_rotated.shape[0]):
        xs = centroid_rotated[i][0]
        ys = centroid_rotated[i][1]

        if not np.all(np.isnan(xs)) and not np.all(np.isnan(ys)):
            valid = ~np.isnan(xs) & ~np.isnan(ys)

            # Use visual center (range midpoint)
            x_center = (np.nanmax(xs[valid]) + np.nanmin(xs[valid])) / 2
            y_center = (np.nanmax(ys[valid]) + np.nanmin(ys[valid])) / 2

            centroid_zeroed[i][0] = xs - x_center
            centroid_zeroed[i][1] = ys - y_center
    return centroid_zeroed

def make_stim_info(hdf5_file_path):
    
    #hdf5_file_path = dataDir + str(all_files[i])
    
    stim_raw = import_funcs.import_hdf5_dataset(hdf5_file_path, 'StimStatus')
    stimstatus = rotate_matrix_data(stim_raw)
    
    texture_raw = import_funcs.import_hdf5_dataset(hdf5_file_path, 'Texture')
    texture = rotate_matrix_data(texture_raw)
    
    # Start with all zeros (same shape)
    stim_direction = np.zeros_like(stimstatus, dtype=int)
    
    # Where stim is ON
    on_mask = stimstatus == 1

    # Texture == 1 → CW → +1
    stim_direction[np.logical_and(on_mask, texture == 1)] = 1

    # Texture == 0 → CCW → -1
    stim_direction[np.logical_and(on_mask, texture == 0)] = -1   
    
    return stim_direction

def map_stimulus_onto_teq(t_raw, stim_info_raw, t_eq):
    """
    Map binary stimulus onto t_eq using NEAREST available t_raw sample.

    Preserves true ON/OFF transitions better.
    """
    t_raw = np.asarray(t_raw)
    stim_info_raw = np.asarray(stim_info_raw)
    t_eq = np.asarray(t_eq)

    # Use np.searchsorted but find nearest
    idx_right = np.searchsorted(t_raw, t_eq, side='right')
    idx_left = np.clip(idx_right - 1, 0, len(t_raw) - 1)

    idx_right = np.clip(idx_right, 0, len(t_raw) - 1)

    dist_left = np.abs(t_eq - t_raw[idx_left])
    dist_right = np.abs(t_eq - t_raw[idx_right])

    idx = np.where(dist_left <= dist_right, idx_left, idx_right)

    stim_info_eq = stim_info_raw[idx]

    return stim_info_eq

def find_continuous_bouts(signal, target_value):
    """
    Find continuous bouts where signal == target_value.
    
    Parameters:
    - signal: 1D array (e.g., stim_info_eq)
    - target_value: value to find bouts for (e.g., 1, 0, -1)
    
    Returns:
    - chunk_starts: list of start indices
    - chunk_ends: list of end indices
    """
    signal = np.asarray(signal)
    
    # Find indices where signal matches target_value
    target_idx = np.where(signal == target_value)[0]

    if len(target_idx) == 0:
        return [], []  # No bouts found

    # Find continuous chunks
    chunk_starts = [target_idx[0]]
    chunk_ends = []

    for i in range(1, len(target_idx)):
        if target_idx[i] != target_idx[i-1] + 1:
            chunk_ends.append(target_idx[i-1])
            chunk_starts.append(target_idx[i])
    chunk_ends.append(target_idx[-1])

    return chunk_starts, chunk_ends