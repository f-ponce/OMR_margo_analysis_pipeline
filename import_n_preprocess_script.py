import os
import sys
import pickle
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import import_functions as import_funcs
import preprocess_functions as preprocess_funcs
import filter_n_interpolate_functions as filt_funcs
import plot_raw_functions as plotraw_funcs

plt.rcParams["font.family"] = "Arial"

#############################################################################################################

#experiment info
exp = 'HTWA2_041425'
dataDir = '/Users/fponce/Documents/neonic_prelim/HTWA2_041425/raw_data/'
output_dataDir = '/Users/fponce/Documents/neonic_prelim/HTWA2_041425/data_pickles'
output_dataDir_plots = '/Users/fponce/Documents/neonic_prelim/HTWA2_041425/raw_data_plots'
#############################################################################################################

all_files = (import_funcs.list_hdf5_files(dataDir))
all_files.sort()

for file in range(len(all_files)):
    print(file, all_files[file])

#############################################################################################################

all_conc = [0, 0, 16, 16, 0, 0, 0, 16, 16, 0, 0, 1000, 251.1, 251.1, 0, 251.1, 251.1, 251.1, 251.1, 0, 0, 0, 0, 0, 16, 16, 0, 0, 16, 0, 0]

print(len(all_files), len(all_conc))
    
all_files_n_conc = []
for file in range(len(all_files)):
    file_n_conc = [all_files[file], all_conc[file]]
    all_files_n_conc.append(file_n_conc)

for file in range(len(all_files_n_conc)):
    print(all_files_n_conc[file])
    
#############################################################################################################
# #print length of imported files
# for i in range(len(all_files)):
#     hdf5_file_path = os.path.join(dataDir, all_files[i])
#     centroid = import_funcs.import_hdf5_dataset(hdf5_file_path, 'centroid')  # shape (48, 2, 215666)
#     print(hdf5_file_path)
#     print(np.shape(centroid))
# #############################################################################################################
## iterate over all files, and plot all raw data

for i in range(len(all_files)):
    hdf5_file_path = dataDir + str(all_files[i])
    centroid = import_funcs.import_hdf5_dataset(hdf5_file_path, 'centroid')  # shape (48, 2, 215666)
    centroid_rotated = preprocess_funcs.rotate_matrix_data(centroid)
    centroid_zeroed = preprocess_funcs.zero_centroid_data(centroid_rotated)
    print(np.shape(centroid_zeroed))
    file_name = os.path.basename(hdf5_file_path)
    plotraw_funcs.plot_allrawdata(centroid_zeroed, file_name, all_conc[i], output_dataDir_plots)
    print('-----------------------------------------')
#############################################################################################################

def preprocess_file(hdf5_file_path):
    # Load data
    centroid_raw = import_funcs.import_hdf5_dataset(hdf5_file_path, 'centroid')  # shape: (48, 2, nFrames)
    centroid_rotated = preprocess_funcs.rotate_matrix_data(centroid_raw)
    centroid_zeroed = preprocess_funcs.zero_centroid_data(centroid_rotated)

    time_raw = import_funcs.import_hdf5_dataset(hdf5_file_path, 'time')[0]
    time_abs = np.cumsum(time_raw)  # absolute time
    
    orientation_raw = import_funcs.import_hdf5_dataset(hdf5_file_path, 'orientation')
    
    stim_info_constructed = preprocess_funcs.make_stim_info(hdf5_file_path)
    
    # Preallocate output array
    num_flies = 48
    num_frames = 216000
    centroid = np.full((num_flies, 2, num_frames), np.nan)  # shape (48, 2, 216000)
    stim_info = np.full((num_flies, num_frames), np.nan) # shape (48, 216000)
    orientation = np.full((num_flies, num_frames), np.nan) # shape (48, 216000)
    
    # Loop over every fly
    for fly in range(num_flies):
        s = 0

        x_raw = centroid_zeroed[fly, 0, :][s:]
        y_raw = centroid_zeroed[fly, 1, :][s:]
        t_raw = time_abs[s:]
        stim_info_raw = stim_info_constructed[fly, :][s:]
        orientation_raw_fly = orientation_raw[fly, :][s:]
        
        num_points = 216000
        t_eq_og = np.linspace(t_raw[0], t_raw[-1], num_points)
        
        #-------------------------------------------------------------------------------#
        
        # Map stim_info onto the uniform t_eq grid
        stim_info_eq = preprocess_funcs.map_stimulus_onto_teq(t_raw, stim_info_raw, t_eq_og)
        # Save output array
        stim_info[fly, :] = stim_info_eq
        
        #-------------------------------------------------------------------------------#
        
        # Find bouts where stim_info == 1
        starts_1, ends_1 = preprocess_funcs.find_continuous_bouts(stim_info_eq, target_value=1)

        # Find bouts where stim_info == 0
        starts_0, ends_0 = preprocess_funcs.find_continuous_bouts(stim_info_eq, target_value=0)

        # Find bouts where stim_info == -1
        starts_neg1, ends_neg1 = preprocess_funcs.find_continuous_bouts(stim_info_eq, target_value=-1)

        # -------------------------------------------------------------------
        # Preallocate cleaned arrays
        x_cleaned = np.full_like(t_eq_og, np.nan)
        y_cleaned = np.full_like(t_eq_og, np.nan)
        
        # Now loop over all bouts (1, 0, -1) and process separately (interpolating between start-end)
        bouts = [(starts_1, ends_1), (starts_0, ends_0), (starts_neg1, ends_neg1)]

        for starts, ends in bouts:
            for start, end in zip(starts, ends):
                idx = np.arange(start, end+1)

                # Time slice
                t_chunk = t_eq_og[idx]

                # Interpolate raw x/y/orientation onto t_chunk
                x_chunk = np.interp(t_chunk, t_raw, x_raw)
                y_chunk = np.interp(t_chunk, t_raw, y_raw)

                # Smooth with Savitzky-Golay x and y
                x_sg, y_sg = filt_funcs.clean_and_savgol_smooth(
                    t_chunk, x_chunk, y_chunk,
                    window_length=9,
                    polyorder=3,
                    glitch_distance_thresh=30,
                    min_chunk_length=3)
                # Check if valid data exists
                if np.all(np.isnan(x_sg)) or np.all(np.isnan(y_sg)):
                    # print(f"Fly {fly}: no valid smoothed data, filling with NaNs.")
                    # already pre-filled with NaNs -> do nothing
                    continue

                # Interpolate onto uniform time
                t_chunck_interp, x_chunk_interp, y_chunk_interp = filt_funcs.interpolate_valid_chunks(t_chunk, 
                                                                                           x_sg, 
                                                                                           y_sg, 
                                                                                num_points=len(t_chunk))

                x_cleaned[idx] = x_chunk_interp
                y_cleaned[idx] = y_chunk_interp
         
        t = t_eq_og - t_eq_og[0]
        # ---- Save output for this fly ----
        centroid[fly, 0, :] = x_cleaned
        centroid[fly, 1, :] = y_cleaned
    return centroid, stim_info, t

#############################################################################################################
#############################################################################################################

def main():
    assert len(all_files) == len(all_conc), "Mismatch number of files and conc"

    all_files_centroid = []
    all_files_stim_info = []

    # Loop over each file and process it
    for file in tqdm(all_files, total=len(all_files)):

        hdf5_file_path = os.path.join(dataDir, file)
        centroid, stim_info, t = preprocess_file(hdf5_file_path)
        all_files_centroid.append(centroid)
        all_files_stim_info.append(stim_info)

    with open(os.path.join(output_dataDir, f"{exp}_processed_data.pkl"), 'wb') as f:
        pickle.dump({
            'centroid': all_files_centroid,
            'stim_info': all_files_stim_info,
            'time': t,
            'filenames': all_files,
            'concentrations': all_conc,
            'exp': exp,
        }, f)

if __name__ == "__main__":
    main()
