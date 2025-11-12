import os
import sys
import pickle
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

import process_functions as process_funcs
import plot_basic_analysis_functions as plot_basic_funcs

plt.rcParams["font.family"] = "Arial"

#############################################################################################################
exp = 'HTWA2_041425'
pickle_Dir = '/Users/fponce/Documents/neonic_prelim/HTWA2_041425/data_pickles'
output_dataDir_plots = '/Users/fponce/Documents/neonic_prelim/HTWA2_041425/basic_data_plots'

# Load saved data
pickle_path = os.path.join(pickle_Dir, f"{exp}_processed_data.pkl")
with open(pickle_path, 'rb') as f:
    data = pickle.load(f)

all_files_centroid = data['centroid']
all_files_stim_info = data['stim_info']
#all_files_orientation = data['orientation']
all_files_filenames = data['filenames']
time_reg = data['time']
all_conc = data['concentrations']
num_flies = 48
print(len(all_files_centroid ))
#############################################################################################################
# plot the number of stimulations per file, per condition

# plot_basic_funcs.plot_stimulus_counts(all_files_centroid,
#                                     all_files_stim_info,
#                                     all_conc,
#                                     time_reg,
#                                     process_funcs,
#                                     output_dataDir_plots,
#                                     target_conc=None
#                                 )

#############################################################################################################
# plot the number of bouts that are 'ignored' in each file by the function used above to find the bouts
# they are ignored bc they have too many Nans, or bc they are too short

# plot_basic_funcs.plot_ignored_stimulus_counts(all_files_centroid,
#                                     all_files_stim_info,
#                                     all_conc,
#                                     time_reg,
#                                     process_funcs,
#                                     output_dataDir_plots,
#                                     target_conc=None
#                                 )

#############################################################################################################
# plot the distance traveled during each bout, generates a plot per file

# for file_idx in range(len(all_files_centroid)):

#     plot_basic_funcs.plot_stimulus_distance_by_fly(all_files_centroid,
#                                                     all_files_stim_info,
#                                                     all_conc,
#                                                     time_reg,
#                                                     process_funcs,
#                                                     output_dataDir_plots,
#                                                     file_idx=file_idx
#                                                 )

# looking at these plots, there are clearly some files where most flies don't walk, 
# so I'll do some filtering to ignore files if most flies weren't moving

#############################################################################################################

# get the ids of flies that received more than 25 stimulus (as a proxy of who walked)
all_valid_flies_ids = []
for file_idx in range(len(all_files_centroid)):

    conc = all_conc[file_idx]
    centroid_file = all_files_centroid[file_idx]
    stim_info_file = all_files_stim_info[file_idx]

    valid_flies_ids = process_funcs.get_flies_that_walked(centroid_file, stim_info_file, time_reg)

    all_valid_flies_ids.append(valid_flies_ids)

#############################################################################################################

# get the times when flies received stimulus
for file_idx in range(len(all_files_centroid)):

    valid_flies_ids_infile = all_valid_flies_ids[file_idx]

    raster_times_1 = [[] for _ in range(48)]
    raster_times_m1 = [[] for _ in range(48)]
    stim_times_perfile = []
    for fly in valid_flies_ids_infile:
        x_fly = centroid_file[fly, 0, :]
        y_fly = centroid_file[fly, 1, :]
        stim_fly = stim_info_file[fly, :]
        x_bouts, y_bouts, bout1_times = process_funcs.get_xy_per_bout(x_fly, y_fly, time_reg, stim_fly, 
                                                    stim_value=1, min_length=140, pre_frames=0)
        x_bouts, y_bouts, boutm1_times = process_funcs.get_xy_per_bout(x_fly, y_fly, time_reg, stim_fly, 
                                                    stim_value=-1, min_length=140, pre_frames=0)

        if len(bout1_times) > 0:
            flat = np.hstack(bout1_times)
            raster_times_1[fly] = flat
            stim_times_perfile.extend(flat)

        if len(boutm1_times) > 0:
            flat = np.hstack(boutm1_times)
            raster_times_m1[fly] = flat
            stim_times_perfile.extend(flat)

    stim_times_perfile = np.array(stim_times_perfile)
    valid_flies = all_valid_flies_ids[file_idx]
    plot_basic_funcs.plot_raster_stimulus_perfile(raster_times_1, raster_times_m1, stim_times_perfile,
                                  valid_flies, time_reg, output_dataDir_plots, file_idx=file_idx)
#############################################################################################################
# transform from px to mm

# for file_idx in [6]:#range(len(all_files_centroid)):
#     print(all_files_filenames[6])

#     centroid_file = all_files_centroid[file_idx]

#     for fly in [19]:

#         x_fly = centroid_file[fly, 0, :]
#         y_fly = centroid_file[fly, 1, :]
#         x_valid = x_fly[~np.isnan(x_fly)]
#         y_valid = y_fly[~np.isnan(y_fly)]

#         diam_x = x_valid.max() - x_valid.min()
#         diam_y = y_valid.max() - y_valid.min()
#         diam_px = max(diam_x, diam_y)
#         print(diam_px)

arena_diameter_mm = 27.5 # measured by me
arena_diameter_px = 78.7988 
px_to_mm = arena_diameter_mm / arena_diameter_px

#############################################################################################################

all_dists_bout1 = []
all_dists_boutm1 = []
for file_idx in range(len(all_files_centroid)):

    conc = all_conc[file_idx]
    centroid_file = all_files_centroid[file_idx]
    stim_info_file = all_files_stim_info[file_idx]

    valid_flies_ids_infile = all_valid_flies_ids[file_idx]
    
    dists_bout1_file = []
    dists_boutm1_file = []
    for fly in valid_flies_ids_infile:

        x_fly = centroid_file[fly, 0, :] * px_to_mm
        y_fly = centroid_file[fly, 1, :] * px_to_mm
        stim_fly = stim_info_file[fly, :]

        # Get distances for both stim types
        dists_bout1_fly, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=1
        )

        dists_boutm1_fly, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=-1
        )
        
        dists_bout1_file.append(dists_bout1_fly)
        dists_boutm1_file.append(dists_boutm1_fly)

    all_dists_bout1.append(dists_bout1_file)
    all_dists_boutm1.append(dists_boutm1_file)

#############################################################################################################
#############################################################################################################
#############################################################################################################

# --- Collect per-fly distances ---
fly_concs = []
fly_distances = []
fly_stims = []
fly_ids = []  # (file_idx, fly_id)

for file_idx in range(len(all_files_centroid)):
    conc = all_conc[file_idx]
    centroid_file = all_files_centroid[file_idx]
    stim_info_file = all_files_stim_info[file_idx]
    valid_flies_ids_infile = all_valid_flies_ids[file_idx]

    for fly in valid_flies_ids_infile:
        x_fly = centroid_file[fly, 0, :] * px_to_mm
        y_fly = centroid_file[fly, 1, :] * px_to_mm
        stim_fly = stim_info_file[fly, :]

        dists_bout1, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=1
        )
        dists_boutm1, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=-1
        )

        if len(dists_bout1) > 0: #and not np.isnan(np.mean(dists_bout1)):
            fly_concs.append(conc)
            fly_distances.append(np.nanmean(dists_bout1))
            fly_stims.append(1)
            fly_ids.append((file_idx, fly))

        if len(dists_boutm1) > 0: #and not np.isnan(np.mean(dists_boutm1)):
            fly_concs.append(conc)
            fly_distances.append(np.nanmean(dists_boutm1))
            fly_stims.append(-1)
            fly_ids.append((file_idx, fly))

# --- Prepare arrays ---
fly_concs = np.array(fly_concs)
fly_distances = np.array(fly_distances)
fly_stims = np.array(fly_stims)

unique_concs = sorted(set(fly_concs))
conc_to_x = {c: i for i, c in enumerate(unique_concs)}
x_positions = np.array([conc_to_x[c] for c in fly_concs])

def jitter(arr, scale=0.2):
    return arr + np.random.uniform(-scale, scale, size=len(arr))

# --- Count unique flies per concentration ---
unique_fly_ids = set()
fly_id_to_conc = {}

for i, fid in enumerate(fly_ids):
    if fid not in unique_fly_ids:
        unique_fly_ids.add(fid)
        fly_id_to_conc[fid] = fly_concs[i]
fly_count_per_conc = Counter(fly_id_to_conc.values())


# # --- Plot ---

# def plot_valuemetric_vs_conc():



# colors = {1: '#0570b0', -1: '#bd0026'}
# fig, ax = plt.subplots(figsize=(6, 3))

# # Scatter: all in gray
# ax.scatter(jitter(x_positions), fly_distances, color='gray', alpha=0.5, s=20)

# # Mean + CI in stim-specific color
# for stim in [1, -1]:
#     for conc_idx, conc in enumerate(unique_concs):
#         mask = (x_positions == conc_idx) & (fly_stims == stim)
#         ys = fly_distances[mask]
#         if len(ys) >= 2:
#             mean = np.mean(ys)
#             lo, hi = get_95_confidence_intervals_mean(ys[:, None])
#             ax.errorbar(conc_idx, mean,
#                         yerr=[[mean - lo[0]], [hi[0] - mean]],
#                         fmt='o', color=colors[stim], capsize=4, markersize=6,
#                         label=f'Stim = {stim}' if conc_idx == 0 else "")

# # # Add fly count under each tick, using dynamic y padding
# # y_min, y_max = ax.get_ylim()
# # text_y = y_min - 0.06 * (y_max - y_min)
# # for i, conc in enumerate(unique_concs):
# #     count = fly_count_per_conc[conc]
# #     ax.text(i, text_y, f"n={count}", ha='center', va='top', fontsize=9)

# # Labels and formatting
# ax.set_xticks(ticks=range(len(unique_concs)))
# ax.set_xticklabels(labels=unique_concs)
# ax.set_xlabel("Concentration (µM)", fontsize=15)
# ax.set_ylabel("Mean Distance per Fly (mm)", fontsize=15)
# ax.set_title("Distance Traveled during Stim", fontsize=15)
# #ax.legend()

# # Custom axis formatting
# simple_axformat(ax)

# plt.tight_layout()

# # Save figure
# filename = f"Bout_Distances_perConc.png"
# save_path = os.path.join(output_dataDir_plots, filename)
# plt.savefig(save_path, dpi=300, facecolor='white')
# plt.close(fig)

# #############################################################################################################
# ##ANGULAR VEL

# # --- Collect per-fly distances ---
# fly_concs = []
# fly_distances = []
# fly_stims = []
# fly_ids = []  # (file_idx, fly_id)

# for file_idx in range(len(all_files_centroid)):
#     conc = all_conc[file_idx]
#     centroid_file = all_files_centroid[file_idx]
#     stim_info_file = all_files_stim_info[file_idx]
#     valid_flies_ids_infile = all_valid_flies_ids[file_idx]

#     for fly in valid_flies_ids_infile:
#         x_fly = centroid_file[fly, 0, :] * px_to_mm
#         y_fly = centroid_file[fly, 1, :] * px_to_mm
#         stim_fly = stim_info_file[fly, :]

#         dists_bout1, _, _ = process_funcs.get_ang_vel_per_bout2(
#             x_fly, y_fly, time_reg, stim_fly, stim_value=1
#         )
#         dists_boutm1, _, _ = process_funcs.get_ang_vel_per_bout2(
#             x_fly, y_fly, time_reg, stim_fly, stim_value=-1
#         )

#         if len(dists_bout1) > 0 and not np.isnan(np.mean(dists_bout1)):
#             fly_concs.append(conc)
#             fly_distances.append(np.mean(dists_bout1))
#             fly_stims.append(1)
#             fly_ids.append((file_idx, fly))

#         if len(dists_boutm1) > 0 and not np.isnan(np.mean(dists_boutm1)):
#             fly_concs.append(conc)
#             fly_distances.append(np.mean(dists_boutm1))
#             fly_stims.append(-1)
#             fly_ids.append((file_idx, fly))

# # --- Prepare arrays ---
# fly_concs = np.array(fly_concs)
# fly_distances = np.array(fly_distances)
# fly_stims = np.array(fly_stims)

# unique_concs = sorted(set(fly_concs))
# conc_to_x = {c: i for i, c in enumerate(unique_concs)}
# x_positions = np.array([conc_to_x[c] for c in fly_concs])

# def jitter(arr, scale=0.2):
#     return arr + np.random.uniform(-scale, scale, size=len(arr))

# # --- Count unique flies per concentration ---
# fly_id_to_conc = {}
# for i, fid in enumerate(fly_ids):
#     if fid not in fly_id_to_conc:
#         fly_id_to_conc[fid] = fly_concs[i]

# fly_count_per_conc = Counter(fly_id_to_conc.values())

# # --- Plot ---
# fig, ax = plt.subplots(figsize=(6, 3))

# # Scatter: all in gray
# ax.scatter(jitter(x_positions), fly_distances,
#            color='gray', alpha=0.5, s=20, label='Individual Flies')

# # Mean + CI in stim-specific color
# colors = {1: 'dodgerblue', -1: 'crimson'}
# for stim in [1, -1]:
#     for conc_idx, conc in enumerate(unique_concs):
#         mask = (x_positions == conc_idx) & (fly_stims == stim)
#         ys = fly_distances[mask]
#         if len(ys) >= 2:
#             mean = np.mean(ys)
#             lo, hi = get_95_confidence_intervals_mean(ys[:, None])
#             ax.errorbar(conc_idx, mean,
#                         yerr=[[mean - lo[0]], [hi[0] - mean]],
#                         fmt='o', color=colors[stim], capsize=4, markersize=6,
#                         label=f'Stim = {stim}' if conc_idx == 0 else "")

# # # Add fly count under each tick, using dynamic y padding
# # y_min, y_max = ax.get_ylim()
# # text_y = y_min - 0.06 * (y_max - y_min)
# # for i, conc in enumerate(unique_concs):
# #     count = fly_count_per_conc[conc]
# #     ax.text(i, text_y, f"n={count}", ha='center', va='top', fontsize=9)

# # Labels and formatting
# ax.set_xticks(ticks=range(len(unique_concs)))
# ax.set_xticklabels(labels=unique_concs)
# ax.set_xlabel("Concentration (µM)", fontsize=15)
# ax.set_ylabel("Mean AngVel per Fly (deg/s)", fontsize=15)
# ax.set_title("AngVel during Stim", fontsize=15)
# #ax.legend()

# # Custom axis formatting
# simple_axformat(ax)

# plt.tight_layout()

# # Save figure
# filename = f"Bout_AngVel_perConc.png"
# save_path = os.path.join(output_dataDir_plots, filename)
# plt.savefig(save_path, dpi=300, facecolor='white')
# plt.close(fig)

# #############################################################################################################
# #############################################################################################################
# #############################################################################################################


# # --- Collect per-fly distances ---
# fly_concs = []
# fly_distances = []
# fly_stims = []
# fly_ids = []  # (file_idx, fly_id)

# for file_idx in range(len(all_files_centroid)):
#     conc = all_conc[file_idx]
#     centroid_file = all_files_centroid[file_idx]
#     stim_info_file = all_files_stim_info[file_idx]
#     valid_flies_ids_infile = all_valid_flies_ids[file_idx]

#     for fly in valid_flies_ids_infile:
#         x_fly = centroid_file[fly, 0, :] * px_to_mm
#         y_fly = centroid_file[fly, 1, :] * px_to_mm
#         stim_fly = stim_info_file[fly, :]

#         dists_bout1, _, _ = process_funcs.get_tortuosity_per_bout(
#             x_fly, y_fly, time_reg, stim_fly, stim_value=1
#         )
#         dists_boutm1, _, _ = process_funcs.get_tortuosity_per_bout(
#             x_fly, y_fly, time_reg, stim_fly, stim_value=-1
#         )

#         if len(dists_bout1) > 0 and not np.isnan(np.mean(dists_bout1)):
#             fly_concs.append(conc)
#             fly_distances.append(np.mean(dists_bout1))
#             fly_stims.append(1)
#             fly_ids.append((file_idx, fly))

#         if len(dists_boutm1) > 0 and not np.isnan(np.mean(dists_boutm1)):
#             fly_concs.append(conc)
#             fly_distances.append(np.mean(dists_boutm1))
#             fly_stims.append(-1)
#             fly_ids.append((file_idx, fly))

# # --- Prepare arrays ---
# fly_concs = np.array(fly_concs)
# fly_distances = np.array(fly_distances)
# fly_stims = np.array(fly_stims)

# unique_concs = sorted(set(fly_concs))
# conc_to_x = {c: i for i, c in enumerate(unique_concs)}
# x_positions = np.array([conc_to_x[c] for c in fly_concs])

# def jitter(arr, scale=0.2):
#     return arr + np.random.uniform(-scale, scale, size=len(arr))

# # --- Count unique flies per concentration ---
# fly_id_to_conc = {}
# for i, fid in enumerate(fly_ids):
#     if fid not in fly_id_to_conc:
#         fly_id_to_conc[fid] = fly_concs[i]

# fly_count_per_conc = Counter(fly_id_to_conc.values())

# # --- Plot ---
# fig, ax = plt.subplots(figsize=(6, 3))

# # Scatter: all in gray
# ax.scatter(jitter(x_positions), fly_distances,
#            color='gray', alpha=0.5, s=20, label='Individual Flies')

# # Mean + CI in stim-specific color
# colors = {1: 'dodgerblue', -1: 'crimson'}
# for stim in [1, -1]:
#     for conc_idx, conc in enumerate(unique_concs):
#         mask = (x_positions == conc_idx) & (fly_stims == stim)
#         ys = fly_distances[mask]
#         if len(ys) >= 2:
#             mean = np.mean(ys)
#             lo, hi = get_95_confidence_intervals_mean(ys[:, None])
#             ax.errorbar(conc_idx, mean,
#                         yerr=[[mean - lo[0]], [hi[0] - mean]],
#                         fmt='o', color=colors[stim], capsize=4, markersize=6,
#                         label=f'Stim = {stim}' if conc_idx == 0 else "")

# # # Add fly count under each tick, using dynamic y padding
# # y_min, y_max = ax.get_ylim()
# # text_y = y_min - 0.06 * (y_max - y_min)
# # for i, conc in enumerate(unique_concs):
# #     count = fly_count_per_conc[conc]
# #     ax.text(i, text_y, f"n={count}", ha='center', va='top', fontsize=9)

# # Labels and formatting
# ax.set_xticks(ticks=range(len(unique_concs)))
# ax.set_xticklabels(labels=unique_concs)
# ax.set_xlabel("Concentration (µM)", fontsize=15)
# ax.set_ylabel("Mean Tortuosity per Fly", fontsize=15)
# ax.set_title("Tortuosity during Stim", fontsize=15)
# #ax.legend()

# # Custom axis formatting
# simple_axformat(ax)

# plt.tight_layout()

# # Save figure
# filename = f"Bout_Tortuosity_perConc.png"
# save_path = os.path.join(output_dataDir_plots, filename)
# plt.savefig(save_path, dpi=300, facecolor='white')
# plt.close(fig)

#############################################################################################################
#############################################################################################################
#############################################################################################################
#############################################################################################################
#############################################################################################################
#############################################################################################################


