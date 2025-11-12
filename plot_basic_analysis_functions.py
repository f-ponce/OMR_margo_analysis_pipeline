import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec
from scipy.stats import norm

plt.rcParams["font.family"] = "Arial"

#############################################################################################################

def plot_stimulus_counts(
    all_files_centroid,
    all_files_stim_info,
    all_conc,
    time_reg,
    process_funcs,
    output_dataDir_plots,
    target_conc=None  # set to a float (e.g., 16.0) to filter, or None to plot all
):
    """
    Plot number of stimulations per file per condition or for a single concentration.

    Parameters:
    - all_files_centroid: list of 3D arrays (flies x 2 x time)
    - all_files_stim_info: list of 2D arrays (flies x time)
    - all_conc: list of concentrations for each file
    - time_reg: 1D array, regularized time vector
    - process_funcs: module containing get_ang_vel_per_bout()
    - simple_axformat: formatting function for axes
    - target_conc: specific concentration to plot (e.g., 16, 251.1), or None to plot all files
    """
    mcolors = ['#0570b0', 'k', '#bd0026']
    fig, ax = plt.subplots(figsize=(6, 3), dpi=300)

    num_files = len(all_files_centroid)
    x_ticks = list(range(0, num_files, 5))

    num_flies = 48

    for file_idx in range(num_files):
        conc = all_conc[file_idx]
        if target_conc is not None and conc != target_conc:
            continue  # Skip non-matching concentrations

        centroid_file = all_files_centroid[file_idx]
        stim_info_file = all_files_stim_info[file_idx]

        for fly in range(num_flies):
            x_fly = centroid_file[fly, 0, :]
            y_fly = centroid_file[fly, 1, :]
            stim_fly = stim_info_file[fly, :]

            bout1, _, _ = process_funcs.get_ang_vel_per_bout(
                x_fly, y_fly, time_reg, stim_fly, stim_value=1
            )
            boutm1, _, _ = process_funcs.get_ang_vel_per_bout(
                x_fly, y_fly, time_reg, stim_fly, stim_value=-1
            )

            x1 = np.random.normal(loc=file_idx, scale=0.05)
            x2 = np.random.normal(loc=file_idx + 0.3, scale=0.05)
            y1 = len(bout1)
            y2 = len(boutm1)

            ax.scatter(x1, y1, s=15, color=mcolors[0], alpha=0.5)
            ax.scatter(x2, y2, s=15, color=mcolors[2], alpha=0.5)

    ax.set_xlim(-0.5, num_files - 0.5)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(i) for i in x_ticks])
    ax.set_xlabel('File index')
    ax.set_ylabel('Stimulus count')
    simple_axformat(ax)

    title = f"Stimulus Counts for {target_conc} nM" if target_conc is not None else "Stimulus Counts for All Files"
    ax.set_title(title)

    filename = f"Stimulus_Counts_{target_conc}_nM" if target_conc is not None else "Stimulus_Counts_AllFiles"
    full_filename = filename+'.png'
    save_path = os.path.join(output_dataDir_plots, full_filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)
    return fig, ax

#############################################################################################################

def plot_ignored_stimulus_counts(
    all_files_centroid,
    all_files_stim_info,
    all_conc,
    time_reg,
    process_funcs,
    output_dataDir_plots,
    target_conc=None,  # set to a float (e.g., 16.0) to filter, or None to plot all
):
    """
    Plot number of stimulations per file per condition or for a single concentration.

    Parameters:
    - all_files_centroid: list of 3D arrays (flies x 2 x time)
    - all_files_stim_info: list of 2D arrays (flies x time)
    - all_conc: list of concentrations for each file
    - time_reg: 1D array, regularized time vector
    - process_funcs: module containing get_ang_vel_per_bout()
    - simple_axformat: formatting function for axes
    - target_conc: specific concentration to plot (e.g., 16, 251.1), or None to plot all files
    """
    mcolors = ['#0570b0', 'k', '#bd0026']
    fig, ax = plt.subplots(figsize=(6, 3), dpi=300)

    num_files = len(all_files_centroid)
    x_ticks = list(range(0, num_files, 5))

    num_flies = 48

    for file_idx in range(num_files):
        conc = all_conc[file_idx]
        if target_conc is not None and conc != target_conc:
            continue  # Skip non-matching concentrations

        centroid_file = all_files_centroid[file_idx]
        stim_info_file = all_files_stim_info[file_idx]

        for fly in range(num_flies):
            x_fly = centroid_file[fly, 0, :]
            y_fly = centroid_file[fly, 1, :]
            stim_fly = stim_info_file[fly, :]

            bout1, _, ignored_bout1 = process_funcs.get_ang_vel_per_bout(
                x_fly, y_fly, time_reg, stim_fly, stim_value=1
            )
            boutm1, _, ignored_boutm1 = process_funcs.get_ang_vel_per_bout(
                x_fly, y_fly, time_reg, stim_fly, stim_value=-1
            )

            x1 = np.random.normal(loc=file_idx, scale=0.05)
            x2 = np.random.normal(loc=file_idx + 0.3, scale=0.05)
            y1 = (ignored_bout1)
            y2 = (ignored_boutm1)

            ax.scatter(x1, y1, s=15, color=mcolors[0], alpha=0.5)
            ax.scatter(x2, y2, s=15, color=mcolors[2], alpha=0.5)

    ax.set_xlim(-0.5, num_files - 0.5)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(i) for i in x_ticks])
    ax.set_xlabel('File index')
    ax.set_ylabel('Stimulus count')
    simple_axformat(ax)

    title = f"Ignored Stimulus Counts for {target_conc} nM" if target_conc is not None else "Ignored Stimulus Counts for All Files"
    ax.set_title(title)

    filename = f"Ignored_Stimulus_Counts_{target_conc}_nM" if target_conc is not None else "Ignored_Stimulus_Counts_AllFiles"
    full_filename = filename+'.png'
    save_path = os.path.join(output_dataDir_plots, full_filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)
    return fig, ax

#############################################################################################################

def plot_stimulus_distance_by_fly(
    all_files_centroid,
    all_files_stim_info,
    all_conc,
    time_reg,
    process_funcs,
    output_dataDir_plots,
    file_idx
):
    """
    Plot distance traveled per bout per fly for a single file.
    X-axis represents fly index (0–47), with jittered points for each bout.

    Parameters:
    - all_files_centroid: list of 3D arrays (flies x 2 x time)
    - all_files_stim_info: list of 2D arrays (flies x time)
    - all_conc: list of concentrations per file
    - time_reg: 1D array of time points
    - process_funcs: module with get_distance_per_bout()
    - output_dataDir_plots: directory to save plot
    - file_idx: index of the file to plot
    - simple_axformat: optional axis formatting function
    """
    mcolors = ['#0570b0', '#bd0026']  # stim=1 and stim=-1
    num_flies = 48

    # Check file index
    if file_idx < 0 or file_idx >= len(all_files_centroid):
        raise IndexError(f"file_idx {file_idx} is out of bounds.")

    conc = all_conc[file_idx]
    centroid_file = all_files_centroid[file_idx]
    stim_info_file = all_files_stim_info[file_idx]

    fig, ax = plt.subplots(figsize=(10, 4), dpi=300)

    for fly in range(num_flies):
        x_fly = centroid_file[fly, 0, :]
        y_fly = centroid_file[fly, 1, :]
        stim_fly = stim_info_file[fly, :]

        # Get distances for both stim types
        bout1, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=1
        )
        boutm1, _, _ = process_funcs.get_distance_per_bout(
            x_fly, y_fly, time_reg, stim_fly, stim_value=-1
        )

        # Plot each distance with a bit of horizontal jitter around the fly index
        for dist in bout1:
            x_jitter = np.random.normal(loc=fly - 0.15, scale=0.05)
            ax.scatter(x_jitter, dist, s=15, color=mcolors[0], alpha=0.2)

        for dist in boutm1:
            x_jitter = np.random.normal(loc=fly + 0.15, scale=0.05)
            ax.scatter(x_jitter, dist, s=15, color=mcolors[1], alpha=0.2)

    ax.set_xlim(-1, num_flies)
    ax.set_xticks(range(0, num_flies, 4))
    ax.set_xticklabels([str(i) for i in range(0, num_flies, 4)])
    ax.set_xlabel("Fly index")
    ax.set_ylabel("Distance per bout")
    ax.set_title(f"Distance per Bout — File {file_idx}, {conc} nM")

    simple_axformat(ax)
    plt.tight_layout()

    filename = f"Distance_byFly_File{file_idx}_{conc}nM.png"
    save_path = os.path.join(output_dataDir_plots, filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)

    return fig, ax

#############################################################################################################

def plot_stimulus_distance_by_fly(all_dists_bout, output_dataDir_plots, stim):

    mcolors = ['#0570b0', 'k', '#bd0026']
    spacing = 10  # controls how far apart each file's dots are

    fig, ax = plt.subplots(figsize=(9, 3), dpi=300)

    for file_idx, dist_list in enumerate(all_dists_bout):
        x_center = file_idx * spacing
        x_vals = np.random.normal(loc=x_center, scale=0.99, size=len(dist_list))
        ax.scatter(x_vals, dist_list, alpha=0.2, color=mcolors[0], label=f'file {file_idx}' if file_idx == 0 else None)

    # Format x-axis
    ax.set_xticks([i * spacing for i in range(len(all_dists_bout))])
    ax.set_xticklabels([str(i) for i in range(len(all_dists_bout))])

    # Labels and title
    ax.set_xlabel('File Index')
    ax.set_ylabel(f'Distance (mm) per Bout (stim={stim})')
    ax.set_title(f'Bout Distances by File (stim={stim})')
    simple_axformat(ax)
    plt.tight_layout()

    # Save figure
    filename = f"Bout_Distances_stim{stim}.png"
    save_path = os.path.join(output_dataDir_plots, filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)

    return fig, ax

#############################################################################################################

def plot_raster_stimulus_perfile(raster_times_1, raster_times_m1, stim_times_all,
                                  valid_flies, time_reg, output_dataDir_plots, file_idx=None):

    bin_width=1.0

    # --- PDF computation ---
    t_min = 0
    t_max = time_reg[-1]
    bins = np.arange(t_min, t_max + bin_width, bin_width)
    counts, _ = np.histogram(stim_times_all, bins=bins)

    if len(valid_flies) == 0:
        raise ValueError("No valid flies provided.")

    stim_rate = counts / (len(valid_flies) * bin_width)
    bin_centers = bins[:-1] + bin_width / 2

    # --- Plot layout ---
    fig = plt.figure(figsize=(10, 7))
    gs = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[1, 4], hspace=0.2)

    # PDF subplot
    ax_pdf = fig.add_subplot(gs[0])
    ax_pdf.plot(bin_centers, stim_rate, color='black', lw=2)
    ax_pdf.set_ylabel("Stim/s/Fly", fontsize=10)
    simple_axformat(ax_pdf)
    title = f"Stim Timing Raster Plot" 
    ax_pdf.set_title(title, fontsize=13)

    # Raster subplot
    ax_raster = fig.add_subplot(gs[1], sharex=ax_pdf)
    ax_raster.eventplot(raster_times_1, lineoffsets=np.arange(48),
                        colors='#0570b0', linelengths=0.8)
    ax_raster.eventplot(raster_times_m1, lineoffsets=np.arange(48),
                        colors='#bd0026', linelengths=0.8)
    ax_raster.set_xlabel("Time (s)")
    ax_raster.set_ylabel("Fly Index")
    ax_raster.set_yticks(np.arange(0, 48, 5))
    ax_raster.invert_yaxis()
    simple_axformat(ax_raster, my_xlim=[0,t_max], my_ylim=[0,48])

    plt.tight_layout()

    # Save figure
    filename = f"StimRaster_File{file_idx}.png"
    save_path = os.path.join(output_dataDir_plots, filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)

#############################################################################################################
#############################################################################################################
#############################################################################################################

def simple_axformat(ax, my_xlim=None, my_ylim=None):
    offset = 10
    trim = True
    pad_fraction = 0.1

    sns.despine(ax=ax, offset=offset, trim=trim)

    ax.tick_params(direction='in', length=8, width=1.5)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.yaxis.set_tick_params(labelsize=12)
    ax.xaxis.set_tick_params(labelsize=12)

    if my_xlim is not None:
        ax.set_xlim(my_xlim)
    else:
        x_ticks = ax.get_xticks()
        x_range = x_ticks[-1] - x_ticks[0]
        ax.set_xlim(x_ticks[0] - pad_fraction * x_range, x_ticks[-1] + pad_fraction * x_range)

    if my_ylim is not None:
        ax.set_ylim(my_ylim)
    else:
        y_ticks = ax.get_yticks()
        y_range = y_ticks[-1] - y_ticks[0]
        ax.set_ylim(y_ticks[0] - pad_fraction * y_range, y_ticks[-1] + pad_fraction * y_range)

# def simple_axformat(ax, myxlim=):
    
#     offset=10
#     trim=True
#     pad_fraction=0.1
    
#     sns.despine(ax=ax, offset=offset, trim=trim)

#     ax.tick_params(direction='in', length=8, width=1.5)
#     ax.spines['left'].set_linewidth(1.5)
#     ax.spines['bottom'].set_linewidth(1.5)
#     ax.yaxis.set_tick_params(labelsize=12)
#     ax.xaxis.set_tick_params(labelsize=12)
    
#     # Add padding to limits to avoid cutting off markers
#     x_ticks = ax.get_xticks()
#     y_ticks = ax.get_yticks()

#     x_range = x_ticks[-1] - x_ticks[0]
#     y_range = y_ticks[-1] - y_ticks[0]

#     # Set limits to match the tick marks exactly
#     ax.set_xlim(x_ticks[0] - pad_fraction * x_range, x_ticks[-1] + pad_fraction * x_range)
#     ax.set_ylim(y_ticks[0] - pad_fraction * y_range, y_ticks[-1] + pad_fraction * y_range)


