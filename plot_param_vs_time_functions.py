import numpy as np
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import seaborn as sns

import process_functions as process_funcs

plt.rcParams["font.family"] = "Arial"

#############################################################################################################

#plot angular velocity vs. time plots

def plot_bout_angular_velocity(mean_trace, time_vector, mycolor):

    fig, axs = plt.subplots(figsize=(6, 3))

    # Plot mean trace and confidence interval
    axs.plot(time_vector, mean_trace, color=mycolor, linewidth=1, zorder=10000)
    #axs.fill_between(time_vector, ci[0], ci[1], facecolor=mycolor, alpha=0.2, edgecolor='none')

    # Vertical line at stimulus onset (e.g., 1s if 30 pre-frames)
    axs.axvline(x=1.0, color='k', linestyle='-', linewidth=0.9)

    # Horizontal baseline
    axs.axhline(y=0.0, color='gray', linestyle='--', linewidth=0.9)

    # Axes limits
    abs_max = np.nanmax(np.abs(mean_trace))
    axs.set_ylim([-abs_max, abs_max])
    axs.set_xlim([time_vector[0], time_vector[-1]])

    # Labels
    axs.set_xlabel('time (s)', fontsize=12)
    axs.set_ylabel('angular velocity (deg/s)', fontsize=12)

    # Styling assuming plotting 1s before 5s stim
    #sns.despine()
    ylim_min = np.nanmin(mean_trace)
    ylim_max = np.nanmax(mean_trace)
    axs.tick_params(direction='in', length=7, width=2)
    sns.despine(offset=10, trim=False)
    axs.spines['left'].set_bounds(-abs_max, abs_max)
    axs.spines['left'].set_linewidth(2)
    axs.spines['bottom'].set_linewidth(2)
    axs.spines['bottom'].set_bounds(1, 6)
    axs.yaxis.set_tick_params(labelsize=12)
    axs.xaxis.set_tick_params(labelsize=12)
    axs.set_xticks([1, time_vector[-1]])
    axs.set_xticklabels(['0', '5'])
    axs.set_yticks([-abs_max, 0, abs_max])
    axs.set_yticklabels([f"{-abs_max:.0f}", "0", f"{abs_max:.0f}"])
    plt.tight_layout()
    plt.show()

def plot_mean_bout_angular_velocity(mean_trace, ci, time_vector, mycolor):

    fig, axs = plt.subplots(figsize=(9, 7))

    # Plot mean trace and confidence interval
    axs.plot(time_vector, mean_trace, color=mycolor, linewidth=1, zorder=10000)
    axs.fill_between(time_vector, ci[0], ci[1], facecolor=mycolor, alpha=0.2, edgecolor='none')

    # Vertical line at stimulus onset (e.g., 1s if 30 pre-frames)
    axs.axvline(x=1.0, color='k', linestyle='-', linewidth=0.9)

    # Horizontal baseline
    axs.axhline(y=0.0, color='gray', linestyle='--', linewidth=0.9)

    # Axes limits
    axs.set_ylim([-500, 500])
    axs.set_xlim([time_vector[0], time_vector[-1]])

    # Labels
    axs.set_xlabel('time (s)', fontsize=15)
    axs.set_ylabel('angular velocity (deg/s)', fontsize=15)

    # Styling
    sns.despine()
    axs.tick_params(direction='in', length=8, width=2)
    sns.despine(offset=10, trim=False)
    axs.spines['left'].set_bounds(-400, 400)
    axs.spines['left'].set_linewidth(2)
    axs.spines['bottom'].set_linewidth(2)
    axs.spines['bottom'].set_bounds(1, 6)
    axs.yaxis.set_tick_params(labelsize=15)
    axs.xaxis.set_tick_params(labelsize=15)
    axs.set_xticks([1, time_vector[-1]])
    axs.set_xticklabels(['0', '5'])

    plt.show()
    
def plot_multiple_angular_velocity_traces(mean_traces, cis, time_vector, colors, fly):

    #fig, ax = plt.subplots(figsize=(9, 7))
    fig, ax = plt.subplots(figsize=(6, 3.5))

    for i in range(3):
        mean = mean_traces[i]
        ci = cis[i]
        color = colors[i]

        ax.plot(time_vector, mean, color=color, linewidth=1, zorder=10000)
        ax.fill_between(time_vector, ci[0], ci[1], facecolor=color, alpha=0.2, edgecolor='none')

    # Stimulus onset line
    ax.axvline(x=1.0, color='k', linestyle='-', linewidth=0.9)
    ax.axhline(y=0.0, color='gray', linestyle='--', linewidth=0.9)

    ax.set_ylim([-500, 500])
    ax.set_xlim([time_vector[0], time_vector[-1]])

    ax.set_xlabel('time (s)', fontsize=8)
    ax.set_ylabel('angular velocity (deg/s)', fontsize=8)

    sns.despine()
    ax.tick_params(direction='in', length=8, width=2)
    sns.despine(offset=10, trim=False)
    ax.spines['left'].set_bounds(-400, 400)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['bottom'].set_bounds(1, 5)
    ax.yaxis.set_tick_params(labelsize=8)
    ax.xaxis.set_tick_params(labelsize=8)
    ax.set_xticks([1, time_vector[-1]])
    ax.set_xticklabels(['0', '5'])
    ax.set_title('Fly '+str(fly), fontsize=8, weight='bold')
    plt.tight_layout()
    plt.show()
    
def plot_multiple_angular_velocity_traces_allfiles(mean_traces, cis, time_vector, colors, filename, imi_conc):

    #fig, ax = plt.subplots(figsize=(9, 7))
    fig, ax = plt.subplots(figsize=(6, 3.5))

    for i in range(3):
        mean = mean_traces[i]
        ci = cis[i]
        color = colors[i]

        ax.plot(time_vector, mean, color=color, linewidth=1, zorder=10000)
        ax.fill_between(time_vector, ci[0], ci[1], facecolor=color, alpha=0.2, edgecolor='none')

    # Stimulus onset line
    ax.axvline(x=1.0, color='k', linestyle='-', linewidth=0.9)
    ax.axhline(y=0.0, color='gray', linestyle='--', linewidth=0.9)

    ax.set_ylim([-320, 320])
    ax.set_xlim([time_vector[0], time_vector[-1]])

    ax.set_xlabel('time (s)', fontsize=8)
    ax.set_ylabel('angular velocity (deg/s)', fontsize=8)

    sns.despine()
    ax.tick_params(direction='in', length=8, width=2)
    sns.despine(offset=10, trim=False)
    ax.spines['left'].set_bounds(-320, 320)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['bottom'].set_bounds(1, 6)
    ax.yaxis.set_tick_params(labelsize=8)
    ax.xaxis.set_tick_params(labelsize=8)
    ax.set_xticks([1, time_vector[-1]])
    ax.set_xticklabels(['0', '5'])
    ax.set_yticks([-320, 0, 320])
    ax.set_yticklabels(['-320', '0', '320'])

    ax.set_title('Mean angular velocity '+str(filename)+'\n'+str(imi_conc)+' nM', fontsize=8, weight='bold')
    plt.tight_layout()
    plt.show()

    