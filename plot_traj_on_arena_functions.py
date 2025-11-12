import numpy as np
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import seaborn as sns

import process_functions as process_funcs

plt.rcParams["font.family"] = "Arial"

#############################################################################################################
#functions plot trajectories on arena

def plot_stim_bouts(x_fly, y_fly, t_fly, stim_fly, stim_value=1, bout_range=(0, 3), arena_radius=40):
    """
    Plot a range of bouts where stim_fly == stim_value (1, 0, or -1),
    color trajectories by time progression using specified hues.

    Parameters:
    - x_fly, y_fly: fly position arrays
    - stim_fly: stimulus signal (0, 1, -1)
    - t_fly: time vector
    - stim_value: which stimulus condition to plot (1, 0, or -1)
    - bout_range: tuple (start_bout_index, end_bout_index)
    - arena_radius: arena size for plot
    """

    blues = ['#ccebc5', '#a8ddb5', '#7bccc4', '#4eb3d3', '#2b8cbe', '#0868ac', '#084081']
    reds = ['#fdd49e', '#fdbb84', '#fc8d59', '#ef6548', '#d7301f', '#b30000', '#7f0000']
    greens = ['#ccece6','#99d8c9','#66c2a4','#41ae76','#238b45','#006d2c','#00441b']

    hues = reds if stim_value == 1 else blues if stim_value == -1 else greens

    starts, ends = process_funcs.find_valid_bout_indices(
                                                        x_fly, y_fly, t_fly, stim_fly, stim_value,
                                                        min_length=140,
                                                        pre_frames=0
    )

    if len(starts) == 0:
        print(f"No valid bouts found for stim == {stim_value}")
        return

    start_bout, end_bout = bout_range
    if start_bout >= len(starts):
        print(f"Start bout {start_bout} exceeds number of valid bouts ({len(starts)})")
        return

    end_bout = min(end_bout, len(starts))

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)

    circle = plt.Circle((0, 0), radius=arena_radius, edgecolor='gray', facecolor='none', linewidth=2)
    ax.add_patch(circle)

    padding = 5
    ax.set_xlim(-arena_radius - padding, arena_radius + padding)
    ax.set_ylim(-arena_radius - padding, arena_radius + padding)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    for bout_num in range(start_bout, end_bout):
        idx = np.arange(starts[bout_num], ends[bout_num] + 1)

        n_segments = len(idx) - 1
        if n_segments <= 0:
            continue

        for j in range(n_segments):
            hue_idx = int(j / n_segments * (len(hues) - 1))
            color = hues[hue_idx]

            ax.plot(
                x_fly[idx[j:j+2]],
                y_fly[idx[j:j+2]],
                color=color,
                linewidth=1.5
            )

    ax.set_title(f'Bouts {start_bout}-{end_bout - 1} for stim = {stim_value}', pad=10)
    plt.tight_layout()
    plt.show()

############################################################################################################
    
def plot_stim_bouts_by_angular_velocity(x_fly, y_fly, t_fly, stim_fly,
                                        stim_value=1, bout_range=(0, 1),
                                        arena_radius=40, cmap='coolwarm',
                                        min_length=140, pre_frames=0):
    """
    Plot a range of bouts where stim_fly == stim_value, colored by angular velocity.

    Parameters:
    - x_fly, y_fly: fly position arrays
    - stim_fly: stimulus signal
    - t_fly: time vector
    - stim_value: which stimulus condition to plot (1, 0, or -1)
    - bout_range: tuple (start_bout_index, end_bout_index)
    - arena_radius: arena size for plot
    - cmap: colormap name (default='coolwarm')
    - min_length: minimum number of frames required per bout
    - pre_frames: number of frames to prepend before each bout
    """

    ang_vel_bouts, t_bouts, _ = process_funcs.get_ang_vel_per_bout(
        x_fly, y_fly, t_fly, stim_fly, stim_value,
        pre_frames=pre_frames
    )
    
    starts, ends = process_funcs.find_valid_bout_indices(
        x_fly, y_fly, t_fly, stim_fly, stim_value,
        pre_frames=pre_frames
    )
    
    if len(ang_vel_bouts) == 0:
        print(f"No valid bouts found for stim == {stim_value}")
        return

    start_bout, end_bout = bout_range
    if start_bout >= len(ang_vel_bouts):
        print(f"Start bout {start_bout} exceeds number of valid bouts ({len(ang_vel_bouts)})")
        return

    end_bout = min(end_bout, len(ang_vel_bouts))

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)

    # Arena circle
    circle = plt.Circle((0, 0), radius=arena_radius, edgecolor='gray', facecolor='none', linewidth=2)
    ax.add_patch(circle)

    padding = 5
    ax.set_xlim(-arena_radius - padding, arena_radius + padding)
    ax.set_ylim(-arena_radius - padding, arena_radius + padding)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    norm = Normalize(vmin=-200, vmax=200)
    cmap = plt.get_cmap(cmap)

    for i in range(start_bout, end_bout):
        idx = np.arange(starts[i], ends[i] + 1)
        x = x_fly[idx]
        y = y_fly[idx]
        t = t_fly[idx]
        ang_vel = ang_vel_bouts[i]

        if len(x) < 2 or len(ang_vel) != len(x):
            continue

        # Build colored line segments
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        lc = LineCollection(segments, cmap=cmap, norm=norm)
        lc.set_array(ang_vel[:-1])  # match segment count
        lc.set_linewidth(2)
        ax.add_collection(lc)

    ax.set_title(f'Bouts {start_bout}-{end_bout - 1} colored by angular velocity', pad=10)
    plt.tight_layout()
    plt.show()

############################################################################################################