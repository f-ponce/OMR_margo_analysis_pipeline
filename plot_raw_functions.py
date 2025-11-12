import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle

def plot_allrawdata(centroid_zeroed, file_name, conc, output_dataDir_plots):

    fig, axs = plt.subplots(6, 8, figsize=(24, 20))  # 8x3, 6x3 + space for title
    axs = axs.flatten()

    arena_radius = 40
    padding = 5
    xlim = (-arena_radius - padding, arena_radius + padding)
    ylim = (-arena_radius - padding, arena_radius + padding)

    for i in range(48):
        ax = axs[i]
        xs = centroid_zeroed[i][0]
        ys = centroid_zeroed[i][1]

        ax.set_title(f"Arena {i}", fontsize=15)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if not np.all(np.isnan(xs)) and not np.all(np.isnan(ys)):
            valid = ~np.isnan(xs) & ~np.isnan(ys)
            ax.plot(xs[valid], ys[valid], 'k', linewidth=0.5)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')

        circle = Circle((0, 0), radius=arena_radius, edgecolor='gray', facecolor='none', linewidth=2)
        ax.add_patch(circle)

    fig.suptitle(f"{file_name}_{conc}nM", fontsize=20, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Reserve space for title

    filename = f"{file_name}_{conc}nM.png"
    save_path = os.path.join(output_dataDir_plots, filename)
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close(fig)
    #plt.show()