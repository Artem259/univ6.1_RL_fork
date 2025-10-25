import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def show_policy_heatmap(policy, env, plt_title=""):
    actions = np.zeros(shape=env.bins)
    for s, a in enumerate(policy):
        pos_idx, vel_idx = env.state2bins(s)
        actions[pos_idx, vel_idx] = a
    actions = actions.T - 1

    colors = ['tomato', 'lightblue', 'gold']
    cmap = sns.color_palette(colors)

    plt.figure(figsize=(14, 7))
    ax = sns.heatmap(
        actions,
        cmap=cmap,
        annot=True,  # show the numbers inside cells
        cbar=False,  # show colorbar
        square=True,  # make cells square
        linewidths=0.5,  # grid lines
        linecolor='white'  # color of grid lines
    )

    legend_labels = ['To Left', 'Idle', 'To Right']
    handles = [mpatches.Patch(color=colors[i], label=legend_labels[i]) for i in range(3)]
    plt.legend(handles=handles, bbox_to_anchor=(1, 1), loc='upper left')

    ax.invert_yaxis()
    ybins = actions.shape[0]
    yticks = np.arange(ybins)
    ylabels = np.linspace(-ybins / 2, ybins / 2, ybins)
    ax.set_yticks(yticks + 0.5)
    ax.set_yticklabels([f"{y:.0f}" for y in ylabels])

    mid_y = ybins / 2
    ax.hlines(mid_y, *ax.get_xlim(), colors='black', linewidth=2)

    plt.title(plt_title)
    plt.ylabel("Velocity bins")
    plt.xlabel("Position bins")
    plt.tight_layout()
    plt.show()
