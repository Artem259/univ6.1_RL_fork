import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def show_policy_heatmap(policy, env):
    actions = np.zeros(shape=env.bins)
    for s, a in enumerate(policy):
        pos, vel = env.decode_state(s)
        actions[pos, vel] = a
    actions = actions.T

    colors = ['tomato', 'lightblue', 'gold']
    cmap = sns.color_palette(colors)

    plt.figure(figsize=(14, 10))
    ax = sns.heatmap(
        actions,
        cmap=cmap,
        annot=True,  # show the numbers inside cells
        cbar=False,  # show colorbar
        square=True,  # make cells square
        linewidths=0.5,  # grid lines
        linecolor='white'  # color of grid lines
    )

    ax.invert_yaxis()
    ybins = actions.shape[0]
    yticks = np.arange(ybins)
    ylabels = np.linspace(-ybins / 2, ybins / 2, ybins)
    ax.set_yticks(yticks + 0.5)
    ax.set_yticklabels([f"{y:.0f}" for y in ylabels])

    mid_y = ybins / 2
    ax.hlines(mid_y, *ax.get_xlim(), colors='black', linewidth=2)

    plt.ylabel("Velocity bins")
    plt.xlabel("Position bins")
    plt.show()
