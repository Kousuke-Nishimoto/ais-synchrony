"""Shared panel geometry and typography for Figures 5 and 8."""
from _support import save_figure
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 10, "axes.labelsize": 12, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "axes.linewidth": 0.8,
}
RASTER_FIGSIZE = (5.2, 4.4)
RASTER_POINT_AREA_PT2 = 3.5
RASTER_ROW_SPACING = 0.18
STTC_FIGSIZE = (5.0, 5.0)


def raster_panel(spike_trains, titles, *, time_window, time_label):
    """Draw four trials, each containing one spike-time array per neuron."""
    if len(spike_trains) != 4 or len(titles) != 4:
        raise ValueError("The raster panel requires exactly four trials and titles.")
    neuron_count = len(spike_trains[0])
    if not neuron_count or any(len(trial) != neuron_count for trial in spike_trains):
        raise ValueError("All raster trials must have the same positive neuron count.")
    start, end = time_window
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=RASTER_FIGSIZE, sharex=True, sharey=True)
        # Fixed margins prevent L/r labels and different time scales moving the axes.
        fig.subplots_adjust(left=0.11, right=0.99, bottom=0.12, top=0.94,
                            wspace=0.04, hspace=RASTER_ROW_SPACING)
        for ax, trial, title in zip(axes.flat, spike_trains, titles):
            for neuron_id, spikes in enumerate(trial, start=1):
                spikes = np.asarray(spikes)
                spikes = spikes[(spikes >= start) & (spikes <= end)]
                ax.scatter(spikes, np.full(spikes.size, neuron_id),
                           c="black", s=RASTER_POINT_AREA_PT2, marker="o", linewidths=0)
            ax.set_title(title, fontsize=11, pad=2, usetex=True)
            ax.set_xlim(start, end)
            ax.set_ylim(0.5, neuron_count + 0.5)
            ax.set_xticks(np.linspace(start, end, 3))
            ax.tick_params(axis="both", labelsize=9)
            ax.grid(False, which="both", axis="both")
        for ax in axes[0, :]:
            ax.tick_params(axis="x", bottom=False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Neuron ID", fontsize=11)
            ax.yaxis.set_label_coords(-0.17, 0.5)
        for ax in axes[-1, :]:
            ax.set_xlabel(time_label, fontsize=11, usetex="$" in time_label)
            # Keep endpoint labels inside each panel so adjacent times do not collide.
            labels = ax.get_xticklabels()
            labels[0].set_horizontalalignment("left")
            labels[-1].set_horizontalalignment("right")
    return fig


def sttc_panel(x, mean, sem, *, xlabel, xlim=None, xticks=None):
    """Draw the supplied mean and SEM without recomputing the statistic."""
    x, mean, sem = (np.asarray(values, dtype=float) for values in (x, mean, sem))
    if not (x.ndim == 1 and x.shape == mean.shape == sem.shape and x.size):
        raise ValueError("STTC coordinates, means and SEM must be matching vectors.")
    if not all(np.all(np.isfinite(values)) for values in (x, mean, sem)) or np.any(sem < 0):
        raise ValueError("STTC data must be finite and SEM nonnegative.")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=STTC_FIGSIZE)
        fig.subplots_adjust(left=0.16, right=0.96, bottom=0.14, top=0.96)
        ax.errorbar(x, mean, yerr=sem, fmt="o-", color="tab:blue",
                    markersize=6, linewidth=1.5, elinewidth=1.0,
                    capsize=3, capthick=1.0)
        ax.set_xlabel(xlabel, fontsize=12, usetex=True)
        ax.set_ylabel("Mean STTC", fontsize=12)
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(axis="both", labelsize=10)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if xticks is not None:
            ax.set_xticks(xticks)
        ax.grid(False, which="both", axis="both")
    return fig


def save_panel(fig, path):
    save_figure(fig, path)
    plt.close(fig)
