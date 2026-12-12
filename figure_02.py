"""Figure 2 A–D: baseline, period, pulse-response grid and refractory period."""
from concurrent.futures import ProcessPoolExecutor
from _support import output_directory, require_neuron, save_figure
from _figure2_model import GAPS, GRID_GAPS, DELAYS, baseline, probe_gap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def plot(recordings, summary):
    out = output_directory(2)
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 3.8), sharex=True, sharey=True)
    reference = recordings["g10_t"][find_peaks(recordings["g10_v"], height=0, prominence=5)[0]]
    for ax, gap in zip(axes, (10, 70)):
        ax.vlines(reference[1:], -80, 40, color=".45", ls=":", lw=1.3)
        ax.axvline(0, color="black", ls=":", lw=1.2)
        ax.plot(recordings[f"g{gap}_t"], recordings[f"g{gap}_v"], color="tab:blue", lw=1.9)
        ax.set(xlim=(-2, 75), ylim=(-80, 50), yticks=[-60, -30, 0, 30])
        ax.set_ylabel(r"$V_{\mathrm{AIS}}$ (mV)")
        ax.set_title(fr"$L_{{\mathrm{{gap}}}}={gap}\,\mathrm{{\mu m}}$", pad=3)
    axes[-1].set_xlabel("time (ms)")
    fig.subplots_adjust(left=.11, right=.98, bottom=.15, top=.92, hspace=.4)
    save_figure(fig, out / "Fig2A.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(4, 5, figsize=(11.3875, 7.83), sharex=True, sharey=True)
    fig.subplots_adjust(left=.27, right=.987, bottom=.09, top=.865, wspace=.38, hspace=.36)
    for row, gap in enumerate(GRID_GAPS):
        for col, delay in enumerate(DELAYS):
            ax = axes[row, col]
            key = f"g{gap}_d{delay:g}"
            ax.plot(recordings[f"{key}_t"], recordings[f"{key}_v"], color="black", lw=1.8)
            ax.axvline(0, color="black", ls=":", lw=1)
            ax.axvline(delay, color="black", ls="--", lw=1)
            ax.set(xlim=(-2, 12), ylim=(-85, 60), xticks=[0, 3, 6, 9, 12], yticks=[-60, 0, 40])
            ax.tick_params(labelsize=12, labelleft=True, labelbottom=True)
            if row == 0:
                ax.set_title(fr"$d={delay:.1f}$ ms", fontsize=18, pad=10)
            if col == 0:
                box = ax.get_position()
                fig.text(.205, (box.y0 + box.y1) / 2,
                         fr"$L_{{\mathrm{{gap}}}}={gap}\,\mathrm{{\mu m}}$",
                         fontsize=18, ha="right", va="center")
    fig.supxlabel("time (ms)", x=.61, y=.02, fontsize=18)
    fig.text(.22, .48, r"$V_{\mathrm{AIS}}$ (mV)", rotation=90,
             ha="center", va="center", fontsize=18)
    save_figure(fig, out / "Fig2C.pdf")
    plt.close(fig)

    for panel, column, ylabel, height in (
        ("B", "firing_period_ms", "firing period (ms)", 3.8),
        ("D", "refractory_ms", "refractory period (ms)", 6.6),
    ):
        fig, ax = plt.subplots(figsize=(height * (1.048 if panel == 'B' else .646), height))
        ax.plot(summary.gap_um, summary[column], "o-", color="tab:blue", lw=1.8, ms=5)
        ax.set(xlim=(7, 73), xticks=[10, 30, 50, 70], ylabel=ylabel)
        ax.set_xlabel(r"$L_{\mathrm{gap}}$ ($\mathrm{\mu m}$)")
        fig.subplots_adjust(left=.23, right=.97, bottom=.15, top=.87)
        save_figure(fig, out / f"Fig2{panel}.pdf")
        plt.close(fig)


def main():
    require_neuron()
    out = output_directory(2)
    # SaveState includes all live sections: use a fresh process for each gap.
    with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
        periods, recordings = pool.submit(baseline).result()
        refractory = []
        for value, trials in pool.map(probe_gap, map(int, GAPS)):
            refractory.append(value)
            recordings.update(trials)
    summary = pd.DataFrame(dict(gap_um=GAPS, firing_period_ms=periods, refractory_ms=refractory))
    summary.to_csv(out / "summary.csv", index=False)
    np.savez_compressed(out / "traces.npz", **recordings)
    plot(recordings, summary)


if __name__ == "__main__":
    main()
