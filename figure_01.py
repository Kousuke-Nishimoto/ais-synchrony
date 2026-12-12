"""Figure 1 B/C: voltage responses and rheobase.

Stimulus: sustained somatic current beginning at 100 ms. Rheobase: the
smallest current producing a terminal peak >= 0 mV within 100–200 ms.
"""
from concurrent.futures import ProcessPoolExecutor
from _support import output_directory, require_neuron, save_figure
from _multicompartment import Cells, clamp, initialize, h
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks

GAPS = np.arange(10, 71, 5)
GRID_GAPS = (10, 30, 50, 70)
CURRENTS = (.135, .140, .145, .150, .155)


def run_trial(gap, current):
    cell = Cells(gap)
    stimulus = clamp(cell.somas[0], current, 100)
    initialize()
    h.continuerun(200)
    return dict(t=cell.rec_t.as_numpy().copy(),
                v_AIS=cell.rec_v_AISs[0].as_numpy().copy(),
                v_terminal=cell.rec_v_axonterminals[0].as_numpy().copy())


def measure_gap(gap):
    low, high = 0., 1.
    while high - low >= 1e-5:
        current = (low + high) / 2
        trial = run_trial(gap, current)
        peaks, _ = find_peaks(trial["v_terminal"][trial["t"] >= 100 - 1e-7], height=0)
        if peaks.size:
            high = current
        else:
            low = current
    traces = {}
    if gap in GRID_GAPS:
        for current in CURRENTS:
            trial = run_trial(gap, current)
            key = f"g{gap}_i{current:.3f}"
            traces.update({f"{key}_{name}": values for name, values in trial.items()})
    print(f"Figure 1: gap={gap}, rheobase={high:.8f} nA", flush=True)
    return high, traces


def plot(traces, summary):
    out = output_directory(1)
    # Scale text and line sizes uniformly for the 4 x 5 grid.
    fig, axes = plt.subplots(4, 5, figsize=(11.3875, 7.83), sharex=True, sharey=True)
    fig.subplots_adjust(left=.26, right=1 - .15 / 11.3875,
                        bottom=.6375 / 7.05, top=1 - .8625 / 7.05,
                        wspace=.975 / 2.4, hspace=.9 / 2.1)
    for row, gap in enumerate(GRID_GAPS):
        for col, current in enumerate(CURRENTS):
            ax = axes[row, col]
            key = f"g{gap}_i{current:.3f}"
            ax.plot(traces[f"{key}_t"] - 100, traces[f"{key}_v_AIS"], color="black", lw=1.8)
            ax.set(xlim=(0, 20), ylim=(-80, 60), xticks=[0, 10, 20], yticks=[-60, 0, 40])
            ax.tick_params(labelsize=12, labelleft=True, labelbottom=True)
            if row == 0:
                ax.set_title(fr"$I$ = {current:.3f} nA", fontsize=18.225, pad=9.75)
            if col == 0:
                box = ax.get_position()
                fig.text(.19, (box.y0 + box.y1) / 2,
                         fr"$L_{{\mathrm{{gap}}}}={gap}\,\mathrm{{\mu m}}$",
                         fontsize=18.225, ha="right", va="center")
    fig.supxlabel("time (ms)", x=.594, y=.0106, fontsize=19.2375)
    fig.text(.205, .5, r"$V_{\mathrm{AIS}}$ (mV)", rotation=90,
             ha="center", va="center", fontsize=19.2375)
    save_figure(fig, out / "Fig1B.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.75))
    ax.plot(summary.gap_um, summary.rheobase_nA, "o-", color="tab:blue", lw=1.8, ms=6)
    ax.set_xlabel(r"$L_{\mathrm{gap}}$ ($\mathrm{\mu m}$)", fontsize=14)
    ax.set_ylabel("rheobase (nA)", fontsize=14)
    ax.yaxis.set_major_locator(MultipleLocator(.005))
    fig.subplots_adjust(left=.17, right=.95, bottom=.12, top=.84)
    save_figure(fig, out / "Fig1C.pdf")
    plt.close(fig)


def main():
    require_neuron()
    out = output_directory(1)
    traces, values = {}, []
    with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
        for rheobase, recordings in pool.map(measure_gap, map(int, GAPS)):
            values.append(rheobase)
            traces.update(recordings)
    summary = pd.DataFrame(dict(gap_um=GAPS, rheobase_nA=values))
    summary.to_csv(out / "summary.csv", index=False)
    np.savez_compressed(out / "traces.npz", **traces)
    plot(traces, summary)


if __name__ == "__main__":
    main()
