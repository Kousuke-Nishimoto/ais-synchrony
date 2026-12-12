"""Figure 4 A/B: two multicompartment cells with distributed dendritic inputs."""
from concurrent.futures import ProcessPoolExecutor
from _support import output_directory, require_neuron, save_figure
from _multicompartment import Cells, clamp, initialize, h
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GAPS = np.linspace(35, 45, 21)
TRACE_GAPS = (40, 41)
STYLE = {"font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}


def simulate_pair(gap, weight):
    cell = Cells(gap, count=2)
    stimuli = [clamp(soma, .9, delay) for soma, delay in zip(cell.somas, (0, .02))]
    synapses, connections = [], []
    for pre, post in ((0, 1), (1, 0)):
        for dendrite in cell.dendrites[post]:
            synapse = h.Exp2Syn(dendrite(.5))
            synapse.e, synapse.tau1, synapse.tau2 = 0, .5, 2.9
            connection = h.NetCon(cell.axonterminals[pre](.5)._ref_v,
                                  synapse, sec=cell.axonterminals[pre])
            connection.threshold, connection.delay, connection.weight[0] = 0, 2, 0
            synapses.append(synapse)
            connections.append(connection)
    initialize()
    while h.t < 50:
        h.fadvance()
    for connection in connections:
        connection.weight[0] = weight / 4
    while h.t < 250:
        h.fadvance()
    return dict(t=cell.rec_t.as_numpy().copy(),
                v0=cell.rec_v_AISs[0].as_numpy().copy(),
                v1=cell.rec_v_AISs[1].as_numpy().copy())


def spike_times(t, voltage):
    indices = np.flatnonzero((voltage[:-1] < 0) & (voltage[1:] >= 0))
    return t[indices] - voltage[indices] * np.diff(t)[indices] / np.diff(voltage)[indices]


def measure_gap(gap):
    coupled = simulate_pair(gap, .0252)
    uncoupled = simulate_pair(gap, 0)
    spikes = [spike_times(coupled["t"], coupled[name]) for name in ("v0", "v1")]
    s0, s1 = [values[values >= 150] for values in spikes]
    count = min(len(s0), len(s1))
    difference = np.mean(s1[:count] - s0[:count])
    independent = spike_times(uncoupled["t"], uncoupled["v0"])
    period = np.mean(np.diff(independent[independent >= 150]))
    phase = abs(difference / period)
    print(f"Figure 4: gap={gap:g}, phase={phase:.8f}", flush=True)
    return phase, coupled


def plot(traces, summary):
    out = output_directory(4)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(4.9, 3.7), sharex=True, sharey=True)
        bounds = ((41.93774, 152.64556, 341.6904, 251.39977),
                  (41.93774, 32.390867, 341.6904, 131.14508))
        text_scale = (251.39977 - 32.390867) / (177.68101 - 3.00023)
        visible = []
        for gap in TRACE_GAPS:
            trace = traces[gap]
            mask = (trace["t"] >= 50) & (trace["t"] <= 150)
            visible.extend((trace["v0"][mask], trace["v1"][mask]))
        low, high = np.min(visible), np.max(visible)
        pad = .08 * (high - low)
        for ax, gap, (left, bottom, right, top) in zip(axes, TRACE_GAPS, bounds):
            ax.set_position([left / 352.8, bottom / 266.4,
                             (right - left) / 352.8, (top - bottom) / 266.4])
            trace = traces[gap]
            mask = (trace["t"] >= 50) & (trace["t"] <= 150)
            for name in ("v0", "v1"):
                ax.plot(trace["t"][mask] - 50, trace[name][mask], lw=1.35)
            ax.set(xlim=(0, 100), ylim=(low - pad, high + pad), xticks=np.arange(0, 101, 10))
            ax.set_ylabel(r"$V_{\mathrm{AIS}}$ (mV)", fontsize=9.5 * text_scale, labelpad=2)
            ax.set_title(fr"$L_{{\mathrm{{gap}}}}={gap}\,\mathrm{{\mu m}}$",
                         fontsize=9.5 * text_scale, pad=2)
        axes[-1].set_xlabel("time (ms)", fontsize=9.5 * text_scale)
        save_figure(fig, out / "Fig4A.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(2.8, 2.95), layout="constrained")
        ax.plot(summary.gap_um, summary.phase_difference, "o-", ms=3, lw=1.35)
        ax.axhline(0, color=".5", lw=.8, alpha=.6)
        ax.set(xlim=(35, 45), ylim=(-.03, .55), xticks=np.arange(35, 46, 2),
               ylabel="phase difference")
        ax.set_xlabel(r"$L_{\mathrm{gap}}$ ($\mathrm{\mu m}$)")
        save_figure(fig, out / "Fig4B.pdf")
        plt.close(fig)


def main():
    require_neuron()
    out = output_directory(4)
    all_gaps = np.union1d(GAPS, TRACE_GAPS)
    rows, traces = [], {}
    with ProcessPoolExecutor(max_workers=4, max_tasks_per_child=1) as pool:
        for gap, (phase, trace) in zip(all_gaps, pool.map(measure_gap, all_gaps)):
            if gap in GAPS:
                rows.append((gap, phase))
            if gap in TRACE_GAPS:
                traces[int(gap)] = trace
    summary = pd.DataFrame(rows, columns=["gap_um", "phase_difference"])
    summary.to_csv(out / "phase_summary.csv", index=False)
    np.savez_compressed(out / "traces.npz",
                        **{f"g{gap}_{name}": value for gap, trace in traces.items()
                           for name, value in trace.items()})
    plot(traces, summary)


if __name__ == "__main__":
    main()
