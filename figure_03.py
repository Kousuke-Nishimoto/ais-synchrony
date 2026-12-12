"""Figure 3 A/C: voltage traces and axial current."""
from _support import output_directory, require_neuron, save_figure
from _multicompartment import Cells, clamp, initialize, DT, h
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

GAPS = np.arange(10, 71, 5)
STYLE = {"font.size": 12, "axes.labelsize": 12, "axes.titlesize": 12,
         "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "axes.linewidth": .9}


def simulate(gap):
    cell = Cells(gap)
    stimulus = clamp(cell.somas[0], .9, 0)
    stimulus.dur = 100
    ais = cell.AISs[0]
    first = ais(.5 / ais.nseg)
    resistance = first.ri()
    node_voltage = h.Vector().record(ais(0)._ref_v)
    first_voltage = h.Vector().record(first._ref_v)
    initialize()
    h.continuerun(100)
    soma = cell.rec_v_somas[0].as_numpy().copy()
    ais_voltage = cell.rec_v_AISs[0].as_numpy().copy()
    current = (node_voltage.as_numpy() - first_voltage.as_numpy()) / resistance
    return soma, ais_voltage, current.copy()


def crossings(t, values):
    indices = np.flatnonzero(values[:-1] * values[1:] < 0)
    return t[indices] - values[indices] * np.diff(t)[indices] / np.diff(values)[indices]


def phase_means(t, soma, ais, current):
    """Time-weighted means in 50–100 ms, split at interpolated V_soma=V_AIS."""
    difference = soma - ais
    switches = crossings(t, difference)
    boundaries = np.r_[50, switches[(switches > 50) & (switches < 100)], 100]
    integrals, durations = np.zeros(2), np.zeros(2)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        times = np.r_[start, t[(t > start) & (t < end)], end]
        phase = int(np.interp((start + end) / 2, t, difference) < 0)
        integrals[phase] += np.trapezoid(np.interp(times, t, current), times)
        durations[phase] += end - start
    return integrals / durations


def plot(t, soma, ais, current, means):
    out = output_directory(3)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(4, 5.37), sharex=True)
        fig.subplots_adjust(left=.23, right=.9625, bottom=.10, top=.86, hspace=.16)
        switches = crossings(t, soma[0] - ais[0])
        switches = switches[(switches >= 50) & (switches <= 80)] - 50
        for ax in axes:
            for time in switches:
                ax.axvline(time, color="#b94a48", lw=.9, ls="-.", alpha=.65)
        axes[0].plot(t - 50, soma[0], color="tab:blue", lw=1.45)
        axes[0].plot(t - 50, ais[0], color="tab:orange", lw=1.45, ls="--")
        axes[1].axhline(0, color=".35", lw=.9, ls=":")
        axes[1].plot(t - 50, current[0], color="tab:green", lw=1.45)
        visible = (t >= 50) & (t <= 80)
        voltages = np.r_[soma[0, visible], ais[0, visible]]
        axes[0].set(ylim=(voltages.min() - 5, voltages.max() + 5), ylabel="voltage (mV)")
        axes[0].yaxis.set_major_locator(MultipleLocator(20))
        axes[1].set(xlim=(0, 30), xlabel="time (ms)")
        axes[1].set_ylim(bottom=-3)
        axes[1].set_ylabel(r"$I_{s\rightarrow a}$ (nA)")
        axes[1].yaxis.set_major_locator(MultipleLocator(1))
        axes[1].xaxis.set_major_locator(MultipleLocator(5))
        save_figure(fig, out / "Fig3A.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(4, 5.44), sharex=True)
        fig.subplots_adjust(left=.23, right=.9625, bottom=.10, top=.86, hspace=.24)
        for ax, values, title, limits, step in zip(
            axes, means.T,
            (r"$V_{\mathrm{soma}}>V_{\mathrm{AIS}}$", r"$V_{\mathrm{soma}}<V_{\mathrm{AIS}}$"),
            ((.15, .30), (.70, 1.20)), (.05, .10),
        ):
            ax.plot(GAPS, abs(values), "o-", color="black", lw=1.45, ms=4)
            ax.set_ylim(*limits)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.set_ylabel(r"$|\langle I_{s\to a}\rangle|$ (nA)")
            ax.set_title(title, fontsize=15, pad=4)
        axes[-1].set_xlabel(r"$L_{\mathrm{gap}}$ ($\mathrm{\mu m}$)")
        axes[-1].xaxis.set_major_locator(MultipleLocator(10))
        save_figure(fig, out / "Fig3C.pdf")
        plt.close(fig)


def main():
    require_neuron()
    out = output_directory(3)
    soma, ais, current = np.asarray([simulate(float(gap)) for gap in GAPS]).transpose(1, 0, 2)
    t = np.arange(soma.shape[1]) * DT
    means = np.array([phase_means(t, s, a, i) for s, a, i in zip(soma, ais, current)])
    np.savez_compressed(out / "traces.npz", t=t, gaps=GAPS, soma=soma, ais=ais, current=current)
    np.savetxt(out / "phase_means.csv", np.column_stack((GAPS, means)), delimiter=",",
               header="gap_um,soma_above_ais_nA,soma_below_ais_nA", comments="")
    plot(t, soma, ais, current, means)


if __name__ == "__main__":
    main()
