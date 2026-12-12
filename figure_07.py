"""Figure 7 A–C: coupled reduced-model traces, input delay and phase difference."""
from concurrent.futures import ProcessPoolExecutor
from _support import output_directory, save_figure
from _two_compartment_pair import DT, simulate_pair, refractory_period, input_delays, phase_difference
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRACE_R = (1., 1.3, 1.4)
SUMMARY_R = np.round(np.linspace(1, 1.6, 31), 2)
STYLE = {"font.size": 12, "axes.labelsize": 12, "axes.titlesize": 12,
         "xtick.labelsize": 10, "ytick.labelsize": 10}


def measure(r):
    refractory = refractory_period(r)
    result = simulate_pair(r, refractory, 800)  # Pulse area = 800 * 0.01 = 8.
    delays = input_delays(result)
    row = dict(r=r, refractory=refractory, phase=phase_difference(result.spikes),
               delay_mean=delays.mean(), delay_min=delays.min(), delay_max=delays.max())
    print(f"Figure 7: r={r:g}, phase={row['phase']:.8f}", flush=True)
    return result, row


def delta_interval(result):
    # Neuron B: one cycle before its rightmost complete interval in 5–15.
    candidates = []
    for start, end in result.refractory_spans[1]:
        later = result.arrivals[1][result.arrivals[1] >= end - 1e-12]
        if 5 <= end <= 15 and len(later) and end < later[0] <= 15:
            candidates.append((end, later[0]))
    return candidates[-2]


def plot(results, summary):
    out = output_directory(7)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(5.292, 4.65), sharex=True, sharey=True)
        boxes = ((31.984616, 14.625220, 371.664400, 95.500800),
                 (31.984616, 116.626280, 371.664400, 197.501840),
                 (31.984616, 218.627321, 371.664400, 299.502883))
        t = np.arange(results[1.].ais.shape[0]) * DT
        mask = (t >= 5) & (t <= 15)
        voltages = np.concatenate([results[r].ais[mask].ravel() for r in TRACE_R])
        low, high = voltages.min(), voltages.max()
        pad = .08 * (high - low)
        for ax, r, (left, top, right, bottom) in zip(axes, TRACE_R, boxes):
            ax.set_position([left / 381.024, 1 - bottom / 334.8,
                             (right - left) / 381.024, (bottom - top) / 334.8])
            ax.plot(t[mask], results[r].ais[mask], lw=2)
            ax.set(xlim=(5, 15), ylim=(low - pad, high + pad), ylabel=r"$v_a$")
            ax.set_title(fr"$r={r:.1f}$", pad=1.5)
        extent = high - low + 2 * pad
        arrow_y = low - pad + .78 * extent
        head_length, head_width = .20, .14
        stroke = .65
        gap_pt = .75
        # FancyArrowPatch places each tip inward to compensate for the stroke.
        tip_inset = .5 * stroke * np.hypot(head_length, head_width) / head_width
        intervals = [delta_interval(results[r]) for r in TRACE_R[:2]]
        shortest = min(end - start for start, end in intervals)
        x_start, x_end = axes[0].transData.transform([(0, arrow_y), (shortest, arrow_y)])[:, 0]
        span_pt = (x_end - x_start) * 72 / fig.dpi
        head_scale = (span_pt - 2 * tip_inset - stroke - gap_pt) / (2 * head_length)
        for ax, (start, end) in zip(axes, intervals):
            ax.vlines((start, end), low - pad + .08 * extent, arrow_y,
                      color=".2", ls=(0, (2, 2)), lw=.85)
            ax.annotate("", xy=(end, arrow_y), xytext=(start, arrow_y),
                        arrowprops=dict(arrowstyle=f"<->,head_length={head_length},head_width={head_width}",
                                        mutation_scale=head_scale, color=".2", lw=stroke,
                                        shrinkA=0, shrinkB=0))
            ax.text((start + end) / 2, arrow_y + .04 * extent, r"$\delta$",
                    ha="center", va="bottom", fontsize=11,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.1))
        axes[-1].set(xlabel=r"$t$", xticks=np.arange(5, 16))
        save_figure(fig, out / "Fig7A.pdf")
        plt.close(fig)

        selected = summary[summary.r >= 1]
        for panel, column, ylabel in (("B", "delay_mean", r"$\delta$"),
                                     ("C", "phase", "phase difference")):
            fig, ax = plt.subplots(figsize=(4.508, 157 / 72))
            ax.set_position([41.53149 / 324.576, 1 - 121.702883 / 157,
                             (321.57577 - 41.53149) / 324.576, (121.702883 - 3.00024) / 157])
            ax.plot(selected.r, selected[column], "o-", color="C0", lw=2, ms=4.8)
            ax.set_xlabel(r"$r$")
            ax.set_ylabel(ylabel)
            ax.set_xlim(left=.97)
            ax.set_xticks(np.linspace(1, 1.6, 4))
            if panel == "B":
                ax.fill_between(selected.r, selected.delay_min, selected.delay_max,
                                color="C0", alpha=.14, lw=0)
                ax.axhline(0, color=".35", ls="--", lw=.9)
                maximum = selected.delay_max.max()
                ax.set_ylim(-.05, maximum + .12 * max(1, maximum))
            else:
                ax.set(ylim=(-.03, .55), yticks=np.linspace(0, .5, 6))
                # Keep the long y-axis title clear of the assembly panel letter.
                ax.yaxis.set_label_coords(-.10, .35)
            save_figure(fig, out / f"Fig7{panel}.pdf")
            plt.close(fig)


def main():
    out = output_directory(7)
    resistances = np.union1d(TRACE_R, SUMMARY_R)
    results, rows = {}, []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r, (result, row) in zip(resistances, pool.map(measure, resistances)):
            rows.append(row)
            if r in TRACE_R:
                results[r] = result
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    arrays = {}
    for r, result in results.items():
        arrays[f"r{r}_ais"] = result.ais
        for i in (0, 1):
            arrays[f"r{r}_spikes{i}"] = result.spikes[i]
            arrays[f"r{r}_arrivals{i}"] = result.arrivals[i]
            arrays[f"r{r}_refractory{i}"] = result.refractory_spans[i]
    np.savez_compressed(out / "traces.npz", **arrays)
    plot(results, summary)


if __name__ == "__main__":
    main()
