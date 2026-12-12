"""Figure 8 A/B: reduced-model network rasters and all-pair STTC."""
from concurrent.futures import ProcessPoolExecutor
from _support import output_directory
from _network import simulate, refractory_period
from _sttc import mean_sttc
from _network_plotting import raster_panel, sttc_panel, save_panel
import numpy as np
import pandas as pd

RESISTANCES = np.arange(.1, 1.7, .1)
RASTER_INDICES = (0, 7, 9, 14)


def measure(index):
    r = RESISTANCES[index]
    refractory = refractory_period(r, index)
    values, example = [], None
    for trial in range(10):
        spikes = simulate(r, refractory, index * 10 + trial, 1)
        values.append(mean_sttc(spikes, 80, 100))
        if trial == 0:
            example = spikes
    print(f"Figure 8: r={r:g}, STTC={np.mean(values):.8f}", flush=True)
    return values, example


def plot(trials, examples):
    out = output_directory(8)
    rasters = [examples[index] for index in RASTER_INDICES]
    titles = [fr"$r={RESISTANCES[index]:.1f}$" for index in RASTER_INDICES]
    fig = raster_panel(rasters, titles, time_window=(80, 90), time_label=r"$t$")
    fig.subplots_adjust(top=.88)
    save_panel(fig, out / "Fig8A.pdf")
    mean, sem = trials.mean(axis=1), trials.std(axis=1, ddof=1) / np.sqrt(10)
    fig = sttc_panel(RESISTANCES, mean, sem, xlabel=r"$r$")
    fig.subplots_adjust(top=.87)
    save_panel(fig, out / "Fig8B.pdf")
    pd.DataFrame(dict(r=RESISTANCES, mean=mean, sem=sem)).to_csv(out / "summary.csv", index=False)


def main():
    out = output_directory(8)
    trials, examples = [], {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, (values, spikes) in enumerate(pool.map(measure, range(len(RESISTANCES)))):
            trials.append(values)
            if index in RASTER_INDICES:
                examples[index] = spikes
    trials = np.asarray(trials)
    np.savez_compressed(out / "network_results.npz", r=RESISTANCES, trials=trials,
                        **{f"r_{RESISTANCES[index]:g}_neuron_{neuron + 1}": spikes
                           for index, trains in examples.items() for neuron, spikes in enumerate(trains)})
    plot(trials, examples)


if __name__ == "__main__":
    main()
