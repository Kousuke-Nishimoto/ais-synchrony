"""Generate Figure 5 rasters and STTC from the saved AIS voltage traces."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from _network_plotting import raster_panel, sttc_panel, save_panel
from _sttc import mean_sttc
from _support import DATA, FIGURE_05_WINDOW_MS, output_directory

GAPS = np.arange(10, 71)
TRIAL_COUNT = 10
RASTER_TRIALS = ((10, 1), (30, 1), (50, 1), (70, 1))


def load_trial_spikes(path, gap, trial, checksum):
    with path.open("rb") as stream:
        if checksum is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Trial SHA-256 mismatch: {path}")
            stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if (int(data["gap"]), int(data["trial"])) != (gap, trial):
                raise ValueError(f"Trial metadata mismatch: {path}")
            time, voltage = data["t"], data["v_AIS"]

    start, end = FIGURE_05_WINDOW_MS
    if (time.ndim != 1 or time.size < 3 or voltage.shape != (64, time.size)
            or not np.all(np.isfinite(voltage))):
        raise ValueError(f"Expected 64 finite AIS traces: {path}")
    steps = np.diff(time)
    if (not np.all(steps > 0) or time[0] < start or time[-1] > end
            or time[0] - start > steps[0] + 1e-8
            or end - time[-1] > steps[-1] + 1e-8):
        raise ValueError(f"AIS traces do not cover {start}–{end} ms: {path}")
    return [time[find_peaks(trace, height=0)[0]] for trace in voltage]


def generate_figure(trial_directory, out, checksums=None):
    values = np.empty((GAPS.size, TRIAL_COUNT))
    rasters = {}
    for index, gap in enumerate(GAPS):
        for trial in range(TRIAL_COUNT):
            path = trial_directory / f"gap{gap}_trial{trial}.npz"
            checksum = checksums[path.name] if checksums is not None else None
            spikes = load_trial_spikes(path, gap, trial, checksum)
            values[index, trial] = mean_sttc(spikes, *FIGURE_05_WINDOW_MS)
            if (gap, trial) in RASTER_TRIALS:
                rasters[gap, trial] = spikes

    out.mkdir(parents=True, exist_ok=True)
    trials = np.column_stack((np.repeat(GAPS, TRIAL_COUNT),
                              np.tile(np.arange(TRIAL_COUNT), GAPS.size), values.ravel()))
    np.savetxt(out / "trials.csv", trials, fmt=("%d", "%d", "%.17g"),
               delimiter=",", header="gap_um,trial,sttc", comments="")
    plot([rasters[key] for key in RASTER_TRIALS], values, out)


def plot(rasters, values, out):
    means = values.mean(axis=1)
    sem = values.std(axis=1, ddof=1) / np.sqrt(TRIAL_COUNT)
    titles = [fr"$L_{{\mathrm{{gap}}}}={gap}\,\mathrm{{\mu m}}$" for gap, _ in RASTER_TRIALS]
    save_panel(raster_panel(rasters, titles, time_window=FIGURE_05_WINDOW_MS,
                            time_label="time (ms)"), out / "Fig5A.pdf")
    save_panel(sttc_panel(GAPS, means, sem, xlabel=r"$L_{\mathrm{gap}}$ ($\mathrm{\mu m}$)",
                          xlim=(7, 73), xticks=np.arange(10, 71, 10)), out / "Fig5B.pdf")
    summary = np.column_stack((GAPS, means, sem, np.full(GAPS.size, TRIAL_COUNT)))
    np.savetxt(out / "sttc_summary.csv", summary, fmt=("%d", "%.17g", "%.17g", "%d"),
               delimiter=",", header="gap_um,mean,sem,count", comments="")


def main():
    directory = DATA / "figure_05"
    checksums = {Path(filename).name: digest for digest, filename in
                 (line.split() for line in (directory / "trials.sha256").read_text().splitlines())}
    generate_figure(directory / "trials", output_directory(5), checksums)


if __name__ == "__main__":
    main()
