"""One supercomputer trial for Figure 5: python simulate_figure_05.py JOB_INDEX.

JOB_INDEX=0..609 maps to 61 gap lengths x 10 trials. Each job is independent.
Use collect_figure_05.py after all jobs finish.
"""
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from _support import FIGURE_05_WINDOW_MS, output_directory, require_neuron
from _multicompartment import Cells, clamp, initialize, h
import numpy as np


def trial_seed(gap, trial):
    parameters = (int(gap), 1., 1., 1., None, None, int(trial), .9, .0004)
    digest = hashlib.blake2b(repr(parameters).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def simulate(gap, trial):
    cell = Cells(gap, count=64)
    rng = np.random.default_rng(trial_seed(gap, trial))
    rng.random(64)
    dendrites = rng.integers(0, 4, (64, 64))
    weights = rng.lognormal(np.log(.0004), 0, (64, 64))
    rng.random((64, 64))
    order = rng.choice(np.arange(64), 64, replace=False)
    stimuli = [clamp(cell.somas[i], .9, rng.random() * 50) for i in order]

    synapses, connections, strengths = [], [], []
    for pre in range(64):
        for post in range(64):
            if pre == post:
                continue
            synapse = h.Exp2Syn(cell.dendrites[post][dendrites[pre, post]](.5))
            synapse.e, synapse.tau1, synapse.tau2 = 0, .5, 2.9
            connection = h.NetCon(cell.axonterminals[pre](.5)._ref_v,
                                  synapse, sec=cell.axonterminals[pre])
            connection.threshold, connection.delay, connection.weight[0] = 0, 2, 0
            synapses.append(synapse)
            connections.append(connection)
            strengths.append(weights[pre, post])
    initialize(-70)
    while h.t < 50:
        h.fadvance()
    for connection, weight in zip(connections, strengths):
        connection.weight[0] = weight
    while h.t < 1100:
        h.fadvance()
    t = cell.rec_t.as_numpy().copy()
    voltage = np.array([v.as_numpy() for v in cell.rec_v_AISs])
    metadata = dict(
        neuron_version=version("neuron"), cell_count=len(cell.somas),
        synapse_tau1_ms=sorted({float(s.tau1) for s in synapses}),
        synapse_tau2_ms=sorted({float(s.tau2) for s in synapses}),
        terminal_cm_uF_per_cm2=sorted({float(seg.cm) for sec in cell.axonterminals for seg in sec}),
        synaptic_weight_uS=sorted({float(c.weight[0]) for c in connections}),
        synaptic_delay_ms=sorted({float(c.delay) for c in connections}),
        dt_ms=float(h.dt), temperature_celsius=float(h.celsius), initial_voltage_mV=-70,
        recorded_window_ms=FIGURE_05_WINDOW_MS,
        source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ("simulate_figure_05.py", "_multicompartment.py", "_support.py")},
    )
    start, end = FIGURE_05_WINDOW_MS
    window = (t >= start) & (t <= end)
    out = output_directory(5) / "trials"
    out.mkdir(exist_ok=True)
    path = out / f"gap{gap}_trial{trial}.npz"
    np.savez_compressed(path,
                        gap=gap, trial=trial, seed=trial_seed(gap, trial),
                        end_ms=t[-1], t=t[window], v_AIS=voltage[:, window],
                        metadata_json=json.dumps(metadata, sort_keys=True))
    print(f"gap={gap}, trial={trial}, saved AIS traces to {path}", flush=True)


if __name__ == "__main__":
    require_neuron()
    index = int(sys.argv[1])
    if not 0 <= index < 610:
        raise ValueError("JOB_INDEX must be between 0 and 609.")
    gap_index, trial = divmod(index, 10)
    simulate(10 + gap_index, trial)
