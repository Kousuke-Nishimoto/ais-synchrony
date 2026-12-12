"""Fixed Euler model for Figures 6/7 (dimensionless time and voltage).

dv_s/dt = -v_s + (v_a-v_s)/r + I
dv_a/dt = 0.4*v_a**2 + (v_s-v_a)/r - 0.1
Both voltages reset to zero when v_a > 2.5. The event index convention
(step*DT before storing the reset) matches the original simulations.
"""
from dataclasses import dataclass
import numpy as np

DT = .01


def simulate_single(r, duration):
    steps = int(duration / DT)
    soma, ais = np.zeros(steps), np.zeros(steps)
    for step in range(steps - 1):
        soma[step + 1] = soma[step] + (-soma[step] + (ais[step] - soma[step]) / r + 3) * DT
        ais[step + 1] = ais[step] + (.4 * ais[step] ** 2 + (soma[step] - ais[step]) / r - .1) * DT
        if ais[step + 1] > 2.5:
            soma[step + 1] = ais[step + 1] = 0
    return np.arange(steps) * DT, soma, ais


def rheobase(r):
    return .1 * (1 + r) + 1 / (1.6 * (1 + r))


@dataclass
class PairResult:
    soma: np.ndarray
    ais: np.ndarray
    spikes: list
    arrivals: list
    refractory_spans: list


def simulate_pair(r, refractory, synaptic_amplitude):
    steps = int(200 / DT)
    soma, ais = np.zeros((steps, 2)), np.zeros((steps, 2))
    current = np.full((steps, 2), 3.)
    current[:int(np.ceil(.1 / DT)), 1] = 0
    refractory_end = np.zeros(2, dtype=int)
    refractory_steps = int(round(refractory / DT))
    active = np.zeros((steps - 1, 2), dtype=bool)
    spikes, arrivals = [[], []], [[], []]
    for step in range(steps - 1):
        held = step < refractory_end
        active[step] = held
        soma[step + 1] = soma[step] + (-soma[step] + (ais[step] - soma[step]) / r + current[step]) * DT
        ais[step + 1] = ais[step] + (.4 * ais[step] ** 2 + (soma[step] - ais[step]) / r - .1) * DT
        soma[step + 1, held] = ais[step + 1, held] = 0
        for neuron in (0, 1):
            if not held[neuron] and ais[step + 1, neuron] > 2.5:
                soma[step + 1, neuron] = ais[step + 1, neuron] = 0
                spikes[neuron].append(step * DT)
                refractory_end[neuron] = step + 1 + refractory_steps
                arrival = step + 1 + int(1.9 / DT)
                if int(np.ceil(5 / DT)) <= arrival < steps:
                    current[arrival, 1 - neuron] += synaptic_amplitude
                    arrivals[1 - neuron].append(arrival * DT)
    spans = []
    for neuron in (0, 1):
        mask = active[:, neuron]
        starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
        ends = np.flatnonzero(mask & np.r_[~mask[1:], True]) + 1
        spans.append(np.column_stack((starts, ends)) * DT)
    return PairResult(soma, ais, [np.asarray(s) for s in spikes],
                      [np.asarray(a) for a in arrivals], spans)


def refractory_period(r):
    refractory = .25
    # Determine the refractory period by up to eight fixed-point iterations.
    for _ in range(8):
        result = simulate_pair(r, refractory, 0)
        periods = [np.mean(np.diff(s[s > 150])) for s in result.spikes]
        updated = .4 * np.mean(periods)
        if abs(updated - refractory) <= 1e-6:
            return updated
        refractory = updated
    return refractory


def phase_difference(spikes):
    s0, s1 = [s[s > 150] for s in spikes]
    period = .5 * (np.mean(np.diff(s0)) + np.mean(np.diff(s1)))
    distances = abs(s0[:, None] - s1[None, :])
    nearest = np.r_[distances.min(axis=1), distances.min(axis=0)]
    phase = (nearest / period) % 1
    return np.mean(np.minimum(phase, 1 - phase))


def input_delays(result):
    """Time from each refractory end after t=150 to the next received input."""
    delays = []
    for arrivals, spans in zip(result.arrivals, result.refractory_spans):
        for start, end in spans:
            later = arrivals[arrivals >= end - 1e-12]
            if end >= 150 and len(later):
                delays.append(later[0] - end)
    return np.asarray(delays)
