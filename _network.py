"""The fixed 100-cell, all-to-all reduced network used in Figure 8."""
import numpy as np
from _two_compartment_pair import DT


def simulate(r, refractory, seed, weight):
    n, steps = 100, int(np.ceil(100 / DT)) + 1
    rng = np.random.default_rng(seed)
    rng.random((n, n))  # Preserve original random connectivity draws.
    weights = rng.lognormal(np.log(800 / 99), 0, (n, n)) * weight
    np.fill_diagonal(weights, 0)
    onsets = np.ceil(rng.random(n) * 20 / DT).astype(int)
    soma, ais = np.zeros(n), np.zeros(n)
    spikes = [[] for _ in range(n)]
    held_steps = np.zeros(n, dtype=int)
    refractory_steps = int(round(refractory / DT))
    delay_steps = int(round(1.9 / DT))
    buffer = np.zeros((delay_steps + 1, n))
    for step in range(steps - 1):
        index = step % len(buffer)
        current = 3 * (step >= onsets) + buffer[index]
        buffer[index] = 0
        next_soma = soma + (-soma + (ais - soma) / r + current) * DT
        next_ais = ais + (.4 * ais**2 + (soma - ais) / r - .1) * DT
        held = held_steps > 0
        next_soma[held] = next_ais[held] = 0
        held_steps[held] -= 1
        fired = (~held) & (next_ais > 2.5)
        next_soma[fired] = next_ais[fired] = 0
        held_steps[fired] = refractory_steps
        for neuron in np.flatnonzero(fired):
            spikes[neuron].append(step * DT)
        if step * DT >= 20 and np.any(fired):
            arrival = (index + delay_steps) % len(buffer)
            buffer[arrival] += weights[fired].sum(axis=0)
        soma, ais = next_soma, next_ais
    return [np.asarray(s) for s in spikes]


def refractory_period(r, seed):
    refractory = .25
    for _ in range(8):
        spikes = simulate(r, refractory, seed, 0)
        periods = [np.diff(s[s > 50]).mean() for s in spikes]
        updated = .4 * np.mean(periods)
        if abs(updated - refractory) <= 1e-6:
            return updated
        refractory = updated
    return refractory
