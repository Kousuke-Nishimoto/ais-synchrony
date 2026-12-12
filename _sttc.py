"""Spike-time tiling coefficient, including silent neurons as zero-valued pairs."""
import numpy as np


def tiled_fraction(spikes, dt, start, end):
    intervals = sorted((max(t - dt, start), min(t + dt, end)) for t in spikes
                       if t + dt > start and t - dt < end)
    total, right = 0., start
    for left, stop in intervals:
        total += max(0., stop - max(left, right))
        right = max(right, stop)
    return total / (end - start)


def coincident_fraction(spikes, reference, dt):
    padded = np.r_[-np.inf, reference, np.inf]
    indices = np.searchsorted(padded, spikes)
    distances = np.minimum(abs(padded[indices] - spikes), abs(padded[indices - 1] - spikes))
    return np.mean(distances <= dt)


def calculate_sttc(a, b, dt_window, t_min, t_max):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return 0.
    ta = tiled_fraction(a, dt_window, t_min, t_max)
    tb = tiled_fraction(b, dt_window, t_min, t_max)
    pa = coincident_fraction(a, b, dt_window)
    pb = coincident_fraction(b, a, dt_window)
    first = 1. if pa * tb == 1 else (pa - tb) / (1 - pa * tb)
    second = 1. if pb * ta == 1 else (pb - ta) / (1 - pb * ta)
    return .5 * (first + second)


def mean_sttc(spikes, start, end):
    windowed = [np.asarray(train)[(np.asarray(train) >= start) & (np.asarray(train) <= end)]
                for train in spikes]
    values = [calculate_sttc(a, b, .1, start, end)
              for i, a in enumerate(windowed) for b in windowed[i + 1:]]
    return np.mean(values)
