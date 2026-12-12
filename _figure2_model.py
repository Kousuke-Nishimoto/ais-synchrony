"""Figure 2 protocols: baseline periods and terminal-confirmed pulse response.

C/D: choose the penultimate AIS local maximum after 100 ms in a 300 ms run.
Apply 70 nA for 0.02 ms at delay d from that maximum. A terminal spike must
rearm below -20 mV, cross -20 mV upward, and peak at >= 0 mV in
[tau+d+0.1, tau+d+5] ms, at least 0.1 ms before the next unperturbed peak.
tau is the propagated terminal peak time relative to the AIS reference.
Search d from zero in 0.02 ms increments. See README for the A/B protocol.
"""
from _multicompartment import Cells, clamp, initialize, DT, h
import numpy as np
from scipy.signal import find_peaks

GAPS = np.arange(10, 71, 5)
GRID_GAPS = (10, 30, 50, 70)
DELAYS = (5.7, 5.9, 6.1, 6.3, 6.5)


def baseline():
    # Panels A/B reuse one cell while varying gap geometry, using exact
    # lengths without the constructor's +1e-8 offset.
    cell = Cells(10)
    stimulus = clamp(cell.somas[0], .9, 0)
    stimulus.dur = 500
    periods, recordings = [], {}
    for gap in GAPS:
        cell.somaAISs[0].L = float(gap)
        cell.somaAISs[0].nseg = int(gap + 1)
        length = max(70. - gap, 1e-8)
        cell.AISmyelins[0].L = length
        cell.AISmyelins[0].nseg = int(length + 1)
        initialize()
        h.continuerun(500)
        t = cell.rec_t.as_numpy().copy()
        v = cell.rec_v_AISs[0].as_numpy().copy()
        peaks, _ = find_peaks(v, height=-20, prominence=5, distance=100)
        assert len(peaks) >= 10
        periods.append(np.mean(np.diff(t[peaks[-5:]])))
        if gap in (10, 70):
            reference = t[peaks[(t[peaks] >= 250) & (t[peaks] + 75 <= t[-1])][0]]
            mask = (t - reference >= -2) & (t - reference <= 75)
            recordings[f"g{gap}_t"] = t[mask] - reference
            recordings[f"g{gap}_v"] = v[mask]
    return np.asarray(periods), recordings


def terminal_events(t, v):
    """Return (peak time, peak voltage, sample before the upward crossing)."""
    events = []
    armed, tracking = v[0] < -20, False
    peak, below = 0, 0.
    for i in range(1, len(v)):
        if not armed:
            if v[i] < -20:
                armed = True
        elif not tracking:
            if v[i - 1] < -20 <= v[i]:
                tracking, peak, below = True, i, t[i - 1]
        elif v[i] >= v[peak]:
            peak = i
        else:
            if v[peak] >= 0:
                events.append((t[peak], v[peak], below))
            armed, tracking = False, False
    return events


def accepted_response(events, delay, terminal_period):
    reference = events[0][0]
    return any(reference + delay + .1 - 1e-8 <= peak <= reference + delay + 5 + 1e-8
               and below > reference
               and peak <= reference + terminal_period - .1 + 1e-8
               for peak, voltage, below in events[1:])


class PulseProbe:
    def __init__(self, gap):
        self.cell = Cells(gap)
        self.stimulus = clamp(self.cell.somas[0], .9, 0)
        self.pulse = clamp(self.cell.somas[0], 0, 1e9)
        self.pulse.dur = DT
        self.ais = self.cell.AISs[0](.5)
        self.terminal = self.cell.axonterminals[0](.5)
        initialize()
        while h.t < 300:
            h.fadvance()
        t = self.cell.rec_t.as_numpy().copy()
        v = self.cell.rec_v_AISs[0].as_numpy().copy()
        peaks, _ = find_peaks(v)  # No voltage or prominence threshold.
        peaks = peaks[t[peaks] >= 100]
        self.reference = t[peaks[-2]]
        self.period = t[peaks[-1]] - self.reference
        mask = (t - self.reference >= -2 - 1e-8) & (t - self.reference < -1e-8)
        self.prefix = (t[mask] - self.reference, v[mask])

        # Replay to the reference and save all membrane/channel states.
        initialize()
        while h.t < self.reference - 1e-8:
            h.fadvance()
        self.state = h.SaveState()
        self.state.save()
        unperturbed = self.trial(0, 0)
        events = terminal_events(unperturbed[:, 0], unperturbed[:, 2])
        self.terminal_period = events[1][0] - events[0][0]

    def trial(self, delay, amplitude=70):
        self.state.restore(1)
        h.dt = DT
        self.pulse.delay = self.reference + delay
        self.pulse.amp = amplitude
        h.fcurrent()
        samples = []
        while True:
            samples.append((h.t - self.reference, self.ais.v, self.terminal.v, self.pulse.i))
            if h.t >= self.reference + 25 - 1e-8:
                break
            h.fadvance()
        return np.asarray(samples)


def probe_gap(gap):
    probe = PulseProbe(gap)
    for step in range(int(np.floor(probe.period / DT)) + 1):
        delay = round(step * DT, 8)
        trial = probe.trial(delay)
        events = terminal_events(trial[:, 0], trial[:, 2])
        if accepted_response(events, delay, probe.terminal_period):
            break
    else:
        raise RuntimeError(f"No refractory boundary found at gap={gap}")
    recordings = {}
    if gap in GRID_GAPS:
        for d in DELAYS:
            trial = probe.trial(d)
            key = f"g{gap}_d{d:g}"
            recordings[f"{key}_t"] = np.r_[probe.prefix[0], trial[:, 0]]
            recordings[f"{key}_v"] = np.r_[probe.prefix[1], trial[:, 1]]
            recordings[f"{key}_terminal"] = trial[:, 2]
            recordings[f"{key}_pulse"] = trial[:, 3]
    print(f"Figure 2: gap={gap}, refractory={delay:.2f} ms", flush=True)
    return delay, recordings
