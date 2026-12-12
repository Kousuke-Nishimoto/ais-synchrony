"""Figure 6 B–H: two-compartment model dynamics."""
import json
from _support import output_directory, save_figure
from _two_compartment_pair import DT, simulate_single, rheobase
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks

STYLE = {"font.size": 16, "axes.labelsize": 19.04, "axes.titlesize": 19.04,
         "xtick.labelsize": 13.89, "ytick.labelsize": 13.89, "axes.linewidth": 1}

CURRENT_TOLERANCE = 1e-5
OBSERVATION_TIME = 10000.


def firing_time(r, current, duration=OBSERVATION_TIME, dt=DT):
    if r <= 0 or duration <= 0 or dt <= 0:
        raise ValueError("r, duration and dt must be positive")
    soma, ais = 0., 0.
    for step in range(int(np.ceil(duration / dt))):
        next_soma = soma + (-soma + (ais - soma) / r + current) * dt
        next_ais = ais + (.4 * ais**2 + (soma - ais) / r - .1) * dt
        if next_ais > 2.5:
            return (step + 1) * dt
        if abs(next_soma - soma) < 1e-13 and abs(next_ais - ais) < 1e-13:
            return None
        soma, ais = next_soma, next_ais
    return None


def numerical_rheobase(r, duration=OBSERVATION_TIME, tolerance=CURRENT_TOLERANCE, dt=DT):
    if tolerance <= 0:
        raise ValueError("Current tolerance must be positive")
    lower, upper = 0., 1.
    if firing_time(r, lower, duration, dt) is not None:
        raise RuntimeError("The lower search bound already fires")
    upper_time = firing_time(r, upper, duration, dt)
    if upper_time is None:
        raise RuntimeError("The upper search bound does not fire")
    while upper - lower > tolerance:
        candidate = .5 * (lower + upper)
        spike_time = firing_time(r, candidate, duration, dt)
        if spike_time is None:
            lower = candidate
        else:
            upper, upper_time = candidate, spike_time
    return lower, upper, upper_time


def rheobase_samples(out):
    sample_r = np.arange(.1, 1.61, .1)
    rows = []
    for r in sample_r:
        lower, upper, spike_time = numerical_rheobase(float(r))
        refined_lower, refined_upper, refined_time = numerical_rheobase(
            float(r), duration=2 * OBSERVATION_TIME)
        if abs(refined_upper - upper) > CURRENT_TOLERANCE:
            raise RuntimeError(f"Observation-time convergence failed at r={r}")
        rows.append((r, lower, upper, spike_time, refined_lower, refined_upper, refined_time))
        print(f"Figure 6G: r={r:.1f}, numerical rheobase={refined_upper:.8f}", flush=True)
    rows = np.asarray(rows)
    np.savetxt(out / "rheobase_numerical.csv", rows, delimiter=",",
               header="r,lower_I_10000,upper_I_10000,first_spike_t_10000,"
                      "lower_I_20000,upper_I_20000,first_spike_t_20000", comments="")
    validation = dict(
        method="Forward Euler integration of Eq. (3) from reset and current bisection",
        dt=DT, initial_vs=0., initial_va=0., spike_threshold=2.5,
        b=.4, c=.1, current_bracket=[0., 1.], current_tolerance=CURRENT_TOLERANCE,
        observation_times=[OBSERVATION_TIME, 2 * OBSERVATION_TIME],
        stationary_voltage_increment_tolerance=1e-13,
        max_observation_time_change=float(np.max(abs(rows[:, 2] - rows[:, 5]))),
        max_absolute_difference_from_analytical=float(np.max(abs(rows[:, 5] - rheobase(sample_r)))),
        analytical_rheobase_used_in_search=False,
    )
    (out / "rheobase_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    return sample_r, rows[:, 5]


def panel(letter):
    base = 2.9304667 * (1.75 if letter in "FGH" else 1)
    padding = .4 if letter in "BEF" else .15
    height = base + padding + .15
    fig = plt.figure(figsize=(4.8, height))
    boxes = [(.18, .16, .805, .77)]
    if letter == "F":
        boxes = [(.18, .61, .805, .32), (.18, .16, .805, .32)]
    if letter == "G":
        boxes = [(.215, .16, .77, .77)]
    axes = [fig.add_axes([left, (bottom * base + padding) / height, width, extent * base / height])
            for left, bottom, width, extent in boxes]
    for ax in axes:
        ax.xaxis.labelpad = ax.yaxis.labelpad = 1
    return fig, axes


def save(fig, letter):
    save_figure(fig, output_directory(6) / f"Fig6{letter}.pdf")
    plt.close(fig)


def phase_plane(current, letter):
    fig, (ax,) = panel(letter)
    x, y = np.linspace(-.08, 2.75, 24), np.linspace(-.08, 2.85, 24)
    vs, va = np.meshgrid(x, y)
    dvs, dva = -vs + (va - vs) / .5 + current, .4 * va**2 + (vs - va) / .5 - .1
    speed = np.hypot(dvs, dva)
    ax.streamplot(x, y, dvs / speed, dva / speed, color=".42", linewidth=.65,
                  density=.72, arrowsize=1)
    va = np.linspace(0, 2.5, 300)
    ax.plot((va + .5 * current) / 1.5, va, "--", color="C0", lw=4, zorder=3)
    ax.plot(va + .5 * (.1 - .4 * va**2), va, ":", color="C1", lw=4, zorder=3)
    ax.axhline(2.5, color="#b2182b", lw=3, ls=(0, (5, 2.5)))
    ax.set(xlim=(-.08, 2.75), ylim=(-.08, 2.85), xlabel=r"$v_s$", ylabel=r"$v_a$")
    return fig, ax


def main():
    out = output_directory(6)
    sample_r, numerical = rheobase_samples(out)
    t, soma, ais = simulate_single(.5, 10)
    current = (soma - ais) / .5
    np.savez_compressed(out / "trace.npz", t=t, soma=soma, ais=ais, current=current)
    with plt.rc_context(STYLE):
        fig, (ax,) = panel("B")
        ax.plot(t, soma, lw=2.5)
        ax.plot(t, ais, "--", lw=2.5)
        ax.set(xlabel=r"$t$", ylabel=r"$v_s,v_a$")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        save(fig, "B")

        fig, (ax,) = panel("C")
        ax.plot(t, current, color="tab:green", lw=2.5)
        ax.axhline(0, color=".35", ls=":", lw=1.2)
        ax.set(xlabel=r"$t$", ylabel=r"$(v_s-v_a)/r$")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(.4))
        save(fig, "C")

        fig, ax = phase_plane(3, "D")
        reset = np.flatnonzero((soma == 0) & (ais == 0))[1:]
        for start, end in zip(np.r_[0, reset], np.r_[reset, len(t)]):
            ax.plot(soma[start:end], ais[start:end], color="black", lw=2.5)
        ax.text(.96, .98, r"$v_a=v_{\mathrm{th}}$", transform=ax.transAxes,
                ha="right", va="top", color="#b2182b", bbox=dict(facecolor="white", edgecolor="none", pad=.1))
        save(fig, "D")

        fig, ax = phase_plane(rheobase(.5), "E")
        va = 1 / (2 * .4 * 1.5)
        vs = va + .5 * (.1 - .4 * va**2)
        ax.plot(vs, va, "o", color="black", ms=5.5)
        save(fig, "E")

        resistances = np.arange(.1, 1.7, .1)
        means = []
        for r in resistances:
            time, vs, va = simulate_single(r, 50)
            current = ((vs - va) / r)[time <= 10]
            means.append((current[current > 0].mean(), current[current < 0].mean()))
        means = np.asarray(means)
        fig, axes = panel("F")
        for ax, values, title, limits, ticks in zip(
            axes, means.T, (r"$v_s>v_a$", r"$v_s<v_a$"),
            ((.45, .9), (0, .4)), ((.5, .7, .9), (0, .2, .4)),
        ):
            ax.plot(resistances, abs(values), "o-", color="black", ms=4.8, lw=2.5)
            ax.set(ylim=limits, yticks=ticks, ylabel=r"$|\langle(v_s-v_a)/r\rangle|$")
            ax.set_title(title, pad=4)
        axes[-1].set_xlabel(r"$r$")
        save(fig, "F")
        np.savetxt(out / "phase_means.csv", np.column_stack((resistances, means)),
                   delimiter=",", header="r,positive_mean,negative_mean", comments="")

        resistances = np.linspace(.1, np.arange(.1, 1.7, .1)[-1], 40)
        periods = []
        for r in resistances:
            time, vs, va = simulate_single(r, 100)
            peaks, _ = find_peaks(va)
            periods.append(np.diff(time[peaks]).mean())
        for letter, values, ylabel in (("G", rheobase(resistances), "rheobase"),
                                       ("H", periods, "firing period")):
            fig, (ax,) = panel(letter)
            ax.plot(resistances, values, color="tab:blue", lw=2.5)
            if letter == "G":
                ax.plot(sample_r, numerical, "o", color="black", ms=4.8)
            ax.set(xlim=(0, 1.6), xlabel=r"$r$", ylabel=ylabel)
            ax.xaxis.set_major_locator(MultipleLocator(.5))
            save(fig, letter)
        np.savetxt(out / "summary.csv", np.column_stack((resistances, rheobase(resistances), periods)),
                   delimiter=",", header="r,rheobase,period", comments="")


if __name__ == "__main__":
    main()
