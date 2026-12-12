"""Figure 9: convergence of firing periods as the excess current decreases."""
import json

from _support import output_directory, use_latex_for_math

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np
from scipy.integrate import solve_ivp

EXCESS_CURRENTS = (1e-2, 1e-3, 1e-4)


def numerical_period(r, *, b, c, I0, time_limit, rtol=1e-9, atol=1e-11):
    """Return the reset-to-threshold time for Eqs. (A1) and (A2)."""
    def rhs(t, voltage):
        vs, va = voltage
        axial_current = (vs - va) / r
        return (-vs - axial_current + I0, b * va**2 + axial_current - c)

    def threshold(t, voltage):
        return voltage[1] - 2.5

    threshold.terminal = True
    threshold.direction = 1
    solution = solve_ivp(
        rhs, (0.0, time_limit), (0.0, 0.0), method="DOP853",
        events=threshold, rtol=rtol, atol=atol,
    )
    if not solution.success or solution.t_events[0].size != 1:
        raise RuntimeError(f"Threshold crossing failed at r={r}: {solution.message}")
    return solution.t_events[0][0]


def calculate_periods(fixed_excess):
    """Compare the full reset-to-threshold period with its leading asymptotic term."""
    b, c = 0.4, 0.1
    r = np.linspace(0.1, 1.6, 401)
    R = 1.0 + r
    rheobase = 1.0 / (4.0 * b * R) + c * R
    I0 = rheobase + fixed_excess
    mu = I0 - rheobase
    if np.any(mu <= 0.0):
        raise ValueError("The asymptotic period requires I0 > rheobase.")
    period = np.pi * (R**2 + 1.0) / np.sqrt(b * R**3 * mu)
    numerical = np.array([
        numerical_period(value, b=b, c=c, I0=current, time_limit=4 * estimate + 100)
        for value, current, estimate in zip(r, I0, period)
    ])
    # Check event-time convergence at both endpoints and across the interval.
    check_indices = [0, np.searchsorted(r, 0.11), np.searchsorted(r, 0.5),
                     np.searchsorted(r, 1.0), len(r) - 1]
    refined = np.array([
        numerical_period(r[i], b=b, c=c, I0=I0[i], time_limit=4 * period[i] + 100,
                         rtol=1e-11, atol=1e-13)
        for i in check_indices
    ])
    tolerance_change = np.max(np.abs(refined - numerical[check_indices]) / refined)
    if tolerance_change > 1e-6:
        raise RuntimeError(f"Period convergence check failed: {tolerance_change:g}")
    relative_error = np.abs(period - numerical) / numerical
    print(f"I0 - rheobase = {fixed_excess:g}: "
          f"maximum relative error = {relative_error.max():.6%}; "
          f"tighter-tolerance change = {tolerance_change:.3g}", flush=True)
    return dict(r=r, I0=I0, rheobase=rheobase, mu=mu, asymptotic=period,
                numerical=numerical, relative_error=relative_error,
                tolerance_change=float(tolerance_change))


def plot_periods(results) -> None:
    """Overlay all currents on a log period axis to compare relative agreement."""
    print_scale = 427.353 / (7.2 * 72)

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.69 / print_scale,
        "axes.labelsize": 7.69 / print_scale,
        "axes.titlesize": 8.0 / print_scale,
        "xtick.labelsize": 5.61 / print_scale,
        "ytick.labelsize": 5.61 / print_scale,
        "axes.linewidth": 0.4 / print_scale,
        "xtick.major.width": 0.4 / print_scale,
        "ytick.major.width": 0.4 / print_scale,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        for excess, result in zip(EXCESS_CURRENTS, results):
            r = result["r"]
            ax.plot(r, result["numerical"], color="black", linewidth=0.9 / print_scale)
            ax.plot(r, result["asymptotic"], color="black",
                    linewidth=0.9 / print_scale, linestyle="--")
            exponent = int(round(np.log10(excess)))
            label_r = 0.85
            label_period = np.interp(label_r, r, result["asymptotic"])
            ax.annotate(rf"$I_0-I_{{\mathrm{{rh}}}}(r)=10^{{{exponent}}}$",
                        xy=(label_r, label_period), xytext=(0, 7 / print_scale),
                        textcoords="offset points", ha="center", va="bottom", color="black")
        ax.set_xlabel(r"$r$")
        ax.set_ylabel(r"\textrm{firing period (log scale)}", usetex=True)
        ax.set_xlim(results[0]["r"][0], results[0]["r"][-1])
        ax.set_xticks((0.1, 0.5, 1.0, 1.5))
        ax.set_yscale("log")
        ax.set_ylim(65, 1200)
        ax.set_yticks((100, 200, 500, 1000))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[["top", "right"]].set_visible(False)
        destination = output_directory(9) / "Fig9.pdf"
        use_latex_for_math(fig)
        fig.savefig(destination)
        plt.close(fig)
    print(destination)


def main():
    results = [calculate_periods(excess) for excess in EXCESS_CURRENTS]
    # Confirm convergence at every sampled resistance, not just at a single r.
    errors = np.array([result["relative_error"] for result in results])
    if not np.all(np.diff(errors, axis=0) < 0):
        raise RuntimeError("Relative asymptotic error did not decrease at every r.")
    destination = output_directory(9)
    columns = ("r", "I0", "rheobase", "mu", "numerical", "asymptotic", "relative_error")
    np.savetxt(destination / "period_convergence.csv",
               np.vstack([np.column_stack([result[key] for key in columns])
                          for result in results]),
               delimiter=",", header=",".join(columns), comments="")
    validation = dict(
        b=0.4, c=0.1, reset=0.0, threshold=2.5,
        r_min=0.1, r_max=1.6, r_samples=401,
        relative_error_definition="abs(T_asymptotic - T_numerical) / T_numerical",
        relative_error_decreases_at_every_r=True,
        conditions=[dict(excess_current=excess,
                         max_relative_error=float(result["relative_error"].max()),
                         max_relative_tolerance_change=result["tolerance_change"])
                    for excess, result in zip(EXCESS_CURRENTS, results)],
    )
    (destination / "period_convergence_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n")
    plot_periods(results)


if __name__ == "__main__":
    main()
