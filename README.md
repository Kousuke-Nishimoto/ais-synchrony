# Reproduction of numerical results for AIS relocation and neuronal synchrony

This package accompanies **Distal relocation of the axon initial segment enhances neuronal excitability while suppressing network synchrony**. It contains the simulation, analysis, and plotting code used to reproduce the quantitative results presented in the manuscript, along with the archived AIS voltage traces for Figure 5.

## License

The code and Figure 5 NPZ dataset are provided under the [MIT License](LICENSE).

## Setup

The reference environment uses Linux x86-64 and Python 3.12.11. `requirements.txt` pins NEURON 8.2.7, NumPy, SciPy, Matplotlib, and pandas. NEURON's built-in `hh`, `pas`, and `Exp2Syn` mechanisms cover the multicompartment simulations.

Install LaTeX, `dvipng`, and the Computer Modern and Latin Modern fonts for plot labels.

```bash
git clone https://github.com/Kousuke-Nishimoto/ais-synchrony.git
cd ais-synchrony
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Generate the numerical figure panels

```bash
# Generate one figure from the bundled recordings.
.venv/bin/python figure_05.py

# Generate all numerical figure panels.
.venv/bin/python build.py
```

The scripts write PDFs and numerical results under `outputs/figure_XX/`. Figures 1, 2, 4, 7, and 8 use four workers for independent simulation conditions. Allow time for the full simulations, especially the multicompartment sweeps in Figures 1 and 2.

| Manuscript figure | Numerical panels | Entry point |
| --- | --- | --- |
| 1 | B–C | `figure_01.py` |
| 2 | A–D | `figure_02.py` |
| 3 | A, C | `figure_03.py` |
| 4 | A–B | `figure_04.py` |
| 5 | A–B | `figure_05.py` |
| 6 | B–H | `figure_06.py` |
| 7 | A–C | `figure_07.py` |
| 8 | A–B | `figure_08.py` |
| A1 (appendix) | Whole figure | `figure_09.py` |

## Figure 5 recordings and STTC

`data/figure_05/trials/` contains 610 trials for 61 soma–AIS gaps from 10 to 70 μm, with 10 seeds per gap. Each NPZ contains a 900–1000 ms AIS voltage excerpt for 64 neurons, with its trial identifier, seed, and recording end time. The four raster panels use trial index 1 at 10, 30, 50, and 70 μm. `data/figure_05/sources.json` records the provenance and paths of those trials.

`figure_05.py` verifies all 610 inputs against `trials.sha256`. It detects AIS peaks at or above 0 mV and computes the spike time tiling coefficient (STTC) for all neuron pairs in the same 900–1000 ms interval, using a coincidence window of ±0.1 ms. The trial-level mean STTC is written to `outputs/figure_05/trials.csv`. Figure 5B and `outputs/figure_05/sttc_summary.csv` report the mean and standard error across ten trials at each gap.

```bash
(cd data/figure_05 && sha256sum -c trials.sha256)
```

## Run new simulations for Figure 5

The simulation uses 64 all-to-all excitatory neurons with 0.0004 μS synaptic conductance, random dendrite targets, and a coupling onset at 50 ms. Job index `0` through `609` maps to `gap = 10 + index // 10` and `trial = index % 10`. The simulation ends at about 1100 ms and saves the 900–1000 ms voltage excerpt. Each new NPZ records actual simulator parameters and the source file hashes in `metadata_json`.

```bash
# Run one trial, at gap 10 μm and trial index 0.
.venv/bin/python simulate_figure_05.py 0

# Run all trials and collect the results locally with four workers.
N_WORKERS=4 bash run_figure_05.sh

# Collect a complete set of trial outputs.
bash run_figure_05.sh collect
```

For Slurm, submit from the package directory and set the resources for your cluster. The example requests eight CPUs on one node. Set `FIGURE_05_WALL_TIME` and any required partition, account, and memory options for your allocation. Time one trial first to estimate the wall time for the full batch.

```bash
sbatch --cpus-per-task=8 --time="${FIGURE_05_WALL_TIME:?Set a wall time for your cluster}" run_figure_05.sh simulate
```

The launcher defaults to the Slurm CPU allocation on a compute node and to one worker for local runs. Set `FIGURE_05_DIR` when submitting from another directory and `PYTHON_BIN` to select a Python executable. Individual simulations can also be submitted as a Slurm job array by passing `"$SLURM_ARRAY_TASK_ID"` to `simulate_figure_05.py`.

New trial files go to `outputs/figure_05/trials/`. After all 610 trials have finished, `collect_figure_05.py` computes STTC from their saved voltage excerpts and writes the figures and tables to `outputs/figure_05/recomputed/`.

## Simulation settings by figure

- **Figure 1.** Gap sweep from 10 to 70 μm in 5 μm steps. In panel B, the four displayed gaps are 10, 30, 50, and 70 μm, and currents are 0.135, 0.140, 0.145, 0.150, and 0.155 nA. The stimulus begins at 100 ms and the simulation ends at 200 ms. Panel B shows the first 20 ms after stimulus onset. Panel C defines a spike as a terminal peak at or above 0 mV and bisects 0–1 nA to a tolerance of 10⁻⁵ nA.
- **Figure 2A–B.** The sustained somatic input is 0.9 nA and the run lasts 500 ms. The AIS peak finder uses a height of −20 mV, prominence of 5 mV, and minimum spacing of 2 ms. After confirming at least ten peaks, the code averages the intervals between the final five peaks. Panel A aligns traces to the first spike after 250 ms.
- **Figure 2C–D.** The 300 ms baseline uses a 0.9 nA input. The second-to-last local AIS maximum after 100 ms sets the reference without a peak-height or prominence threshold. A 70 nA pulse lasting 0.02 ms probes the refractory interval. The terminal response must return below −20 mV, cross −20 mV upward, and peak at or above 0 mV. For terminal reference time τ and pulse delay d, the acceptance window is τ+d+0.1 to τ+d+5 ms, with the response at least 0.1 ms earlier than the next unperturbed peak. Panel D searches delays starting at zero in 0.02 ms steps. Panel C uses 10, 30, 50, and 70 μm gaps, delays of 5.7, 5.9, 6.1, 6.3, and 6.5 ms, and a −2 to 12 ms display window.
- **Figure 3.** The somatic current is 0.9 nA and the run lasts 100 ms. Panel A shows 50–80 ms at a 10 μm gap. Axial current is the voltage difference between the AIS entrance node and the first segment divided by the axial resistance. Panel C divides the 50–100 ms interval at voltage crossings and plots the absolute values of the time-weighted phase means.
- **Figure 4.** Two cells receive 0.9 nA with a 0.02 ms difference in onset. Coupling begins at 50 ms and the simulation ends at 250 ms. A total conductance of 0.0252 μS is distributed across four dendrites. `Exp2Syn` uses 0.5 and 2.9 ms time constants and a 2 ms delay. Panel A shows the 40 and 41 μm gaps from coupling onset through the next 100 ms. Panel B sweeps 35–45 μm in 0.5 μm steps and divides the absolute mean same-order spike-time difference after 150 ms by the uncoupled period.
- **Figures 6–8.** The two-compartment model uses forward Euler with step 0.01, threshold 2.5, reset at zero, constant input 3, quadratic coefficient 0.4, and constant term 0.1. Figure 6G integrates from reset and bisects input current over 0–1 to a tolerance of 10⁻⁵. It checks agreement between observation times 10,000 and 20,000, and plots the latter. A subthreshold trajectory can stop early if both voltage increments are below 10⁻¹³. The numerical results and comparison with the analytical curve are in `outputs/figure_06/rheobase_numerical.csv` and `rheobase_validation.json`.
- **Figure 7.** The refractory interval equals 40% of the uncoupled period, using eight iterations. The display values of resistance are 1.0, 1.3, and 1.4. The coupling pulse area is 8 with delay 1.9, coupling starts at 5, and the simulation ends at 200. The analysis interval is 150–200. The resistance sweep in panels B and C covers 1.00 to 1.60 in steps of 0.02.
- **Figure 8.** A network of 100 all-to-all coupled cells uses the same refractory rule. Coupling starts at 20, the simulation ends at 100, and each resistance has ten trials. STTC uses 80–100 and a ±0.1 window. The displayed rasters cover 80–90.
- **Figure A1.** The DOP853 integration compares threshold crossing times with the asymptotic period for 401 resistance values from 0.1 to 1.6 and excess currents of 10⁻², 10⁻³, and 10⁻⁴. All three conditions appear on logarithmic period axes. The script also records the effect of tightening the integration tolerances.

Figures 1–5 share the morphology in `_multicompartment.py`. The model has four dendrites, an AIS length of 30 μm, axial resistivity of 100 Ω cm, and a temperature of 6.3 °C. The accompanying simulation code uses an initial membrane potential of −70 mV, a 0.02 ms time step, and a terminal capacitance of 1 μF/cm².
