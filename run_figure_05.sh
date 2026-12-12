#!/bin/bash
#SBATCH --job-name=ais-figure-5
#SBATCH --ntasks=1

set -euo pipefail

usage() {
    printf 'Usage: %s [all|simulate|collect]\n' "$0"
}

mode="${1:-all}"
case "$mode" in
    all|simulate|collect) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

package_dir="${FIGURE_05_DIR:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}"
cd -- "$package_dir"
if [[ ! -f simulate_figure_05.py || ! -f collect_figure_05.py ]]; then
    printf 'Set FIGURE_05_DIR to the directory containing the Figure 5 scripts.\n' >&2
    exit 2
fi

python_bin="${PYTHON_BIN:-.venv/bin/python}"
allocated_workers="${SLURM_CPUS_PER_TASK:-1}"
workers="${N_WORKERS:-$allocated_workers}"

if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    printf 'N_WORKERS must be a positive integer.\n' >&2
    exit 2
fi
if [[ -n "${SLURM_JOB_ID:-}" ]] && (( workers > allocated_workers )); then
    printf 'N_WORKERS (%s) exceeds the allocated thread count (%s).\n' \
        "$workers" "$allocated_workers" >&2
    exit 2
fi
if ! command -v -- "$python_bin" > /dev/null; then
    printf 'Python environment not found: %s\n' "$python_bin" >&2
    exit 1
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ "$mode" == all || "$mode" == simulate ]]; then
    "$python_bin" -B -c 'from _support import require_neuron; require_neuron()'
    printf 'Running 610 simulations with %s concurrent processes.\n' "$workers"
    seq 0 609 | xargs -r -P "$workers" -n 1 "$python_bin" -B -u simulate_figure_05.py
fi

if [[ "$mode" == all || "$mode" == collect ]]; then
    printf 'Collecting results and drawing Figure 5.\n'
    "$python_bin" -B -u collect_figure_05.py
fi

printf 'Results saved under %s/outputs/figure_05\n' "$PWD"
