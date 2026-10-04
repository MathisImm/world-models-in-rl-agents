#!/bin/bash -l
#SBATCH --job-name=mt2_dynamics
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=<CLUSTER_HOME>/logs/mt2/dynamics_%x_%j.log
#SBATCH --export=NONE
#
# Linearised recurrent dynamics (collection/dynamics.py) on a CPU node: normal rollouts of a frozen policy; at sampled
# (agent, tick) pairs the agent's real LSTM step is re-run with small perturbations along the read-out axes. Runs on
# TinyFat (sbatch.tinyfat) or Woody (sbatch --partition=work --cpus-per-task=4); memory stays small because rows are
# written per episode. Every argument is passed through; the device and the maps directory are set here.
#
set -euo pipefail
unset SLURM_EXPORT_ENV
for arg in "$@"; do
    case "$arg" in
        --device|--device=*|--maps-dir|--maps-dir=*) echo "ERROR: $arg is set by this script" >&2; exit 2 ;;
    esac
done

REPO=<CLUSTER_HOME>/rl-mt-repro-mt2
source <WORK>/venvs/mt2/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
TIMER=()  # resource report where GNU time exists (Woody work nodes have none)
[[ -x /usr/bin/time ]] && TIMER=(/usr/bin/time -v)
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git describe --always --dirty) start=$(date -Iseconds)"
[[ -n "${TMPDIR:-}" && -d "$TMPDIR" ]] || { echo "ERROR: no job TMPDIR" >&2; exit 2; }
"${TIMER[@]}" python -m rlmt_repro.collection.dynamics "$@" --device cpu --maps-dir "$TMPDIR/maps"
echo "end=$(date -Iseconds)"
