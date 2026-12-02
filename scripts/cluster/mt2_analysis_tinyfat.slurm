#!/bin/bash -l
#SBATCH --job-name=mt2_analysis
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=../logs/mt2/analysis_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
#
# Run one scripts/analysis/*.py on a compute node. These read whole episode pools - 600 torch files and about a
# gigabyte per rung - and unpickling them is CPU-bound, so they belong in a job and not on a shared frontend.
#
#   sbatch.tinyfat scripts/cluster/mt2_analysis_tinyfat.slurm matched_probe.py --rung a:b:c ...
#
# The first argument is the script name inside scripts/analysis; everything after it is passed through untouched.
# Output goes to the job log, which is the record of the numbers.
#
set -euo pipefail
unset SLURM_EXPORT_ENV
[[ $# -ge 1 ]] || { echo "ERROR: name a script in scripts/analysis" >&2; exit 2; }
SCRIPT=$1; shift

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
[[ -f scripts/analysis/$SCRIPT ]] || { echo "ERROR: no scripts/analysis/$SCRIPT" >&2; exit 2; }
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git describe --always --dirty) start=$(date -Iseconds)"
python scripts/analysis/"$SCRIPT" "$@"
echo "end=$(date -Iseconds)"
