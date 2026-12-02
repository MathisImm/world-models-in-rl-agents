#!/bin/bash -l
#
# Convert one pool's observations to int16 next to it (scripts/mt2/convert_pool_int16.py); the original is untouched.
#
#   sbatch --constraint=icx --job-name=i16_<name> scripts/cluster/mt2_convert_int16.slurm <.../episodes/<run>_<ckp>>
#
#SBATCH --job-name=mt2_int16
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=../logs/mt2/int16_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
DIR=${1:?the episodes directory that holds pool/}
[[ -d $DIR/pool ]] || { echo "ERROR: $DIR/pool missing" >&2; exit 1; }
REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
echo "dir=$DIR host=$(hostname) commit=$(git describe --always --dirty) start=$(date -Iseconds)"
python scripts/mt2/convert_pool_int16.py --pool "$DIR/pool" --out "$DIR/pool_int16"
echo "end=$(date -Iseconds)"
