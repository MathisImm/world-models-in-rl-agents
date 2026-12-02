#!/bin/bash -l
#SBATCH --job-name=mt2_intervene
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=../logs/mt2/intervene_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
#
# Interventions on the recurrent state (collection/intervene.py) on TinyFat, CPU only: rollouts of a frozen
# policy in which paired agents exchange their states or a counterfactual value is written into the
# state. Every argument is passed through; the device is set here. Submit with sbatch.tinyfat:
#
#   sbatch.tinyfat --job-name=swap_s64 scripts/cluster/mt2_intervene_tinyfat.slurm \
#       --experiment swap --run-id mt2_s64_structds_tiles0064_s1 --ckp 2000 --runs-dir <runs> \
#       --config-path configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml --episodes 200 --collection-seed 11 \
#       --out-csv <root>/interventions/mt2_s64_structds_tiles0064_s1_swap.csv
#
# Maps are generated in the job's $TMPDIR (deterministic), so a resubmitted job regenerates them. --maps-dir is set
# here: passed at submission, "$TMPDIR" reached the job unexpanded and the maps landed in a directory literally named
# $TMPDIR inside the repository checkout, shared by concurrent jobs.
# 4 CPUs and 16 GB: an intervention uses about 0.5 GB and gains nothing from more threads (the environment step is
# single-threaded), so the jobs also fit Woody's 4-core kl/sl nodes.
set -euo pipefail
unset SLURM_EXPORT_ENV
for arg in "$@"; do
    case "$arg" in
        --device|--device=*|--maps-dir|--maps-dir=*) echo "ERROR: $arg is set by this script" >&2; exit 2 ;;
    esac
done

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
TIMER=()  # resource report where GNU time exists (Woody work nodes have none)
[[ -x /usr/bin/time ]] && TIMER=(/usr/bin/time -v)
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git describe --always --dirty) start=$(date -Iseconds)"
[[ -n "${TMPDIR:-}" && -d "$TMPDIR" ]] || { echo "ERROR: no job TMPDIR" >&2; exit 2; }
"${TIMER[@]}" python -m rlmt_repro.collection.intervene "$@" --device cpu --maps-dir "$TMPDIR/maps"
echo "end=$(date -Iseconds)"
