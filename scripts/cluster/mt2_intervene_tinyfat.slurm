#!/bin/bash -l
#SBATCH --job-name=mt2_intervene
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=<CLUSTER_HOME>/logs/mt2/intervene_%x_%j.log
#SBATCH --export=NONE
#
# Causal interventions on the recurrent state (collection/intervene.py) on TinyFat, CPU only: rollouts of a frozen
# policy in which paired agents exchange their states (experiment E) or a counterfactual value is written into the
# state (experiment A). Every argument is passed through; the device is set here. Submit with sbatch.tinyfat:
#
#   sbatch.tinyfat --job-name=swap_273 scripts/cluster/mt2_intervene_tinyfat.slurm \
#       --experiment swap --run-id chain_job_273 --ckp 10000 --runs-dir <runs> \
#       --config-path artifacts/configs/chain_job_273_config.yaml --episodes 200 --collection-seed 11 \
#       --out-csv <root>/interventions/chain_job_273_swap.csv
#
# Maps are generated in the job's $TMPDIR (deterministic), so a resubmitted job regenerates them. --maps-dir is set
# here: passed at submission, "$TMPDIR" reached the job unexpanded and the maps landed in a directory literally named
# $TMPDIR inside the repository checkout, shared by concurrent jobs.
# 4 CPUs and 16 GB (2026-10-07): an intervention uses about 0.5 GB and gains nothing from more threads (the environment
# step is single-threaded; a pre-return took 8-9 h on 8 CPUs and 12 h on 24). So the jobs also fit Woody's 4-core
# kl/sl nodes, which ran a water-fade shard at ~59 episodes per minute against ~37 on an 8-CPU icx share.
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
"${TIMER[@]}" python -m rlmt_repro.collection.intervene "$@" --device cpu --maps-dir "$TMPDIR/maps"
echo "end=$(date -Iseconds)"
