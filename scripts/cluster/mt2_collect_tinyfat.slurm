#!/bin/bash -l
#SBATCH --job-name=mt2_collect
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=../logs/mt2/collect_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
#
# Collect probe episodes (collection/collect_episodes.py) on TinyFat, CPU only. Submit from the TinyGPU/TinyFat
# frontend with sbatch.tinyfat:
#
#   sbatch.tinyfat --job-name=<name> scripts/cluster/mt2_collect_tinyfat.slurm \
#       RUN_ID CKP RUNS_DIR CONFIG OUT_ROOT EPISODES STATES_PER_LIFE FIXED_AGES COLLECTION_SEED MAP_SEED OBS_HISTORY
#
# RUNS_DIR/RUN_ID/model_<CKP>.pt is read; episodes go to OUT_ROOT/activations/episodes/<RUN_ID>_<CKP>/pool.
# MAP_SEED: "config" for configs with env.map_seed, otherwise the explicit base (0 = maps of the published runs).
# OBS_HISTORY: observations stored per record (current one last).
# Maps are generated in $TMPDIR (deterministic), so a resubmitted job regenerates them and skips finished episodes.
set -euo pipefail
unset SLURM_EXPORT_ENV

if [ "$#" -ne 11 ]; then
    echo "usage: RUN_ID CKP RUNS_DIR CONFIG OUT_ROOT EPISODES STATES_PER_LIFE FIXED_AGES COLLECTION_SEED MAP_SEED OBS_HISTORY" >&2
    exit 2
fi
RUN_ID=$1 CKP=$2 RUNS_DIR=$3 CONFIG=$4 OUT_ROOT=$5 EPISODES=$6 STATES=$7 FIXED_AGES=$8 SEED=$9 MAP_SEED=${10} HISTORY=${11}

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
echo "run=$RUN_ID ckp=$CKP host=$(hostname) commit=$(git describe --always --dirty) start=$(date -Iseconds)"

ARGS=(--run-id "$RUN_ID" --ckp "$CKP" --runs-dir "$RUNS_DIR" --activations-dir "$OUT_ROOT/activations"
      --maps-dir "$TMPDIR/maps" --config-path "$CONFIG" --device cpu --episodes "$EPISODES"
      --states-per-life "$STATES" --fixed-ages "$FIXED_AGES" --collection-seed "$SEED" --obs-history "$HISTORY")
if [ "$MAP_SEED" != "config" ]; then
    ARGS+=(--map-seed "$MAP_SEED")
fi
TIMER=()  # resource report where GNU time exists (Woody work nodes have none)
[[ -x /usr/bin/time ]] && TIMER=(/usr/bin/time -v)
"${TIMER[@]}" python -m rlmt_repro.collection.collect_episodes "${ARGS[@]}"
echo "end=$(date -Iseconds) episodes=$(ls "$OUT_ROOT/activations/episodes/${RUN_ID}_$(printf %06d "$CKP")/pool" | grep -c '^episode_')"
