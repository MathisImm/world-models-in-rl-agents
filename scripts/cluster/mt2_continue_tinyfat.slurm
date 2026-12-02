#!/bin/bash -l
#SBATCH --job-name=mt2_continue
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=../logs/mt2/intervene_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
#
# A continuation queued while the first intervention job still runs. Submit it with
# --dependency=afterany:<first job>; the first argument is that job's log, the rest are its own intervene arguments:
#
#   sbatch.tinyfat --dependency=afterany:<id> --job-name=<name>_cont scripts/cluster/mt2_continue_tinyfat.slurm \
#       <log of the first job> <the first job's intervene arguments>
#
# When it starts, continue_shards.py --resume-from-log reads the log: a finished first job leaves nothing to do; a
# stopped one is continued from the episode it reached, into <shard>_from<K>.csv, exactly as continue_shards.py does
# for jobs that have already stopped. The log line "continuation of <log>: episodes K-(N-1) -> <csv>" is what
# shard_status.py reads to find the file. Resources as mt2_intervene_tinyfat.slurm.
set -euo pipefail
unset SLURM_EXPORT_ENV
[[ $# -ge 2 ]] || { echo "ERROR: usage: <log of the first job> <intervene arguments>" >&2; exit 2; }
FIRST_LOG=$1; shift
for arg in "$@"; do
    case "$arg" in
        --device|--device=*|--maps-dir|--maps-dir=*|--first-episode|--first-episode=*)
            echo "ERROR: $arg is set by this script" >&2; exit 2 ;;
    esac
done

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git describe --always --dirty) start=$(date -Iseconds)"
OUT=$(python scripts/cluster/continue_shards.py --resume-from-log "$FIRST_LOG" -- "$@")   # a refusal stops the job
if [[ -z "$OUT" ]]; then
    echo "end=$(date -Iseconds)"
    exit 0
fi
mapfile -t ARGS <<< "$OUT"
TIMER=()  # resource report where GNU time exists (Woody work nodes have none)
[[ -x /usr/bin/time ]] && TIMER=(/usr/bin/time -v)
[[ -n "${TMPDIR:-}" && -d "$TMPDIR" ]] || { echo "ERROR: no job TMPDIR" >&2; exit 2; }
"${TIMER[@]}" python -m rlmt_repro.collection.intervene "${ARGS[@]}" --device cpu --maps-dir "$TMPDIR/maps"
echo "end=$(date -Iseconds)"
