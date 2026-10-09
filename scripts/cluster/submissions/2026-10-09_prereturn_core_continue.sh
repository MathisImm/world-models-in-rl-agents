#!/bin/bash
# Continuations for the seven pre-return design-A shards on unstructured 64 (prereturn_core_c302344) that were still
# running on 9 October, 22 h into TinyFat's 24 h limit with 5,521-7,852 of 8,000 episodes (results tree III.1.h).
# Each continuation waits for its first job (afterany) and then reads that job's log (mt2_continue_tinyfat.slurm):
# a first job that finished leaves nothing to do; a stopped one is continued from the episode it reached into
# <shard>_from<K>.csv, with the first job's own arguments and seeds, as continue_shards.py does for stopped jobs.
# Same cluster and partitions as the first jobs (2026-10-08_prereturn_core_seeds.sh).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
echo "commit $(git rev-parse --short HEAD)"
JOBS=(1550049 1550053 1550055 1550058 1550059 1550063 1550064)
for id in "${JOBS[@]}"; do
  info=$(scontrol -M tinyfat show job "$id")
  state=$(grep -o "JobState=[A-Z]*" <<< "$info" | cut -d= -f2)
  [[ $state == RUNNING || $state == PENDING ]] || { echo "ERROR: job $id is $state; continue it with continue_shards.py" >&2; exit 1; }
  name=$(grep -o "JobName=[^ ]*" <<< "$info" | cut -d= -f2)
  log=$(grep -o "StdOut=[^ ]*" <<< "$info" | cut -d= -f2)
  submit=$(sacct -M tinyfat -j "$id" -X -P -n -o SubmitLine)
  [[ $submit == *mt2_intervene_tinyfat.slurm* ]] || { echo "ERROR: job $id is not an intervention job" >&2; exit 1; }
  args=${submit#*mt2_intervene_tinyfat.slurm }
  # shellcheck disable=SC2086  # the submit line's own words, as Slurm recorded them
  cont=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --dependency=afterany:"$id" \
    --job-name="${name}_cont" scripts/cluster/mt2_continue_tinyfat.slurm "$log" $args)
  echo "$name: after $id -> continuation job $cont"
done
