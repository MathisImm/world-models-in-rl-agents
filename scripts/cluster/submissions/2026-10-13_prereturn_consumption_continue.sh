#!/bin/bash
# Continuations for the pre-return shards with per-step consumption (2026-10-12_prereturn_consumption_home_retention.sh;
# interventions/prereturn_consumption_2b49264) still running on Woody on 13 October, 16 h into the 24 h limit with
# 3,280-5,696 of 8,000 episodes (results tree III.1.g). As 2026-10-09_prereturn_core_continue.sh: each continuation
# waits for its first job (afterany), then reads that job's log (mt2_continue_tinyfat.slurm); a first job that finished
# leaves nothing to do, a stopped one is continued from the episode it reached into <shard>_from<K>.csv, with the first
# job's own arguments and seeds. Same cluster as the first jobs (Woody). Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
echo "commit $(git rev-parse --short HEAD)"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
IV=$W/interventions/prereturn_consumption_2b49264; CONT=$IV/continuation_jobs.txt
[[ ! -e $CONT ]] || { echo "ERROR: $CONT exists: already submitted" >&2; exit 1; }
: > "$CONT"
while read -r name id _; do
  [[ $name == pc_* ]] || continue
  state=$(sacct -j "$id" -X -n -P -o State | head -1)
  if [[ $state == COMPLETED ]]; then echo "$name ($id) completed: nothing to continue"; continue; fi
  [[ $state == RUNNING || $state == PENDING ]] || { echo "ERROR: job $id is $state; continue it with continue_shards.py" >&2; exit 1; }
  info=$(scontrol show job "$id")
  log=$(grep -o "StdOut=[^ ]*" <<< "$info" | cut -d= -f2)
  submit=$(sacct -j "$id" -X -P -n -o SubmitLine)
  [[ $submit == *mt2_intervene_tinyfat.slurm* ]] || { echo "ERROR: job $id is not an intervention job" >&2; exit 1; }
  args=${submit#*mt2_intervene_tinyfat.slurm }
  # shellcheck disable=SC2086  # the submit line's own words, as Slurm recorded them
  cont=$(sbatch --parsable --dependency=afterany:"$id" --job-name="${name}_cont" \
    scripts/cluster/mt2_continue_tinyfat.slurm "$log" $args)
  echo "${name}_cont ${cont%;*} woody" >> "$CONT"
  echo "$name: after $id -> continuation job ${cont%;*}"
done < "$IV/submitted_jobs.txt"
