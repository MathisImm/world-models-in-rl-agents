#!/bin/bash
# Moves the path fade over training on the unstructured maps (u64, u45; 144 of the run's 252 fade jobs) from TinyFat to
# Woody (13 October), as 2026-10-13_move_to_woody.sh did for the retention and observation-patch jobs: TinyFat's nodes
# were all allocated and none of the run's fades had started. Whole maps are moved, so every network's four shards run
# on one cluster; structured 64 and 45 stay on TinyFat, which reaches them first. Run: 2026-10-12_use_over_training_maps.sh
# (interventions/use_training_maps_cf25f6a), whose read-outs (ro*_) have all been fitted on TinyFat.
# Each job is moved unchanged (its own submit line as Slurm recorded it, same output file), without its read-out
# dependency; the read-outs it reads must exist.
# Two parts: `tinyfat` (on the TinyFat frontend) cancels those jobs that are still pending (scancel --state=PENDING, so
# a job that has started in the meantime stays there) and writes the moved jobs to $IV/woody_moved_specs.txt; `woody`
# (on the Woody frontend, afterwards) submits them there.
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
IV=$W/interventions/use_training_maps_cf25f6a; SPECS=$IV/woody_moved_specs.txt; IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
if [[ $PART == woody ]]; then
  [[ -f $SPECS ]] || { echo "ERROR: $SPECS missing: run the tinyfat part first" >&2; exit 1; }
  [[ ! -s $IV/woody_moved_jobs.txt ]] || { echo "ERROR: $IV/woody_moved_jobs.txt exists: already submitted" >&2; exit 1; }
  n=0
  while read -r name args; do
    # shellcheck disable=SC2086  # the job's own words
    j=$(sbatch --parsable --job-name=$name $args); echo "$name ${j%;*} woody" >> "$IV/woody_moved_jobs.txt"; n=$((n + 1))
  done < "$SPECS"
  echo "submitted $n jobs on Woody -> $IV"; exit 0
fi
[[ $PART == tinyfat ]] || { echo "ERROR: part must be tinyfat or woody" >&2; exit 2; }
git pull -q --ff-only
echo "commit $(git rev-parse --short HEAD)"
JOBS=$IV/submitted_jobs.txt
[[ -f $JOBS ]] || { echo "ERROR: $JOBS missing" >&2; exit 1; }
[[ ! -e $SPECS ]] || { echo "ERROR: $SPECS exists: already moved" >&2; exit 1; }
PLAN=$(mktemp -p "$IV" .move_plan.XXXX); trap 'rm -f "$PLAN"' EXIT
# every job's submit line and read-outs checked before any job is cancelled
while read -r name id; do
  [[ $name == pt_u64s* || $name == pt_u45s* ]] || continue
  submit=$(sacct -M tinyfat -j "$id" -X -P -n -o SubmitLine)
  [[ $submit == *"$IVS "* ]] || { echo "ERROR: $name ($id) is not an intervention job" >&2; exit 1; }
  args="$IVS ${submit#*$IVS }"
  for flag in --readout --readout-h --out-csv; do
    v=$(awk -v f=$flag '{for (i = 1; i < NF; i++) if ($i == f) print $(i + 1)}' <<< "$args")
    [[ -n $v ]] || { echo "ERROR: $name: no $flag in its submit line" >&2; exit 1; }
    [[ $flag == --out-csv || -f $v ]] || { echo "ERROR: $name: $v missing; not moved" >&2; exit 1; }
  done
  echo "$name $id $args" >> "$PLAN"
done < "$JOBS"
(( $(wc -l < "$PLAN") == 144 )) || { echo "ERROR: expected 144 u64/u45 fade jobs, found $(wc -l < "$PLAN")" >&2; exit 1; }
ids=$(awk '{print $2}' "$PLAN" | paste -sd' ')
scancel.tinyfat --state=PENDING $ids
left=" $(squeue.tinyfat -h -j "${ids// /,}" -o "%i" | paste -sd' ') "
: > "$SPECS"; moved=0; kept=0
while read -r name id args; do
  if [[ $left == *" $id "* ]]; then echo "$name ($id) had started: stays on TinyFat" >&2; kept=$((kept + 1)); continue; fi
  state=$(sacct -M tinyfat -j "$id" -X -n -P -o State | head -1)
  if [[ $state != CANCELLED* ]]; then echo "$name ($id) is $state: not moved" >&2; kept=$((kept + 1)); continue; fi
  echo "$name $args" >> "$SPECS"; moved=$((moved + 1))
done < "$PLAN"
echo "$IV: $moved jobs cancelled on TinyFat and planned for Woody, $kept stay"
