#!/bin/bash
# Moves two job families still pending on TinyFat to Woody (13 October): TinyFat's nodes were all allocated, with ~470
# of our jobs queued behind them, while Woody had 21 idle 4-core nodes. Both families already ran their 2,000 points
# on Woody, so after the move each runs on one cluster:
#   rt_  retention over training on four maps (2026-10-12_retention_training_maps.sh; retention_training_maps_45cb2dd)
#   op_  observation patch over training (2026-10-12_obs_patch_consumption.sh; interventions/obs_consumption_f97ef5e)
# Every job of the two runs' TinyFat part is moved unchanged (same arguments, same output files), only without its
# read-out dependency, which has to be satisfied: the read-out file each job reads must exist. The path fade over
# training (pt_) and the u45 pre-return (pr_) stay on TinyFat.
# Two parts, as the runs themselves: `tinyfat` (on the TinyFat frontend) cancels the jobs that are still pending
# (scancel --state=PENDING, so a job that has started in the meantime keeps running there and is not moved) and writes
# the moved jobs to <run>/woody_moved_specs.txt; `woody` (on the Woody frontend, afterwards, same commit) submits them
# there with 4 CPUs (Woody's nodes; the analysis job asks for 8).
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
DIRS=($W/retention_training_maps_45cb2dd $W/interventions/obs_consumption_f97ef5e)
JOBFILES=(tinyfat_jobs.txt submitted_jobs.txt)   # the TinyFat part's job list in each run
if [[ $PART == woody ]]; then
  for d in "${DIRS[@]}"; do
    SPECS=$d/woody_moved_specs.txt
    [[ -f $SPECS ]] || { echo "ERROR: $SPECS missing: run the tinyfat part first" >&2; exit 1; }
    [[ ! -s $d/woody_moved_jobs.txt ]] || { echo "ERROR: $d/woody_moved_jobs.txt exists: already submitted" >&2; exit 1; }
  done
  for d in "${DIRS[@]}"; do
    n=0
    while read -r name args; do
      # shellcheck disable=SC2086  # the planned job's own words
      j=$(sbatch --parsable --cpus-per-task=4 --job-name=$name $args); echo "$name ${j%;*} woody" >> "$d/woody_moved_jobs.txt"
      n=$((n + 1))
    done < "$d/woody_moved_specs.txt"
    echo "submitted $n jobs on Woody -> $d"
  done
  exit 0
fi
[[ $PART == tinyfat ]] || { echo "ERROR: part must be tinyfat or woody" >&2; exit 2; }
git pull -q --ff-only
echo "commit $(git rev-parse --short HEAD)"
for k in "${!DIRS[@]}"; do
  d=${DIRS[$k]}; jf=$d/${JOBFILES[$k]}; plan=$d/tinyfat_plan.txt
  for f in $jf $plan; do [[ -f $f ]] || { echo "ERROR: $f missing" >&2; exit 1; }; done
  [[ ! -e $d/woody_moved_specs.txt ]] || { echo "ERROR: $d/woody_moved_specs.txt exists: already moved" >&2; exit 1; }
  # every planned job's read-out must exist before any job is cancelled
  while read -r name dep args; do
    ro=$(awk '{for (i = 1; i < NF; i++) if ($i == "--readout") print $(i + 1)}' <<< "$args")
    [[ -n $ro && -f $ro ]] || { echo "ERROR: $name: read-out ${ro:-(none)} missing; not moved" >&2; exit 1; }
  done < "$plan"
done
for k in "${!DIRS[@]}"; do
  d=${DIRS[$k]}; jf=$d/${JOBFILES[$k]}; plan=$d/tinyfat_plan.txt
  ids=$(awk '{print $2}' "$jf" | paste -sd,)
  scancel.tinyfat --state=PENDING ${ids//,/ }   # ids as arguments (scancel has no --jobs)
  # jobs still queued now had started: they stay on TinyFat; every other job of the list is moved unless it finished
  left=$(squeue.tinyfat -h -j "$ids" -o "%i" | paste -sd' ')
  : > "$d/woody_moved_specs.txt"; moved=0; kept=0
  while read -r name id _; do
    if [[ " $left " == *" $id "* ]]; then echo "$name ($id) had started: stays on TinyFat" >&2; kept=$((kept + 1)); continue; fi
    state=$(sacct -M tinyfat -j "$id" -X -n -P -o State | head -1)
    if [[ $state != CANCELLED* ]]; then echo "$name ($id) is $state: not moved" >&2; kept=$((kept + 1)); continue; fi
    args=$(awk -v n="$name" '$1 == n {$1 = ""; $2 = ""; sub(/^  /, ""); print; exit}' "$plan")
    [[ -n $args ]] || { echo "ERROR: $name not in $plan" >&2; exit 1; }
    echo "$name $args" >> "$d/woody_moved_specs.txt"; moved=$((moved + 1))
  done < "$jf"
  echo "$d: $moved jobs cancelled on TinyFat and planned for Woody, $kept stay"
done
