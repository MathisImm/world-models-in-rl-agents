#!/bin/bash
# Moves the jobs of one run that are still pending on TinyFat to Woody, unchanged (13 October 2026; generalises
# submissions/2026-10-13_move_to_woody.sh and 2026-10-13_move_path_fade_to_woody.sh).
#
#   move_pending_to_woody.sh tinyfat <run dir under MT2_WORK> <job-name regex> <label>
#   move_pending_to_woody.sh woody   <run dir under MT2_WORK> <job-name regex> <label> [--continue]
#
# tinyfat (on the TinyFat frontend): reads <run>/submitted_jobs.txt ("name id" per line), takes the jobs whose name
# matches the regex, checks each one's read-outs exist (--readout, --readout-h: the dependency it waited for), cancels
# those still pending (scancel --state=PENDING, so a job that has started in the meantime stays on TinyFat) and writes
# the cancelled ones, with the submit line Slurm recorded for them, to <run>/woody_moved_<label>.txt.
# woody (on the Woody frontend, afterwards): submits them there with 4 CPUs; with --continue each intervention job also
# gets a deferred continuation (mt2_continue_tinyfat.slurm, afterany), which completes the episodes a job stopped by the
# 24 h limit did not reach and does nothing after a job that finished. Job ids go to <run>/woody_moved_<label>_jobs.txt.
# A pending continuation (mt2_continue_tinyfat.slurm) moves as it is, without --continue (28 November 2026). Moving an
# intervention job leaves its TinyFat continuation waiting on a cancelled job: cancel that one by name afterwards.
# Nothing is overwritten: an existing specs or jobs file stops the script.
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody <run dir> <name regex> <label> [--continue]}
RUN=${2:?run dir under MT2_WORK}; RX=${3:?job-name regex}; LABEL=${4:?label}; CONT=${5:-}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
D=$W/$RUN; SPECS=$D/woody_moved_$LABEL.txt; JOBS=$D/woody_moved_${LABEL}_jobs.txt
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm; ANS=scripts/cluster/mt2_analysis_tinyfat.slurm
CNS=scripts/cluster/mt2_continue_tinyfat.slurm
[[ -z $CONT || $CONT == --continue ]] || { echo "ERROR: fifth argument must be --continue" >&2; exit 2; }
if [[ $PART == woody ]]; then
  [[ -f $SPECS ]] || { echo "ERROR: $SPECS missing: run the tinyfat part first" >&2; exit 1; }
  [[ ! -e $JOBS ]] || { echo "ERROR: $JOBS exists: already submitted" >&2; exit 1; }
  : > "$JOBS"; n=0
  while read -r name args; do
    # shellcheck disable=SC2086  # the job's own words
    j=$(sbatch --parsable --cpus-per-task=4 --job-name=$name $args); j=${j%;*}
    echo "$name $j woody" >> "$JOBS"; n=$((n + 1))
    if [[ -n $CONT ]]; then
      [[ $args == "$IVS "* ]] || { echo "ERROR: $name is not an intervention job (a continuation needs none); --continue does not apply" >&2; exit 1; }
      log=$(scontrol show job "$j" | grep -o "StdOut=[^ ]*" | cut -d= -f2)
      # shellcheck disable=SC2086
      c=$(sbatch --parsable --dependency=afterany:"$j" --job-name="${name}_cont" \
        scripts/cluster/mt2_continue_tinyfat.slurm "$log" ${args#"$IVS "})
      echo "${name}_cont ${c%;*} woody" >> "$JOBS"
    fi
  done < "$SPECS"
  echo "submitted $n jobs on Woody${CONT:+ with continuations} -> $JOBS"; exit 0
fi
[[ $PART == tinyfat ]] || { echo "ERROR: part must be tinyfat or woody" >&2; exit 2; }
[[ -f $D/submitted_jobs.txt ]] || { echo "ERROR: $D/submitted_jobs.txt missing" >&2; exit 1; }
[[ ! -e $SPECS ]] || { echo "ERROR: $SPECS exists: already moved" >&2; exit 1; }
PLAN=$(mktemp -p "$D" .move_plan.XXXX); trap 'rm -f "$PLAN"' EXIT
while read -r name id _; do
  [[ $name =~ $RX ]] || continue
  [[ -n $(squeue.tinyfat -h -j "$id" -t PENDING -o "%i" 2>/dev/null) ]] || continue   # only jobs still waiting
  submit=$(sacct -M tinyfat -j "$id" -X -P -n -o SubmitLine)
  if [[ $submit == *"$IVS "* ]]; then args="$IVS ${submit#*$IVS }"
  elif [[ $submit == *"$ANS "* ]]; then args="$ANS ${submit#*$ANS }"
  elif [[ $submit == *"$CNS "* ]]; then args="$CNS ${submit#*$CNS }"   # a continuation: its first job's log, then its args
  else echo "ERROR: $name ($id): neither an intervention, an analysis nor a continuation job" >&2; exit 1; fi
  for flag in --readout --readout-h; do
    v=$(awk -v f=$flag '{for (i = 1; i < NF; i++) if ($i == f) print $(i + 1)}' <<< "$args")
    [[ -z $v || -f $v ]] || { echo "ERROR: $name: $v missing; not moved" >&2; exit 1; }
  done
  echo "$name $id $args" >> "$PLAN"
done < "$D/submitted_jobs.txt"
[[ -s $PLAN ]] || { echo "ERROR: no pending job of $RUN matches $RX" >&2; exit 1; }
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
echo "$RUN: $moved jobs cancelled on TinyFat and planned for Woody ($SPECS), $kept stay"
