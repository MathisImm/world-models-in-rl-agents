#!/bin/bash
# The pre-return patches on trips (Fig. 4b-d; --eligibility trip_turn; results tree III.1.j), the full re-collection
# after the pilots and their event check passed at 367a041 (23 November). One returned trip drawn at random per agent
# and episode, the patch 12 or 4 steps before its turn, scored against the trip's main water. Thirst 12 and 4 and
# satiety 4 steps before the turn, the four map types, five seeds at 2,000, 8,000 episodes each, as the runs they
# replace (Mathis, 23 Nov: 8,000 everywhere; the pilots' 1,000 gave ~3x the old rule's events per episode). Read-outs
# and collection seeds as the originals, so each job is its original's design with the trip turn:
#   structured 64     prereturn_consumption_2b49264 (thirst 12: 3000 + 100 s + 31; thirst 4: 7000 + 10 s + 1) and
#                     prereturn_consumption_satiety_faddb0c (satiety 4: 3000 + 100 s + 32); seeds2000_509ef6e read-outs;
#   structured 45,    prereturn_consumption_maps_b21ca1f: seed 1 thirst 12 4150 / 4250, thirst 4 and satiety 4
#   unstructured 64   4301-4302 / 4401-4402, trained2000_fa99519 read-outs; seeds 2-5 7100 / 7200 + 10 s + k
#                     (k = 1 thirst 12, 2 thirst 4, 3 satiety 4), prereturn_core_c302344 read-outs;
#   unstructured 45   prereturn_u45_1075982: 8500 + 10 s + k, neighbours_use_a778386 read-outs.
# The pilots took 65-78 min per 1,000 episodes on TinyFat (about 9-10.5 h for 8,000, under the 24 h limit); the other
# two maps had no pilot, so every job gets its continuation at once (mt2_continue_tinyfat.slurm, afterany; a finished
# first job leaves nothing to do). Run on the TinyFat frontend. DRY=1 prints the jobs instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 367a041 HEAD || { echo "ERROR: checkout lacks 367a041 (trip_turn on the fixed trips)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; LOGS=$HOME/logs/mt2
IV=$W/interventions/prereturn_trip_$V
[[ -n "${DRY:-}" || ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; [[ -n "${DRY:-}" ]] || : > "$JOBS"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
VARIANTS=("water_thirst_lead12 12 10" "water_thirst_lead4 4 10" "water_satiety_lead4 4 95")
n=0
for map in structds_tiles0064 structds_tiles0045 unstr_tiles0064 unstr_tiles0045; do
  for s in 1 2 3 4 5; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    case $map in
      structds_tiles0064) ro=$W/seeds2000_509ef6e/readouts ;;
      unstr_tiles0045) ro=$W/neighbours_use_a778386/readouts ;;
      *) if (( s == 1 )); then ro=$W/trained2000_fa99519/readouts; else ro=$W/prereturn_core_c302344/readouts; fi ;;
    esac
    ro=$ro/${run}_readout_c.npz
    [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro ]] \
      || { echo "ERROR: checkpoint, config or read-out missing for $run" >&2; exit 1; }
    k=0
    for v in "${VARIANTS[@]}"; do
      read -r name lead value <<< "$v"; k=$((k + 1))
      case $map in
        structds_tiles0064) seeds=($((3000 + 100 * s + 31)) $((7000 + 10 * s + 1)) $((3000 + 100 * s + 32))) ;;
        structds_tiles0045) if (( s == 1 )); then seeds=(4150 4301 4302); else seeds=($((7100 + 10 * s + 1)) $((7100 + 10 * s + 2)) $((7100 + 10 * s + 3))); fi ;;
        unstr_tiles0064) if (( s == 1 )); then seeds=(4250 4401 4402); else seeds=($((7200 + 10 * s + 1)) $((7200 + 10 * s + 2)) $((7200 + 10 * s + 3))); fi ;;
        unstr_tiles0045) seeds=($((8500 + 10 * s + 1)) $((8500 + 10 * s + 2)) $((8500 + 10 * s + 3))) ;;
      esac
      seed=${seeds[$((k - 1))]}
      out=$IV/${run}_002000_$name.csv
      [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
      args=(--experiment obs_patch --patch-steps 16 --patch-value $value --edit-target water_offset
            --eligibility trip_turn --lead-steps $lead --replay --collection-seed $seed --run-id $run --ckp 2000
            --config-path $cfg --runs-dir $RUNS --debug --readout $ro --follow-steps 24 --needs thirsty,hungry,fed
            --episodes 8000 --intervene-prob 0.9 --out-csv $out)
      tag=ptt_${map#*_tiles}${map%%_*}_s${s}_$name
      if [[ -n "${DRY:-}" ]]; then echo "[$tag] seed $seed ro ${ro#$W/}" >&2; n=$((n + 1)); continue; fi
      j=$("${SB[@]}" --job-name=$tag scripts/cluster/mt2_intervene_tinyfat.slurm "${args[@]}"); j=${j%;*}
      echo "$tag $j" >> "$JOBS"
      c=$("${SB[@]}" --dependency=afterany:$j --job-name=${tag}_cont scripts/cluster/mt2_continue_tinyfat.slurm \
          "$LOGS/intervene_${tag}_$j.log" "${args[@]}"); c=${c%;*}
      echo "${tag}_cont $c" >> "$JOBS"; n=$((n + 1))
    done
  done
done
[[ -n "${DRY:-}" ]] && echo "$n jobs (dry run)" >&2 || echo "submitted $n jobs with their continuations -> $IV (list: $JOBS)" >&2
