#!/bin/bash
# Pre-return on the neighbours structured 45 and unstructured 64 with drinking and eating logged per follow step
# (water_gain_k, food_gain_k; intervene.py from 18c7091), five seeds at 2,000 (Woody, CPU; 15 October; results tree
# III.1.h). Fig. 4d moves to the share whose first drink comes at the main water by 4 steps after the turn
# (prereturn.first_drink_at_home), for thirst 12 and 4 and satiety 4 steps before the turn; structured 64
# (2026-10-12_prereturn_consumption_home_retention.sh, 2026-10-15_prereturn_consumption_satiety.sh) and unstructured
# 45 (prereturn_u45_1075982) have the per-step gains, these two maps do not. Designs, read-outs and collection seeds as
# in the runs Fig. 4d reads, so the events are theirs:
#   seed 1   thirst 12: 2026-10-05_trained_2000.sh (seed0 + 50: s45 4150, u64 4250);
#            thirst 4, satiety 4: 2026-10-06_prereturn_neighbours.sh (s45 4301, 4302; u64 4401, 4402);
#            read-outs trained2000_fa99519/readouts;
#   seeds 2-5  2026-10-08_prereturn_core_seeds.sh (seed0 + 10 s + k, s45 7100, u64 7200; k = 1 thirst 12, 2 thirst 4,
#            3 satiety 4); read-outs prereturn_core_c302344/readouts.
# The thirst arms on structured 64 needed about 30 h for 8,000 episodes, so every shard gets its continuation at once
# (mt2_continue_tinyfat.slurm, afterany; a finished first job leaves nothing to do). Same cluster as the other
# per-step reruns (Woody). Run on the Woody frontend. DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO1=$W/trained2000_fa99519/readouts; ROA=$W/prereturn_core_c302344/readouts
IV=$W/interventions/prereturn_consumption_maps_$V
[[ -n "${DRY:-}" || ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p $IV
JOBS=$IV/submitted_jobs.txt; [[ -n "${DRY:-}" ]] || : > $JOBS
VARIANTS="water_thirst_lead12:12:10 water_thirst_lead4:4:10 water_satiety_lead4:4:95"
for spec in structds_tiles0045:s45:4150:4300:7100 unstr_tiles0064:u64:4250:4400:7200; do
  IFS=: read map tag seed12 seedn seed0 <<< "$spec"
  for s in 1 2 3 4 5; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    if (( s == 1 )); then ro=$RO1/${run}_readout_c.npz; else ro=$ROA/${run}_readout_c.npz; fi
    [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro ]] \
      || { echo "ERROR: checkpoint, config or read-out missing for $run" >&2; exit 1; }
    k=0
    for v in $VARIANTS; do
      IFS=: read name lead value <<< "$v"; k=$((k + 1))
      if (( s == 1 )); then
        if [[ $name == water_thirst_lead12 ]]; then seed=$seed12; else seed=$((seedn + k - 1)); fi
      else
        seed=$((seed0 + 10 * s + k))
      fi
      out=$IV/${run}_002000_$name.csv
      [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
      args=(--experiment obs_patch --patch-steps 16 --patch-value $value --edit-target water_offset
            --eligibility pre_return --lead-steps $lead --replay --collection-seed $seed --run-id $run --ckp 2000
            --config-path $cfg --runs-dir $RUNS --debug --readout $ro --follow-steps 24 --needs thirsty,hungry,fed
            --episodes 8000 --intervene-prob 0.9 --out-csv $out)
      if [[ -n "${DRY:-}" ]]; then echo "[pc_${tag}s${s}_$name] seed $seed ro ${ro##*/mt2/}" >&2; continue; fi
      j=$(sbatch --parsable --job-name=pc_${tag}s${s}_$name scripts/cluster/mt2_intervene_tinyfat.slurm "${args[@]}"); j=${j%;*}
      echo "pc_${tag}s${s}_$name $j woody" >> $JOBS
      log=$(scontrol show job "$j" | grep -o "StdOut=[^ ]*" | cut -d= -f2)
      [[ -n $log ]] || { echo "ERROR: no log path for job $j" >&2; exit 1; }
      c=$(sbatch --parsable --dependency=afterany:$j --job-name=pc_${tag}s${s}_${name}_cont \
          scripts/cluster/mt2_continue_tinyfat.slurm "$log" "${args[@]}"); c=${c%;*}
      echo "pc_${tag}s${s}_${name}_cont $c woody" >> $JOBS
    done
  done
done
[[ -n "${DRY:-}" ]] || echo "submitted $(wc -l < $JOBS) jobs on Woody (list: $JOBS): $IV" >&2
