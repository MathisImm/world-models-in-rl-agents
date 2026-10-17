#!/bin/bash
# Pre-return, satiety patched 4 steps before the turn, with drinking and eating logged per follow step (water_gain_k,
# food_gain_k; intervene.py from 18c7091), on the trained structured-64 agents at 2,000, five seeds (Woody, CPU;
# 15 October; results tree III.1.g). Fig. 4a now draws, at every follow step, the share of events that have reached
# the main water and that have drunk (prereturn.curves); the thirst arms have per-step gains
# (2026-10-12_prereturn_consumption_home_retention.sh), the satiety arm of 2026-10-05_trained_2000.sh does not. Design,
# read-out and collection seed as there (3000 + 100 s + 32), so the events are those of the old satiety file and its
# closer_k columns can be checked against it. Same cluster as the thirst arms (Woody). The thirst arms needed about 30 h
# for 8,000 episodes, so every shard gets its continuation at once: mt2_continue_tinyfat.slurm waits for the first job
# (afterany), reads its log and continues a stopped shard from the episode it reached into <shard>_from<K>.csv (a
# finished one leaves nothing to do). Run on the Woody frontend. DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e
IV=$W/interventions/prereturn_consumption_satiety_$V
[[ -n "${DRY:-}" || ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p $IV
JOBS=$IV/submitted_jobs.txt; [[ -n "${DRY:-}" ]] || : > $JOBS
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts/${run}_readout_c.npz
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro ]] \
    || { echo "ERROR: checkpoint, config or read-out missing for $run" >&2; exit 1; }
  name=water_satiety_lead4; out=$IV/${run}_002000_$name.csv
  [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
  args=(--experiment obs_patch --patch-steps 16 --patch-value 95 --edit-target water_offset --eligibility pre_return
        --lead-steps 4 --replay --collection-seed $((3000 + 100 * s + 32)) --run-id $run --ckp 2000 --config-path $cfg
        --runs-dir $RUNS --debug --readout $ro --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000
        --intervene-prob 0.9 --out-csv $out)
  if [[ -n "${DRY:-}" ]]; then echo "[pc_B${s}_$name] ${args[*]}" >&2; continue; fi
  j=$(sbatch --parsable --job-name=pc_B${s}_$name scripts/cluster/mt2_intervene_tinyfat.slurm "${args[@]}"); j=${j%;*}
  echo "pc_B${s}_$name $j woody" >> $JOBS
  log=$(scontrol show job "$j" | grep -o "StdOut=[^ ]*" | cut -d= -f2)
  [[ -n $log ]] || { echo "ERROR: no log path for job $j" >&2; exit 1; }
  c=$(sbatch --parsable --dependency=afterany:$j --job-name=pc_B${s}_${name}_cont \
      scripts/cluster/mt2_continue_tinyfat.slurm "$log" "${args[@]}"); c=${c%;*}
  echo "pc_B${s}_${name}_cont $c woody" >> $JOBS
done
[[ -n "${DRY:-}" ]] || echo "submitted $(wc -l < $JOBS) jobs on Woody (list: $JOBS): $IV" >&2
