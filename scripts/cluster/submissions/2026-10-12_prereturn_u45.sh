#!/bin/bash
# Pre-return design A on unstructured 45 (TinyFat, CPU; 12 October; results tree III.1.h). Design A
# (2026-10-08_prereturn_core_seeds.sh) ran the core variants on five seeds of structured 45 and unstructured 64; Fig. 4e
# shows the maps of Figs 2e and 3f, so unstructured 45 gets the same: thirst 12 and 4 steps before the turn, satiety 4
# before, five seeds at 2,000, with the update-2,000 read-outs of the neighbour path fades.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/neighbours_use_a778386/readouts; IV=$W/interventions/prereturn_u45_$V; mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
CORE="water_thirst_lead12:12:10 water_thirst_lead4:4:10 water_satiety_lead4:4:95"
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_unstr_tiles0045_s$s; cfg=configs/mt2/sweep64/$run.yaml
  [[ -f $RO/${run}_readout_c.npz && -f $cfg && -f $RUNS/$run/model_002000.pt ]] || { echo "ERROR: read-out, config or checkpoint missing for $run" >&2; exit 1; }
  k=0
  for v in $CORE; do
    IFS=: read name lead value <<< "$v"; k=$((k + 1))
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=pr_u45s${s}_$name \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --patch-steps 16 --patch-value $value \
      --edit-target water_offset --eligibility pre_return --lead-steps $lead --replay --collection-seed $((8500 + 10 * s + k)) \
      --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $RO/${run}_readout_c.npz \
      --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${run}_002000_$name.csv)
    echo "pr_u45s${s}_$name ${j%;*}" >> "$JOBS"; n=$((n + 1))
  done
done
echo "submitted $n jobs -> $IV"
