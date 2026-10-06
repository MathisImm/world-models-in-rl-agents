#!/bin/bash
# The full pre-return set on the neighbours (Woody icx, CPU; 6 October; results tree III.1.c): structured 45 and
# unstructured 64, seed 1 at update 2,000, the seven variants they lacked next to the thirst patch 12 steps before
# the turn (queued in 2026-10-05_trained_2000.sh): thirst 4 before, satiety 4 and 12 before, satiety 4 and 8 after the
# turn (abort), foliage hunger and satiety. Designs as on B (2026-10-05_ready_leaves.sh); read-outs at 2,000 from
# 2026-10-05_trained_2000.sh. Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RO=$W/trained2000_fa99519/readouts; IV=$W/interventions/prereturn_neighbours_$V; mkdir -p $IV
for spec in mt2_s64_structds_tiles0045_s1:s45:4300 mt2_s64_unstr_tiles0064_s1:u64:4400; do
  IFS=: read run tag seed0 <<< "$spec"
  [[ -f $RO/${run}_readout_c.npz ]] || { echo "ERROR: read-out missing for $run" >&2; exit 1; }
  k=0
  for v in water_thirst_lead4:water_offset:4:10 water_satiety_lead4:water_offset:4:95 water_satiety_lead12:water_offset:12:95 \
           water_abort_after4:water_offset:-4:95 water_abort_after8:water_offset:-8:95 \
           foliage_hunger:foliage_offset:4:10 foliage_satiety:foliage_offset:4:95; do
    IFS=: read name target lead value <<< "$v"; k=$((k + 1))
    sbatch --parsable --constraint=icx --job-name=pr_${tag}_$name scripts/cluster/mt2_intervene_tinyfat.slurm \
      --experiment obs_patch --patch-steps 16 --patch-value $value --edit-target $target --eligibility pre_return \
      --lead-steps $lead --replay --collection-seed $((seed0 + k)) --run-id $run --ckp 2000 \
      --config-path configs/mt2/sweep64/$run.yaml --runs-dir $W/runs --debug --readout $RO/${run}_readout_c.npz \
      --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 \
      --out-csv $IV/${run}_002000_$name.csv
  done
done
