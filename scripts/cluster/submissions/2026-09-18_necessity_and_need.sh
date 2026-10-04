#!/bin/bash
# Two builds asked for on 2026-09-18.
#
# 1. NECESSITY by dose-response (--experiment fade). Every comparison between an edit and a control perturbation has
#    foundered on the same problem: matched whitened dose and matched rank do not give matched damage. The fade arms
#    all write along the same axes with the same machinery and differ only in how much of the read-out's value is
#    replaced by the average state's, so the comparison is within one construction and a confound would have to
#    imitate a monotone curve in alpha. The "blind" arm writes the alpha = 1 dose into the read-out's complement and
#    removes nothing, which says how much of the alpha = 1 effect is the writing.
#
# 2. An INTERNAL need edit that could work. The earlier attempts failed for a reason the dynamics now name: need is
#    re-supplied by the observation at every step, and the per-step gain for the water level in c is 0.33-0.52, so a
#    single write is gone immediately. This one fights the input - it targets h, which is what the move head reads,
#    holds the value at every one of the 16 follow steps, and carries the sham arm (the agent's own true level
#    re-installed) as its reference. The levels are the observation patch's: 10 shown to fed agents, 95 to thirsty
#    ones, so the two are directly comparable and the patch gives the effect size to aim at (+0.44 of a cosine,
#    +0.18 on drinking).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
O=$W/interventions/necessity_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m96_sbig_long_s1:3396:dynamics/dynamics_b63b964 \
            pilot_m64_struct_tiles0063_s1:3235:interventions/targeted_0fe1be3; do
  run=$(echo $spec | cut -d: -f1); ckp=$(echo $spec | cut -d: -f2); where=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp); tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  base="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
        --follow-steps 16 --min-distance 4 --episodes 3000 --intervene-prob 0.3"
  ro=$W/$where/${run}_${c6}_readout_c.npz
  roh=$W/$where/${run}_${c6}_readout_h.npz

  # 1. necessity: graded removal of the remembered water, held so the removal survives the follow window
  sbatch.tinyfat $P --job-name=fade_water_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade \
    --edit-target water_offset --eligibility nearest_water --edit-state c --readout $ro \
    --needs thirsty,hungry,fed --hold-steps 16 --collection-seed 761 $base --out-csv $O/${run}_fade_water.csv

  # 2. the internal need edit, in both directions, against the sham arm
  sbatch.tinyfat $P --job-name=needh_fed_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target water_level --edit-state h --readout $ro --readout-h $roh --level-value 10 \
    --eligibility nearest_water --needs fed --hold-steps 16 --sham-hold --collection-seed 762 \
    $base --out-csv $O/${run}_needh_fed_shown10.csv
  sbatch.tinyfat $P --job-name=needh_thirsty_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target water_level --edit-state h --readout $ro --readout-h $roh --level-value 95 \
    --eligibility nearest_water --needs thirsty --hold-steps 16 --sham-hold --collection-seed 763 \
    $base --out-csv $O/${run}_needh_thirsty_shown95.csv
done
