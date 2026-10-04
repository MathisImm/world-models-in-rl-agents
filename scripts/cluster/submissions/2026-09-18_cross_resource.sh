#!/bin/bash
# One place code, or two? Rotate the remembered water, and separately the remembered foliage, and score both
# drinking and eating in the follow window. Structured maps are the test bed: their generator never places a
# resource within two tiles of another, so the two remembered places are genuinely different places.
# Needs are the corrected classes: thirsty (water low, food high), hungry (food low, water high), fed (both high).
# The read-outs of targeted_0fe1be3 already carry nearest_water and nearest_foliage, so nothing is refitted.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
R=$I/targeted_0fe1be3
O=$I/crossres_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
          --rotation 180 --follow-steps 16 --min-distance 4 --needs thirsty,hungry,fed --edit-state c \
          --readout $R/${run}_${c6}_readout_c.npz --episodes 2500 --intervene-prob 0.3"
  sbatch.tinyfat $P --job-name=xr_water_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target water_offset --eligibility nearest_water --collection-seed 731 $common \
    --out-csv $O/${run}_xres_water.csv
  sbatch.tinyfat $P --job-name=xr_foliage_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target foliage_offset --eligibility nearest_foliage --collection-seed 732 $common \
    --out-csv $O/${run}_xres_foliage.csv
done
