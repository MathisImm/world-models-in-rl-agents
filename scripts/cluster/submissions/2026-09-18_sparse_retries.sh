#!/bin/bash
# Retries on the sparse pilots, where the position code is 2-4x stronger than on the dense ones the whole
# intervention programme has used so far (probe advantage over the best observation baseline: m96 unstr 24 +5.4 %pt
# and sbig +7.1, against +3.2 and +1.8 on m64 struct 63 and m96 struct 150).
#
#   * subspace interchange, water, whitened and difference-of-means: does the causal effect scale with how strongly
#     the variable is represented? The rank-matched control mode runs in every arm;
#   * cross-resource edits, water and foliage: the same 2x2 as on the structured pilots.
#
# m96 unstr 24 is also the only pilot that is both sparse and occasionally oasised: 13.8 % of its water cells have
# foliage within two tiles, 80 % of its maps carry at least one oasis and 40 % carry two.
# Read-outs come from the dynamics run, which fitted every target on c and h for all six pilots.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
R=$W/dynamics/dynamics_b63b964
O=$W/interventions/sparse_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m96_unstr_tiles0024_s1:3816 pilot_m96_sbig_long_s1:3396; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
          --needs thirsty,hungry,fed --episodes 3000 --follow-steps 16 --min-distance 4"
  readouts="--readout $R/${run}_${c6}_readout_c.npz --readout-h $R/${run}_${c6}_readout_h.npz"
  for steer in whitened dim; do
    sbatch.tinyfat $P --job-name=sp_inter_${steer}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
      --experiment interchange --edit-target water_offset --steer $steer --balance-arms $readouts \
      --collection-seed 741 --intervene-prob 0.5 $common --out-csv $O/${run}_inter_water_${steer}.csv
  done
  for pair in water:nearest_water:742 foliage:nearest_foliage:743; do
    res=${pair%%:*}; elig=$(echo $pair | cut -d: -f2); seed=${pair##*:}
    sbatch.tinyfat $P --job-name=sp_xr_${res}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
      --experiment edit --edit-target ${res}_offset --eligibility $elig --rotation 180 --edit-state c \
      --readout $R/${run}_${c6}_readout_c.npz --collection-seed $seed --intervene-prob 0.3 \
      $common --out-csv $O/${run}_xres_${res}.csv
  done
done
