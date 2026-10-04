#!/bin/bash
# The controls the 2026-09-17 targeted runs were missing, and the two jobs that failed then:
#   * interchange with the rank-matched control mode (random_subspace), on water and - now that a home-water
#     interchange may target a home trip - on the home water;
#   * held position edits with a sham arm, because a held placebo is re-written every step and wanders on its own;
#   * the m96 interchange, which ran out of memory before rows were streamed to the CSV per episode.
# Read-outs of the first submission (targeted_0fe1be3, fd readouts in interventions/) are reused.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
R=$I/targeted_0fe1be3
O=$I/controls_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug"
  readouts="--readout $R/${run}_${c6}_readout_c.npz --readout-h $R/${run}_${c6}_readout_h.npz"
  for steer in whitened dim; do
    sbatch.tinyfat $P --job-name=ctl_w_${steer}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
      --experiment interchange --edit-target water_offset --steer $steer --needs thirsty,sated --balance-arms \
      $readouts --follow-steps 16 --episodes 3000 --collection-seed 711 --intervene-prob 0.5 $common --replay \
      --out-csv $O/${run}_inter_water_${steer}.csv
  done
  sbatch.tinyfat $P --job-name=ctl_home_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment interchange --edit-target home_offset --eligibility home_trip --min-distance 4 --steer whitened \
    --needs thirsty,sated --balance-arms $readouts --follow-steps 16 --episodes 3000 --collection-seed 712 \
    --intervene-prob 0.5 $common --replay --out-csv $O/${run}_inter_home_whitened.csv
  sbatch.tinyfat $P --job-name=ctl_fdsham_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment edit --edit-target position --eligibility home_trip --shift-cells 6 --min-distance 4 \
    --needs thirsty,sated --hold-steps 8 --sham-hold --follow-steps 24 --edit-state c \
    --readout $I/${run}_${c6}_readout_fd.npz --episodes 2500 --collection-seed 713 --intervene-prob 0.05 \
    $common --out-csv $O/${run}_fd_hold8_sham.csv
done
