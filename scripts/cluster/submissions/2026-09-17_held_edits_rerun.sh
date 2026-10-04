#!/bin/bash
# Held position and oasis edits rerun after the held-target fix: a held position edit stacked its shift (about 30
# decoded tiles after 8 steps for a 6-tile edit) and held offset edits ignored the agent's movement. Unheld (hold 0)
# runs are unaffected. Read-outs of the first runs are reused.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$I/held_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $P --job-name=fd_h8fix_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target position --eligibility home_trip --shift-cells 6 --min-distance 4 --needs thirsty,sated --hold-steps 8 \
    --follow-steps 24 --edit-state c --readout $I/${run}_${c6}_readout_fd.npz --run-id $run --ckp $ckp \
    --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --episodes 2000 --collection-seed 401 --intervene-prob 0.05 \
    --debug --replay --out-csv $O/${run}_fd_hold8.csv
done
for spec in pilot_m64_unstr_tiles0063_s1:2207 pilot_m96_unstr_tiles0150_s1:1009; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $P --job-name=oasis_h8fix_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
    --edit-target home_offset --eligibility oasis_departure --rotation 180 --needs thirsty,sated --hold-steps 8 \
    --follow-steps 24 --edit-state c --readout $I/${run}_${c6}_readout_home.npz --run-id $run --ckp $ckp \
    --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --episodes 1500 --collection-seed 501 --intervene-prob 0.3 \
    --debug --replay --out-csv $O/${run}_oasis_rot180_hold8.csv
done
