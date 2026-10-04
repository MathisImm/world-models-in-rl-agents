#!/bin/bash
# Smoke tests of --edit-scheme prev_h_and_c: held position edit and nearest-water interchange on m64 structured 63.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$I/smoke_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
run=pilot_m64_struct_tiles0063_s1; ckp=3235; c6=003235
R=$I/targeted_0fe1be3
common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug --replay --episodes 6"
sbatch.tinyfat $P --job-name=smoke2_fd scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit --edit-scheme prev_h_and_c \
  --edit-target position --eligibility home_trip --shift-cells 6 --min-distance 4 --needs thirsty,sated --hold-steps 8 \
  --follow-steps 24 --edit-state c --readout $I/${run}_${c6}_readout_fd.npz --readout-h $I/${run}_${c6}_readout_h_fd.npz \
  --collection-seed 801 --intervene-prob 0.2 $common --out-csv $O/fd_hold8.csv
sbatch.tinyfat $P --job-name=smoke2_inter scripts/cluster/mt2_intervene_tinyfat.slurm --experiment interchange \
  --edit-scheme prev_h_and_c --edit-target water_offset --steer whitened --needs thirsty,sated --balance-arms \
  --readout $R/${run}_${c6}_readout_c.npz --readout-h $R/${run}_${c6}_readout_h.npz --follow-steps 16 \
  --collection-seed 802 --intervene-prob 0.5 $common --out-csv $O/inter_water.csv
