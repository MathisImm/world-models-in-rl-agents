#!/bin/bash
# Resubmission of the jobs of 2026-09-17_targeted.sh that failed at start: obs_patch (patched agents that had died;
# fixed in the rollout) and interchange ("--dependency" was placed after the job script and reached intervene.py).
# The read-outs of the first submission (targeted_0fe1be3) are reused; outputs go to a directory named by this commit.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
R=$I/targeted_0fe1be3
O=$I/targeted_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug --replay"
  sbatch.tinyfat $P --job-name=obsS_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --needs sated \
    --patch-value 10 --patch-steps 8 --follow-steps 16 --episodes 1500 --collection-seed 701 --intervene-prob 0.1 $common \
    --out-csv $O/${run}_obs_sated_shown10.csv
  sbatch.tinyfat $P --job-name=obsT_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --needs thirsty \
    --patch-value 95 --patch-steps 8 --follow-steps 16 --episodes 2000 --collection-seed 702 --intervene-prob 0.3 $common \
    --out-csv $O/${run}_obs_thirsty_shown95.csv
  for steer in whitened dim; do
    sbatch.tinyfat $P --job-name=inter_w_${steer}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment interchange \
      --edit-target water_offset --steer $steer --needs thirsty,sated --balance-arms --readout $R/${run}_${c6}_readout_c.npz \
      --readout-h $R/${run}_${c6}_readout_h.npz --follow-steps 16 --episodes 2500 --collection-seed 705 --intervene-prob 0.5 \
      $common --out-csv $O/${run}_inter_water_${steer}.csv
  done
  sbatch.tinyfat $P --job-name=inter_home_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment interchange \
    --edit-target home_offset --eligibility home_trip --min-distance 4 --steer whitened --needs thirsty,sated --balance-arms \
    --readout $R/${run}_${c6}_readout_c.npz --readout-h $R/${run}_${c6}_readout_h.npz --follow-steps 16 --episodes 2500 \
    --collection-seed 706 --intervene-prob 0.5 $common --out-csv $O/${run}_inter_home_whitened.csv
done
