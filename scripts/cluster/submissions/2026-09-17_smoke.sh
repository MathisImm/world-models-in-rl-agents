#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
git rev-parse --short HEAD
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
S=$I/smoke_0fe1be3
mkdir -p $S
run=pilot_m64_struct_tiles0063_s1; ckp=3235; c6=003235
roh=$I/${run}_${c6}_readout_h_fd.npz
jid=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --cpus-per-task=24 --job-name=roH_m64s63 \
  scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $W/probe_pilots/activations/episodes/${run}_${c6}/pool \
  --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp --input h --split-seed 0 \
  --out-csv $I/${run}_${c6}_readout_h_fd.csv --save-readout $roh)
jid=${jid%%;*}
echo "h readout $jid"
common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --follow-steps 8 --debug --replay"
sbatch.tinyfat --partition=work,broadwell256,long256 --job-name=smoke_xswap scripts/cluster/mt2_intervene_tinyfat.slurm \
  --experiment swap --cross-need --needs thirsty,sated --balance-arms --episodes 6 --collection-seed 601 --intervene-prob 0.5 \
  $common --out-csv $S/xswap.csv
sbatch.tinyfat --partition=work,broadwell256,long256 --job-name=smoke_obs scripts/cluster/mt2_intervene_tinyfat.slurm \
  --experiment obs_patch --patch-steps 8 --patch-value 10 --needs sated --episodes 6 --collection-seed 602 --intervene-prob 0.2 \
  $common --out-csv $S/obs.csv
sbatch.tinyfat --partition=work,broadwell256,long256 --dependency=afterok:$jid --job-name=smoke_inter \
  scripts/cluster/mt2_intervene_tinyfat.slurm --experiment interchange --edit-target water_offset --needs thirsty,sated \
  --balance-arms --readout $I/${run}_${c6}_readout_fd.npz --readout-h $roh --episodes 6 --collection-seed 603 \
  --intervene-prob 0.5 $common --out-csv $S/inter.csv
