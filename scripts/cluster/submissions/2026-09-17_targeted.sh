#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$I/targeted_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  ep=$W/probe_pilots/activations/episodes/${run}_${c6}/pool
  deps=""
  for inp in c h; do
    ro=$O/${run}_${c6}_readout_${inp}.npz
    jid=$(sbatch.tinyfat --parsable $P --cpus-per-task=24 --job-name=ro${inp}_${tag} scripts/cluster/mt2_probe_tinyfat.slurm \
      linear_readout --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp --input $inp \
      --split-seed 0 --extra-targets home_water --out-csv $O/${run}_${c6}_readout_${inp}.csv --save-readout $ro)
    deps="$deps:${jid%%;*}"
  done
  echo "$tag readouts $deps"
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug --replay"
  sub() { name=$1; shift; sbatch.tinyfat $P --job-name=${name}_${tag} "$@" | sed "s/^/$name: /"; }
  # perceived need: sated agents shown thirsty, thirsty agents shown sated
  sub obsS scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --needs sated --patch-value 10 --patch-steps 8 \
    --follow-steps 16 --episodes 1500 --collection-seed 701 --intervene-prob 0.1 $common --out-csv $O/${run}_obs_sated_shown10.csv
  sub obsT scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --needs thirsty --patch-value 95 --patch-steps 8 \
    --follow-steps 16 --episodes 2000 --collection-seed 702 --intervene-prob 0.3 $common --out-csv $O/${run}_obs_thirsty_shown95.csv
  # whole-state swaps with replay: within need and across needs
  sub swap9 scripts/cluster/mt2_intervene_tinyfat.slurm --experiment swap --needs thirsty,sated --balance-arms \
    --follow-steps 16 --episodes 2500 --collection-seed 703 --intervene-prob 0.5 $common --out-csv $O/${run}_swap9.csv
  sub xswap scripts/cluster/mt2_intervene_tinyfat.slurm --experiment swap --cross-need --needs thirsty,sated --balance-arms \
    --follow-steps 16 --episodes 2500 --collection-seed 704 --intervene-prob 0.5 $common --out-csv $O/${run}_xswap.csv
  # variable-only swaps: nearest water (whitened and difference-of-means axes) and home water on trips
  for steer in whitened dim; do
    sub inter_w_$steer scripts/cluster/mt2_intervene_tinyfat.slurm --dependency=afterok$deps --experiment interchange \
      --edit-target water_offset --steer $steer --needs thirsty,sated --balance-arms --readout $O/${run}_${c6}_readout_c.npz \
      --readout-h $O/${run}_${c6}_readout_h.npz --follow-steps 16 --episodes 2500 --collection-seed 705 --intervene-prob 0.5 \
      $common --out-csv $O/${run}_inter_water_${steer}.csv
  done
  sub inter_home scripts/cluster/mt2_intervene_tinyfat.slurm --dependency=afterok$deps --experiment interchange \
    --edit-target home_offset --eligibility home_trip --min-distance 4 --steer whitened --needs thirsty,sated --balance-arms \
    --readout $O/${run}_${c6}_readout_c.npz --readout-h $O/${run}_${c6}_readout_h.npz --follow-steps 16 --episodes 2500 \
    --collection-seed 706 --intervene-prob 0.5 $common --out-csv $O/${run}_inter_home_whitened.csv
done
