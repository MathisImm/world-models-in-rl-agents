#!/bin/bash
# Linearised dynamics on six pilots, on Woody (4-core work nodes): read-outs on c and h with home_water where missing,
# then the dynamics rollouts. Run from the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$W/dynamics/dynamics_$V
mkdir -p $O
P="--partition=work --cpus-per-task=4"
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725 pilot_m64_unstr_tiles0063_s1:2207 \
            pilot_m96_unstr_tiles0150_s1:1009 pilot_m96_sbig_long_s1:3396 pilot_m96_unstr_tiles0024_s1:3816; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  ep=$W/probe_pilots/activations/episodes/${run}_${c6}/pool
  deps=""
  for inp in c h; do
    ro=$O/${run}_${c6}_readout_${inp}.npz
    jid=$(sbatch --parsable $P --job-name=dro${inp}_${tag} scripts/cluster/mt2_probe_tinyfat.slurm linear_readout \
      --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp --input $inp --split-seed 0 \
      --extra-targets home_water --out-csv $O/${run}_${c6}_readout_${inp}.csv --save-readout $ro)
    deps="$deps:${jid%%;*}"
  done
  sbatch $P --dependency=afterok$deps --job-name=dyn_$tag scripts/cluster/mt2_dynamics.slurm \
    --run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs \
    --readout $O/${run}_${c6}_readout_c.npz --readout-h $O/${run}_${c6}_readout_h.npz --eps 0.5 --sample-prob 0.02 \
    --episodes 300 --collection-seed 901 --debug --out-csv $O/${run}_dynamics.csv
done
