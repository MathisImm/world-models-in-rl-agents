#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
git rev-parse --short HEAD
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
for spec in pilot_m64_unstr_tiles0063_s1:2207 pilot_m96_unstr_tiles0150_s1:1009 pilot_m64_struct_tiles0063_s1:3235; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  ro=$I/${run}_${c6}_readout_home.npz
  jid=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --cpus-per-task=24 --job-name=roh_${tag} \
    scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $W/probe_pilots/activations/episodes/${run}_${c6}/pool \
    --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp --input c --split-seed 0 --extra-targets home_water \
    --out-csv $I/${run}_${c6}_readout_home.csv --save-readout $ro)
  jid=${jid%%;*}
  echo "readout $tag $jid"
  for hold in 0 8; do
    sbatch.tinyfat --partition=work,broadwell256,long256 --dependency=afterok:$jid --job-name=oasis_h${hold}_${tag} \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit --edit-target home_offset --eligibility oasis_departure \
      --rotation 180 --needs thirsty,sated --hold-steps $hold --follow-steps 24 --edit-state c --readout $ro \
      --run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs \
      --episodes 1500 --collection-seed 501 --intervene-prob 0.3 --debug --out-csv $I/${run}_oasis_rot180_hold${hold}.csv
  done
done
