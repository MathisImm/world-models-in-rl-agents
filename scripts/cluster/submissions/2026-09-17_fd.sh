#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
scancel -M tinyfat 1524144 1524145 1524147 1524148
git pull -q --ff-only
git rev-parse --short HEAD
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  ro=$I/${run}_${c6}_readout_fd.npz
  jid=$([ "$tag" = m64_struct_tiles0063 ] && echo 1524143 || echo 1524146)
  echo "readout $tag $jid"
  for hold in 0 8; do
    sbatch.tinyfat --partition=work,broadwell256,long256 --dependency=afterok:$jid --job-name=fd_h${hold}_${tag} \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit --edit-target position --eligibility home_trip \
      --shift-cells 6 --min-distance 4 --needs thirsty,sated --hold-steps $hold --follow-steps 24 --edit-state c \
      --readout $ro --run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs \
      --episodes 2000 --collection-seed 401 --intervene-prob 0.05 --debug \
      --out-csv $I/${run}_fd_hold${hold}.csv
  done
done
