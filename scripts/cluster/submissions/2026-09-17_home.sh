#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git rev-parse --short HEAD  # (as run, "git log | head" ended the script under pipefail and was replaced on the frontend)
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256 --cpus-per-task=24"
mkdir -p $W/probe_pilots/manifold_home $W/probe_pilots/behaviour_place
for rc in pilot_m64_struct_tiles0063_s1:3235 pilot_m64_struct_tiles0063_s1:2200 pilot_m96_struct_tiles0150_s1:2725 pilot_m96_struct_tiles0150_s1:1000 pilot_m64_struct_tiles0016_s1:4100 pilot_m96_struct_tiles0024_s1:3738 pilot_m64_unstr_tiles0063_s1:2207 pilot_m96_unstr_tiles0150_s1:1009 pilot_m64_unstr_tiles0016_s1:4100 pilot_m96_unstr_tiles0024_s1:3816 pilot_m96_sbig_long_s1:3396; do
  run=${rc%%:*}; ckp=${rc##*:}; c6=$(printf %06d $ckp)
  ep=$W/probe_pilots/activations/episodes/${run}_${c6}/pool
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $P --job-name=home_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm manifold_steer \
    --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --checkpoint $W/runs/${run}/model_${c6}.pt \
    --run-id $run --ckp $ckp --targets home_water,nearest_water,past_offset_8,spawn_offset --hold-heading --hold-explored \
    --out-csv $W/probe_pilots/manifold_home/${run}_${c6}_home_manifold.csv
  sbatch.tinyfat $P --job-name=place_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm behaviour \
    --episodes-dir $ep --run-id $run --ckp $ckp --design crossed --foliage-rule any --horizon 8 --low-level 40 \
    --high-level 70 --seed 0 --out-csv $W/probe_pilots/behaviour_place/${run}_${c6}_crossed_any.csv
done
S="--partition=work,broadwell256,long256"
common="--experiment swap --balance-arms --runs-dir $W/runs --maps-dir \$TMPDIR/maps --follow-steps 8 --debug"
for spec in pilot_m64_struct_tiles0063_s1:3235:3000:2000 pilot_m96_struct_tiles0150_s1:2725:3000:2000 pilot_m96_sbig_long_s1:3396:6000:3000; do
  IFS=: read run ckp nt ns <<< "$spec"
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $S --job-name=swap8_thirsty_$tag scripts/cluster/mt2_intervene_tinyfat.slurm $common --needs thirsty \
    --run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --episodes $nt --collection-seed 301 \
    --intervene-prob 0.5 --out-csv $W/interventions/${run}_swap8_thirsty.csv
  sbatch.tinyfat $S --job-name=swap8_sated_$tag scripts/cluster/mt2_intervene_tinyfat.slurm $common --needs sated \
    --run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --episodes $ns --collection-seed 311 \
    --intervene-prob 0.25 --out-csv $W/interventions/${run}_swap8_sated.csv
done
