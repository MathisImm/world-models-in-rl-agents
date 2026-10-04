#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
git rev-parse --short HEAD
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256 --cpus-per-task=24"
mkdir -p $W/probe_pilots/manifold_foliage $W/probe_pilots/behaviour_eaten $W/probe_pilots/map_memory_eaten
for rc in pilot_m64_struct_tiles0063_s1:3235 pilot_m64_struct_tiles0063_s1:2200 pilot_m96_struct_tiles0150_s1:2725 pilot_m96_struct_tiles0150_s1:1000 pilot_m64_struct_tiles0016_s1:4100 pilot_m96_struct_tiles0024_s1:3738 pilot_m64_unstr_tiles0063_s1:2207 pilot_m96_unstr_tiles0150_s1:1009 pilot_m64_unstr_tiles0016_s1:4100 pilot_m96_unstr_tiles0024_s1:3816 pilot_m96_sbig_long_s1:3396; do
  run=${rc%%:*}; ckp=${rc##*:}; c6=$(printf %06d $ckp)
  ep=$W/probe_pilots/activations/episodes/${run}_${c6}/pool
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $P --job-name=fol_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm manifold_steer \
    --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --checkpoint $W/runs/${run}/model_${c6}.pt \
    --run-id $run --ckp $ckp --targets nearest_available_foliage,nearest_foliage,past_offset_8,spawn_offset --hold-heading \
    --hold-explored --out-csv $W/probe_pilots/manifold_foliage/${run}_${c6}_foliage_manifold.csv
  sbatch.tinyfat $P --job-name=eat_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm behaviour \
    --episodes-dir $ep --run-id $run --ckp $ckp --design eaten_foliage --recent-max 8 --old-min 33 --horizon 8 \
    --low-level 40 --high-level 70 --seed 0 --out-csv $W/probe_pilots/behaviour_eaten/${run}_${c6}_eaten.csv
  sbatch.tinyfat $P --job-name=mme_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm map_memory \
    --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp --contrasts eaten_foliage \
    --inputs c,h,none,path32_vitals,obs_hist8_path32_vitals,eat_clock,cell_memory8,cell_memory32_path32_vitals,c+path32_vitals,c_shuffled+path32_vitals \
    --split-seed 0 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 \
    --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 --out-dir $W/probe_pilots/map_memory_eaten/${run}_${c6}
done
