#!/bin/bash
# The 512-unit pilot for an appendix line on width (TinyFat, CPU; 5 October). pilot_m96_struct_h512bptt32 (512 units,
# BPTT 32) against its nearest comparison, pilot_m96_struct_bptt16 (64 units, BPTT 16), both on the m96 structured
# map at update 5,000, collected in arch_4ed59e7. Width and training horizon change together, which the text states.
# The battery of the probe round (position family at ages 16-64, path offsets and remembered resources beyond 8- and
# 32-frame buffers), plus the 512-unit state projected to 64 dimensions (PCA, random) in the concatenated contrast.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/width_matched_$V/pilots; mkdir -p $OUT
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
n=0
for run in pilot_m96_struct_h512bptt32_s1 pilot_m96_struct_bptt16_s1; do
  ep=$W/arch_4ed59e7/activations/episodes/${run}_005000/pool; cfg=configs/mt2/pilot/$run.yaml
  [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
  pos=c,obs,none,c+obs,c_shuffled+obs,path32_spawn; mem=c,obs,none,$BUF
  if [[ $run == *h512* ]]; then
    pos=$pos,c_pca64+obs,c_pca64_shuffled+obs,c_rand64+obs,c_rand64_shuffled+obs
    mem=$mem,c_pca64+obs_hist8,c_pca64_shuffled+obs_hist8,c_pca64+obs_hist32,c_pca64_shuffled+obs_hist32
  fi
  tag=$([[ $run == *h512* ]] && echo h512 || echo bptt16)
  for age in 16 32 64; do
    "${SB[@]}" --job-name=pp${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
      --targets position,spawn_position,spawn_offset --inputs $pos --split-seed 0 --queries-per-class 3 --query-dim 16 \
      --models ridge_coord --refits 1 "${MLP[@]}" --out-dir $OUT/position/age_$age/$run >/dev/null
    targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && targets=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    "${SB[@]}" --job-name=pm${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age --targets $targets --inputs $mem \
      --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 "${MLP[@]}" \
      --out-dir $OUT/memory/age_$age/$run >/dev/null
    n=$((n+2))
  done
done
echo "submitted $n jobs to $OUT"
