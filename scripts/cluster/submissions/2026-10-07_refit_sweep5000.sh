#!/bin/bash
# The structure contrast in the sweep at matched distance (TinyFat, CPU; 7 October; results tree I.1.h, appendix). In
# the sweep (seed 1, update 5,000) unstructured maps keep less long-lag memory than structured ones at every density
# (23, 32, 45, 64 tiles), but in raw gains, which partly reflect shorter trips. The matched refit fits every network's
# probe on the same distance mix (balanced across the eight pools) and scores errors within bins of true distance, as
# for the 20 networks at 2,000 (2026-10-06_unstr45_2000.sh). Appendix support for the main claim on two matched pairs.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/refit_sweep5000_$V; mkdir -p $OUT
P=()
for t in 0023 0032 0045 0064; do
  for k in structds unstr; do
    ep=$W/sweep64/activations/episodes/mt2_s64_${k}_tiles${t}_s1_005000/pool
    [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
    tag=$([[ $k == structds ]] && echo s || echo u)${t#00}
    P+=(--pool ${tag}_s1=$ep)
  done
done
cfg=configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml
PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8; SPAWN_IN=c,obs,c+obs,c_shuffled+obs
for spec in "past_offset_8 1,2,4,6,8 $PATH_IN" "past_offset_16 2,5,8,12,16 $PATH_IN" "spawn_offset 5,10,20,30 $SPAWN_IN"; do
  read -r target edges inputs <<< "$spec"
  for age in 32 64; do
    sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rs_${target}_$age \
      scripts/cluster/mt2_analysis_tinyfat.slurm matched_refit.py "${P[@]}" --config-path $cfg --target $target \
      --fixed-age $age --edges $edges --inputs $inputs --split-seed 0 --seed 0 --out-csv $OUT/${target}_age$age.csv
  done
done
echo "outputs -> $OUT"
