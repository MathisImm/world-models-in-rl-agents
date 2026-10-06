#!/bin/bash
# The map contrast at update 2,000 within bins of true distance (TinyFat, CPU; 6 October; results tree I.1.g). On
# unstructured 64 the long-lag path codes look lost (8-step path at age 64: 0.04 against 0.19 on B), but its agents
# also move less at that age (constant error 1.6 against 2.9 tiles), so the gain mixes in the shorter targets. The
# matched refit fits every network's probe on the same distance mix (balanced across all 15 pools: B, structured 45
# and unstructured 64, seeds 1-5) and scores errors within bins of true distance, as for the training curve.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/refit_maps2000_$V; mkdir -p $OUT
P=()
for s in 1 2 3 4 5; do
  P+=(--pool B_s$s=$W/seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s${s}_002000/pool)
  P+=(--pool s45_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_structds_tiles0045_s${s}_002000/pool)
  P+=(--pool u64_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_unstr_tiles0064_s${s}_002000/pool)
done
for p in "${P[@]}"; do [[ $p == --pool ]] && continue; [[ -d ${p#*=} ]] || { echo "ERROR: ${p#*=} missing" >&2; exit 1; }; done
cfg=configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml
PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8; SPAWN_IN=c,obs,c+obs,c_shuffled+obs
for spec in "past_offset_8 1,2,4,6,8 $PATH_IN" "past_offset_16 2,5,8,12,16 $PATH_IN" "spawn_offset 5,10,20,30 $SPAWN_IN"; do
  read -r target edges inputs <<< "$spec"
  for age in 32 64; do
    "${SB[@]}" --job-name=rm_${target}_$age scripts/cluster/mt2_analysis_tinyfat.slurm matched_refit.py "${P[@]}" \
      --config-path $cfg --target $target --fixed-age $age --edges $edges --inputs $inputs --split-seed 0 --seed 0 \
      --out-csv $OUT/${target}_age$age.csv
  done
done
echo "outputs -> $OUT"
