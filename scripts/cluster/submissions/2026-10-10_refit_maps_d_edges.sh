#!/bin/bash
# The map contrast of Fig. 2e on the distance bins of Fig. 2d (TinyFat, CPU; 10 October; results tree I.1.g). The refit
# across the 20 networks at 2,000 (refit_maps2000_u45_6dae119) used its own bin edges (8 steps back: 1,2,4,6,8), so
# panel e could not show the bin of panel d (8 steps back: 2-5 tiles, edges 2,5,8). Same refit, pools and inputs as
# 2026-10-06_unstr45_2000.sh (balanced across B, structured 45, unstructured 64 and 45, seeds 1-5), with the edges of
# the training refits (2026-10-09_refit_B_full.sh): the path offsets 8 and 16 steps back at ages 32 and 64.
# AGES=16 (10 October, later the same day): the same refit at age 16, so Fig. 2e shows when the maps split.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/refit_maps2000_d_edges_${OUT_COMMIT:-$V}; mkdir -p "$OUT"   # OUT_COMMIT: add ages to an earlier output
P=()
for s in 1 2 3 4 5; do
  P+=(--pool B_s$s=$W/seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s${s}_002000/pool)
  P+=(--pool s45_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_structds_tiles0045_s${s}_002000/pool)
  P+=(--pool u64_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_unstr_tiles0064_s${s}_002000/pool)
  P+=(--pool u45_s$s=$W/u45_2000_6dae119/activations/episodes/mt2_s64_unstr_tiles0045_s${s}_002000/pool)
done
for p in "${P[@]}"; do [[ $p == --pool ]] && continue; [[ -d ${p#*=} ]] || { echo "ERROR: ${p#*=} missing" >&2; exit 1; }; done
cfg=configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml
PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8
n=0
for spec in "past_offset_8 2,5,8" "past_offset_16 2,5,8,12,20"; do
  read -r target edges <<< "$spec"
  for age in ${AGES:-32 64}; do
    sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rmd_${target}_$age \
      scripts/cluster/mt2_analysis_tinyfat.slurm matched_refit.py "${P[@]}" --config-path $cfg --target $target \
      --fixed-age $age --edges $edges --inputs $PATH_IN --split-seed 0 --seed 0 --out-csv $OUT/${target}_age$age.csv >/dev/null
    n=$((n + 1))
  done
done
echo "submitted $n jobs -> $OUT"
