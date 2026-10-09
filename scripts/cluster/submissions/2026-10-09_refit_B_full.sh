#!/bin/bash
# Matched refit on B seeds 1-3 over the full checkpoint list, from update 0 (TinyFat, CPU; 9 October; results tree
# I.5.a-b, R.3). The refit of 5-6 October (matched_refit_3f98818) started at update 100, while the unstructured-64
# refit (2026-10-08_trainlen_u64.sh) covers 0-75 too, so Fig. 2's training panel had no B points before 100 although
# the pools exist (trainlen_B_dba2c7b for seed 1, trainlen_B_s{2,3}_71652ec). The whole list is refitted, not only
# 0-75: the balanced mode fits every checkpoint on a distance mix shared across the list, so B and u64 then follow the
# same protocol. Targets, ages, bin edges and inputs as both earlier refits. matched_refit_3f98818 is kept as it is.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/matched_refit_B_full_$V; mkdir -p "$OUT"
PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8; SPAWN_IN=c,obs,c+obs,c_shuffled+obs
n=0
for s in 1 2 3; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
  if (( s == 1 )); then root=$W/trainlen_B_dba2c7b; list=0,25,50,75,100,150,200,250,300,400,500,750,1000,1500,2000,3000,5000
  else root=$W/trainlen_B_s${s}_71652ec; list=0,25,50,75,100,150,200,250,300,400,500,750,1000,1500,2000; fi
  for c in ${list//,/ }; do
    c6=$(printf %06d "$c")
    [[ -d $root/activations/episodes/${run}_$c6/pool ]] || { echo "ERROR: no pool for $run at $c" >&2; exit 1; }
  done
  for spec in "past_offset_8 16 2,5,8 $PATH_IN" "past_offset_16 32 2,5,8,12,20 $PATH_IN" "spawn_offset 32 4,8,12,20,30 $SPAWN_IN"; do
    read -r target age edges inputs <<< "$spec"
    sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=mrf_B_s${s}_$target \
      scripts/cluster/mt2_analysis_tinyfat.slurm matched_refit.py --root $root/activations/episodes --run $run \
      --checkpoints $list --config-path $cfg --target $target --fixed-age $age --edges $edges --inputs $inputs \
      --split-seed 0 --seed 0 --out-csv $OUT/B_s${s}_${target}_age$age.csv >/dev/null
    n=$((n + 1))
  done
done
echo "submitted $n jobs -> $OUT"
