#!/bin/bash
# Survival from spawn to death (survival.py, Kaplan-Meier with censoring at the episode's end) on the recorded episode
# pools behind the paper (TinyFat, CPU; 9 October; asked for to report how long the agents of each network live).
# One job per family; each pool gives one row. Families: B seeds 1-5 at 2,000; the memoryless control; the neighbours
# (structured 45, unstructured 64, unstructured 45) at 2,000; the original maps (Hard, Easy); the training curves of
# B seeds 1-3 and unstructured 64 seeds 1-3 (all checkpoints). No new collection: the pools exist.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/survival_$V; mkdir -p "$OUT"
n=0
job() {   # name, then pool glob patterns relative to $W (each must match at least one pool)
  local name=$1; shift
  local args=() p m
  for p in "$@"; do
    m=$(compgen -G "$W/$p" || true)
    [[ -n $m ]] || { echo "ERROR: no pool matches $p" >&2; exit 1; }
    while read -r d; do args+=(--pool "$d"); done <<< "$(ls -d $W/$p | sort)"
  done
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=surv_$name \
    scripts/cluster/mt2_analysis_tinyfat.slurm survival.py "${args[@]}" --out-csv "$OUT/$name.csv" >/dev/null
  echo "$name: $(( ${#args[@]} / 2 )) pools"
  n=$((n + 1))
}
E=activations/episodes
job B2000 "seeds2000_509ef6e/$E/mt2_s64_structds_tiles0064_s?_002000/pool"
job memoryless2000 "nomem2000_73fe140/$E/mt2_s64_structds_tiles0064_nomem_s?_002000/pool"
job neighbours2000 "trained2000_fa99519/$E/mt2_s64_structds_tiles0045_s?_002000/pool" \
  "trained2000_fa99519/$E/mt2_s64_unstr_tiles0064_s?_002000/pool" "u45_2000_6dae119/$E/mt2_s64_unstr_tiles0045_s?_002000/pool"
job original2000 "trained2000_fa99519/$E/mt2_t1_orig_hard_h64_s?_002000/pool" "easy2000_b0be0cb/$E/mt2_t1_orig_easy_h64_s?_002000/pool"
job trainlen_B_s1 "trainlen_B_dba2c7b/$E/mt2_s64_structds_tiles0064_s1_*/pool"
job trainlen_B_s2 "trainlen_B_s2_71652ec/$E/mt2_s64_structds_tiles0064_s2_*/pool"
job trainlen_B_s3 "trainlen_B_s3_71652ec/$E/mt2_s64_structds_tiles0064_s3_*/pool"
for s in 1 2 3; do
  job trainlen_u64_s$s "trainlen_u64_s${s}_f9d5585/$E/mt2_s64_unstr_tiles0064_s${s}_*/pool"
done
echo "submitted $n jobs -> $OUT"
