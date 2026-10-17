#!/bin/bash
# Survival (survival.py) along training on the two 45-tile maps (TinyFat, CPU; 17 October; results tree I.4.g).
# 2026-10-09_survival.sh covered the training checkpoints of B and unstructured 64 seeds 1-3; the training-length runs
# of structured 45 (6e21b70) and unstructured 45 (ed2d0d5) came later, so Act 1's "lives keep lengthening" held for two
# of the four maps of Fig. 2d. Added here: structured 45 and unstructured 45 seeds 1-3 at every training checkpoint.
# Same script and settings; one job per run. No new collection: the pools exist.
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
for s in 1 2 3; do
  job trainlen_s45_s$s "trainlen_s45_s${s}_6e21b70/$E/mt2_s64_structds_tiles0045_s${s}_*/pool"
  job trainlen_u45_s$s "trainlen_u45_s${s}_ed2d0d5/$E/mt2_s64_unstr_tiles0045_s${s}_*/pool"
done
echo "submitted $n jobs -> $OUT"
