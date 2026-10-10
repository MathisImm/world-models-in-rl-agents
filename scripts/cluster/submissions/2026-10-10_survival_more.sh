#!/bin/bash
# Survival (survival.py) on the remaining checkpoint pools behind the paper (TinyFat, CPU; 10 October; results tree
# I.4.g). 2026-10-09_survival.sh covered B and unstructured 64 seeds 1-3 at every training checkpoint, the five-seed
# pools at 2,000, the memoryless control, the neighbours and the original maps. Added here: B at updates 200, 400 and
# 1,000 on all five seeds (the checkpoints of the Act 2 / Act 3 training results), the two onset runs (updates 0-50,
# where the memory forms) and Structured Big (appendix). Same script and settings; one job per family.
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
job use_ckpts "trainlen_use_f833075/$E/mt2_s64_structds_tiles0064_s?_000[24]00/pool" \
  "update1000_dfe613a/$E/mt2_s64_structds_tiles0064_s?_001000/pool"
job onset_s1 "trainlen_early_s1_b4a4d9e/$E/mt2_s64_structds_tiles0064_early_s1_*/pool"
job onset_s2 "trainlen_early_s2_b4a4d9e/$E/mt2_s64_structds_tiles0064_early_s2_*/pool"
job sbig "trainlen_sbig_71652ec/$E/pilot_m96_sbig_long_s1_*/pool"
echo "submitted $n jobs -> $OUT"
