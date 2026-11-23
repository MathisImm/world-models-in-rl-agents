#!/bin/bash
# The trip definition before two changes (22 November): how many trips have a drink elsewhere before they are 4 tiles
# out, and how often the turn moves under first/last x Chebyshev/Manhattan (trip_definition_check.py), on the pools at
# 2,000 of the four map types, five seeds each (the pools of the Act 1 trips, as in 2026-10-06_unstr45_2000.sh). Run on
# the TinyFat frontend with the code before the change to behaviour.excursions.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/trip_definition_check_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$OUT"
P=()
for s in 1 2 3 4 5; do
  P+=(--pool B_s$s=$W/seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s${s}_002000/pool)
  P+=(--pool s45_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_structds_tiles0045_s${s}_002000/pool)
  P+=(--pool u64_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_unstr_tiles0064_s${s}_002000/pool)
  P+=(--pool u45_s$s=$W/u45_2000_6dae119/activations/episodes/mt2_s64_unstr_tiles0045_s${s}_002000/pool)
done
for spec in "${P[@]}"; do
  [[ $spec == --pool ]] && continue
  [[ -d ${spec#*=} ]] || { echo "ERROR: no pool ${spec#*=}" >&2; exit 1; }
done
j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=trip_def \
    scripts/cluster/mt2_analysis_tinyfat.slurm trip_definition_check.py "${P[@]}" --out-csv "$OUT/trips.csv")
echo "trip_def ${j%;*}" > "$OUT/submitted_jobs.txt"
cat "$OUT/submitted_jobs.txt"
