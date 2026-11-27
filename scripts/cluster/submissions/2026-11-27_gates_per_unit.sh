#!/bin/bash
# Gate attribution rerun with a per-unit scale (Mathis, 27 Nov 2026; results tree III.5.d). The 8 October run
# (gates_B2000_1a9cd93, 2026-10-08_gates_B2000.sh) reported each gate's change as the length of the change over its 64
# units against the mean per-unit sd - a vector length over a per-unit scale, so about 8x a per-unit change; the
# supplement read it as "6.4-9.3 times its spread". gate_pathway.py now also prints "per unit": the root-mean-square
# over units of each unit's change in that unit's sd over the recorded states. Same pools, checkpoints and settings as
# 8 October (3,000 sampled states, split seed 0, sampling seed 0, 10th against 90th percentile), so every other column
# must reproduce the first run. Five B seeds at update 2,000, TinyFat; each job's output is the record.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/gates_B2000_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s
  [[ -d $W/seeds2000_509ef6e/activations/episodes/${run}_002000/pool && -f $W/runs/$run/model_002000.pt ]] \
    || { echo "ERROR: pool or checkpoint missing for $run" >&2; exit 1; }
done
mkdir -p "$OUT"; : > "$OUT/submitted_jobs.txt"
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s
  j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=gates_B$s \
    --output=$OUT/gates_${run}_002000.txt scripts/cluster/mt2_analysis_tinyfat.slurm gate_pathway.py \
    --episodes-dir $W/seeds2000_509ef6e/activations/episodes/${run}_002000/pool --checkpoint $W/runs/$run/model_002000.pt \
    --record-set sampled --split-seed 0 --max-states 3000 --contrast 10,90 --seed 0)
  echo "gates_B$s ${j%;*}" >> "$OUT/submitted_jobs.txt"
done
echo "submitted 5 jobs -> $OUT"
