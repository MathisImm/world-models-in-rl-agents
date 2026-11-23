#!/bin/bash
# What the state integrates its displacement from (17 November; Discussion, "how it does so we did not test"): the move
# its policy favoured or the move that happened, and whether it needs a changing view. path_integration_source.py on
# the five structured-64 networks at update 2,000 (pools and c read-outs of 2026-10-05_retention_seeds.sh), TinyFat.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
S5=$W/seeds2000_509ef6e; OUT=$W/path_integration_source_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$OUT"; : > "$OUT/submitted_jobs.txt"
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; ep=$S5/activations/episodes/${run}_002000/pool; ro=$S5/readouts/${run}_readout_c.npz
  ck=$W/runs/$run/model_002000.pt
  [[ -d $ep && -f $ro && -f $ck ]] || { echo "ERROR: pool, read-out or checkpoint missing for $run" >&2; exit 1; }
  j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=pis_s$s \
    scripts/cluster/mt2_analysis_tinyfat.slurm path_integration_source.py --episodes-dir $ep --checkpoint $ck \
    --readout $ro --out-csv $OUT/${run}_002000.csv)
  echo "pis_s$s ${j%;*}" >> "$OUT/submitted_jobs.txt"
done
echo "submitted 5 jobs -> $OUT"
