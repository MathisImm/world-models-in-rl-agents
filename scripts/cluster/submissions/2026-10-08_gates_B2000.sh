#!/bin/bash
# Gate attribution on the five B seeds at update 2,000 (TinyFat, CPU; 8 October; results tree III.5.b). The Act 3
# sentence "the body value drives every gate at 6.6-8.2x its spread, concentrated in none of the directions the move
# head reads" rested on seed 1 at 5,000 (2026-10-05_peak_seeds_body.sh); the main-text claims come from the trained
# agents. Same settings (gate_pathway.py defaults: 3,000 sampled states, 10th against 90th percentile), on the pools
# behind the other 2,000 results. Each job's output is the record: $OUT/gates_<run>.txt.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/gates_B2000_$V; mkdir -p $OUT
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s
  ep=$W/seeds2000_509ef6e/activations/episodes/${run}_002000/pool; ckp=$W/runs/$run/model_002000.pt
  [[ -d $ep && -f $ckp ]] || { echo "ERROR: pool or checkpoint missing for $run" >&2; exit 1; }
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=gates_B$s --output=$OUT/gates_${run}_002000.txt \
    scripts/cluster/mt2_analysis_tinyfat.slurm gate_pathway.py --episodes-dir $ep --checkpoint $ckp
done
echo "outputs -> $OUT"
