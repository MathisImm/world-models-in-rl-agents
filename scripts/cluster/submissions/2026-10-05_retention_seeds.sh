#!/bin/bash
# Retention on the five seeds of B at update 2,000 (TinyFat, CPU; 5 October; results tree R.11). The body's effect
# on retention is precise within a network (episode intervals about +-0.01) but changes sign between networks, so its
# spread between independently trained policies is what limits the Act 3 claim. Pools and read-outs on c from
# 2026-10-05_peak_seeds_body.sh; the design of the retention replay is unchanged (age 16, horizons 1-16, percentiles).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
S5=$W/seeds2000_509ef6e; OUT=$W/retention_seeds_$V; mkdir -p $OUT
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; ep=$S5/activations/episodes/${run}_002000/pool; ro=$S5/readouts/${run}_readout_c.npz
  [[ -d $ep && -f $ro && -f $W/runs/$run/model_002000.pt ]] || { echo "ERROR: pool, read-out or checkpoint missing for $run" >&2; exit 1; }
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rs_s$s scripts/cluster/mt2_analysis_tinyfat.slurm \
    retention_replay.py --episodes-dir $ep --checkpoint $W/runs/$run/model_002000.pt --readout $ro \
    --fixed-age 16 --horizons 1,4,8,16 --out-csv $OUT/${run}_002000_age16.csv
done
