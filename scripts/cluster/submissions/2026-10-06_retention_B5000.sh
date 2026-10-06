#!/bin/bash
# Retention on B seed 1 at 5,000 again (TinyFat, CPU; 6 October; results tree R.11), with the current
# retention_replay.py: the 5,000 result (retention_8db1d0f) predates the mean-replacement and donor measures, so the
# longer-training check could not be read with all three measures next to the five seeds at 2,000. Same design as
# 2026-10-05_retention_seeds.sh, on the standard 5,000 pool and its c read-out.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
run=mt2_s64_structds_tiles0064_s1; OUT=$W/retention_B5000_$V; mkdir -p $OUT
ep=$W/sweep64/activations/episodes/${run}_005000/pool; ro=$W/readouts_dba2c7b/${run}_readout_c.npz
[[ -d $ep && -f $ro && -f $W/runs/$run/model_005000.pt ]] || { echo "ERROR: pool, read-out or checkpoint missing" >&2; exit 1; }
sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rs_B5000 scripts/cluster/mt2_analysis_tinyfat.slurm \
  retention_replay.py --episodes-dir $ep --checkpoint $W/runs/$run/model_005000.pt --readout $ro \
  --fixed-age 16 --horizons 1,4,8,16 --out-csv $OUT/${run}_005000_age16.csv
echo "output -> $OUT"
