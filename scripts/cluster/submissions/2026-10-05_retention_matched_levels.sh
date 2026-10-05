#!/bin/bash
# Retention at matched body levels (TinyFat, CPU; 5 October). The regrowth ladder's retention used each pool's own
# 10th and 90th percentiles; those are food 36/69 and water 36/96 on the six scarce and middle pools, but food reaches
# 88 at regrowth 0.2 and 84 on the 32-tile base map. These three reruns use food 36/69 and water 36/96 everywhere, so
# the regrowth comparison holds the dose fixed. Everything else as in 2026-10-05_regrowth_round.sh.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/retention_matched_$V; mkdir -p $OUT
LEVELS="water=36,96;food=36,69"
for spec in mt2_s64_structds_regrow2000_s1:hist32:retention_regrowth_9d5eae1 \
            mt2_s64_unstr_regrow2000_s1:hist32:retention_regrowth_9d5eae1 \
            mt2_s64_unstr_tiles0032_s1:sweep64:retention_8db1d0f; do
  IFS=: read run root ro <<< "$spec"
  ep=$W/$root/activations/episodes/${run}_005000/pool
  [[ -d $ep && -f $W/$ro/${run}_readout_c.npz ]] || { echo "ERROR: missing pool or read-out for $run" >&2; exit 1; }
  "${SB[@]}" --job-name=rmatch_${run:8:20} scripts/cluster/mt2_analysis_tinyfat.slurm retention_replay.py \
    --episodes-dir $ep --checkpoint $W/runs/$run/model_005000.pt --readout $W/$ro/${run}_readout_c.npz \
    --fixed-age 16 --horizons 1,4,8,16 --levels "$LEVELS" --out-csv $OUT/${run}_age16.csv
done
