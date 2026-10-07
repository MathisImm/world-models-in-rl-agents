#!/bin/bash
# Water fade on B seed 2 at 2,000, shards 3, 6 and 7 again (TinyFat, CPU; 7 October; results tree R.8). They stopped on
# the shadow guard: rounding grew 2-3x per step along one unstable cell unit (diagnosis shadow_gap_74202e0). Since
# 4ed3548 the drift is recorded per event (shadow_gap_max) and the run goes on; the analyses keep or drop the flagged
# events (--shadow-drift). Same design and collection seeds (3200 + shard) as 2026-10-05_trained_2000.sh; shard 5 timed
# out at 2,207 of 2,500 episodes and is kept as it is.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
run=mt2_s64_structds_tiles0064_s2; ro=$W/seeds2000_509ef6e/readouts; IV=$W/interventions/seed2_wf_$V; mkdir -p $IV
for k in 3 6 7; do
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=wf_B2_$k scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --edit-target water_offset \
    --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach --needs thirsty --episodes 2500 \
    --intervene-prob 0.9 --collection-seed $((3200 + k)) --run-id $run --ckp 2000 \
    --config-path configs/mt2/sweep64/$run.yaml --runs-dir $W/runs --debug --readout $ro/${run}_readout_c.npz \
    --readout-h $ro/${run}_readout_h.npz --out-csv $IV/${run}_002000_fade_thirsty_shard$k.csv
done
echo "outputs -> $IV"
