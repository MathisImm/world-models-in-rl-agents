#!/bin/bash
# The main-water fade for hungry and fed agents (TinyFat, CPU; 12 October; results tree II.2.g). The thirsty run
# (2026-10-12_home_fade.sh) asks whether the main-water memory is used for drinking and for heading home; this asks
# whether that use depends on the body's need - a body x memory result inside Act 2 that leads into Act 3. Same
# protocol and eligibility (on a trip, 4-8 tiles from the main water, approaching it, none in view), hungry and fed
# agents in the same jobs (as in the path fade), five seeds x eight shards, collection seeds 3000 + 100 s + 70 + k.
# Outcomes: drinking (low for these needs anyway, so a floor) and the heading toward the main water.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; IV=$W/interventions/home_fade_needs_$V; mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
  [[ -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
    echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }
  python3 -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
    || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
  first=1
  for k in $(seq $first 8); do
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=hg_s${s}_$k \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 \
      --follow-steps 16 --edit-target home_offset --eligibility home_trip --min-distance 4 --max-distance 8 \
      --require-approach --needs hungry,fed --episodes 2500 --intervene-prob 0.9 --collection-seed $((3000 + 100 * s + 70 + k)) \
      --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz \
      --readout-h $ro/${run}_readout_h.npz --out-csv $IV/${run}_002000_home_fade_hungry_fed_shard$k.csv)
    echo "hg_s${s}_$k ${j%;*}" >> "$JOBS"; n=$((n + 1))
  done
done
echo "submitted $n jobs -> $IV"
