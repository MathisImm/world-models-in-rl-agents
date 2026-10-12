#!/bin/bash
# The main-water fade on the five structured-64 seeds at 2,000 (TinyFat, CPU; 12 October; results tree II.2.f). The
# pilot (2026-10-11_home_fade_pilot.sh, seed 1, two shards, collection seeds 3161-3162) was sound: no shadow-drift
# flags, no holds at the dose cap, about 1,525 events per arm; drinking -3.4 points per unit alpha, the heading toward
# the main water -5.0 (the nearest-water fade steers drinking only). Same protocol as the pilot, eight shards per seed
# in all: seed 1 adds shards 3-8 to the pilot's two (collection seeds 3163-3168), seeds 2-5 run shards 1-8 (collection
# seeds 3000 + 100 s + 60 + k). The analysis pools a seed's shards (necessity.pooled_runs).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; IV=$W/interventions/home_fade_$V; mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
  [[ -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
    echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }
  python3 -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
    || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
  first=1; (( s == 1 )) && first=3
  for k in $(seq $first 8); do
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=hf_s${s}_$k \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 \
      --follow-steps 16 --edit-target home_offset --eligibility home_trip --min-distance 4 --max-distance 8 \
      --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((3000 + 100 * s + 60 + k)) \
      --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz \
      --readout-h $ro/${run}_readout_h.npz --out-csv $IV/${run}_002000_home_fade_thirsty_shard$k.csv)
    echo "hf_s${s}_$k ${j%;*}" >> "$JOBS"; n=$((n + 1))
  done
done
echo "submitted $n jobs -> $IV (seed 1 shards 1-2: home_fade_pilot_b41ca62)"
