#!/bin/bash
# The main-water fade for thirsty agents rerun with drinking and eating logged per follow step (water_gain_k,
# food_gain_k; intervene.py from 18c7091), five structured-64 seeds at 2,000 (TinyFat, CPU, as the run it repeats;
# 18 October; results tree II.2.f). The original (2026-10-12_home_fade.sh, home_fade_60f1acb, with seed 1's shards 1-2
# from home_fade_pilot_b41ca62) predates the per-step gains; the hungry and fed run (home_fade_needs_5d0b038) has them.
# With them, Fig. 3c can show the first drink at the main water (prereturn.first_drink_at_home, Fig. 4's measure) for
# all three needs. Same protocol, eligibility and collection seeds (3000 + 100 s + 60 + k, k = 1-8; seed 1's pilot
# shards used 3161-3162, the same formula), so the events are the original ones. Run on the TinyFat frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; IV=$W/interventions/home_fade_consumption_$V
[[ ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
  [[ -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
    echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }
  python3 -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
    || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
  for k in $(seq 1 8); do
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=hfc_s${s}_$k \
      scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 \
      --follow-steps 16 --edit-target home_offset --eligibility home_trip --min-distance 4 --max-distance 8 \
      --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((3000 + 100 * s + 60 + k)) \
      --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz \
      --readout-h $ro/${run}_readout_h.npz --out-csv $IV/${run}_002000_home_fade_thirsty_shard$k.csv)
    echo "hfc_s${s}_$k ${j%;*}" >> "$JOBS"; n=$((n + 1))
  done
done
echo "submitted $n jobs -> $IV"
