#!/bin/bash
# Pilot: fading the main water instead of the nearest water (TinyFat, CPU; 11 October; results tree II.2.f). The water
# fade of Fig. 3c removes the remembered offset to the nearest water out of view (--edit-target water_offset,
# --eligibility nearest_water). Acts 1 and 3 are about the main water (the water drunk from most; Fig. 2b decodes it,
# Act 3's pre-return measures approach to it), so this fades that offset instead: the home_water read-out
# (--edit-target home_offset) on thirsty agents on a trip (--eligibility home_trip: at least 4 tiles, Chebyshev, from
# the main water, none in view), at most 8 tiles (Manhattan) away and approaching it - the window and filter of the
# nearest-water fade. Same protocol otherwise: shadow hold, 16 steps, alpha ladder, blind and scramble arms, 16 follow
# steps. Structured 64 seed 1 at 2,000, two shards: event counts, shadow-drift flags, and whether drinking and approach
# to the main water respond, before five seeds are run.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; IV=$W/interventions/home_fade_pilot_$V; mkdir -p "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
run=mt2_s64_structds_tiles0064_s1; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
[[ -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
  echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }
python3 -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
  || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
for k in 1 2; do
  j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=hf_s1_$k \
    scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 \
    --follow-steps 16 --edit-target home_offset --eligibility home_trip --min-distance 4 --max-distance 8 \
    --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((3160 + k)) \
    --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz \
    --readout-h $ro/${run}_readout_h.npz --out-csv $IV/${run}_002000_home_fade_thirsty_shard$k.csv)
  echo "hf_s1_$k ${j%;*}" >> "$JOBS"
done
echo "submitted 2 jobs -> $IV"
