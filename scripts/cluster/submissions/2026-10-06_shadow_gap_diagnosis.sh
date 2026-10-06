#!/bin/bash
# Diagnosis of the shadow guard on B seed 2 at 2,000 (TinyFat, CPU; 6 October; results tree R.8). Water-fade shard 3
# stopped twice: first at 1.5-2.2e-3 absolute drift (float32 rounding on large cell units; the guard became relative),
# then, in the rerun, at episode 1,252 with 1.5e-3 *relative* drift - far above the ~1e-5 rounding gives. The same
# shard is replayed with the same seeds and every check of an alpha = 0 arm logged (--shadow-gap-log), so the failure
# can be read as growth over the 16-step hold or a jump on one unit. The run is expected to stop at the same event.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
run=mt2_s64_structds_tiles0064_s2; ro=$W/seeds2000_509ef6e/readouts; O=$W/interventions/shadow_gap_$V; mkdir -p $O
sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=gap_B2_3 \
  scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow \
  --edit-state c --hold-steps 16 --follow-steps 16 --edit-target water_offset --eligibility nearest_water \
  --min-distance 4 --max-distance 8 --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 \
  --collection-seed 3203 --run-id $run --ckp 2000 --config-path configs/mt2/sweep64/$run.yaml \
  --runs-dir $W/runs --debug --readout $ro/${run}_readout_c.npz --readout-h $ro/${run}_readout_h.npz \
  --shadow-gap-log $O/gaps_shard3.csv --out-csv $O/${run}_002000_fade_thirsty_shard3.csv
echo "outputs -> $O"
