#!/bin/bash
# Water fade on B at update 400, early in the fall (Woody icx, CPU; 6 October; results tree L2.5.b). The design of the
# water fade at 5,000 (2026-10-05_ready_leaves.sh: shadow hold, alpha ladder, blind, scramble; thirsty agents
# approaching remembered water 4-8 tiles away; 8 shards x 2,500 episodes), with the read-outs at 400 from
# 2026-10-05_peak_seeds_body.sh. Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
B=mt2_s64_structds_tiles0064_s1; RO=$W/peak_B_509ef6e/readouts; IV=$W/interventions/peak_body_509ef6e
[[ -f $RO/${B}_readout_c.npz && -f $RO/${B}_readout_h.npz ]] || { echo "ERROR: read-outs at 400 missing" >&2; exit 1; }
for s in 1 2 3 4 5 6 7 8; do
  sbatch --parsable --constraint=icx --job-name=wf_B400_$s scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade \
    --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --edit-target water_offset \
    --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach --needs thirsty --episodes 2500 \
    --intervene-prob 0.9 --collection-seed $((2140 + s)) --run-id $B --ckp 400 --config-path configs/mt2/sweep64/$B.yaml \
    --runs-dir $W/runs --debug --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz \
    --out-csv $IV/${B}_000400_fade_thirsty_shard$s.csv
done
