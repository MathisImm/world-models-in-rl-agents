#!/bin/bash
# Water fade on B at update 200, the memory's peak (Woody icx, CPU; 6 October; results tree L2.5.b). The design of the
# water fade at 5,000 (2026-10-05_ready_leaves.sh: shadow hold, alpha ladder, blind, scramble; thirsty agents
# approaching remembered water 4-8 tiles away; 8 shards x 2,500 episodes), with the read-outs at 200 from
# 2026-10-05_B_update200.sh. Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
B=mt2_s64_structds_tiles0064_s1; RO=$W/peak_B200_3bb7060/readouts; IV=$W/interventions/peak_B200_3bb7060
[[ -f $RO/${B}_readout_c.npz && -f $RO/${B}_readout_h.npz ]] || { echo "ERROR: read-outs at 200 missing" >&2; exit 1; }
for s in 1 2 3 4 5 6 7 8; do
  sbatch --parsable --constraint=icx --job-name=wf_B200_$s scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade \
    --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --edit-target water_offset \
    --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach --needs thirsty --episodes 2500 \
    --intervene-prob 0.9 --collection-seed $((2130 + s)) --run-id $B --ckp 200 --config-path configs/mt2/sweep64/$B.yaml \
    --runs-dir $W/runs --debug --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz \
    --out-csv $IV/${B}_000200_fade_thirsty_shard$s.csv
done
