#!/bin/bash
# The held c ladder, thirst into fed agents, on B seeds 2-5 at 2,000 (Woody kl/sl, 4 CPUs; 7 October; results tree
# III.5.c). On seed 1 a thirst level written into the stored state (c) is read like perceived thirst at 5,000 (heading
# to water +0.22, drinking +5, eating -5) and weakly at 2,000 (heading +0.05, eating -8); h ladders are null. Four more
# seeds at 2,000 separate a policy-specific effect from one of training stage. The design of 2026-10-06_body_held_B.sh
# (doses 0-2.4 sigma, blind, marginal, held 16 steps against the shadow).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RO=$W/seeds2000_509ef6e/readouts; IV=$W/interventions/body_c_seeds_$V; mkdir -p $IV
for s in 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s
  [[ -f $RO/${B}_readout_c.npz && -f $RO/${B}_readout_h.npz ]] || { echo "ERROR: read-outs missing for $B" >&2; exit 1; }
  sbatch --parsable --constraint="kl|sl" --job-name=bhc_thirst_s$s scripts/cluster/mt2_intervene_tinyfat.slurm \
    --run-id $B --ckp 2000 --config-path configs/mt2/sweep64/$B.yaml --runs-dir $W/runs --debug --experiment body \
    --edit-target water_level --edit-state c --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz \
    --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 --fade-hold shadow --follow-steps 16 \
    --episodes 4000 --intervene-prob 0.5 --body-direction -1 --needs fed --collection-seed $((2011 + 10 * s)) \
    --out-csv $IV/${B}_002000_body_c_thirst.csv
done
echo "outputs -> $IV"
