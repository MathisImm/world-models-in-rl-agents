#!/bin/bash
# The body ladder on B again (TinyFat, CPU; 5 October), with the design of 2026-10-05_peak_seeds_body.sh. The first
# run stopped on the dose guard: the marginal arm drew levels far from the agent's own, which on B's shallower
# water-level read-out cost 10-12 sigma. Such events are now skipped and counted (<out-csv>.skipped.json).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
B=mt2_s64_structds_tiles0064_s1; RO=$W/readouts_dba2c7b; IV=$W/interventions/body_B_$V; mkdir -p $IV
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
body="--run-id $B --ckp 5000 --config-path configs/mt2/sweep64/$B.yaml --runs-dir $W/runs --debug --experiment body
  --edit-target water_level --edit-state h --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz
  --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 --follow-steps 16 --episodes 4000
  --intervene-prob 0.5"
"${SB[@]}" --job-name=body_thirst_B scripts/cluster/mt2_intervene_tinyfat.slurm $body --body-direction -1 --needs fed \
  --collection-seed 2001 --out-csv $IV/${B}_body_thirst.csv
"${SB[@]}" --job-name=body_sated_B scripts/cluster/mt2_intervene_tinyfat.slurm $body --body-direction 1 --needs thirsty \
  --collection-seed 2002 --out-csv $IV/${B}_body_sated.csv
