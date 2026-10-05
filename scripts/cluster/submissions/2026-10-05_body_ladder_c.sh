#!/bin/bash
# The body ladder on c (TinyFat, CPU; 5 October): development run on the m64 structured pilot. The design of
# 2026-09-19_body_capped.sh (doses 0-2.4 sigma, blind arm at the largest, held 16 steps, thirst into fed agents and
# satiety into thirsty ones) with the edit written to c, the store, instead of h. Prediction on the ledger
# (body.html#c-ladder): a null. B follows once this behaves.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
O=$W/interventions/body_c_$V
mkdir -p $O
run=pilot_m64_struct_tiles0063_s1; ckp=3235; RO=$W/interventions/targeted_0fe1be3/${run}_003235
[[ -n "${DRY:-}" || ( -f ${RO}_readout_c.npz && -f ${RO}_readout_h.npz ) ]] || { echo "ERROR: missing read-outs for $run" >&2; exit 2; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
[[ -n "${DRY:-}" ]] && SB=(echo)
common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
        --experiment body --edit-target water_level --edit-state c --readout ${RO}_readout_c.npz \
        --readout-h ${RO}_readout_h.npz --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 \
        --follow-steps 16 --episodes 4000 --intervene-prob 0.5"
# thirst into fed agents (direction -1), satiety into thirsty agents (+1); the h ladder's seeds 771 and 772
"${SB[@]}" --job-name=bodyc_thirst_m64 scripts/cluster/mt2_intervene_tinyfat.slurm $common --body-direction -1 \
  --needs fed --collection-seed 771 --out-csv $O/${run}_body_c_thirst.csv
"${SB[@]}" --job-name=bodyc_sated_m64 scripts/cluster/mt2_intervene_tinyfat.slurm $common --body-direction 1 \
  --needs thirsty --collection-seed 772 --out-csv $O/${run}_body_c_sated.csv
