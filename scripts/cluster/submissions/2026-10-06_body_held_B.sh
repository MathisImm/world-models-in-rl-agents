#!/bin/bash
# The body ladders on B, held this time (Woody icx, CPU; 6 October; results tree III.5). Until today body events were
# never re-applied although --hold-steps 16 was passed (the hold list left out "body"), so every body ladder - the h
# ladder on the pilots, its B rerun (body_B_e9350d7) and the c ladder on m64 (body_c_36f83b3) - was one write at the
# event (ledger body.html#ladder-not-held). Now held against an unedited shadow (--fade-hold shadow): at every follow
# step the read-out is set to the shadow's level plus the change delivered at the event, as the fades are held.
# Directly on B (m64 was the development map): h and c, thirst into fed agents and satiety into thirsty ones, at
# 2,000 (the trained agents, seed 1) and 5,000 (the longer-training check, paired with the gate attribution there).
# h and c share collection seeds at each checkpoint, so the two ladders pair event by event. Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
B=mt2_s64_structds_tiles0064_s1; IV=$W/interventions/body_held_$V; mkdir -p $IV
for spec in "2000 $W/seeds2000_509ef6e/readouts 2011" "5000 $W/readouts_dba2c7b 2001"; do
  read -r ckp RO seed <<< "$spec"
  [[ -f $RO/${B}_readout_c.npz && -f $RO/${B}_readout_h.npz ]] || { echo "ERROR: read-outs missing in $RO" >&2; exit 1; }
  for state in h c; do
    common="--run-id $B --ckp $ckp --config-path configs/mt2/sweep64/$B.yaml --runs-dir $W/runs --debug
      --experiment body --edit-target water_level --edit-state $state --readout $RO/${B}_readout_c.npz
      --readout-h $RO/${B}_readout_h.npz --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4
      --hold-steps 16 --fade-hold shadow --follow-steps 16 --episodes 4000 --intervene-prob 0.5"
    sbatch --parsable --constraint=icx --job-name=bh_${state}_thirst_$ckp scripts/cluster/mt2_intervene_tinyfat.slurm \
      $common --body-direction -1 --needs fed --collection-seed $seed \
      --out-csv $IV/${B}_$(printf %06d $ckp)_body_${state}_thirst.csv
    sbatch --parsable --constraint=icx --job-name=bh_${state}_sated_$ckp scripts/cluster/mt2_intervene_tinyfat.slurm \
      $common --body-direction 1 --needs thirsty --collection-seed $((seed + 1)) \
      --out-csv $IV/${B}_$(printf %06d $ckp)_body_${state}_sated.csv
  done
done
echo "outputs -> $IV"
