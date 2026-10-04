#!/bin/bash
# Home water against nearest water, on identical machinery, both cells of the matrix.
#
# Act 2's causal work all sits on `water_offset` = the *nearest* remembered water. The behaviour says agents
# navigate by the *home* water instead: thirsty agents that have seen water on this trip still reach home first in
# 49 % of trips against 6 % for the nearer seen water; 86-89 % of bouts happen at one home water within about three
# cells; and on sparse maps a better-decoded home water is what separates long-lived agents. The two read-outs
# agree at 78-92 % of states, so the causal results so far ride mostly on the shared component.
#
# This runs the two designs whose controls pass - fade for necessity, interchange for sufficiency - on home_offset,
# on the two sparse rungs, so home_water becomes directly comparable to nearest_water rather than argued about.
#
# It could go either way and both are informative. Better: if agents navigate by home, the effect should be larger
# there. Worse: home_water's read-out needs drink history, so it is fitted on fewer states and may be noisier, and
# where home and nearest coincide the two edits are nearly the same intervention.
#
# home_offset requires --eligibility home_trip (or oasis_departure): the edit fires on an agent that has left its
# home water and is far enough from it for the direction to mean something.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
O=$W/interventions/homewater_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"

for spec in mt2_s64_unstr_tiles0023_s1:5000:sweep64/readouts_0bd8283:configs/mt2/sweep64 \
            pilot_m96_sbig_long_s1:3396:dynamics/dynamics_b63b964:configs/mt2/pilot; do
  RUN=$(echo $spec | cut -d: -f1); CKP=$(echo $spec | cut -d: -f2)
  RD=$(echo $spec | cut -d: -f3); CFGDIR=$(echo $spec | cut -d: -f4)
  C6=$(printf %06d $CKP); tag=$(echo $RUN | sed 's/mt2_s64_//; s/pilot_//; s/_s1//')
  ro=$W/$RD/${RUN}_${C6}_readout_c.npz
  roh=$W/$RD/${RUN}_${C6}_readout_h.npz
  [[ -f $ro && -f $roh ]] || { echo "ERROR: missing read-outs for $RUN" >&2; exit 2; }
  common="--run-id $RUN --ckp $CKP --config-path $CFGDIR/${RUN}.yaml --runs-dir $W/runs --debug \
          --readout $ro --readout-h $roh --follow-steps 16 --edit-target home_offset --eligibility home_trip \
          --min-distance 4 --needs thirsty,hungry,fed --episodes 4000 --intervene-prob 0.5"

  # necessity: the graded removal with the blind arm, the one control in the programme that has passed
  sbatch.tinyfat $P --job-name=hw_fade_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment fade --edit-state c --hold-steps 16 --collection-seed 791 \
    $common --out-csv $O/${RUN}_fade_home.csv

  # sufficiency: exchange only what the home-water read-out sees, against the complement and a rank-matched control
  sbatch.tinyfat $P --job-name=hw_inter_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment interchange --steer whitened --balance-arms --collection-seed 792 \
    $common --out-csv $O/${RUN}_inter_home.csv
done
