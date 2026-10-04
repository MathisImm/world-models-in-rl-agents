#!/bin/bash
# Act 2 on a second sparse run. Both of its results - sufficiency from the subspace interchange, necessity from the
# graded fade - currently rest on one pilot, Structured Big. That is the biggest structural risk in the act, larger
# than any of the caveats on the individual numbers, because a single run cannot distinguish "this is what sparse
# environments do" from "this is what this run does".
#
# mt2_s64_unstr_tiles0023_s1 at 5,000 updates is the right second arm: sparse in the same behavioural sense
# (58.4 % of lives ever drink, median life 42, against Structured Big's 61.2 % and 44) while differing in map size
# (64 against 96), generator (unstructured against structured) and lineage (sweep against pilot). If Act 2 holds
# here it holds for the environment class and not for one run.
#
# Read-outs already exist from the tiles-23 battery (1524836/7), so only the interventions run. Both designs are
# the versions whose controls pass: the interchange with its rank-matched random_subspace control, and the fade
# with the blind arm that writes the full dose into the read-out's complement.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUN=mt2_s64_unstr_tiles0023_s1
CKP=5000
C6=$(printf %06d $CKP)
CONFIG=configs/mt2/sweep64/${RUN}.yaml
R=$W/sweep64/readouts_0bd8283
ro=$R/${RUN}_${C6}_readout_c.npz
roh=$R/${RUN}_${C6}_readout_h.npz
[[ -f $ro && -f $roh ]] || { echo "ERROR: missing tiles-23 read-outs" >&2; exit 2; }
O=$W/interventions/act2rep_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
common="--run-id $RUN --ckp $CKP --config-path $CONFIG --runs-dir $W/runs --debug \
        --readout $ro --readout-h $roh --follow-steps 16"

# Sufficiency: exchange only what the water read-out sees, against the complement and a rank-matched control.
# No --replay: it doubles the passes per episode for a counterfactual column this comparison does not use.
sbatch.tinyfat $P --job-name=rep_inter_t23 scripts/cluster/mt2_intervene_tinyfat.slurm \
  --experiment interchange --edit-target water_offset --steer whitened \
  --needs thirsty,hungry,fed --balance-arms --episodes 4000 --collection-seed 781 --intervene-prob 0.5 \
  $common --out-csv $O/${RUN}_inter_water_whitened.csv

# Necessity: the graded removal with the blind arm, held, exactly as it ran on Structured Big.
sbatch.tinyfat $P --job-name=rep_fade_t23 scripts/cluster/mt2_intervene_tinyfat.slurm \
  --experiment fade --edit-target water_offset --edit-state c --eligibility nearest_water \
  --needs thirsty,hungry,fed --hold-steps 16 --episodes 4000 --collection-seed 782 --intervene-prob 0.5 \
  $common --out-csv $O/${RUN}_fade_water.csv
