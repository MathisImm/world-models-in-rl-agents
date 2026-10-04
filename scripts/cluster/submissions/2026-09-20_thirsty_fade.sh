#!/bin/bash
# The water-code intervention, restricted to the agents it is a claim about.
#
# Splitting the approach-restricted interchange by need showed the whole effect is carried by agents that are not
# thirsty: treated/subspace toward the injected cell was -0.429 on hungry agents and -0.005 on thirsty ones (m64;
# -0.215 and -0.031 on m96). Those states have since_drink at a median of 1 - the agent had just drunk and was
# hungry - so the remembered water was not its goal, and "it moves away from the implanted cell" describes sensible
# foraging rather than a failure of the water code.
#
# The interchange cannot be fixed by filtering: it needs a *pair* of same-need agents alive in one episode, and
# thirsty pairs are quadratically rare, which is why that run is 8 % thirsty. fade is single-agent, so it can.
#
# Also bounded to distance 4-8. The previous run capped distance at 9 with a minimum of 2 and the sample collapsed
# to a median of 2.2 tiles - one step outside the 3x3 view, where no memory is needed. A minimum of 4 keeps the
# remembered cell out of reach of the current frame; a maximum of 8 stays inside the range where homing happens.
#
# Episodes are raised to 20,000 because thirsty events are roughly a tenth of all events.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
RO=$W/interventions/targeted_0fe1be3
OUT=$W/interventions/thirsty_fade_$V; mkdir -p $OUT

for spec in m64s:pilot_m64_struct_tiles0063_s1:3235 m96s:pilot_m96_struct_tiles0150_s1:2725; do
  tag=${spec%%:*}; rest=${spec#*:}; run=${rest%%:*}; ckp=${rest##*:}; c6=$(printf %06d $ckp)
  cfg=configs/mt2/pilot/${run}.yaml
  rc=$RO/${run}_${c6}_readout_c.npz; rh=$RO/${run}_${c6}_readout_h.npz
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  [[ -f $rc && -f $rh ]] || { echo "ERROR: missing read-outs for $run" >&2; exit 2; }
  sbatch.tinyfat $P --job-name=thf_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment fade --edit-state c --hold-steps 16 --collection-seed 803 \
    --run-id $run --ckp $ckp --config-path $cfg --runs-dir $W/runs --debug \
    --readout $rc --readout-h $rh --follow-steps 16 --edit-target water_offset \
    --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach \
    --needs thirsty --episodes 20000 --intervene-prob 0.9 \
    --out-csv $OUT/${run}_fade_thirsty.csv
done
echo "submitted 2 thirsty-only fade runs to $OUT"
