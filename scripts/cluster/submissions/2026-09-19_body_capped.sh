#!/bin/bash
# The internal body-state manipulation, redone at a dose the policy survives. This is Act 3's missing main claim:
# every causal result we have about need intervenes on the observation, which shows the body's signal is used and
# not that its representation is.
#
# The first attempt (needh, 18 Sep) is void. It asked for an absolute decoded level - 10 or 95, the observation
# patch's values - and paid whatever that cost: 17.9, 26.7, 57.9 and 357.8 whitened sigma, against 4.5 for the
# position edit that works. Behaviour ranked by dose and not by need: at 57.9 sigma drinking fell 23 points while
# eating fell 42, which no thirst manipulation should do.
#
# Here the dose is chosen and the level change is the measured outcome, with a blind arm at the largest dose that
# moves the level by exactly zero. The ladder is calibrated on a smoke run: one sigma moves the decoded level by
# about 34 points, so 2.4 sigma is roughly the observation patch's own 80-point swing, and a larger rung would
# ask for a level below zero - not a body state whatever its whitened length.
#
# Two directions, because the observation patch shows both and they are not symmetric there:
#   * thirst installed in fed agents (direction -1), against the patch's 65 -> 83 % drinking;
#   * satiety installed in thirsty agents (direction +1), against the patch's 87 -> 58 %.
#
# Both pilots, because Act 2 shows these effects track the probe advantage and we should know if Act 3 does too.
# The edit targets h, which is what the move head reads, and is held for the whole follow window - body state is
# re-supplied by the observation every step, so a single write is overwritten at once.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$I/body_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"

for spec in pilot_m96_sbig_long_s1:3396:dynamics/dynamics_b63b964 \
            pilot_m64_struct_tiles0063_s1:3235:interventions/targeted_0fe1be3; do
  run=$(echo $spec | cut -d: -f1); ckp=$(echo $spec | cut -d: -f2); where=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp); tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  ro=$W/$where/${run}_${c6}_readout_c.npz
  roh=$W/$where/${run}_${c6}_readout_h.npz
  [[ -f $ro && -f $roh ]] || { echo "ERROR: missing read-outs for $run" >&2; exit 2; }
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
          --experiment body --edit-target water_level --edit-state h --readout $ro --readout-h $roh \
          --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 --follow-steps 16 \
          --episodes 4000 --intervene-prob 0.5"

  # thirst into fed agents: drinking should rise, eating should not follow it
  sbatch.tinyfat $P --job-name=body_thirst_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    $common --body-direction -1 --needs fed --collection-seed 771 \
    --out-csv $O/${run}_body_thirst.csv

  # satiety into thirsty agents: drinking should fall
  sbatch.tinyfat $P --job-name=body_sated_$tag scripts/cluster/mt2_intervene_tinyfat.slurm \
    $common --body-direction 1 --needs thirsty --collection-seed 772 \
    --out-csv $O/${run}_body_sated.csv
done
