#!/bin/bash
# Two validity checks on Act 1, on collections that already exist.
#
# 1. What "position" actually measures. The observation carries no absolute position, so the state can only
#    reconstruct it as spawn + integrated displacement, and the advantage mixes dead reckoning with anchoring that
#    reckoning to a remembered map. spawn_offset is the first alone, spawn_position the second alone. This also
#    tests the age effect: the ratio falls from about 2.1 at ages 8-15 to 0.8 past 128, and if spawn_offset holds
#    while position decays then what degrades is the anchor, not the memory.
#
# 2. Whether the ladder is capacity-limited. The probe is two hidden layers of 256 units for every input, from c at
#    64 dimensions to the observation history at 1440, and the metric is a ratio of two capacity-limited scores
#    compared across map sizes with different class counts. If the ordering moves with width, part of the ladder is
#    an artefact of the probe rather than of the agent.
#
# Four rungs spanning the density range, both map sizes and both generators, so any effect can be read against the
# comparisons the age-matched control disagreed on.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PP=$W/probe_pilots
P="--partition=work,broadwell256,long256"
common="--record-set sampled --inputs c,h,obs,enc_obs,tile_obs,none --models mlp --split-seed 0 --refits 1 \
        --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 \
        --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

submit () {  # label, run, ckp, config, episodes dir, out root, extra flags
  local label=$1 run=$2 ckp=$3 cfg=$4 ep=$5 root=$6; shift 6
  sbatch.tinyfat $P --job-name=$label scripts/cluster/mt2_probe_tinyfat.slurm \
    episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp \
    $common "$@" --out-dir $root
}

for spec in m96unstr24:pilot_m96_unstr_tiles0024_s1:3816:pilot \
            m96sbig:pilot_m96_sbig_long_s1:3396:pilot \
            m64unstr63:pilot_m64_unstr_tiles0063_s1:2207:pilot \
            m96unstr150:pilot_m96_unstr_tiles0150_s1:1009:pilot; do
  label=$(echo $spec | cut -d: -f1); run=$(echo $spec | cut -d: -f2); ckp=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp)
  cfg=configs/mt2/pilot/${run}.yaml
  ep=$PP/activations/episodes/${run}_${c6}/pool
  [[ -d $ep ]] || { echo "ERROR: no pool $ep" >&2; exit 2; }

  # the three-way split of what "position" measures, at the default width
  submit split_$label $run $ckp $cfg $ep $W/position_split_$V/${run}_${c6} \
    --targets position,spawn_position,spawn_offset
    # all three on every rung, always. Which one is reported in the main text is decided in
    # Paper/paper_todo.md on what each answers, not on which comes out largest - with three
    # targets by three metrics across the sweep, picking the winner afterwards would select on
    # noise and quote an interval that is too narrow.

  # the same target at two more widths, to see whether the ordering is capacity-bound
  for hidden in 512 1024; do
    submit cap${hidden}_$label $run $ckp $cfg $ep $W/capacity_$V/h${hidden}/${run}_${c6} \
      --targets position --mlp-hidden $hidden
  done
done
