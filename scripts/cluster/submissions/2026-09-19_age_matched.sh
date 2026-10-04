#!/bin/bash
# The age control on the density ladder, fitted inside a band rather than re-scored inside one.
#
# The ratio of the state read-out to the observation baselines falls steeply with age - about 2.1 at ages 8-15 down
# to 0.8 past 128, where the baselines beat the state - and sparse rungs hold two thirds of their records in the
# young bins against under a third on dense ones. So the pooled ladder is partly a comparison of who survived.
#
# Re-scoring a pooled fit inside a bin does not fix it: the probe was still fitted on the pooled distribution, so
# the composition difference only moves from the evaluation into the training. --age-band confines both to the same
# ages and --cap-per-split fits every rung on the same amount of data, so two rungs differ in their environment and
# in nothing else.
#
# Caps come from the measured per-band split sizes (band_counts, job 1525964) and are set just under the smallest
# rung in each band. The 64-127 band is run only where every rung can supply it: on the sparse rungs it holds 33
# and 145 records, which cannot be matched, so those are excluded deliberately rather than fitted on less.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PP=$W/probe_pilots
P="--partition=work,broadwell256,long256"
common="--record-set sampled --targets position --inputs c,h,obs,enc_obs,tile_obs,none --models mlp \
        --split-seed 0 --refits 1 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

ALL="m96unstr24:pilot_m96_unstr_tiles0024_s1:3816 m96sbig:pilot_m96_sbig_long_s1:3396 \
     m64struct63:pilot_m64_struct_tiles0063_s1:3235 m64unstr63:pilot_m64_unstr_tiles0063_s1:2207 \
     m96struct150:pilot_m96_struct_tiles0150_s1:2725 m96unstr150:pilot_m96_unstr_tiles0150_s1:1009"
DENSE="m64struct63:pilot_m64_struct_tiles0063_s1:3235 m64unstr63:pilot_m64_unstr_tiles0063_s1:2207 \
       m96struct150:pilot_m96_struct_tiles0150_s1:2725 m96unstr150:pilot_m96_unstr_tiles0150_s1:1009"

submit () {  # band, cap, rung list
  local band=$1 cap=$2; shift 2
  for spec in $@; do
    tag=$(echo $spec | cut -d: -f1); run=$(echo $spec | cut -d: -f2); ckp=$(echo $spec | cut -d: -f3)
    c6=$(printf %06d $ckp)
    ep=$PP/activations/episodes/${run}_${c6}/pool
    [[ -d $ep ]] || { echo "skip $tag: no collection"; continue; }
    sbatch.tinyfat $P --job-name=age${band%%:*}_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
      episode_probes --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp \
      $common --age-band $band --cap-per-split $cap \
      --out-dir $W/age_matched_$V/band_${band/:/_}/${run}_${c6}
  done
}

# the sweep rung at 0.56 % is in a different tree, so it is added to each band by hand
SW=$W/sweep64/activations/episodes/mt2_s64_unstr_tiles0023_s1_005000/pool
sweep () {
  local band=$1 cap=$2
  sbatch.tinyfat $P --job-name=age${band%%:*}_t23 scripts/cluster/mt2_probe_tinyfat.slurm \
    episode_probes --episodes-dir $SW --config-path configs/mt2/sweep64/mt2_s64_unstr_tiles0023_s1.yaml \
    --run-id mt2_s64_unstr_tiles0023_s1 --ckp 5000 $common --age-band $band --cap-per-split $cap \
    --out-dir $W/age_matched_$V/band_${band/:/_}/mt2_s64_unstr_tiles0023_s1_005000
}

submit 8:16   500  $ALL;   sweep 8:16   500
submit 16:32 1000  $ALL;   sweep 16:32 1000
submit 32:64 1000  $ALL;   sweep 32:64 1000
submit 64:128 900  $DENSE
