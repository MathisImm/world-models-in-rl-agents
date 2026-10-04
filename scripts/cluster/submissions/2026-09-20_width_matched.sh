#!/bin/bash
# Is Structured Big's advantage in its state, or in its state's width?
#
# sbig carries a 256-unit LSTM; every other pilot has 64. A probe reading four times the input width can do more
# regardless of what is encoded, so every cross-pilot comparison in the programme - top of every age band, the
# only rung above a constant predictor at recency 33+, the best long-lag retention, the largest interventions -
# is confounded with probe capacity. The three capacity pilots test the *training* side of this; this tests the
# *measurement* side, and it needs no new training at all.
#
# Two projections, because they fail differently. pca keeps the directions the state actually varies in and is the
# fair "same information, fewer dimensions" comparison, but it is fitted (on the training split alone, so test
# rows cannot shape their own features). rand is a fixed Gaussian scaled by 1/sqrt(k), preserves distances in
# expectation, and is not fitted at all. A gap between them is what the fitting bought.
#
# The 64-unit pilots are included as the control that matters: there c_pca64 is a rotation of a 64-dimensional
# state into 64 dimensions, so it must leave accuracy alone. If it does not, the projection itself costs something
# and the sbig comparison cannot be read.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/width_matched_$V

INPUTS=c,c_pca64,c_rand64,h,h_pca64,obs,enc_obs,none
common="--record-set fixed --targets position,spawn_position --inputs $INPUTS --models mlp \
        --queries-per-class 3 --query-dim 16 --split-seed 0 --refits 3 --cap-per-split 400 \
        --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 \
        --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

for spec in sbig:pilot_m96_sbig_long_s1:3396:probe_pilots:pilot \
            m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot \
            m64s63:pilot_m64_struct_tiles0063_s1:3235:probe_pilots:pilot \
            u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64; do
  tag=${spec%%:*}; r=${spec#*:}; run=${r%%:*}; r=${r#*:}; ckp=${r%%:*}; r=${r#*:}; root=${r%%:*}; cfgdir=${r#*:}
  c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: missing pool or config for $tag" >&2; exit 2; }
  for age in 8 16 32 64; do
    sbatch.tinyfat $P --job-name=W${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common --fixed-age $age \
      --out-dir $OUT/age_${age}/${run}_${c6} >/dev/null
  done
done
echo "submitted 16 jobs to $OUT"
