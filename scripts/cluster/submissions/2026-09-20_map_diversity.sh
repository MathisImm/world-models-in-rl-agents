#!/bin/bash
# Does the observation baseline depend on how many distinct maps it was fitted on?
#
# Structured Big is trained on 10,000 maps and every other run on 4,000, which is its fourth difference after
# width, bptt window and density. If a probe fitted on fewer distinct maps scores higher - by learning
# configurations that recur - then the map count inflates baselines differently across runs and every ratio in the
# density ladder inherits it.
#
# Two things make this cheap. The split is map-grouped, so a probe never tests on a map it trained on and literal
# memorisation cannot show up as test accuracy in the first place; what is left is whether generator-level
# regularity is learned faster from fewer maps. And subsample_train_maps already drops training *maps* in nested
# subsets with validation and test untouched, so holding --cap-per-split fixed while varying --train-fraction
# changes the number of distinct training maps and nothing else.
#
# Flat in the fraction means the map count is immaterial and Structured Big's 10,000 is not the explanation.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/map_diversity_$V
CAP=3000

common="--record-set sampled --targets position --inputs c,obs,enc_obs,tile_obs,none --models mlp --queries-per-class 3 --query-dim 16 \
        --split-seed 0 --refits 2 --cap-per-split $CAP --mlp-batch-size 1024 --mlp-max-steps 20000 \
        --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

RUNS="
sbig:pilot_m96_sbig_long_s1:3396:probe_pilots:pilot
m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot
u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64
"
n=0
for spec in $RUNS; do
  tag=$(echo $spec|cut -d: -f1); run=$(echo $spec|cut -d: -f2); ckp=$(echo $spec|cut -d: -f3)
  root=$(echo $spec|cut -d: -f4); cfgdir=$(echo $spec|cut -d: -f5); c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep ]] || { echo "ERROR: no pool $ep" >&2; exit 2; }
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  for frac in 0.05 0.10 0.25 0.50 1.00; do
    sbatch.tinyfat $P --job-name=md${frac}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common \
      --train-fraction $frac --out-dir $OUT/frac_${frac}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
