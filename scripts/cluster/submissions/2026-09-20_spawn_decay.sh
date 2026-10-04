#!/bin/bash
# How long does the spawn survive, and is it ever more than an edge label?
#
# spawn_position scores ~0.49 per coordinate against a 0.25 base rate, which reads as a strong, durable anchor.
# It is not. Spawns sit on the outermost ring of the playable area, so an agent's spawn has one coordinate pinned
# to an extreme and the other uniform along that edge. Knowing only *which edge* gives one coordinate exactly and
# the other at 1/(map_centre+1), i.e. per-coordinate (1 + 1/33)/2 = 0.515 - almost exactly what we measure.
#
# accuracy_both separates the two readings sharply: both coordinates known equally would give ~0.25, an edge label
# alone ~0.03. Measured: 0.038 at ages 8-16 and 0.028 at 16-32, against an edge-only floor of 0.027. So there is a
# little along-edge information early and it is at the floor by age 32.
#
# This run follows that out to the ages where the agents actually live, on the three rungs long-lived enough to
# fill the older bands (median life 2048, 469 and 119 steps). Both metrics are reported; per-coordinate alone
# averages over exactly the asymmetry that matters, which is how this was missed.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/spawn_decay_$V

common="--record-set sampled --targets spawn_position,spawn_offset,position \
        --inputs c,h,obs,enc_obs,none,path32 --models mlp --queries-per-class 3 --query-dim 16 \
        --split-seed 0 --refits 3 --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 \
        --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

RUNGS="
u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64
m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot
m64s63:pilot_m64_struct_tiles0063_s1:3235:probe_pilots:pilot
"
n=0
for spec in $RUNGS; do
  tag=$(echo $spec|cut -d: -f1); run=$(echo $spec|cut -d: -f2); ckp=$(echo $spec|cut -d: -f3)
  root=$(echo $spec|cut -d: -f4); cfgdir=$(echo $spec|cut -d: -f5); c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: missing pool or config for $tag" >&2; exit 2; }
  # a band a rung cannot fill at this cap fails loudly and is excluded rather than fitted on less
  for band in 8:16 16:32 32:64 64:128 128:256; do
    sbatch.tinyfat $P --job-name=S${band%%:*}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common \
      --age-band $band --cap-per-split 300 --out-dir $OUT/band_${band/:/_}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
