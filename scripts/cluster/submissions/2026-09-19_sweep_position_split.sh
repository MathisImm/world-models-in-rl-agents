#!/bin/bash
# The three position targets on every sweep rung that has a collection, so the choice of which to report is made
# on what each one answers and not on which came out largest.
#
# The observation carries no absolute position, so the state can only reconstruct it as spawn + integrated
# displacement. position mixes the two; spawn_offset is the path integral alone; spawn_position is the anchor
# alone. On the pilots the state turns out to hold spawn_offset as a joint 2-D vector - observed accuracy_both is
# 1.46 to 2.54 times what independence between the coordinates would give, against 0.15 to 0.88 for the
# observation baselines - while absolute position is not joint even in the state. Whether that survives on the
# sweep, where the rungs differ only in density, is the question.
#
# Which target reaches the main text is written down in Paper/paper_todo.md before these numbers exist.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
ROOT=$W/sweep64
P="--partition=work,broadwell256,long256"
CKP=5000
C6=$(printf %06d $CKP)

for RUN in mt2_s64_unstr_tiles0023_s1 mt2_s64_structds_tiles0023_s1 mt2_s64_structds_tiles0032_s1 \
           mt2_s64_structds_tiles0045_s1 mt2_s64_unstr_tiles0256_s1; do
  EP=$ROOT/activations/episodes/${RUN}_${C6}/pool
  CONFIG=configs/mt2/sweep64/${RUN}.yaml
  [[ -d $EP ]] || { echo "skip $RUN: no collection"; continue; }
  [[ -f $CONFIG ]] || { echo "ERROR: no config $CONFIG" >&2; exit 2; }
  tag=$(echo $RUN | sed 's/mt2_s64_//; s/_s1//')
  sbatch.tinyfat $P --job-name=psplit_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
    episode_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
    --targets position,spawn_position,spawn_offset --inputs c,h,obs,enc_obs,tile_obs,none --models mlp \
    --split-seed 0 --refits 1 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 \
    --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
    --out-dir $ROOT/position_split_$V/${RUN}_${C6}
done
